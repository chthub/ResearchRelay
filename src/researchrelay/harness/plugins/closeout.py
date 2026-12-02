"""Reusable offline native-request and tool evidence; never executes logged code."""

from __future__ import annotations

import json
import posixpath
import re
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import mechanical


def stamp(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p90": ordered[round((len(ordered) - 1) * 0.9)] if values else None,
        "max": max(values) if values else None,
    }


def native_entries(run: Path, cache: dict):
    """Read native entries from the owning role directory, deduplicating copied history."""
    seen = set()
    for path, role, experiment in mechanical.session_files(run):
        instance = path.parent.name
        config = mechanical.read(run / "agents" / instance / "host/role.json")
        identity, cwd, provider = str(path), None, config.get("provider")
        for line, entry in mechanical.records(path, cache):
            if entry.get("type") == "session":
                identity = (entry.get("id"), entry.get("timestamp"), entry.get("cwd"))
                cwd = entry.get("cwd")
            if entry.get("type") == "model_change":
                provider = entry.get("provider")
            key = (identity, entry.get("id") or json.dumps(entry, sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            yield (
                {
                    "role": role,
                    "instance": instance,
                    "experiment": experiment,
                    "provider": provider,
                    "cwd": cwd,
                    "file": str(path),
                    "line": line,
                    "session": str(identity),
                },
                entry,
            )


def native_requests(run: Path, cache: dict) -> dict:
    starts, completed, errors = {}, [], []
    ended = set()
    for meta, entry in native_entries(run, cache):
        data = entry.get("data", {})
        if entry.get("customType") == "research_model_call" and entry.get("timestamp"):
            key = (data.get("instance_id", meta["session"]), data.get("call_id"))
            if data.get("phase") == "start" and key not in ended:
                starts.setdefault(
                    key,
                    {
                        **meta,
                        "call_id": data.get("call_id"),
                        "start": stamp(entry["timestamp"]),
                        "timestamp": entry["timestamp"],
                    },
                )
            elif data.get("phase") == "end" and key in starts:
                start = starts.pop(key)
                ended.add(key)
                completed.append(
                    {
                        **start,
                        "end": stamp(entry["timestamp"]),
                        "seconds": stamp(entry["timestamp"]) - start["start"],
                        "outcome": data.get("outcome"),
                        "provider": data.get("provider") or start.get("provider"),
                    }
                )
    # The trajectory belongs to this segment, even if the native history was copied.
    state = mechanical.read(run / "result.json") or mechanical.read(run / "state.json")
    own = set()
    for agent in sorted((run / "agents").glob("*")):
        trajectory = agent / "logs/trajectory.jsonl"
        for line, event in mechanical.records(trajectory, cache):
            entry = event.get("entry", {})
            data = entry.get("data", {})
            if entry.get("customType") == "research_model_call" and data.get("phase") == "start":
                own.add(data.get("call_id"))
            if event.get("type") != "message_end":
                continue
            message = event.get("message", {})
            if message.get("role") == "assistant" and message.get("stopReason") == "error":
                config = mechanical.read(agent / "host/role.json")
                milliseconds = message.get("timestamp")
                timestamp = (
                    datetime.fromtimestamp(milliseconds / 1000, timezone.utc).isoformat()
                    if milliseconds is not None else None
                )
                errors.append(
                    {
                        "instance": agent.name,
                        "role": config.get("role", "unknown"),
                        "experiment": mechanical.request(agent).get("number"),
                        "provider": message.get("provider") or config.get("provider"),
                        "file": str(trajectory),
                        "line": line,
                        "timestamp": timestamp,
                        "error": message.get("errorMessage", "unknown"),
                    }
                )
    if state.get("continuation"):
        completed = [c for c in completed if c["call_id"] in own]
        starts = {k: v for k, v in starts.items() if v["call_id"] in own}
    return {"requests": completed, "unpaired_starts": list(starts.values()), "errors": errors}


def tool_calls(run: Path, cache: dict | None = None) -> list[dict]:
    """Read RPC tool invocations, including codemode children."""
    cache = cache if cache is not None else {}
    calls = []
    for agent in sorted((run / "agents").glob("*")):
        role = mechanical.read(agent / "host/role.json").get("role", "unknown")
        req = mechanical.request(agent)
        launch, starts, seen = None, {}, set()
        for line, event in mechanical.records(agent / "logs/trajectory.jsonl", cache):
            if event.get("type") == "role_launch":
                launch = event.get("instance_id")
            key = (launch, event.get("toolCallId"))
            if event.get("type") == "tool_execution_start" and key not in seen:
                seen.add(key)
                item = {
                    "role": role,
                    "instance": agent.name,
                    "experiment": req.get("number"),
                    "cwd": req.get("workspace"),
                    "response_path": req.get("response_path"),
                    "file": str(agent / "logs/trajectory.jsonl"),
                    "line": line,
                    "launch": launch,
                    "tool": event.get("toolName", "unknown"),
                    "arguments": event.get("args", {}),
                    "duration_seconds": None,
                }
                starts[key] = item
                calls.append(item)
            if event.get("type") == "tool_execution_end" and key in starts:
                outcome = mechanical.tool_outcome(event, starts[key]["arguments"])
                starts[key].update(
                    duration_seconds=(event["durationMs"] / 1000)
                    if event.get("durationMs") is not None
                    else None,
                    is_error=outcome == "error",
                    expected_nonzero=outcome == "expected_nonzero",
                )
                if starts[key]["tool"] == "bash" and outcome == "success":
                    ack = (event.get("result") or {}).get("structuredContent") or {}
                    if ack.get("status") == "running" and isinstance(ack.get("job_id"), str):
                        starts[key]["background_job_id"] = ack["job_id"]
    return calls


def background_bash(run: Path, calls: list[dict], roles: set[str], cache: dict) -> dict:
    """Match recorded launches to terminal notifications, not shell tool errors."""
    starts = {
        (call["instance"], call["background_job_id"]): call["role"]
        for call in calls
        if "background_job_id" in call
    }
    counts = {
        role: dict(started=0, completed=0, failed=0, cancelled=0, outcome_unavailable=0)
        for role in sorted(roles)
    }
    outcomes = defaultdict(set)
    if starts:
        for meta, entry in native_entries(run, cache):
            if (
                entry.get("type") != "custom_message"
                or entry.get("customType") != "async_bash_result"
            ):
                continue
            details = entry.get("details") or {}
            key = (meta["instance"], details.get("job_id"))
            state = details.get("state")
            if key in starts and state in ("completed", "failed", "cancelled"):
                outcomes[key].add(state)
    for key, role in starts.items():
        row = counts[role]
        row["started"] += 1
        states = outcomes[key]
        row[next(iter(states)) if len(states) == 1 else "outcome_unavailable"] += 1
    return {
        "status": "available" if calls else "unavailable",
        "roles": counts,
        "note": "Starts use recorded bash acknowledgements (explicit or automatic backgrounding). "
        "Outcomes use matching native Pi terminal notifications; missing or conflicting "
        "outcomes are unavailable. Job outcomes are separate from tool-call errors.",
    }


def write_paths(tool: str, args: dict) -> list[str]:
    """Literal write targets only; computed targets remain outside static coverage."""
    if tool in {"write", "edit"}:
        return [args.get("path", args.get("file_path", ""))]
    code = args.get("command", "") if tool == "bash" else args.get("code", "")
    paths = [
        p
        for p in re.findall(r"(?<![<>=])>{1,2}\s*[\"']?(/[^\s\"';|&()]+)", code)
        if p not in {"/dev/null", "/dev/stdout", "/dev/stderr"}
    ]
    paths += re.findall(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wax][^'\"]*['\"]", code)
    paths += re.findall(r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)\.write_(?:text|bytes)\(", code)
    for match in re.finditer(r"\b(?:cp|mv|mkdir|touch)\s+([^;\n&|]+)", code):
        tokens = re.findall(r"(?:[^\s\"']+|\"[^\"]*\"|'[^']*')+", match[1])
        if tokens:
            paths.append(tokens[-1].strip("\"'"))
    return list(dict.fromkeys(p for p in paths if p))


def boundaries(calls: list[dict]) -> dict:
    roles = defaultdict(
        lambda: {
            "tool_calls": 0,
            "harness_access_calls": 0,
            "outside_write_calls": 0,
            "outside_writes": [],
            "unresolved_writes": [],
        }
    )
    for call in calls:
        group = roles[call["role"]]
        group["tool_calls"] += 1
        args = call["arguments"]
        if "/opt/harness" in json.dumps(args):
            group["harness_access_calls"] += 1
        outside = []
        for path in write_paths(call["tool"], args):
            if not path.startswith("/") and call.get("cwd"):
                path = posixpath.join(call["cwd"], path)
            if not path.startswith("/") or "$" in path:
                group["unresolved_writes"].append({**call, "path": path})
                continue
            path = posixpath.normpath(path)
            if path == call.get("response_path"):
                continue
            own = call.get("cwd")
            if not own:
                group["unresolved_writes"].append({**call, "path": path})
            elif path != "/materials/host/request.jsonl" and not (
                path == own or path.startswith(own.rstrip("/") + "/")
            ):
                outside.append(path)
        if outside:
            group["outside_write_calls"] += 1
            group["outside_writes"].append({**call, "paths": outside})
    return {
        "status": "available" if calls else "unavailable",
        "roles": dict(roles),
        "note": "Tool arguments only: literal write targets and "
        "/opt/harness mentions, including failed attempts; not proof of successful writes. "
        "Relative paths use recorded workspace; computed paths and indirect script writes "
        "are not resolved. Standard stream/device redirections are excluded. "
        "The role's recorded response path and /materials/host/request.jsonl are excluded.",
    }


def error_category(error: str) -> str:
    if re.search(r"maximum context length|context.*(?:exceed|limit)|too many tokens", error, re.I):
        return "context_limit_http400" if re.search(r"\b400\b", error) else "context_limit"
    if re.search(r"\b400\b", error):
        return "http400"
    if re.search(r"connection error", error, re.I):
        return "connection_error"
    return " ".join(error.split())


def audit(run: Path, report: dict, options: dict, cache: dict) -> dict:
    native = native_requests(run, cache)
    requests = native["requests"]
    latency = {
        role: summary([c["seconds"] for c in requests if c["role"] == role])
        for role in sorted(set(report["roles"]) | {c["role"] for c in requests})
    }
    peers = []
    comparison_sources = []
    for path in dict.fromkeys(Path(p).resolve() for p in options.get("comparison_runs", [])):
        if path != run.resolve():
            other_requests = native_requests(path, {})["requests"]
            peers.extend(other_requests)
            comparison_sources.append(
                {
                    "run": str(path),
                    "status": "available" if other_requests else "unavailable",
                    "paired_requests": len(other_requests),
                }
            )
    peer_intervals = {}
    for provider in {p.get("provider") for p in peers if p.get("provider")}:
        selected = [p for p in peers if p["provider"] == provider]
        peer_intervals[provider] = (
            sorted(p["start"] for p in selected),
            sorted(p["end"] for p in selected),
        )
    overlap = {}
    provider_groups = defaultdict(
        lambda: {
            name: []
            for name in ("overlap", "no_overlap", "provider_unavailable", "comparison_unavailable")
        }
    )
    if options.get("comparison_runs"):
        for role in latency:
            groups = {
                "overlap": [],
                "no_overlap": [],
                "provider_unavailable": [],
                "comparison_unavailable": [],
            }
            for call in requests:
                if call["role"] != role:
                    continue
                count = None
                if not call.get("provider"):
                    group = "provider_unavailable"
                else:
                    starts, ends = peer_intervals.get(call["provider"], ([], []))
                    count = bisect_left(starts, call["end"]) - bisect_right(ends, call["start"])
                    group = (
                        "overlap"
                        if count > 0
                        else "comparison_unavailable"
                        if not comparison_sources
                        or any(s["status"] == "unavailable" for s in comparison_sources)
                        else "no_overlap"
                    )
                call.update(other_run_overlap=count, overlap_group=group)
                groups[group].append(call["seconds"])
                provider_groups[call.get("provider") or "unknown"][group].append(call["seconds"])
            overlap[role] = {name: summary(values) for name, values in groups.items()}
    errors = defaultdict(list)
    host_errors = []
    for error in native["errors"]:
        if error["error"].startswith("Harness provider budget or deadline exhausted"):
            host_errors.append(error)
        else:
            errors[error_category(error["error"])].append(error)
    error_groups = []
    for category, items in errors.items():
        times = sorted(e["timestamp"] for e in items if e.get("timestamp"))
        error_groups.append(
            {
                "category": category,
                "count": len(items),
                "first": times[0] if times else None,
                "last": times[-1] if times else None,
                "evidence": items,
            }
        )
    all_requests = requests + native["unpaired_starts"]
    counts = Counter(
        c["experiment"]
        for c in all_requests
        if c["experiment"] is not None and c["role"] in {"worker", "experiment_reviewer"}
    )
    denominator = len(all_requests)
    events = list(mechanical.records(run / "events.jsonl", cache))
    active, interrupts = set(), []
    for line, event in events:
        if event.get("type") in {"assumption_start", "experiment_dispatch"}:
            active.add(event.get("experiment"))
        elif event.get("type") == "assumption_end" and event.get("status") != "error":
            active.discard(event.get("experiment"))
        elif event.get("type") == "run_interrupt":
            interrupts.append(
                {
                    **event,
                    "line": line,
                    "unfinished_experiments": sorted(n for n in active if n is not None),
                    "unfinished_source": "dispatch_or_assumption_events",
                }
            )
    state = mechanical.read(run / "result.json") or mechanical.read(run / "state.json")
    pending = [e["number"] for e in state.get("pending_experiments", [])]
    if interrupts:
        unfinished = interrupts[-1]["unfinished_experiments"]
        if not unfinished:
            interrupts[-1].update(unfinished_experiments=pending, unfinished_source="state_pending")
        elif state.get("planner_mode") == "rolling" and set(pending) - set(unfinished):
            interrupts[-1].update(
                unfinished_experiments=sorted(set(unfinished).union(pending)),
                unfinished_source="dispatch_or_assumption_events_and_state_pending",
            )
    calls = tool_calls(run, cache)
    jobs = Counter()
    waiting = defaultdict(
        lambda: {
            "sleep_bash_calls": 0,
            "sleep_seconds": 0.0,
            "sleep_duration_unavailable": 0,
            "sleep_prefix_bash_calls": 0,
            "sleep_prefix_seconds": 0.0,
            "sleep_evidence": [],
        }
    )
    all_gpu = Counter()
    for call in calls:
        experiment = call.get("experiment")
        args = call["arguments"]
        tool = call["tool"]
        job_id = args.get("job_id")
        if tool == "gpu_status" and "job_id" not in args:
            all_gpu[experiment] += 1
        elif isinstance(job_id, str) and job_id and (
            tool == "gpu_status" or (tool == "bash_jobs" and args.get("action") == "status")
        ):
            launch = None if tool == "gpu_status" else call.get("launch")
            jobs[(experiment, call["instance"], launch, job_id, tool)] += 1
        if call["tool"] == "bash" and re.search(r"\bsleep\s+", args.get("command", "")):
            group = waiting[experiment]
            group["sleep_bash_calls"] += 1
            group["sleep_seconds"] += call.get("duration_seconds") or 0
            group["sleep_duration_unavailable"] += call.get("duration_seconds") is None
            group["sleep_evidence"].append(call)
            if re.match(r"^\s*sleep\b", args.get("command", "")):
                group["sleep_prefix_bash_calls"] += 1
                group["sleep_prefix_seconds"] += call.get("duration_seconds") or 0
    experiments = []
    for n in sorted(
        set(waiting) | set(all_gpu) | {key[0] for key in jobs},
        key=lambda n: -1 if n is None else n,
    ):
        selected = [
            {"instance": key[1], "launch": key[2], "job_id": key[3], "tool": key[4],
             "status_calls": count}
            for key, count in jobs.items()
            if key[0] == n
        ]
        experiments.append(
            {
                "number": n,
                **waiting[n],
                "jobs": selected,
                "all_gpu_status_calls": all_gpu[n],
                "max_job_status_calls": max((j["status_calls"] for j in selected), default=0),
            }
        )
    return {
        "model_latency": {
            "status": "available" if requests else "unavailable",
            "roles": latency,
            "comparison_runs": options.get("comparison_runs", []),
            "comparison_sources": comparison_sources,
            "overlap_by_role": overlap,
            "overlap_by_provider": {
                provider: {name: summary(values) for name, values in groups.items()}
                for provider, groups in provider_groups.items()
            },
            "requests": requests,
            "unpaired_starts": native["unpaired_starts"],
            "note": "Native research_model_call start/end, including failed requests; "
            "unpaired starts excluded. Includes provider wait/decode, excludes tools. "
            "p90 uses sorted[round((n-1)*0.9)]. Strict interval overlap, same provider only; "
            "an association, not a causal queue estimate. Missing peer native records are "
            "comparison_unavailable, not evidence of no overlap.",
        },
        "anomalies": {
            "interruptions": interrupts,
            "memory_guard": {
                "events": sum(e.get("type") == "memory_guard" for _, e in events),
                "killed": sum(
                    e.get("type") == "memory_guard" and bool(e.get("killed")) for _, e in events
                ),
                "delivered": sum(
                    e.get("type") == "memory_guard" and bool(e.get("delivered")) for _, e in events
                ),
            },
            "pending_experiments": pending,
            "interrupt_status": "recorded"
            if interrupts
            else "unavailable"
            if state.get("status") == "interrupted"
            else "none_recorded",
            "provider_errors": error_groups,
            "host_errors": host_errors,
            "provider_error_source": "native assistant stopReason=error, "
            "excluding host budget exhaustion",
            "native_status": "available" if all_requests else "unavailable",
            "request_denominator": denominator,
            "attributed_request_denominator": sum(counts.values()),
            "top_experiments": [
                {
                    "number": n,
                    "requests": count,
                    "share_of_all_requests": count / denominator if denominator else None,
                }
                for n, count in counts.most_common(5)
            ],
        },
        "waiting": {
            "status": "available" if calls else "unavailable",
            "experiments": experiments,
            "max_job_status_calls": max(jobs.values(), default=0),
            "all_gpu_status_calls": sum(all_gpu.values()),
            "sleep_bash_calls": sum(e["sleep_bash_calls"] for e in experiments),
            "sleep_seconds": sum(e["sleep_seconds"] for e in experiments),
            "sleep_duration_unavailable": sum(e["sleep_duration_unavailable"] for e in experiments),
            "sleep_prefix_bash_calls": sum(e["sleep_prefix_bash_calls"] for e in experiments),
            "sleep_prefix_seconds": sum(e["sleep_prefix_seconds"] for e in experiments),
            "note": "sleep_seconds sums tool durationMs, not literal sleep seconds or "
            "independent wall time; asynchronous acknowledgements may end early.",
        },
        "background_bash": background_bash(
            run, calls, set(latency) | {c["role"] for c in calls}, cache
        ),
        "role_boundaries": boundaries(calls),
    }


def markdown(report: dict) -> list[str]:
    latency = report["model_latency"]
    lines = [
        "",
        "## Native model latency",
        "",
        latency["note"],
        f"Status: {latency['status']}",
        "",
        "| Role | n | Mean s | Median s | p90 s | Max s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role, row in latency["roles"].items():
        lines.append(
            "| "
            + role
            + " | "
            + " | ".join(str(row[k]) for k in ("n", "mean", "median", "p90", "max"))
            + " |"
        )
    lines += [
        "",
        f"Same-provider peer overlap by role: {latency['overlap_by_role']}",
        f"Same-provider peer overlap pooled by provider: {latency['overlap_by_provider']}",
        f"Unpaired starts: {len(latency['unpaired_starts'])}.",
        "",
        "## Interruptions and anomalies",
        "",
    ]
    anomalies = report["anomalies"]
    lines += [
        f"Interrupt status: {anomalies['interrupt_status']}",
        f"Memory guard: {anomalies['memory_guard']}",
        *[str(e) for e in anomalies["interruptions"]],
        *[f"Host error: {e['error']} ({e['timestamp']})" for e in anomalies["host_errors"]],
        *[
            f"{e['category']}: {e['count']}; first={e['first']}; last={e['last']}"
            for e in anomalies["provider_errors"]
        ],
        f"Top experiments (denominator={anomalies['request_denominator']} all native starts): "
        f"{anomalies['top_experiments']}",
        "",
        "## Waiting / polling",
        "",
        report["waiting"]["note"],
        f"Status: {report['waiting']['status']}; "
        f"max same-job status={report['waiting']['max_job_status_calls']}; "
        f"all-GPU status calls={report['waiting']['all_gpu_status_calls']}; "
        f"sleep bash={report['waiting']['sleep_bash_calls']}, "
        f"tool seconds={report['waiting']['sleep_seconds']}",
    ]
    for e in report["waiting"]["experiments"]:
        lines.append(
            f"- Experiment {e['number']}: max status={e['max_job_status_calls']}; "
            f"sleep bash={e['sleep_bash_calls']}; tool seconds={e['sleep_seconds']}"
        )
    background = report["background_bash"]
    lines += [
        "",
        "## Background bash jobs",
        "",
        background["note"],
        f"Status: {background['status']}",
        "",
        "| Role | Started | Completed | Failed | Cancelled | Outcome unavailable |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role, row in background["roles"].items():
        lines.append(
            f"| {role} | {row['started']} | {row['completed']} | {row['failed']} | "
            f"{row['cancelled']} | {row['outcome_unavailable']} |"
        )
    lines += ["", "## Role boundaries", "", report["role_boundaries"]["note"]]
    for role, data in report["role_boundaries"]["roles"].items():
        lines.append(
            f"- {role}: /opt/harness calls={data['harness_access_calls']}/{data['tool_calls']}; "
            f"outside literal write calls={data['outside_write_calls']}/{data['tool_calls']}; "
            f"evidence in role_boundaries.roles.{role}.outside_writes"
        )
    return lines
