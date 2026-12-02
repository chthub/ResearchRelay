"""Built-in, read-only audit of stored run evidence."""

from __future__ import annotations

import json
import posixpath
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .events import event_intervals, intervals_summary, seconds
from .requests import read_request
from .runfiles import (
    UsageCollector,
    experiment_number,
    lineage_runs,
    mount_snapshots,
    read_json,
    read_jsonl,
    session_files,
    trajectory_calls,
)


def _native_evidence(run, resumed, models, available, lifecycle, warnings):
    """Enrich the request rows and collect the other native evidence in one pass."""
    seen = set()
    starts, completed = [], []
    terminal = defaultdict(set)
    for path in sorted(session_files(run)):
        instance = path.parent.name
        if instance in {"planner", "finish_reviewer"}:
            role, experiment = instance, None
        elif re.fullmatch(r"worker_reviewer\d+-(worker|reviewer)", instance):
            role = "worker" if instance.endswith("-worker") else "experiment_reviewer"
            experiment = experiment_number(instance)
        else:
            continue
        config = read_json(run / "agents" / instance / "host/role.json", strict=True)
        identity, cwd, provider = str(path), None, config.get("provider")
        for line, entry in read_jsonl(path, strict=True, warnings=warnings):
            kind = entry.get("type")
            custom = entry.get("customType")
            if kind == "session":
                identity = (entry.get("id"), entry.get("timestamp"), entry.get("cwd"))
                cwd = entry.get("cwd")
            if kind == "model_change":
                provider = entry.get("provider")
            key = (identity, entry.get("id") or json.dumps(entry, sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            message = entry.get("message", {})
            available[role].update(t["name"] for t in message.get("toolsAdded", []))
            if kind == "compaction":
                lifecycle["compactions"].append(
                    {
                        "run": str(run),
                        "instance": instance,
                        "role": role,
                        "line": line,
                        "identity": list(key),
                        "tokens_before": entry.get("tokensBefore"),
                    }
                )
            if kind == "custom_message" and custom == "async_bash_result":
                details = entry.get("details") or {}
                state = details.get("state")
                if state in ("completed", "failed", "cancelled"):
                    terminal[(instance, details.get("job_id"))].add(state)
            if custom != "research_model_call" or not entry.get("timestamp"):
                continue
            data = entry.get("data", {})
            call_id = data.get("call_id")
            request_key = (data.get("instance_id", instance), call_id)
            if "instance_id" not in data and request_key not in models:
                request_key = (str(identity), call_id)
            if resumed and not models.get(request_key, {}).get("rpc_started"):
                continue  # A resumed native session can contain the source's requests.
            request = models.setdefault(request_key, {})
            start = request.get("native_start")
            if data.get("phase") == "start" and start is None:
                request["native_start"] = {
                    "role": role,
                    "instance": instance,
                    "experiment": experiment,
                    "provider": provider,
                    "cwd": cwd,
                    "file": str(path),
                    "line": line,
                    "session": str(identity),
                    "call_id": call_id,
                    "start": seconds(entry["timestamp"]),
                    "timestamp": entry["timestamp"],
                }
                starts.append(request)
            elif data.get("phase") == "end" and start and "native_end" not in request:
                end = seconds(entry["timestamp"])
                request["native_end"] = {
                    **start,
                    "end": end,
                    "seconds": end - start["start"],
                    "outcome": data.get("outcome"),
                    "provider": data.get("provider") or start.get("provider"),
                }
                completed.append(request)
    return (
        [r["native_end"] for r in completed],
        [r["native_start"] for r in starts if "native_end" not in r],
        terminal,
    )


def _trajectory_evidence(run, usage, lifecycle, available, warnings):
    corrections = Counter(e.get("instance") for e in lifecycle["format_corrections"])
    instances, calls, errors = [], [], []
    launches: Counter = Counter()
    for agent in sorted((run / "agents").glob("*")):
        config = read_json(agent / "host/role.json", strict=True)
        role = config.get("role", "unknown")
        request = read_request(agent / "host/request.jsonl")
        experiment = request.get("number")
        proc = {
            "instance": agent.name,
            "role": role,
            "experiment": experiment,
            "format_corrections": corrections[agent.name],
            "first": None,
            "last": None,
        }

        def observe(line, event):
            record = usage.observe(agent, role, request, event)
            entry = event.get("entry", {})
            if stamp := entry.get("timestamp"):
                t = seconds(stamp)
                proc["first"] = min(proc["first"] or t, t)
                proc["last"] = max(proc["last"] or t, t)
            if record is not None:
                data = entry.get("data", {})
                if data.get("phase") == "start":
                    record.setdefault("rpc_started", agent.name)
                elif data.get("phase") == "end":
                    record.setdefault("rpc_ended", (agent.name, data.get("outcome", "unknown")))
            kind = event.get("type")
            if kind == "role_launch":
                launches[agent.name] += 1
            elif kind in {"auto_retry_start", "auto_retry_end"}:
                lifecycle["auto_retries"].append(
                    {"run": str(run), "instance": agent.name, "role": role, "line": line, **event}
                )
            elif kind == "message_end":
                message = event.get("message", {})
                available[role].update(t["name"] for t in message.get("toolsAdded", []))
                if message.get("role") == "assistant" and message.get("stopReason") == "error":
                    milliseconds = message.get("timestamp")
                    errors.append(
                        {
                            "instance": agent.name,
                            "role": role,
                            "experiment": experiment,
                            "provider": message.get("provider") or config.get("provider"),
                            "file": str(agent / "logs/trajectory.jsonl"),
                            "line": line,
                            "timestamp": datetime.fromtimestamp(
                                milliseconds / 1000, timezone.utc
                            ).isoformat()
                            if milliseconds is not None
                            else None,
                            "error": message.get("errorMessage", "unknown"),
                        }
                    )

        calls.extend(trajectory_calls(agent, role, request, observe=observe, warnings=warnings))
        instances.append(proc)
    return instances, calls, errors, launches


def _outcomes(row):
    row["success"] = row["outcomes"].get("success", 0)
    row["failed"] = sum(row["outcomes"].values()) - row["success"]
    row["unfinished_requests"] = row["requests"] - sum(row["outcomes"].values())


def _count_roles(instances, models, tool_rows, lifecycle):
    def counts():
        return {
            "requests": 0,
            "outcomes": Counter(),
            "tools": Counter(),
            "errors": Counter(),
            "expected_nonzero": 0,
            "auto_retry_start": 0,
            "auto_retry_end": 0,
            "format_corrections": 0,
        }

    roles = defaultdict(lambda: {**counts(), "compactions": 0})
    by_instance = {p["instance"]: p for p in instances}
    for proc in instances:
        proc.update({**counts(), **proc})
    for request in models.values():
        if "rpc_started" in request:
            by_instance[request["rpc_started"]]["requests"] += 1
        if "rpc_ended" in request:
            instance, outcome = request["rpc_ended"]
            by_instance[instance]["outcomes"][outcome] += 1
    for call, end_line in tool_rows:
        if end_line is None:
            continue
        proc = by_instance[call["instance"]]
        tool = call["tool"]
        proc["tools"][tool] += 1
        if call["is_error"]:
            proc["errors"][tool] += 1
        proc["expected_nonzero"] += call["expected_nonzero"]
    for retry in lifecycle["auto_retries"]:
        by_instance[retry["instance"]][retry["type"]] += 1
    for proc in instances:
        proc["timing_source"] = (
            "trajectory_timestamp" if proc["first"] is not None else "unavailable"
        )
        proc["tool_calls"] = sum(proc["tools"].values())
        proc["isError"] = sum(proc["errors"].values())
        _outcomes(proc)
        group = roles[proc["role"]]
        for key in ("outcomes", "tools", "errors"):
            group[key].update(proc[key])
        for key in (
            "requests",
            "expected_nonzero",
            "auto_retry_start",
            "auto_retry_end",
            "format_corrections",
        ):
            group[key] += proc[key]
    for compaction in lifecycle["compactions"]:
        roles[compaction["role"]]["compactions"] += 1
    for group in roles.values():
        _outcomes(group)
    return dict(roles)


def _tool_review(report, tool_rows, available, launches, sleep):
    groups = defaultdict(lambda: {"queries": Counter(), "bash_jobs": Counter(), "repeats": []})
    queries = defaultdict(list)
    by_instance = defaultdict(list)
    for call, end_line in tool_rows:
        if end_line is not None:
            by_instance[call["instance"]].append((end_line, call))
    for calls in by_instance.values():
        for line, call in sorted(calls, key=lambda pair: pair[0]):
            role, tool, args = call["role"], call["tool"], call["arguments"]
            group = groups[role]
            if tool == "bash_jobs":
                group["bash_jobs"][args.get("action", "unknown")] += 1
            if tool in {
                "read",
                "bash",
                "bash_jobs",
                "web_search",
                "fetch_content",
                "get_search_content",
            } or tool.startswith("lsp_"):
                group["queries"][tool] += 1
                signature = (
                    role,
                    call["instance"],
                    call["launch"],
                    tool,
                    json.dumps(args, sort_keys=True),
                )
                queries[signature].append(
                    {
                        "line": line,
                        "is_error": call["is_error"],
                        "expected_nonzero": call["expected_nonzero"],
                    }
                )
    for (role, instance, _, tool, signature), events in queries.items():
        if len(events) > 1:
            groups[role]["repeats"].append(
                {
                    "instance": instance,
                    "tool": tool,
                    "query_excerpt": signature[:400],
                    "calls": len(events),
                    "extra_calls": len(events) - 1,
                    "events": events,
                }
            )
    tables = {}
    denominator = sum(e["number"] != 0 for e in report["experiments"])
    for role, data in report["roles"].items():
        instances = [p["instance"] for p in report["instances"] if p["role"] == role]
        group = groups[role]
        repeats = group["repeats"]
        tables[role] = {
            "instances": len(instances),
            "role_launches": sum(launches[i] for i in instances),
            "experiment_denominator": denominator,
            "tools": data["tools"],
            "errors": data["errors"],
            "expected_nonzero": data["expected_nonzero"],
            "tool_call_denominator": sum(data["tools"].values()),
            "bash_jobs": dict(group["bash_jobs"]),
            "query_denominator": sum(group["queries"].values()),
            "queries": dict(group["queries"]),
            "repeated_queries": repeats,
            "repeat_extra_calls": sum(r["extra_calls"] for r in repeats),
            "available_tools": sorted(available[role]),
            "unused_tools": sorted(available[role] - set(data["tools"])),
            "availability_status": "recorded" if available[role] else "unknown",
            "sleep_bash_calls": sleep[role]["calls"],
            "sleep_seconds": sleep[role]["seconds"] or 0.0,
        }
    return tables


def _mount_check(run, report, private_paths):
    mounts = mount_snapshots(run)
    violations = []
    for entry in mounts:
        for mount in entry["paths"]:
            if not mount.get("source"):
                continue
            source = Path(mount["source"]).resolve()
            for private in private_paths:
                forbidden = Path(private).resolve()
                if (
                    source == forbidden
                    or forbidden in source.parents
                    or source in forbidden.parents
                ):
                    violations.append(
                        {
                            "instance": entry["instance"],
                            "role": entry["role"],
                            "mount": mount,
                            "private_path": private,
                        }
                    )
    return {
        "mounts": mounts,
        "private_mount_check": {
            "status": ("checked" if len(mounts) == len(report["instances"]) else "partial")
            if private_paths and mounts
            else "unknown",
            "private_paths": private_paths,
            "snapshot_denominator": len(mounts),
            "role_directory_denominator": len(report["instances"]),
            "violations": violations,
        },
    }


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p90": ordered[round((len(ordered) - 1) * 0.9)] if values else None,
        "max": max(values) if values else None,
    }


def background_bash(calls: list[dict], roles: set[str], terminal: dict) -> dict:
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
    for key, role in starts.items():
        row = counts[role]
        row["started"] += 1
        states = terminal.get(key, set())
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


def _closeout(state, roles, events, requests, unpaired, errors, tool_rows, terminal):
    grouped_errors = defaultdict(list)
    latency = {
        role: summary([c["seconds"] for c in requests if c["role"] == role])
        for role in sorted(set(roles) | {c["role"] for c in requests})
    }
    host_errors = []
    for error in errors:
        if error["error"].startswith("Harness provider budget or deadline exhausted"):
            host_errors.append(error)
        else:
            grouped_errors[error_category(error["error"])].append(error)
    error_groups = []
    for category, items in grouped_errors.items():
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
    all_requests = requests + unpaired
    counts = Counter(
        c["experiment"]
        for c in all_requests
        if c["experiment"] is not None and c["role"] in {"worker", "experiment_reviewer"}
    )
    denominator = len(all_requests)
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
    sleep = defaultdict(Counter)
    all_gpu = Counter()
    calls = [call for call, _ in tool_rows if call["line"] is not None]
    for call, end_line in tool_rows:
        tool, args = call["tool"], call["arguments"]
        command = args.get("command", "") if tool == "bash" else ""
        prefix = re.match(r"^\s*sleep\b", command)
        if prefix and end_line is not None:
            sleep[call["role"]]["calls"] += 1
            sleep[call["role"]]["seconds"] += call.get("duration_seconds") or 0
        if call["line"] is None:
            continue
        experiment = call.get("experiment")
        job_id = args.get("job_id")
        if tool == "gpu_status" and "job_id" not in args:
            all_gpu[experiment] += 1
        elif (
            isinstance(job_id, str)
            and job_id
            and (tool == "gpu_status" or (tool == "bash_jobs" and args.get("action") == "status"))
        ):
            launch = None if tool == "gpu_status" else call.get("launch")
            jobs[(experiment, call["instance"], launch, job_id, tool)] += 1
        if re.search(r"\bsleep\s+", command):
            group = waiting[experiment]
            group["sleep_bash_calls"] += 1
            group["sleep_seconds"] += call.get("duration_seconds") or 0
            group["sleep_duration_unavailable"] += call.get("duration_seconds") is None
            group["sleep_evidence"].append(call)
            if prefix:
                group["sleep_prefix_bash_calls"] += 1
                group["sleep_prefix_seconds"] += call.get("duration_seconds") or 0
    experiments = []
    for n in sorted(
        set(waiting) | set(all_gpu) | {key[0] for key in jobs},
        key=lambda n: -1 if n is None else n,
    ):
        selected = [
            {
                "instance": key[1],
                "launch": key[2],
                "job_id": key[3],
                "tool": key[4],
                "status_calls": count,
            }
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
            "requests": requests,
            "unpaired_starts": unpaired,
            "note": "Native research_model_call start/end, including failed requests; "
            "unpaired starts excluded. Includes provider wait/decode, excludes tools. "
            "p90 uses sorted[round((n-1)*0.9)].",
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
            calls, set(latency) | {c["role"] for c in calls}, terminal
        ),
        "role_boundaries": boundaries(calls),
    }, sleep


def _segment(run_dir: Path, out_dir: Path, private_paths: list[str]) -> dict:
    result = read_json(run_dir / "result.json", strict=True) or read_json(
        run_dir / "state.json", strict=True
    )
    candidates = ([result["baseline"]] if result.get("baseline") else []) + result.get(
        "history", []
    )
    known = {c["number"] for c in candidates}
    for pending in result.get("pending_experiments", []):
        if pending["number"] not in known:
            evaluation = read_json(
                run_dir / "work" / f"worker_reviewer{pending['number']}" / "evaluation.json",
                strict=True,
            )
            candidates.append(
                {**pending, "accepted": None, "evaluation": evaluation, "pending": True}
            )
    warnings: list[dict] = []
    events = list(read_jsonl(run_dir / "events.jsonl", strict=True, warnings=warnings))
    trail = [event for _, event in events]
    lifecycle = {
        "format_corrections": [
            {"run": str(run_dir), "line": line, **event, "reason": event.get("issue", "unknown")}
            for line, event in events
            if event.get("type") == "format_correction"
        ],
        "auto_retries": [],
        "compactions": [],
    }
    usage = UsageCollector(run_dir, trail)
    available = defaultdict(set)
    instances, calls, errors, launches = _trajectory_evidence(
        run_dir, usage, lifecycle, available, warnings
    )
    usage_report = usage.report()
    native, unpaired, background = _native_evidence(
        run_dir, result.get("continuation"), usage.calls, available, lifecycle, warnings
    )
    roles = _count_roles(instances, usage.calls, calls, lifecycle)
    intervals, executions = event_intervals(trail)
    stages = {
        name: {**intervals_summary(values), "source": "event_timestamp"}
        for name, values in intervals.items()
    }
    experiments = []
    for c in candidates:
        timings = [
            e
            for e in executions
            if e.get("experiment") == c["number"] and e.get("phase") != "delivery"
        ]
        experiments.append(
            {
                "number": c["number"],
                "score": c.get("evaluation", {}).get("score"),
                "accepted": c.get("accepted"),
                "pending": c.get("pending", False),
                "repair_rounds": c.get("attempt", 0),
                "evaluation_seconds": {
                    stage: (
                        sum(e["seconds"] for e in timings if e["stage"] == stage)
                        if any(e["stage"] == stage for e in timings)
                        else None
                    )
                    for stage in ("generation", "scoring")
                },
                "timing_records": timings,
            }
        )
    totals = {
        k: sum(r[k] for r in roles.values())
        for k in (
            "requests",
            "success",
            "failed",
            "unfinished_requests",
            "compactions",
            "auto_retry_start",
            "auto_retry_end",
            "format_corrections",
            "expected_nonzero",
        )
    }
    totals.update(
        instances=len(instances),
        tool_calls=sum(p["tool_calls"] for p in instances),
        tool_errors=sum(p["isError"] for p in instances),
    )
    report = {
        "status": result.get("status"),
        "totals": totals,
        "roles": roles,
        "instances": instances,
        "experiments": experiments,
        "stages": stages,
        "evaluations": executions,
        "warnings": warnings,
        "usage": usage_report,
        "timing_source": "event_timestamp" if intervals else "unavailable",
        "timing_note": (
            "Stage timing uses recorded event spans. Missing spans are unavailable. "
            "Overlapping stage totals are not additive."
        ),
    }
    closeout, sleep = _closeout(result, roles, events, native, unpaired, errors, calls, background)
    report.update(
        closeout,
        lifecycle=lifecycle,
        tool_review=_tool_review(report, calls, available, launches, sleep),
        formal_worker_retries=sum(e["repair_rounds"] or 0 for e in experiments if e["number"] != 0),
    )
    report.update(_mount_check(run_dir, report, private_paths))
    lines = [
        "# Generic run audit",
        "",
        f"Timing: `{report['timing_source']}`.",
        report["timing_note"],
        "",
        f"Requests: {totals['requests']} ({totals['success']} success, {totals['failed']} failed, "
        f"{totals['unfinished_requests']} unfinished). Tools: {totals['tool_calls']}; "
        f"Errors: {totals['tool_errors']}. Expected non-zero: {totals['expected_nonzero']}.",
        "",
        "| Experiment | Score | Accepted | Repairs | Generate s | Score s |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for e in experiments:
        lines.append(
            f"| {e['number']} | {e['score']} | {e['accepted']} | {e['repair_rounds']} | "
            + " | ".join(
                "unknown" if v is None else f"{v:.3f}" for v in e["evaluation_seconds"].values()
            )
            + " |"
        )
    lines += ["", "| Stage | Sum s | Union s | Peak | Source |", "|---|---:|---:|---:|---|"]
    for name, s in stages.items():
        lines.append(
            f"| {name} | {s['instance_seconds']:.3f} | {s['union_wall_seconds']:.3f} | "
            f"{s['peak_concurrency']} | {s['source']} |"
        )
    lines += usage_markdown(report["usage"])
    lines += _mechanical_markdown(report) + _closeout_markdown(report)
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return report


def usage_markdown(report: dict) -> list[str]:
    lines = ["", "## Tokens, cache and API-equivalent cost", "", report["note"], ""]
    for title, groups in (
        ("Total", {"all": report["totals"]}),
        ("Role", report["by_role"]),
        ("Experiment", report["by_experiment"]),
        ("Model", report["by_model"]),
    ):
        lines += [
            f"### {title}",
            "",
            "| Group | Requests | Usage / cost records | Input | Output | Cache read | "
            "Cache write | Reasoning | Cache read / all input | USD |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        for name, row in groups.items():
            t, cost = row["tokens"], row["cost_usd"]
            rate = (
                f"{100 * row['cache_hit_rate']:.2f}%"
                if row["cache_hit_rate"] is not None
                else "unknown"
            )
            usd = f"{cost['total']:.6f}" if cost is not None else "unknown"
            lines.append(
                f"| {name} | {row['requests']} | "
                f"{row['usage_requests']} / {row['cost_requests']} | "
                f"{t['input']} | {t['output']} | {t['cacheRead']} | "
                f"{t['cacheWrite']} | {t['reasoning']} | "
                f"{row['cache_hit_numerator']} / {row['cache_hit_denominator']} ({rate}) | {usd} |"
            )
        lines.append("")
    return lines


def combine(segments: list[tuple[Path, dict]]) -> dict:
    counts = Counter()
    tools = defaultdict(Counter)
    errors = defaultdict(Counter)
    role_counts = defaultdict(Counter)
    compactions = set()
    lifecycle = {"format_corrections": [], "auto_retries": [], "compactions": []}
    for _, report in segments:
        counts.update(report["totals"])
        for role, data in report["roles"].items():
            tools[role].update(data["tools"])
            errors[role].update(data["errors"])
            role_counts[role].update(
                {
                    k: data[k]
                    for k in (
                        "requests",
                        "success",
                        "failed",
                        "unfinished_requests",
                        "expected_nonzero",
                    )
                }
            )
        for key in ("format_corrections", "auto_retries"):
            lifecycle[key].extend(report["lifecycle"][key])
        for event in report["lifecycle"]["compactions"]:
            identity = json.dumps(event["identity"], sort_keys=True)
            if identity not in compactions:
                compactions.add(identity)
                lifecycle["compactions"].append(event)
    current, result = (
        segments[-1][0],
        read_json(segments[-1][0] / "result.json", strict=True)
        or read_json(segments[-1][0] / "state.json", strict=True),
    )
    runtime = read_json(current / "runtime-config.json", strict=True)
    counts["compactions"] = len(compactions)
    merged_tools = {}
    for role in role_counts:
        entries = [r["tool_review"][role] for _, r in segments if role in r["tool_review"]]
        available = set().union(*(set(e["available_tools"]) for e in entries))
        queries, jobs = Counter(), Counter()
        for entry in entries:
            queries.update(entry["queries"])
            jobs.update(entry["bash_jobs"])
        merged_tools[role] = {
            "instances": sum(e["instances"] for e in entries),
            "role_launches": sum(e["role_launches"] for e in entries),
            "experiment_denominator": len(
                [e for e in segments[-1][1]["experiments"] if e["number"]]
            ),
            "tool_call_denominator": sum(tools[role].values()),
            "tools": dict(tools[role]),
            "errors": dict(errors[role]),
            "expected_nonzero": role_counts[role]["expected_nonzero"],
            "bash_jobs": dict(jobs),
            "queries": dict(queries),
            "query_denominator": sum(queries.values()),
            "repeat_extra_calls": sum(e["repeat_extra_calls"] for e in entries),
            "repeated_queries": [q for e in entries for q in e["repeated_queries"]],
            "available_tools": sorted(available),
            "unused_tools": sorted(available - set(tools[role])),
            "sleep_bash_calls": sum(e["sleep_bash_calls"] for e in entries),
            "sleep_seconds": sum(e["sleep_seconds"] for e in entries),
        }
    gaps = []
    for (previous, _), (following, _) in zip(segments, segments[1:]):
        end_file = previous / "result.json"
        start_file = following / "runtime-config.json"
        known = end_file.exists() and start_file.exists()
        gaps.append(
            {
                "source": str(previous),
                "resumed": str(following),
                "seconds": max(0, start_file.stat().st_mtime - end_file.stat().st_mtime)
                if known
                else None,
                "timing_source": "file_mtime_estimate" if known else "unknown",
            }
        )
    return {
        **counts,
        "active_time_budget_seconds": result.get("effective_seconds"),
        "time_extensions": result.get("time_extensions"),
        "model_call_budget": runtime.get("model_calls"),
        "recorded_model_calls": result.get("model_calls"),
        "request_count_matches_state": counts["requests"] == result.get("model_calls")
        if "model_calls" in result
        else None,
        "roles": {
            role: {**values, "tools": dict(tools[role]), "errors": dict(errors[role])}
            for role, values in role_counts.items()
        },
        "segments": [
            {"run": str(path), "totals": report["totals"], "tool_review": report["tool_review"]}
            for path, report in segments
        ],
        "lifecycle": lifecycle,
        "tool_review": merged_tools,
        "role_launches": sum(e["role_launches"] for e in merged_tools.values()),
        "formal_worker_retries": segments[-1][1]["formal_worker_retries"],
        "interruption_gaps": gaps,
        "note": "Totals sum segment RPC completions; native compactions deduplicated "
        "across sources. "
        "Downtime is an mtime estimate; an optional scheduler plugin can supply job boundaries.",
    }


def _mechanical_markdown(report: dict) -> list[str]:
    lines = [
        "",
        "## Mechanical closeout",
        "",
        f"Formal worker retries: {report['formal_worker_retries']}.",
        f"Private mounts: {report['private_mount_check']['status']}.",
        "",
        "| Role | Tools / directories / launches / experiments | Errors | Expected non-zero | "
        "bash_jobs | Repeated queries / queries | Unused |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for role, row in report["tool_review"].items():
        lines.append(
            f"| {role} | {row['tool_call_denominator']} / {row['instances']} / "
            f"{row['role_launches']} / {row['experiment_denominator']} | "
            f"{sum(row['errors'].values())} | {row['expected_nonzero']} | {row['bash_jobs']} | "
            f"{row['repeat_extra_calls']} / {row['query_denominator']} | {row['unused_tools']} |"
        )
    return lines


def _closeout_markdown(report: dict) -> list[str]:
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


def audit(
    run_dir: Path,
    out_dir: Path,
    *,
    private_paths: list[str] | None = None,
) -> dict:
    """Current-segment fields stay compatible; accounting adds continuation totals."""
    segments = []
    run_dir = run_dir.resolve()
    for index, source in enumerate([*reversed(lineage_runs(run_dir)), run_dir]):
        destination = out_dir if source == run_dir else out_dir / "continuation" / str(index)
        destination.mkdir(parents=True, exist_ok=True)
        report = _segment(source, destination, private_paths or [])
        if source != run_dir:
            (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        segments.append((source, report))
    report = segments[-1][1]
    report["accounting"] = combine(segments)
    report["warnings"].extend(w for _, segment in segments[:-1] for w in segment["warnings"])
    with (out_dir / "report.md").open("a") as stream:
        accounting = report["accounting"]
        stream.write(
            f"\nCumulative requests: {accounting['requests']} / "
            f"{accounting['model_call_budget']}; "
            f"success={accounting['success']}, failed={accounting['failed']}, "
            f"unfinished={accounting['unfinished_requests']}.\n"
        )
        stream.write(f"Interruption gaps: {accounting['interruption_gaps']}.\n")
        if report["warnings"]:
            stream.write(f"Warnings: {report['warnings']}.\n")
    return report
