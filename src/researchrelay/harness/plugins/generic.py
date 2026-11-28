"""Audit stored lifecycle, accounting and tool evidence without executing candidates."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import closeout, mechanical
from .usage import UsageCollector
from .usage import markdown as usage_markdown


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def records(path: Path, cache: dict | None = None):
    for _, record in mechanical.records(path, cache):
        yield record


def seconds(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def intervals_summary(intervals: list[tuple[float, float]]) -> dict:
    merged: list[list[float]] = []
    points = []
    for start, end in sorted(intervals):
        if end < start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
        if end > start:
            points.extend([(start, 1), (end, -1)])
    active = peak = 0
    for _, delta in sorted(points):  # Ends precede starts at a shared boundary.
        active += delta
        peak = max(peak, active)
    return {
        "instance_seconds": sum(b - a for a, b in intervals if b >= a),
        "union_wall_seconds": sum(b - a for a, b in merged),
        "peak_concurrency": peak,
        "intervals": len(intervals),
    }


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if c.get("type") == "text")


def _agents(
    run: Path, usage: UsageCollector, record_cache: dict
) -> tuple[list[dict], dict, list[dict]]:
    instances = []
    roles: dict[str, Any] = defaultdict(
        lambda: {
            "requests": 0,
            "outcomes": Counter(),
            "tools": Counter(),
            "errors": Counter(),
            "auto_retry_start": 0,
            "auto_retry_end": 0,
            "compactions": 0,
            "format_corrections": 0,
        }
    )
    native_seen = set()
    model_seen = set()
    tool_seen = set()
    for agent in sorted((run / "agents").glob("*")):
        role = read(agent / "host/role.json").get("role", agent.name.rsplit("_", 1)[0])
        req = mechanical.request(agent)
        proc: dict[str, Any] = {
            "instance": agent.name,
            "role": role,
            "experiment": req.get("number"),
            "requests": 0,
            "outcomes": Counter(),
            "tools": Counter(),
            "errors": Counter(),
            "auto_retry_start": 0,
            "auto_retry_end": 0,
            "format_corrections": 0,
            "first": None,
            "last": None,
        }
        log = agent / "logs/trajectory.jsonl"
        launch_id = None
        for line, event in enumerate(records(log, record_cache), 1):
            usage.observe(agent, role, req, event, line)
            if event.get("type") == "role_launch":
                launch_id = event.get("instance_id")
            entry = event.get("entry", {})
            stamp = entry.get("timestamp")
            if stamp:
                t = seconds(stamp)
                proc["first"] = min(proc["first"] or t, t)
                proc["last"] = max(proc["last"] or t, t)
            if entry.get("customType") == "research_model_call":
                d = entry.get("data", {})
                key = (d.get("instance_id"), d.get("call_id"), d.get("phase"))
                if key not in model_seen:
                    model_seen.add(key)
                    if d.get("phase") == "start":
                        proc["requests"] += 1
                    elif d.get("phase") == "end":
                        proc["outcomes"][d.get("outcome", "unknown")] += 1
            kind = event.get("type")
            if kind in {"auto_retry_start", "auto_retry_end"}:
                proc[kind] += 1
            if kind == "message_end" and event.get("message", {}).get("role") == "user":
                if _text(event["message"].get("content")).startswith(
                    "FORMAT/OUTPUT CORRECTION ONLY"
                ):
                    proc["format_corrections"] += 1
            if kind == "tool_execution_end":
                key = (agent.name, launch_id, event.get("toolCallId"))
                if key not in tool_seen:
                    tool_seen.add(key)
                    tool = event.get("toolName", "unknown")
                    proc["tools"][tool] += 1
                    if event.get("isError"):
                        proc["errors"][tool] += 1
        if proc["first"] is None and log.is_file():
            role_file = agent / "host/role.json"
            proc["first"] = (role_file if role_file.exists() else log).stat().st_mtime
            proc["last"] = log.stat().st_mtime
            proc["timing_source"] = "file_mtime"
        else:
            proc["timing_source"] = "trajectory_timestamp"
        # Planner/reviewer native histories can be copied to several instances.
        for native in sorted((agent / "pi-home/sessions").glob("*.jsonl")):
            identity = None
            for e in records(native, record_cache):
                if e.get("type") == "session":
                    identity = (e.get("id"), e.get("timestamp"), e.get("cwd"))
                if mechanical.native_role(native, e, role) != role:
                    continue
                key = (identity, e.get("id") or json.dumps(e, sort_keys=True))
                if key in native_seen:
                    continue
                native_seen.add(key)
                if e.get("type") == "compaction":
                    roles[role]["compactions"] += 1
        proc["tool_calls"] = sum(proc["tools"].values())
        proc["isError"] = sum(proc["errors"].values())
        proc["success"] = proc["outcomes"].get("success", 0)
        proc["failed"] = sum(proc["outcomes"].values()) - proc["success"]
        proc["unfinished_requests"] = proc["requests"] - sum(proc["outcomes"].values())
        instances.append(proc)
        for k in ("requests", "auto_retry_start", "auto_retry_end", "format_corrections"):
            roles[role][k] += proc[k]
        for k in ("outcomes", "tools", "errors"):
            roles[role][k].update(proc[k])
    for r in roles.values():
        r["success"] = r["outcomes"].get("success", 0)
        r["failed"] = sum(r["outcomes"].values()) - r["success"]
        r["unfinished_requests"] = r["requests"] - sum(r["outcomes"].values())
    return instances, dict(roles), []


def _event_intervals(events: list[dict]) -> tuple[dict, list[dict]]:
    starts: dict[tuple, list[dict]] = defaultdict(list)
    intervals: dict[str, list] = defaultdict(list)
    executions = []
    for e in events:
        kind = e.get("type", "")
        if not e.get("timestamp") or not kind.endswith(("_start", "_end")):
            continue
        stage, boundary = kind.rsplit("_", 1)
        phase = e.get("phase") if e.get("phase") in {"development", "delivery"} else None
        key = (stage, e.get("experiment"), e.get("attempt"), phase)
        if boundary == "start":
            starts[key].append(e)
        elif starts[key]:
            start = starts[key].pop(0)
            a, b = seconds(start["timestamp"]), seconds(e["timestamp"])
            intervals[stage].append((a, b))
            if stage in {"generation", "scoring"}:
                executions.append(
                    {
                        **e,
                        "stage": stage,
                        "seconds": b - a,
                        "source": "event_timestamp",
                        "start": a,
                        "end": b,
                    }
                )
    return intervals, executions


def _legacy_evaluations(run: Path, candidates: list[dict]) -> list[dict]:
    executions = []
    generations = []
    for directory in sorted(
        (run / "evaluations").glob("execution_*"), key=lambda p: int(p.name.split("_")[-1])
    ):
        request = directory / "request/request.json"
        if not request.is_file():
            continue
        req = read(request)
        result = directory / "work/result.json"
        stage = "scoring" if result.is_file() else "generation"
        files = list((directory / "work/output").rglob("*")) if stage == "generation" else [result]
        files = [p for p in files if p.is_file()]
        if not files and req.get("phase") == "delivery":
            files = [p for p in (run / "delivery").rglob("*") if p.is_file()]
        if not files:
            continue
        start, end = request.stat().st_mtime, max(p.stat().st_mtime for p in files)
        item = {
            "execution": directory.name,
            "stage": stage,
            "phase": req.get("phase"),
            "start": start,
            "end": end,
            "seconds": end - start,
            "source": "file_mtime",
            "experiment": None,
            "attribution": "unknown",
        }
        if stage == "scoring":
            actual = read(result)
            matches = [c["number"] for c in candidates if c.get("evaluation") == actual]
            if len(matches) == 1:
                item.update(experiment=matches[0], attribution="exact_stored_evaluation")
            # No candidate or truth is executed/read. Old runs have no execution binding.
            prior = [g for g in generations if g["end"] <= start and g["experiment"] is None]
            if prior:
                previous = max(prior, key=lambda g: g["end"])
                previous.update(
                    experiment=item["experiment"],
                    attribution="inferred_latest_completed_generation",
                )
        elif req.get("phase") == "development":
            generations.append(item)
        executions.append(item)
    return executions


def _segment(run_dir: Path, out_dir: Path, record_cache: dict) -> dict:
    result = read(run_dir / "result.json") or read(run_dir / "state.json")
    candidates = ([result["baseline"]] if result.get("baseline") else []) + result.get(
        "history", []
    )
    known = {c["number"] for c in candidates}
    for pending in result.get("pending_experiments", []):
        if pending["number"] not in known:
            evaluation = read(
                run_dir / "work" / f"worker_reviewer{pending['number']}" / "evaluation.json"
            )
            candidates.append(
                {**pending, "accepted": None, "evaluation": evaluation, "pending": True}
            )
    events = list(records(run_dir / "events.jsonl", record_cache))
    usage = UsageCollector(run_dir, events)
    instances, roles, warnings = _agents(run_dir, usage, record_cache)
    intervals, executions = _event_intervals(events)
    has_events = bool(intervals)
    stages = {
        name: {**intervals_summary(values), "source": "event_timestamp"}
        for name, values in intervals.items()
    }
    if not has_events:
        executions = _legacy_evaluations(run_dir, candidates)
        by_role = defaultdict(list)
        by_experiment = defaultdict(list)
        for p in instances:
            if p["first"] is not None and p["last"] is not None:
                by_role[p["role"]].append((p["first"], p["last"]))
                if p["experiment"] is not None and p["role"] in {"worker", "experiment_reviewer"}:
                    by_experiment[p["experiment"]].append((p["first"], p["last"]))
        for name, values in by_role.items():
            stages[name] = {**intervals_summary(values), "source": "trajectory_timestamp_or_mtime"}
        stages["assumption"] = {
            **intervals_summary(
                [(min(a for a, _ in v), max(b for _, b in v)) for v in by_experiment.values()]
            ),
            "source": "trajectory_timestamp_or_mtime",
            "estimated": True,
        }
    for stage in ("generation", "scoring"):
        if stage not in stages:
            selected = [e for e in executions if e["stage"] == stage]
            stages[stage] = {
                **intervals_summary([(e["start"], e["end"]) for e in selected]),
                "source": "file_mtime",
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
                "repair_rounds": c.get("attempt", c.get("repair_round", 0)),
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
    # New events are authoritative for corrections (legacy fallback uses RPC user messages).
    if any(e.get("type") == "format_correction" for e in events):
        for role, stats in roles.items():
            stats["format_corrections"] = sum(
                e.get("type") == "format_correction" and e.get("role") == role for e in events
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
        "usage": usage.report(),
        "timing_source": "event_timestamp" if has_events else "legacy_file_mtime",
        "timing_note": (
            "Legacy evaluations use request→last output mtime; role spans use RPC entry "
            "timestamps when present. Generation attribution is inferred; ambiguous stored "
            "evaluations remain unknown. New spans include startup/shutdown. "
            "Overlapping stage totals are not additive."
        ),
    }
    lines = [
        "# Generic run audit",
        "",
        f"Timing: `{report['timing_source']}`.",
        report["timing_note"],
        "",
        f"Requests: {totals['requests']} ({totals['success']} success, {totals['failed']} failed, "
        f"{totals['unfinished_requests']} unfinished). Tools: {totals['tool_calls']}; "
        f"isError: {totals['tool_errors']}.",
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
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return report


def audit(
    run_dir: Path,
    out_dir: Path,
    options: dict | None = None,
    *,
    private_paths: list[str] | None = None,
) -> dict:
    """Current-segment fields stay compatible; accounting adds continuation totals."""
    options = options or {}
    segments = []
    for index, source in enumerate(mechanical.source_runs(run_dir.resolve())):
        destination = (
            out_dir if source == run_dir.resolve() else out_dir / "continuation" / str(index)
        )
        destination.mkdir(parents=True, exist_ok=True)
        record_cache = {}
        report = _segment(source, destination, record_cache)
        segment_options = (
            options
            if source == run_dir.resolve()
            else {k: v for k, v in options.items() if k != "frozen_package"}
        )
        report.update(
            mechanical.snapshot(source, report, segment_options, private_paths or [], record_cache)
        )
        report.update(closeout.audit(source, report, segment_options, record_cache))
        report["warnings"].extend(record_cache.get("_warnings", []))
        del record_cache
        with (destination / "report.md").open("a") as stream:
            stream.write("\n".join(mechanical.markdown(report) + closeout.markdown(report)) + "\n")
        if source != run_dir.resolve():
            (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        segments.append((source, report))
    report = segments[-1][1]
    report["accounting"] = mechanical.combine(segments)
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
