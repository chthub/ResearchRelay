"""Generic stored-evidence helpers; no task, scheduler or candidate execution."""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path

from ..requests import read_request


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def records(path: Path, cache: dict | None = None, warnings: list | None = None):
    if cache is not None:
        key = path.resolve()
        if key not in cache:
            cache[key] = list(records(path, warnings=cache.setdefault("_warnings", [])))
        yield from cache[key]
    elif path.is_file():
        with path.open() as stream:
            for line, raw in enumerate(stream, 1):
                if raw.strip():
                    try:
                        yield line, json.loads(raw)
                    except ValueError as error:
                        if not raw.endswith("\n"):
                            if warnings is not None:
                                warnings.append(
                                    {
                                        "path": str(path),
                                        "line": line,
                                        "reason": "Truncated final JSONL record ignored",
                                    }
                                )
                            continue
                        raise ValueError(f"Malformed audit input {path}:{line}") from error


def session_files(run: Path):
    """Read native histories by their owning role directory."""
    for path in sorted((run / "sessions").glob("*/*.jsonl")):
        name = path.parent.name
        if name in {"planner", "finish_reviewer"}:
            yield path, name, None
        elif match := re.fullmatch(r"worker_reviewer(\d+)-(worker|reviewer)", name):
            role = "worker" if match[2] == "worker" else "experiment_reviewer"
            yield path, role, int(match[1])


def request(agent: Path) -> dict:
    return read_request(agent / "host/request.jsonl")


def source_runs(run: Path) -> list[Path]:
    """Oldest first; missing sources remain a reported gap, never guessed elsewhere."""
    chain = []
    while run not in chain and run.is_dir():
        chain.append(run)
        result = read(run / "result.json") or read(run / "state.json")
        source = (result.get("continuation") or {}).get("source")
        if not source:
            break
        source = Path(source)
        if not source.is_absolute():
            break
        run = source.resolve()
    return list(reversed(chain))


def mount_snapshots(run: Path) -> list[dict]:
    snapshots = []
    for agent in sorted((run / "agents").glob("*")):
        role = read(agent / "host/role.json").get("role", "unknown")
        path = agent / "host/paths.json"
        if path.exists():
            snapshots.append(
                {
                    "instance": agent.name,
                    "role": role,
                    "file": str(path),
                    "paths": read(path).get("paths", []),
                }
            )
    return snapshots


def frozen_package(run: Path, options: dict | None = None) -> Path | None:
    explicit = (options or {}).get("frozen_package")
    if explicit:
        return Path(explicit).resolve()
    runtime = read(run / "runtime-config.json")
    # A snapshot locates a referenced package, not necessarily the resume launcher.
    snapshot = runtime.get("snapshot")
    if snapshot:
        parent = Path(snapshot).parent
        if (parent / "runtime.template.json").is_file():
            return parent
    for snapshot in mount_snapshots(run):
        for mount in snapshot["paths"]:
            if not mount.get("source"):
                continue
            for parent in Path(mount["source"]).parents:
                if (parent / "runtime.template.json").is_file():
                    return parent
    return None


def frozen_task(run: Path, options: dict | None = None) -> Path | None:
    for path in (run / "task.json", run.parent / "task.json"):
        if path.is_file():
            return path
    package = frozen_package(run, options)
    if package:
        path = package / "task/task.json"
        if path.is_file():
            return path
    return None


def configuration(run: Path, options: dict, mounts: list[dict]) -> dict:
    runtime = read(run / "runtime-config.json")
    package = frozen_package(run, options)
    expected = read(package / "runtime.template.json") if package else {}
    fields = (
        "provider",
        "model",
        "thinking",
        "cpus",
        "max_workers",
        "max_worker_retries",
        "seconds",
        "candidates",
        "model_calls",
        "default_tools",
        "extensions",
        "skills",
        "network",
        "roles",
        "compaction",
        "snapshot",
        "runtime_env",
        "node_modules",
    )
    differences = {
        k: {"frozen": expected.get(k), "actual": runtime.get(k)}
        for k in fields
        if k in expected and expected.get(k) != runtime.get(k)
    }
    settings = []
    for agent in sorted((run / "agents").glob("*")):
        actual = read(agent / "pi-home/settings.json")
        if not actual:
            continue
        role = read(agent / "host/role.json").get("role", "unknown")
        wanted = {**expected, **expected.get("roles", {}).get(role, {})}
        comparisons = {
            k: actual.get(field) == wanted[k]
            for k, field in (
                ("provider", "defaultProvider"),
                ("model", "defaultModel"),
                ("thinking", "defaultThinkingLevel"),
                ("compaction", "compaction"),
            )
            if k in wanted
        }
        settings.append(
            {
                "instance": agent.name,
                "role": role,
                "comparisons": comparisons,
                "retry": actual.get("retry"),
            }
        )
    task_path = frozen_task(run, options)
    task = read(task_path) if task_path else {}
    view = read(run / "task-view.json")
    contract = {
        k: view[k] == task[k]
        for k in ("outputs", "delivery_outputs", "instructions")
        if k in view and k in task
    }
    input_sources = {}
    for name, source in task.get("inputs", {}).items():
        observed = {
            p["source"]
            for snapshot in mounts
            for p in snapshot["paths"]
            if p.get("target") == "/inputs/data/" + name
        }
        input_sources[name] = source in observed if observed else None
    return {
        "status": "compared" if expected and runtime else "unknown",
        "launch_package_status": "explicit" if options.get("frozen_package") else "unknown",
        "package": str(package) if package else None,
        "package_source": "explicit" if options.get("frozen_package") else "referenced_inputs",
        "note": "Referenced input packages do not establish the resume launcher source. "
        "CPU allocation differences are reported, not silently waived. Credentials are not read.",
        "runtime_differences": differences,
        "runtime_fields_compared": [k for k in fields if k in expected and k in runtime],
        "role_settings": settings,
        "public_contract": contract,
        "input_sources": input_sources,
        "task": str(task_path) if task_path else None,
        "source_patch_present": (package / "source.patch").is_file() if package else None,
        "source_commit": (package / "source-commit.txt").read_text().strip()
        if package and (package / "source-commit.txt").is_file()
        else "unknown",
    }


def _expected_bash_command(command: str) -> bool:
    lexer = shlex.shlex(command, posix=True, punctuation_chars="&")
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return False
    while words:
        if re.match(r"[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words = words[1:]
        elif words[0] == "cd" and "&&" in words:
            words = words[words.index("&&") + 1 :]
        elif (
            words[0] == "timeout"
            and len(words) > 1
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[smhd]?", words[1])
        ):
            words = words[2:]
        else:
            return words[0] in {"diff", "cmp", "grep", "rg", "test", "["}
    return False


def tool_outcome(event: dict, args: dict) -> str:
    if event.get("toolName") == "bash" and isinstance(command := args.get("command"), str):
        result = event.get("result") or {}
        code = (result.get("structuredContent") or {}).get("exit_code")
        if code is None and event.get("isError"):
            # Some Pi bash results carry the exit status only as a trailing status line.
            content = result.get("content") or []
            if content and content[-1].get("type") == "text":
                text = content[-1].get("text", "").rstrip()
                if text.rpartition("\n")[2] == "Command exited with code 1":
                    code = 1
        if type(code) is int and code == 1 and _expected_bash_command(command):
            return "expected_nonzero"
    return "error" if event.get("isError") else "success"


def snapshot(
    run: Path,
    report: dict,
    options: dict,
    private_paths: list[str],
    record_cache: dict,
) -> dict:
    roles = defaultdict(
        lambda: {
            "available": set(),
            "queries": Counter(),
            "role_launches": 0,
            "bash_jobs": Counter(),
            "sleep_bash_calls": 0,
            "sleep_seconds": 0.0,
            "repeats": [],
        }
    )
    lifecycle = {"format_corrections": [], "auto_retries": [], "compactions": []}
    native_seen = set()
    for agent in sorted((run / "agents").glob("*")):
        role = read(agent / "host/role.json").get("role", "unknown")
        group = roles[role]
        launches = None
        starts, queries, completed = {}, defaultdict(list), set()
        launch_count = 0
        for line, event in records(agent / "logs/trajectory.jsonl", record_cache):
            if event.get("type") == "role_launch":
                launch_count += 1
                launches = event.get("instance_id")
                starts = {}
            base = {"run": str(run), "instance": agent.name, "role": role, "line": line}
            message = event.get("message", {})
            if event.get("type") == "message_end":
                group["available"].update(t["name"] for t in message.get("toolsAdded", []))
            if event.get("type") in {"auto_retry_start", "auto_retry_end"}:
                lifecycle["auto_retries"].append({**base, **event})
            if event.get("type") == "tool_execution_start":
                starts[event["toolCallId"]] = event.get("args", {})
            if event.get("type") != "tool_execution_end":
                continue
            key = (launches, event.get("toolCallId"))
            if key in completed:
                continue
            completed.add(key)
            tool = event.get("toolName", "unknown")
            args = starts.get(event.get("toolCallId"), {})
            if tool == "bash_jobs":
                group["bash_jobs"][args.get("action", "unknown")] += 1
            if tool == "bash" and re.match(r"^\s*sleep\b", args.get("command", "")):
                group["sleep_bash_calls"] += 1
                group["sleep_seconds"] += (event.get("durationMs") or 0) / 1000
            if tool in {
                "read",
                "bash",
                "bash_jobs",
                "web_search",
                "fetch_content",
                "get_search_content",
            } or tool.startswith("lsp_"):
                group["queries"][tool] += 1
                signature = (launches, tool, json.dumps(args, sort_keys=True))
                outcome = tool_outcome(event, args)
                queries[signature].append(
                    {
                        "line": line,
                        "is_error": outcome == "error",
                        "expected_nonzero": outcome == "expected_nonzero",
                    }
                )
        group["role_launches"] += launch_count
        for (_, tool, signature), calls in queries.items():
            if len(calls) > 1:
                group["repeats"].append(
                    {
                        "instance": agent.name,
                        "tool": tool,
                        "query_excerpt": signature[:400],
                        "calls": len(calls),
                        "extra_calls": len(calls) - 1,
                        "events": calls,
                    }
                )
    for native, role, _ in session_files(run):
        identity = None
        for line, event in records(native, record_cache):
            if event.get("type") == "session":
                identity = (event.get("id"), event.get("timestamp"), event.get("cwd"))
            key = (identity, event.get("id") or json.dumps(event, sort_keys=True))
            if key in native_seen:
                continue
            native_seen.add(key)
            message = event.get("message", {})
            roles[role]["available"].update(t["name"] for t in message.get("toolsAdded", []))
            if event.get("type") == "compaction":
                lifecycle["compactions"].append(
                    {
                        "run": str(run),
                        "instance": native.parent.name,
                        "role": role,
                        "line": line,
                        "identity": list(key),
                        "tokens_before": event.get("tokensBefore"),
                    }
                )
    lifecycle["format_corrections"] = [
        {"run": str(run), "line": line, **e, "reason": e.get("issue", "unknown")}
        for line, e in records(run / "events.jsonl", record_cache)
        if e.get("type") == "format_correction"
    ]
    tables = {}
    accepted = report["experiments"]
    experiment_denominator = len([e for e in accepted if e["number"] != 0])
    for role, data in report["roles"].items():
        group = roles[role]
        used = set(data["tools"])
        repeats = group["repeats"]
        tables[role] = {
            "instances": sum(p["role"] == role for p in report["instances"]),
            "role_launches": group["role_launches"],
            "experiment_denominator": experiment_denominator,
            "tools": data["tools"],
            "errors": data["errors"],
            "expected_nonzero": data["expected_nonzero"],
            "tool_call_denominator": sum(data["tools"].values()),
            "bash_jobs": dict(group["bash_jobs"]),
            "query_denominator": sum(group["queries"].values()),
            "queries": dict(group["queries"]),
            "repeated_queries": repeats,
            "repeat_extra_calls": sum(r["extra_calls"] for r in repeats),
            "available_tools": sorted(group["available"]),
            "unused_tools": sorted(group["available"] - used),
            "availability_status": "recorded" if group["available"] else "unknown",
            "sleep_bash_calls": group["sleep_bash_calls"],
            "sleep_seconds": group["sleep_seconds"],
        }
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
        "lifecycle": lifecycle,
        "tool_review": tables,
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
        "configuration": configuration(run, options, mounts),
        "formal_worker_retries": sum(e["repair_rounds"] or 0 for e in accepted if e["number"] != 0),
    }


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
                        "requests", "success", "failed", "unfinished_requests", "expected_nonzero"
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
        read(segments[-1][0] / "result.json") or read(segments[-1][0] / "state.json"),
    )
    runtime = read(current / "runtime-config.json")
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


def markdown(report: dict) -> list[str]:
    lines = [
        "",
        "## Mechanical closeout",
        "",
        f"Formal worker retries: {report['formal_worker_retries']}.",
        f"Configuration: {report['configuration']['status']}; "
        f"private mounts: {report['private_mount_check']['status']}.",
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
