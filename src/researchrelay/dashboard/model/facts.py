"""Collect what a run directory records. Read-only; the only source of run facts."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

from . import gpu
from .paths import role_paths
from .records import timing

ENDED_STATUS = {"completed", "failed", "interrupted", "incomplete"}


def plan_markdown(run) -> str:
    for path in (run.path / "run-plan.md", run.metadata_root / "run-plan.md"):
        try:
            return path.read_text("utf-8", errors="replace")
        except OSError:
            continue
    return ""


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def stamp(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def events(path: Path) -> list[dict]:
    out = []
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except ValueError:  # a live writer may not have finished its last line
                    continue
                if isinstance(value, dict):
                    out.append(value)
    except OSError:
        pass
    return out


def runtime_config(run) -> dict:
    return read_json(run.path / "runtime-config.json")


def configuration(markdown: str, runtime: dict | None = None) -> dict:
    rows = {}
    for line in markdown.splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(parts) == 2:
            rows[parts[0]] = parts[1]
    budget = rows.get("Budget", "")

    def number(pattern: str, value: str) -> int | None:
        match = re.search(pattern, value)
        return int(match.group(1)) if match else None

    config: dict = {
        "candidates": number(r"(\d+) (?:candidates|hypotheses/experiments)", budget),
        "model_calls": number(r"(\d+) provider calls", budget),
        "max_workers": number(r"^(\d+)", rows.get("Parallel assumption limit", "")),
        "max_worker_retries": number(r"^(\d+)", rows.get("Worker repair retries", "")),
        "cpus": number(r"^(\d+)", rows.get("CPU total", "")),
        "baseline": rows.get("Baseline"),
    }
    config["input_mounts"] = []
    for line in markdown.splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) == 2 and parts[0] == "Public input" and " → " in parts[1]:
            source, target = parts[1].split(" → ", 1)
            config["input_mounts"].append({"source": source, "target": target})
    for key in ("candidates", "model_calls", "max_workers", "max_worker_retries", "cpus"):
        if key in (runtime or {}):
            config[key] = runtime[key] if runtime else None
    if runtime:
        role_keys = (
            "provider",
            "model",
            "thinking",
            "default_tools",
            "extensions",
            "skills",
            "compaction",
            "network",
            "runtime_env",
            "node_modules",
            "lsp_dir",
        )
        config["roles"] = {}
        for role in ("planner", "worker", "experiment_reviewer", "finish_reviewer"):
            overrides = runtime.get("roles", {}).get(role, {})
            effective = {**runtime, **overrides}
            if "models" in overrides and "snapshot" not in overrides:
                effective.pop("snapshot", None)
            snapshot = effective.get("snapshot", effective.get("models"))
            if isinstance(snapshot, str):
                snapshot = read_json(Path(snapshot).expanduser())
            catalog = (snapshot or {}).get("providers", {}).get(effective.get("provider"), {})
            model = next(
                (m for m in catalog.get("models", []) if m.get("id") == effective.get("model")),
                {},
            )
            config["roles"][role] = {
                **{key: effective[key] for key in role_keys if key in effective},
                "context_window": model.get("contextWindow"),
            }
    return config


def role_request_path(base: Path) -> Path:
    for name in ("host/request.jsonl", "host/request.json", "evidence/request.json"):
        path = base / name
        if path.is_file():
            return path
    return base / "host/request.jsonl"


def role_request(base: Path, path: Path | None = None, cache: dict | None = None) -> dict:
    path = path or role_request_path(base)
    if path.suffix != ".jsonl":
        return read_json(path)
    try:
        stat = path.stat()
    except OSError:
        return read_json(base / "host/context.json")
    key = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    cached = cache.get(path) if cache is not None else None
    if not cached or cached[0] != key:
        current = {}
        for record in events(path):
            current.update(record)
        cached = (key, current)
        if cache is not None:
            cache[path] = cached
    return {**cached[1], **read_json(base / "host/context.json")}


def continuation_source(path: Path) -> Path | None:
    state = read_json(path / "state.json") or read_json(path / "result.json")
    source = (state.get("continuation") or {}).get("source")
    if not isinstance(source, str):
        return None
    source_path = Path(source)
    if (source_path / "run").is_dir():
        source_path /= "run"
    return source_path.resolve() if source_path.is_dir() else None


def lineage_runs(path: Path) -> list[Path]:
    """Follow recorded continuation sources read-only; no artifact copying."""
    sources = []
    seen = {path.resolve()}
    while True:
        source = continuation_source(path)
        if source is None or source in seen:
            break
        path = source
        seen.add(path)
        sources.append(path)
    return sources


def source_runs(run) -> list[Path]:
    if run.single_segment:
        return []
    sources = lineage_runs(run.path)
    for part in reversed(run.segments):
        if part.path != run.path and part.path not in sources:
            sources.append(part.path)
    return sources


def timeline_pauses(run) -> list[dict]:
    """Only fold recorded shutdown-to-resume gaps, never quiet scoring periods."""
    pauses = []
    child = run.path
    for source in [] if run.single_segment else lineage_runs(run.path):
        start = stamp(source / "result.json")
        end = stamp(child / "run-plan.md")
        if start and end > start:
            pauses.append({"start": start, "end": end})
        child = source
    return pauses


def role_directory(run, inst: str) -> Path:
    match = re.fullmatch(r"previous([1-9]\d*)__([A-Za-z0-9][A-Za-z0-9_-]*)", inst)
    if match:
        sources = source_runs(run)
        index = int(match[1]) - 1
        if 0 <= index < len(sources):
            return sources[index] / "agents" / match[2]
    return run.role_root / inst


def session_header(path: Path) -> dict:
    try:
        with path.open() as stream:
            value = json.loads(stream.readline())
        return value if isinstance(value, dict) and value.get("type") == "session" else {}
    except (OSError, ValueError):
        return {}


def session_files(run, inst: str) -> list[Path]:
    """Read the native conversations for this role instance."""
    base = role_directory(run, inst)
    current = (base / "host/request.jsonl").is_file()
    role = read_json(base / "host/role.json").get("role") if current else None
    return _session_files(base, current, role)


def _session_files(
    base: Path, current: bool, role: str | None, request: dict | None = None
) -> list[Path]:
    root = base.parent.parent
    if current and role in {"worker", "experiment_reviewer"}:
        directory = root / "sessions" / base.name
        if directory.is_dir():
            return sorted(directory.glob("*.jsonl"), key=stamp)
        # Finished runs may have one shared session directory for the pair.
        suffix = "-worker" if role == "worker" else "-reviewer"
        shared = directory.with_name(base.name.removesuffix(suffix))
        if role == "worker":
            worker = shared / "worker.jsonl"
            return [worker] if worker.is_file() else []
        return sorted(
            (p for p in shared.glob("*.jsonl") if session_header(p).get("id") == "reviewer"),
            key=stamp,
        )
    files = list((base / "pi-home" / "sessions").glob("*.jsonl"))
    if current:
        return sorted((p for p in files if session_header(p).get("id") == role), key=stamp)
    if not files and base.name.startswith("planner_"):
        files = list((base / "work" / ".planner-session").glob("*.jsonl"))
    if request is None:
        request = role_request(base)
    if not files and request.get("scope") == "result":
        number = candidate_number(str(request.get("evaluation_path", "")))
        for event in events(root / "events.jsonl"):
            candidate = str(event.get("candidate", ""))
            if number is not None and candidate_number(candidate) == number:
                match = re.match(r"\d+-(.+-worker)$", Path(candidate).name)
                if match:
                    directory = (
                        root / "roles" / match.group(1) / "result-review/work/.review-session"
                    )
                    files = list(directory.glob("*.jsonl"))
                break
    return sorted(files, key=stamp)


def role_rows(run, ended: bool) -> list[dict]:
    out = []
    locations: list[tuple[str, Path, Path | None]] = [
        (base.name, base, None) for base in sorted(run.role_root.glob("*"))
    ]
    current_planner = any(
        name == "planner" or name.startswith("planner_") for name, _, _ in locations
    )
    for index, source in enumerate(source_runs(run), 1):
        for base in sorted((source / "agents").glob("*")):
            # The continued planner session already contains its complete earlier
            # conversation; do not add a second copy of the same history.
            if current_planner and (base.name == "planner" or base.name.startswith("planner_")):
                continue
            locations.append((f"previous{index}__{base.name}", base, source))
    session_keys = {}
    session_handles = {}
    for identifier, base, source in locations:
        role = read_json(base / "host" / "role.json")
        if not role:
            continue
        request_path = role_request_path(base)
        request = role_request(base, request_path, run.request_cache)
        current = request_path.suffix == ".jsonl" and request_path.is_file()
        files = _session_files(base, current, role.get("role"), request)
        handles = [run.session(p) for p in files]
        native_paths = [str(p.resolve()) for p in files]
        if native_paths:
            session_handles[identifier] = dict(zip(native_paths, handles))
            session_keys[identifier] = {
                p: session_header(Path(p)).get("id") or (p if current else Path(p).name)
                for p in native_paths
            }
        turns = sorted(t for h in handles for t in h.stats["turns"])
        tools: dict[str, int] = {}
        for handle in handles:
            for name, count in handle.stats["tools"].items():
                tools[name] = tools.get(name, 0) + count
        stats = handles[-1].stats if handles else {}
        role_name = role.get("role") or next(
            (
                r
                for r in ("experiment_reviewer", "finish_reviewer", "planner", "worker")
                if base.name.startswith(r + "_")
            ),
            "other",
        )
        out.append(
            {
                "id": identifier,
                "role": role_name,
                "origin": {"run": str(source), "instance": base.name} if source else None,
                "resources": read_json(base / "host/paths.json").get("resources", {}),
                "request": request,
                "request_time": stamp(request_path),
                "repair_round": request.get("repair_round", 0),
                "attempt": request.get("attempt"),
                "experiment": request.get("number", request.get("selection", {}).get("number"))
                if request.get("number", request.get("selection", {}).get("number")) is not None
                else candidate_number(str(request.get("evaluation_path", ""))),
                "scope": request.get("scope"),
                "session_files": native_paths,
                "workspace": str((base / "work").resolve()) if (base / "work").exists() else None,
                "active": source is None and not ended and bool(turns and turns[-1][2]),
                "sessions": [
                    {"name": p.name, "entries": len(h.entries)} for p, h in zip(files, handles)
                ],
                "first": min((h.stats["first"] for h in handles if h.stats["first"]), default=None),
                "last": stats.get("last"),
                "last_tool": stats.get("last_tool"),
                "turns": turns,
                "tokens": sum(h.stats["tokens"] for h in handles),
                "context_tokens": stats.get("context_tokens"),
                "cost": sum(h.stats["cost"] for h in handles),
                "calls": sum(h.stats["calls"] for h in handles),
                "errors": sum(h.stats["errors"] for h in handles),
                "tools": tools,
                "model": stats.get("model") or f"{role.get('provider')}/{role.get('model')}",
                "thinking": stats.get("thinking"),
                "tools_avail": stats.get("tools_avail"),
            }
        )
    # Planner processes resume one logical conversation through different workspace symlinks.
    planners = {}
    merged = []
    for row in sorted(out, key=lambda r: r["request_time"]):
        key = tuple(row["session_files"])
        if row["role"] == "planner" and key:
            if key in planners:
                planners[key]["aliases"].append(row["id"])
                continue
            row["aliases"] = [row["id"]]
            planners[key] = row
        merged.append(row)
    out = merged

    # Prefer the continued copy of a native session, then its latest request.
    # Files copied within one timestamp tick can have identical mtimes.
    def identity(row, path):
        return row["role"], row["experiment"], session_keys[row["id"]][path]

    owners = {}
    for row in sorted(out, key=lambda r: (r["origin"] is None, r["request_time"])):
        for path in row["session_files"]:
            owners[identity(row, path)] = (row["id"], path)
    for row in out:
        files = row.pop("session_files")
        owned = [
            session_handles[row["id"]][p]
            for p in dict.fromkeys(files)
            if owners[identity(row, p)] == (row["id"], p)
        ]
        for key in ("tokens", "cost", "calls", "errors"):
            row[key] = sum(h.stats[key] for h in owned)
        tools = {}
        for handle in owned:
            for name, count in handle.stats["tools"].items():
                tools[name] = tools.get(name, 0) + count
        row["tools"] = tools
        if files and not owned:
            row["active"] = False
    return out


def candidate_number(candidate: str) -> int | None:
    if not candidate:
        return None
    path = Path(candidate)
    for part in path.parts:
        match = re.fullmatch(r"worker_reviewer(\d+)", part)
        if match:
            return int(match.group(1))
    match = re.match(r"(\d+)-", path.name)
    return int(match.group(1)) if match else None


def event_number(event: dict) -> int | None:
    number = event.get("experiment")
    if isinstance(number, int):
        return number
    selected = event.get("selection") if "selection" in event else event.get("best")
    for number in ((event.get("latest") or {}).get("number"), (selected or {}).get("number")):
        if isinstance(number, int):
            return number
    return candidate_number(str(event.get("candidate", "")))


def lineage_roles(roles: list[dict], paths: set[Path]) -> list[dict]:
    names = {str(path) for path in paths}
    return [r for r in roles if r["origin"] is None or r["origin"]["run"] in names]


def collect(run) -> dict:
    """Everything the views need. Internal: may hold host paths and role requests."""
    state = read_json(run.path / "state.json") or read_json(run.path / "result.json")
    selection_source = "selection" if "selection" in state else "best" if "best" in state else None
    selected = state.get(selection_source) if selection_source else None
    selection = (
        {
            key: selected[key]
            for key in (
                "number",
                "candidate",
                "evaluation",
                "review",
                "accepted",
                "evaluation_stale",
            )
            if key in selected
        }
        if isinstance(selected, dict)
        else None
    )
    task = read_json(run.path / "task-view.json")
    lineage = {run.path, *lineage_runs(run.path)} if run.segments else {run.path}
    parts = tuple(part for part in run.segments if part.path in lineage)
    trail = run.trail(parts)
    runtime = runtime_config(run)
    config = configuration(plan_markdown(run), runtime)
    ended = (run.path / "result.json").exists() or state.get("status") in ENDED_STATUS
    roles = role_rows(run, ended)
    experiment_roles = [
        role
        for role in lineage_roles(roles, lineage)
        if role["role"] in {"worker", "experiment_reviewer"}
    ]
    attempts: dict[int, dict[int | str, dict]] = defaultdict(dict)
    current: dict[int, dict] = {}
    pending_experiments = {item["number"]: item for item in state.get("pending_experiments", [])}
    numbers = set(state.get("experiments") or []) | pending_experiments.keys()
    by_instruction: dict[str, int] = {}
    by_experiment: dict[int, list[dict]] = defaultdict(list)
    candidates = []
    latest_events = []
    legacy_design_review = any(r["scope"] == "design" for r in experiment_roles)
    for event in trail:
        number = event_number(event)
        if number is not None:
            by_experiment[number].append(event)
        if "latest" in event:
            latest_events.append(event["latest"])
        numbers.update(event.get("experiments") or [])
        n = event.get("experiment") or candidate_number(str(event.get("candidate", "")))
        if isinstance(n, int):
            numbers.add(n)
        if event.get("candidate"):
            candidates.append(str(event["candidate"]))
        legacy_design_review |= event.get("phase") == "design_rejected"
    for item in chain(latest_events, (state.get("latest"),), state.get("history", [])):
        if not isinstance(item, dict) or not isinstance(item.get("number"), int):
            continue
        n = item["number"]
        numbers.add(n)
        if item.get("instruction"):
            by_instruction[item["instruction"]] = n
        # Shared output paths stay fixed across repairs; attempt identifies the implementation.
        # Historical runs without attempt metadata had a distinct path for each implementation.
        key = item.get("attempt", str(item.get("candidate") or ""))
        attempts[n][key] = {**attempts[n].get(key, {}), **item}
        current[n] = item
    # Requests associate concurrent role instances with their assumption, without polling processes.
    for role in experiment_roles:
        req = role["request"]
        n = req.get("number") or candidate_number(str(req.get("evaluation_path", "")))
        if n and req.get("instruction"):
            by_instruction[req["instruction"]] = n
            numbers.add(n)
    numbers.discard(0)  # A delivery repair of the baseline is not planner-admitted work.
    linked_roles: dict[int, list[dict]] = defaultdict(list)
    for role in sorted(experiment_roles, key=lambda r: r["request_time"]):
        req = role["request"]
        rn = req.get("number")
        if rn is None:
            rn = candidate_number(str(req.get("evaluation_path", "")))
        if rn is None:
            rn = by_instruction.get(req.get("instruction", ""))
        if rn is None and role["role"] == "worker":
            suffix = re.escape(role["id"].rsplit("_", 1)[-1])
            pattern = re.compile(rf"-0*{suffix}-worker$")
            for candidate in candidates:
                if pattern.search(candidate):
                    rn = candidate_number(candidate)
        if rn is not None and rn in numbers:
            role["assumption"] = rn
            linked_roles[rn].append(role)
    rows = []
    for n in sorted(numbers):
        rounds = list(attempts[n].values())
        latest = current.get(n, {})
        experiment_events = by_experiment[n]
        lifecycle = [
            e
            for e in experiment_events
            if e.get("phase") in {"evaluation_invalidated", "evaluating", "reviewed"}
        ]
        last_event = lifecycle[-1] if lifecycle else {}
        stale = last_event.get("phase") == "evaluation_invalidated" or bool(
            latest.get("evaluation_stale") and last_event.get("phase") != "evaluating"
        )
        linked = linked_roles[n]
        repair = max(
            [r.get("repair_round", 0) for r in rounds]
            + [r["request"].get("repair_round", 0) for r in linked]
            + [0]
        )
        attempt_count = max(
            sum(bool(r.get("candidate")) for r in rounds),
            int(any(e.get("phase") == "evaluating" for e in experiment_events)),
            max(
                [
                    item["attempt"] + 1
                    for item in [*rounds, *(r["request"] for r in linked), *experiment_events]
                    if isinstance(item.get("attempt"), int)
                ]
                + [0]
            ),
        )
        repair = max(repair, attempt_count - 1)
        evaluation = {} if stale else latest.get("evaluation") or {}
        review = {} if stale else latest.get("review") or {}
        terminal = (
            not stale
            and bool(latest)
            and (
                latest.get("accepted") is True
                or latest.get("retries_exhausted")
                or review.get("verdict") in {"approve", "reject"}
                or not latest.get("candidate")
            )
        )
        design_roles = [r for r in linked if r["scope"] == "design"]
        design_rejected = bool(latest) and not latest.get("candidate") and terminal
        stage = (
            "design_rejected"
            if design_rejected
            else "accepted"
            if latest.get("accepted")
            else "rejected"
            if terminal
            else "waiting"
        )
        nodes = {"worker": "todo", "eval": "todo", "review": "todo"}
        if latest.get("candidate"):
            nodes = {"worker": "done", "eval": "done", "review": "done"}
        if not terminal and linked:
            last_role = linked[-1]
            req = last_role["request"]
            if req.get("repair_round", 0) > latest.get("repair_round", -1) or not latest:
                node = (
                    "design"
                    if last_role["scope"] == "design"
                    else "worker"
                    if last_role["role"] == "worker"
                    else "review"
                )
                stage = (
                    "repairing"
                    if repair and node == "worker"
                    else "implementing"
                    if node == "worker"
                    else "design_review"
                    if node == "design"
                    else "reviewing"
                )
                nodes = {
                    "worker": "active"
                    if node == "worker"
                    else "todo"
                    if node == "design"
                    else "done",
                    "eval": "todo" if node in {"worker", "design"} else "done",
                    "review": "active" if node == "review" else "todo",
                }
            elif not latest.get("accepted"):
                stage = "waiting_repair"
        # An evaluating event names its own candidate even while other assumptions continue working.
        candidate_events = [e for e in experiment_events if e.get("candidate")]
        pending = False
        if candidate_events:
            candidate = Path(candidate_events[-1]["candidate"])
            candidate_path = candidate if candidate.is_absolute() else run.path / candidate
            known = {
                (path if path.is_absolute() else run.path / path).resolve()
                for r in rounds
                if r.get("candidate")
                for path in [Path(r["candidate"])]
            }
            shared_pair = re.fullmatch(r"worker_reviewer\d+", candidate.parent.name)
            pending = (
                last_event.get("phase") == "evaluating"
                if shared_pair
                else (candidate_path.resolve() not in known)
            )
            if pending and not stale:
                terminal = False
                evaluation = {}
                review = {}
                nodes = {"worker": "done", "eval": "active", "review": "todo"}
                stage = "evaluating"
                feedback_path = (
                    candidate_path.parent / "evaluation.json"
                    if shared_pair
                    else run.path / "feedback" / (candidate.name + ".json")
                )
                pending_eval = read_json(feedback_path)
                if pending_eval and not pending_eval.get("metrics", {}).get("evaluation_stale"):
                    evaluation = pending_eval
                    nodes.update(eval="done", review="active")
                    stage = "reviewing"
        if stale:
            stage = "modifying"
            nodes = {"worker": "active", "eval": "todo", "review": "todo"}
        if ended and not terminal:
            stage = "stopped"
            nodes = {k: "stopped" if v == "active" else v for k, v in nodes.items()}
        if design_roles:
            nodes = {
                "design": "failed"
                if design_rejected
                else "done"
                if any(r["role"] == "worker" for r in linked) or latest.get("candidate")
                else "active"
                if not ended
                else "todo",
                **nodes,
            }
        links = {
            node: next(
                (r["id"] for r in reversed(linked) if r["role"] == role and r["scope"] != "design"),
                None,
            )
            for node, role in (("worker", "worker"), ("review", "experiment_reviewer"))
        }
        if design_roles:
            links["design"] = design_roles[-1]["id"]
        executed = bool(
            candidate_events
            or latest.get("candidate")
            or any(r["role"] == "worker" for r in linked)
        )
        metrics = dict(evaluation.get("metrics") or {})
        metrics.pop("rows", None)  # raw scoring rows stay in their published artifacts
        metrics.pop("gains", None)
        issue = ""
        if not stale:
            if review.get("verdict") in {"revise", "reject"}:
                issue = review.get("feedback") or ""
            elif evaluation.get("valid") is False:
                issue = evaluation.get("feedback") or ""
        rows.append(
            {
                "n": n,
                "question": latest.get("instruction")
                or pending_experiments.get(n, {}).get("instruction")
                or next(
                    (
                        r["request"].get("instruction")
                        for r in linked
                        if r["request"].get("instruction")
                    ),
                    "",
                ),
                "stage": stage,
                "completed": terminal and executed,
                "executed": executed,
                "design_rejected": design_rejected,
                "accepted": not stale and not pending and bool(latest.get("accepted")),
                "repair_round": repair,
                "attempts": attempt_count,
                "retries_exhausted": bool(latest.get("retries_exhausted")),
                "nodes": nodes,
                "links": links,
                "members": [r["id"] for r in linked],
                "evaluation": {
                    k: evaluation.get(k) for k in ("valid", "score", "passed", "feedback")
                },
                "metrics": metrics,
                "review": review,
                "issue": issue,
                "candidate": latest.get("candidate"),
                "directory": next(
                    (
                        str(path.absolute())
                        for path in (
                            run.path / "work" / f"worker_reviewer{n}",
                            run.path / "experiments" / f"{n:03d}",
                        )
                        if path.is_dir()
                    ),
                    None,
                ),
                "execution": latest.get("execution")
                or next((r["request"].get("execution") for r in linked), None),
            }
        )
    baseline = read_json(run.path / "work/baseline-evaluation.json")
    config["max_workers"] = config["max_workers"] or state.get("max_workers")
    return {
        "state": state,
        "task": task,
        "trail": trail,
        "config": config,
        "runtime": runtime,
        "ended": ended,
        "roles": roles,
        "experiments": rows,
        "legacy_design_review": legacy_design_review,
        "selection": selection,
        "selection_source": selection_source,
        "baseline": baseline,
        "timing": timing(trail, run.timing_cache),
        "pauses": timeline_pauses(run),
        "gpu_jobs": gpu.collect([part.path for part in parts] or [run.path], trail, closed=ended),
    }


def path_profiles(run, role: dict, config: dict) -> list[dict]:
    """Mount trees are large, so they are built only when one role is opened."""
    profiles = []
    for instance_id in role.get("aliases", [role["id"]]):
        base = role_directory(run, instance_id)
        request_path = role_request_path(base)
        request = role_request(base) or role["request"]
        workspace = base / "work"
        instance = {
            **role,
            "id": instance_id,
            "request": request,
            "request_time": stamp(request_path) or role["request_time"],
            "workspace": str(workspace.resolve()) if workspace.exists() else role.get("workspace"),
        }
        profiles.append(
            {
                "id": instance_id,
                "request_time": instance["request_time"],
                "scope": request.get("scope"),
                "experiment": next(
                    (
                        n
                        for n in (
                            request.get("number"),
                            request.get("experiment"),
                            request.get("selection", {}).get("number"),
                            candidate_number(str(request.get("evaluation_path", ""))),
                            role.get("assumption"),
                        )
                        if n is not None
                    ),
                    None,
                ),
                "attempt": request.get("attempt"),
                "repair_round": request.get("repair_round", 0),
                "mode": request.get("mode"),
                **role_paths(
                    SimpleNamespace(path=base.parent.parent, role_root=base.parent),
                    {**instance, "id": base.name},
                    config,
                ),
            }
        )
    return profiles
