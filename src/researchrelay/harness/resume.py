"""Continue a closed research run in a new directory; never modify the source.

Supported boundaries: between assumptions, queued work, and initial workers
whose saved response is assessed, session is continued, or pair is restarted empty.
An initial candidate delivery execution failure may return to planner selection.
Implementation-repair recovery is deliberately not inferred from partial files.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..common import RelayError
from .engine import Limits
from .evaluator import check_outputs
from .requests import read_request
from .task import Task, read_json


@dataclass
class Resume:
    source: Path
    state: dict
    pending: list[dict]
    saved_workers: dict[int, dict]
    restart_workers: list[int]
    continue_workers: dict[int, Path]
    admitted: int
    notified: int
    extra_seconds: int = 0

    def effective_seconds(self, limits: Limits) -> float:
        return limits.seconds + sum(
            item["seconds"] for item in self.state.get("time_extensions", [])
        )

    @property
    def elapsed(self) -> float:
        return float(self.state["elapsed_seconds"])

    @property
    def model_calls(self) -> int:
        return self.state["model_calls"]

    def plan(self, limits: Limits) -> str:
        return "\n".join(
            [
                "\n## Continuation (source remains unchanged)",
                f"- Source: {self.source}",
                f"- Completed assumptions reused: {len(self.state['history'])}",
                f"- Admitted: {self.admitted}/{limits.candidates}; "
                f"new slots remaining: {limits.candidates - self.admitted}",
                f"- Saved worker responses awaiting assessment: {sorted(self.saved_workers)}",
                f"- Workers to continue in native sessions: {sorted(self.continue_workers)}",
                *[
                    f"  - Experiment {number}: {path}"
                    for number, path in sorted(self.continue_workers.items())
                ],
                f"- Workers to restart from empty directories: {sorted(self.restart_workers)}",
                f"- Provider attempts used: {self.model_calls}/{limits.model_calls}; "
                f"remaining: {limits.model_calls - self.model_calls}",
                f"- Active time used: {self.elapsed:g}s; "
                f"remaining: {self.effective_seconds(limits) - self.elapsed:g}s "
                "(downtime excluded)",
                "- Fixed baseline, existing evaluations and native planner session reused.",
                "- No model or scorer calls during continuation preparation.",
                "",
            ]
        )

    def copy_to(self, destination: Path) -> dict:
        skipped = {f"worker_reviewer{number}" for number in self.restart_workers}

        def ignore(directory: str, names: list[str]) -> set[str]:
            # Skip only direct work children, never similarly named nested folders.
            return skipped.intersection(names) if Path(directory) == self.source / "work" else set()

        for name in ("work", "sessions"):
            source = self.source / name
            if source.exists():
                shutil.copytree(source, destination / name, symlinks=True, ignore=ignore)
        sessions = destination / "sessions"
        # Split native Pi files from older runs without mounting their shared directory.
        for pair in sessions.glob("worker_reviewer*"):
            if not pair.is_dir() or not pair.name.removeprefix("worker_reviewer").isdigit():
                continue
            for path in [pair / "worker.jsonl", *pair.glob("*_reviewer.jsonl")]:
                if path.is_file() and not path.is_symlink():
                    role = "worker" if path.name == "worker.jsonl" else "reviewer"
                    private = sessions / f"{pair.name}-{role}"
                    private.mkdir(exist_ok=True)
                    path.rename(private / path.name)
        # Carry request context with continued conversations, never copy credentials/logs.
        for request in (self.source / "agents").glob("*/host/request.jsonl"):
            if request.parents[1].name in {name + "-worker" for name in skipped}:
                continue
            target = destination / request.relative_to(self.source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(request, target)
        for number, session in self.continue_workers.items():
            target = sessions / f"worker_reviewer{number}-worker" / "worker.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(session, target)
        # Only host paths in completed candidate records change. Scores, reviews,
        # relative /work paths and original evidence remain byte-for-byte data.
        state = dict(self.state)
        state["history"] = []
        for item in self.state["history"]:
            record = dict(item)
            candidate = Path(record["candidate"])
            if candidate.is_relative_to(self.source):
                record["candidate"] = str(destination / candidate.relative_to(self.source))
            state["history"].append(record)
        return state


def _worker_session(request: Path) -> Path | None:
    """Discover a parseable native session without opening or repairing the source."""
    for path in sorted((request.parents[1] / "pi-home/sessions").rglob("*.jsonl"), reverse=True):
        if path.name.endswith("_reviewer.jsonl"):  # Old pair directories held both roles.
            continue
        try:
            entries = []
            for line in path.read_text().split("\n"):
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    pass  # Pi also skips blank/malformed lines, including a truncated tail.
            if (
                entries
                and isinstance(entries[0], dict)
                and entries[0].get("type") == "session"
                and isinstance(entries[0].get("id"), str)
            ):
                return path
        except (OSError, UnicodeError):
            continue
    return None


def _planner_notified(source: Path, state: dict) -> int:
    """Older runs acknowledged notifications before the planning request returned."""
    notified = state["planner_notified"]
    events = source / "events.jsonl"
    last_planning = None
    if events.is_file():
        with events.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("type") == "planning_end":
                    last_planning = event
    if last_planning is not None and last_planning.get("status") == "error":
        request = read_request(source / "agents/planner/host/request.jsonl")
        unanswered = {item["number"] for item in request.get("completed_experiments", [])}
        for index, item in enumerate(state["history"][:notified]):
            if item["number"] in unanswered:
                return index
    return notified


def _initial_delivery_failure(source: Path, state: dict) -> bool:
    """Recognize the old fatal delivery boundary without resetting a spent repair round."""
    selection = state.get("selection")
    if (
        not selection
        or not selection.get("accepted")
        or state.get("pending_experiments")
        or state.get("error", {}).get("type") != "_ExecutionFailure"
    ):
        return False
    events = source / "events.jsonl"
    last_delivery = None
    if events.is_file():
        with events.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("type") == "delivery_end":
                    last_delivery = event
    return last_delivery is not None and all(
        last_delivery.get(key) == value
        for key, value in {
            "experiment": selection["number"],
            "attempt": 0,
            "status": "error",
            "error_type": "_ExecutionFailure",
        }.items()
    )


def _same_tree(first: Path, second: Path) -> bool:
    # A resume package carries its own copy of the fixed baseline; identical files suffice.
    if first == second:
        return True
    if not (first.is_dir() and second.is_dir()):
        return False
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    if files != sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file()):
        return False
    return all((first / name).read_bytes() == (second / name).read_bytes() for name in files)


def _comparable(spec: dict) -> dict:
    # The provider account is a billing credential, not part of the locked agent
    # configuration; a resume may continue the same model on another account.
    # Each frozen package keeps its own copy of the model descriptor, so compare
    # descriptor contents rather than package-local paths.
    out = {key: value for key, value in spec.items() if key not in {"auth_file", "auth_fallbacks"}}
    for key in ("snapshot", "models"):
        value = out.get(key)
        if isinstance(value, str) and Path(value).is_file():
            out[key] = Path(value).read_text()
    return out


def _without_accounts(config: dict) -> dict:
    stripped = _comparable(config)
    if isinstance(stripped.get("roles"), dict):
        stripped["roles"] = {
            role: _comparable(spec) if isinstance(spec, dict) else spec
            for role, spec in stripped["roles"].items()
        }
    return stripped


def load_resume(
    source: Path, task: Task, config: dict, limits: Limits, *, extra_seconds: int = 0
) -> Resume:
    if type(extra_seconds) is not int or extra_seconds < 0:
        raise RelayError("extra_seconds must be a positive integer when supplied")
    source = source.resolve(strict=True)
    if any((source / "agents").glob("*/host/request.json")):
        raise RelayError("Resume of legacy request.json runs is not supported")
    try:
        state = read_json(source / "result.json")
    except FileNotFoundError as error:
        if (source / "state.json").is_file():
            raise RelayError(
                "The source run was killed before it could close and cannot be resumed"
            ) from error
        raise
    if (
        state.get("status") != "interrupted"
        or not (
            state.get("shutdown_confirmed") is True
            or ("gpu" in config and state.get("gpu_shutdown_pending") is True)
        )
        or (state.get("selection") is not None and not _initial_delivery_failure(source, state))
        or state.get("delivered")
    ):
        raise RelayError(
            "Resume requires a closed interrupted research run, before selection "
            "or after an initial candidate delivery execution failure"
        )
    contract = source / "evaluation-contract.json"
    if contract.exists() and json.dumps(read_json(contract), sort_keys=True) != json.dumps(
        task.evaluation_contract(), sort_keys=True
    ):
        raise RelayError("Resume evaluator differs from the source evaluator")
    if read_json(source / "task-view.json") != task.public_view():
        raise RelayError("Resume task differs from the source task")
    prior_config = source / "runtime-config.json"
    if not prior_config.exists():
        prior_config = source.parent / "runtime.json"  # Pre-checkpoint launch layout.
    if _without_accounts(read_json(prior_config)) != _without_accounts(config):
        raise RelayError("Resume must retain the source runtime configuration and total budgets")
    baseline = state.get("baseline")
    if task.baseline is not None and (
        baseline is None or not _same_tree(Path(baseline["candidate"]), task.baseline)
    ):
        raise RelayError("Resume must retain the fixed source baseline")
    if task.baseline is not None and baseline is not None:
        baseline["candidate"] = str(task.baseline)  # Continue from this package's identical copy.
    extensions = list(state.get("time_extensions", []))
    if extra_seconds:
        extensions.append(
            {
                "seconds": extra_seconds,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    state["time_extensions"] = extensions
    if not (0 <= state["model_calls"] < limits.model_calls) or not (
        0 <= state["elapsed_seconds"] < limits.seconds + sum(item["seconds"] for item in extensions)
    ):
        raise RelayError("Source run has exhausted its model or active-time budget")
    history = state["history"]
    if any(item.get("evaluation_stale") for item in history):
        raise RelayError("Resume of an interrupted implementation repair is not supported")
    admitted = state["admitted"]
    # Rolling checkpoints acknowledge explicit experiment IDs, not a history prefix.
    notified = (
        state["planner_notified"]
        if limits.planner_mode == "rolling"
        else _planner_notified(source, state)
    )
    pending = state["pending_experiments"]
    # Runs frozen before the structured parent field: keep the parent unknown (null) and let
    # the legacy instruction text name it, instead of guessing.
    for item in [*history, *pending, *(r for r in (state.get("selection"),) if r)]:
        if "parent" not in item:
            item["parent"] = None
            item["parent_output_directory"] = None
    if not 0 <= admitted <= limits.candidates:
        raise RelayError("Source admissions exceed the experiment budget")
    saved = {}
    restart = []
    continuing = {}
    for item in pending:
        number = item["number"]
        pair = source / "work" / f"worker_reviewer{number}"
        path = source / "agents" / f"worker_reviewer{number}-worker/host/request.jsonl"
        request = read_request(path)
        context = path.with_name("context.json")
        if context.is_file():
            request.update(read_json(context))
        requests = [(path, request)] if request.get("number") == number else []
        if any(req.get("attempt", 0) or req.get("repair") for _, req in requests):
            raise RelayError("Resume of an interrupted worker repair is not supported")
        response = pair / "worker-response.json"
        if requests and not response.is_file():
            session = _worker_session(requests[0][0])
            if session is not None:
                continuing[number] = session
            else:
                restart.append(number)
            continue
        if response.exists():
            value = read_json(response)
            if not isinstance(value.get("summary"), str):
                raise RelayError(f"Experiment {number} has an invalid worker response")
            check_outputs(pair / "output", task.outputs)
            saved[number] = value
    return Resume(
        source, state, pending, saved, restart, continuing, admitted, notified, extra_seconds
    )
