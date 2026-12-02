"""Continue a closed research run in a new directory; never modify the source.

Supported boundaries: between assumptions, queued work, and initial workers
whose saved response is assessed, session is continued, or pair is restarted empty.
Initial delivery and finish review can be retried before a finish repair starts.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..common import RelayError
from .engine import Limits
from .evaluator import check_outputs, verify_evaluation
from .requests import read_request, read_response
from .task import Task, read_json, selected_result, validate_worker_response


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
        return limits.seconds + sum(item["seconds"] for item in self.state["time_extensions"])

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
                "- Existing evaluations and native planner session reused.",
                "- Baseline scoring is retried if it never finished.",
                *(
                    ["- The recorded selection will retry delivery and finish review."]
                    if self.state.get("selection") is not None
                    else []
                ),
                "- No model or scorer calls during continuation preparation.",
                "",
            ]
        )

    def copy_to(self, destination: Path) -> dict:
        skipped = {f"worker_reviewer{number}" for number in self.restart_workers}
        skipped_roles = {f"{name}-{role}" for name in skipped for role in ("worker", "reviewer")}

        def ignore(directory: str, names: list[str]) -> set[str]:
            # Restart with neither the partial workspace nor its unusable session.
            if Path(directory) == self.source / "work":
                return skipped.intersection(names)
            if Path(directory) == self.source / "sessions":
                return skipped_roles.intersection(names)
            return set()

        for name in ("work", "sessions"):
            source = self.source / name
            if source.exists():
                shutil.copytree(source, destination / name, symlinks=True, ignore=ignore)
        # Carry request context with continued conversations, never copy credentials/logs.
        for request in (self.source / "agents").glob("*/host/request.jsonl"):
            if request.parents[1].name in skipped_roles:
                continue
            target = destination / request.relative_to(self.source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(request, target)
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


def _worker_session(path: Path) -> Path | None:
    """Check for a parseable native session header without modifying the file."""
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeError):
        return None
    for line in lines:
        try:
            header = json.loads(line)
        except ValueError:
            continue  # Pi skips blank and malformed lines.
        if (
            isinstance(header, dict)
            and header.get("type") == "session"
            and isinstance(header.get("id"), str)
        ):
            return path
        break
    return None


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
    try:
        state = read_json(source / "result.json")
    except FileNotFoundError as error:
        if (source / "state.json").is_file():
            raise RelayError(
                "The source run has no closed result.json; it cannot be resumed from state.json"
            ) from error
        raise
    if (
        state.get("status") != "interrupted"
        or not (
            state.get("shutdown_confirmed") is True
            or ("gpu" in config and state.get("gpu_shutdown_pending") is True)
        )
        or state.get("delivered")
        or (source / "delivery").exists()
    ):
        raise RelayError("Resume requires a closed interrupted research run without delivery")
    if state.get("selection") is not None and (
        state.get("delivery_round") != 0 or state["pending_experiments"]
    ):
        raise RelayError("Resume of an interrupted delivery repair is not supported")
    try:
        contract = read_json(source / "evaluation-contract.json")
    except FileNotFoundError as error:
        raise RelayError("Cannot resume: source run has no evaluation-contract.json") from error
    expected_contract = json.dumps(task.evaluation_contract(), sort_keys=True)
    if json.dumps(contract, sort_keys=True) != expected_contract:
        raise RelayError("Resume evaluator differs from the source evaluator")
    if read_json(source / "task-view.json") != task.public_view():
        raise RelayError("Resume task differs from the source task")
    if _without_accounts(read_json(source / "runtime-config.json")) != _without_accounts(config):
        raise RelayError("Resume must retain the source runtime configuration and total budgets")
    baseline = state.get("baseline")
    if task.baseline is not None:
        if baseline is None:
            if state["admitted"] or state["history"] or state["pending_experiments"]:
                raise RelayError("Resume cannot restore experiments without the fixed baseline")
        elif not _same_tree(Path(baseline["candidate"]), task.baseline):
            raise RelayError("Resume must retain the fixed source baseline")
    if task.baseline is not None and baseline is not None:
        baseline["candidate"] = str(task.baseline)  # Continue from this package's identical copy.
    extensions = state["time_extensions"]
    if extra_seconds:
        extensions.append(
            {
                "seconds": extra_seconds,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    if not (0 <= state["model_calls"] < limits.model_calls) or not (
        0 <= state["elapsed_seconds"] < limits.seconds + sum(item["seconds"] for item in extensions)
    ):
        raise RelayError("Source run has exhausted its model or active-time budget")
    history = state["history"]
    if state.get("selection") is not None:
        number = state["selection"]["number"]
        record = selected_result({"selection": number}, baseline, history)
        try:
            verify_evaluation(task, record)
        except (OSError, RelayError) as error:
            raise RelayError(f"Selection {number} is not deliverable: {error}") from error
    if any(item.get("evaluation_stale") for item in history):
        raise RelayError("Resume of an interrupted implementation repair is not supported")
    admitted = state["admitted"]
    notified = state["planner_notified"]
    pending = state["pending_experiments"]
    if not 0 <= admitted <= limits.candidates:
        raise RelayError("Source admissions exceed the experiment budget")
    saved = {}
    restart = []
    continuing = {}
    for item in pending:
        number = item["number"]
        pair = source / "work" / f"worker_reviewer{number}"
        worker = f"{pair.name}-worker"
        path = source / "agents" / worker / "host/request.jsonl"
        request = read_request(path)
        context = path.with_name("context.json")
        if context.is_file():
            request.update(read_json(context))
        requests = [(path, request)] if request.get("number") == number else []
        if any(req.get("attempt", 0) or req.get("repair") for _, req in requests):
            raise RelayError("Resume of an interrupted worker repair is not supported")
        response = pair / "worker-response.json"
        try:
            response.lstat()
            value = read_response(response)
            validate_worker_response(value)
            check_outputs(pair / "output", task.outputs)
        except FileNotFoundError:
            if not requests:
                continue  # The worker has not started.
        except (OSError, ValueError, RelayError):
            pass  # An incomplete submission is equivalent to no submission.
        else:
            saved[number] = value
            continue
        session = _worker_session(source / "sessions" / worker / "worker.jsonl")
        if session is not None:
            continuing[number] = session
        else:
            restart.append(number)
    return Resume(
        source, state, pending, saved, restart, continuing, admitted, notified, extra_seconds
    )
