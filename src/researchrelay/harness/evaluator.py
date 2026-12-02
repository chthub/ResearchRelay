"""Fixed evaluator argv in credential-free sandboxes, with namespace-owned shutdown."""

from __future__ import annotations

import os
import re
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from .. import memguard
from ..agentbox import RestrictedMount
from ..common import RelayError
from .contracts import Principal
from .events import emit, span
from .role_runtime import RuntimeContext, RuntimeRegistry
from .task import Evaluation, Task, read_json, relative_file, write_json

# RuntimeRegistry fingerprints this small metadata only, never input file contents.
_SPEC = {"id": "generic_evaluator", "sha256": "0" * 64}


class _ExecutionFailure(RelayError):
    """An already-started program failed; startup failures remain infrastructure errors."""

    def __init__(self, message: str, *, stderr: str = ""):
        super().__init__(message)
        self.stderr = stderr


def extract_python_traceback(stderr: str, limit: int = 3000) -> str:
    """Return only Python stack frames and the exception class, never surrounding output.

    Source lines, locals, chained exceptions and trailing diagnostics are omitted.
    Keep the innermost frames when the last complete traceback exceeds the cap.
    """
    header = "Traceback (most recent call last):"
    fallback = "Candidate execution failed; no Python traceback was available."
    frames: list[str] = []
    result: list[str] = []
    active = False
    for line in stderr.splitlines():
        if line == header:
            frames, active = [], True
        elif active and re.fullmatch(r'  File "[^"\r\n]+", line \d+, in .+', line):
            frames.append(line)
        elif active and line and not line[0].isspace():
            if frames and re.fullmatch(r"[\w.]+(?::.*)?", line):
                result = [*frames, line.split(":", 1)[0]]
            active = False
    if not result:
        return fallback[:limit]
    exception = result[-1][: max(0, limit - len(header) - 1)]
    kept = [exception]
    size = len(header) + 1 + len(exception)
    for frame in reversed(result[:-1]):
        if size + len(frame) + 1 > limit:
            break
        kept.insert(0, frame)
        size += len(frame) + 1
    return (header + "\n" + "\n".join(kept))[:limit]


class _DeliveryOutputFailure(_ExecutionFailure):
    """The finalizer exited normally but did not produce its declared artifacts."""


def regular_files(directory: Path) -> list[Path]:
    """List a tree's files without following links; reject anything non-regular."""
    if directory.is_symlink() or not directory.is_dir():
        raise RelayError("Output root must be a real directory")

    def fail(error: OSError) -> None:
        raise error

    result = []
    for folder, _, files in directory.walk(on_error=fail):
        for name in files:
            path = folder / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise RelayError(
                    f"Output must be a regular file: {path.relative_to(directory)}"
                )
            result.append(path)
    return result


def evaluation_fingerprint(task: Task, candidate: Path) -> dict[str, str]:
    declared = set(task.outputs) | set(task.delivery_outputs)
    fingerprint = {}
    for path in sorted(regular_files(candidate)):
        relative = path.relative_to(candidate)
        name = relative.as_posix()
        if name not in declared and (
            "__pycache__" in relative.parts
            or any(relative.match(pattern) for pattern in ("*.pyc", *task.documentation_files))
        ):
            continue
        with path.open("rb") as stream:
            fingerprint[name] = file_digest(stream, "sha256").hexdigest()
    return fingerprint


def verify_evaluation(task: Task, record: dict) -> None:
    """Confirm that the candidate still matches its recorded evaluation."""
    candidate = Path(record["candidate"])
    fingerprint = record.get("evaluation_fingerprint")
    if fingerprint is None:
        raise RelayError("Evaluation has no fingerprint")
    check_outputs(candidate, task.outputs)
    if fingerprint != evaluation_fingerprint(task, candidate):
        raise RelayError("Candidate files changed since the recorded evaluation")


class _MemoryGuardFailure(_ExecutionFailure):
    """Memory protection stopped this evaluation, including a scoring subprocess."""


@dataclass
class _MemoryExecution:
    instance: str
    experiment: int
    phase: str
    stage: str
    event: dict | None = None


def check_outputs(directory: Path, names: tuple[str, ...]) -> list[Path]:
    """Check only declared files; do not traverse or hash whole candidate trees."""
    if directory.is_symlink() or not directory.is_dir():
        raise RelayError("Output root must be a real directory")
    result = []
    for name in names:
        relative_file(name)
        path = directory
        parts = Path(name).parts
        for index, part in enumerate(parts):
            path = path / part
            try:
                mode = path.lstat().st_mode
            except OSError as error:
                raise RelayError(f"Missing output file: {name}") from error
            expected = stat.S_ISREG if index == len(parts) - 1 else stat.S_ISDIR
            if not expected(mode):
                raise RelayError(f"Output must be a regular file without symlinks: {name}")
        result.append(path)
    return result


class EvaluatorRunner:
    def __init__(self, task: Task, root: Path, *, runtime_env: Path, cpus: int, deadline: float):
        root = root.absolute()
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or next(root.iterdir(), None) is not None:
            raise RelayError("Evaluator root must be a new, empty directory")
        self.task, self.root = task, root
        self.runtime_env, self.cpus, self.deadline = runtime_env, cpus, deadline
        self._registry = RuntimeRegistry()
        self._run_id = "evaluator_" + uuid4().hex
        self._sequence = 0
        self._closed = False
        self._valid: set[Path] = set()
        self._lock = threading.Lock()
        self.memory_poll: Callable[[], None] = lambda: None
        self._guard_roots: tuple[int, ...] = ()
        # Retain attribution after exit so a queued event still identifies its execution.
        self._guard_executions: dict[int, _MemoryExecution] = {}

    def memory_event(self, event: dict) -> dict | None:
        with self._lock:
            execution = self._guard_executions.get(event["root"])
            if execution is None:
                return None
            if event["killed"]:
                execution.event = event
            return {
                "role": "evaluator",
                "instance": execution.instance,
                "experiment": execution.experiment,
                "phase": execution.phase,
                "stage": execution.stage,
            }

    def _run(
        self,
        command: tuple[str, ...],
        candidate: Path,
        *,
        phase: str,
        scoring: bool = False,
        generated: Path | None = None,
    ) -> Path:
        pair = candidate.parent.name.removeprefix("worker_reviewer")
        experiment = int(pair) if pair.isdigit() else 0
        with span(
            self.root.parent,
            "scoring" if scoring else "generation",
            experiment=experiment,
            candidate=str(candidate),
            phase=phase,
            reused=False,
        ) as end:
            output = self._execute(
                command, candidate, phase=phase, scoring=scoring, generated=generated
            )
            end["execution"] = output.parent.parent.name
            return output

    def _execute(
        self,
        command: tuple[str, ...],
        candidate: Path,
        *,
        phase: str,
        scoring: bool = False,
        generated: Path | None = None,
    ) -> Path:
        if self._closed:
            raise RelayError("Evaluator runner is closed")
        if time.monotonic() >= self.deadline:
            raise RelayError("Evaluator deadline exceeded")
        with self._lock:
            self._sequence += 1
            name = f"execution_{self._sequence}"
        execution = self.root / name
        execution.mkdir()
        work, request_dir = execution / "work", execution / "request"
        work.mkdir()
        request_dir.mkdir()
        output = work / ("result.json" if scoring else "output")
        if not scoring:
            output.mkdir()
        inputs = dict(self.task.inputs)
        if phase == "delivery":
            inputs.update(self.task.evaluator.delivery_inputs)
        request: dict = {
            "candidate": "/inputs/candidate",
            "inputs": {key: "/inputs/data/" + key for key in inputs},
            "phase": phase,
            "parameters": self.task.evaluator.parameters,
        }
        mounts = [RestrictedMount(candidate, "/inputs/candidate")]
        mounts.extend(RestrictedMount(path, request["inputs"][key]) for key, path in inputs.items())
        if scoring:
            mounts.append(RestrictedMount(self.task.evaluator.directory, "/inputs/evaluator"))
            request["private_inputs"] = {
                key: "/inputs/private/" + key for key in self.task.evaluator.private_inputs
            }
            mounts.extend(
                RestrictedMount(path, request["private_inputs"][key])
                for key, path in self.task.evaluator.private_inputs.items()
            )
        if generated is not None:
            request["generated"] = "/inputs/generated"
            mounts.append(RestrictedMount(generated, "/inputs/generated"))
        write_json(request_dir / "request.json", request)
        mounts.append(RestrictedMount(request_dir, "/inputs/request"))
        context = RuntimeContext(
            principal=Principal(self._run_id, name, "worker", name, 1),
            spec_ref=_SPEC,
            workspace=work,
            logs=execution / "logs",
            runtime_env=self.runtime_env,
            command=(*command, "/inputs/request/request.json", "/work/" + output.name),
            deadline=self.deadline,
            mounts=tuple(mounts),
            rpc=False,
            workspace_writable=True,
            # The assumption thread owns this CPU subset for its entire lifecycle.
            cpus=min(self.cpus, len(os.sched_getaffinity(0))),
        )
        try:
            with self._lock:
                if self._closed:
                    raise RelayError("Evaluator runner is closed")
                handle = self._registry.launch(
                    {"id": name, "kind": "evaluate", "target_role": "host", "payload": {}}, context
                )
                pair = candidate.parent.name.removeprefix("worker_reviewer")
                execution_memory = _MemoryExecution(
                    name,
                    int(pair) if pair.isdigit() else 0,
                    phase,
                    "scoring" if scoring else "generation",
                )
                process = handle.process
                if process is not None:
                    self._guard_executions[process.pid] = execution_memory
                    self._guard_roots = (*self._guard_roots, process.pid)
        except OSError as error:
            raise RelayError(f"Evaluator sandbox startup failed: {error}") from error
        try:
            while True:
                observed = handle.poll()
                self.memory_poll()
                if execution_memory.event is not None:
                    raise _MemoryGuardFailure(
                        "Evaluator stopped by memory protection (memory_guard): "
                        + memguard.message(execution_memory.event)
                    )
                if observed.closure is None and time.monotonic() >= self.deadline:
                    observed = handle.stop(time.monotonic())
                    if observed.closure is None:
                        raise RelayError("Evaluator sandbox closure could not be confirmed")
                if observed.closure is not None:
                    if observed.closure.returncode != 0 or observed.closure.reason != "exited":
                        handle.dispose()  # Drain stderr before constructing candidate feedback.
                        with (context.logs / "stderr.log").open("rb") as errors:
                            errors.seek(0, 2)
                            errors.seek(max(0, errors.tell() - 4096))
                            diagnostic = errors.read().decode("utf-8", errors="replace").strip()
                        raise _ExecutionFailure(
                            f"Evaluator execution failed ({observed.closure.reason}, "
                            f"exit={observed.closure.returncode}): {diagnostic}; "
                            f"see {context.logs}",
                            stderr=diagnostic,
                        )
                    return output
                time.sleep(0.005)
        finally:
            handle.dispose()
            with self._lock:
                if process is not None:
                    self._guard_roots = tuple(
                        pid for pid in self._guard_roots if pid != process.pid
                    )
            self.memory_poll()
            # A child may have been killed just as the leader exited (even with exit 0).
            if execution_memory.event is not None:
                raise _MemoryGuardFailure(
                    "Evaluator stopped by memory protection (memory_guard): "
                    + memguard.message(execution_memory.event)
                )

    def evaluate(self, candidate: Path) -> Evaluation:
        if self._closed:
            raise RelayError("Evaluator runner is closed")
        candidate = candidate.absolute()
        with self._lock:
            self._valid.discard(candidate)
        try:
            check_outputs(candidate, self.task.outputs)
            regular_files(candidate)
        except (OSError, RelayError) as error:
            return Evaluation(False, None, feedback=str(error))
        evaluator = self.task.evaluator
        try:
            generated = (
                self._run(evaluator.generate, candidate, phase="development")
                if evaluator.generate is not None
                else None
            )
        except _ExecutionFailure as error:
            return Evaluation(False, None, feedback=str(error))
        if generated is not None:
            try:
                regular_files(generated)
            except (OSError, RelayError) as error:
                return Evaluation(False, None, feedback=f"Invalid generation: {error}")
        try:
            result = self._run(
                evaluator.command, candidate, phase="development", scoring=True, generated=generated
            )
        except _MemoryGuardFailure as error:
            return Evaluation(False, None, feedback=str(error))
        try:
            check_outputs(result.parent, (result.name,))
            evaluation = Evaluation.parse(read_json(result))
        except (OSError, ValueError, TypeError) as error:
            emit(
                self.root.parent, "scoring_result_invalid",
                execution=result.parent.parent.name, candidate=str(candidate),
                error_type=type(error).__name__,
            )
            raise RelayError(f"Invalid evaluator result at {result}: {error}") from error
        if evaluation.valid:
            with self._lock:
                self._valid.add(candidate)
        return evaluation

    def restore_evaluation(self, candidate: Path, evaluation: Evaluation) -> None:
        """Restore host-verified evaluation state without executing the scorer.

        The caller checks recorded fingerprints and declared files before reuse.
        """
        if self._closed:
            raise RelayError("Evaluator runner is closed")
        candidate = candidate.absolute()
        with self._lock:
            self._valid.discard(candidate)
            if evaluation.valid:
                self._valid.add(candidate)

    def deliver(self, candidate: Path, destination: Path) -> dict[str, Path]:
        if self._closed:
            raise RelayError("Evaluator runner is closed")
        candidate = candidate.absolute()
        if candidate not in self._valid:
            raise RelayError("Delivery requires a candidate with a valid evaluation")
        check_outputs(candidate, self.task.outputs)
        destination = destination.absolute()
        if destination.is_symlink() or (
            destination.exists()
            and (not destination.is_dir() or next(destination.iterdir(), None) is not None)
        ):
            raise RelayError("Delivery destination must be a new, empty directory")
        finalize = self.task.evaluator.finalize
        source = (
            self._run(finalize, candidate, phase="delivery") if finalize is not None else candidate
        )
        names = self.task.delivery_outputs or self.task.outputs
        try:
            files = check_outputs(source, names)
        except RelayError as error:
            if finalize is None:
                raise
            raise _DeliveryOutputFailure(str(error)) from error
        destination.mkdir(parents=True, exist_ok=True)
        for name, path in zip(names, files, strict=True):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if finalize is not None:
                path.rename(target)
            else:
                with path.open("rb") as source_file, target.open("wb") as target_file:
                    while True:
                        if time.monotonic() >= self.deadline:
                            raise RelayError("Deadline exceeded while copying delivery files")
                        chunk = source_file.read(1024 * 1024)
                        if not chunk:
                            break
                        target_file.write(chunk)
        if finalize is not None:
            execution = source.parent.parent
            return {"generation_request": execution / "request"}
        return {}

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handles = self._registry.handles_snapshot()
        for handle in handles:
            handle.dispose()
