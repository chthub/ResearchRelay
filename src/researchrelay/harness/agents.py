"""Small synchronous Pi role runner over the existing sandbox and provider runtime.

``root`` owns private role profiles/logs; it is never mounted wholesale. Config uses
the provider/model/thinking, snapshot (object or path) or models (path),
auth_file, default_tools, extensions and skills. ``roles`` optionally overrides
those fields. Network defaults to logged_proxy; there is no model/account fallback.
Only the caller's public inputs and materials belong in act(); evaluator-private
inputs must remain with the evaluator. Deadlines are absolute time.monotonic().
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import memguard, providers
from ..agentbox import MODEL_PORT, PI_CLI, RestrictedMount, validate_role_mount_name
from ..common import RelayError
from ..host_timeouts import NAMESPACE_STARTUP_SECONDS
from ..runtime.providers import ProviderQuota, ProviderResources, provider_runtime
from .contracts import Principal, digest
from .evaluator import EvaluatorRunner, check_outputs
from .events import emit
from .gpu import GPUJobs
from .gpu_config import TOOLS as GPU_TOOLS
from .pi_launch import (
    PACKAGE_ROOT,
    install_pi_home_extras,
    pi_args,
    read_only_mounts,
    resource_path,
    role_config,
)
from .requests import HOST_FIELDS, append_request, read_response, response_path
from .role_runtime import ManagedHandle, RuntimeContext, RuntimeRegistry
from .task import RESPONSE_FIELDS as REQUIRED
from .task import parse_experiments, selected_result, validate_review, validate_worker_response
from .worker_resources import worker_resource_message


class AgentError(RelayError):
    """A role failed, exhausted its budget, or did not produce a JSON response."""


def _json(path: Path, value: object) -> None:
    # Replace contents in place: existing readonly file bind mounts retain the inode.
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        errors="replace",
    )


def _mount_paths(argv: list[str]) -> list[dict]:
    """Publish only filesystem arguments, never environment values or command argv."""
    paths = [{"target": "/", "source": None, "mode": "ro", "kind": "sandbox"}]
    index = 0
    while index < len(argv):
        flag = argv[index]
        if flag == "--":
            break
        if flag in {"--ro-bind", "--bind", "--symlink"}:
            source, target = argv[index + 1 : index + 3]
            paths.append(
                {
                    "target": target,
                    "source": source,
                    "mode": "rw" if flag == "--bind" else "ro",
                    "kind": "link" if flag == "--symlink" else "bind",
                }
            )
            index += 3
        elif flag in {"--proc", "--dev", "--tmpfs", "--dir"}:
            paths.append(
                {
                    "target": argv[index + 1],
                    "source": None,
                    "mode": "ro" if flag == "--dir" else "rw",
                    "kind": flag[2:],
                }
            )
            index += 2
        elif flag == "--setenv":
            index += 3
        else:
            index += 1
    return paths


@dataclass
class _Reservation:
    role: str
    cpus: tuple[int, ...]
    remaining: int
    active: bool = False


@dataclass
class _Session:
    role: str
    private: Path
    host: Path
    signature: tuple
    handle: ManagedHandle
    resources: ExitStack
    reservation: _Reservation
    provider: ProviderResources
    interrupted: bool = False
    closing: threading.Lock = field(default_factory=threading.Lock)
    disposed: bool = False
    calls: set[str] = field(default_factory=set)
    grants: int = 0
    current_call_id: str | None = None
    usage_calls: set[str] = field(default_factory=set)
    ready: bool = False
    exhausted: bool = False
    last_provider_error: str | None = None
    on_question: Callable[[str], str] | None = None
    request: dict = field(default_factory=dict)
    request_delta: dict = field(default_factory=dict)
    request_line: int = 0
    prompt: str = ""
    questions: deque[dict] = field(default_factory=deque)
    question_ends: dict[str, bool] = field(default_factory=dict)
    gpu_requests: deque[dict] = field(default_factory=deque)
    worker_resources: str = ""


QUOTA_RESTART_NOTE = (
    "The provider account reached its usage limit, so the run switched billing accounts and "
    "restarted your process in the same session. Your previous turn may have been cut off, and "
    "all background commands running at the time were terminated; their results will not "
    "arrive. Check the existing files in your working directory for completeness, then continue "
    "the current assignment.\n\n"
)


AUTH_RESTART_NOTE = (
    "The provider credential expired and was reloaded, so your process was restarted in the same "
    "session. Your previous turn may have been cut off, and all background commands running at "
    "the time were terminated; their results will not arrive. Check the existing files in your "
    "working directory for completeness, then continue the current assignment.\n\n"
)


def _with_restart_note(note: str, message: str) -> str:
    """Prefix the message being resent; repeated restarts keep a single note."""
    for previous in (QUOTA_RESTART_NOTE, AUTH_RESTART_NOTE):
        while message.startswith(previous):
            message = message[len(previous) :]
    return note + message


class PiAgents:
    """One run-wide provider-attempt budget, with a persistent planner when possible."""

    def __init__(
        self,
        root: Path,
        *,
        config: dict,
        runtime_env: Path,
        node_modules: Path,
        cpus: int,
        deadline: float,
        max_model_calls: int,
        used_model_calls: int = 0,
        evaluator: EvaluatorRunner | None = None,
    ):
        if not math.isfinite(deadline) or deadline <= time.monotonic():
            raise AgentError("Run deadline has expired")
        if type(max_model_calls) is not int or max_model_calls < 0:
            raise AgentError("max_model_calls must be a nonnegative integer")
        if type(cpus) is not int or not 1 <= cpus <= len(os.sched_getaffinity(0)):
            raise AgentError("CPU request exceeds the current allocation")
        self.root = root.absolute()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.config = config
        self.runtime_env, self.node_modules = runtime_env, node_modules
        self.cpus, self.deadline, self.max_model_calls = cpus, deadline, max_model_calls
        if type(used_model_calls) is not int or not 0 <= used_model_calls <= max_model_calls:
            raise AgentError("Invalid previous model-call usage")
        self._model_calls = used_model_calls
        self._cpu_set = tuple(sorted(os.sched_getaffinity(0))[:cpus])
        self._batch_count = 1
        self._rolling = False
        self._reservations: list[_Reservation] = []
        self._sequence = 0
        self._launches: dict[str, int] = {}
        self._sessions: list[_Session] = []
        self._planner: _Session | None = None
        self._closed = False
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._active_auth: Path | None = None
        self._quota_accounts: list[Path] = []
        self._quota_until: dict[Path, float] = {}
        self._quota_switches = 0
        self._quota_waits = 0
        self._quota_wait_seconds = 0.0
        self._quota_waiting: dict[str, float] = {}
        self._local = threading.local()
        self._question_order: deque[tuple[str, str]] = deque()
        self._evaluator = evaluator
        self._guard_roots: tuple[int, ...] = ()
        self._guard_sessions: dict[int, _Session] = {}
        self._memory_lock = threading.RLock()
        self._guard: memguard.MemoryGuard | None = None
        if config.get("memory_guard", True):
            self._guard = memguard.MemoryGuard.start_for(
                lambda: self._guard_roots + (evaluator._guard_roots if evaluator else ())
            )
        if evaluator is not None:
            evaluator.memory_poll = self._memory_events
        self.gpu = (
            GPUJobs(self.root.parent, config["gpu"], runtime_env) if "gpu" in config else None
        )
        self.gpu_shutdown_pending = False

    def _memory_events(self) -> None:
        """Drain once across polling threads; only the affected live role receives steer."""
        with self._memory_lock:
            if self._guard is None:
                return
            for event in self._guard.drain():
                with self._lock:
                    session = self._guard_sessions.get(event["root"])
                fields: dict = {"role": None, "instance": None, "experiment": None}
                delivered = False
                if session is not None:
                    fields.update(
                        role=session.role,
                        instance=session.private.name,
                        instance_id=session.handle.context.principal.instance_id,
                        experiment=self._experiment(session),
                    )
                    if (
                        event["killed"]
                        and not self._closed
                        and not session.disposed
                        and session.handle.receipt is None
                        and not session.handle.paused
                        and session.handle.process is not None
                        and session.handle.process.poll() is None
                    ):
                        try:
                            self._send(
                                session,
                                {
                                    "type": "prompt",
                                    "streamingBehavior": "steer",
                                    "message": memguard.message(event),
                                },
                            )
                            delivered = True
                        except Exception:
                            # The sandbox may have closed between the live check and send.
                            pass
                elif self._evaluator is not None:
                    fields.update(self._evaluator.memory_event(event) or {})
                emit(self.root.parent, "memory_guard", **event, **fields, delivered=delivered)

    @staticmethod
    def _experiment(session: _Session):
        return session.request.get(
            "number",
            session.request.get("experiment", session.request.get("selection", {}).get("number")),
        )

    @property
    def model_calls(self) -> int:
        with self._lock:
            return self._model_calls

    @property
    def available_model_calls(self) -> int:
        with self._lock:
            return (
                self.max_model_calls
                - self._model_calls
                - sum(r.remaining for r in self._reservations)
            )

    def begin_worker_batch(self, count: int, *, rolling: bool = False) -> None:
        """Partition CPUs for assumptions; rolling roles claim each model call on demand."""
        maximum = self.config.get("max_workers", 1)
        if (
            type(count) is not int
            or type(maximum) is not int
            or not 1 <= count <= min(self.cpus, maximum)
        ):
            raise AgentError("Worker batch exceeds cpus or max_workers")
        # The logical planner session persists on disk. Close its idle process so
        # an in-flight question can reopen it on the asking assumption's resources.
        if self._planner is not None:
            self._shutdown(self._planner)
        with self._lock:
            if self._closed or any(r.active for r in self._reservations):
                raise AgentError("Cannot begin a batch while roles are active or runner is closed")
            available = self.max_model_calls - self._model_calls
            if not rolling and count > 1 and available < count:
                raise AgentError("Model-call budget cannot reserve one attempt per assumption")
            self._reservations.clear()
            self._batch_count = count
            self._rolling = rolling
            if count > 1 or rolling:
                for index in range(count):
                    left = len(self._cpu_set) * index // count
                    right = len(self._cpu_set) * (index + 1) // count
                    quota = 0 if rolling else available // count + (index < available % count)
                    self._reservations.append(
                        _Reservation(
                            "worker",
                            self._cpu_set[left:right],
                            quota,
                        )
                    )

    @contextmanager
    def assumption(self):
        """Keep one resource slot through worker, evaluation, review and repairs."""
        reservation = self._claim("worker", self.deadline)
        original_affinity = os.sched_getaffinity(0)
        self._local.reservation = reservation
        try:
            os.sched_setaffinity(0, reservation.cpus)
            yield
        finally:
            os.sched_setaffinity(0, original_affinity)
            del self._local.reservation
            self._release(reservation)

    def _release(self, reservation: _Reservation) -> None:
        with self._condition:
            reservation.active = False
            reservation.remaining = 0  # Return unused quota only after the whole assumption.
            if reservation not in self._reservations:
                return
            if (self._rolling and reservation.role != "worker") or (
                not self._rolling and self._batch_count == 1
            ):
                self._reservations.remove(reservation)
            self._condition.notify_all()

    def _claim(self, role: str, deadline: float) -> _Reservation:
        with self._condition:
            if self._closed or role not in REQUIRED:
                raise AgentError("Closed runner or unknown role")
            current = getattr(self._local, "reservation", None)
            if current is not None:
                if not self._rolling and current.remaining < 1:
                    raise AgentError("Assumption model-call budget exhausted")
                return current
            if self._rolling and role == "planner":
                reservation = _Reservation(role, self._cpu_set[:1], 0)
                self._reservations.append(reservation)
            elif role == "worker" and (self._batch_count > 1 or self._rolling):
                while True:
                    if self._closed:
                        raise AgentError("Role runner closed")
                    if time.monotonic() >= deadline:
                        raise AgentError("Role deadline exceeded while reserving worker resources")
                    reservation = next(
                        (r for r in self._reservations if not r.active and r.remaining > 0),
                        next((r for r in self._reservations if not r.active), None),
                    )
                    if reservation is not None:
                        if self._rolling:
                            break
                        if reservation.remaining == 0:
                            available = self.available_model_calls
                            if available > 0:
                                shares = sum(not r.active for r in self._reservations)
                                reservation.remaining = max(1, available // shares)
                        if reservation.remaining > 0:
                            break
                    if not any(r.active for r in self._reservations):
                        raise AgentError("Model-call budget exhausted for queued worker")
                    self._condition.wait(min(0.01, max(0, deadline - time.monotonic())))
            else:
                if (
                    self._rolling
                    or self._batch_count > 1
                    or any(r.active for r in self._reservations)
                ):
                    raise AgentError("Serial roles require the worker batch barrier")
                available = self.max_model_calls - self._model_calls
                if available < 1:
                    raise AgentError("Model-call budget exhausted")
                reservation = _Reservation(
                    role,
                    self._cpu_set if role == "worker" else self._cpu_set[:1],
                    available,
                )
                self._reservations.append(reservation)
            reservation.active = True
            return reservation

    def _config(self, role: str) -> dict:
        value = {
            "thinking": "high",
            "network": "logged_proxy",
            "default_tools": ["read", "write", "edit", "bash"],
            "extensions": [],
            "skills": [],
            "web_search_config": None,
            "lsp_dir": None,
            **role_config(self.config, role),
        }
        provider = providers.harness_provider(role, value)
        if self._active_auth is not None and provider.accounts:
            value["auth_file"] = str(self._active_auth)
        if role == "worker":
            tools = list(value["default_tools"])
            incremental = tools and all(tool.startswith(("+", "-")) for tool in tools)
            names = ("ask_planner", *GPU_TOOLS) if self.gpu is not None else ("ask_planner",)
            tools.extend(f"+{name}" if incremental else name for name in names)
            value["default_tools"] = tools
        return value

    @staticmethod
    def _mounts(inputs: dict[str, Path], materials: dict[str, Path]) -> tuple[RestrictedMount, ...]:
        result = []
        for prefix, sources in (("/inputs/data/", inputs), ("/materials/", materials)):
            for name, source in sorted(sources.items()):
                validate_role_mount_name(name)
                source = source.absolute()
                if source.is_symlink() or not source.exists():
                    raise AgentError(f"Missing or symlinked role material: {name}")
                result.append(RestrictedMount(source, prefix + name))
        return tuple(result)

    def _budget(self, session: _Session, deadline: float, *, idle: bool = False) -> None:
        shared = self._rolling and not idle
        budget = {
            "max_calls": (
                self.max_model_calls
                if shared
                else len(session.calls) + (0 if idle else session.reservation.remaining)
            ),
            "deadline_ms": (time.time() + deadline - time.monotonic()) * 1000,
            **({"shared": True} if shared else {}),
        }
        _json(session.host / "budget.json", budget)  # Host-only audit record.
        if session.ready:
            self._control(
                session,
                {"budget": budget},
                min(self.deadline, time.monotonic() + 5) if idle else deadline,
            )

    def _control(self, session: _Session, control: dict, deadline: float) -> None:
        reply = self._command(
            session,
            {"type": "prompt", "message": "/__harness_ready " + json.dumps(control)},
            deadline,
            ready=True,
        )
        if (reply or {}).get("data", {}).get("disposition") != "handled":
            raise AgentError("Pi accounting extension did not handle host control")

    def _grant_call(self, session: _Session, call_id: str) -> None:
        # Keep one call for finish review, and during an experiment one for selection.
        # Delivery generation itself spends evaluator time, not model calls.
        reserve = 2 if session.reservation.role == "worker" else 1
        with self._lock:
            granted = self.available_model_calls > reserve
            if granted:
                session.reservation.remaining += 1
                session.grants += 1
        session.handle.send(
            {
                "type": "prompt",
                "message": "/__harness_call_reply "
                + json.dumps({"id": call_id, "granted": granted}),
            }
        )

    def _poll(self, session: _Session):
        self._memory_events()
        result = session.handle.poll()
        self._events(session, result.events)
        if self._closed:
            raise AgentError("Role runner closed")
        if result.protocol_errors:
            raise AgentError("Pi emitted invalid JSONL")
        if (
            session.exhausted
            or session.reservation.remaining < 0
            or self.model_calls > self.max_model_calls
        ):
            raise AgentError("Model-call budget or provider deadline exhausted")
        if self._rolling and result.running:
            for event in result.events:
                if event.get("type") != "entry_appended":
                    continue
                entry = event.get("entry", {})
                data = entry.get("data", {})
                if (
                    entry.get("customType") == "harness_call_request"
                    and data.get("instance_id") == session.handle.context.principal.instance_id
                ):
                    self._grant_call(session, data["id"])
        return result

    def _events(self, session: _Session, events: list[dict]) -> None:
        for event in events:
            if event.get("type") == "message_end":
                message = event.get("message", {})
                if message.get("role") == "assistant":
                    # Native completion entries include compaction too. Retain a
                    # message_end fallback for providers without usage on that entry.
                    if (
                        message.get("usage") is not None
                        and session.current_call_id not in session.usage_calls
                    ):
                        emit(
                            self.root.parent,
                            "model_usage",
                            role=session.role,
                            instance=session.private.name,
                            instance_id=session.handle.context.principal.instance_id,
                            experiment=session.request.get(
                                "number",
                                session.request.get(
                                    "experiment", session.request.get("selection", {}).get("number")
                                ),
                            ),
                            call_id=session.current_call_id,
                            provider=message.get("provider"),
                            model=message.get("model"),
                            usage=message["usage"],
                            cost=message["usage"].get("cost"),
                            usage_source="message_end",
                            price_source="runtime_snapshot",
                            message_timestamp=message.get("timestamp"),
                            trajectory=str(session.private / "logs/trajectory.jsonl"),
                        )
                    session.last_provider_error = (
                        message.get("errorMessage")
                        if message.get("stopReason") == "error"
                        else None
                    )
            if event.get("type") == "tool_execution_end" and event.get("toolName") == "ask_planner":
                session.question_ends[event["toolCallId"]] = not event.get("isError", False)
            if event.get("type") != "entry_appended":
                continue
            entry = event.get("entry", {})
            data = entry.get("data", {})
            if entry.get("customType") == "research_model_call":
                emit(
                    self.root.parent,
                    "model_request",
                    role=session.role,
                    instance=session.private.name,
                    experiment=session.request.get(
                        "number",
                        session.request.get(
                            "experiment", session.request.get("selection", {}).get("number")
                        ),
                    ),
                    data=data,
                    provider=data.get("provider"),
                    model=data.get("model"),
                    usage=data.get("usage"),
                    cost=data.get("cost"),
                    price_source=data.get("price_source"),
                    prices=data.get("prices"),
                    trajectory=str(session.private / "logs/trajectory.jsonl"),
                )
            if data.get("instance_id") != session.handle.context.principal.instance_id:
                continue
            if entry.get("customType") == "research_model_call" and data.get("phase") == "start":
                identifier = data["call_id"]
                session.current_call_id = identifier
                if identifier not in session.calls:
                    with self._lock:
                        if identifier not in session.calls:
                            if self._rolling:
                                if session.grants < 1:
                                    raise AgentError("Provider attempt lacks a budget grant")
                                session.grants -= 1
                            session.calls.add(identifier)
                            session.reservation.remaining -= 1
                            self._model_calls += 1
            elif entry.get("customType") == "research_model_call" and data.get("usage") is not None:
                session.usage_calls.add(data["call_id"])
            elif entry.get("customType") == "harness_ready":
                session.ready = True
            elif entry.get("customType") == "harness_budget_exhausted":
                session.exhausted = True
            elif entry.get("customType") == "harness_question":
                session.questions.append(data)
                with self._condition:
                    self._question_order.append((data["instance_id"], data["call_id"]))
                    self._condition.notify_all()
            elif entry.get("customType") == "harness_gpu_request" and (
                self.gpu is not None and session.role == "worker"
            ):
                session.gpu_requests.append(data)

    def _answer_gpu(self, session: _Session, request: dict, deadline: float) -> None:
        assert self.gpu is not None
        reply = {"call_id": request["call_id"]}
        try:
            experiment = self._experiment(session)
            args = request.get("args")
            if type(experiment) is not int or not isinstance(args, dict):
                raise RelayError("GPU tools require an assigned experiment and object arguments")
            name = request.get("name")
            if name == "run_gpu":
                context = session.handle.context
                mounts = tuple(
                    m for m in context.mounts if m.target != "/materials/host/request.jsonl"
                )
                result = self.gpu.submit(experiment, context.workspace, mounts, args)
            elif name == "gpu_status":
                result = self.gpu.status(experiment, args, deadline=deadline)
            elif name == "gpu_cancel":
                result = self.gpu.cancel(experiment, args)
            else:
                raise RelayError("Unknown GPU tool")
            reply["result"] = result
        except (RelayError, OSError) as error:
            reply["error"] = str(error)
        result = self._command(
            session,
            {"type": "prompt", "message": "/__harness_gpu_reply " + json.dumps(reply)},
            deadline,
        )
        if (result or {}).get("data", {}).get("disposition") != "handled":
            raise AgentError("Worker did not handle the GPU tool reply")

    def _answer_question(self, session: _Session, question: dict, deadline: float) -> None:
        key = (question["instance_id"], question["call_id"])
        while True:
            observation = self._poll(session)
            if not observation.running or time.monotonic() >= deadline:
                raise AgentError("Worker exited or timed out while awaiting the planner")
            with self._condition:
                if self._question_order[0] == key:
                    break
                self._condition.wait(min(0.05, max(0, deadline - time.monotonic())))
        if session.on_question is None:
            raise AgentError("No planner question handler was provided for this worker")
        previous = getattr(self._local, "reservation", None)
        self._local.reservation = session.reservation
        try:
            answer = session.on_question(question["question"])
        finally:
            if previous is None:
                del self._local.reservation
            else:
                self._local.reservation = previous
        # In batch mode consultation spends the asking assumption's allowance.
        # Refresh the worker's native pre-entry cap before unblocking its tool.
        self._budget(session, deadline)
        reply = self._command(
            session,
            {
                "type": "prompt",
                "message": "/__harness_answer "
                + json.dumps(
                    {"call_id": question["call_id"], "answer": answer}, ensure_ascii=False
                ),
            },
            deadline,
        )
        if (reply or {}).get("data", {}).get("disposition") != "handled":
            raise AgentError("Worker did not handle the planner's answer")
        # 'handled' alone is not delivery. Release the FIFO only once this exact
        # tool call has returned; do not wait for the worker's whole assignment.
        while question["call_id"] not in session.question_ends:
            observation = self._poll(session)
            if not observation.running or time.monotonic() >= deadline:
                raise AgentError("Worker did not finish receiving the planner's answer")
            time.sleep(0.005)
        if not session.question_ends.pop(question["call_id"]):
            raise AgentError("Worker's ask_planner tool failed")
        with self._condition:
            self._question_order.popleft()
            self._condition.notify_all()

    def _send(self, session: _Session, command: dict):
        ticket = session.handle.send(command)
        if command.get("type") in {"prompt", "steer", "follow_up"} and not command.get(
            "message", ""
        ).startswith(("/__harness_ready ", "/__harness_gpu_reply ")):
            emit(
                self.root.parent,
                "host_message",
                role=session.role,
                instance=session.private.name,
                experiment=self._experiment(session),
                command=command,
                message=command.get("message"),
                request=session.request_delta,
                request_path=str(session.host / "request.jsonl"),
                request_line=session.request_line,
                system_prompt=session.prompt,
            )
        return ticket

    def _command(
        self, session: _Session, command: dict, deadline: float, *, settle=False, ready=False
    ):
        if time.monotonic() >= deadline:
            raise AgentError("Role deadline exceeded")
        if settle:
            session.handle.state.settled = False
        ticket = self._send(session, command)
        assert ticket is not None
        while True:
            observation = self._poll(session)
            if settle and session.role == "worker" and session.questions:
                self._answer_question(session, session.questions.popleft(), deadline)
            if settle and session.gpu_requests:
                self._answer_gpu(session, session.gpu_requests.popleft(), deadline)
            if ticket.error or (ticket.response and not ticket.response.get("success")):
                raise AgentError("Pi rejected the host command")
            if (
                ticket.finished
                and (not settle or session.handle.state.settled)
                and (not ready or session.ready)
            ):
                return ticket.response
            if time.monotonic() >= deadline:
                raise AgentError("Role deadline exceeded")
            if not observation.running:
                reason = observation.closure.reason if observation.closure else "process_exit"
                raise AgentError(
                    f"Pi exited before the role settled: {session.role} "
                    f"{session.handle.context.principal.instance_id}; "
                    f"reason={reason}; returncode={observation.returncode}"
                )
            time.sleep(min(0.005, max(0, deadline - time.monotonic())))

    def _launch(
        self,
        role: str,
        workspace: Path,
        mounts: tuple[RestrictedMount, ...],
        signature: tuple,
        deadline: float,
        reservation: _Reservation,
        *,
        mode: str,
        current_candidate: str | None = None,
    ) -> _Session:
        config = self._config(role)
        with self._lock:
            self._sequence += 1
            instance = f"{role}_{self._sequence}"
        folder = (
            workspace.name + ("-worker" if role == "worker" else "-reviewer")
            if role in {"worker", "experiment_reviewer"}
            else role
        )
        private = self.root / folder
        private.mkdir(mode=0o700, exist_ok=True)
        for name in ("logs", "host", "host/launches"):
            (private / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        (private / "pi-home").mkdir(mode=0o700, exist_ok=True)
        with self._lock:
            launch_number = self._launches.get(folder, 0) + 1
            self._launches[folder] = launch_number
        separator = {
            "type": "role_launch",
            "launch": launch_number,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "instance_id": instance,
        }
        for filename in ("trajectory.jsonl", "stderr.log"):
            with (private / "logs" / filename).open("a") as stream:
                stream.write(json.dumps(separator) + "\n")
        emit(self.root.parent, "role_launch", role=role, instance=folder, **separator)
        home, host = private / "pi-home", private / "host"
        # Resume copies request context into a fresh runner; ordinary in-run
        # process reopens have a launch count and must not announce an interruption.
        interrupted = launch_number == 1 and (host / "request.jsonl").is_file()
        snapshot = config.get("snapshot", config.get("models"))
        if not isinstance(snapshot, dict):
            if not snapshot:
                raise AgentError("Provide snapshot or models; no implicit model catalog")
            snapshot = json.loads(Path(snapshot).expanduser().read_text())
        _json(home / "models.json", snapshot)
        _json(home / "auth.json", {})
        _json(
            home / "settings.json",
            {
                "defaultProvider": config["provider"],
                "defaultModel": config["model"],
                "defaultThinkingLevel": config["thinking"],
                "enabledModels": [config["provider"] + "/" + config["model"]],
                "defaultTools": config["default_tools"],
                **({"compaction": config["compaction"]} if "compaction" in config else {}),
                "cacheWarming": "off",
                "enableAnalytics": False,
                "retry": {
                    "enabled": True,
                    "maxRetries": 12,
                    "baseDelayMs": 10000,
                    "maxAgentDelayMs": 900000,
                    "provider": {"maxRetries": 0},
                },
            },
        )
        reviewer = role == "experiment_reviewer"
        writable = home if reviewer else workspace
        if reviewer:
            (writable / "home").mkdir(parents=True, exist_ok=True)
        if config["web_search_config"] or config["lsp_dir"]:
            lsp_mounts = mounts
            if reviewer:
                lsp_mounts += (RestrictedMount(workspace, f"/work/{workspace.name}"),)
            elif role == "finish_reviewer" and current_candidate:
                # The selected experiment is visible through the read-only shared /work mount.
                parts = Path(current_candidate).parts
                if len(parts) >= 3 and parts[:2] == ("/", "work") and ".." not in parts:
                    name = parts[2]
                    lsp_mounts += (RestrictedMount(workspace.parent / name, f"/work/{name}"),)
            install_pi_home_extras(home, writable / "home/.pi/agent", config, lsp_mounts)
        _json(
            host / "role.json",
            {
                "instance_id": instance,
                "role": role,
                **{key: config[key] for key in ("provider", "model")},
                **({"gpu_tools": True} if self.gpu is not None and role == "worker" else {}),
            },
        )
        # Only the task request is mounted; role/budget records remain host-private.
        (host / "request.jsonl").touch(exist_ok=True)
        _json(host / "budget.json", {"max_calls": 0, "deadline_ms": 0})
        prompts = resource_path("config/harness-roles")
        (host / "prompt.md").write_text(
            (prompts / "common.md").read_text() + "\n\n" + (prompts / f"{role}.md").read_text()
        )
        stack = ExitStack()
        try:
            resources = stack.enter_context(
                provider_runtime(
                    private,
                    {
                        **config,
                        "run_seconds": max(1, math.ceil(self.deadline - time.monotonic())),
                        "runtime_env": str(self.runtime_env),
                        "node_modules": str(self.node_modules),
                    },
                    on_refresh=self._token_refresh_event,
                )
            )
            pairs = []
            if resources.model_socket is not None:
                pairs.append(f"{MODEL_PORT}=/run/relay-model.sock")
            if resources.proxy_socket is not None:
                pairs.append("3128=/run/relay-proxy.sock")
            role_args = pi_args(config)
            # Keep raw conversations outside the shared research tree for every role.
            name = "reviewer" if role == "experiment_reviewer" else role
            session_name = folder if role in {"worker", "experiment_reviewer"} else workspace.name
            session_directory = self.root.parent / "sessions" / session_name
            session_directory.mkdir(parents=True, exist_ok=True)
            if not (home / "sessions").is_symlink():
                (home / "sessions").symlink_to(
                    session_directory.absolute(), target_is_directory=True
                )
            role_args[role_args.index("--session-dir") + 1] = "/pi/shared-sessions"
            if role == "worker":
                role_args.extend(("--session", "/pi/shared-sessions/worker.jsonl"))
            else:
                role_args.extend(("--session-id", name))
            pi = (
                "/opt/node/bin/node",
                PI_CLI,
                *role_args,
                "--models",
                config["provider"] + "/" + config["model"],
                "-e",
                "/opt/harness/harness-accounting/index.ts",
            )
            command = (
                ("/opt/venv/bin/python", "-I", "/opt/harness/boot.py", *pairs, "--", *pi)
                if pairs
                else pi
            )
            principal = Principal("harness", instance, role, instance, 1)
            context = RuntimeContext(
                principal,
                {"id": instance, "sha256": digest({"role": role, "instance": instance})},
                workspace,
                private / "logs",
                self.runtime_env,
                command,
                self.deadline if role == "planner" else deadline,
                mounts=(
                    *mounts,
                    RestrictedMount(host / "request.jsonl", "/materials/host/request.jsonl"),
                ),
                pi_home=home,
                compact_log=True,
                append_logs=True,
                output_limit=128 * 1024 * 1024,
                node=Path(shutil.which("node") or "/missing"),
                node_modules=self.node_modules,
                workspace_writable=not reviewer,
                shared_workspace=workspace.parent,
                pi_session_dir=session_directory,
                cpus=1 if role == "planner" else len(reservation.cpus),
                startup_seconds=min(NAMESPACE_STARTUP_SECONDS, max(0, deadline - time.monotonic())),
                model_socket=resources.model_socket,
                proxy_socket=resources.proxy_socket,
                secret_env=resources.secrets,
                lock_pi_config=True,
                account_calls=True,
                extra_ro=(
                    *read_only_mounts(config),
                    (host / "prompt.md", "/task.md"),
                    (
                        resource_path("pi-extensions/harness-accounting"),
                        "/opt/harness/harness-accounting",
                    ),
                    (
                        resource_path("pi-extensions/research-tools/accounting.ts"),
                        "/opt/harness/research-tools/accounting.ts",
                    ),
                    (PACKAGE_ROOT / "netfwd.py", "/opt/harness/netfwd.py"),
                    (PACKAGE_ROOT / "harness/pi_boot.py", "/opt/harness/boot.py"),
                ),
            )
            sandbox_resources = {
                "cpus": context.cpus,
                "cpu_ids": list(reservation.cpus[: context.cpus]),
                "gpus": 0,  # This restricted sandbox exposes no GPU devices.
                "memory_scope": "shared_job",
            }
            worker_resources = (
                worker_resource_message(
                    sandbox_resources["cpus"],
                    self.config.get("max_workers", 1),
                    self.gpu.config if self.gpu is not None else None,
                    local_gpu_cpus=self.gpu.local_cpus if self.gpu is not None else None,
                )
                if role == "worker"
                else ""
            )
            # Linux affinity is thread-local. Popen and the existing taskset builder
            # inherit this slot; restoring this thread cannot expand the child's CPUs.
            original_affinity = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, reservation.cpus)
                handle = RuntimeRegistry().launch(
                    {
                        "id": instance,
                        "kind": {"planner": "launch_planner", "worker": "launch_worker"}.get(
                            role, "launch_review"
                        ),
                    },
                    context,
                )
            finally:
                os.sched_setaffinity(0, original_affinity)
            session = _Session(
                role,
                private,
                host,
                signature,
                handle,
                stack,
                reservation,
                resources,
                interrupted=interrupted,
                worker_resources=worker_resources,
            )
            with self._lock:
                self._sessions.append(session)
                if handle.process is not None:
                    self._guard_sessions[handle.process.pid] = session
                    self._guard_roots = (*self._guard_roots, handle.process.pid)
                closed = self._closed
            if closed:
                self._shutdown(session)
                raise AgentError("Role runner closed during sandbox startup")
            if handle.process is not None:
                argv = handle.process.args
                if isinstance(argv, (list, tuple)):
                    evidence = {
                        "instance_id": instance,
                        "launch": launch_number,
                        "paths": _mount_paths([str(a) for a in argv]),
                        "resources": sandbox_resources,
                    }
                    _json(host / "launches" / f"{launch_number}.json", evidence)
                    _json(host / "paths.json", evidence)
            return session
        except BaseException:
            stack.close()
            raise

    @property
    def provider_quota(self) -> dict:
        with self._lock:
            waiting = sum(time.monotonic() - start for start in self._quota_waiting.values())
            return {
                "switches": self._quota_switches,
                "waits": self._quota_waits,
                "wait_seconds": round(self._quota_wait_seconds + waiting, 3),
            }

    def _token_refresh_event(self, account: str, success: bool) -> None:
        emit(
            self.root.parent,
            "provider_token_refresh",
            account=account,
            result="success" if success else "failed",
        )

    def _quota_recover(self, session: _Session, quota: ProviderQuota, deadline: float) -> None:
        """Share exhausted-account cooldowns and the selected billing account run-wide."""
        account, covers = session.provider.auth_file, session.provider.covers
        if account is None or covers is None:
            raise AgentError("Provider quota recovery requires an account file")
        interval = self.config.get("quota_retry_seconds", 900)
        fields = {
            "role": session.role,
            "instance": session.private.name,
            "instance_id": session.handle.context.principal.instance_id,
            "experiment": self._experiment(session),
        }
        with self._condition:
            if not self._quota_accounts:
                fallbacks = [
                    Path(p).expanduser().resolve() for p in self.config.get("auth_fallbacks", [])
                ]
                self._quota_accounts = list(dict.fromkeys([account, *fallbacks]))
            delay = max(1, quota.reset_seconds) if quota.reset_seconds is not None else interval
            self._quota_until[account] = time.monotonic() + delay
            self._condition.notify_all()
            while True:
                if self._closed:
                    raise AgentError("Role runner closed")
                now = time.monotonic()
                if now >= deadline:
                    raise AgentError("Run time budget exhausted while waiting for provider quota")
                preferred = self._active_auth or account
                accounts = list(dict.fromkeys([preferred, *self._quota_accounts]))
                # Accounts whose access token cannot cover the remaining run are retried later.
                # Recovered accounts that still cannot cover the run get a fresh cooldown, so the
                # wait below never computes a non-positive timeout and spins.
                ready = []
                for candidate in accounts:
                    if self._quota_until.get(candidate, 0) > now:
                        continue
                    # Host auth may block on I/O. Let other roles keep accounting
                    # and running while this role checks a fallback.
                    self._condition.release()
                    try:
                        eligible = covers(
                            candidate,
                            deadline,
                            self.config
                            | {
                                "runtime_env": str(self.runtime_env),
                                "node_modules": str(self.node_modules),
                            },
                            self._token_refresh_event,
                        )
                    finally:
                        self._condition.acquire()
                    if self._closed:
                        raise AgentError("Role runner closed")
                    checked = time.monotonic()
                    if self._quota_until.get(candidate, 0) > checked:
                        continue  # Another role hit quota while the lock was released.
                    if eligible:
                        ready.append(candidate)
                    else:
                        self._quota_until[candidate] = checked + interval
                now = time.monotonic()
                if now >= deadline:
                    raise AgentError("Run time budget exhausted while waiting for provider quota")
                # Later probes can release the lock after an earlier account was checked.
                ready = [p for p in ready if self._quota_until.get(p, 0) <= now]
                # Try unused fallbacks in order before cycling recovered accounts.
                available = next((p for p in ready if p not in self._quota_until), None)
                if available is None:
                    available = next(iter(ready), None)
                if available is not None:
                    previous = self._active_auth or account
                    self._active_auth = available
                    if previous != available:
                        self._quota_switches += 1
                        emit(
                            self.root.parent,
                            "provider_quota",
                            **fields,
                            action="switch",
                            account=available.parent.name,
                        )
                    self._condition.notify_all()
                    return
                first_ready = min(self._quota_until.get(p, 0) for p in accounts)
                seconds = min(deadline, first_ready) - now
                if seconds <= 0:
                    # A cooldown expired during another account's bounded Pi refresh.
                    continue
                self._quota_waits += 1
                key = fields["instance_id"]
                self._quota_waiting[key] = now
                emit(
                    self.root.parent,
                    "provider_quota",
                    **fields,
                    action="wait",
                    account=account.parent.name,
                    retry_seconds=round(seconds, 3),
                )
                try:
                    self._condition.wait_for(
                        lambda: (
                            self._closed
                            or any(
                                self._quota_until.get(p, 0) <= time.monotonic() for p in accounts
                            )
                        ),
                        timeout=seconds,
                    )
                finally:
                    self._quota_wait_seconds += time.monotonic() - self._quota_waiting.pop(key)

    def _restart(
        self, previous: _Session, workspace: Path, mounts: tuple, deadline: float
    ) -> _Session:
        """Relaunch the process while retaining the native session and current request."""
        self._shutdown(previous)
        session = self._launch(
            previous.role,
            workspace,
            mounts,
            previous.signature,
            deadline,
            previous.reservation,
            mode=previous.request.get("mode", previous.role),
            current_candidate=previous.request.get("current_candidate"),
        )
        try:
            session.on_question = previous.on_question
            session.request = previous.request
            session.request_delta, session.request_line = (
                previous.request_delta,
                previous.request_line,
            )
            session.prompt = previous.prompt
            self._prepare_session(session, deadline)
        except BaseException:
            self._shutdown(session)
            raise
        return session

    def _prepare_session(self, session: _Session, deadline: float) -> None:
        self._budget(session, deadline)
        if session.ready:
            return
        check = self._command(session, {"type": "get_state"}, deadline)
        state = (check or {}).get("data", {})
        config = self._config(session.role)
        if (
            state.get("model", {}).get("provider") != config["provider"]
            or state.get("model", {}).get("id") != config["model"]
            or state.get("thinkingLevel") != config["thinking"]
        ):
            raise AgentError("Pi startup model/thinking does not match config")
        commands = self._command(session, {"type": "get_commands"}, deadline)
        readiness = [
            item
            for item in (commands or {}).get("data", {}).get("commands", [])
            if item.get("name") == "__harness_ready"
        ]
        if (
            len(readiness) != 1
            or readiness[0].get("source") != "extension"
            or readiness[0].get("sourceInfo", {}).get("path")
            != "/opt/harness/harness-accounting/index.ts"
        ):
            # Unknown slash commands can invoke a model: verify before sending.
            raise AgentError("Pi accounting readiness command is unavailable")
        self._control(
            session,
            {
                "config": json.loads((session.host / "role.json").read_text()),
                "budget": json.loads((session.host / "budget.json").read_text()),
            },
            deadline,
        )
        if self.gpu is not None and session.role == "worker":
            commands = self._command(session, {"type": "get_commands"}, deadline)
            if not any(
                item.get("name") == "__harness_gpu_reply"
                and item.get("source") == "extension"
                and item.get("sourceInfo", {}).get("path")
                == "/opt/harness/harness-accounting/index.ts"
                for item in (commands or {}).get("data", {}).get("commands", [])
            ):
                raise AgentError("Pi GPU reply command is unavailable")

    def _shutdown(self, session: _Session) -> None:
        with session.closing:
            if session.disposed:
                return
            try:
                observation = session.handle.stop(min(self.deadline, time.monotonic() + 0.2))
                self._events(session, observation.events)
                session.handle.dispose()
                # dispose drains the native transport before closing its streams.
                self._events(session, session.handle.poll().events)
            finally:
                session.resources.close()
                if session.handle.receipt is not None:
                    with self._condition:
                        session.disposed = True
                        session.reservation.remaining -= session.grants
                        session.grants = 0
                        if session.handle.process is not None:
                            self._guard_roots = tuple(
                                pid
                                for pid in self._guard_roots
                                if pid != session.handle.process.pid
                            )
                        if session in self._sessions:
                            self._sessions.remove(session)
                        if self._planner is session:
                            self._planner = None
                        self._condition.notify_all()

    def act(
        self,
        role: str,
        request: dict,
        *,
        inputs: dict[str, Path],
        materials: dict[str, Path],
        workspace: Path,
        deadline: float,
        on_question: Callable[[str], str] | None = None,
    ) -> dict:
        effective = min(self.deadline, deadline)
        if not math.isfinite(deadline) or time.monotonic() >= effective:
            raise AgentError("Role deadline exceeded")
        scoped = getattr(self._local, "reservation", None) is not None
        pending_workers = len(request.get("running_experiments", [])) + len(
            request.get("queued_experiments", [])
        )
        experiment = request.get("number") if role == "worker" else None
        worker_submitted = False
        reservation = self._claim(role, effective)
        try:
            workspace = workspace.absolute()
            workspace.mkdir(parents=True, exist_ok=True)
            if workspace.is_symlink():
                raise AgentError("Role workspace must not be a symlink")
            inside = "/work/" + workspace.name
            inside_response = response_path(role, inside)
            request = {
                **request,
                "workspace": inside,
                "output_directory": inside + "/output",
                "response_path": inside_response,
            }
            response = workspace / Path(inside_response).name
            if role != "experiment_reviewer":
                response.unlink(missing_ok=True)
            if role == "worker":
                (workspace / "output").mkdir(exist_ok=True)
            mounts = self._mounts(inputs, materials)
            if self.gpu is not None and type(experiment) is int:
                mounts += self.gpu.recovery_mounts(experiment)
            signature = (str(workspace), tuple((str(m.source), m.target) for m in mounts))
            resume_worker = (
                role == "worker"
                and (
                    self.root.parent / "sessions" / f"{workspace.name}-worker" / "worker.jsonl"
                ).is_file()
            )
            session = self._planner if role == "planner" else None
            account_restart = (
                session is not None
                and session.signature == signature
                and session.provider.quota is not None
                and self._active_auth is not None
                and session.provider.auth_file != self._active_auth
            )
            # Consultations reopen the planner on the asking assumption's CPU slot.
            if session is not None and (
                scoped or session.signature != signature or account_restart
            ):
                self._shutdown(session)
                session = None
            if session is None:
                session = self._launch(
                    role,
                    workspace,
                    mounts,
                    signature,
                    effective,
                    reservation,
                    current_candidate=request.get("current_candidate"),
                    mode=request.get(
                        "mode",
                        "plan"
                        if role == "planner"
                        else "repair"
                        if request.get("repair")
                        else role,
                    ),
                )
            else:
                session.reservation = reservation
            session.on_question = on_question
            try:
                if role == "experiment_reviewer":
                    response = session.private / "pi-home" / response.name
                    response.unlink(missing_ok=True)
                if role == "planner":
                    request.setdefault("mode", "plan")
                delta, line = append_request(
                    session.host / "request.jsonl", request, full=session.interrupted
                )
                _json(
                    session.host / "context.json",
                    {
                        key: value
                        for key, value in request.items()
                        if key in HOST_FIELDS | {"number"} and key != "history"
                    },
                )
                session.request = request
                session.request_delta, session.request_line = delta, line
                emit(
                    self.root.parent,
                    "role_request",
                    role=role,
                    instance=session.private.name,
                    request=delta,
                    request_path=str(session.host / "request.jsonl"),
                    request_line=line,
                )
                session.prompt = (session.host / "prompt.md").read_text()
                self._prepare_session(session, effective)
                required = request.get("response_required", REQUIRED[role])
                opening = (
                    ""
                    if session.interrupted
                    else f"You are the {role}. Perform only this role, not the other roles "
                    "described in the task. "
                )
                writable = inside_response.rsplit("/", 1)[0]
                readonly = "All" if role == "experiment_reviewer" else "Other"
                message = (
                    opening + "Apply field updates from /materials/host/request.jsonl in order. "
                    "Follow task.instructions and task.role_instruction for your role. "
                    f"Your writable directory is {writable}. "
                    f"{readonly} /work directories are read-only. "
                    f"Write the final JSON object to {request['response_path']}. "
                    "Required response fields: " + json.dumps(required)
                )
                if role == "worker":
                    message += (
                        " Reviewers inspect your saved check outputs and source without "
                        "executing candidate code. Keep check scripts self-contained: do not read "
                        "/materials/host/request.jsonl or your other private paths, which hold "
                        "different content or do not exist in other sandboxes; copy the values "
                        "they need into files in your writable directory."
                        " Put check scripts and results in checks/ under your writable directory, "
                        "outside output/. Keep task deliverables under output/."
                    )
                if role == "planner" and request.get("mode") == "answer_question":
                    message = (
                        f"Experiment {request['experiment']}'s worker has asked one question. "
                        "Read /materials/host/request.jsonl for its assignment and question. "
                        "Answer only this current question; your complete answer will be returned "
                        "to that specific worker as its ask_planner tool result. "
                        'Do not submit experiments. Write {"answer": "your full reply"} '
                        f"to {request['response_path']}. "
                    )
                elif role == "planner":
                    completed = request.get("completed_experiments", [])
                    if completed:
                        lines = []
                        for item in completed:
                            number = item["number"]
                            lines.append(
                                f"Experiment {number} has finished execution, evaluation and "
                                f"review. Evaluation: {item['evaluation_path']}. "
                                f"Implementation: {item.get('implementation') or 'missing'}."
                            )
                            if item.get("retries_exhausted"):
                                lines.append("Its review still has unresolved repair findings.")
                        lines.append(
                            "Read /materials/host/request.jsonl for the reviews "
                            "and results in completed_experiments, "
                            f"then write your decision to {request['response_path']}."
                        )
                        message = "\n".join(lines)
                if role == "experiment_reviewer":
                    message = (
                        "RESULT REVIEW ONLY, after worker execution and evaluation. "
                        "Inspect request.current_candidate in the read-only experiment directory. "
                        + message
                    )
                    if request.get("incremental"):
                        message += (
                            " This is an incremental review of the same assumption. "
                            "Check prior_findings, the repaired files in the same folder and the "
                            "new evaluation. Keep earlier approvals for unaffected parts; "
                            "report unresolved findings or new defects caused by these changes."
                        )
                if role == "finish_reviewer":
                    if request.get("repair_round", 0):
                        message = (
                            "A new delivery is ready after the previous implementation repair. "
                            "Recheck prior_findings against request.selection.candidate and "
                            "/materials/delivery using /materials/host/request.jsonl "
                            "with field updates applied in order. "
                            "Keep conclusions for unaffected parts. "
                        )
                    else:
                        message = (
                            "The selected candidate's delivery is ready for final review. "
                            "Read /materials/host/request.jsonl, "
                            "request.selection.candidate and "
                            "/materials/delivery. "
                        )
                    message += (
                        "Use the host's delivery_execution facts and generation materials when "
                        f"checking the delivery phase. Write {request['response_path']} "
                        "with verdict, "
                        "feedback and a separate boolean goal_met."
                    )
                if role == "worker":
                    message += (
                        ". Implement request.instruction and create every task.outputs file under "
                        "request.output_directory before responding; "
                        "do not submit planner experiments."
                    )
                if role == "worker" and request.get("repair") and resume_worker:
                    message = (
                        f"Address the review findings in {request['workspace']}/review.json: "
                        f"{request['repair'].get('feedback', '')}\n"
                        f"The evaluation is at {request['evaluation_path']}; "
                        "read request.evaluation from "
                        "/materials/host/request.jsonl for the previous result. "
                        f"Fix the implementation in the same {request['output_directory']} "
                        "without changing the hypothesis. "
                        f"When finished, write {request['response_path']} in the original "
                        'response format: {"summary":"changed files, checks actually performed, '
                        'unresolved assumptions"}.'
                    )
                if session.interrupted:
                    if self.gpu is not None and role == "worker":
                        message = (
                            "The run was interrupted. Background shell commands were terminated. "
                            "Use gpu_status to check any GPU jobs from this experiment. Check your "
                            "files for completeness before continuing the assignment.\n\n" + message
                        )
                    else:
                        message = (
                            "The job was interrupted, and all background commands running at "
                            "the time were terminated; their results will not arrive. Check the "
                            "existing files in your working directory for completeness, then "
                            "continue the current "
                            "assignment.\n\n" + message
                        )
                # A repair that reopens the worker's original session already has these facts.
                if session.worker_resources and not (request.get("repair") and resume_worker):
                    message += "\n\n" + session.worker_resources
                provider_retried = False
                quota_retried = False
                if account_restart:
                    message = _with_restart_note(QUOTA_RESTART_NOTE, message)
                for attempt in range(2):
                    while True:
                        if (
                            session.provider.quota is not None
                            and self._active_auth is not None
                            and session.provider.auth_file != self._active_auth
                        ):
                            session = self._restart(session, workspace, mounts, effective)
                            message = _with_restart_note(QUOTA_RESTART_NOTE, message)
                        session.last_provider_error = None
                        self._command(
                            session, {"type": "prompt", "message": message}, effective, settle=True
                        )
                        quota = (
                            session.provider.quota(session.last_provider_error)
                            if session.provider.quota is not None and session.last_provider_error
                            else None
                        )
                        if quota is not None:
                            quota_retried = True
                            self._quota_recover(session, quota, effective)
                            session = self._restart(session, workspace, mounts, effective)
                            message = _with_restart_note(QUOTA_RESTART_NOTE, message)
                            continue
                        if quota_retried and not session.last_provider_error:
                            emit(
                                self.root.parent,
                                "provider_quota",
                                role=role,
                                instance=session.private.name,
                                instance_id=session.handle.context.principal.instance_id,
                                experiment=self._experiment(session),
                                action="resume",
                                account=session.provider.auth_file.parent.name
                                if session.provider.auth_file
                                else "",
                            )
                            quota_retried = False
                        refresh = session.provider.refresh
                        if (
                            refresh is None
                            or not session.last_provider_error
                            or not refresh.matches(session.last_provider_error)
                        ):
                            break
                        fields = {
                            "role": role,
                            "instance": session.private.name,
                            "instance_id": session.handle.context.principal.instance_id,
                            "experiment": request.get(
                                "number",
                                request.get(
                                    "experiment", request.get("selection", {}).get("number")
                                ),
                            ),
                        }
                        if provider_retried:
                            emit(
                                self.root.parent,
                                "provider_auth_refresh",
                                **fields,
                                result="retry_exhausted",
                            )
                            raise AgentError(refresh.failure_message)
                        try:
                            changed = refresh.reload(effective)
                        except RelayError as error:
                            emit(
                                self.root.parent,
                                "provider_auth_refresh",
                                **fields,
                                result="reload_failed",
                            )
                            raise AgentError(refresh.failure_message) from error
                        if not changed:
                            emit(
                                self.root.parent,
                                "provider_auth_refresh",
                                **fields,
                                result="unchanged",
                            )
                            raise AgentError(refresh.failure_message)
                        try:
                            session = self._restart(session, workspace, mounts, effective)
                        except Exception:
                            emit(
                                self.root.parent,
                                "provider_auth_refresh",
                                **fields,
                                result="relaunch_failed",
                            )
                            raise
                        emit(
                            self.root.parent,
                            "provider_auth_refresh",
                            **fields,
                            result="restarted",
                            new_instance_id=session.handle.context.principal.instance_id,
                        )
                        message = _with_restart_note(AUTH_RESTART_NOTE, message)
                        provider_retried = True
                    try:
                        value = read_response(response)
                        if role == "worker":
                            outputs = request.get("task", {}).get("outputs", [])
                            if outputs:
                                check_outputs(workspace / "output", tuple(outputs))
                        missing = [key for key in required if key not in value]
                        if missing:
                            raise ValueError(
                                "Response is missing required fields: " + ", ".join(missing)
                            )
                        if role == "planner":
                            if request.get("mode") == "answer_question":
                                if (
                                    not isinstance(value.get("answer"), str)
                                    or not value["answer"].strip()
                                ):
                                    raise ValueError("Planner must write a nonempty answer")
                            else:
                                if (
                                    not parse_experiments(
                                        value,
                                        request.get("remaining_candidates"),
                                        submitted={
                                            item["number"] for item in request.get("history", [])
                                        },
                                        allow_empty=bool(pending_workers),
                                    )
                                    and value["stop"]
                                    and not pending_workers
                                    and "history" in request
                                ):
                                    selected_result(
                                        value, request.get("baseline"), request.get("history", [])
                                    )
                        elif role == "worker":
                            validate_worker_response(value)
                        else:
                            validate_review(value, finish=role == "finish_reviewer")
                    except (OSError, ValueError, RelayError) as error:
                        if attempt:
                            raise AgentError(
                                "Missing or invalid response after one correction"
                                + (
                                    f"; last provider error: {session.last_provider_error}"
                                    if session.last_provider_error
                                    else ""
                                )
                            ) from error
                        assignment = (
                            f"planner answer to experiment {request['experiment']}'s worker"
                            if request.get("mode") == "answer_question"
                            else role
                        )
                        emit(
                            self.root.parent,
                            "format_correction",
                            role=role,
                            instance=session.private.name,
                            experiment=request.get("number"),
                            issue=str(error),
                        )
                        planning = role == "planner" and request.get("mode") != "answer_question"
                        outputs = (
                            ". "
                            if planning or role == "experiment_reviewer"
                            else " and complete any missing task outputs. "
                        )
                        boundary = (
                            "You may submit experiments in your corrected planning response."
                            if planning
                            else "Do not start a new experiment or repeat the full review."
                        )
                        message = (
                            "FORMAT/OUTPUT CORRECTION ONLY for your current "
                            f"{assignment} assignment. "
                            f"Issue: {error}. Write or update {request['response_path']} "
                            "with required "
                            f"fields {json.dumps(required)}{outputs}"
                            "Preserve existing valid conclusions and completed work; fix only this "
                            f"reported issue. {boundary}"
                        )
                        continue
                    session.interrupted = False
                    if role == "planner" and request.get("mode") != "answer_question":
                        # An idle planner must not retain allowance while another role runs.
                        self._budget(session, time.monotonic(), idle=True)
                        with self._lock:
                            self._planner = session
                    else:
                        self._shutdown(session)
                    worker_submitted = role == "worker"
                    return value
                raise AssertionError("unreachable")
            except BaseException:
                self._shutdown(session)
                raise
        finally:
            try:
                if type(experiment) is int:
                    self.cancel_gpu_experiment(
                        experiment,
                        "worker submitted result" if worker_submitted else "worker stopped",
                    )
            finally:
                if not scoped:
                    self._release(reservation)

    def cancel_gpu_experiment(self, experiment: int, reason: str) -> None:
        if self.gpu is not None:
            self.gpu.cancel_experiment(experiment, reason)

    def restore_gpu(self, source: Path) -> None:
        if self.gpu is not None:
            self.gpu.restore(source)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        errors = []
        gpu_error = None
        if self.gpu is not None:
            try:
                self.gpu.close()
            except Exception as error:
                gpu_error = error
        while True:
            with self._lock:
                sessions = list(self._sessions)
                active = any(r.active for r in self._reservations)
            if not sessions and not active:
                break
            for session in sessions:
                try:
                    self._shutdown(session)
                except Exception as error:
                    errors.append(error)
            with self._condition:
                if any(r.active for r in self._reservations):
                    self._condition.wait(0.01)
                elif errors:
                    break
        if self._guard is not None:
            self._guard.stop()
            self._memory_events()
            self._guard = None
        if self._evaluator is not None:
            self._evaluator.memory_poll = lambda: None
        self.gpu_shutdown_pending = gpu_error is not None and not errors
        if errors:
            raise AgentError("Failed to close a role sandbox") from errors[0]
        if gpu_error is not None:
            raise AgentError(f"GPU shutdown was not confirmed: {gpu_error}") from gpu_error
