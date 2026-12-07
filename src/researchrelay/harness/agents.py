"""Small synchronous Pi role runner over the existing sandbox and provider runtime.

``root`` owns private role profiles/logs; it is never mounted wholesale. Config uses
the provider/model/thinking, snapshot (object or path), default_tools, extensions
and skills. ``roles`` optionally overrides those fields. Network defaults to logged_proxy.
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
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from .. import memguard, providers
from ..agentbox import MODEL_PORT, PI_CLI, RestrictedMount, validate_role_mount_name
from ..common import RelayError
from ..host_timeouts import NAMESPACE_STARTUP_SECONDS
from ..providers.base import ProviderRun, RecoveryError
from ..runtime.providers import ProviderResources, provider_runtime
from .cancellation import check_cancelled, is_cancelled, wake_on_cancel
from .events import emit
from .pi_launch import (
    DEFAULT_TOOLS,
    PACKAGE_ROOT,
    descriptor_model,
    install_web_config,
    pi_args,
    read_only_mounts,
    resource_path,
    role_config,
)
from .requests import HOST_FIELDS, append_request
from .role_runtime import ManagedHandle, RuntimeContext, RuntimePoll, RuntimeRegistry
from .worker_resources import worker_resource_message

_RETRY_MAX_ATTEMPTS = 12
_RETRY_BASE_DELAY_MS = 10_000
_RETRY_MAX_DELAY_MS = 900_000
_PROVIDER_RETRY_NOTE = (
    "The previous turn ended with a provider error. This request is being resent in the same "
    "session.\n\n"
)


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


@dataclass(frozen=True)
class ToolContext:
    role: str
    workspace: Path
    run_dir: Path
    instance: str
    mounts: tuple[RestrictedMount, ...]
    experiment: int | None
    deadline: float
    after_reply: ExitStack


ToolHandlers = dict[str, Callable[[ToolContext, dict], dict | Future[dict]]]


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
    provider_run: ProviderRun
    experiment: int | None
    interrupted: bool = False
    fresh: bool = False
    closing: threading.Lock = field(default_factory=threading.Lock)
    disposed: bool = False
    calls: set[str] = field(default_factory=set)
    grants: int = 0
    current_call_id: str | None = None
    usage_calls: set[str] = field(default_factory=set)
    ready: bool = False
    exhausted: bool = False
    last_provider_error: str | None = None
    reply_text: str = ""
    tools: ToolHandlers = field(default_factory=dict)
    mode: str = ""
    request_delta: dict = field(default_factory=dict)
    request_line: int = 0
    prompt: str = ""
    tool_requests: deque[dict] = field(default_factory=deque)
    ended_queued_tools: set[str] = field(default_factory=set)
    background_replies: dict[str, Future[dict]] = field(default_factory=dict)
    gpu_notices_pending: set[str] = field(default_factory=set)
    pending_tool: str | None = None
    tool_finished: bool = False
    worker_resources: str = ""
    contributions: bool = False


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
        guard: memguard.MemoryGuard | None = None,
    ):
        if not math.isfinite(deadline) or deadline <= time.monotonic():
            raise AgentError("Run deadline has expired")
        self.root = root.absolute()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.config = config
        self.runtime_env, self.node_modules = runtime_env, node_modules
        self.cpus, self.deadline, self.max_model_calls = cpus, deadline, max_model_calls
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
        self._provider_runs: dict[str, ProviderRun] = {}
        self._local = threading.local()
        self._guard = guard

    def _memory_event(self, session: _Session, event: dict) -> None:
        delivered = False
        if (
            event["killed"]
            and not self._closed
            and not session.disposed
            and session.handle.closure is None
            and session.handle.process is not None
            and session.handle.process.poll() is None
        ):
            try:
                self._send(
                    session, {
                        "type": "prompt",
                        "streamingBehavior": "steer",
                        "message": memguard.message(event),
                    },
                )
                delivered = True
            except Exception:
                # The sandbox may have closed between the live check and send.
                pass
        emit(
            self.root.parent, "memory_guard", **event, role=session.role,
            instance=session.private.name, experiment=session.experiment,
            instance_id=session.handle.context.instance_id, delivered=delivered,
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
            check_cancelled()
            if self._closed or role not in {
                "planner", "worker", "experiment_reviewer", "finish_reviewer"
            }:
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
                    check_cancelled()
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

    def _config(self, role: str, tool_names: tuple[str, ...] = ()) -> dict:
        value = {
            "thinking": "high",
            "network": "logged_proxy",
            "default_tools": list(DEFAULT_TOOLS),
            "extensions": [],
            "skills": [],
            "web_search_config": None,
            **role_config(self.config, role),
        }
        provider = providers.harness_provider(role, value)
        with self._lock:
            if provider.name not in self._provider_runs:
                self._provider_runs[provider.name] = provider.start_run(
                    self.config, self.runtime_env, self.node_modules, self._condition,
                    lambda: self._closed or is_cancelled(), partial(emit, self.root.parent),
                )
            self._provider_runs[provider.name].configure(value)
        tools = list(value["default_tools"])
        incremental = tools and all(tool.startswith(("+", "-")) for tool in tools)
        tools.extend(f"+{name}" if incremental else name for name in tool_names)
        value["default_tools"] = tools
        return value

    @staticmethod
    def _mounts(inputs: dict[str, Path], materials: dict[str, Path]) -> tuple[RestrictedMount, ...]:
        result = []
        for prefix, sources in (("/inputs/data/", inputs), ("/materials/", materials)):
            for name, source in sorted(sources.items()):
                validate_role_mount_name(name)
                source = source.absolute()
                if source.is_symlink():
                    raise AgentError(f"Symlinked role material: {name}")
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
        if self._guard is not None:
            self._guard.dispatch()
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
                    and data.get("instance_id") == session.handle.context.instance_id
                ):
                    self._grant_call(session, data["id"])
        for call_id, pending in list(session.background_replies.items()):
            if pending.done():
                del session.background_replies[call_id]
                self._background_reply(session, {"call_id": call_id, "result": pending.result()})
        return result

    def _background_reply(self, session: _Session, reply: dict) -> None:
        # Internal calls have no tool_execution_end to wait for.
        session.handle.send(
            {"type": "prompt", "message": "/__harness_tool_reply " + json.dumps(reply)}
        )

    def _events(self, session: _Session, events: list[dict]) -> None:
        for event in events:
            if event.get("type") == "agent_start":
                session.last_provider_error = None
                session.reply_text = ""
            if event.get("type") == "message_end":
                message = event.get("message", {})
                if message.get("customType") == "harness_gpu_completion":
                    job_id = (message.get("details") or {}).get("job_id")
                    session.gpu_notices_pending.discard(job_id)
                if message.get("role") == "assistant":
                    if session.role == "planner":
                        session.reply_text = (
                            "\n".join(
                                block["text"]
                                for block in message.get("content", [])
                                if block.get("type") == "text"
                            ).strip()
                            if message.get("stopReason") == "stop"
                            else ""
                        )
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
                            instance_id=session.handle.context.instance_id,
                            experiment=session.experiment,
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
            if event.get("type") == "tool_execution_end":
                call_id = event.get("toolCallId")
                if call_id == session.pending_tool:
                    session.tool_finished = True
                elif isinstance(call_id, str) and any(
                    request["call_id"] == call_id for request in session.tool_requests
                ):
                    session.ended_queued_tools.add(call_id)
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
                    experiment=session.experiment,
                    data=data,
                    provider=data.get("provider"),
                    model=data.get("model"),
                    usage=data.get("usage"),
                    cost=data.get("cost"),
                    price_source=data.get("price_source"),
                    prices=data.get("prices"),
                    trajectory=str(session.private / "logs/trajectory.jsonl"),
                )
            if data.get("instance_id") != session.handle.context.instance_id:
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
            elif entry.get("customType") == "research_model_call" and data.get("phase") == "end":
                if data.get("usage") is not None:
                    session.usage_calls.add(data["call_id"])
                model, cost = data.get("model"), data.get("cost")
                if isinstance(model, str) and isinstance(cost, dict):
                    total = cost.get("total")
                    if isinstance(total, (int, float)):
                        session.provider.on_call(model, total)
            elif entry.get("customType") == "harness_ready":
                session.ready = True
            elif entry.get("customType") == "harness_budget_exhausted":
                session.exhausted = True
            elif entry.get("customType") == "harness_tool_request":
                session.tool_requests.append(data)

    def _dispatch_tool(self, session: _Session, request: dict, deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise AgentError("Role deadline exceeded")
        workspace = session.handle.context.workspace
        reply = {"call_id": request["call_id"]}
        with ExitStack() as after_reply:
            if not request.get("background"):
                # Budget control can poll Pi before we send the actual tool reply.
                session.pending_tool = reply["call_id"]
                session.tool_finished = False
                after_reply.callback(setattr, session, "pending_tool", None)
            context = ToolContext(
                session.role, workspace, self.root.parent, session.private.name,
                session.handle.context.mounts,
                session.experiment, deadline, after_reply,
            )
            previous = getattr(self._local, "reservation", None)
            self._local.reservation = session.reservation
            remaining = session.reservation.remaining
            try:
                handler = session.tools.get(request["name"])
                args = request.get("args")
                if handler is None or not isinstance(args, dict):
                    raise ValueError("Expected a registered host tool and object arguments")
                result = handler(context, args)
                if isinstance(result, Future):
                    session.background_replies[reply["call_id"]] = result
                    session.gpu_notices_pending.add(args["job_id"])
                    return
                reply["result"] = result
            except (OSError, ValueError, RelayError) as error:
                reply["error"] = str(error)
            finally:
                self._local.reservation = previous
            # A handler can spend this role's allowance on a nested role call.
            if not self._rolling and session.reservation.remaining != remaining:
                self._budget(session, deadline)
            if request.get("background"):
                self._background_reply(session, reply)
                return
            response = self._command(
                session,
                {"type": "prompt", "message": "/__harness_tool_reply " + json.dumps(reply)},
                deadline, tool_reply=True,
            )
            if (response or {}).get("data", {}).get("disposition") != "handled":
                raise AgentError("Pi did not handle the host tool reply")

    def _send(self, session: _Session, command: dict):
        ticket = session.handle.send(command)
        if command.get("type") in {"prompt", "steer", "follow_up"} and not command.get(
            "message", ""
        ).startswith(("/__harness_ready ", "/__harness_tool_reply ")):
            emit(
                self.root.parent,
                "host_message",
                role=session.role,
                instance=session.private.name,
                experiment=session.experiment,
                command=command,
                message=command.get("message"),
                request=session.request_delta,
                request_path=str(session.host / "request.jsonl"),
                request_line=session.request_line,
                system_prompt=session.prompt,
            )
        return ticket

    def _command(
        self, session: _Session, command: dict | None, deadline: float, *,
        settle=False, ready=False, tool_reply=False,
        due_message: Callable[[], str | None] | None = None,
    ):
        check_cancelled()
        if time.monotonic() >= deadline:
            raise AgentError("Role deadline exceeded")
        state = session.handle.state
        if settle:
            state.settled = False
        ticket = self._send(session, command) if command is not None else None
        while True:
            check_cancelled()
            observation = self._poll(session)
            if settle:
                self._dispatch_pending_tools(session, deadline)
            if ticket is not None and (
                ticket.error or (ticket.response and not ticket.response.get("success"))
            ):
                detail = ticket.error or (ticket.response or {}).get("error")
                raise AgentError(
                    f"Pi rejected the host command: {detail}"
                    if detail
                    else "Pi rejected the host command"
                )
            if ticket is None or ticket.finished:
                response = ticket.response if ticket is not None else None
                if (
                    due_message is not None and observation.running and time.monotonic() < deadline
                    and (text := due_message())
                ):
                    # Pi chooses whether to steer or start a prompt when it receives this.
                    ticket = self._send(
                        session, {"type": "prompt", "streamingBehavior": "steer", "message": text},
                    )
                elif (
                    (not settle or state.settled)
                    and (not ready or session.ready)
                    and (not tool_reply or session.tool_finished)
                ):
                    return response
            self._wait_for_rpc(session, observation, deadline)

    def _dispatch_pending_tools(self, session: _Session, deadline: float) -> None:
        while session.tool_requests:
            check_cancelled()
            request = session.tool_requests.popleft()
            call_id = request["call_id"]
            if call_id in session.ended_queued_tools:
                session.ended_queued_tools.remove(call_id)
                continue
            self._dispatch_tool(session, request, deadline)

    def _wait_backoff(
        self, session: _Session, delay: float, deadline: float, starts_before: int
    ) -> RuntimePoll:
        until = min(time.monotonic() + delay, deadline)
        while True:
            remaining = until - time.monotonic()
            if remaining > 0:
                with wake_on_cancel(self._condition), self._condition:
                    if self._condition.wait_for(
                        lambda: self._closed or is_cancelled(),
                        timeout=min(0.05, remaining),
                    ):
                        check_cancelled()
                        raise AgentError("Role runner closed")
            observation = self._poll(session)
            if (
                session.handle.state.agent_starts > starts_before
                or not session.handle.state.settled
                or not observation.running
                or time.monotonic() >= until
            ):
                return observation

    def _wait_for_rpc(
        self, session: _Session, observation: RuntimePoll, deadline: float
    ) -> None:
        if time.monotonic() >= deadline:
            raise AgentError("Role deadline exceeded")
        if not observation.running:
            reason = observation.closure[1] if observation.closure else "process_exit"
            raise AgentError(
                f"Pi exited before the role settled: {session.role} "
                f"{session.handle.context.instance_id}; "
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
        experiment: int | None,
        tool_names: tuple[str, ...] = (),
        contributions: bool = False,
    ) -> _Session:
        config = self._config(role, tool_names)
        provider_run = self._provider_runs[config["provider"]]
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
        for name in ("logs", "host"):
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
        snapshot = config.get("snapshot")
        if not isinstance(snapshot, dict):
            if not snapshot:
                raise AgentError("Provide snapshot; no implicit model catalog")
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
                    "maxRetries": _RETRY_MAX_ATTEMPTS,
                    "baseDelayMs": _RETRY_BASE_DELAY_MS,
                    "maxAgentDelayMs": _RETRY_MAX_DELAY_MS,
                    "provider": {"maxRetries": 0},
                },
            },
        )
        reviewer = role == "experiment_reviewer"
        if reviewer:
            (home / "home").mkdir(parents=True, exist_ok=True)
        install_web_config(home, config)
        model = descriptor_model(snapshot, config | {"node_modules": self.node_modules})
        _json(
            host / "role.json",
            {
                "instance_id": instance,
                "role": role,
                **{key: config[key] for key in ("provider", "model")},
                "api": model.get("api"),
                "tools": tool_names,
                **({"contributions": True} if contributions else {}),
            },
        )
        (host / "request.jsonl").touch(exist_ok=True)
        _json(host / "budget.json", {"max_calls": 0, "deadline_ms": 0})
        prompts = resource_path("config/harness-roles")
        prompt = (prompts / "common.md").read_text()
        if mode != "single":
            prompt += "\n\n" + (prompts / f"{role}.md").read_text()
        (host / "prompt.md").write_text(prompt)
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
                    on_refresh=provider_run.token_refreshed,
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
            fresh = not session_directory.exists() or not any(session_directory.iterdir())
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
                "/opt/harness/harness-bridge/index.ts",
            )
            command = (
                ("/opt/venv/bin/python", "-I", "/opt/harness/boot.py", *pairs, "--", *pi)
                if pairs
                else pi
            )
            context = RuntimeContext(
                instance,
                workspace,
                private / "logs",
                self.runtime_env,
                command,
                self.deadline if role == "planner" else deadline,
                mounts=mounts,
                pi_home=home,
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
                lock_pi_config=True,
                extra_ro=(
                    *read_only_mounts(config),
                    (host / "prompt.md", "/task.md"),
                    (
                        resource_path("pi-extensions/harness-bridge"),
                        "/opt/harness/harness-bridge",
                    ),
                    (PACKAGE_ROOT / "netfwd.py", "/opt/harness/netfwd.py"),
                    (PACKAGE_ROOT / "harness/pi_boot.py", "/opt/harness/boot.py"),
                ),
            )
            sandbox_resources = {
                "cpus": context.cpus,
                "cpu_ids": list(reservation.cpus[: context.cpus]),
                "memory_scope": "shared_job",
            }
            worker_resources = (
                worker_resource_message(
                    sandbox_resources["cpus"], self.config.get("max_workers", 1)
                )
                if role == "worker"
                else ""
            )
            # Linux affinity is thread-local. Popen and the existing taskset builder
            # inherit this slot; restoring this thread cannot expand the child's CPUs.
            original_affinity = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, reservation.cpus)
                handle = RuntimeRegistry().launch(context)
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
                provider_run,
                experiment,
                interrupted=interrupted,
                fresh=fresh,
                worker_resources=worker_resources,
                mode=mode,
                contributions=contributions,
            )
            with self._lock:
                self._sessions.append(session)
                if self._guard is not None and handle.process is not None:
                    self._guard.watch(handle.process.pid, partial(self._memory_event, session))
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
                    _json(host / "paths.json", evidence)
            return session
        except BaseException:
            stack.close()
            raise

    @property
    def provider_quota(self) -> dict:
        with self._lock:
            stats: dict[str, int | float] = {}
            for provider in self._provider_runs.values():
                for key, value in provider.quota_stats().items():
                    stats[key] = stats.get(key, 0) + value
            return {"switches": 0, "waits": 0, "wait_seconds": 0.0} | stats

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
            mode=previous.mode,
            experiment=previous.experiment,
            tool_names=tuple(previous.tools),
            contributions=previous.contributions,
        )
        try:
            session.tools = previous.tools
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
        if not any(
            item.get("name") == "__harness_ready"
            for item in (commands or {}).get("data", {}).get("commands", [])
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
                for pending in session.background_replies.values():
                    pending.cancel()
                session.background_replies.clear()
                session.resources.close()
                if session.handle.closure is not None:
                    with self._condition:
                        session.disposed = True
                        session.reservation.remaining -= session.grants
                        session.grants = 0
                        if self._guard is not None and session.handle.process is not None:
                            self._guard.unwatch(session.handle.process.pid)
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
        experiment: int | None,
        message: Callable[[bool, bool, dict, str], str],
        follow_up: Callable[[str], str | None],
        tools: ToolHandlers,
        extra_mounts: tuple[RestrictedMount, ...] = (),
        background_work: Callable[[], bool] | None = None,
        timed_message: tuple[float, Callable[[], str | None]] | None = None,
    ) -> str | None:
        """Evaluate the optional timed message once at its monotonic time, while live.

        The message callback can return None to skip sending it.
        """
        def due_message() -> str | None:
            nonlocal timed_message
            if timed_message is not None and time.monotonic() >= timed_message[0]:
                _, build = timed_message
                timed_message = None
                return build()
            return None

        effective = min(self.deadline, deadline)
        if time.monotonic() >= effective:
            raise AgentError("Role deadline exceeded")
        scoped = getattr(self._local, "reservation", None) is not None
        reservation = self._claim(role, effective)
        try:
            workspace = workspace.absolute()
            workspace.mkdir(parents=True, exist_ok=True)
            if workspace.is_symlink():
                raise AgentError("Role workspace must not be a symlink")
            inside = "/work/" + workspace.name
            request = {**request, "workspace": inside, "output_directory": inside + "/output"}
            if role == "worker":
                (workspace / "output").mkdir(exist_ok=True)
            mounts = self._mounts(inputs, materials) + extra_mounts
            contributions = bool(request.get("task", {}).get("contribution_kinds")) or (
                role == "finish_reviewer" and "contributions" in request
            )
            signature = (str(workspace), mounts, tuple(tools), contributions)
            session = self._planner if role == "planner" else None
            restart_note = (
                session.provider_run.restart_note(session.provider)
                if session is not None and session.signature == signature
                else None
            )
            # Consultations reopen the planner on the asking assumption's CPU slot.
            if session is not None and (
                scoped or session.signature != signature or restart_note
            ):
                self._shutdown(session)
                session = None
            mode = request.get(
                "mode", "plan" if role == "planner" else "repair" if request.get("repair") else role
            )
            if mode == "correct_contributions":
                reservation.remaining -= 1  # Keep one call for finish review.
            if session is None:
                session = self._launch(
                    role,
                    workspace,
                    mounts,
                    signature,
                    effective,
                    reservation,
                    experiment=experiment,
                    tool_names=tuple(tools),
                    mode=mode,
                    contributions=contributions,
                )
            else:
                session.reservation = reservation
            session.tools = tools
            session.mode = mode
            try:
                if role == "planner":
                    request.setdefault("mode", "plan")
                delta, line, previous = append_request(
                    session.host / "request.jsonl", request,
                    full=session.interrupted or session.fresh,
                )
                _json(
                    session.host / "context.json",
                    {
                        key: value
                        for key, value in request.items()
                        if key in HOST_FIELDS | {"number"} and key != "history"
                    },
                )
                session.experiment = experiment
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
                prompt = message(
                    session.fresh, session.interrupted, previous, session.worker_resources,
                )
                run_turn = (
                    self._command if timed_message is None
                    else partial(self._command, due_message=due_message)
                )
                retries: set[str] = set()
                resends = 0
                reminded = waiting = attached = False
                dead: RuntimePoll | None = None
                while True:
                    if attached:
                        attached = False
                        if session.handle.state.settled:
                            if session.tool_requests and dead is not None:
                                self._wait_for_rpc(session, dead, effective)
                            self._dispatch_pending_tools(session, effective)
                        else:
                            dead = None
                            run_turn(session, None, effective, settle=True)
                    else:
                        dead = None
                        if note := session.provider_run.restart_note(session.provider):
                            session = self._restart(session, workspace, mounts, effective)
                            restart_note, waiting = note, False
                        session.last_provider_error = None
                        session.reply_text = ""
                        command = None if waiting else {
                            "type": "prompt",
                            "streamingBehavior": "followUp",
                            "message": (restart_note or "") + prompt,
                        }
                        run_turn(session, command, effective, settle=True)
                    fields = {
                        "role": role,
                        "instance": session.private.name,
                        "instance_id": session.handle.context.instance_id,
                        "experiment": session.experiment,
                    }
                    try:
                        with wake_on_cancel(self._condition):
                            restart = session.provider_run.after_prompt(
                                session.provider, session.last_provider_error, effective,
                                fields, retries,
                            )
                    except RecoveryError as error:
                        check_cancelled()
                        raise AgentError(str(error)) from error.__cause__
                    check_cancelled()
                    if restart is None:
                        if (error_text := session.last_provider_error) is not None:
                            if resends >= _RETRY_MAX_ATTEMPTS:
                                break
                            if dead is not None:
                                self._wait_for_rpc(session, dead, effective)
                            delay_ms = min(_RETRY_BASE_DELAY_MS * 2**resends, _RETRY_MAX_DELAY_MS)
                            delay = delay_ms / 1000
                            if delay >= effective - time.monotonic():
                                break
                            starts_before_backoff = session.handle.state.agent_starts
                            observation = self._wait_backoff(
                                session, delay, effective, starts_before_backoff,
                            )
                            if (
                                session.handle.state.agent_starts > starts_before_backoff
                                or not session.handle.state.settled
                            ):
                                dead = None if observation.running else observation
                                attached, waiting = True, False
                                continue
                            if time.monotonic() >= effective:
                                break
                            if not observation.running:
                                self._wait_for_rpc(session, observation, effective)
                            resends += 1
                            emit(
                                self.root.parent, "provider_retry", **fields,
                                attempt=resends, max_attempts=_RETRY_MAX_ATTEMPTS,
                                delay_ms=delay_ms, error=error_text,
                            )
                            restart_note, waiting = _PROVIDER_RETRY_NOTE, False
                            continue
                        if retry_prompt := follow_up(session.reply_text):
                            if role == "worker" and (
                                session.handle.state.async_bash_pending
                                or session.gpu_notices_pending
                                or (background_work is not None and background_work())
                            ):
                                if dead is not None:
                                    self._wait_for_rpc(session, dead, effective)
                                waiting = True
                                continue
                            if not reminded:
                                if dead is not None:
                                    self._wait_for_rpc(session, dead, effective)
                                prompt, restart_note = retry_prompt, None
                                reminded, waiting = True, False
                                continue
                        break
                    dead = None
                    waiting = False
                    try:
                        session = self._restart(session, workspace, mounts, effective)
                    except Exception:
                        if restart.finished is not None:
                            restart.finished(None)
                        raise
                    if restart.finished is not None:
                        restart.finished(session.handle.context.instance_id)
                    restart_note = restart.note
                session.interrupted = session.fresh = False
                if (
                    role == "planner"
                    and not scoped
                    and session.last_provider_error is None
                    and dead is None
                ):
                    # An idle planner must not retain allowance while another role runs.
                    self._budget(session, time.monotonic(), idle=True)
                    with self._lock:
                        self._planner = session
                else:
                    self._shutdown(session)
                return session.last_provider_error
            except BaseException:
                self._shutdown(session)
                raise
        finally:
            if not scoped:
                self._release(reservation)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        errors = []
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
        if errors:
            raise AgentError("Failed to close a role sandbox") from errors[0]
