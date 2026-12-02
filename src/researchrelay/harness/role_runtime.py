"""Real CPU role/evaluator sandboxes and namespace-bound host closure evidence.

Only fixed host context controls commands/mounts. Each handle owns one bwrap
process/session and its pinned PID namespace, never arbitrary PIDs.
"""

from __future__ import annotations

import json
import math
import os
import select
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path

from .. import providers
from ..agentbox import RestrictedMount, restricted_sandbox_command
from ..host_timeouts import (
    NAMESPACE_STARTUP_SECONDS,
    PROCESS_REAP_SECONDS,
    PROCESS_STOP_SECONDS,
    REGISTRY_LOCK_SECONDS,
)
from ..runtime.rpc import RpcTransport
from ..runtime.state import PiState
from .contracts import Principal, ProtocolError, clone, digest, validate_id, validate_ref


def synchronized(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._mutex:
            return method(self, *args, **kwargs)

    return guarded


class RuntimeError(ProtocolError):
    pass


@dataclass(frozen=True)
class RuntimeContext:
    principal: Principal
    spec_ref: dict
    workspace: Path
    logs: Path
    runtime_env: Path
    command: tuple[str, ...]
    deadline: float
    mounts: tuple[RestrictedMount, ...] = ()
    pi_home: Path | None = None
    node: Path | None = None
    node_modules: Path | None = None
    rpc: bool = True
    workspace_writable: bool = False
    shared_workspace: Path | None = None
    pi_session_dir: Path | None = None
    cpus: int = 1
    startup_seconds: float = NAMESPACE_STARTUP_SECONDS
    output_limit: int = 16 * 1024 * 1024
    compact_log: bool = False
    append_logs: bool = False
    model_socket: Path | None = None
    proxy_socket: Path | None = None
    secret_env: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    lock_pi_config: bool = False
    extra_ro: tuple[tuple[Path, str], ...] = ()
    account_calls: bool = False


def process_status(pid: int) -> tuple[int, str] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        fields = raw[raw.rindex(")") + 2 :].split()
        return int(fields[19]), fields[0]  # Linux stat: field22 starttime, field3 state.
    except (OSError, ValueError, IndexError):
        return None


def same_live_process(pid: int, started: int) -> bool:
    status = process_status(pid)
    return status is not None and status[0] == started and status[1] not in {"Z", "X"}


def live_namespace_members(namespace: int) -> list[int]:
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if entry.stat().st_uid != os.getuid() or (entry / "ns/pid").stat().st_ino != namespace:
                continue
            status = process_status(int(entry.name))
            if status is not None and status[1] not in {"Z", "X"}:
                members.append(int(entry.name))
        except OSError:
            continue
    return members


@dataclass(frozen=True)
class ClosureReceipt:
    id: str
    run_id: str
    instance_id: str
    assignment_id: str
    spec_ref: dict
    workspace_device: int
    workspace_inode: int
    namespace_inode: int
    namespace_init_pid: int
    namespace_init_start: int
    leader_pid: int
    leader_start: int
    returncode: int
    reason: str


@dataclass
class RuntimePoll:
    events: list[dict]
    facts: list[dict]
    closure: ClosureReceipt | None
    running: bool
    returncode: int | None
    protocol_errors: int


class ManagedHandle:
    """Own one bwrap process/session and pinned PID namespace, not arbitrary PIDs."""

    def __init__(self, action: dict, context: RuntimeContext, registry: RuntimeRegistry):
        self._mutex = threading.RLock()
        context = replace(context, spec_ref=clone(context.spec_ref))
        self.action, self.context, self.registry = clone(action), context, registry
        self.state = PiState()
        self.events: list[dict] = []
        self.receipt: ClosureReceipt | None = None
        self.reason = "exited"
        self._closed = False
        self._stdout_eof = False
        self._stderr_eof = False
        self._bytes = 0
        self._namespace_fd = None
        self.transport: RpcTransport | None = None
        self._model_calls: dict[str, str | None] = {}
        self._model_facts: list[dict] = []
        # Harness sandboxes are never frozen; callers still check this before RPC work.
        self.paused = False
        initial = context.workspace.stat()
        self.workspace_identity = (initial.st_dev, initial.st_ino)
        self._setup()
        self._deadline_done = threading.Event()
        self._watcher = threading.Thread(
            target=self._watch_deadline, name="role-deadline", daemon=True
        )
        self._watcher.start()

    def _watch_deadline(self) -> None:
        if self._deadline_done.wait(max(0, self.context.deadline - time.monotonic())):
            return
        with self._mutex:
            assert self.process is not None
            if self.process.poll() is None:
                self.reason = "deadline"
                self._kill_owned()

    def _setup(self) -> None:
        c = self.context
        c.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        mode = "ab" if c.append_logs else "xb"
        raw = (c.logs / "trajectory.jsonl").open(mode, buffering=0)
        stderr = (c.logs / "stderr.log").open(mode, buffering=0)
        self.raw, self.stderr = raw, stderr
        self._log_start_bytes = raw.tell() + stderr.tell()
        info_read, info_write = os.pipe2(os.O_CLOEXEC)
        block_read, block_write = os.pipe2(os.O_CLOEXEC)
        self.process = None
        try:
            command = restricted_sandbox_command(
                workspace=c.workspace,
                runtime_env=c.runtime_env,
                command=c.command,
                mounts=c.mounts,
                pi_home=c.pi_home,
                node=c.node,
                node_modules=c.node_modules,
                writable_workspace=c.workspace_writable,
                shared_workspace=c.shared_workspace,
                pi_session_dir=c.pi_session_dir,
                cpus=c.cpus,
                info_fd=info_write,
                block_fd=block_read,
                model_socket=c.model_socket,
                proxy_socket=c.proxy_socket,
                lock_pi_config=c.lock_pi_config,
                extra_ro=c.extra_ro,
            )
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={"PATH": "/usr/bin:/bin", **c.secret_env},
                start_new_session=True,
                pass_fds=(info_write, block_read),
            )
            assert self.process.stderr is not None
            os.set_blocking(self.process.stderr.fileno(), False)
            os.close(info_write)
            info_write = -1
            os.close(block_read)
            block_read = -1
            start = process_status(self.process.pid)
            if start is None:
                raise RuntimeError("STARTUP", "sandbox leader could not be registered")
            self.leader_start = start[0]
            raw_info = bytearray()
            deadline = min(c.deadline, time.monotonic() + c.startup_seconds)
            info = None
            while time.monotonic() < deadline and self.process.poll() is None:
                if select.select([info_read], [], [], 0.02)[0]:
                    chunk = os.read(info_read, 8192)
                    if not chunk:
                        break
                    raw_info.extend(chunk)
                    if len(raw_info) > 8192:
                        raise RuntimeError("STARTUP", "sandbox bootstrap record exceeded limit")
                    try:
                        info = json.loads(raw_info)
                        break
                    except ValueError:
                        pass
            if (
                not isinstance(info, dict)
                or type(info.get("child-pid")) is not int
                or type(info.get("pid-namespace")) is not int
            ):
                raise RuntimeError(
                    "STARTUP", "sandbox did not attest PID namespace before execution"
                )
            self.init_pid = info["child-pid"]
            self.namespace_inode = info["pid-namespace"]
            child = process_status(self.init_pid)
            self._namespace_fd = os.open(
                f"/proc/{self.init_pid}/ns/pid", os.O_RDONLY | os.O_CLOEXEC
            )
            if (
                child is None
                or os.fstat(self._namespace_fd).st_ino != self.namespace_inode
                or self.namespace_inode == Path("/proc/self/ns/pid").stat().st_ino
            ):
                raise RuntimeError("STARTUP", "sandbox namespace witness mismatch")
            nspid = next(
                line.split()[1:]
                for line in Path(f"/proc/{self.init_pid}/status").read_text().splitlines()
                if line.startswith("NSpid:")
            )
            if not nspid or nspid[-1] != "1":
                raise RuntimeError("STARTUP", "bootstrap process is not the namespace init")
            self.init_start = child[0]
            assert self.process.stdin is not None and self.process.stdout is not None
            os.set_blocking(self.process.stdout.fileno(), False)
            if c.rpc:
                self.transport = RpcTransport(
                    self.process.stdin,
                    raw,
                    self._event,
                    stdout=self.process.stdout,
                    on_error=lambda _: None,
                    compact_log=c.compact_log,
                )
            else:
                self.process.stdin.close()
            if time.monotonic() >= c.deadline:
                raise RuntimeError("DEADLINE", "sandbox setup consumed the effective deadline")
            os.write(block_write, b"1")  # Only now can untrusted code run.
        except BaseException:
            if self.process is not None:
                self._kill_owned()
                try:
                    self.process.wait(timeout=PROCESS_REAP_SECONDS)
                finally:
                    if self.process.stderr is not None:
                        try:
                            remaining = os.read(self.process.stderr.fileno(), 65536)
                            stderr.write(remaining)
                        except BlockingIOError:
                            pass
                    for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                        if stream is not None:
                            stream.close()
            if self._namespace_fd is not None:
                os.close(self._namespace_fd)
                self._namespace_fd = None
            raw.close()
            stderr.close()
            raise
        finally:
            for fd in (info_read, info_write, block_read, block_write):
                if fd >= 0:
                    os.close(fd)

    def _kill_owned(self) -> None:
        # Never poll/reap between this decision and killpg. While unreaped, this
        # child's PID cannot be reused for somebody else's process group.
        process = self.process
        if process is not None and process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _event(self, event: dict) -> None:
        if (
            self.context.account_calls
            and event.get("type") == "entry_appended"
            and event.get("entry", {}).get("customType") == "research_model_call"
        ):
            data = event["entry"].get("data", {})
            call_id = data.get("call_id")
            validate_id(call_id)
            if data.get("instance_id") != self.context.principal.instance_id:
                raise RuntimeError("CALL_BINDING", "provider attempt belongs to another instance")
            if data.get("phase") == "start":
                self._model_calls.setdefault(call_id, None)
            elif data.get("phase") == "end":
                self._finish_model_call(call_id, data.get("outcome"))
            else:
                raise RuntimeError("CALL_BINDING", "unknown provider attempt phase")
        self.state.observe(event)
        self.events.append(event)

    def _finish_model_call(self, call_id: str, outcome: str) -> None:
        if call_id not in self._model_calls or outcome not in {"success", "failed", "aborted"}:
            raise RuntimeError("CALL_BINDING", "invalid provider attempt completion")
        previous = self._model_calls[call_id]
        if previous is not None:
            if previous != outcome:
                raise RuntimeError("CALL_BINDING", "provider attempt completion changed")
            return
        self._model_calls[call_id] = outcome
        self._model_facts.append(
            {
                "id": "model_fact_" + digest([self.context.principal.to_dict(), call_id])[:40],
                "kind": "model_call_recorded",
                "payload": {
                    "instance_id": self.context.principal.instance_id,
                    "call_id": call_id,
                    "outcome": outcome,
                },
            }
        )

    @synchronized
    def send(self, command: dict):
        if self.paused:
            raise RuntimeError("STATE", "paused namespace cannot receive RPC work")
        if self.transport is None or self.receipt is not None:
            raise RuntimeError("STATE", "role has no live RPC transport")
        return self.transport.send(command)

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        if self.process.stderr is not None and not self._stderr_eof:
            try:
                errors = os.read(self.process.stderr.fileno(), 65536)
                if errors:
                    self.stderr.write(errors)
                else:
                    self._stderr_eof = True
            except BlockingIOError:
                pass
        if self.transport is not None:
            self.transport.poll(0)
            self._stdout_eof = self.transport.eof
            return
        if self._stdout_eof:
            return
        try:
            chunk = os.read(self.process.stdout.fileno(), 65536)
        except BlockingIOError:
            return
        if chunk:
            self._bytes += len(chunk)
            if self._bytes > self.context.output_limit:
                self.reason = "output_limit"
                self._kill_owned()
                return
            self.raw.write(chunk)
        else:
            self._stdout_eof = True

    def _certify(self) -> None:
        assert self.process is not None
        if self.receipt is not None or self.process.poll() is None:
            return
        self.process.wait()
        if same_live_process(self.init_pid, self.init_start) or live_namespace_members(
            self.namespace_inode
        ):
            return
        # The private namespace's init exit is a kernel kill barrier for nested
        # PID namespaces and setsid children too; zombies cannot retain writers.
        data = {
            "run_id": self.context.principal.run_id,
            "instance_id": self.context.principal.instance_id,
            "assignment_id": self.context.principal.assignment_id,
            "spec_ref": self.context.spec_ref,
            "workspace_device": self.workspace_identity[0],
            "workspace_inode": self.workspace_identity[1],
            "namespace_inode": self.namespace_inode,
            "namespace_init_pid": self.init_pid,
            "namespace_init_start": self.init_start,
            "leader_pid": self.process.pid,
            "leader_start": self.leader_start,
            "returncode": self.process.returncode,
            "reason": self.reason,
        }
        self.receipt = ClosureReceipt("closure_" + digest(data)[:32], **clone(data))
        self._deadline_done.set()

    @synchronized
    def poll(self) -> RuntimePoll:
        assert self.process is not None
        if not self._closed:
            self._read()
            if (
                self.raw.tell() + self.stderr.tell() - self._log_start_bytes
                > self.context.output_limit
                and self.process.poll() is None
            ):
                self.reason = "output_limit"
                self._kill_owned()
            if time.monotonic() >= self.context.deadline and self.process.poll() is None:
                self.reason = "deadline"
                self._kill_owned()
            self._certify()
        events, self.events = self.events, []
        if self.receipt is not None and self._stdout_eof:
            for call_id, outcome in self._model_calls.items():
                if outcome is None:
                    self._finish_model_call(call_id, "aborted")
        facts, self._model_facts = self._model_facts, []
        return RuntimePoll(
            events,
            facts,
            self.receipt,
            self.process.poll() is None,
            self.process.returncode,
            self.transport.protocol_errors if self.transport else 0,
        )

    @synchronized
    def stop(self, deadline: float) -> RuntimePoll:
        assert self.process is not None
        if type(deadline) not in {int, float} or not math.isfinite(deadline):
            raise RuntimeError("DEADLINE", "stop requires a finite deadline")
        observed_events, observed_facts = [], []
        if self.receipt is None:
            self.reason = "stopped" if time.monotonic() < self.context.deadline else "deadline"
            if self.transport is not None:
                self.transport.close_input()
            limit = min(deadline, self.context.deadline)
            while time.monotonic() < limit and self.process.poll() is None:
                observation = self.poll()
                observed_events.extend(observation.events)
                observed_facts.extend(observation.facts)
                time.sleep(0.005)
            # The group stop is safe only for this owned, isolated session.
            self._kill_owned()
            until = max(time.monotonic(), limit)
            while time.monotonic() <= until + PROCESS_REAP_SECONDS and (
                self.receipt is None or not self._stdout_eof
            ):
                observation = self.poll()
                observed_events.extend(observation.events)
                observed_facts.extend(observation.facts)
                time.sleep(0.002)
            self._certify()
        result = self.poll()
        result.events = observed_events + result.events
        result.facts = observed_facts + result.facts
        return result

    @synchronized
    def dispose(self) -> None:
        assert self.process is not None
        if self._closed:
            return
        self.stop(time.monotonic() + PROCESS_STOP_SECONDS)
        if self.receipt is None:
            raise RuntimeError(
                "NOT_CLOSED", "namespace still has live members; cannot dispose/attest"
            )
        for _ in range(self.context.output_limit // 65536 + 2):
            if self._stdout_eof and self._stderr_eof:
                break
            self._read()
        if self.transport:
            self.transport.close()
        for stream in (
            self.process.stdin,
            self.process.stdout,
            self.process.stderr,
            self.raw,
            self.stderr,
        ):
            if stream is not None:
                stream.close()
        if self._namespace_fd is not None:
            os.close(self._namespace_fd)
        self._closed = True
        self._deadline_done.set()
        # Do not join while holding the mutex: the watcher may be waiting on it.


class RuntimeRegistry:
    def __init__(self):
        self._mutex = threading.RLock()
        self._handles: dict[str, tuple[str, ManagedHandle]] = {}

    def handles_snapshot(
        self, *, timeout: float = REGISTRY_LOCK_SECONDS
    ) -> tuple[ManagedHandle, ...]:
        """Consistent read-only tuple of registered handles, including closed ones.

        A BUSY result is not evidence of an empty registry.
        """
        if (
            type(timeout) not in {int, float}
            or not math.isfinite(timeout)
            or not 0 <= timeout <= threading.TIMEOUT_MAX
        ):
            raise RuntimeError("CONTEXT", "snapshot timeout must be finite and bounded")
        if not self._mutex.acquire(timeout=timeout):
            raise RuntimeError("BUSY", "runtime registry snapshot lock deadline reached")
        try:
            return tuple(handle for _, handle in self._handles.values())
        finally:
            self._mutex.release()

    @synchronized
    def launch(self, action: dict, context: RuntimeContext) -> ManagedHandle:
        validate_id(action["id"])
        Principal.parse(context.principal.to_dict())
        validate_ref(context.spec_ref)
        allowed = (
            {"launch_worker", "launch_review", "launch_planner"} if context.rpc else {"evaluate"}
        )
        if action.get("kind") not in allowed:
            raise RuntimeError("ACTION", "action is not a process-launch intent")
        if (
            type(context.deadline) not in {int, float}
            or not math.isfinite(context.deadline)
            or context.deadline <= time.monotonic()
        ):
            raise RuntimeError("CONTEXT", "CPU runtime needs a valid effective deadline")
        if (
            context.secret_env
            or context.model_socket
            or context.proxy_socket
            or context.account_calls
        ) and not context.rpc:
            raise RuntimeError(
                "CONTEXT", "non-model execution cannot inherit LLM credentials/network"
            )
        if set(context.secret_env) - providers.sandbox_env_names():
            raise RuntimeError("CONTEXT", "unapproved credential environment")
        private = [
            context.workspace.absolute(),
            context.logs.absolute(),
            *([context.pi_home.absolute()] if context.pi_home else []),
        ]
        if any(
            a.is_relative_to(b) or b.is_relative_to(a)
            for i, a in enumerate(private)
            for b in private[i + 1 :]
        ):
            raise RuntimeError("BINDING", "workspace/profile/host logs must be disjoint")
        if action.get("target_role") not in (None, "host", context.principal.role):
            raise RuntimeError("BINDING", "action targets another role")
        fingerprint = digest(
            {
                "principal": context.principal.to_dict(),
                "spec_ref": context.spec_ref,
                "workspace": str(context.workspace.absolute()),
                "command": list(context.command),
                "mounts": [
                    [str(m.source.absolute()), m.target, m.data_role] for m in context.mounts
                ],
                "deadline": context.deadline,
                "rpc": context.rpc,
                "writable": context.workspace_writable,
                "runtime": str(context.runtime_env),
                "pi_home": str(context.pi_home),
                "node": str(context.node),
                "node_modules": str(context.node_modules),
                "logs": str(context.logs),
                "cpus": context.cpus,
                "output_limit": context.output_limit,
                "model_socket": str(context.model_socket),
                "proxy_socket": str(context.proxy_socket),
                "credential_names": sorted(context.secret_env),
                "lock_pi_config": context.lock_pi_config,
                "extra_ro": [[str(host), inside] for host, inside in context.extra_ro],
                "account_calls": context.account_calls,
                "action": action,
            }
        )
        key = digest([context.principal.run_id, action["id"]])
        if key in self._handles:
            previous, handle = self._handles[key]
            if previous != fingerprint:
                raise RuntimeError("CONFLICT", "action ID host context changed")
            return handle
        for _, handle in self._handles.values():
            left = [
                context.workspace,
                context.logs,
                *([context.pi_home] if context.pi_home else []),
            ]
            right = [
                handle.context.workspace,
                handle.context.logs,
                *([handle.context.pi_home] if handle.context.pi_home else []),
            ]
            if any(
                a.absolute().is_relative_to(b.absolute())
                or b.absolute().is_relative_to(a.absolute())
                for a in left
                for b in right
            ):
                raise RuntimeError("BINDING", "private directories cannot overlap across instances")
        handle = ManagedHandle(action, context, self)
        self._handles[key] = (fingerprint, handle)
        return handle
