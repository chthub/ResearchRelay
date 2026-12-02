"""Run-scoped GPU backends. Handles are persisted and can be polled by a new host."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from ..common import RelayError
from .gpu_runner import assigned_devices, gpu_inventory
from .role_runtime import process_status
from .task import write_json

ACTIVE = {"queued", "running", "unknown"}
SLURM_ACCOUNTING_GRACE_SECONDS = 30
LOCAL_TERMINATE_SECONDS = 1
LOCAL_KILL_SECONDS = 5


@dataclass(frozen=True)
class JobSpec:
    """launch.json lives in directory and carries the sandbox argv and mounts."""

    directory: Path
    name: str
    gpus: int
    minutes: int
    cpus: int
    memory_mib: int
    stdout: Path
    stderr: Path


@dataclass(frozen=True)
class JobStatus:
    state: str
    exit_code: int | None = None
    started: float | None = None
    ended: float | None = None
    message: str | None = None
    never_started: bool = False


class GPUBackend(Protocol):
    poll_seconds: float
    cpu_limit: int | None
    resource_note: str

    def submit(self, spec: JobSpec) -> str: ...
    def poll(self, handles: list[str]) -> dict[str, JobStatus]: ...
    # None means cancellation was requested; poll until the job becomes terminal.
    def cancel(self, handle: str) -> JobStatus | None: ...


def positive_int(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise RelayError(f"{field} must be a positive integer")
    return value


def memory_mib(value: object, field: str) -> int:
    match = re.fullmatch(r"([1-9][0-9]*)([MGT])", value) if isinstance(value, str) else None
    if match:
        return int(match[1]) * {"M": 1, "G": 1024, "T": 1024**2}[match[2]]
    if type(value) is int and value > 0:
        return value
    raise RelayError(f"{field} must be a positive integer in MiB or a size such as '80G'")


def _validate_resources(settings: object, backend: str) -> dict:
    if not isinstance(settings, dict):
        raise RelayError(f"gpu.{backend} must be an object")
    positive_int(settings.get("cpus_per_gpu"), f"gpu.{backend}.cpus_per_gpu")
    memory_mib(settings.get("memory_per_gpu"), f"gpu.{backend}.memory_per_gpu")
    return settings


SLURM_SCRIPT = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --time={minutes}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --gpus={gpu_type}:{gpus}
#SBATCH --mem={memory_mib}M
#SBATCH --no-requeue
#SBATCH --chdir=/
#SBATCH --output={stdout}
#SBATCH --error={stderr}
#SBATCH --export=NIL

# Read the host-owned job spec and execute its argv in the worker's GPU sandbox.
# stdout and stderr go to the experiment directory; exit 0 indicates success.
set -Eeuo pipefail
umask 077
export PATH=/usr/bin:/bin
exec {launcher}
"""


def _slurm_time(value: str) -> float | None:
    try:
        return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _slurm_state(value: str) -> str:
    state = value.split()[0].rstrip("+") if value.strip() else "UNKNOWN"
    if state in {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"}:
        return "queued"
    if state in {
        "RUNNING", "COMPLETING", "SIGNALING", "STAGE_OUT", "SUSPENDED", "RESIZING", "STOPPED"
    }:
        return "running"
    return {"COMPLETED": "succeeded", "CANCELLED": "cancelled", "TIMEOUT": "timed_out"}.get(
        state, "failed"
    )


class SubmissionUnknown(RelayError):
    """The backend could not confirm submission or rejection."""


class SlurmBackend:
    poll_seconds = 15.0
    cpu_limit: int | None = None
    resource_note = (
        "GPU jobs get their own CPUs and memory from the scheduler: they do not use this "
        "experiment's CPUs or the run's shared memory, and several can run at the same time."
    )

    @staticmethod
    def validate_settings(value: object) -> None:
        settings = _validate_resources(value, "slurm")
        for key in ("account", "partition", "gpu_type"):
            raw = settings.get(key)
            if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", raw):
                raise RelayError(f"gpu.slurm.{key} must be a nonempty Slurm name")

    def __init__(self, settings: dict):
        self.settings = settings
        self._missing: dict[str, float] = {}

    @staticmethod
    def _run(tool: str, *args: str, allow_missing: bool = False) -> str:
        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "SLURM_CONF", "SLURM_CONF_SERVER")
            if key in os.environ
        }
        env.update(TZ="UTC", SLURM_TIME_FORMAT="standard", LC_ALL="C")
        try:
            result = subprocess.run(
                [tool, *args], env=env, capture_output=True, text=True, errors="replace", timeout=20
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            error_type = SubmissionUnknown if tool == "sbatch" else RelayError
            raise error_type(f"{tool}: {error}") from error
        if result.returncode:
            message = result.stderr.strip() or result.stdout.strip()
            if allow_missing and "Invalid job id specified" in message:
                return ""
            if tool == "sbatch" and (not message or result.returncode < 0):
                raise SubmissionUnknown(f"sbatch: {message or f'exit {result.returncode}'}")
            raise RelayError(f"{tool}: {message or f'exit {result.returncode}'}")
        return result.stdout

    def script(self, spec: JobSpec) -> str:
        def log(path: Path) -> str:
            if any(char in str(path) for char in "\r\n"):
                raise RelayError("Slurm log paths cannot contain line breaks")
            return json.dumps(str(path).replace("%", "%%"), ensure_ascii=False)

        return SLURM_SCRIPT.format(
            name=spec.name,
            account=self.settings["account"],
            partition=self.settings["partition"],
            gpu_type=self.settings["gpu_type"],
            minutes=spec.minutes,
            gpus=spec.gpus,
            cpus=spec.cpus,
            memory_mib=spec.memory_mib,
            stdout=log(spec.stdout),
            stderr=log(spec.stderr),
            launcher=shlex.join(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "researchrelay.harness.gpu_runner",
                    str(spec.directory / "launch.json"),
                ]
            ),
        )

    def submit(self, spec: JobSpec) -> str:
        script = spec.directory / "job.sbatch"
        script.write_text(self.script(spec))
        output = self._run("sbatch", "--parsable", str(script)).strip()
        match = re.fullmatch(r"([0-9]+)(?:;[\w.-]+)?", output)
        if not match:
            raise SubmissionUnknown(f"sbatch: unexpected job ID: {output!r}")
        return match[1]

    def lookup(self, name: str, submitted: float) -> str | None:
        day = datetime.fromtimestamp(submitted, timezone.utc).date().isoformat()
        error = None
        for tool, args in (
            ("squeue", ("--format=%i",)),
            ("sacct", ("-X", "--parsable2", "--format=JobIDRaw", f"--starttime={day}")),
        ):
            try:
                rows = self._run(tool, "--noheader", f"--name={name}", *args)
            except RelayError as failure:
                error = failure
                continue
            ids = set(rows.split())
            if ids:
                if len(ids) != 1 or not re.fullmatch(r"[0-9]+", identifier := ids.pop()):
                    raise RelayError(f"{tool}: unexpected job IDs for {name}: {rows!r}")
                return identifier
        if error is not None:
            raise error
        return None

    def poll(self, handles: list[str]) -> dict[str, JobStatus]:
        if not handles:
            return {}
        statuses = {}
        rows = self._run(
            "squeue",
            "--noheader",
            "--jobs=" + ",".join(handles),
            "--format=%i|%T|%S",
            allow_missing=True,
        )
        for row in rows.splitlines():
            job, state, start = row.split("|")
            state = _slurm_state(state)
            if job in handles and state in ACTIVE:
                statuses[job] = JobStatus(
                    state, started=_slurm_time(start) if state == "running" else None
                )
        missing = [handle for handle in handles if handle not in statuses]
        if missing:
            rows = self._run(
                "sacct",
                "-X",
                "--noheader",
                "--parsable2",
                "--jobs=" + ",".join(missing),
                "--format=JobIDRaw,State,ExitCode,Start,End",
            )
            for row in rows.splitlines():
                job, state, code, start, end = row.split("|")
                if job not in missing:
                    continue
                translated = _slurm_state(state)
                status, _, sig = code.partition(":")
                exit_code = (
                    128 + int(sig)
                    if sig.isdecimal() and int(sig)
                    else (int(status) if status.isdecimal() else None)
                )
                # An absent Slurm start time alone does not prove the job never ran.
                statuses[job] = JobStatus(
                    translated,
                    exit_code if translated not in ACTIVE else None,
                    _slurm_time(start) if translated != "queued" else None,
                    _slurm_time(end) if translated not in ACTIVE else None,
                    state if translated == "failed" else None,
                )
        now = time.monotonic()
        for job in handles:
            if job in statuses:
                self._missing.pop(job, None)
            elif now - self._missing.setdefault(job, now) >= SLURM_ACCOUNTING_GRACE_SECONDS:
                statuses[job] = JobStatus("lost", message="Job no longer found by the scheduler")
                self._missing.pop(job)
        return statuses

    def cancel(self, handle: str) -> None:
        self._run("scancel", handle, allow_missing=True)


class LocalBackend:
    poll_seconds = 0.2
    resource_note = "GPU jobs run on this machine and use the run's shared CPUs and memory."

    @staticmethod
    def validate_settings(value: object) -> None:
        _validate_resources(value, "local")

    def __init__(self, _settings: dict):
        self.cpu_limit: int | None = len(os.sched_getaffinity(0))
        self._devices: tuple[tuple[str, int], ...] | None = None
        self._children: dict[str, subprocess.Popen] = {}
        self._unpublished: dict[str, tuple[dict, str]] = {}
        self._queue: set[str] = set()

    def submit(self, spec: JobSpec) -> str:
        handle = str(spec.directory)
        self._queue.add(handle)
        return handle

    def _start(self, directory: Path, spec: dict, devices: list[str]) -> JobStatus:
        handle = str(directory)
        started = time.time()
        data: dict = {"host": socket.gethostname(), "started": started, "devices": devices}
        try:
            with Path(spec["stdout"]).open("xb") as out, Path(spec["stderr"]).open("xb") as err:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "researchrelay.harness.gpu_runner",
                        str(directory / "launch.json"),
                        ",".join(devices),
                    ],
                    stdout=out,
                    stderr=err,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                )
                self._children[handle] = process
                witness = process_status(process.pid)
                data.update(pid=process.pid, identity=witness[0] if witness else 0)
            write_json(directory / "local-state.json", data)
        except OSError as error:
            if handle not in self._children:
                return JobStatus("failed", message=str(error), never_started=True)
            # Keep the GPU reserved in memory if even SIGKILL cannot be confirmed.
            self._unpublished[handle] = (data, str(error))
            self._stop_group(handle, data, graceful=False)
            self._unpublished.pop(handle)
            return JobStatus("failed", started=started, message=str(error))
        return JobStatus("running", started=started)

    def _group_running(self, handle: str, data: dict) -> bool:
        child = self._children.get(handle)
        if child is not None and child.poll() is None:
            return True
        pid = data["pid"]
        witness = process_status(pid)
        if witness is not None and witness[0] != data["identity"]:
            return False  # The launcher PID was reused.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def _stop_group(self, handle: str, data: dict, *, graceful: bool = True) -> None:
        steps = [(signal.SIGKILL, LOCAL_KILL_SECONDS)]
        if graceful:
            steps.insert(0, (signal.SIGTERM, LOCAL_TERMINATE_SECONDS))
        for signum, seconds in steps:
            if not self._group_running(handle, data):
                break
            try:
                os.killpg(data["pid"], signum)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + seconds
            while self._group_running(handle, data):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.05, remaining))
            else:
                break
        else:
            raise RelayError("Could not confirm local GPU process group exit")
        self._children.pop(handle, None)

    def poll(self, handles: list[str]) -> dict[str, JobStatus]:
        statuses = {}
        queued = []
        used = set()
        for handle in handles:
            directory = Path(handle)
            result = directory / "local-result.json"
            launch = directory / "local-state.json"
            unpublished = self._unpublished.get(handle)
            if unpublished is not None:
                data, message = unpublished
            elif launch.is_file():
                data, message = json.loads(launch.read_text()), None
            else:
                if handle in self._queue and (directory / "launch.json").is_file():
                    queued.append(handle)
                else:
                    statuses[handle] = JobStatus(
                        "lost", message="Local queue entry no longer exists"
                    )
                continue
            if data["host"] == socket.gethostname() and self._group_running(handle, data):
                statuses[handle] = JobStatus("running", started=data["started"])
                used.update(data["devices"])
                continue
            self._children.pop(handle, None)
            if unpublished is not None:
                self._unpublished.pop(handle)
                statuses[handle] = JobStatus("failed", started=data["started"], message=message)
            elif result.is_file():
                statuses[handle] = JobStatus(
                    started=data["started"], **json.loads(result.read_text())
                )
            else:
                statuses[handle] = JobStatus("lost", message="Local job process no longer found")
        if queued and self._devices is None:
            try:
                inventory = gpu_inventory()
                selection = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(inventory))
                self._devices = assigned_devices(inventory, selection)
            except (OSError, RelayError) as error:
                for handle in queued:
                    self._queue.discard(handle)
                    spec = json.loads((Path(handle) / "launch.json").read_text())
                    message = f"GPU job could not run: {error}"
                    try:
                        with Path(spec["stderr"]).open("x") as log:
                            log.write(message + "\n")
                    except OSError as log_error:
                        message += f"\nCould not write GPU stderr log: {log_error}"
                    statuses[handle] = JobStatus("failed", message=message, never_started=True)
                return statuses
        for handle in queued:
            spec = json.loads((Path(handle) / "launch.json").read_text())
            available = [uuid for uuid, _ in self._devices or () if uuid not in used]
            count = spec["gpus"]
            if count > len(self._devices or ()):
                self._queue.discard(handle)
                statuses[handle] = JobStatus(
                    "failed", message="Not enough local GPUs for request", never_started=True
                )
            elif count <= len(available):
                self._queue.discard(handle)
                statuses[handle] = self._start(Path(handle), spec, available[:count])
                if statuses[handle].state in ACTIVE:
                    used.update(available[:count])
        return statuses

    def cancel(self, handle: str) -> JobStatus:
        queued = handle in self._queue
        self._queue.discard(handle)
        directory = Path(handle)
        launch = directory / "local-state.json"
        unpublished = self._unpublished.get(handle)
        if unpublished is not None:
            data, _ = unpublished
        elif launch.is_file():
            data = json.loads(launch.read_text())
        else:
            return JobStatus("cancelled" if queued else "lost", never_started=queued)
        local = data["host"] == socket.gethostname()
        if local:
            self._stop_group(handle, data)
        if unpublished is not None:
            self._unpublished.pop(handle)
        elif (result := directory / "local-result.json").is_file():
            return JobStatus(started=data["started"], **json.loads(result.read_text()))
        if not local:
            return JobStatus("lost", started=data["started"], message="Original local node differs")
        return JobStatus("cancelled", started=data["started"])


BACKENDS = {"slurm": SlurmBackend, "local": LocalBackend}


def make_backend(config: dict) -> GPUBackend:
    name = config["backend"]
    return BACKENDS[name](config[name])
