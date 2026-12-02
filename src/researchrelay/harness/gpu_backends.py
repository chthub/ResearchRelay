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
from .role_runtime import process_status, same_live_process

ACTIVE = {"queued", "running", "unknown"}
SLURM_ACCOUNTING_GRACE_SECONDS = 30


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

    def submit(self, spec: JobSpec) -> str: ...
    def poll(self, handles: list[str]) -> dict[str, JobStatus]: ...
    # None means cancellation was requested; poll until the job becomes terminal.
    def cancel(self, handle: str) -> JobStatus | None: ...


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
    if state in {"RUNNING", "COMPLETING", "SIGNALING", "STAGE_OUT", "SUSPENDED", "RESIZING"}:
        return "running"
    return {"COMPLETED": "succeeded", "CANCELLED": "cancelled", "TIMEOUT": "timed_out"}.get(
        state, "failed"
    )


class SlurmSubmissionUnknown(RelayError):
    """sbatch did not provide a job ID or a definite rejection."""


class SlurmBackend:
    poll_seconds = 15.0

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
            error_type = SlurmSubmissionUnknown if tool == "sbatch" else RelayError
            raise error_type(f"{tool}: {error}") from error
        if result.returncode:
            message = result.stderr.strip() or result.stdout.strip()
            if allow_missing and "Invalid job id specified" in message:
                return ""
            if tool == "sbatch" and (not message or result.returncode < 0):
                raise SlurmSubmissionUnknown(f"sbatch: {message or f'exit {result.returncode}'}")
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
            raise SlurmSubmissionUnknown(f"sbatch: unexpected job ID: {output!r}")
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

    def __init__(self):
        self._devices: tuple[tuple[str, int], ...] | None = None
        self._children: dict[str, subprocess.Popen] = {}
        self._queue: set[str] = set()

    def submit(self, spec: JobSpec) -> str:
        handle = str(spec.directory)
        self._queue.add(handle)
        return handle

    def _start(self, directory: Path, spec: dict, devices: list[str]) -> JobStatus:
        handle = str(directory)
        started = time.time()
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
        (directory / "local-state.json").write_text(
            json.dumps(
                {
                    "host": socket.gethostname(),
                    "pid": process.pid,
                    "identity": witness[0] if witness else 0,
                    "started": started,
                    "devices": devices,
                }
            )
        )
        return JobStatus("running", started=started)

    def _result(self, handle: str, result: Path, started: float) -> JobStatus:
        child = self._children.pop(handle, None)
        if child is not None:
            child.wait(timeout=5)
        return JobStatus(started=started, **json.loads(result.read_text()))

    def poll(self, handles: list[str]) -> dict[str, JobStatus]:
        statuses = {}
        queued = []
        used = set()
        for handle in handles:
            directory = Path(handle)
            result = directory / "local-result.json"
            launch = directory / "local-state.json"
            child = self._children.get(handle)
            if child is not None and child.poll() is not None:
                self._children.pop(handle)
            if not launch.is_file():
                if handle in self._queue and (directory / "launch.json").is_file():
                    queued.append(handle)
                else:
                    statuses[handle] = JobStatus(
                        "lost", message="Local queue entry no longer exists"
                    )
                continue
            data = json.loads(launch.read_text())
            if result.is_file():
                statuses[handle] = self._result(handle, result, data["started"])
            elif data["host"] == socket.gethostname() and same_live_process(
                data["pid"], data["identity"]
            ):
                statuses[handle] = JobStatus("running", started=data["started"])
                used.update(data["devices"])
            elif result.is_file():  # The launcher can publish its exit while we check its PID.
                statuses[handle] = self._result(handle, result, data["started"])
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
                try:
                    statuses[handle] = self._start(Path(handle), spec, available[:count])
                    used.update(available[:count])
                except OSError as error:
                    statuses[handle] = JobStatus(
                        "failed", message=str(error), never_started=handle not in self._children
                    )
        return statuses

    def cancel(self, handle: str) -> JobStatus:
        queued = handle in self._queue
        self._queue.discard(handle)
        directory = Path(handle)
        launch = directory / "local-state.json"
        if not launch.is_file():
            return JobStatus("cancelled" if queued else "lost", never_started=queued)
        data = json.loads(launch.read_text())
        result = directory / "local-result.json"
        if result.is_file():
            return self._result(handle, result, data["started"])
        if data["host"] != socket.gethostname():
            return JobStatus("lost", started=data["started"], message="Original local node differs")
        if same_live_process(data["pid"], data["identity"]):
            try:
                os.killpg(data["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
        child = self._children.pop(handle, None)
        if child is not None:
            child.wait(timeout=5)
        return JobStatus("cancelled", started=data["started"])


def make_backend(config: dict) -> GPUBackend:
    return SlurmBackend(config["slurm"]) if config["backend"] == "slurm" else LocalBackend()
