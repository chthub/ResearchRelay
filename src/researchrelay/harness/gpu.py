"""Run-wide GPU admission, background job management, and evidence."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Condition, Thread
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .agents import ToolHandlers

from ..agentbox import RestrictedMount
from ..common import RelayError
from .events import emit
from .gpu_backends import (
    ACTIVE,
    GPUBackend,
    JobSpec,
    JobStatus,
    SubmissionUnknown,
    make_backend,
    memory_mib,
    positive_int,
)

_LOG = logging.getLogger(__name__)
_SUBMISSION_LOOKUP_GRACE_SECONDS = 30


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _script(workspace: Path, value: object) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise RelayError("script must be a file path in your experiment directory")
    inside = Path("/work") / workspace.name
    path = Path(value)
    if path.is_absolute():
        if not path.is_relative_to(inside):
            raise RelayError("script must be inside your experiment directory")
        path = path.relative_to(inside)
    if not path.name or ".." in path.parts:
        raise RelayError("script must be a file path in your experiment directory")
    if not (workspace / path).is_file():
        raise RelayError(f"Cannot read script {value!r} as a regular experiment file")
    return str(inside / path)


def _interpreter(runtime_env: Path, value: object) -> str:
    if not isinstance(value, str):
        raise RelayError("interpreter must be an executable in /opt/venv/bin, /usr/bin or /bin")
    path = Path(value)
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", path.name):
        raise RelayError("interpreter must be an executable name or absolute sandbox path")
    if path == Path(path.name):
        return (
            "/opt/venv/bin/" + path.name
            if (runtime_env / "bin" / path.name).is_file()
            else ("/usr/bin/" + path.name)
        )
    if str(path.parent) not in {"/opt/venv/bin", "/usr/bin", "/bin"}:
        raise RelayError("interpreter must be in /opt/venv/bin, /usr/bin or /bin")
    return str(path)


class GPUJobs:
    def __init__(
        self, run: Path, config: dict, runtime_env: Path, *, backend: GPUBackend | None = None
    ):
        self.run, self.config, self.runtime_env = run, config, runtime_env
        self.root = run / "gpu-jobs"
        self.root.mkdir(mode=0o700)
        self.backend = backend if backend is not None else make_backend(config)
        self.jobs: dict[str, dict] = {}
        self._waiters: dict[str, list[Future[dict]]] = {}
        self.changed = Condition()
        self.closing = False
        self.failure: Exception | None = None
        self._thread = Thread(target=self._manage, name="harness-gpu-jobs", daemon=True)
        self._thread.start()

    def tools(self, experiment: int) -> ToolHandlers:
        return {
            "run_gpu": lambda ctx, args: self.submit(experiment, ctx.workspace, ctx.mounts, args),
            "gpu_status": lambda ctx, args: self.status(experiment, args),
            "__gpu_wait": lambda ctx, args: self.wait_terminal(experiment, args.get("job_id")),
            "gpu_cancel": lambda ctx, args: self.cancel(experiment, args),
        }

    def resource_message(self) -> str:
        backend = self.config["backend"]
        resources = self.config[backend]
        gpus = self.config["max_gpus_per_job"]
        cpus_per_gpu = resources["cpus_per_gpu"]
        memory_per_gpu = memory_mib(resources["memory_per_gpu"], "memory_per_gpu")
        message = (
            f"{self.backend.resource_note} "
            f"run_gpu limits per job: GPU count {gpus}, "
            f"time {self.config['max_minutes_per_job']} minutes. "
            f"Limits per requested GPU: CPU count {cpus_per_gpu}, host RAM {memory_per_gpu} MiB."
        )
        cpu_limit = self.backend.cpu_limit
        if cpu_limit is not None and cpu_limit < cpus_per_gpu * gpus:
            message += (
                f" {backend.capitalize()} GPU jobs are also limited to {cpu_limit} CPUs per job."
            )
        return message

    def planner_resource_message(self) -> str:
        limits = [self.resource_message()]
        if (jobs := self.config.get("max_jobs_per_experiment")) is not None:
            limits.append(f"Maximum GPU jobs per experiment: {jobs}.")
        if (running := self.config.get("max_running_jobs_per_experiment")) is not None:
            limits.append(f"Maximum unfinished GPU jobs per experiment: {running}.")
        hours = self.config.get("max_gpu_hours")
        limits.append(
            f"Run GPU budget: {hours:g} GPU-hours."
            if hours is not None else "Run GPU budget: no run-wide GPU-hour cap is configured."
        )
        return " ".join(limits)

    def _directory(self, job: dict) -> Path:
        return self.root / job["job_id"]

    def _workspace(self, job: dict) -> Path:
        return self.run / "work" / job["workspace_name"]

    def _paths(self, job: dict) -> Path:
        return self._workspace(job) / "gpu-jobs" / job["job_id"]

    def _save(self, job: dict) -> None:
        _write(self._directory(job) / "record.json", job)
        visible = self._paths(job)
        if visible.is_dir():
            # A missing reviewer copy does not compromise the authoritative host record.
            try:
                _write(
                    visible / "record.json",
                    self._view(job)
                    | {
                        key: job[key]
                        for key in (
                            "command",
                            "gpus",
                            "minutes",
                            "cpus",
                            "memory_mib",
                            "transitions",
                        )
                    },
                )
            except OSError:
                _LOG.warning("Could not publish reviewer copy of GPU job %s", job["job_id"])

    def _update(self, job: dict, status: JobStatus) -> None:
        now = time.time()
        previous = job["state"]
        if status.started is not None:
            job["started"] = status.started
        elif status.state == "running" and job["started"] is None:
            job["started"] = now
        if status.state not in ACTIVE:
            job["ended"] = status.ended if status.ended is not None else now
            job["never_started"] = status.never_started
        job.update(state=status.state, exit_code=status.exit_code, message=status.message)
        if status.state != previous:
            job["transitions"].append({"state": status.state, "timestamp": now})
            self._save(job)
            emit(
                self.run,
                "gpu_job_" + status.state,
                experiment=job["experiment"],
                job_id=job["job_id"],
                backend=job["backend"],
                state=status.state,
                exit_code=status.exit_code,
                message=status.message,
            )
        if status.state not in ACTIVE:
            for wait in self._waiters.pop(job["job_id"], []):
                if wait.set_running_or_notify_cancel():
                    wait.set_result(self._view(job))
        self.changed.notify_all()

    def _budget_seconds(self, job: dict) -> float:
        gpus, limit = job["gpus"], job["minutes"] * 60
        if job["state"] in ACTIVE or job["state"] == "lost":
            return gpus * limit
        if job["started"] is None:
            return 0 if job["never_started"] else gpus * limit
        return gpus * min(limit, max(0, job["ended"] - job["started"]))

    def submit(
        self, experiment: int, workspace: Path, mounts: tuple[RestrictedMount, ...], args: dict
    ) -> dict:
        gpus = positive_int(args.get("gpus", 1), "gpus")
        minutes = positive_int(args.get("minutes"), "minutes")
        for key, number in (("max_gpus_per_job", gpus), ("max_minutes_per_job", minutes)):
            if number > self.config[key]:
                raise RelayError(f"GPU request exceeds {key}={self.config[key]}")
        backend = self.config["backend"]
        resources = self.config[backend]
        cpus_max = resources["cpus_per_gpu"] * gpus
        memory_max = memory_mib(resources["memory_per_gpu"], "memory_per_gpu") * gpus
        cpus = positive_int(args.get("cpus", cpus_max), "cpus")
        memory = memory_mib(args.get("memory", memory_max), "memory")
        if cpus > cpus_max:
            raise RelayError(f"GPU request exceeds the CPU limit of {cpus_max} for {gpus} GPUs")
        cpu_limit = self.backend.cpu_limit
        if cpu_limit is not None and cpus > cpu_limit:
            raise RelayError(f"GPU request exceeds the {backend} CPU limit of {cpu_limit}")
        if memory > memory_max:
            raise RelayError(
                f"GPU request exceeds the memory limit of {memory_max} MiB for {gpus} GPUs"
            )
        argv = args.get("args", [])
        if not isinstance(argv, list) or any(not isinstance(a, str) for a in argv):
            raise RelayError("args must be an argv list of strings")
        for index, argument in enumerate(argv):
            if "\n" in argument or "\0" in argument:
                raise RelayError(
                    f"args[{index}] contains a newline or NUL. "
                    "Remove it or pass a file path instead."
                )
        interpreter = _interpreter(self.runtime_env, args.get("interpreter"))
        script = _script(workspace, args.get("script"))
        with self.changed:
            self._check_open()
            jobs = [job for job in self.jobs.values() if job["experiment"] == experiment]
            if any(job["state"] == "unknown" for job in jobs):
                raise RelayError(
                    f"An unknown {backend.capitalize()} submission is pending; check its status"
                )
            for key, count in (
                ("max_jobs_per_experiment", len(jobs)),
                ("max_running_jobs_per_experiment", sum(job["state"] in ACTIVE for job in jobs)),
            ):
                limit = self.config.get(key)
                if limit is not None and count >= limit:
                    raise RelayError(f"Experiment has reached {key}={limit}")
            cap = self.config.get("max_gpu_hours")
            if (
                cap is not None
                and sum(map(self._budget_seconds, self.jobs.values())) + gpus * minutes * 60
                > cap * 3600
            ):
                raise RelayError(f"GPU request exceeds the run's max_gpu_hours={cap}")
            now = time.time()
            # Short ids are easier to read and type; they only need to be unique within the run.
            identifier = uuid4().hex[:8]
            while identifier in self.jobs:
                identifier = uuid4().hex[:8]
            name = re.sub(r"[^A-Za-z0-9_.-]", "-", self.run.name)[:48]
            job = dict(
                job_id=identifier,
                experiment=experiment,
                workspace_name=workspace.name,
                original_workspace=str(workspace),
                backend=backend,
                backend_name=f"{name}-exp{experiment}-{identifier}",
                backend_handle=None,
                command=[interpreter, script, *argv],
                gpus=gpus,
                minutes=minutes,
                cpus=cpus,
                memory_mib=memory,
                submitted=now,
                started=None,
                ended=None,
                state="queued",
                transitions=[{"state": "queued", "timestamp": now}],
                exit_code=None,
                message=None,
            )
            paths = self._paths(job)
            paths.mkdir(mode=0o700, parents=True)
            job.update(stdout=str(paths / "stdout.log"), stderr=str(paths / "stderr.log"))
            self._directory(job).mkdir(mode=0o700)
            _write(
                self._directory(job) / "launch.json",
                job
                | {
                    "workspace": str(workspace),
                    "runtime_env": str(self.runtime_env),
                    "driver_library_dir": self.config.get("driver_library_dir"),
                    "mounts": [(str(m.source), m.target) for m in mounts],
                },
            )
            self._save(job)
            self.jobs[identifier] = job
            emit(
                self.run,
                "gpu_job_queued",
                experiment=experiment,
                job_id=identifier,
                backend=backend,
            )
            self.changed.notify_all()
        return {"job_id": identifier, "state": "queued"}

    def _check_open(self):
        if self.failure is not None:
            raise RelayError(f"GPU job manager stopped: {self.failure}")
        if self.closing:
            raise RelayError("GPU job manager is closing")

    def _view(self, job: dict) -> dict:
        now = time.time()
        started, ended = job["started"], job["ended"]
        elapsed = None
        if started is not None:
            elapsed = max(0, (ended or now) - started)
        elif job["state"] == "queued" or job.get("never_started"):
            elapsed = 0
        directory = f"/work/{job['workspace_name']}/gpu-jobs/{job['job_id']}"
        result = {
            "job_id": job["job_id"],
            "state": job["state"],
            "queued_seconds": max(0, (started or ended or now) - job["submitted"]),
            "elapsed_seconds": elapsed,
            "exit_code": job["exit_code"],
            "message": job.get("worker_message", job["message"]),
            "stdout": directory + "/stdout.log",
            "stderr": directory + "/stderr.log",
        }
        if job.get("reattached") and Path(job["original_workspace"]).is_dir():
            result["previous_workspace"] = self._previous_mount(job).target
        return result

    def _selected(self, experiment: int, identifier: object = None) -> list[dict]:
        jobs = [job for job in self.jobs.values() if job["experiment"] == experiment]
        if identifier is None:
            return jobs
        for job in jobs:
            if identifier == job["job_id"]:
                return [job]
        raise RelayError("Unknown GPU job_id for this experiment")

    def status(self, experiment: int, args: dict) -> dict:
        identifier = args.get("job_id")
        with self.changed:
            jobs = self._selected(experiment, identifier)
            return (
                self._view(jobs[0])
                if identifier is not None
                else {"jobs": [self._view(job) for job in jobs]}
            )

    def has_active(self, experiment: int) -> bool:
        with self.changed:
            self._check_open()
            return any(job["state"] in ACTIVE for job in self._selected(experiment))

    def wait_terminal(self, experiment: int, identifier: object) -> Future[dict]:
        """Resolve an internal wait on completion without blocking the role's RPC reader."""
        if not isinstance(identifier, str):
            raise RelayError("GPU completion wait requires a job_id")
        wait: Future[dict] = Future()
        with self.changed:
            job, = self._selected(experiment, identifier)
            if job["state"] in ACTIVE:
                self._check_open()
                self._waiters.setdefault(identifier, []).append(wait)
            else:
                wait.set_result(self._view(job))
        return wait

    def _cancel(self, jobs: list[dict], reason: str | None, *, retry_failed: bool = True) -> None:
        """Request cancellation if a reason is given; otherwise just wait for its result."""
        pending = [job for job in jobs if job["state"] in ACTIVE]
        for job in pending:
            if reason is not None and (
                not job.get("cancel_reason") or (retry_failed and job.get("cancel_error"))
            ):
                job.update(cancel_reason=reason, cancel_error=None)
                job.pop("cancel_sent", None)
                self._save(job)
                emit(
                    self.run,
                    "gpu_job_cancel_requested",
                    experiment=job["experiment"],
                    job_id=job["job_id"],
                    reason=reason,
                )
        self.changed.notify_all()
        self.changed.wait_for(
            lambda: (
                self.failure is not None
                or all(job["state"] not in ACTIVE or job.get("cancel_error") for job in pending)
            )
        )
        if self.failure is not None or any(job.get("cancel_error") for job in pending):
            message = next(
                (job["cancel_error"] for job in pending if job.get("cancel_error")), None
            )
            raise RelayError(f"Could not cancel GPU jobs: {message or self.failure}")

    def cancel(self, experiment: int, args: dict) -> dict:
        if not isinstance(args.get("job_id"), str):
            raise RelayError("gpu_cancel requires a job_id")
        with self.changed:
            self._check_open()
            jobs = self._selected(experiment, args["job_id"])
            try:
                self._cancel(jobs, "worker requested cancellation")
            except RelayError:
                raise RelayError("Could not confirm GPU job cancellation") from None
            return self._view(jobs[0])

    def cancel_experiment(self, experiment: int, reason: str, *, retry_failed: bool = True) -> None:
        with self.changed:
            self._cancel(
                self._selected(experiment), None if self.closing else reason,
                retry_failed=retry_failed,
            )

    def close(self) -> None:
        try:
            with self.changed:
                reason = None if self.closing else "run closed"
                self.closing = True
                self._cancel(list(self.jobs.values()), reason)
        finally:
            self._thread.join()

    @staticmethod
    def _previous_mount(job: dict) -> RestrictedMount:
        workspace = Path(job["original_workspace"])
        key = hashlib.sha256(os.fsencode(workspace)).hexdigest()[:12]
        return RestrictedMount(workspace, f"/materials/gpu-recovery-{key}")

    def recovery_mounts(self, experiment: int) -> tuple[RestrictedMount, ...]:
        with self.changed:
            return tuple(
                dict.fromkeys(
                    self._previous_mount(job)
                    for job in self._selected(experiment)
                    if job.get("reattached") and Path(job["original_workspace"]).is_dir()
                )
            )

    def restore(self, source: Path) -> None:
        can_lookup = getattr(self.backend, "lookup", None) is not None
        with self.changed:
            for record in sorted((source / "gpu-jobs").glob("*/record.json")):
                job = json.loads(record.read_text())
                directory = self._directory(job)
                directory.mkdir(mode=0o700)
                self.jobs[job["job_id"]] = job
                if self._workspace(job).is_dir():
                    self._paths(job).mkdir(parents=True, exist_ok=True)
                if job["state"] in ACTIVE:
                    if not job["backend_handle"] and not can_lookup:
                        self._update(job, JobStatus("lost", message="No saved backend handle"))
                    else:
                        job["reattached"] = True
                        job.pop("cancel_error", None)
                        job.pop("cancel_sent", None)
                        if job.get("cancel_reason") in {"run closed", "worker stopped"}:
                            job.pop("cancel_reason")
                        if job["backend_handle"]:
                            self._emit_handle(job, "gpu_job_reattached")
                        else:
                            self._submission_unknown(job)
                self._save(job)
            self.jobs = dict(sorted(self.jobs.items(), key=lambda item: item[1]["submitted"]))
            self.changed.notify_all()

    def _copy_previous_logs(self, job: dict) -> None:
        paths = self._paths(job)
        if self._workspace(job) == Path(job["original_workspace"]) or not paths.is_dir():
            return
        try:
            for key in ("stdout", "stderr"):
                source = Path(job[key])
                if source.is_file():
                    shutil.copyfile(source, paths / f"{key}.log")
        except OSError as error:
            _LOG.warning("Could not copy resumed GPU job logs: %s", error)

    def _manage(self) -> None:
        next_poll = 0.0
        try:
            while True:
                with self.changed:
                    active = [
                        job
                        for job in self.jobs.values()
                        if job["state"] in ACTIVE and not (self.closing and job.get("cancel_error"))
                    ]
                    cancelling = [
                        job
                        for job in active
                        if (
                            job["state"] != "unknown"
                            and job.get("cancel_reason")
                            and not job.get("cancel_error")
                            and not job.get("cancel_sent")
                        )
                    ]
                    new = [
                        job
                        for job in active
                        if job["state"] == "queued"
                        and not job["backend_handle"]
                        and not job.get("cancel_reason")
                    ]
                    tracked = [
                        job for job in active if job["backend_handle"] or job["state"] == "unknown"
                    ]
                    poll = tracked if time.monotonic() >= next_poll else []
                    if not (cancelling or new or poll):
                        if self.closing and not active:
                            return
                        self.changed.wait(
                            timeout=max(0, next_poll - time.monotonic()) if tracked else None
                        )
                        continue
                for job in cancelling:
                    self._finish_cancel(job)
                for job in new:
                    self._submit(job)
                poll = [job for job in poll if job["state"] in ACTIVE]
                if poll:
                    known = [job for job in poll if job["backend_handle"]]
                    if known:
                        self._poll(known)
                    for job in poll:
                        if not job["backend_handle"]:
                            self._reconcile_submission(job)
                    next_poll = time.monotonic() + self.backend.poll_seconds
        except Exception as error:
            _LOG.exception("GPU job manager stopped")
            with self.changed:
                self.failure = error
                for waits in self._waiters.values():
                    for wait in waits:
                        if wait.set_running_or_notify_cancel():
                            wait.set_exception(RelayError("GPU job manager stopped"))
                self._waiters.clear()
                self.changed.notify_all()

    def _submit(self, job: dict) -> None:
        with self.changed:
            if job.get("cancel_reason"):
                return
        try:
            handle = self.backend.submit(
                JobSpec(
                    self._directory(job),
                    job["backend_name"],
                    job["gpus"],
                    job["minutes"],
                    job["cpus"],
                    job["memory_mib"],
                    Path(job["stdout"]),
                    Path(job["stderr"]),
                )
            )
        except SubmissionUnknown as error:
            _LOG.warning("Could not confirm GPU submission %s: %s", job["backend_name"], error)
            with self.changed:
                self._submission_unknown(job)
            self._reconcile_submission(job)
            return
        except Exception as error:
            with self.changed:
                job["worker_message"] = "The GPU job could not be started."
                self._update(job, JobStatus("failed", message=str(error), never_started=True))
            return
        with self.changed:
            self._save_handle(job, handle)

    def _save_handle(self, job: dict, handle: str) -> None:
        job["backend_handle"] = handle
        if job["state"] == "unknown":
            job.pop("cancel_error", None)
            job.pop("name_missing_since", None)
            self._update(job, JobStatus("queued"))
        else:
            self._save(job)
        event = "gpu_job_reattached" if job.get("reattached") else "gpu_job_submitted"
        self._emit_handle(job, event)

    def _emit_handle(self, job: dict, event: str) -> None:
        emit(
            self.run,
            event,
            experiment=job["experiment"],
            job_id=job["job_id"],
            backend=job["backend"],
            backend_handle=job["backend_handle"],
        )

    def _submission_unknown(self, job: dict) -> None:
        message = f"{job['backend'].capitalize()} submission outcome is unknown"
        self._update(job, JobStatus("unknown", message=message))

    def _reconcile_submission(self, job: dict) -> None:
        lookup = getattr(self.backend, "lookup", None)
        if lookup is None:
            with self.changed:
                self._update(job, JobStatus("lost", message="No saved backend handle"))
            return
        try:
            handle = lookup(job["backend_name"], job["submitted"])
        except RelayError as error:
            _LOG.warning("Could not look up GPU submission %s: %s", job["backend_name"], error)
            with self.changed:
                if job.get("cancel_reason") and not job.get("cancel_error"):
                    self._cancel_failed(job, str(error))
            return
        with self.changed:
            if handle is not None:
                self._save_handle(job, handle)
            else:
                now = time.time()
                first_miss = job.setdefault("name_missing_since", now)
                if now - first_miss >= _SUBMISSION_LOOKUP_GRACE_SECONDS:
                    job.pop("cancel_error", None)
                    message = f"No {job['backend'].capitalize()} job found by name"
                    self._update(job, JobStatus("lost", message=message))

    def _cancel_failed(self, job: dict, message: str) -> None:
        job["cancel_error"] = message
        self._save(job)
        emit(
            self.run,
            "gpu_job_cancel_failed",
            experiment=job["experiment"],
            job_id=job["job_id"],
            message=message,
        )
        self.changed.notify_all()

    def _finish_cancel(self, job: dict) -> None:
        try:
            status = (
                self.backend.cancel(job["backend_handle"])
                if job["backend_handle"]
                else JobStatus("cancelled", message=job["cancel_reason"], never_started=True)
            )
        except Exception as error:
            with self.changed:
                self._cancel_failed(job, str(error))
            return
        with self.changed:
            if status is not None and status.state not in ACTIVE:
                self._copy_previous_logs(job)
                self._update(job, status)
            else:
                job["cancel_sent"] = time.time()
                self._save(job)
                self.changed.notify_all()

    def _poll(self, jobs: list[dict]) -> None:
        try:
            statuses = self.backend.poll([job["backend_handle"] for job in jobs])
        except Exception as error:
            _LOG.warning("Could not check GPU job status: %s", error)
            statuses = {}
        with self.changed:
            for job in jobs:
                status = statuses.get(job["backend_handle"])
                if status is not None:
                    if status.state not in ACTIVE:
                        job.pop("cancel_error", None)
                        self._copy_previous_logs(job)
                    self._update(job, status)
                sent = job.get("cancel_sent")
                if (
                    job["state"] in ACTIVE
                    and sent
                    and time.time() - sent > 90
                    and not job.get("cancel_error")
                ):
                    self._cancel_failed(
                        job, "Backend did not confirm cancellation within 90 seconds"
                    )
