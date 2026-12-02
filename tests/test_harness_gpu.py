"""GPU jobs without CUDA hardware, a real scheduler, or provider calls."""

import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from test_harness_resume import source_run

from researchrelay.agentbox import RestrictedMount, restricted_sandbox_command
from researchrelay.common import RelayError
from researchrelay.harness import gpu_backends, gpu_runner
from researchrelay.harness.gpu import GPUJobs
from researchrelay.harness.gpu_backends import JobSpec, JobStatus, LocalBackend, SlurmBackend
from researchrelay.harness.gpu_config import validate_gpu
from researchrelay.harness.resume import load_resume

SLURM = {
    "account": "example",
    "partition": "gpu",
    "gpu_type": "a100",
    "cpus_per_gpu": 4,
    "memory_per_gpu": "8G",
}
GPU = {
    "backend": "slurm",
    "roles": ["worker"],
    "slurm": SLURM,
    "max_gpus_per_job": 1,
    "max_minutes_per_job": 3,
    "max_jobs_per_experiment": 2,
    "max_running_jobs_per_experiment": 1,
    "max_gpu_hours": 0.05,
}


class FakeBackend:
    poll_seconds = 0.01

    def __init__(self):
        self.specs: dict[str, JobSpec] = {}
        self.states: dict[str, JobStatus] = {}
        self.cancelled: list[str] = []

    def submit(self, spec):
        identifier = spec.directory.name
        self.specs[identifier] = spec
        return identifier

    def poll(self, handles):
        return {handle: self.states[handle] for handle in handles if handle in self.states}

    def cancel(self, handle):
        self.cancelled.append(handle)
        return JobStatus("cancelled")


def workspace_at(run, number=1):
    workspace = run / "work" / f"worker_reviewer{number}"
    workspace.mkdir(parents=True)
    (workspace / "script.py").write_text("print(42)\n")
    return workspace


def await_state(manager, experiment, identifier, target):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        status = manager.status(experiment, {"job_id": identifier}, deadline=deadline)
        if status["state"] == target:
            return status
        manager.status(experiment, {"job_id": identifier, "wait_seconds": 0.02}, deadline=deadline)
    pytest.fail(f"GPU job did not become {target}: {manager.jobs[identifier]}")


@pytest.fixture
def managed(tmp_path):
    workspace = workspace_at(tmp_path)
    backend = FakeBackend()
    manager = GPUJobs(tmp_path, validate_gpu(GPU, tmp_path), Path(sys.prefix), backend=backend)
    try:
        yield manager, workspace, backend
    finally:
        manager.close()


@pytest.mark.parametrize(("field", "value", "label"), [
    ("args", ["x\0y"], r"args\[0\]"),
    ("args", ["\ud800"], r"args\[0\]"),
    ("script", "file\ud800.py", "script"),
    ("interpreter", "py\ud800", "interpreter"),
])
def test_run_gpu_rejects_unpassable_arguments_before_admission(managed, field, value, label):
    manager, workspace, backend = managed
    args = {"interpreter": "python", "script": "script.py", "minutes": 1} | {field: value}
    with pytest.raises(RelayError, match=f"run_gpu {label}.*launcher"):
        manager.submit(1, workspace, (), args)
    assert not manager.jobs and not backend.specs


def test_local_admission_uses_manager_affinity(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(4)))
    workspace = workspace_at(tmp_path)
    config = GPU | {"backend": "local", "local": {"cpus_per_gpu": 4, "memory_per_gpu": "8G"}}
    manager = GPUJobs(tmp_path, config, Path(sys.prefix), backend=FakeBackend())
    try:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0})
        receipt = manager.submit(1, workspace, (), {
            "interpreter": "python", "script": "script.py", "minutes": 1,
        })
        assert manager.jobs[receipt["job_id"]]["cpus"] == 4
    finally:
        manager.close()


def test_limits_evidence_and_cancellation(managed):
    manager, workspace, backend = managed
    command = {"interpreter": "python", "script": "script.py", "minutes": 3, "args": [";", "x y"]}
    for override, limit in (
        ({"gpus": 2}, "max_gpus_per_job=1"),
        ({"minutes": 4}, "max_minutes_per_job=3"),
        ({"cpus": 5}, "CPU limit of 4"),
        ({"memory": "9G"}, "memory limit of 8192 MiB"),
        ({"script": "../script.py"}, "in your experiment directory"),
    ):
        with pytest.raises(RelayError, match=limit):
            manager.submit(1, workspace, (), command | override)
    first = manager.submit(1, workspace, (), command)
    assert first["state"] == "queued"
    identifier = first["job_id"]
    with pytest.raises(RelayError, match="max_running_jobs_per_experiment=1"):
        manager.submit(1, workspace, (), command)
    with pytest.raises(RelayError, match="max_gpu_hours=0.05"):
        manager.submit(2, workspace_at(manager.run, 2), (), command)
    with pytest.raises(RelayError, match="Unknown GPU job_id"):
        manager.cancel(2, {"job_id": identifier})
    with pytest.raises(RelayError, match="Unknown GPU job_id"):
        manager.status(2, {"job_id": identifier}, deadline=time.monotonic())
    assert not manager.status(2, {}, deadline=time.monotonic())["jobs"]

    now = time.time()
    backend.states[identifier] = JobStatus("running", started=now)
    await_state(manager, 1, identifier, "running")
    backend.states[identifier] = JobStatus("succeeded", 0, now, now + 1)
    status = await_state(manager, 1, identifier, "succeeded")
    assert status["exit_code"] == 0 and status["elapsed_seconds"] == 1
    assert status["queued_seconds"] >= 0
    assert status["stdout"] == f"/work/worker_reviewer1/gpu-jobs/{identifier}/stdout.log"
    record = json.loads((manager.root / identifier / "record.json").read_text())
    assert record["command"] == [
        "/opt/venv/bin/python",
        "/work/worker_reviewer1/script.py",
        ";",
        "x y",
    ]
    assert (
        record["script_sha256"]
        == hashlib.sha256((workspace / "script.py").read_bytes()).hexdigest()
    )
    assert record["backend_handle"] == identifier
    assert [entry["state"] for entry in record["transitions"]] == ["queued", "running", "succeeded"]
    assert (workspace / "gpu-jobs" / identifier / "record.json").is_file()
    assert "gpu_job_succeeded" in (manager.run / "events.jsonl").read_text()

    second = manager.submit(1, workspace, (), command | {"minutes": 1})["job_id"]
    backend.states[second] = JobStatus("running")
    await_state(manager, 1, second, "running")
    assert manager.cancel(1, {"job_id": second})["state"] == "cancelled"
    assert backend.cancelled == [second]
    with pytest.raises(RelayError, match="max_jobs_per_experiment=2"):
        manager.submit(1, workspace, (), command)


def test_submission_records_small_experiment_files(managed):
    manager, workspace, _ = managed
    included = {
        "script.py": b"print(42)\n",
        "lib/helpers.py": b"VALUE = 1\n",
        "settings": b"x=2\n",
    }
    ignored = ("gpu-jobs/previous/stdout.log", "lib/__pycache__/helper.pyc", ".cache/cache")
    for name in (*included, *ignored):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(included.get(name, b"ignored"))
    with (workspace / "large.txt").open("wb") as stream:
        stream.truncate(5 * 1024**2 + 1)
    (workspace / "alias").symlink_to("script.py")
    os.mkfifo(workspace / "pipe")
    identifier = manager.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    (workspace / "settings").write_text("x=3\n")
    for directory in (manager.root, workspace / "gpu-jobs"):
        record = json.loads((directory / identifier / "record.json").read_text())
        assert record["file_manifest"] == [
            {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(included.items())
        ]


def test_poll_error_leaves_running_job_active(managed, monkeypatch):
    manager, workspace, backend = managed
    identifier = manager.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    backend.states[identifier] = JobStatus("running")
    await_state(manager, 1, identifier, "running")
    original_poll = backend.poll
    failed, retried = Event(), Event()

    def poll(handles):
        if not failed.is_set():
            failed.set()
            raise RelayError("Scheduler unavailable")
        retried.set()
        return original_poll(handles)

    monkeypatch.setattr(backend, "poll", poll)
    assert retried.wait(3), "The manager stopped polling after one failed query"
    status = manager.status(1, {"job_id": identifier}, deadline=time.monotonic())
    assert status["state"] == "running"
    assert backend.cancelled == []


def test_experiment_cancel_waits_for_terminal_status_after_poll_error(managed, monkeypatch):
    manager, workspace, backend = managed
    identifier = manager.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    backend.states[identifier] = JobStatus("running")
    await_state(manager, 1, identifier, "running")
    original_poll = backend.poll
    failed = False

    def poll(handles):
        nonlocal failed
        if backend.cancelled:
            if not failed:
                failed = True
                raise RelayError("Scheduler unavailable")
            return {identifier: JobStatus("cancelled")}
        return original_poll(handles)

    monkeypatch.setattr(backend, "poll", poll)
    monkeypatch.setattr(backend, "cancel", backend.cancelled.append)
    manager.cancel_experiment(1, "worker submitted result")
    assert failed
    assert backend.cancelled == [identifier]
    assert manager.jobs[identifier]["state"] == "cancelled"


def test_close_reports_unconfirmed_cancellation_on_poll_timeout(tmp_path, monkeypatch):
    workspace = workspace_at(tmp_path)
    backend = FakeBackend()
    manager = GPUJobs(tmp_path, GPU, Path(sys.prefix), backend=backend)
    identifier = manager.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    backend.states[identifier] = JobStatus("running")
    await_state(manager, 1, identifier, "running")
    original_poll = backend.poll

    def poll(handles):
        if backend.cancelled:
            with manager.changed:
                manager.jobs[identifier]["cancel_sent"] -= 91
            raise RelayError("Scheduler unavailable")
        return original_poll(handles)

    monkeypatch.setattr(backend, "poll", poll)
    monkeypatch.setattr(backend, "cancel", backend.cancelled.append)
    with pytest.raises(RelayError, match="Backend did not confirm cancellation within 90 seconds"):
        manager.close()
    record = json.loads((manager.root / identifier / "record.json").read_text())
    assert record["state"] == "running"
    assert record["cancel_error"] == "Backend did not confirm cancellation within 90 seconds"
    assert record["backend_handle"] == identifier
    assert backend.cancelled == [identifier]


def test_experiment_cleanup_after_failed_close_does_not_retry(tmp_path, monkeypatch):
    workspace = workspace_at(tmp_path)
    backend = FakeBackend()
    manager = GPUJobs(tmp_path, GPU, Path(sys.prefix), backend=backend)
    identifier = manager.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    backend.states[identifier] = JobStatus("running")
    await_state(manager, 1, identifier, "running")

    def cancel(handle):
        backend.cancelled.append(handle)
        raise RelayError("Scheduler unavailable")

    monkeypatch.setattr(backend, "cancel", cancel)
    with pytest.raises(RelayError, match="Scheduler unavailable"):
        manager.close()
    assert not manager._thread.is_alive()
    errors = []

    def cleanup():
        try:
            manager.cancel_experiment(1, "worker stopped")
        except RelayError as error:
            errors.append(str(error))

    worker = Thread(target=cleanup, daemon=True)
    worker.start()
    try:
        worker.join(timeout=3)
        assert not worker.is_alive(), "Worker cleanup waited for the stopped manager"
        assert errors == ["Could not cancel GPU jobs: Scheduler unavailable"]
        assert manager.jobs[identifier]["cancel_error"] == "Scheduler unavailable"
        assert backend.cancelled == [identifier]
    finally:
        if worker.is_alive():
            with manager.changed:
                manager.failure = RelayError("Release the regression test waiter")
                manager.changed.notify_all()
            worker.join(timeout=3)


@pytest.mark.parametrize(
    "key", ["max_jobs_per_experiment", "max_running_jobs_per_experiment", "max_gpu_hours"]
)
def test_gpu_cap_can_be_omitted_but_must_be_positive_if_present(key, tmp_path):
    assert key not in validate_gpu({k: v for k, v in GPU.items() if k != key}, tmp_path)
    for invalid in (None, 0, -1, True):
        with pytest.raises(RelayError, match=rf"gpu\.{key}"):
            validate_gpu(GPU | {key: invalid}, tmp_path)


@pytest.mark.parametrize("key", ["max_gpus_per_job", "max_minutes_per_job"])
def test_gpu_per_job_limits_are_required(key, tmp_path):
    with pytest.raises(RelayError, match=rf"gpu\.{key}"):
        validate_gpu({k: v for k, v in GPU.items() if k != key}, tmp_path)


def test_gpu_admits_jobs_without_optional_caps(tmp_path):
    optional = {"max_jobs_per_experiment", "max_running_jobs_per_experiment", "max_gpu_hours"}
    config = validate_gpu({k: v for k, v in GPU.items() if k not in optional}, tmp_path)
    workspace = workspace_at(tmp_path)
    manager = GPUJobs(tmp_path, config, Path(sys.prefix), backend=FakeBackend())
    try:
        command = {"interpreter": "python", "script": "script.py", "minutes": 3}
        identifiers = {manager.submit(1, workspace, (), command)["job_id"] for _ in range(3)}
        status = manager.status(1, {}, deadline=time.monotonic())
        assert set(status) == {"jobs"}
        assert {job["job_id"] for job in status["jobs"] if job["state"] == "queued"} == identifiers
        assert len(identifiers) == 3
    finally:
        manager.close()


def test_resume_reattaches_saved_handle_and_marks_missing_job_lost(managed, tmp_path):
    manager, workspace, backend = managed
    identifier = manager.submit(
        1,
        workspace,
        (),
        {
            "interpreter": "python",
            "script": "script.py",
            "minutes": 1,
        },
    )["job_id"]
    lost = manager.submit(
        2,
        workspace_at(tmp_path, 2),
        (),
        {
            "interpreter": "python",
            "script": "script.py",
            "minutes": 1,
        },
    )["job_id"]
    backend.states[identifier], backend.states[lost] = JobStatus("running"), JobStatus("running")
    await_state(manager, 1, identifier, "running")
    await_state(manager, 2, lost, "running")
    # Copy the records of the abandoned controller; the resumed backend still sees one job.
    new_run = tmp_path / "continuation"
    current = workspace_at(new_run)
    backend.specs[identifier].stdout.write_text("previous output\n")
    resumed_backend = FakeBackend()
    resumed_backend.states = {identifier: JobStatus("running"), lost: JobStatus("lost")}
    resumed = GPUJobs(new_run, GPU, Path(sys.prefix), backend=resumed_backend)
    try:
        resumed.restore(tmp_path)
        reattached = await_state(resumed, 1, identifier, "running")
        assert resumed.recovery_mounts(1)[0].target == reattached["previous_workspace"]
        await_state(resumed, 2, lost, "lost")
        resumed.close()
        assert resumed_backend.cancelled == [identifier]
        assert (current / "gpu-jobs" / identifier / "stdout.log").read_text() == "previous output\n"
        assert manager.jobs[identifier]["state"] == "running"
    finally:
        resumed.close()


def test_resume_allows_unconfirmed_gpu_shutdown_only_when_role_sandboxes_closed(tmp_path):
    source, task, base_config, limits = source_run(tmp_path)
    config = base_config | {"gpu": GPU}
    (source / "runtime-config.json").write_text(json.dumps(config))
    result = source / "result.json"
    state = json.loads(result.read_text())
    result.write_text(json.dumps(state | {"shutdown_confirmed": False}))
    with pytest.raises(RelayError, match="Resume requires a closed interrupted research run"):
        load_resume(source, task, config, limits)
    result.write_text(
        json.dumps(state | {"shutdown_confirmed": False, "gpu_shutdown_pending": True})
    )
    resumed = load_resume(source, task, config, limits)
    assert resumed.saved_workers[1]["summary"] == "Already implemented"


@pytest.fixture
def fake_slurm(tmp_path, monkeypatch):
    state = tmp_path / "scheduler.json"
    calls = tmp_path / "commands.jsonl"
    script = tmp_path / "fake_scheduler"
    script.write_text(f"""#!{sys.executable}
import json, sys, time
from pathlib import Path
name = Path(sys.argv[0]).name
with Path({str(calls)!r}).open('a') as stream:
    stream.write(json.dumps([name, *sys.argv[1:]]) + '\\n')
settings = json.loads(Path({str(state)!r}).read_text())
by_name = any(arg.startswith('--name=') for arg in sys.argv[1:])
value = settings.get(name + '_name' if by_name else name, settings.get(name, [0, '']))
if len(value) > 2:
    time.sleep(value[2])
print(value[1], file=sys.stderr if value[0] else sys.stdout, end='')
sys.exit(value[0])
""")
    script.chmod(0o700)
    for name in ("sbatch", "squeue", "sacct", "scancel"):
        (tmp_path / name).symlink_to(script)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    return state, calls


@pytest.mark.integration
def test_slurm_fake_cli_submission_status_failures_timeout_cancel_and_lost(tmp_path, fake_slurm):
    state, calls = fake_slurm
    state.write_text(
        json.dumps(
            {
                "sbatch": [0, "41;example\n"],
                "squeue": [0, "41|PENDING|N/A\n42|STOPPED|2026-01-01T12:00:00\n"],
            }
        )
    )
    backend = SlurmBackend(SLURM)
    spec = JobSpec(
        tmp_path, "run-exp1-job", 1, 3, 4, 8192, tmp_path / "stdout.log", tmp_path / "stderr.log"
    )
    assert backend.submit(spec) == "41"
    rendered = (tmp_path / "job.sbatch").read_text()
    assert "#SBATCH --gpus=a100:1\n" in rendered
    assert "#SBATCH --time=3\n" in rendered
    assert "#SBATCH --cpus-per-task=4\n" in rendered
    assert "#SBATCH --mem=8192M\n" in rendered
    assert "#SBATCH --export=NIL\n" in rendered
    assert "-m researchrelay.harness.gpu_runner " in rendered
    statuses = backend.poll(["41", "42"])
    assert [statuses[job].state for job in ("41", "42")] == ["queued", "running"]
    assert statuses["42"].started is not None
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert commands == [
        ["sbatch", "--parsable", str(tmp_path / "job.sbatch")],
        ["squeue", "--noheader", "--jobs=41,42", "--format=%i|%T|%S"],
    ]
    start, end = "2026-01-01T12:00:00", "2026-01-01T12:00:15"
    state.write_text(
        json.dumps(
            {
                "squeue": [1, "slurm_load_jobs error: Invalid job id specified"],
                "sacct": [
                    0,
                    f"41|COMPLETED|0:0|{start}|{end}\n42|FAILED|7:0|{start}|{end}\n"
                    f"43|TIMEOUT|0:15|{start}|{end}\n44|CANCELLED by 10|0:0|Unknown|{end}\n",
                ],
            }
        )
    )
    ids = ["41", "42", "43", "44", "45"]
    results = backend.poll(ids)
    assert [(v.state, v.exit_code) for v in results.values()] == [
        ("succeeded", 0),
        ("failed", 7),
        ("timed_out", 143),
        ("cancelled", 0),
    ]
    assert results["41"].started == statuses["42"].started
    assert "45" not in results  # Allow an accounting delay before declaring a job lost.
    backend._missing["45"] -= 30
    assert backend.poll(ids)["45"].state == "lost"
    backend.cancel("44")
    assert json.loads(calls.read_text().splitlines()[-1]) == ["scancel", "44"]
    state.write_text(
        json.dumps({"sbatch": [1, "invalid account"], "squeue": [1, "controller unavailable"]})
    )
    with pytest.raises(RelayError, match="sbatch: invalid account"):
        backend.submit(spec)
    assert json.loads(calls.read_text().splitlines()[-1])[0] == "sbatch"
    with pytest.raises(RelayError, match="squeue: controller unavailable"):
        backend.poll(["41"])


@pytest.mark.integration
@pytest.mark.parametrize("reply", [[0, "41", 10], [0, "garbled"], [1, ""]])
def test_slurm_adopts_job_after_lost_submission_reply(tmp_path, fake_slurm, monkeypatch, reply):
    state, calls = fake_slurm
    workspace = workspace_at(tmp_path)
    state.write_text(
        json.dumps(
            {"sbatch": reply, "squeue_name": [0, "41\n"], "squeue": [0, "41|RUNNING|Unknown\n"]}
        )
    )
    run = subprocess.run

    def run_cli(argv, **kwargs):
        if argv[0] == "sbatch" and reply[-1] == 10:
            kwargs["timeout"] = 0.25
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_cli)
    backend = SlurmBackend(SLURM)
    backend.poll_seconds = 0.02
    manager = GPUJobs(tmp_path, GPU, Path(sys.prefix), backend=backend)
    try:
        identifier = manager.submit(
            1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 3}
        )["job_id"]
        await_state(manager, 1, identifier, "running")
        record = json.loads((manager.root / identifier / "record.json").read_text())
        assert record["backend_handle"] == "41"
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        assert [cmd[0] for cmd in commands].count("sbatch") == 1
        assert f"--name={tmp_path.name[:48]}-exp1-{identifier}" in commands[1]
    finally:
        state.write_text(json.dumps({"sacct": [0, "41|CANCELLED|0:0|Unknown|Unknown\n"]}))
        manager.close()


@pytest.mark.integration
def test_slurm_lookup_failure_keeps_submission_unknown_and_blocks_retry(
    tmp_path, fake_slurm
):
    state, calls = fake_slurm
    state.write_text(json.dumps({"sbatch": [0, ""], "squeue": [1, "controller unavailable"]}))
    recovered = json.dumps(
        {"sacct_name": [0, "41\n"], "sacct": [0, "41|COMPLETED|0:0|Unknown|Unknown\n"]}
    )
    workspace = workspace_at(tmp_path)
    backend = SlurmBackend(SLURM)
    backend.poll_seconds = 0.02
    manager = GPUJobs(
        tmp_path, GPU | {"max_running_jobs_per_experiment": None}, Path(sys.prefix), backend=backend
    )
    request = {"interpreter": "python", "script": "script.py", "minutes": 3}
    try:
        identifier = manager.submit(1, workspace, (), request)["job_id"]
        assert "unknown" in await_state(manager, 1, identifier, "unknown")["message"]
        with pytest.raises(RelayError, match="unknown Slurm submission"):
            manager.submit(1, workspace, (), request)
        with pytest.raises(RelayError, match="max_gpu_hours"):
            manager.submit(2, workspace_at(tmp_path, 2), (), request)
        with pytest.raises(RelayError, match="Could not confirm GPU job cancellation"):
            manager.cancel(1, {"job_id": identifier})
        assert manager.jobs[identifier]["backend_handle"] is None
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        assert [cmd[0] for cmd in commands].count("sbatch") == 1
        assert "scancel" not in [cmd[0] for cmd in commands]
        state.write_text(recovered)
        await_state(manager, 1, identifier, "succeeded")
        assert manager.jobs[identifier]["backend_handle"] == "41"
    finally:
        state.write_text(recovered)
        manager.close()


@pytest.mark.integration
def test_slurm_resume_reconciles_queued_job_without_handle(managed, tmp_path, fake_slurm):
    original, workspace, fake = managed
    identifier = original.submit(
        1, workspace, (), {"interpreter": "python", "script": "script.py", "minutes": 1}
    )["job_id"]
    fake.states[identifier] = JobStatus("running")
    await_state(original, 1, identifier, "running")
    record = original.root / identifier / "record.json"
    old_job = json.loads(record.read_text())
    record.write_text(json.dumps(old_job | {"state": "queued", "backend_handle": None}))
    new_run = tmp_path / "continuation"
    workspace_at(new_run)
    state, calls = fake_slurm
    state.write_text(
        json.dumps({"sacct_name": [0, "41\n"], "sacct": [0, "41|COMPLETED|0:0|Unknown|Unknown\n"]})
    )
    backend = SlurmBackend(SLURM)
    backend.poll_seconds = 0.02
    manager = GPUJobs(new_run, GPU, Path(sys.prefix), backend=backend)
    try:
        manager.restore(tmp_path)
        status = await_state(manager, 1, identifier, "succeeded")
        assert "previous_workspace" in status
        assert manager.jobs[identifier]["backend_handle"] == "41"
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        name_arg = f"--name={fake.specs[identifier].name}"
        assert [(cmd[0], name_arg in cmd) for cmd in commands] == [
            ("squeue", True), ("sacct", True), ("squeue", False), ("sacct", False)
        ]
    finally:
        manager.close()


@pytest.mark.integration
@pytest.mark.parametrize("rejected", [False, True])
def test_slurm_gpu_budget_distinguishes_unknown_runtime_from_rejection(
    tmp_path, fake_slurm, rejected
):
    state, _ = fake_slurm
    workspace = workspace_at(tmp_path)
    state.write_text(
        json.dumps(
            {
                "sbatch": [1, "invalid account"] if rejected else [0, "41\n"],
                "sacct": [0, "41|COMPLETED|0:0|Unknown|2026-01-01T12:00:15\n"],
            }
        )
    )
    backend = SlurmBackend(SLURM)
    backend.poll_seconds = 0.02
    manager = GPUJobs(tmp_path, GPU, Path(sys.prefix), backend=backend)
    request = {"interpreter": "python", "script": "script.py", "minutes": 3}
    try:
        identifier = manager.submit(1, workspace, (), request)["job_id"]
        status = await_state(manager, 1, identifier, "failed" if rejected else "succeeded")
        second = workspace_at(tmp_path, 2)
        if rejected:
            assert manager.submit(2, second, (), request)["state"] == "queued"
            assert status["elapsed_seconds"] == 0
        else:
            with pytest.raises(RelayError, match="max_gpu_hours"):
                manager.submit(2, second, (), request)
            assert status["elapsed_seconds"] is None
    finally:
        manager.close()


ASSIGNED_UUID = "GPU-f3fb233b-8bbf-e4f0-4b0b-bc8510c8ebd7"


@pytest.fixture
def fake_nvidia_smi(tmp_path, monkeypatch):
    # Both physical devices are in proc, but Slurm exposes only the second one to NVML.
    proc = tmp_path / "proc/driver/nvidia/gpus"
    for pci, uuid, minor in (
        ("0000:25:00.0", "GPU-87663c91-8a40-21fd-957d-5c770c05faa8", 0),
        ("0000:81:00.0", ASSIGNED_UUID, 1),
    ):
        info = proc / pci / "information"
        info.parent.mkdir(parents=True)
        info.write_text(f"GPU UUID: \t {uuid}\nDevice Minor: \t {minor}\n")
    monkeypatch.setattr(gpu_runner, "NVIDIA_GPU_INFO", proc)
    failure = tmp_path / "nvidia-query-failure"
    executable = tmp_path / "nvidia-smi"
    executable.write_text(f"""#!/bin/sh
case "$1" in
  *minor_number*) printf '%s\\n' 'Field "minor_number" is not a valid field to query.'; exit 2 ;;
esac
[ "$#" -eq 2 ] && [ "$1" = --query-gpu=index,uuid ] && [ "$2" = --format=csv,noheader ] || exit 3
if [ -e '{failure}' ]; then
  printf '%s\\n' 'Failed to initialize NVML: fixture driver error' >&2
  exit 2
fi
printf '%s\\n' '0, {ASSIGNED_UUID}'
""")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")
    return failure


@pytest.mark.integration
@pytest.mark.usefixtures("fake_nvidia_smi")
@pytest.mark.parametrize("selection", ["0", ASSIGNED_UUID])
def test_device_mapping_and_sandbox_argv(tmp_path, monkeypatch, selection):
    workspace = workspace_at(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    libs = tmp_path / "nvidia-lib"
    libs.mkdir()
    original_stat = Path.stat

    def device_stat(path, *args, **kwargs):
        if str(path) in {
            "/dev/nvidia1",
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia-uvm-tools",
        }:
            return SimpleNamespace(st_mode=stat.S_IFCHR)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", device_stat)
    monkeypatch.setenv("SLURM_JOB_GPUS", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selection)
    assert gpu_runner.gpu_inventory() == {"0": (ASSIGNED_UUID, 1)}

    command = ("/opt/venv/bin/python", "/work/worker_reviewer1/script.py", ";")
    cpu = restricted_sandbox_command(
        workspace=workspace,
        runtime_env=Path(sys.prefix),
        command=command,
        mounts=(RestrictedMount(public, "/inputs/data/public"),),
        shared_workspace=workspace.parent,
        writable_workspace=True,
        info_fd=5,
        block_fd=6,
    )
    actual_run = subprocess.run
    sandbox_commands: list[list[str]] = []

    def run(argv, **kwargs):
        if argv[0] == "nvidia-smi":
            return actual_run(argv, **kwargs)
        sandbox_commands.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(gpu_runner.subprocess, "run", run)
    spec = {
        "gpus": 1,
        "workspace": str(workspace),
        "runtime_env": sys.prefix,
        "command": command,
        "script_sha256": hashlib.sha256((workspace / "script.py").read_bytes()).hexdigest(),
        "mounts": [(str(public), "/inputs/data/public")],
        "driver_library_dir": str(libs),
    }
    assert gpu_runner.run_job(spec) == 0
    (gpu,) = sandbox_commands
    assert cpu[cpu.index("CUDA_VISIBLE_DEVICES") + 1] == ""
    assert "--dev-bind" not in cpu and "--block-fd" in cpu
    assert gpu[gpu.index("CUDA_VISIBLE_DEVICES") + 1] == ASSIGNED_UUID
    for sandbox in (cpu, gpu):
        for name in ("USER", "LOGNAME"):
            assert sandbox[sandbox.index(name) + 1] == "agent"
    assert gpu[gpu.index("LD_LIBRARY_PATH") + 1] == "/opt/relay-gpu/lib"
    bind_sources = [gpu[i + 1] for i, arg in enumerate(gpu) if arg == "--dev-bind"]
    assert bind_sources == [
        "/dev/nvidia1",
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
        "/dev/nvidia-uvm-tools",
    ]
    assert gpu[gpu.index("--dev") + 2] == "--dev-bind"
    assert gpu[gpu.index("/sys") - 1 : gpu.index("/sys") + 2] == ["--ro-bind", "/sys", "/sys"]
    assert "/sys" not in cpu
    assert gpu[gpu.index(str(public)) - 1 : gpu.index(str(public)) + 2] == [
        "--ro-bind",
        str(public),
        "/inputs/data/public",
    ]
    assert gpu[gpu.index(str(workspace.parent)) - 1] == "--ro-bind"
    assert gpu[gpu.index(str(workspace)) - 1] == "--bind"
    assert "--unshare-net" in gpu and "/run/relay-model.sock" not in gpu
    assert gpu[gpu.index("--") + 1 :] == list(command)

    assert gpu_runner.run_job(spec | {"cpus": 1, "minutes": 1}, local_selection=selection) == 0
    local_gpu = sandbox_commands[-1]
    assert "--new-session" in gpu and "--new-session" not in local_gpu

    (workspace / "script.py").write_text("print(43)\n")
    with pytest.raises(RelayError, match="entry script changed after submission"):
        gpu_runner.run_job(spec)
    assert sandbox_commands == [gpu, local_gpu]


@pytest.mark.integration
@pytest.mark.usefixtures("fake_nvidia_smi")
def test_job_count_mismatch_shows_selection_and_inventory(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SLURM_JOB_GPUS", "1")
    with pytest.raises(RelayError, match="Expected 2 assigned GPUs, found 1") as failure:
        gpu_runner.run_job({"gpus": 2})
    assert "selection='0'" in str(failure.value)
    assert f"nvidia-smi inventory={{'0': ('{ASSIGNED_UUID}', 1)}}" in str(failure.value)


@pytest.mark.integration
def test_discovery_failure_writes_nvidia_smi_stderr(tmp_path, monkeypatch, fake_nvidia_smi, capsys):
    fake_nvidia_smi.touch()
    spec = JobSpec(tmp_path, "job", 1, 1, 1, 1, tmp_path / "stdout.log", tmp_path / "stderr.log")
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"gpus": 1, "stderr": str(spec.stderr)}))
    diagnostic = "Failed to initialize NVML: fixture driver error"

    monkeypatch.setattr(sys, "argv", ["gpu_runner", str(launch)])
    assert gpu_runner.main() == 1
    assert diagnostic in capsys.readouterr().err

    backend = LocalBackend()
    handle = backend.submit(spec)
    status = backend.poll([handle])[handle]
    assert status.state == "failed" and status.never_started
    assert diagnostic in spec.stderr.read_text()


@pytest.mark.integration
def test_local_launch_record_failure_kills_and_reaps_child(tmp_path, monkeypatch):
    backend = LocalBackend()
    backend._devices = ((ASSIGNED_UUID, 1),)
    popen = subprocess.Popen
    children = []

    def start(_argv, **kwargs):
        child = popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(child)
        return child

    def fail_write(*_args, **_kwargs):
        raise OSError("launch record write failed")

    spec = JobSpec(tmp_path, "job", 1, 1, 1, 1, tmp_path / "out", tmp_path / "err")
    (tmp_path / "launch.json").write_text(
        json.dumps({"gpus": 1, "stdout": str(spec.stdout), "stderr": str(spec.stderr)})
    )
    monkeypatch.setattr(gpu_backends.subprocess, "Popen", start)
    monkeypatch.setattr(gpu_backends, "write_json", fail_write)
    handle = backend.submit(spec)
    try:
        status = backend.poll([handle])[handle]
        assert status.state == "failed" and not status.never_started
        assert status.message == "launch record write failed"
        assert children[0].returncode == -signal.SIGKILL
        assert handle not in backend._children
    finally:
        for child in children:
            child.kill()
            child.wait(timeout=5)


def test_local_cancel_waits_for_group_after_leader_exit(tmp_path, monkeypatch):
    backend = LocalBackend()
    handle = str(tmp_path)
    pid = 12345
    (tmp_path / "local-state.json").write_text(
        json.dumps(
            {
                "host": gpu_backends.socket.gethostname(),
                "pid": pid,
                "identity": 1,
                "started": 1,
                "devices": [ASSIGNED_UUID],
            }
        )
    )
    signals = []
    checks_after_sigkill = 0

    def killpg(group, sig):
        nonlocal checks_after_sigkill
        assert group == pid
        if sig:
            signals.append(sig)
        elif signal.SIGKILL in signals:
            checks_after_sigkill += 1
            if checks_after_sigkill == 2:
                raise ProcessLookupError

    monkeypatch.setattr(gpu_backends.os, "killpg", killpg)
    monkeypatch.setattr(gpu_backends, "process_status", lambda _pid: None)
    monkeypatch.setattr(gpu_backends, "LOCAL_TERMINATE_SECONDS", 0, raising=False)

    assert backend.cancel(handle).state == "cancelled"
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert checks_after_sigkill == 2


@pytest.mark.integration
@pytest.mark.usefixtures("fake_nvidia_smi")
def test_local_queue_assigns_each_gpu_once_and_releases_on_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(gpu_backends, "process_status", lambda _pid: None)
    backend = LocalBackend()
    starts = []
    live_groups = set()

    def start(directory, spec, devices):
        starts.append(devices)
        pid = len(starts)
        live_groups.add(pid)
        (directory / "local-state.json").write_text(
            json.dumps(
                {
                    "host": gpu_backends.socket.gethostname(),
                    "pid": pid,
                    "identity": 0,
                    "started": 42,
                    "devices": devices,
                }
            )
        )
        return JobStatus("running", started=42)

    monkeypatch.setattr(backend, "_start", start)
    signals = []

    def killpg(pid, signum):
        if pid not in live_groups:
            raise ProcessLookupError
        if signum:
            live_groups.remove(pid)
            signals.append((pid, signum))

    monkeypatch.setattr(gpu_backends.os, "killpg", killpg)
    first = JobSpec(tmp_path / "first", "first", 1, 1, 1, 1, tmp_path / "out", tmp_path / "err")
    second = replace(first, directory=tmp_path / "second")
    for spec in (first, second):
        spec.directory.mkdir()
        (spec.directory / "launch.json").write_text('{"gpus": 1}')
    one, two = backend.submit(first), backend.submit(second)
    assert set(backend.poll([one, two])) == {one}
    assert set(backend.poll([one, two])) == {one}
    assert backend.cancel(two) == JobStatus("cancelled", never_started=True)
    two = backend.submit(second)
    backend.cancel(one)
    assert set(backend.poll([two])) == {two}
    assert starts == [[ASSIGNED_UUID], [ASSIGNED_UUID]] and signals == [(1, signal.SIGTERM)]
    assert LocalBackend().poll([two])[two].state == "running"
