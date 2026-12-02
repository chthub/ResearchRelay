"""Worker start facts from synthetic proc and cgroup files."""

import os
from functools import partial
from pathlib import Path

import pytest

from researchrelay import memguard
from researchrelay.harness import worker_resources
from researchrelay.harness.gpu import GPUJobs


@pytest.fixture
def host_files(tmp_path, monkeypatch):
    mount = tmp_path / "cgroup"
    job = mount / "job"
    task = job / "task"
    task.mkdir(parents=True)
    membership = tmp_path / "membership"
    membership.write_text("0::/job/task\n")
    for folder in (mount, job, task):
        (folder / "memory.max").write_text("max\n")
        (folder / "memory.stat").write_text("anon 0\nshmem 0\n")
    read_cgroups = partial(memguard.memory_cgroups, membership, mount)
    monkeypatch.setattr(memguard, "memory_cgroups", read_cgroups)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:  31250000 kB\nMemFree:  5000 kB\n")
    monkeypatch.setattr(worker_resources, "_MEMINFO", meminfo)
    return job, task, meminfo


def test_worker_reports_smallest_cgroup_limit(host_files):
    job, task, _ = host_files
    (job / "memory.max").write_text("8000000000\n")
    (task / "memory.max").write_text("16000000000\n")
    assert worker_resources.memory_capacity() == (8 * 10**9, True)
    assert worker_resources.worker_resource_message(2, 3) == (
        "CPUs assigned to this experiment: 2. "
        "Memory limit: 8.0 GB, shared by all roles and evaluations in this run. "
        "Configured parallel workers: 3."
    )


@pytest.mark.usefixtures("host_files")
def test_worker_reports_physical_memory_without_cgroup_limit():
    assert worker_resources.memory_capacity() == (32 * 10**9, False)
    assert worker_resources.worker_resource_message(2, 3) == (
        "CPUs assigned to this experiment: 2. "
        "Physical memory: 32.0 GB, shared by all roles and evaluations in this run. "
        "Configured parallel workers: 3."
    )


def test_worker_omits_memory_when_neither_source_is_readable(host_files):
    _, _, meminfo = host_files
    meminfo.unlink()
    assert worker_resources.memory_capacity() == (None, False)
    assert worker_resources.worker_resource_message(2, 3) == (
        "CPUs assigned to this experiment: 2. Configured parallel workers: 3."
    )


@pytest.mark.usefixtures("host_files")
@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("slurm", "GPU jobs get their own CPUs and memory from the scheduler"),
        ("local", "GPU jobs run on this machine and use the run's shared CPUs and memory."),
    ],
)
def test_worker_is_told_gpu_resources_and_request_limits(backend, expected, tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(5)))
    gpu = {
        "backend": backend,
        "max_gpus_per_job": 2,
        "max_minutes_per_job": 50,
        backend: {"cpus_per_gpu": 4, "memory_per_gpu": "70G"},
    }
    manager = GPUJobs(tmp_path, gpu, Path("."))
    try:
        message = worker_resources.worker_resource_message(
            2, 3, gpu_note=manager.resource_message()
        )
    finally:
        manager.close()
    assert expected in message
    assert (
        "run_gpu limits per job: GPU count 2, time 50 minutes. "
        "Limits per requested GPU: CPU count 4, host RAM 71680 MiB."
    ) in message
    assert ("Local GPU jobs are also limited to 5 CPUs per job." in message) == (backend == "local")
    assert "GPU jobs" not in worker_resources.worker_resource_message(2, 3)
    assert "run_gpu" not in worker_resources.worker_resource_message(2, 3)
