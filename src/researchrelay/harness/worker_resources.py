"""Report the worker's assigned CPUs and the host's shared memory capacity."""

import re
from pathlib import Path

from .. import memguard

_MEMINFO = Path("/proc/meminfo")


def memory_capacity() -> tuple[int | None, bool]:
    """Memory in bytes, and whether it is a cgroup limit rather than physical RAM."""
    try:
        return min(limit for _, limit in memguard.memory_cgroups()), True
    except memguard.GuardUnavailable:
        pass

    try:
        meminfo = _MEMINFO.read_text()
    except OSError:
        return None, False
    total = re.search(r"^MemTotal:[ \t]+([1-9][0-9]*)[ \t]+kB$", meminfo, re.MULTILINE)
    return (int(total[1]) * 1024 if total else None), False


GPU_JOB_RESOURCES = {
    "slurm": (
        "GPU jobs get their own CPUs and memory from the scheduler: they do not use this "
        "experiment's CPUs or the run's shared memory, and several can run at the same time."
    ),
    "local": "GPU jobs run on this machine and use the run's shared CPUs and memory.",
}


def worker_resource_message(cpus: int, max_workers: int, gpu_backend: str | None = None) -> str:
    """Describe the experiment's assigned CPUs and the run's shared memory capacity."""
    facts = [f"CPUs assigned to this experiment: {cpus}."]
    memory, limited = memory_capacity()
    if memory is not None:
        label = "Memory limit" if limited else "Physical memory"
        facts.append(
            f"{label}: {memory / 1e9:.1f} GB, shared by all roles and evaluations in this run."
        )
    facts.append(f"Configured parallel workers: {max_workers}.")
    if gpu_backend is not None:
        facts.append(GPU_JOB_RESOURCES[gpu_backend])
    return " ".join(facts)
