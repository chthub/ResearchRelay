"""Report the worker's assigned CPUs and the host's shared memory capacity."""

import re
from pathlib import Path

from .. import memguard
from .gpu_config import memory_mib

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


def worker_resource_message(
    cpus: int, max_workers: int, gpu: dict | None = None, *, local_gpu_cpus: int | None = None
) -> str:
    """Describe the experiment's resources and GPU request limits, if enabled."""
    facts = [f"CPUs assigned to this experiment: {cpus}."]
    memory, limited = memory_capacity()
    if memory is not None:
        label = "Memory limit" if limited else "Physical memory"
        facts.append(
            f"{label}: {memory / 1e9:.1f} GB, shared by all roles and evaluations in this run."
        )
    facts.append(f"Configured parallel workers: {max_workers}.")
    if gpu is not None:
        backend = gpu["backend"]
        resources = gpu[backend]
        gpus = gpu["max_gpus_per_job"]
        cpus_per_gpu = resources["cpus_per_gpu"]
        memory_per_gpu = memory_mib(resources["memory_per_gpu"], "memory_per_gpu")
        facts.append(GPU_JOB_RESOURCES[backend])
        facts.append(
            f"run_gpu limits per job: GPU count {gpus}, time {gpu['max_minutes_per_job']} minutes. "
            f"Limits per requested GPU: CPU count {cpus_per_gpu}, host RAM {memory_per_gpu} MiB."
        )
        if (
            backend == "local"
            and local_gpu_cpus is not None
            and local_gpu_cpus < cpus_per_gpu * gpus
        ):
            facts.append(f"Local GPU jobs are also limited to {local_gpu_cpus} CPUs per job.")
    return " ".join(facts)
