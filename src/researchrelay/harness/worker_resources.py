"""Report the worker's assigned CPUs and the host's shared memory capacity."""

import re
from pathlib import Path

from .. import memguard


def _mount_path(field: str) -> Path:
    # mountinfo escapes whitespace and backslashes in paths with octal sequences.
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field))


def memory_capacity(
    proc: Path | None = None, cgroup_mount: Path = Path("/sys/fs/cgroup")
) -> tuple[int | None, bool]:
    """Memory in bytes, and whether it is a cgroup limit rather than physical RAM."""
    try:
        cgroups = (
            memguard.memory_cgroups()
            if proc is None
            else memguard.memory_cgroups(proc / "self/cgroup", cgroup_mount)
        )
    except memguard.GuardUnavailable:
        pass
    else:
        return min(limit for _, limit in cgroups), True

    proc = proc if proc is not None else Path("/proc")
    membership = proc / "self/cgroup"
    # The guard uses the standard v2 mount. The host can also report limits from
    # v1 or a cgroup filesystem mounted elsewhere or rooted at a subtree.
    try:
        mounts = (proc / "self/mountinfo").read_text().splitlines()
    except OSError:
        mounts = []
    limits: list[int] = []
    for line in mounts:
        before, _, after = line.partition(" - ")
        fields, fs = before.split(), after.split()
        if len(fields) < 5 or len(fs) < 3:
            continue
        legacy = fs[0] == "cgroup" and "memory" in fs[2].split(",")
        if not legacy and fs[0] != "cgroup2":
            continue
        mount_root, mount = map(_mount_path, fields[3:5])
        if not legacy and mount == cgroup_mount and mount_root == Path("/"):
            continue  # Already checked the standard v2 mount.
        try:
            limits.extend(
                limit
                for _, limit in memguard.memory_cgroups(
                    membership, mount, mount_root=mount_root, legacy=legacy
                )
            )
        except memguard.GuardUnavailable:
            continue
    if limits:
        return min(limits), True

    try:
        meminfo = (proc / "meminfo").read_text()
    except OSError:
        return None, False
    total = re.search(r"^MemTotal:[ \t]+([1-9][0-9]*)[ \t]+kB$", meminfo, re.MULTILINE)
    return (int(total[1]) * 1024 if total else None), False


def worker_resource_message(cpus: int, max_workers: int) -> str:
    """Describe the experiment's assigned CPUs and the run's shared memory capacity."""
    facts = [f"CPUs assigned to this experiment: {cpus}."]
    memory, limited = memory_capacity()
    if memory is not None:
        label = "Memory limit" if limited else "Physical memory"
        facts.append(
            f"{label}: {memory / 1e9:.1f} GB, shared by all roles and evaluations in this run."
        )
    facts.append(f"Configured parallel workers: {max_workers}.")
    return " ".join(facts)
