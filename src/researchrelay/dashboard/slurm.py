"""Optional Slurm lookups. Sites without Slurm simply get no job state."""

from __future__ import annotations

import subprocess
import time

ENDED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED")
_cache: dict[str, tuple[float, str | None]] = {}


def _first_line(command: list[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = done.stdout.strip().splitlines() if done.returncode == 0 else []
    return lines[0].strip() if lines else ""


def job_state(job: str | None) -> str | None:
    """RUNNING, PENDING, FAILED and so on; None when unknown."""
    if not job:
        return None
    cached = _cache.get(job)
    if cached and (time.time() - cached[0] < 20 or (cached[1] or "").startswith(ENDED)):
        return cached[1]
    line = _first_line(["squeue", "-h", "-j", job, "-o", "%T"]) or _first_line(
        ["sacct", "-n", "-X", "-j", job, "-o", "State"]
    )
    state = line.split()[0].rstrip("+") if line else None
    _cache[job] = (time.time(), state)
    return state
