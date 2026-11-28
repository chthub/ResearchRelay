"""Read-only checks, with no authentication refresh or model inference."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys

from .host_timeouts import SHUTDOWN_SECONDS


def environment_record() -> dict:
    packages = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            packages[name] = dist.version
    return {"python": sys.version, "python_executable": sys.executable, "packages": packages}


def version(command: list[str]) -> dict:
    if not shutil.which(command[0]):
        return {"available": False}
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=SHUTDOWN_SECONDS
        )
        return {
            "available": True,
            "returncode": completed.returncode,
            "output": completed.stdout.strip() or completed.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {"available": True, "timed_out": True}


def doctor() -> dict:
    gpu = version(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return {
        "environment": environment_record(),
        "node": version(["node", "--version"]),
        "pi": version(["pi", "--version"]),
        "claude": version(["claude", "--version"]),
        "gpu": gpu,
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "cuda_checked_with_torch": False,
        "cpu_affinity": len(os.sched_getaffinity(0)),
        "slurm_allocation": bool(os.environ.get("SLURM_JOB_ID")),
        "model_called": False,
    }
