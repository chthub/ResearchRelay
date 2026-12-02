"""Offline validation for the optional worker GPU runtime."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from ..common import RelayError

REQUIRED_LIMITS = ("max_gpus_per_job", "max_minutes_per_job")
OPTIONAL_JOB_LIMITS = ("max_running_jobs_per_experiment", "max_jobs_per_experiment")
TOOLS = ("run_gpu", "gpu_status", "gpu_cancel")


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


def validate_gpu(value: object, base: Path) -> dict:
    if not isinstance(value, dict):
        raise RelayError("gpu must be an object")
    backend = value.get("backend")
    if backend not in ("slurm", "local"):
        raise RelayError("gpu.backend must be 'slurm' or 'local'")
    if value.get("roles") != ["worker"]:
        raise RelayError("gpu.roles must be ['worker']; other roles cannot run GPU jobs")
    for key in REQUIRED_LIMITS:
        positive_int(value.get(key), f"gpu.{key}")
    for key in OPTIONAL_JOB_LIMITS:
        if key in value:
            positive_int(value[key], f"gpu.{key}")
    if "max_gpu_hours" in value:
        hours = value["max_gpu_hours"]
        if (
            not isinstance(hours, (int, float))
            or isinstance(hours, bool)
            or not 0 < hours <= sys.float_info.max / 3600
        ):
            raise RelayError("gpu.max_gpu_hours must be finite and positive")
    settings = value.get(backend)
    if not isinstance(settings, dict):
        raise RelayError(f"gpu.{backend} must be an object")
    positive_int(settings.get("cpus_per_gpu"), f"gpu.{backend}.cpus_per_gpu")
    memory_mib(settings.get("memory_per_gpu"), f"gpu.{backend}.memory_per_gpu")
    if backend == "slurm":
        for key in ("account", "partition", "gpu_type"):
            raw = settings.get(key)
            if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", raw):
                raise RelayError(f"gpu.slurm.{key} must be a nonempty Slurm name")
    config = dict(value)
    if "driver_library_dir" in value:
        raw = value["driver_library_dir"]
        if not isinstance(raw, str) or not raw or "\0" in raw:
            raise RelayError("gpu.driver_library_dir must be a directory path")
        directory = (base / Path(raw).expanduser()).resolve()
        if not directory.is_dir():
            raise RelayError(f"gpu.driver_library_dir is not a directory: {directory}")
        config["driver_library_dir"] = str(directory)
    return config


def gpu_plan(config: dict) -> str:
    backend = config["backend"]
    settings = config[backend]
    fields = "; ".join(
        f"{key}={config[key]}"
        for key in (*REQUIRED_LIMITS, *OPTIONAL_JOB_LIMITS, "max_gpu_hours")
        if key in config
    )
    resources = "; ".join(f"{key}={value}" for key, value in settings.items())
    return f"{backend}; roles=worker; {fields}; {resources}"
