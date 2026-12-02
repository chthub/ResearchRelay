"""Offline validation for the optional worker GPU runtime."""

from __future__ import annotations

import sys
from pathlib import Path

from ..common import RelayError
from .gpu_backends import BACKENDS, positive_int

REQUIRED_LIMITS = ("max_gpus_per_job", "max_minutes_per_job")
OPTIONAL_JOB_LIMITS = ("max_running_jobs_per_experiment", "max_jobs_per_experiment")
TOOLS = ("run_gpu", "gpu_status", "gpu_cancel")


def validate_gpu(value: object, base: Path) -> dict:
    if not isinstance(value, dict):
        raise RelayError("gpu must be an object")
    backend = value.get("backend")
    if not isinstance(backend, str) or backend not in BACKENDS:
        choices = " or ".join(map(repr, BACKENDS))
        raise RelayError(f"gpu.backend must be {choices}")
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
    BACKENDS[backend].validate_settings(value.get(backend))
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
