"""Compute-node launcher: discover assigned devices and reuse the role sandbox builder."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from ..agentbox import RestrictedMount, regular_fd, restricted_sandbox_command, root_fd
from ..common import RelayError

NVIDIA_GPU_INFO = Path("/proc/driver/nvidia/gpus")


def gpu_inventory() -> dict[str, tuple[str, int]]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            check=True,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
                "LC_ALL": "C",
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        output = [
            value.decode(errors="replace").strip() if isinstance(value, bytes) else value.strip()
            for value in (error.stderr, error.stdout)
            if value
        ]
        raise RelayError("\n".join([str(error), *output])) from error

    # The proc entries show physical minors; nvidia-smi indices may be cgroup-relative.
    minors = {}
    for path in NVIDIA_GPU_INFO.glob("*/information"):
        fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
        minor = fields.get("Device Minor", "").strip()
        if minor.isascii() and minor.isdecimal():
            minors[fields.get("GPU UUID", "").strip()] = int(minor)
    devices = {}
    for row in result.stdout.splitlines():
        index, _, uuid = (part.strip() for part in row.partition(","))
        if (
            not index.isascii()
            or not index.isdecimal()
            or not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid)
        ):
            raise RelayError(f"Unrecognized NVIDIA device: {row}")
        if uuid not in minors:
            raise RelayError(f"No device minor in {NVIDIA_GPU_INFO} for nvidia-smi row: {row}")
        devices[index] = (uuid, minors[uuid])
    return devices


def assigned_devices(
    inventory: dict[str, tuple[str, int]], selection: str
) -> tuple[tuple[str, int], ...]:
    names = inventory | {device[0]: device for device in inventory.values()}
    if not selection:
        return ()
    try:
        devices = tuple(names[name] for name in selection.split(","))
    except KeyError as error:
        raise RelayError(
            f"GPU selection {selection!r} names {error}, which is absent from "
            f"the nvidia-smi inventory {inventory}"
        ) from error
    if len({minor for _, minor in devices}) != len(devices):
        raise RelayError(f"GPU selection {selection!r} contains duplicate devices: {devices}")
    return devices


def script_digest(path: Path) -> str:
    fd = root_fd(path.parent)
    try:
        with os.fdopen(regular_fd(fd, path.name, single_link=False), "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    finally:
        os.close(fd)


def run_job(spec: dict, *, local_selection: str | None = None) -> int:
    inventory = gpu_inventory()
    # Numeric CUDA ordinals index the inventory visible inside this job, not the node.
    selection = (
        os.environ.get("CUDA_VISIBLE_DEVICES", "") if local_selection is None else local_selection
    )
    devices = assigned_devices(inventory, selection)
    if len(devices) != spec["gpus"]:
        raise RelayError(
            f"Expected {spec['gpus']} assigned GPUs, found {len(devices)}; "
            f"selection={selection!r}; nvidia-smi inventory={inventory}"
        )
    workspace = Path(spec["workspace"])
    script = Path(spec["command"][1]).relative_to(Path("/work") / workspace.name)
    try:
        digest = script_digest(workspace / script)
    except (OSError, RelayError) as error:
        raise RelayError(f"entry script changed after submission: cannot read {script}") from error
    if digest != spec["script_sha256"]:
        raise RelayError(f"entry script changed after submission: {script}")
    library = spec.get("driver_library_dir")
    allocated_cpus = os.environ.get("SLURM_CPUS_PER_TASK") if local_selection is None else None
    command = restricted_sandbox_command(
        workspace=workspace,
        runtime_env=Path(spec["runtime_env"]),
        command=tuple(spec["command"]),
        mounts=tuple(RestrictedMount(Path(m[0]), m[1]) for m in spec["mounts"]),
        writable_workspace=True,
        shared_workspace=workspace.parent,
        cpus=int(allocated_cpus) if allocated_cpus is not None else spec["cpus"],
        gpus=devices,
        driver_library_dir=Path(library) if library else None,
        # The local backend already created a session and waits for its process group.
        new_session=local_selection is None,
    )
    # Start bwrap with a clean environment: never forward scheduler or host variables.
    return subprocess.run(
        command,
        env={"PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        timeout=spec["minutes"] * 60 if local_selection is not None else None,
    ).returncode


def main() -> int:
    spec_path = Path(sys.argv[1])
    local = sys.argv[2] if len(sys.argv) == 3 else None
    state, code = "failed", 1
    try:
        code = run_job(json.loads(spec_path.read_text()), local_selection=local)
        state = "succeeded" if code == 0 else "failed"
    except subprocess.TimeoutExpired:
        state, code = "timed_out", 124
        print("GPU job reached its time limit", file=sys.stderr)
    except (OSError, ValueError, RelayError, subprocess.SubprocessError) as error:
        print(f"GPU job could not run: {error}", file=sys.stderr)
    if local is not None:
        target = spec_path.with_name("local-result.json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"state": state, "exit_code": code, "ended": time.time()}))
        temporary.replace(target)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
