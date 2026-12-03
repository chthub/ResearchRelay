"""Linux bwrap sandbox for harness roles and evaluators.

Each sandbox sees read-only system/runtime mounts, host-selected read-only materials, its own
writable workspace, the allocated CPUs, and egress only through host-side sockets: a logging
internet proxy and the model endpoint.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

from .common import RelayError

SYSTEM_MOUNTS = ("/usr", "/lib", "/lib64")
TLS_MOUNTS = ("/etc/pki", "/etc/ssl", "/etc/crypto-policies")
PROXY_URL = "http://127.0.0.1:3128"
MODEL_PORT = 18080
PI_CLI = "/opt/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"


@dataclass(frozen=True)
class RestrictedMount:
    """Host-selected read-only input."""

    source: Path
    target: str


def validate_role_mount_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name == "host":
        raise RelayError(f"Input/material names must be single path components: {name!r}")


def validate_sandbox_argv(command: tuple[str, ...]) -> None:
    if not command or not command[0].startswith("/") or any("\0" in arg for arg in command):
        raise RelayError("A fixed absolute sandbox command is required")


def restricted_sandbox_command(
    *,
    workspace: Path,
    runtime_env: Path,
    command: tuple[str, ...],
    mounts: tuple[RestrictedMount, ...] = (),
    pi_home: Path | None = None,
    node: Path | None = None,
    node_modules: Path | None = None,
    writable_workspace: bool = False,
    cpus: int = 1,
    info_fd: int | None = None,
    block_fd: int | None = None,
    model_socket: Path | None = None,
    proxy_socket: Path | None = None,
    lock_pi_config: bool = False,
    extra_ro: tuple[tuple[Path, str], ...] = (),
    shared_workspace: Path | None = None,
    pi_session_dir: Path | None = None,
    gpus: tuple[tuple[str, int], ...] = (),
    driver_library_dir: Path | None = None,
    new_session: bool = True,
) -> list[str]:
    """Network-isolated sandbox with host-selected mounts and argv.

    CPU roles use bwrap info/block fds to pin the PID namespace before executing.
    GPU jobs are supervised by their backend and never receive Pi or network sockets.
    """
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RelayError("Missing sandbox prerequisite: bwrap")
    taskset = shutil.which("taskset")
    if not taskset:
        raise RelayError("Missing sandbox prerequisite: taskset")
    if type(cpus) is not int or not 1 <= cpus <= len(os.sched_getaffinity(0)):
        raise RelayError("CPU request exceeds the current allocation")
    validate_sandbox_argv(command)
    if not (gpus and info_fd is None and block_fd is None) and (
        info_fd is None or block_fd is None or min(info_fd, block_fd) < 3 or info_fd == block_fd
    ):
        raise RelayError("Host bootstrap descriptors are invalid")
    if gpus and any((pi_home, model_socket, proxy_socket)):
        raise RelayError("GPU jobs cannot receive Pi profiles or network sockets")
    work = workspace.absolute()
    if not work.exists():
        raise RelayError(f"Missing sandbox workspace: {work}")
    resolved_work = work.resolve()
    runtime = runtime_env.resolve(strict=True)  # Host-selected shared env symlink is intentional.
    base = (runtime / "bin/python").resolve(strict=True).parent.parent
    affinity = ",".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0))[:cpus])
    args = [
        taskset,
        "--cpu-list",
        affinity,
        bwrap,
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        *(["--new-session"] if new_session else []),
        "--cap-drop",
        "ALL",
        "--hostname",
        "relay-role",
    ]
    for source in SYSTEM_MOUNTS:
        if Path(source).exists():
            args += ["--ro-bind", source, source]
    args += [
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/sbin",
        "/sbin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ]
    if gpus:
        devices = [f"/dev/nvidia{minor}" for _, minor in gpus]
        devices += ["/dev/nvidiactl", "/dev/nvidia-uvm"]
        if Path("/dev/nvidia-uvm-tools").exists():
            devices.append("/dev/nvidia-uvm-tools")
        for device in devices:
            if not stat.S_ISCHR(Path(device).stat().st_mode):
                raise RelayError(f"GPU device is not a character device: {device}")
            args += ["--dev-bind", device, device]
        # CUDA initialization reads /sys: without it cuInit returns 304 (NVIDIA driver 580).
        args += ["--ro-bind", "/sys", "/sys"]
        if driver_library_dir is not None:
            args += ["--ro-bind", str(driver_library_dir), "/opt/relay-gpu/lib"]
    args += [
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
        "--dir",
        "/home/agent",
        "--ro-bind",
        str(base),
        str(base),
        # Venv console scripts have absolute shebangs pointing into the host venv.
        "--ro-bind",
        str(runtime),
        str(runtime),
        "--ro-bind",
        str(runtime),
        "/opt/venv",
    ]
    if node is not None:
        node_root = node.resolve(strict=True).parent.parent
        args += ["--ro-bind", str(node_root), "/opt/node"]
    if node_modules is not None:
        args += ["--ro-bind", str(node_modules.resolve(strict=True)), "/opt/pi/node_modules"]
    targets = []
    for mount in mounts:
        target = mount.target
        prefixes = ("/materials/", "/inputs/", "/shared/")
        allowed = target == "/evidence" or target.startswith(prefixes)
        if not allowed or any(p in {"", ".", ".."} for p in target[1:].split("/")):
            raise RelayError(
                "Readonly material target must be /evidence or below /materials, /inputs or /shared"
            )
        if any(
            target == previous
            or target.startswith(previous + "/")
            or previous.startswith(target + "/")
            for previous in targets
        ):
            raise RelayError("Overlapping material mount targets")
        targets.append(target)
        source = mount.source.resolve()
        if source.is_relative_to(resolved_work) or resolved_work.is_relative_to(source):
            raise RelayError("Readonly inputs must not alias the writable workspace")
        if not source.exists():
            raise RelayError(f"Missing sandbox mount source for {target}: {mount.source}")
        args += ["--ro-bind", str(source), target]
    # Host-chosen Pi extensions, skills, language servers and task file.
    for host_path, inside in extra_ro:
        args += ["--ro-bind", str(host_path), inside]
    work_target = "/work"
    if shared_workspace is not None:
        shared = shared_workspace.absolute()
        if work.parent != shared:
            raise RelayError("Shared role workspace must be a direct child of the shared root")
        args += ["--ro-bind", str(shared), "/work"]
        work_target += "/" + work.name
    args += ["--bind" if writable_workspace else "--ro-bind", str(work), work_target]
    if pi_home is not None:
        home = pi_home.resolve()
        if not home.exists():
            raise RelayError(f"Missing Pi profile: {pi_home}")
        if home.is_relative_to(resolved_work) or resolved_work.is_relative_to(home):
            raise RelayError("Pi profile must be separate from workspace")
        args += ["--bind", str(home), "/pi"]
        if pi_session_dir is not None:
            if not pi_session_dir.exists():
                raise RelayError(f"Missing Pi session directory: {pi_session_dir}")
            args += ["--bind", str(pi_session_dir.absolute()), "/pi/shared-sessions"]
        if lock_pi_config:
            names = ["models.json", "settings.json", "auth.json"]
            if (home / "web-search.json").is_file():
                names.append("web-search.json")
            for name in names:
                path = home / name
                if not path.exists():
                    raise RelayError(f"Missing Pi config: {path}")
                args += ["--ro-bind", str(path), "/pi/" + name]
    if lock_pi_config and pi_home is None:
        raise RelayError("Locked Pi config requires an isolated profile")
    for source, target in (
        (model_socket, "/run/relay-model.sock"),
        (proxy_socket, "/run/relay-proxy.sock"),
    ):
        if source is not None:
            if not source.is_socket():
                raise RelayError(f"Provider endpoint is not a socket: {source}")
            args += ["--ro-bind", str(source.absolute()), target]
    if proxy_socket is not None:
        for source in TLS_MOUNTS:
            if Path(source).exists():
                args += ["--ro-bind", source, source]
    environment = {
        "PATH": "/opt/venv/bin:/opt/node/bin:/usr/bin:/bin:/opt/relay/bin",
        "HOME": (
            "/pi/home"
            if pi_home is not None and not writable_workspace
            else work_target + "/home"
            if pi_home is not None or gpus
            else "/home/agent"
        ),
        # The sandbox has no passwd entry; PyTorch's compile cache calls getpass.getuser().
        "USER": "agent",
        "LOGNAME": "agent",
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "TMPDIR": "/tmp",
        "CUDA_VISIBLE_DEVICES": ",".join(uuid for uuid, _ in gpus),
        "PI_CODING_AGENT_DIR": "/pi",
        "PI_SKIP_VERSION_CHECK": "1",
    }
    if gpus:
        environment["PYTHONUNBUFFERED"] = "1"
        if driver_library_dir is not None:
            environment["LD_LIBRARY_PATH"] = "/opt/relay-gpu/lib"
    if proxy_socket is not None:
        # Node's built-in fetch (Pi extensions) honours the proxy variables only when asked.
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            environment[key] = PROXY_URL
        environment["NODE_USE_ENV_PROXY"] = "1"
        environment["no_proxy"] = environment["NO_PROXY"] = "127.0.0.1,localhost"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = str(cpus)
    for name, value in environment.items():
        args += ["--setenv", name, value]
    args += [
        "--chdir",
        work_target,
        "--remount-ro",
        "/",
    ]
    if info_fd is not None and block_fd is not None:
        args += ["--info-fd", str(info_fd), "--block-fd", str(block_fd)]
    return [*args, "--", *command]
