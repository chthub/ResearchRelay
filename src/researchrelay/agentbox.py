"""Linux bwrap sandbox for harness roles and evaluators.

Each sandbox sees read-only system/runtime mounts, host-selected read-only materials, its own
writable workspace, the allocated CPUs, and egress only through host-side sockets: a logging
internet proxy and the model endpoint.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import socketserver
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

from .common import RelayError
from .host_timeouts import NETWORK_CONNECT_SECONDS

SYSTEM_MOUNTS = ("/usr", "/lib", "/lib64")
TLS_MOUNTS = ("/etc/pki", "/etc/ssl", "/etc/crypto-policies")
PROXY_URL = "http://127.0.0.1:3128"
MODEL_PORT = 18080
PI_CLI = "/opt/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class _Relay(socketserver.BaseRequestHandler):
    server: TcpRelay

    def handle(self) -> None:
        with socket.create_connection(
            self.server.target, timeout=NETWORK_CONNECT_SECONDS
        ) as upstream:
            upstream.settimeout(None)
            back = threading.Thread(target=_pipe, args=(upstream, self.request), daemon=True)
            back.start()
            _pipe(self.request, upstream)
            back.join()


def _pipe(source: socket.socket, sink: socket.socket) -> None:
    try:
        while chunk := source.recv(65536):
            sink.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class TcpRelay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Unix socket to one fixed host TCP endpoint (the model gateway); nothing else."""

    daemon_threads = True

    def __init__(self, socket_path: Path, target: tuple[str, int]):
        self.target = target
        super().__init__(str(socket_path), _Relay)
        socket_path.chmod(0o600)

    def __enter__(self) -> TcpRelay:
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()


def root_fd(path: Path) -> int:
    """Walk every absolute component without following symlinks."""
    absolute = path.absolute()
    fd = os.open("/", DIRECTORY)
    try:
        for part in absolute.parts[1:]:
            if part in {".", ".."}:
                raise RelayError("INVALID_PATH: ambiguous root path")
            child = os.open(part, DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _identity(value: os.stat_result) -> tuple:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def regular_fd(parent: int, name: str, *, single_link: bool = True) -> int:
    """Pin one directory entry with O_PATH, reject special files, then open that regular inode.

    /proc/self/fd dereferences only our already checked fd. This avoids opening a device or
    blocking on a FIFO before type inspection.
    """
    if not name or "/" in name or "\0" in name or name in {".", ".."}:
        raise RelayError("INVALID_PATH: a single safe path component is required")
    pinned = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
    try:
        before = os.fstat(pinned)
        if not stat.S_ISREG(before.st_mode) or (single_link and before.st_nlink != 1):
            raise RelayError("UNSAFE_FILE: only single-link regular files are allowed")
        reader = os.open(f"/proc/self/fd/{pinned}", os.O_RDONLY | os.O_CLOEXEC)
        if _identity(os.fstat(reader)) != _identity(before):
            os.close(reader)
            raise RelayError("SOURCE_CHANGED: file identity changed during open")
        return reader
    finally:
        os.close(pinned)


@dataclass(frozen=True)
class RestrictedMount:
    """Host-selected readonly input; data_role is checked by executor adapters."""

    source: Path
    target: str
    data_role: str = "material"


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
    work_fd = root_fd(workspace)
    os.close(work_fd)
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
    work = workspace.absolute()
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
        source = mount.source.absolute()
        if source.is_relative_to(work) or work.is_relative_to(source):
            raise RelayError("Readonly inputs must not alias the writable workspace")
        if source.is_dir() and not source.is_symlink():
            fd = root_fd(source)
        else:
            parent = root_fd(source.parent)
            try:
                fd = regular_fd(parent, source.name, single_link=False)
            finally:
                os.close(parent)
        os.close(fd)
        args += ["--ro-bind", str(source), target]
    # Host-chosen Pi extensions, skills, language servers and task file.
    for host_path, inside in extra_ro:
        args += ["--ro-bind", str(host_path), inside]
    work_target = "/work"
    if shared_workspace is not None:
        shared = shared_workspace.absolute()
        if work.parent != shared:
            raise RelayError("Shared role workspace must be a direct child of the shared root")
        fd = root_fd(shared)
        os.close(fd)
        args += ["--ro-bind", str(shared), "/work"]
        work_target += "/" + work.name
    args += ["--bind" if writable_workspace else "--ro-bind", str(work), work_target]
    if pi_home is not None:
        fd = root_fd(pi_home)
        os.close(fd)
        home = pi_home.absolute()
        if home.is_relative_to(work) or work.is_relative_to(home):
            raise RelayError("Pi profile must be separate from workspace")
        args += ["--bind", str(home), "/pi"]
        if pi_session_dir is not None:
            fd = root_fd(pi_session_dir)
            os.close(fd)
            args += ["--bind", str(pi_session_dir.absolute()), "/pi/shared-sessions"]
        if lock_pi_config:
            names = ["models.json", "settings.json", "auth.json"]
            if (home / "web-search.json").is_file():
                names.append("web-search.json")
            for name in names:
                parent = root_fd(home)
                try:
                    fd = regular_fd(parent, name)
                    os.close(fd)
                finally:
                    os.close(parent)
                args += ["--ro-bind", str(home / name), "/pi/" + name]
    if lock_pi_config and pi_home is None:
        raise RelayError("Locked Pi config requires an isolated profile")
    for source, target in (
        (model_socket, "/run/relay-model.sock"),
        (proxy_socket, "/run/relay-proxy.sock"),
    ):
        if source is not None:
            parent = root_fd(source.parent)
            try:
                status = os.stat(source.name, dir_fd=parent, follow_symlinks=False)
                if not stat.S_ISSOCK(status.st_mode):
                    raise RelayError("Provider endpoint must be an exact socket inode")
            finally:
                os.close(parent)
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
