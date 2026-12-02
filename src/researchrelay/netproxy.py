"""Host-side logged proxy for sandboxed tools. Public hosts only; every connection recorded.

The sandbox has no route of its own. Tools use this proxy on a Unix socket.
HTTPS is logged by host and port, plain HTTP by URL without user info or query.
"""

from __future__ import annotations

import ipaddress
import json
import selectors
import socket
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from .common import utc_now
from .host_timeouts import NETWORK_CONNECT_SECONDS

HEADER_LIMIT = 64 * 1024
CONNECT_TIMEOUT = NETWORK_CONNECT_SECONDS
HOP_HEADERS = {b"connection", b"keep-alive", b"proxy-connection", b"proxy-authorization"}
_LOG_LOCK = threading.Lock()


def record_network(log_path: Path, entry: dict) -> None:
    """Append a network record; model relays share the role's proxy log."""
    with _LOG_LOCK, log_path.open("a") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


class Blocked(Exception):
    pass


def public_address(host: str, port: int) -> tuple:
    """Resolve on the host; refuse loopback, private, link-local and other non-global targets."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise Blocked(f"resolve failed: {error}") from None
    if not infos:
        raise Blocked("no address")
    for family, _, _, _, address in infos:
        if not ipaddress.ip_address(str(address[0]).split("%")[0]).is_global:
            raise Blocked(f"non-public address {address[0]}")
    family, _, _, _, address = infos[0]
    return family, address


def split_authority(authority: str, default_port: int) -> tuple[str, int]:
    parts = urlsplit("//" + authority)
    if not parts.hostname:
        raise Blocked("missing host")
    return parts.hostname, parts.port or default_port


def relay(client: socket.socket, upstream: socket.socket) -> tuple[int, int]:
    counts = {client: 0, upstream: 0}
    peers = {client: upstream, upstream: client}
    open_ends = {client, upstream}
    with selectors.DefaultSelector() as selector:
        for end in open_ends:
            selector.register(end, selectors.EVENT_READ)
        while open_ends:
            for key, _ in selector.select():
                end = key.fileobj
                assert isinstance(end, socket.socket)
                try:
                    chunk = end.recv(65536)
                    if chunk:
                        peers[end].sendall(chunk)
                except OSError:
                    return counts[client], counts[upstream]
                if chunk:
                    counts[end] += len(chunk)
                    continue
                selector.unregister(end)
                open_ends.discard(end)
                try:
                    peers[end].shutdown(socket.SHUT_WR)
                except OSError:
                    pass
    return counts[client], counts[upstream]


class Handler(socketserver.BaseRequestHandler):
    server: LoggedProxy

    def handle(self) -> None:
        client: socket.socket = self.request
        started = time.monotonic()
        entry: dict = {"utc": utc_now(), "status": "error"}
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = client.recv(65536)
                if not chunk or len(data) > HEADER_LIMIT:
                    raise Blocked("incomplete or oversized request header")
                data += chunk
            head, rest = data.split(b"\r\n\r\n", 1)
            line, *headers = head.split(b"\r\n")
            method, target, version = line.decode("latin-1").split(" ", 2)
            entry["method"] = method
            if method == "CONNECT":
                host, port = split_authority(target, 443)
                entry.update(host=host, port=port, url=f"https://{host}:{port}")
                request = None
            else:
                parts = urlsplit(target)
                if parts.scheme != "http" or not parts.hostname:
                    raise Blocked("only CONNECT and absolute http:// requests are supported")
                host, port = parts.hostname, parts.port or 80
                authority = f"[{host}]" if ":" in host else host
                path = parts.path or "/"
                entry.update(host=host, port=port, url=f"http://{authority}:{port}{path}")
                if parts.query:
                    path += f"?{parts.query}"
                kept = [
                    h for h in headers
                    if h.split(b":", 1)[0].strip().lower() not in HOP_HEADERS | {b"host"}
                ]
                upstream_host = authority if port == 80 else f"{authority}:{port}"
                request = b"\r\n".join(
                    [
                        f"{method} {path} {version}".encode("latin-1"),
                        f"Host: {upstream_host}".encode("latin-1"),
                        *kept,
                        b"Connection: close",
                    ]
                )
                request += b"\r\n\r\n" + rest
            if not host_allowed(host, self.server.allowlist):
                raise Blocked("host not in this run's network allowlist")
            family, address = public_address(host, port)
            entry["address"] = address[0]
            upstream = socket.socket(family, socket.SOCK_STREAM)
            upstream.settimeout(CONNECT_TIMEOUT)
            with upstream:
                upstream.connect(address)
                upstream.settimeout(None)
                if request is None:
                    client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    if rest:
                        upstream.sendall(rest)
                else:
                    upstream.sendall(request)
                up, down = relay(client, upstream)
            entry.update(status="ok", bytes_up=up, bytes_down=down)
        except Blocked as error:
            entry.update(status="blocked", reason=str(error))
            body = f"Blocked by sandbox proxy: {error}\n".encode()
            try:
                client.sendall(
                    b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
            except OSError:
                pass
        except (OSError, ValueError) as error:
            entry["reason"] = f"{type(error).__name__}: {error}"
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
            record_network(self.server.log_path, entry)


def host_allowed(host: str, allowlist: list[str] | None) -> bool:
    if allowlist is None:
        return True
    host = host.lower().rstrip(".")
    return any(
        host.endswith(entry.lower()) if entry.startswith(".") else host == entry.lower()
        for entry in allowlist
    )


class LoggedProxy(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, socket_path: Path, log_path: Path, allowlist: list[str] | None = None):
        self.allowlist = allowlist
        self.log_path = log_path
        super().__init__(str(socket_path), Handler)
        socket_path.chmod(0o600)

    def __enter__(self) -> LoggedProxy:
        self.log_path.touch(exist_ok=True)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()
