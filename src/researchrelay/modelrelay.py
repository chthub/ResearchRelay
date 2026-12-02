"""Host-side HTTP relay to one model endpoint, using the role's model Unix socket."""

from __future__ import annotations

import http.client
import json
import socket
import socketserver
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .agentbox import MODEL_PORT
from .common import load_json, utc_now, write_json
from .host_timeouts import NETWORK_CONNECT_SECONDS
from .netproxy import record_network

if TYPE_CHECKING:
    from .providers.claude_spend import ClaudeSpend, ResponseUsage

CHUNK_SIZE = 64 * 1024
USAGE_DRAIN_SECONDS = 5
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-connection",
    "proxy-authorization",
    "proxy-authenticate",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def route_model(
    run: Path,
    provider: str,
    base_path: str = "",
    *,
    api_key: str | None = None,
) -> None:
    """Rewrite only the role's copy of the snapshot, before Pi starts."""
    path = run / "pi-home/models.json"
    models = load_json(path)
    descriptor = models.setdefault("providers", {}).setdefault(provider, {})
    base_url = f"http://127.0.0.1:{MODEL_PORT}{base_path}"
    descriptor["baseUrl"] = base_url
    for model in descriptor.get("models", []):
        model["baseUrl"] = base_url
    if api_key is not None:
        descriptor["apiKey"] = api_key
    write_json(path, models, exclusive=False)


def _hop_headers(connection: str) -> set[str]:
    return HOP_HEADERS | {name.strip().lower() for name in connection.split(",")}


def _drain_usage(
    response: http.client.HTTPResponse, peer: socket.socket, usage: ResponseUsage,
) -> None:
    deadline = time.monotonic() + USAGE_DRAIN_SECONDS
    while usage.stream and not usage.stopped and usage.reason is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        peer.settimeout(remaining)
        chunk = response.read1(CHUNK_SIZE)
        if not chunk:
            break
        usage.feed(chunk)


class _Handler(BaseHTTPRequestHandler):
    server: ModelRelay
    protocol_version = "HTTP/1.1"
    timeout = NETWORK_CONNECT_SECONDS

    def handle(self) -> None:
        self.server.track(self.connection)
        try:
            super().handle()
        finally:
            self.server.untrack(self.connection)

    def log_message(self, format: str, *args) -> None:
        # BaseHTTPRequestHandler would log the request target and parsing errors.
        pass

    def _reply(self, status: int, error: str | None = None) -> None:
        self.send_response_only(status)
        self.send_header("Connection", "close")
        body = b""
        if error is not None:
            body = json.dumps({"type": "error", "error": {"message": error}}).encode()
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _forward(self) -> None:
        started = time.monotonic()
        self.close_connection = True
        relay = self.server
        entry = {
            "utc": utc_now(),
            "transport": "model_relay",
            "host": relay.host,
            "port": relay.port,
            "url": f"{relay.scheme}://{relay.host}:{relay.port}",
            "status": "blocked",
            "bytes_up": 0,
            "bytes_down": 0,
        }
        responded = False
        upstream = peer = None
        spend = relay.spend
        usage = None
        try:
            if self.headers.get("Upgrade", "").lower() == "websocket":
                entry.update(method=self.command, http_status=426)
                self._reply(426)
                return
            if self.command != "POST" or self.path not in relay.paths:
                entry["http_status"] = 404
                self._reply(404)
                return
            entry["method"] = "POST"
            lengths = self.headers.get_all("Content-Length", [])
            if (
                len(lengths) != 1
                or not lengths[0].isascii()
                or not lengths[0].isdecimal()
                or self.headers.get("Transfer-Encoding") is not None
            ):
                entry["http_status"] = 400
                self._reply(400)
                return
            remaining = int(lengths[0])
            body = None
            if spend is not None:
                if remaining > spend.max_request_bytes:
                    entry["http_status"] = 413
                    self._reply(413)
                    return
                # A capped relay can only price its configured model from the runtime snapshot.
                body = self.rfile.read(remaining)
                if len(body) != remaining or not spend.matches_model(body):
                    entry["http_status"] = 400
                    self._reply(400, "A capped Anthropic request must match the role model.")
                    return
                try:
                    reached = spend.reached()
                except OSError:
                    entry.update(http_status=503, reason="spend_ledger_unavailable")
                    self._reply(503, "The local Anthropic spend ledger is unavailable.")
                    return
                if reached:
                    entry.update(http_status=403, reason="spend_cap_reached")
                    self._reply(403, "The local spend cap of this Anthropic key has been reached.")
                    return
            entry["status"] = "error"
            headers_to_drop = _hop_headers(self.headers.get("Connection", "")) | {
                "authorization",
                "x-api-key",
                "host",
                "content-length",
                "expect",
            }
            upstream = relay.connect()
            upstream.putrequest("POST", self.path, skip_accept_encoding=True)
            if spend is not None:
                headers_to_drop.add("accept-encoding")
                upstream.putheader("Accept-Encoding", "identity")
            for name, value in self.headers.items():
                if name.lower() not in headers_to_drop:
                    upstream.putheader(name, value)
            credential = relay.credential()
            if relay.credential_header == "Authorization":
                credential = "Bearer " + credential
            upstream.putheader(relay.credential_header, credential)
            upstream.putheader("Content-Length", str(remaining))
            upstream.connect()
            # Keep the socket even if getresponse() hands ownership to HTTPResponse.
            peer = upstream.sock
            assert peer is not None
            relay.track(peer)
            # Limit TCP/TLS setup; relay shutdown bounds the stream's lifetime.
            peer.settimeout(None)
            if spend is not None:
                usage = spend.observe()
            upstream.endheaders()
            if body is not None:
                upstream.send(body)
                entry["bytes_up"] = len(body)
            else:
                while remaining:
                    chunk = self.rfile.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ConnectionError
                    upstream.send(chunk)
                    remaining -= len(chunk)
                    entry["bytes_up"] += len(chunk)

            # Keep the sandbox request-read timeout out of the response path.
            self.connection.settimeout(None)
            with upstream.getresponse() as response:
                responded = True
                entry["http_status"] = response.status
                if usage is not None:
                    usage.start(
                        response.status, response.getheader("Content-Type", ""),
                        response.getheader("Content-Encoding", ""),
                    )
                # Use standard reason phrases. HTTPException and upstream status text may
                # contain raw headers; never print either or pass them to the role.
                self.send_response_only(response.status)
                self.send_header("Connection", "close")
                excluded = _hop_headers(response.getheader("Connection", "")) | {"content-length"}
                for name, value in response.getheaders():
                    if name.lower() not in excluded:
                        self.send_header(name, value)
                has_body = response.status not in {204, 304}
                if has_body:
                    self.send_header("Transfer-Encoding", "chunked")
                connected = True
                try:
                    self.end_headers()
                except OSError:
                    connected = False
                if has_body and connected:
                    while chunk := response.read1(CHUNK_SIZE):
                        if usage is not None:
                            usage.feed(chunk)
                        try:
                            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        except OSError:
                            connected = False
                            break
                        entry["bytes_down"] += len(chunk)
                    if connected and response.length:
                        raise ConnectionError
                if not connected:
                    if usage is not None:
                        _drain_usage(response, peer, usage)
                    return  # The finally block prices any terminal usage collected.
                if usage is not None:
                    if not usage.finish(complete=True):
                        entry["spend_error"] = "ledger_write_failed"
                    usage = None
                if has_body:
                    self.wfile.write(b"0\r\n\r\n")
            entry["status"] = "ok"
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            if not responded:
                entry["http_status"] = 502
                self._reply(502)
        finally:
            if upstream is not None:
                upstream.close()
            if peer is not None:
                relay.untrack(peer)
            if usage is not None and not usage.finish(complete=False):
                entry["spend_error"] = "ledger_write_failed"
            entry["seconds"] = round(time.monotonic() - started, 3)
            record_network(relay.log_path, entry)

    do_GET = do_POST = _forward


class ModelRelay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    def __init__(
        self,
        socket_path: Path,
        log_path: Path,
        host: str,
        path: str | tuple[str, ...],
        credential: Callable[[], str],
        *,
        credential_header: Literal["Authorization", "x-api-key"] = "Authorization",
        spend: ClaudeSpend | None = None,
        http_port: int | None = None,
    ):
        log_path.touch(exist_ok=True)
        self.log_path = log_path
        self.host = host
        self.port = 443 if http_port is None else http_port
        self.scheme = "https" if http_port is None else "http"
        self.paths = (path,) if isinstance(path, str) else path
        self.credential = credential
        self.credential_header = credential_header
        self.spend = spend
        self._peers: set[socket.socket] = set()
        self._peer_lock = threading.Lock()
        self._closing = False
        super().__init__(str(socket_path), _Handler)
        socket_path.chmod(0o600)

    def connect(self) -> http.client.HTTPConnection:
        if self.scheme == "http":
            return http.client.HTTPConnection(self.host, self.port, timeout=NETWORK_CONNECT_SECONDS)
        return http.client.HTTPSConnection(self.host, timeout=NETWORK_CONNECT_SECONDS)

    def track(self, peer: socket.socket) -> None:
        with self._peer_lock:
            if self._closing:
                raise ConnectionAbortedError
            self._peers.add(peer)

    def untrack(self, peer: socket.socket) -> None:
        with self._peer_lock:
            self._peers.discard(peer)

    def server_close(self) -> None:
        with self._peer_lock:
            self._closing = True
            for peer in self._peers:
                try:
                    # Interrupt the underlying socket without mutating TLS state.
                    socket.socket.shutdown(peer, socket.SHUT_RDWR)
                except OSError:
                    pass
        super().server_close()  # joins the request threads

    def handle_error(self, request, client_address) -> None:
        # Never print exceptions from a request thread that handles real credentials.
        pass

    def __enter__(self) -> ModelRelay:
        threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()
