"""Host-side HTTP relay to one model endpoint, using the role's model Unix socket."""

from __future__ import annotations

import http.client
import socketserver
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .agentbox import MODEL_PORT
from .common import load_json, utc_now, write_json
from .host_timeouts import NETWORK_CONNECT_SECONDS
from .netproxy import record_network

CHUNK_SIZE = 64 * 1024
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


class _Handler(BaseHTTPRequestHandler):
    server: ModelRelay
    protocol_version = "HTTP/1.1"
    timeout = NETWORK_CONNECT_SECONDS

    def log_message(self, format: str, *args) -> None:
        # BaseHTTPRequestHandler would log the request target and parsing errors.
        pass

    def _reply(self, status: int) -> None:
        self.send_response_only(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _forward(self) -> None:
        started = time.monotonic()
        self.close_connection = True
        relay = self.server
        entry = {
            "utc": utc_now(),
            "transport": "model_relay",
            "host": relay.host,
            "port": 443,
            "url": f"https://{relay.host}:443",
            "status": "blocked",
            "bytes_up": 0,
            "bytes_down": 0,
        }
        responded = False
        upstream = None
        try:
            if self.headers.get("Upgrade", "").lower() == "websocket":
                entry.update(method=self.command, http_status=426)
                self._reply(426)
                return
            if self.command != "POST" or self.path != relay.path:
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
            entry["status"] = "error"
            remaining = int(lengths[0])
            headers_to_drop = _hop_headers(self.headers.get("Connection", "")) | {
                "authorization",
                "host",
                "content-length",
                "expect",
            }
            upstream = relay.connect()
            upstream.putrequest("POST", relay.path, skip_accept_encoding=True)
            for name, value in self.headers.items():
                if name.lower() not in headers_to_drop:
                    upstream.putheader(name, value)
            upstream.putheader("Authorization", "Bearer " + relay.credential())
            upstream.putheader("Content-Length", str(remaining))
            upstream.connect()
            # Limit TCP/TLS setup, then let Pi and the role deadline bound the stream.
            assert upstream.sock is not None
            upstream.sock.settimeout(None)
            upstream.endheaders()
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
                self.end_headers()
                if has_body:
                    while chunk := response.read1(CHUNK_SIZE):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        entry["bytes_down"] += len(chunk)
                    if response.length:
                        raise ConnectionError
                    self.wfile.write(b"0\r\n\r\n")
            entry["status"] = "ok"
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            if not responded:
                entry["http_status"] = 502
                self._reply(502)
        finally:
            if upstream is not None:
                upstream.close()
            entry["seconds"] = round(time.monotonic() - started, 3)
            record_network(relay.log_path, entry)

    do_GET = do_POST = _forward


class ModelRelay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        socket_path: Path,
        log_path: Path,
        host: str,
        path: str,
        credential: Callable[[], str],
    ):
        log_path.touch(exist_ok=True)
        self.log_path = log_path
        self.host = host
        self.path = path
        self.credential = credential
        super().__init__(str(socket_path), _Handler)
        socket_path.chmod(0o600)

    def connect(self) -> http.client.HTTPConnection:
        return http.client.HTTPSConnection(self.host, timeout=NETWORK_CONNECT_SECONDS)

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
