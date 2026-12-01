import http.client
import json
import socket
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

from researchrelay import modelrelay
from researchrelay.common import write_json
from researchrelay.modelrelay import ModelRelay
from researchrelay.providers import codex
from researchrelay.runtime.providers import provider_runtime


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: Path):
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def test_codex_relay_streams_to_fixed_endpoint_with_current_host_credential(tmp_path, monkeypatch):
    received = []
    finish = Event()
    first, last = b"data: first\n\n", b"data: last\n\n"
    body = b"\x28\xb5\x2f\xfd\x00\xff\r\n"  # Opaque bytes, including the zstd magic.

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(
                (
                    self.path,
                    self.headers.get_all("Authorization"),
                    self.headers["Content-Encoding"],
                    self.headers["Host"],
                    self.rfile.read(int(self.headers["Content-Length"])),
                )
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(first + last)))
            self.end_headers()
            self.wfile.write(first)
            if finish.wait(5):
                self.wfile.write(last)

        def log_message(self, format, *args):
            pass

    auth = tmp_path / "fake-auth.json"
    secrets = ["synthetic-first-access", "synthetic-refreshed-access"]

    def save(access):
        write_json(
            auth,
            {
                codex.NAME: {
                    "type": "oauth",
                    "access": access,
                    "refresh": "synthetic-host-refresh",
                    "accountId": "fake-account",
                    "expires": int((time.time() + 86400) * 1000),
                }
            },
            exclusive=False,
        )

    run = tmp_path / "role"
    write_json(run / "pi-home/models.json", {})
    (run / "logs").mkdir()
    save(secrets[0])
    log = run / "logs/network.jsonl"
    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:

            def connect(relay):
                assert relay.host == "chatgpt.com"
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)

            monkeypatch.setattr(ModelRelay, "connect", connect)
            config = {
                "provider": codex.NAME,
                "network": "logged_proxy",
                "run_seconds": 10,
                "auth_file": str(auth),
            }
            with provider_runtime(run, config) as resources:
                assert resources.model_socket is not None
                with closing(UnixHTTPConnection(resources.model_socket)) as client:
                    client.request("GET", codex.RESPONSES_PATH, headers={"Upgrade": "websocket"})
                    assert client.getresponse().status == 426
                    client.request("POST", "/somewhere-else", body=b"")
                    assert client.getresponse().status == 404
                    assert not received
                    for secret in secrets:
                        save(secret)
                        client.request(
                            "POST",
                            codex.RESPONSES_PATH,
                            body,
                            headers={
                                "Authorization": "Bearer fake-placeholder",
                                "Content-Encoding": "zstd",
                                "Host": "not-the-upstream.invalid",
                            },
                        )
                        with client.getresponse() as response:
                            assert response.status == 200
                            assert response.headers["Content-Type"] == "text/event-stream"
                            # The upstream cannot send the second event until the first arrives.
                            assert response.read(len(first)) == first
                            finish.set()
                            assert response.read() == last
                    assert received == [
                        (
                            codex.RESPONSES_PATH,
                            [f"Bearer {secret}"],
                            "zstd",
                            f"127.0.0.1:{upstream.server_port}",
                            body,
                        )
                        for secret in secrets
                    ]
        finally:
            finish.set()
            upstream.shutdown()
            worker.join()

    raw = log.read_text()
    assert all(secret not in raw for secret in [*secrets, "fake-placeholder"])
    records = [json.loads(line) for line in raw.splitlines()]
    assert [row["http_status"] for row in records] == [426, 404, 200, 200]
    for row in records[2:]:
        assert row["host"] == "chatgpt.com" and row["port"] == 443
        assert row["status"] == "ok" and row["transport"] == "model_relay"
        assert row["utc"] and row["seconds"] >= 0
        assert row["bytes_up"] == len(body) and row["bytes_down"] == len(first + last)


def test_relay_keeps_waiting_after_upstream_connect(tmp_path, monkeypatch):
    connect_timeout = 0.2
    first, last = b"data: first\n\n", b"data: last\n\n"

    class SlowUpstream(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(2 * connect_timeout)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(first + last)))
            self.end_headers()
            self.wfile.write(first)
            time.sleep(2 * connect_timeout)
            self.wfile.write(last)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:

            def local_connection(host, *, timeout):
                assert host == "upstream.invalid" and timeout == connect_timeout
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout)

            monkeypatch.setattr(modelrelay, "NETWORK_CONNECT_SECONDS", connect_timeout)
            # Substitute a local TCP endpoint while exercising the relay's connection setup.
            monkeypatch.setattr(modelrelay.http.client, "HTTPSConnection", local_connection)
            socket_path = tmp_path / "model.sock"
            with (
                ModelRelay(
                    socket_path,
                    tmp_path / "network.jsonl",
                    "upstream.invalid",
                    "/model",
                    lambda: "synthetic-credential",
                ),
                closing(UnixHTTPConnection(socket_path)) as client,
            ):
                client.request("POST", "/model", body=b"")
                with client.getresponse() as response:
                    assert response.status == 200
                    assert response.read(len(first)) == first
                    assert response.read() == last
        finally:
            upstream.shutdown()
            worker.join()
