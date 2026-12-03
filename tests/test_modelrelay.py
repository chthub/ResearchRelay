import http.client
import json
import socket
import ssl
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread, current_thread

import pytest

from researchrelay import modelrelay
from researchrelay.common import RelayError, write_json
from researchrelay.modelrelay import ModelRelay
from researchrelay.providers import claude, codex, glm
from researchrelay.runtime.providers import provider_runtime


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: Path):
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


@pytest.mark.integration
def test_relay_failures_log_the_step_and_preserve_pi_retry_classification(tmp_path, monkeypatch):
    marker = "synthetic detail that must stay private"
    cases = [
        ("websocket", 426, None, None, None),
        ("path", 404, None, None, None),
        ("length", 400, "request", ValueError, "could not process the model request"),
        ("denied", 403, None, None, "Request denied"),
        ("allow", 503, "check_allow", OSError, "(503)"),
        ("credential", 403, "credential", RelayError, "has no usable credential"),
        ("connect", 502, "connect", TimeoutError, "temporarily unavailable"),
        ("certificate", 403, "connect", ssl.SSLCertVerificationError, "TLS certificate"),
        ("send", 502, "send_body", BrokenPipeError, "temporarily unavailable"),
        ("response", 502, "await_response", http.client.RemoteDisconnected, "(502)"),
    ]
    log = tmp_path / "network.jsonl"
    replies = []
    for case, status, step, error_type, expected in cases:
        def credential():
            if case == "credential":
                raise RelayError(marker)
            return "test-secret"

        def allow():
            if case == "allow":
                raise OSError(marker)
            return case != "denied"

        class Upstream(http.client.HTTPConnection):
            def connect(self) -> None:
                if case == "connect":
                    raise TimeoutError(marker)
                if case == "certificate":
                    raise ssl.SSLCertVerificationError(marker)
                self.sock = peer

            def send(self, data) -> None:
                if case == "send" and data == b"{}":
                    raise BrokenPipeError(marker)

            def getresponse(self):
                raise http.client.RemoteDisconnected(marker)

        local_socket = tmp_path / "r.sock"
        with closing(socket.socket()) as peer, ModelRelay(
            local_socket, log, "provider.invalid", "/model", credential, allow=allow,
        ):
            monkeypatch.setattr(ModelRelay, "connect", lambda _: Upstream("provider.invalid"))
            with closing(UnixHTTPConnection(local_socket)) as client:
                headers = {"X-Test": marker}
                if case == "websocket":
                    headers["Upgrade"] = "websocket"
                if case == "length":
                    headers["Content-Length"] = marker
                client.request("POST", "/wrong" if case == "path" else "/model", b"{}", headers)
                with client.getresponse() as response:
                    assert response.status == status
                    body = response.read().decode()
                    assert marker not in body and "test-secret" not in body
                    if expected:
                        assert response.headers["Content-Type"] == "application/json"
                        assert expected in json.loads(body)["error"]["message"]
                    else:
                        assert not body
                    replies.append({
                        "status": status, "reason": response.reason, "body": body,
                        "retryable": status in {502, 503},
                    })
        local_socket.unlink()
        raw = log.read_text()
        assert marker not in raw and "test-secret" not in raw
        entry = json.loads(raw.splitlines()[-1])
        assert entry["http_status"] == status
        assert entry.get("failed_step") == step
        assert entry.get("error_class") == (error_type.__name__ if error_type else None)
        if step is not None:
            assert entry["status"] == "error"
        assert entry["bytes_up"] == (2 if case == "response" else 0)
        assert entry["bytes_down"] == 0

    probe = Path(__file__).parent / "fixtures/harness_agents/relay_retry.mjs"
    result = subprocess.run(
        ["node", str(probe)], input=json.dumps(replies), text=True,
        capture_output=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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


def test_glm_relay_injects_gateway_token_over_http(tmp_path, monkeypatch):
    token = "synthetic-glm-gateway-token"
    received = []
    path = "/v1/chat/completions"

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(
                (self.path, self.headers.get_all("Authorization"), self.headers["x-api-key"])
            )
            self.send_response_only(204)
            self.end_headers()

    run = tmp_path / "role"
    write_json(run / "pi-home/models.json", {})
    (run / "logs").mkdir()
    token_file = tmp_path / "gateway-token"
    token_file.write_text(token)
    token_file.chmod(0o600)
    monkeypatch.setenv(glm.TOKEN_FILE_ENV, str(token_file))
    assert glm.TARGET == ("127.0.0.1", 18080)
    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        port = upstream.server_port
        monkeypatch.setattr(glm, "TARGET", ("127.0.0.1", port))
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:
            config = {"provider": glm.NAME, "network": "logged_proxy", "run_seconds": 10}
            with provider_runtime(run, config) as resources:
                assert resources.model_socket is not None
                with closing(UnixHTTPConnection(resources.model_socket)) as client:
                    client.request("POST", path + "?extra", body=b"")
                    with client.getresponse() as response:
                        assert response.status == 404
                    assert not received
                    client.request(
                        "POST", path, body=b"",
                        headers={"Authorization": "Bearer placeholder", "x-api-key": "placeholder"},
                    )
                    with client.getresponse() as response:
                        assert response.status == 204
                        assert token.encode() not in response.read()
        finally:
            upstream.shutdown()
            worker.join()

    assert received == [(path, [f"Bearer {token}"], None)]
    raw = (run / "logs/network.jsonl").read_text()
    assert token not in raw
    blocked, forwarded = [json.loads(line) for line in raw.splitlines()]
    assert blocked["http_status"] == 404
    assert forwarded["http_status"] == 204 and forwarded["transport"] == "model_relay"
    assert forwarded["host"] == "127.0.0.1" and forwarded["port"] == port
    assert forwarded["url"] == f"http://127.0.0.1:{port}"


def test_api_key_relay_replaces_auth_and_accepts_only_exact_targets(tmp_path, monkeypatch):
    received = []
    key = "synthetic-host-api-key"
    paths = ("/messages?beta=true", "/other-allowed")

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((
                self.path,
                self.headers.get_all("x-api-key"),
                self.headers.get_all("authorization"),
                self.headers["anthropic-version"],
                self.headers["anthropic-beta"],
            ))
            self.send_response_only(204)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:
            monkeypatch.setattr(
                ModelRelay, "connect",
                lambda _: http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5),
            )
            socket_path = tmp_path / "model.sock"
            log = tmp_path / "network.jsonl"
            with (
                ModelRelay(
                    socket_path, log, "upstream.invalid", paths,
                    lambda: key, credential_header="x-api-key",
                ),
                closing(UnixHTTPConnection(socket_path)) as client,
            ):
                headers = {
                    "X-API-Key": "fake-placeholder",
                    "Authorization": "Bearer fake-placeholder",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "first-beta,second-beta",
                }
                targets = (*paths, "/messages?beta=false")
                for path, status in zip(targets, (204, 204, 404), strict=True):
                    client.request("POST", path, body=b"", headers=headers)
                    with client.getresponse() as response:
                        assert response.status == status
        finally:
            upstream.shutdown()
            worker.join()

    assert received == [
        (path, [key], None, "2023-06-01", "first-beta,second-beta") for path in paths
    ]
    raw = log.read_text()
    assert key not in raw and "fake-placeholder" not in raw


@pytest.fixture
def claude_relay(tmp_path, monkeypatch):
    key_file = tmp_path / "test-key"
    key_file.write_text("synthetic-spend-test-key\n")
    key_file.chmod(0o600)
    ledger = tmp_path / "test-key.spend.jsonl"
    monkeypatch.setenv(claude.KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(claude.LIMIT_ENV, "1")
    monkeypatch.delenv(claude.FILE_ENV, raising=False)
    received = []

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(self.headers.get_all("Accept-Encoding"))
            self.send_response_only(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    @contextmanager
    def launch(name):
        run = tmp_path / name
        (run / "logs").mkdir(parents=True)
        write_json(run / "pi-home/models.json", {"providers": {claude.NAME: {
            "models": [{"id": claude.MODEL}],
        }}})
        with provider_runtime(run, {"provider": claude.NAME, "network": "off"}) as resources:
            yield resources

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:
            def connect(relay):
                assert relay.host == claude.UPSTREAM_HOST
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)

            monkeypatch.setattr(ModelRelay, "connect", connect)
            yield launch, ledger, received
        finally:
            upstream.shutdown()
            worker.join()


def _claude_request(socket_path: Path):
    with closing(UnixHTTPConnection(socket_path)) as client:
        client.request("POST", claude.MESSAGES_PATH, b'{}', {"Accept-Encoding": "gzip"})
        with client.getresponse() as response:
            return response.status, response.read()


def test_claude_charges_pi_cost_and_blocks_at_cap(claude_relay, tmp_path, monkeypatch):
    launch, ledger, received = claude_relay
    monkeypatch.setenv(claude.LIMIT_ENV, "0.3")
    ledger.write_text('{"utc":"2026-12-02T00:00:00Z","model":"old","input_tokens":42,"usd":0.1}\n')
    with launch("role") as resources:
        assert _claude_request(resources.model_socket) == (200, b'{}')
        assert claude.ledger_total(ledger) == Decimal("0.1")
        resources.on_call(claude.MODEL, 0.2)
        status, payload = _claude_request(resources.model_socket)
        assert status == 403
        assert json.loads(payload)["error"]["message"] == (
            "The local spend cap of this Anthropic key has been reached."
        )
    assert received == [["gzip"]]
    _, row = map(json.loads, ledger.read_text().splitlines())
    assert row == {"utc": row["utc"], "model": claude.MODEL, "usd": 0.2}
    assert row["utc"]
    assert claude.ledger_total(ledger) == Decimal("0.3")
    *_, blocked = map(json.loads, (tmp_path / "role/logs/network.jsonl").read_text().splitlines())
    assert blocked["status"] == "blocked"
    assert blocked["http_status"] == 403 and blocked["bytes_up"] == 0


def test_claude_records_concurrent_calls_in_shared_ledger(claude_relay, tmp_path, monkeypatch):
    launch, default_path, _ = claude_relay
    ledger = tmp_path / "shared.jsonl"
    monkeypatch.setenv(claude.FILE_ENV, str(ledger))
    opus = "claude-opus-5-5"
    with launch("planner") as planner, launch("worker") as worker, ThreadPoolExecutor(8) as pool:
        calls = [(planner, opus, 0.02), (worker, claude.MODEL, 0.01)] * 6
        list(pool.map(lambda call: call[0].on_call(call[1], call[2]), calls))
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    assert sorted((row["model"], row["usd"]) for row in rows) == (
        [(claude.MODEL, 0.01)] * 6 + [(opus, 0.02)] * 6
    )
    assert claude.ledger_total(ledger) == Decimal("0.18")
    assert not default_path.exists()


def test_claude_without_cap_does_not_open_ledger(claude_relay, monkeypatch):
    launch, ledger, received = claude_relay
    monkeypatch.delenv(claude.LIMIT_ENV)
    with launch("role") as resources:
        assert _claude_request(resources.model_socket) == (200, b'{}')
        resources.on_call(claude.MODEL, 0.2)
    assert not ledger.exists()
    assert received == [["gzip"]]


@pytest.mark.parametrize("stream_started", [False, True])
def test_relay_closes_stalled_upstream_on_exit(tmp_path, stream_started):
    requested, disconnected = Event(), Event()
    handlers = []

    class StalledUpstream(BaseHTTPRequestHandler):
        def do_POST(self):
            if stream_started:
                # HTTPConnection drops its own socket reference for this response.
                self.send_response(200)
                self.send_header("Connection", "close")
                self.send_header("Content-Length", "10")
                self.end_headers()
                self.wfile.write(b"first")
            requested.set()
            self.connection.settimeout(3)
            try:
                if self.rfile.read(1) == b"":
                    disconnected.set()
            except TimeoutError:
                pass

        def log_message(self, format, *args):
            pass

    def credential():
        handlers.append(current_thread())
        return "synthetic-credential"

    with ThreadingHTTPServer(("127.0.0.1", 0), StalledUpstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:
            path, log = tmp_path / "model.sock", tmp_path / "network.jsonl"
            with (
                closing(UnixHTTPConnection(path)) as client,
                ModelRelay(
                    path, log, "127.0.0.1", "/model", credential, http_port=upstream.server_port
                ),
            ):
                client.request("POST", "/model", body=b"")
                assert requested.wait(3)
                if stream_started:
                    with client.getresponse() as response:
                        assert response.read(5) == b"first"
                assert len(handlers) == 1 and handlers[0].is_alive()
            assert not handlers[0].is_alive()
            assert disconnected.wait(3)
            assert json.loads(log.read_text())["status"] == "error"
        finally:
            upstream.shutdown()
            worker.join()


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
