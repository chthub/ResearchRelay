import http.client
import io
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import MagicMock, Mock

import pytest

from researchrelay import modelrelay
from researchrelay.common import write_json
from researchrelay.modelrelay import ModelRelay
from researchrelay.providers import claude, claude_spend, codex, glm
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


def _sse(*events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\r\n\r\n" for event in events)


@pytest.fixture
def claude_relay(tmp_path, monkeypatch):
    key_file = tmp_path / "test-key"
    key_file.write_text("synthetic-spend-test-key\n")
    key_file.chmod(0o600)
    ledger = tmp_path / "test-key.spend.jsonl"
    monkeypatch.setenv(claude.KEY_FILE_ENV, str(key_file))
    monkeypatch.setenv(claude_spend.LIMIT_ENV, "1")
    monkeypatch.delenv(claude_spend.FILE_ENV, raising=False)
    usage = {
        "input_tokens": 10, "output_tokens": 4,
        "cache_creation_input_tokens": 3, "cache_read_input_tokens": 2,
        "cache_creation": {"ephemeral_1h_input_tokens": 1},
    }
    responses = {
        "json": ("application/json", json.dumps({"usage": usage}).encode()),
        "stream": ("text/event-stream", _sse(
            {"type": "message_start", "message": {"usage": usage}},
            {"type": "message_delta", "usage": {"output_tokens": 5}},
            {"type": "message_delta", "usage": {
                "input_tokens": 15, "output_tokens": 6, "cache_read_input_tokens": 4,
            }},
            {"type": "message_stop"},
        )),
        "interrupted": ("text/event-stream", _sse(
            {"type": "message_start", "message": {"usage": usage}},
        )),
        "malformed": ("application/json", b'{"usage": {"input_tokens": "unreadable"}}'),
    }
    received = []

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((body, self.headers.get_all("Accept-Encoding")))
            content_type, payload = responses[body["metadata"]["user_id"]]
            self.send_response_only(200)
            self.send_header("Content-Type", content_type)
            # Split in the middle of the first SSE line to exercise incremental parsing.
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in (payload[:15], payload[15:]):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

    @contextmanager
    def launch(name, model=claude.MODEL, base_input=1):
        run = tmp_path / name
        (run / "logs").mkdir(parents=True)
        cost = {
            "input": base_input, "output": 4, "cacheWrite": 1.25, "cacheRead": 0.1,
            "tiers": [
                {"inputTokensAbove": 20, "input": 2, "output": 8,
                 "cacheWrite": 2.5, "cacheRead": 0.2},
                {"inputTokensAbove": 15, "input": 1.5, "output": 6,
                 "cacheWrite": 1.875, "cacheRead": 0.15},
            ],
        }
        write_json(run / "pi-home/models.json", {"providers": {claude.NAME: {
            "models": [{"id": model, "cost": cost}],
        }}})
        config = {"provider": claude.NAME, "model": model, "network": "off"}
        with provider_runtime(run, config) as resources:
            assert resources.model_socket is not None
            yield resources.model_socket

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:
            def connect(relay):
                assert relay.host == claude.UPSTREAM_HOST
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)

            monkeypatch.setattr(ModelRelay, "connect", connect)
            yield launch, ledger, responses, received
        finally:
            upstream.shutdown()
            worker.join()


def _claude_request(socket_path, reply, model=claude.MODEL):
    with closing(UnixHTTPConnection(socket_path)) as client:
        body = json.dumps({"model": model, "metadata": {"user_id": reply}})
        client.request("POST", claude.MESSAGES_PATH, body, {"Accept-Encoding": "gzip"})
        with client.getresponse() as response:
            return response.status, response.read()


def test_claude_prices_both_response_formats_and_blocks_at_cap(claude_relay, tmp_path, monkeypatch):
    launch, ledger, responses, received = claude_relay
    monkeypatch.setenv(claude_spend.LIMIT_ENV, "0.0001185")
    with launch("role") as socket_path:
        for reply in ("json", "stream"):
            assert _claude_request(socket_path, reply) == (200, responses[reply][1])
        status, payload = _claude_request(socket_path, "stream")
        assert status == 403
        assert "local spend cap of this Anthropic key" in json.loads(payload)["error"]["message"]
    assert [encoding for _, encoding in received] == [["identity"], ["identity"]]
    plain, stream = map(json.loads, ledger.read_text().splitlines())
    for row, tokens, usd in (
        (plain, (10, 4, 3, 2), 0.0000307),
        (stream, (15, 6, 3, 4), 0.0000878),
    ):
        assert tuple(row[key] for key in claude_spend.TOKEN_RATES) == tokens
        assert row["usd"] == usd and row["model"] == claude.MODEL
        assert row["utc"] and "reason" not in row
    assert claude_spend.ledger_total(ledger) == Decimal("0.0001185")
    *_, blocked = map(json.loads, (tmp_path / "role/logs/network.jsonl").read_text().splitlines())
    assert blocked["status"] == "blocked" and blocked["reason"] == "spend_cap_reached"
    assert blocked["http_status"] == 403 and blocked["bytes_up"] == 0


def test_claude_spend_prices_each_model_in_shared_ledger(claude_relay, tmp_path, monkeypatch):
    launch, default_path, responses, received = claude_relay
    ledger = tmp_path / "shared.jsonl"
    monkeypatch.setenv(claude_spend.FILE_ENV, str(ledger))
    opus = "claude-opus-5-5"
    with (
        launch("planner", opus, base_input=3) as planner,
        launch("worker") as worker,
        ThreadPoolExecutor(8) as pool,
    ):
        calls = [(planner, opus), (worker, claude.MODEL)] * 6
        replies = list(pool.map(lambda call: _claude_request(call[0], "json", call[1]), calls))
    assert replies == [(200, responses["json"][1])] * 12
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    assert len(received) == len(rows) == 12
    assert sorted((row["model"], row["usd"]) for row in rows) == (
        [(claude.MODEL, 0.0000307)] * 6 + [(opus, 0.0000547)] * 6
    )
    assert claude_spend.ledger_total(ledger) == Decimal("0.0000854") * 6
    assert not default_path.exists()


@pytest.mark.parametrize("kind", ["stream", "interrupted"])
def test_claude_spend_keeps_terminal_sse_usage_after_disconnect(tmp_path, claude_relay, kind):
    _, _, responses, _ = claude_relay
    ledger = tmp_path / "observer.jsonl"
    spend = claude_spend.ClaudeSpend(
        Decimal("1"), ledger, claude.MODEL,
        {"cost": {"input": 1, "output": 1, "cacheRead": 1, "cacheWrite": 1}},
    )
    usage = spend.observe()
    content_type, payload = responses[kind]
    usage.start(200, content_type, "")
    usage.feed(payload)
    usage.finish(complete=False)
    row = json.loads(ledger.read_text())
    if kind == "stream":
        assert row["usd"] > 0 and row["output_tokens"] == 6
    else:
        assert row["usd"] is None and row["reason"] == "response interrupted"


def test_claude_relay_prices_terminal_sse_in_a_later_chunk_after_disconnect(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    request = json.dumps({"model": claude.MODEL}).encode()
    client = Mock()
    client.makefile.return_value = io.BytesIO(
        f"POST /messages HTTP/1.1\r\nContent-Length: {len(request)}\r\n\r\n".encode()
        + request
    )
    client.sendall.side_effect = [None, BrokenPipeError()]
    response = MagicMock(status=200, length=None)
    response.__enter__.return_value = response
    response.getheader.side_effect = lambda name, default: (
        "text/event-stream" if name == "Content-Type" else default
    )
    response.getheaders.return_value = [("Content-Type", "text/event-stream")]
    response.read1.side_effect = [
        _sse({"type": "message_start", "message": {
            "usage": {"input_tokens": 10, "output_tokens": 0},
        }}),
        _sse({"type": "message_delta", "usage": {"output_tokens": 6}},
             {"type": "message_stop"}),
    ]
    upstream = Mock(sock=Mock())
    upstream.getresponse.return_value = response
    server = Mock(
        spec=ModelRelay, host="example.invalid", port=443, scheme="https", paths=("/messages",),
        credential=lambda: "synthetic", credential_header="x-api-key",
        connect=lambda: upstream, track=Mock(), untrack=Mock(),
        log_path=tmp_path / "network.jsonl",
        spend=claude_spend.ClaudeSpend(
            Decimal("1"), ledger, claude.MODEL,
            {"cost": {"input": 1, "output": 1, "cacheRead": 1, "cacheWrite": 1}},
        ),
    )
    modelrelay._Handler(client, None, server)

    assert client.sendall.call_count == 2
    assert response.read1.call_count == 2
    row = json.loads(ledger.read_text())
    assert row["usd"] == 0.000016 and row["output_tokens"] == 6


def test_claude_spend_records_unreadable_usage(claude_relay):
    launch, ledger, responses, _ = claude_relay
    with launch("role") as socket_path:
        for reply in ("malformed", "interrupted"):
            assert _claude_request(socket_path, reply) == (200, responses[reply][1])
    malformed, interrupted = map(json.loads, ledger.read_text().splitlines())
    assert malformed["usd"] is None and "malformed" in malformed["reason"]
    assert interrupted["usd"] is None and "interrupted" in interrupted["reason"]
    assert claude_spend.ledger_total(ledger) == 0


def test_claude_without_cap_does_not_open_ledger(claude_relay, monkeypatch):
    launch, ledger, responses, received = claude_relay
    monkeypatch.delenv(claude_spend.LIMIT_ENV)
    with launch("role") as socket_path:
        assert _claude_request(socket_path, "stream") == (200, responses["stream"][1])
    assert not ledger.exists()
    assert [encoding for _, encoding in received] == [["gzip"]]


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
