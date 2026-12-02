"""Synthetic Pi 1.7.0 protocol/process tests. No model or scientific program calls."""

import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchrelay.common import RelayError, load_json, write_json
from researchrelay.providers import claude, codex, deepseek, glm
from researchrelay.runtime import providers
from researchrelay.runtime.rpc import RpcTransport
from researchrelay.runtime.state import PiState


def frame(record):
    return (json.dumps(record, ensure_ascii=False) + "\n").encode()


@pytest.fixture
def replay():
    events, errors = [], []
    stdin, raw = io.BytesIO(), io.BytesIO()
    transport = RpcTransport(stdin, raw, events.append, on_error=errors.append)
    yield transport, stdin, raw, events, errors
    transport.close()


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 65536])
def test_jsonl_utf8_crlf_unicode_separators_and_raw_bytes(replay, chunk_size):
    transport, _, raw, events, errors = replay
    records = [
        {"type": "message_end", "message": {"content": "中文🙂\u2028line\u2029end"}},
        {"type": "agent_settled", "aborted": False},
    ]
    wire = frame(records[0]).removesuffix(b"\n") + b"\r\n" + frame(records[1])
    for offset in range(0, len(wire), chunk_size):
        transport.feed(wire[offset : offset + chunk_size])
    assert events == records and raw.getvalue() == wire and errors == []
    assert transport.partial == b""


def test_compact_rpc_log_replaces_lone_surrogate_and_dispatches_event():
    raw = io.BytesIO()
    events = []
    transport = RpcTransport(io.BytesIO(), raw, events.append, compact_log=True)
    try:
        transport.feed(
            b'{"type":"message_end","message":{"role":"assistant","content":"A\\ud83dB"}}\n'
        )
        assert events[0]["message"]["content"] == "A\ud83dB"
        assert json.loads(raw.getvalue().split(b"\n")[1])["message"]["content"] == "A?B"
        assert transport.protocol_errors == 0
    finally:
        transport.close()


def test_response_correlation_is_not_event_order_or_completion(replay):
    transport, _, raw, events, errors = replay
    first = transport.send({"type": "prompt", "message": "synthetic"})
    second = transport.send({"id": "explicit", "type": "get_state"})
    assert first is not None and second is not None
    wire = b"".join(
        frame(record)
        for record in [
            {"type": "agent_start"},
            {"id": second.id, "type": "response", "command": "get_state", "success": True},
            {"type": "agent_end", "willRetry": True},
            {"id": first.id, "type": "response", "command": "prompt", "success": False},
            {"type": "agent_settled", "aborted": False},
        ]
    )
    transport.feed(wire)
    assert first.response is not None and first.response["success"] is False
    assert second.finished and not transport.pending
    assert [record["type"] for record in events] == ["agent_start", "agent_end", "agent_settled"]
    assert raw.getvalue() == wire and not errors
    with pytest.raises(RelayError, match="already used"):
        transport.send({"type": "get_state", "id": second.id})


@pytest.mark.parametrize(
    "invalid",
    [b"{\n", b"[]\n", b"null\n", b"{}\n", b"\xff\n", b'{"type":"event","n":NaN}\n', b"\n"],
)
def test_invalid_frames_are_archived_but_never_delivered(replay, invalid):
    transport, _, raw, events, errors = replay
    transport.feed(invalid + frame({"type": "agent_start"}))
    assert raw.getvalue().startswith(invalid)
    assert events == [{"type": "agent_start"}] and len(errors) == 1


def test_oversize_frame_is_discarded_through_lf_not_partly_executed():
    events, errors = [], []
    raw = io.BytesIO()
    transport = RpcTransport(
        io.BytesIO(), raw, events.append, on_error=errors.append, max_frame_bytes=32
    )
    try:
        wire = b'{"type":"' + b"x" * 200 + b'"}\n' + frame({"type": "agent_start"})
        for offset in range(0, len(wire), 11):
            transport.feed(wire[offset : offset + 11])
        assert len(errors) == 1 and events == [{"type": "agent_start"}]
        assert raw.getvalue() == wire
    finally:
        transport.close()


def test_eof_tail_and_pending_commands_never_imply_settled(replay):
    transport, _, raw, events, errors = replay
    ticket = transport.send({"type": "prompt", "message": "synthetic"})
    wire = b'{"type":"agent_settled"}'  # No LF: not a protocol record.
    transport.feed(wire)
    transport.finish_stdout()
    transport.finish_stdout()
    assert raw.getvalue() == wire and not events and len(errors) == 1
    assert ticket is not None and ticket.error and not transport.pending
    with pytest.raises(BrokenPipeError):
        transport.send({"type": "abort"})
    transport.close()
    transport.close()


def test_unknown_mismatched_and_duplicate_response_diagnostics(replay):
    transport, _, _, events, errors = replay
    ticket = transport.send({"id": "one", "type": "get_state"})
    response = {"id": "one", "type": "response", "command": "get_state", "success": True}
    transport.feed(frame({**response, "command": "prompt"}))
    transport.feed(frame({**response, "id": "unknown"}))
    assert ticket is not None and not ticket.finished
    transport.feed(frame(response) * 2)
    assert ticket.finished and len(errors) == 3 and not events


def test_command_ids_and_extension_ui_subprotocol(replay):
    transport, stdin, _, events, errors = replay
    first = transport.send({"id": "rpc-1", "type": "get_state"})
    second = transport.send({"type": "get_messages"})
    assert first is not None and second is not None and second.id == "rpc-2"
    transport.feed(frame({"type": "extension_ui_request", "id": "ui", "method": "confirm"}))
    assert transport.send({"type": "extension_ui_response", "id": "ui", "confirmed": False}) is None
    assert len(transport.pending) == 2 and not errors and len(events) == 1
    assert json.loads(stdin.getvalue().split(b"\n")[-2])["confirmed"] is False


def test_stdin_queue_limit_fails_without_partly_sending():
    stdin = io.BytesIO()
    transport = RpcTransport(stdin, io.BytesIO(), lambda _: None, max_queued_bytes=80)
    try:
        with pytest.raises(RelayError, match="max_queued_bytes"):
            transport.send({"type": "prompt", "message": "x" * 1000})
        assert not transport.pending and stdin.getvalue() == b""
    finally:
        transport.close()


def test_state_waits_for_settled_and_not_acceptance_or_agent_end():
    state = PiState()
    state.observe({"type": "agent_start"})
    state.observe({"type": "agent_end", "willRetry": True})
    state.observe({"type": "response", "command": "prompt", "success": True})
    assert state.running and not state.settled
    state.observe(
        {
            "type": "message_end",
            "message": {"role": "assistant", "stopReason": "length", "usage": {"totalTokens": 17}},
        }
    )
    assert state.assistant_messages == 1 and state.reported_tokens == 17
    assert state.final_stop_reason == "length"
    state.observe({"type": "agent_settled", "aborted": False})
    assert state.settled and not state.running
    state.observe({"type": "turn_start"})
    assert state.running and not state.settled


class FakeService:
    active: list[Path] = []

    def __init__(self, path, *args, **kwargs):
        self.path = path

    def __enter__(self):
        self.path.touch()
        self.active.append(self.path)
        return self

    def __exit__(self, *exc):
        self.active.remove(self.path)
        self.path.unlink()


@pytest.fixture
def provider_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "LoggedProxy", FakeService)
    monkeypatch.setattr(glm, "ModelRelay", FakeService)
    monkeypatch.setattr(glm, "glm_token", lambda: "synthetic-glm-secret")
    monkeypatch.setattr(deepseek, "deepseek_key", lambda: "synthetic-deepseek-secret")
    monkeypatch.setattr(claude, "claude_key", lambda: "synthetic-claude-secret")
    monkeypatch.setattr(
        codex,
        "codex_auth",
        lambda *_: {"openai-codex": {
            "type": "oauth", "access": "synthetic", "refresh": "",
            "accountId": "synthetic-account", "expires": 1,
        }},
    )
    monkeypatch.setattr(providers, "network_hosts", lambda *args: None)

    def make(name="one", provider="glm-local", network="logged_proxy"):
        run = tmp_path / name
        (run / "pi-home").mkdir(parents=True)
        (run / "logs").mkdir()
        write_json(run / "pi-home/auth.json", {})
        write_json(run / "pi-home/models.json", {})
        return run, {"provider": provider, "network": network, "run_seconds": 100}

    yield make
    assert not FakeService.active


@pytest.mark.parametrize("provider", ["glm-local", "deepseek", "openai-codex", claude.NAME])
@pytest.mark.parametrize("fail", [False, True])
def test_provider_lifecycle_clears_auth_secrets_sockets_on_all_exits(
    provider_fixture, provider, fail
):
    run, config = provider_fixture(provider=provider)
    resources = None
    private = None
    try:
        with providers.provider_runtime(run, config) as resources:
            assert resources.proxy_socket is not None and resources.proxy_socket.exists()
            private = resources.proxy_socket.parent
            assert resources.model_socket is not None and resources.model_socket.exists()
            if provider == "openai-codex":
                entry = load_json(run / "pi-home/auth.json")[provider]
                assert entry["access"].endswith(".placeholder") and entry["refresh"] == ""
                assert not resources.secrets
            else:
                assert resources.refresh is None and not load_json(run / "pi-home/auth.json")
                assert not resources.secrets
                saved = load_json(run / "pi-home/models.json")["providers"][provider]
                api = {claude.NAME: claude, deepseek.NAME: deepseek, glm.NAME: glm}[provider]
                assert saved["apiKey"] == api.PLACEHOLDER_KEY
            if fail:
                raise RuntimeError("synthetic startup/run failure")
    except RuntimeError:
        assert fail
    assert resources is not None and private is not None
    assert not resources.secrets and not private.exists()
    assert load_json(run / "pi-home/auth.json") == {}


@pytest.fixture
def codex_resource(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "LoggedProxy", FakeService)
    monkeypatch.setattr(providers, "network_hosts", lambda *args: [])
    run = tmp_path / "run"
    (run / "pi-home").mkdir(parents=True)
    (run / "logs").mkdir()
    write_json(run / "pi-home/models.json", {})
    auth = tmp_path / "synthetic-auth.json"
    original = {
        "type": "oauth",
        "access": "synthetic-access",
        "refresh": "synthetic-host-refresh",
        "accountId": "synthetic-account",
        "expires": (time.time() + 86400) * 1000,
    }
    write_json(auth, {"openai-codex": original})
    config = {
        "provider": "openai-codex",
        "network": "logged_proxy",
        "run_seconds": 100,
        "auth_file": str(auth),
        "auth_refresh_wait_seconds": 60,
    }
    return run, config, auth, original


@pytest.mark.parametrize(
    "error",
    [
        "Your authentication token has expired. Please try refreshing it.",
        "HTTP 401: Unauthorized",
        "401 Unauthorized",
        "invalid_token",
        "token_expired",
    ],
)
def test_codex_provider_recognizes_auth_failure(codex_resource, error):
    run, config, _, _ = codex_resource
    with providers.provider_runtime(run, config) as resources:
        assert resources.refresh is not None and resources.refresh.matches(error)
        assert not resources.refresh.matches("429 quota exceeded")
        assert not resources.refresh.matches("500 servers overloaded")
        assert not resources.refresh.matches("WebSocket error")


@pytest.mark.parametrize(
    "error,seconds",
    [
        ("Codex error: The usage limit has been reached", None),
        ("You have hit your ChatGPT usage limit (plus plan). Try again in ~17 min.", 1020),
        ('Codex error: {"code":"usage_limit_reached","resets_at":2000}', 1000),
    ],
)
def test_codex_quota_recognizes_reset_time(monkeypatch, error, seconds):
    monkeypatch.setattr(codex, "time", SimpleNamespace(time=lambda: 1000))
    quota = codex.codex_quota(error)
    assert quota is not None and quota.reset_seconds == seconds


@pytest.mark.parametrize(
    "error",
    [
        "401 Unauthorized",
        "invalid_token",
        "429 rate limit exceeded",
        "500 overloaded",
        "WebSocket error",
        "The usage limit has not been reached",
    ],
)
def test_codex_quota_does_not_match_other_errors(error):
    assert codex.codex_quota(error) is None


@pytest.mark.parametrize("change", ["access", "expires", "unchanged"])
@pytest.mark.parametrize("delayed", [False, True])
def test_codex_provider_reads_immediately_then_waits_once(
    codex_resource, monkeypatch, change, delayed
):
    run, config, auth, original = codex_resource
    sleeps = []

    def update():
        candidate = {**original}
        if change == "access":
            candidate["access"] = "synthetic-replacement"
        elif change == "expires":
            candidate["expires"] += 1000
        write_json(auth, {"openai-codex": candidate}, exclusive=False)

    def sleep(seconds):
        sleeps.append(seconds)
        if delayed:
            update()

    monkeypatch.setattr(
        codex,
        "time",
        SimpleNamespace(
            time=time.time,
            monotonic=time.monotonic,
            sleep=sleep,
        ),
    )
    with providers.provider_runtime(run, config) as resources:
        if not delayed:
            update()
        assert resources.refresh is not None
        assert resources.refresh.reload(time.monotonic() + 120) == (change != "unchanged")
        assert sleeps == ([60] if delayed or change == "unchanged" else [])
        assert load_json(run / "pi-home/auth.json")["openai-codex"]["refresh"] == ""
    assert resources.refresh is None and load_json(run / "pi-home/auth.json") == {}


def test_codex_provider_reload_failure_is_clear_and_does_not_expose_contents(codex_resource):
    run, config, auth, _ = codex_resource
    with providers.provider_runtime(run, config) as resources:
        auth.write_text("synthetic-invalid-credential-json")
        assert resources.refresh is not None
        relogin = "log in again or refresh this account on the host"
        with pytest.raises(RelayError, match=relogin) as caught:
            resources.refresh.reload(time.monotonic() + 1)
        assert "synthetic" not in str(caught.value)


def test_provider_partial_startup_failure_unwinds_proxy_and_relay(provider_fixture, monkeypatch):
    run, config = provider_fixture()

    def missing():
        raise RelayError("synthetic missing token")

    monkeypatch.setattr(glm, "glm_token", missing)
    with pytest.raises(RelayError, match="synthetic missing"):
        with providers.provider_runtime(run, config):
            pytest.fail("unreachable")
    assert not FakeService.active


def test_provider_partial_auth_write_is_cleared(provider_fixture, monkeypatch):
    run, config = provider_fixture(provider="openai-codex")
    original = codex.write_json

    def interrupted(path, value, **kwargs):
        if value:
            path.write_text('{"partial":')
            raise OSError("synthetic write failure")
        original(path, value, **kwargs)

    monkeypatch.setattr(codex, "write_json", interrupted)
    with pytest.raises(OSError, match="synthetic write"):
        with providers.provider_runtime(run, config):
            pytest.fail("unreachable")
    assert load_json(run / "pi-home/auth.json") == {} and not FakeService.active


def test_provider_instances_have_independent_lifetimes(provider_fixture):
    first, config = provider_fixture("one")
    second, _ = provider_fixture("two")
    with providers.provider_runtime(first, config) as one:
        with providers.provider_runtime(second, config) as two:
            assert one.proxy_socket != two.proxy_socket and one.model_socket != two.model_socket
            assert len(FakeService.active) == 4
        assert not two.secrets and not one.secrets and len(FakeService.active) == 2
    assert not one.secrets


def test_provider_rejects_unsupported_without_loading_credentials(provider_fixture):
    run, config = provider_fixture(provider="unknown", network="none")
    with pytest.raises(RelayError):
        with providers.provider_runtime(run, config):
            pytest.fail("unreachable")
    assert not FakeService.active


def test_defaults_and_network_hosts():
    assert providers.network_hosts({}, {}) is None
    assert providers.network_hosts({"provider": "glm-local", "network_allowlist": []}, {}) == []
    config = {"provider": "openai-codex", "model": "m", "network_allowlist": ["pypi.org"]}
    assert providers.network_hosts(config, {"providers": {"openai-codex": {}}}) == ["pypi.org"]
    config["provider"] = "deepseek"
    assert providers.network_hosts(
        config, {"providers": {"deepseek": {"baseUrl": "https://api.deepseek.com/v1"}}}
    ) == ["pypi.org"]


def test_codex_auth_drops_refresh_token_and_needs_long_validity(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    login = {"type": "oauth", "access": "a" * 20, "refresh": "r" * 20, "accountId": "acct"}
    write_json(path, {"openai-codex": {**login, "expires": (time.time() + 86400) * 1000}})
    monkeypatch.setenv("RELAY_CODEX_AUTH_FILE", str(path))
    entry = codex.codex_auth(3600)["openai-codex"]
    assert entry["access"] == "a" * 20 and entry["refresh"] == ""
    with pytest.raises(RelayError, match="expires too soon"):
        codex.codex_auth(86400)
    path.chmod(0o644)
    with pytest.raises(RelayError, match="permissions"):
        codex.codex_auth(3600)


def test_deepseek_key_needs_private_one_line_file(tmp_path, monkeypatch):
    path = tmp_path / "key"
    path.write_text("ds-fake-key-0123456789\n")
    path.chmod(0o600)
    monkeypatch.setenv("RELAY_DEEPSEEK_KEY_FILE", str(path))
    assert deepseek.deepseek_key() == "ds-fake-key-0123456789"
    path.chmod(0o640)
    with pytest.raises(RelayError, match="permissions"):
        deepseek.deepseek_key()
    path.write_text("one\ntwo\n")
    path.chmod(0o600)
    with pytest.raises(RelayError, match="one nonempty line"):
        deepseek.deepseek_key()
