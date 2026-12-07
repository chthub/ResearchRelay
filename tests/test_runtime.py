"""Synthetic Pi 1.7.0 protocol/process tests. No model or scientific program calls."""

import io
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchrelay.agentbox import MODEL_PORT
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
    raw = io.BytesIO()
    reply_read, reply_write = os.pipe()
    command_read, command_write = os.pipe()
    with (
        os.fdopen(reply_read, "rb") as stdout,
        os.fdopen(reply_write, "wb"),
        os.fdopen(command_read, "rb") as commands,
        os.fdopen(command_write, "wb") as stdin,
    ):
        transport = RpcTransport(stdin, raw, events.append, stdout=stdout, on_error=errors.append)
        try:
            yield transport, commands, raw, events, errors
        finally:
            transport.close()


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 65536])
def test_jsonl_utf8_crlf_and_unicode_separators(replay, chunk_size):
    transport, _, _, events, errors = replay
    records = [
        {"type": "message_end", "message": {"content": "中文🙂\u2028line\u2029end"}},
        {"type": "agent_settled", "aborted": False},
    ]
    wire = frame(records[0]).removesuffix(b"\n") + b"\r\n" + frame(records[1])
    for offset in range(0, len(wire), chunk_size):
        transport.feed(wire[offset : offset + chunk_size])
    assert events == records and errors == []
    assert transport.partial == b""


def test_compact_rpc_log_replaces_lone_surrogate_and_dispatches_event(replay):
    transport, _, raw, events, _ = replay
    transport.feed(b'{"type":"message_end","message":{"role":"assistant","content":"A\\ud83dB"}}\n')
    assert events[0]["message"]["content"] == "A\ud83dB"
    assert json.loads(raw.getvalue().split(b"\n")[1])["message"]["content"] == "A?B"
    assert transport.protocol_errors == 0


def test_response_correlation_is_not_event_order_or_completion(replay):
    transport, _, _, events, errors = replay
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
    assert not errors


@pytest.mark.parametrize(
    "invalid",
    [b"{\n", b"[]\n", b"null\n", b"{}\n", b"\xff\n", b'{"type":"event","n":NaN}\n', b"\n"],
)
def test_invalid_frames_are_archived_but_never_delivered(replay, invalid):
    transport, _, raw, events, errors = replay
    transport.feed(invalid + frame({"type": "agent_start"}))
    assert invalid in raw.getvalue().split(b"\n", 1)[1]
    assert events == [{"type": "agent_start"}] and len(errors) == 1


def test_eof_tail_and_pending_commands_never_imply_settled(replay):
    transport, _, raw, events, errors = replay
    ticket = transport.send({"type": "prompt", "message": "synthetic"})
    wire = b'{"type":"agent_settled"}'  # No LF: not a protocol record.
    transport.feed(wire)
    transport.finish_stdout()
    transport.finish_stdout()
    assert raw.getvalue().endswith(wire) and not events and len(errors) == 1
    assert ticket is not None and ticket.error and not transport.pending
    with pytest.raises(BrokenPipeError):
        transport.send({"type": "abort"})
    transport.close()
    transport.close()


def test_unknown_and_duplicate_response_diagnostics(replay):
    transport, _, _, events, errors = replay
    ticket = transport.send({"id": "one", "type": "get_state"})
    response = {"id": "one", "type": "response", "command": "get_state", "success": True}
    transport.feed(frame({**response, "id": "unknown"}))
    assert ticket is not None and not ticket.finished
    transport.feed(frame(response) * 2)
    assert ticket.finished and len(errors) == 2 and not events


def test_command_ids_and_extension_ui_subprotocol(replay):
    transport, commands, _, events, errors = replay
    first = transport.send({"type": "get_state"})
    second = transport.send({"type": "get_messages"})
    assert first is not None and second is not None and second.id == "rpc-2"
    transport.feed(frame({"type": "extension_ui_request", "id": "ui", "method": "confirm"}))
    assert transport.send({"type": "extension_ui_response", "id": "ui", "confirmed": False}) is None
    assert len(transport.pending) == 2 and not errors and len(events) == 1
    transport.poll()
    assert json.loads([commands.readline() for _ in range(3)][-1])["confirmed"] is False


def test_state_waits_for_settled_and_not_acceptance_or_agent_end():
    state = PiState()
    state.observe({"type": "agent_start"})
    state.observe({"type": "agent_end", "willRetry": True})
    state.observe({"type": "response", "command": "prompt", "success": True})
    assert not state.settled
    state.observe({"type": "agent_settled", "aborted": False})
    assert state.settled
    state.observe({"type": "turn_start"})
    assert not state.settled


@pytest.mark.parametrize("disposition", ["started", "queued"])
def test_wire_order_prompt_response_invalidates_prior_settled(disposition):
    state = PiState()
    errors: list[str] = []
    raw = io.BytesIO()
    reply_read, reply_write = os.pipe()
    command_read, command_write = os.pipe()
    with (
        os.fdopen(reply_read, "rb") as stdout,
        os.fdopen(reply_write, "wb"),
        os.fdopen(command_read, "rb"),
        os.fdopen(command_write, "wb") as stdin,
    ):
        transport = RpcTransport(
            stdin, raw, state.observe,
            stdout=stdout, on_error=errors.append,
            on_response=state.observe_response,
        )
        try:
            ticket = transport.send(
                {"type": "prompt", "streamingBehavior": "followUp", "message": "go"}
            )
            assert ticket is not None
            # Single read batch: prior turn starts & settles before this prompt's response arrives.
            batch = b"".join(
                frame(record)
                for record in [
                    {"type": "agent_start"},
                    {"type": "agent_settled", "aborted": False},
                    {
                        "type": "response", "id": ticket.id, "command": "prompt",
                        "success": True, "data": {"disposition": disposition},
                    },
                ]
            )
            transport.feed(batch)
            assert ticket.finished and not errors
            assert state.agent_starts == 1
            assert not state.settled
            # Only a subsequent agent_settled settles the started/queued prompt.
            transport.feed(frame({"type": "agent_settled", "aborted": False}))
            assert state.settled
            # Handled slash commands, non-prompt commands, and rejections never unsettle.
            for cmd, resp in [
                ({"type": "prompt", "message": "/__harness_ready {}"},
                 {"command": "prompt", "success": True, "data": {"disposition": "handled"}}),
                ({"type": "get_state"}, {"command": "get_state", "success": True, "data": {}}),
                ({"type": "prompt", "message": "x"},
                 {"command": "prompt", "success": False, "error": "busy"}),
            ]:
                other = transport.send(cmd)
                assert other is not None
                transport.feed(frame({"type": "response", "id": other.id, **resp}))
                assert state.settled
        finally:
            transport.close()


def test_state_tracks_async_bash_running_and_undelivered_results():
    state = PiState()
    status = {"type": "extension_ui_request", "method": "setStatus", "statusKey": "async-bash"}
    state.observe({**status, "statusText": "1 running"})
    state.observe({"type": "agent_settled"})
    assert state.settled and state.async_bash_pending
    state.observe({**status, "statusText": "1 result awaiting delivery"})
    state.observe({**status, "statusKey": "unrelated", "statusText": None})
    assert state.async_bash_pending
    state.observe({**status, "statusText": "\x1b[0m  "})
    assert not state.async_bash_pending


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
def test_provider_lifecycle_clears_auth_and_sockets_on_all_exits(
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
            else:
                assert resources.recovery is None and not load_json(run / "pi-home/auth.json")
                saved = load_json(run / "pi-home/models.json")["providers"][provider]
                api = {claude.NAME: claude, deepseek.NAME: deepseek, glm.NAME: glm}[provider]
                assert saved["apiKey"] == api.PLACEHOLDER_KEY
            if fail:
                raise RuntimeError("synthetic startup/run failure")
    except RuntimeError:
        assert fail
    assert resources is not None and private is not None
    assert not private.exists()
    assert load_json(run / "pi-home/auth.json") == {}


@pytest.fixture
def codex_resource(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "LoggedProxy", FakeService)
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
    }
    return run, config, auth, original


@pytest.mark.parametrize(
    "overrides",
    [
        None,
        {},
        {"openaiResponsesUrl": "https://search.example/v1/responses"},
        {"openaiUseProviderBaseUrl": False},
        {"openaiUseAlphaSearch": True},
        {"openaiSearchProviders": ["openai", codex.NAME]},
    ],
)
def test_codex_search_reuses_role_responses_endpoint(codex_resource, overrides):
    run, config, _, original = codex_resource
    home = run / "pi-home"
    models = home / "models.json"
    write_json(
        models, {"providers": {codex.NAME: {"models": [{"id": codex.MODEL}]}}}, exclusive=False
    )
    web = home / "web-search.json"
    settings = {
        "searchRouting": {"providers": ["openai", "exa"], "fallbackOn": ["unsupported"]},
        "proxy": "http://127.0.0.1:3128",
        **(overrides or {}),
    }
    if overrides is not None:
        write_json(web, settings)
    with providers.provider_runtime(run, config):
        model = load_json(models)["providers"][codex.NAME]
        assert model["baseUrl"] == f"http://127.0.0.1:{MODEL_PORT}{codex.RESPONSES_PATH}"
        assert model["models"][0]["baseUrl"] == model["baseUrl"]
        if overrides is None:
            assert not web.exists()
        else:
            expected = settings if overrides else settings | {"openaiUseProviderBaseUrl": True}
            assert load_json(web) == expected
            assert original["access"] not in web.read_text()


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
        assert isinstance(resources.recovery, codex._CodexAuthRefresh)
        assert resources.recovery.matches(error)
        assert not resources.recovery.matches("429 quota exceeded")
        assert not resources.recovery.matches("500 servers overloaded")
        assert not resources.recovery.matches("WebSocket error")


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
        assert isinstance(resources.recovery, codex._CodexAuthRefresh)
        assert resources.recovery.reload(time.monotonic() + 120) == (change != "unchanged")
        assert sleeps == ([60] if delayed or change == "unchanged" else [])
        assert load_json(run / "pi-home/auth.json")["openai-codex"]["refresh"] == ""
    assert resources.recovery is None and load_json(run / "pi-home/auth.json") == {}


def test_codex_provider_reload_failure_is_clear_and_does_not_expose_contents(codex_resource):
    run, config, auth, _ = codex_resource
    with providers.provider_runtime(run, config) as resources:
        auth.write_text("synthetic-invalid-credential-json")
        assert isinstance(resources.recovery, codex._CodexAuthRefresh)
        relogin = "log in again or refresh this account on the host"
        with pytest.raises(RelayError, match=relogin) as caught:
            resources.recovery.reload(time.monotonic() + 1)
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
        assert len(FakeService.active) == 2


def test_provider_rejects_unsupported_without_loading_credentials(provider_fixture):
    run, config = provider_fixture(provider="unknown", network="none")
    with pytest.raises(RelayError):
        with providers.provider_runtime(run, config):
            pytest.fail("unreachable")
    assert not FakeService.active


def test_codex_auth_drops_refresh_token_and_needs_long_validity(tmp_path, monkeypatch):
    path = tmp_path / "auth.json"
    login = {"type": "oauth", "access": "a" * 20, "refresh": "r" * 20, "accountId": "acct"}
    write_json(path, {"openai-codex": {**login, "expires": (time.time() + 86400) * 1000}})
    monkeypatch.setenv("RELAY_CODEX_AUTH_FILE", str(path))
    entry = codex.codex_auth(3600)["openai-codex"]
    assert entry["access"] == "a" * 20 and entry["refresh"] == ""
    with pytest.raises(RelayError, match="expires too soon"):
        codex.codex_auth(86400)


def test_deepseek_key_needs_one_line_file(tmp_path, monkeypatch):
    path = tmp_path / "key"
    path.write_text("ds-fake-key-0123456789\n")
    monkeypatch.setenv("RELAY_DEEPSEEK_KEY_FILE", str(path))
    assert deepseek.deepseek_key() == "ds-fake-key-0123456789"
    path.write_text("one\ntwo\n")
    with pytest.raises(RelayError, match="one nonempty line"):
        deepseek.deepseek_key()
