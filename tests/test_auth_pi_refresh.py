"""Host OAuth recovery with a fake Pi subprocess; no real model calls."""

import fcntl
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_runtime import FakeService

from researchrelay.common import RelayError, load_json, write_json
from researchrelay.providers import codex
from researchrelay.providers.codex import account_covers as _covers
from researchrelay.runtime import providers

PROVIDER = "openai-codex"


@pytest.fixture
def fake_pi(tmp_path):
    account = tmp_path / "agent-fake"
    account.mkdir()
    auth = account / "auth.json"
    original = {
        "type": "oauth",
        "access": "synthetic-old-access",
        "accountId": "synthetic-account",
        "refresh": "synthetic-host-refresh",
        "expires": (time.time() - 10) * 1000,
    }
    write_json(auth, {PROVIDER: original})
    script = tmp_path / "fake_pi.py"
    script.write_text("""import json, os, sys, time
from pathlib import Path
home = Path(os.environ["PI_CODING_AGENT_DIR"])
path = home / "auth.json"
assert sys.argv[1:] == [
    "--print", "--no-session", "--no-tools", "--no-extensions", "--no-skills",
    "--no-prompt-templates", "--no-themes", "--no-context-files",
    "--provider", "openai-codex", "--model", "fake",
    "--thinking", "off", "--system-prompt", "Reply OK.", "OK",
]
with (home / "calls").open("a") as stream:
    stream.write("call\\n")
mode = (home / "mode").read_text()
print("synthetic-secret-output " + str(home))
print("synthetic-secret-error", file=sys.stderr)
if mode == "timeout":
    (home / "pid").write_text(str(os.getpid()))
    time.sleep(10)
if mode == "fail":
    sys.exit(1)
time.sleep(0.05)
value = json.loads(path.read_text())
value["openai-codex"].update(access="synthetic-new-access", expires=(time.time()+86400)*1000)
path.write_text(json.dumps(value))
sys.exit(1 if mode == "quota" else 0)
""")
    (account / "mode").write_text("ok")
    config = {"auth_refresh_command": [sys.executable, "-B", str(script)], "model": "fake"}
    return auth, config, original


def read(auth, config, **kwargs):
    return codex.codex_auth_with_refresh(10, str(auth), config=config, **kwargs)


def calls(auth):
    path = auth.parent / "calls"
    return path.read_text().splitlines() if path.exists() else []


@pytest.mark.parametrize("incomplete", ["empty", "partial", "missing_field"])
def test_codex_auth_rereads_incomplete_pi_write(fake_pi, monkeypatch, incomplete):
    auth, _, original = fake_pi
    entry = {**original, "expires": (time.time() + 86400) * 1000}
    missing_expiry = {k: v for k, v in entry.items() if k != "expires"}
    contents = {
        "empty": "",
        "partial": '{"openai-codex":',
        "missing_field": json.dumps({PROVIDER: missing_expiry}),
    }
    auth.write_text(contents[incomplete])
    waits = []

    def finish_write(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            auth.write_text(json.dumps({PROVIDER: entry}))

    monkeypatch.setattr(codex.time, "sleep", finish_write)
    result = codex.codex_auth(10, str(auth))
    assert result[PROVIDER] == {**entry, "refresh": ""}
    assert len(waits) == 2 and calls(auth) == []


def test_codex_auth_stops_retrying_incomplete_pi_write(fake_pi, monkeypatch):
    auth, _, _ = fake_pi
    auth.write_text("{}")
    waits = []
    monkeypatch.setattr(codex.time, "sleep", waits.append)
    with pytest.raises(RelayError, match="No openai-codex OAuth login"):
        codex.codex_auth(10, str(auth))
    assert len(waits) > 1 and sum(waits) == pytest.approx(1)


@pytest.mark.parametrize("mode", ["ok", "quota"])
def test_expired_token_refreshes_once_even_when_model_quota_fails(fake_pi, mode, caplog):
    auth, config, _ = fake_pi
    (auth.parent / "mode").write_text(mode)
    events = []
    with caplog.at_level(logging.INFO):
        result = read(auth, config, on_refresh=lambda *args: events.append(args))
    assert result[PROVIDER]["access"] == "synthetic-new-access"
    assert result[PROVIDER]["refresh"] == ""
    assert calls(auth) == ["call"]
    assert read(auth, config) == result and calls(auth) == ["call"]
    assert events == [("agent-fake", True)]
    assert "account=agent-fake result=success" in caplog.text
    assert "synthetic" not in caplog.text and str(auth.parent) not in caplog.text


def test_lock_reread_skips_pi_after_other_run_refreshed(fake_pi):
    auth, config, original = fake_pi
    lock = auth.parent / ".harness-auth-refresh.lock"
    with lock.open("w") as stream, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(stream, fcntl.LOCK_EX)
        future = pool.submit(read, auth, config)
        time.sleep(0.1)
        assert not future.done()
        write_json(
            auth, {PROVIDER: {**original, "expires": (time.time() + 86400) * 1000}}, exclusive=False
        )
        fcntl.flock(stream, fcntl.LOCK_UN)
        assert future.result(timeout=2)[PROVIDER]["access"] == original["access"]
    assert calls(auth) == []


def test_simultaneous_refreshes_share_account_lock(fake_pi):
    auth, config, _ = fake_pi
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: read(auth, config), range(2)))
    assert results[0] == results[1] and calls(auth) == ["call"]
    assert (auth.parent / ".harness-auth-refresh.lock").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("mode", ["fail", "timeout"])
def test_failure_sanitized_and_account_unavailable(fake_pi, mode, caplog):
    auth, config, _ = fake_pi
    (auth.parent / "mode").write_text(mode)
    events = []
    with (
        caplog.at_level(logging.INFO),
        pytest.raises(RelayError, match="host Pi refresh failed") as error,
    ):
        read(auth, config, deadline=time.monotonic() + 0.4, on_refresh=lambda *a: events.append(a))
    assert calls(auth) == ["call"] and events == [("agent-fake", False)]
    shown = str(error.value) + caplog.text + json.dumps(events)
    assert "synthetic" not in shown and str(auth.parent) not in shown
    if mode == "timeout":
        pid = int((auth.parent / "pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    else:
        assert not _covers(auth, time.monotonic() + 10, config, lambda *_: None)


def test_reload_after_auth_failure_refreshes_and_returns_changed_access(fake_pi):
    auth, config, original = fake_pi
    refresh = codex._CodexAuthRefresh(
        {PROVIDER: original},
        str(auth),
        time.monotonic() + 10,
        0,
        config,
    )
    assert refresh.matches("401 token expired")
    assert refresh.reload(time.monotonic() + 10)
    assert calls(auth) == ["call"]


def test_reload_refresh_failure_keeps_original_auth_failure_path(fake_pi):
    auth, config, original = fake_pi
    (auth.parent / "mode").write_text("fail")
    refresh = codex._CodexAuthRefresh(
        {PROVIDER: original}, str(auth), time.monotonic() + 10, 0, config,
    )
    with pytest.raises(RelayError, match="log in again or refresh this account on the host"):
        refresh.reload(time.monotonic() + 10)
    assert calls(auth) == ["call"]


def test_quota_coverage_refreshes_short_lived_token(fake_pi):
    auth, config, original = fake_pi
    # Unexpired, but insufficient for the requested run plus the one-hour margin.
    write_json(
        auth, {PROVIDER: {**original, "expires": (time.time() + 60) * 1000}}, exclusive=False
    )
    assert _covers(auth, time.monotonic() + 10, config, lambda *_: None)
    assert calls(auth) == ["call"]


def test_startup_refresh_uses_runtime_and_emits_no_credentials(fake_pi, tmp_path, monkeypatch):
    auth, config, _ = fake_pi
    monkeypatch.setattr(providers, "LoggedProxy", FakeService)
    monkeypatch.setattr(providers, "network_hosts", lambda *_: [])
    run = tmp_path / "run"
    (run / "pi-home").mkdir(parents=True)
    (run / "logs").mkdir()
    write_json(run / "pi-home/models.json", {})
    events = []
    config |= {
        "provider": PROVIDER,
        "network": "logged_proxy",
        "run_seconds": 10,
        "auth_file": str(auth),
    }
    with providers.provider_runtime(run, config, on_refresh=lambda *a: events.append(a)):
        assert load_json(run / "pi-home/auth.json")[PROVIDER]["refresh"] == ""
    assert calls(auth) == ["call"] and events == [("agent-fake", True)]
    assert load_json(run / "pi-home/auth.json") == {}


def test_default_command_uses_installed_pi_entry_without_path_pi(tmp_path, monkeypatch):
    modules = tmp_path / "node_modules"
    modules.mkdir()
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin/node").touch()
    monkeypatch.setattr(codex.shutil, "which", lambda _: None)
    path = tmp_path / "account.json"
    command = codex._refresh_pi_command(
        {"node_modules": str(modules), "runtime_env": str(runtime)}, path, 4800000
    )
    assert command[:3] == [str(runtime / "bin/node"), "--input-type=module", "-e"]
    assert "getAuth" in command[3]
    assert command[4:] == [str(modules), str(path), "4800000"]


def test_lock_timeout_never_calls_pi(fake_pi):
    auth, config, _ = fake_pi
    with (auth.parent / ".harness-auth-refresh.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RelayError, match="host Pi refresh failed"):
            read(auth, config, deadline=time.monotonic() + 0.1)
    assert calls(auth) == []
