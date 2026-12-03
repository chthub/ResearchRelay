"""OpenAI Codex subscription accounts through Pi OAuth and a host-side model relay.

Pi on the host owns OAuth refresh. Billing accounts are Pi auth files (``auth_file``
and ``auth_fallbacks``); quota errors switch accounts run-wide.
"""

from __future__ import annotations

import base64
import copy
import fcntl
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition
from urllib.parse import urlsplit

from ..common import RelayError, load_json, write_json
from ..modelrelay import ModelRelay, route_model
from .base import MODEL_FIELDS, Provider, ProviderResources, ProviderRun, RecoveryError, Restart

NAME = "openai-codex"
MODEL = "gpt-6.1-sol"
AUTH_FILE_ENV = "RELAY_CODEX_AUTH_FILE"
DEFAULT_AUTH_FILE = "~/.pi/agent/auth.json"
UPSTREAM_HOST = "chatgpt.com"
BASE_PATH = "/backend-api"
RESPONSES_PATH = BASE_PATH + "/codex/responses"
AUTH_REFRESH_WAIT_SECONDS = 60
_LOG = logging.getLogger(__name__)


QUOTA_RETRY_SECONDS = 900

QUOTA_RESTART_NOTE = (
    "The provider account reached its usage limit, so the run switched billing accounts and "
    "restarted your process in the same session. Your previous turn may have been cut off, and "
    "all background commands running at the time were terminated; their results will not "
    "arrive. Check the existing files in your working directory for completeness, then continue "
    "the current assignment.\n\n"
)


AUTH_RESTART_NOTE = (
    "The provider credential expired and was reloaded, so your process was restarted in the same "
    "session. Your previous turn may have been cut off, and all background commands running at "
    "the time were terminated; their results will not arrive. Check the existing files in your "
    "working directory for completeness, then continue the current assignment.\n\n"
)


@dataclass(frozen=True)
class ProviderQuota:
    reset_seconds: float | None = None


class _CodexTokenExpiry(RelayError):
    """The access token cannot cover the requested active time plus margin."""


def default_auth_file() -> str:
    return os.environ.get(AUTH_FILE_ENV, DEFAULT_AUTH_FILE)


def _access_entry(path: Path) -> dict:
    """Read host-only access credentials, without returning a refresh token."""
    # Pi truncates and rewrites this file under its own lock; a read can see a partial write.
    retries = 4
    while True:
        try:
            auth = load_json(path)
            entry = auth.get(NAME) if isinstance(auth, dict) else None
            if (
                not isinstance(entry, dict)
                or entry.get("type") != "oauth"
                or not entry.get("access")
                or not entry.get("accountId")
                or "expires" not in entry
            ):
                raise RelayError("No openai-codex OAuth login in the auth file")
            return {key: entry[key] for key in ("type", "access", "accountId", "expires")}
        except (json.JSONDecodeError, RelayError):
            if not retries:
                raise
        retries -= 1
        time.sleep(0.25)


def codex_auth(valid_for_seconds: int, auth_file: str | None = None) -> dict:
    """Require the existing one-hour margin beyond the whole run budget."""
    entry = _access_entry(Path(auth_file or default_auth_file()).expanduser())
    if entry["expires"] / 1000 < time.time() + valid_for_seconds + 3600:
        raise _CodexTokenExpiry(
            "Codex access token expires too soon for this run; log in again on the host"
        )
    return {NAME: {**entry, "refresh": ""}}


def _sandbox_auth(entry: dict) -> dict:
    # Pi 1.7.0 uses atob on the middle segment and requires a refresh string for OAuth.
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": entry["accountId"]}}
    payload = base64.b64encode(json.dumps(claims, separators=(",", ":")).encode()).decode()
    return {NAME: {
        "type": "oauth", "access": f"e30.{payload.rstrip('=')}.placeholder", "refresh": "",
        "expires": entry["expires"], "accountId": entry["accountId"],
    }}


def _route_web_search(path: Path) -> None:
    """Let pi-web-access reuse the local Codex Responses endpoint."""
    if not path.is_file():
        return
    web = load_json(path)
    providers = web.get("openaiSearchProviders", [NAME])
    # Leave explicit endpoints, provider choices and the separate alpha endpoint alone.
    if (
        "openaiResponsesUrl" in web
        or web.get("openaiUseAlphaSearch")
        or web.get("openaiUseProviderBaseUrl", True) is not True
        or not isinstance(providers, list)
        or providers[:1] != [NAME]
    ):
        return
    web["openaiUseProviderBaseUrl"] = True
    write_json(path, web, exclusive=False)


_PI_RESOLVE_OAUTH = """
import { pathToFileURL } from "node:url";
const [modules, authFile, minimum] = process.argv.slice(1);
const load = (relative) => import(pathToFileURL(modules + "/" + relative).href);
const { AuthStorage } = await load("@earendil-works/pi-coding-agent/dist/core/auth-storage.js");
const { createModels } = await load("@earendil-works/pi-ai/dist/models.js");
const { openaiCodexProvider } = await load("@earendil-works/pi-ai/dist/providers/openai-codex.js");
const models = createModels({ credentials: AuthStorage.create(authFile) });
models.setProvider(openaiCodexProvider());
await models.getAuth("openai-codex", { minOAuthValidityMs: Number(minimum) });
""".strip()


def _refresh_pi_command(config: dict, path: Path, minimum_ms: int) -> list[str]:
    # Use the same Node and pinned Pi installation as the research runtime.
    runtime = Path(config.get("runtime_env", "/missing"))
    node = shutil.which("node") or str(runtime / "bin/node")
    modules = Path(config.get("node_modules", Path(__file__).resolve().parents[3] / "node_modules"))
    if not Path(node).is_file() or not modules.is_dir():
        raise RelayError("Pi refresh runtime unavailable")
    return [
        node, "--input-type=module", "-e", _PI_RESOLVE_OAUTH,
        str(modules.resolve()), str(path), str(minimum_ms),
    ]


def _minimal_pi_refresh(path: Path, config: dict, deadline: float, minimum_ms: int) -> None:
    command = _refresh_pi_command(config, path, minimum_ms)
    environment = dict(os.environ)
    for key in ("PI_SESSION_ID", "PI_SESSION_FILE", "PI_PARENT_SESSION_ID"):
        environment.pop(key, None)
    # OAuth resolution is host-only; never expose stdout or stderr to role tools.
    with tempfile.TemporaryDirectory(prefix="pi-auth-refresh-") as cwd:
        with subprocess.Popen(
            command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        ) as child:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
    # Reread the persisted token even if the process returned an error after rotation.


def codex_auth_with_refresh(
    valid_for_seconds: int,
    auth_file: str | None = None,
    *,
    config: dict | None = None,
    deadline: float | None = None,
    on_refresh: Callable[[str, bool], None] | None = None,
) -> dict:
    """Read access credentials; once if too short, ask Pi to refresh under an account lock.

    The lock covers the native Pi process through its exit, including token rotation.
    No refresh token is inspected or sent by this module. Child output is discarded.
    """
    try:
        return codex_auth(valid_for_seconds, auth_file)
    except _CodexTokenExpiry:
        pass
    path = Path(auth_file or default_auth_file())
    path = path.expanduser().resolve()
    end = min(deadline if deadline is not None else float("inf"), time.monotonic() + 60)
    success = False
    try:
        with open(path.parent / ".harness-auth-refresh.lock", "a", opener=_private_lock) as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= end:
                        raise TimeoutError from None
                    time.sleep(min(0.05, max(0, end - time.monotonic())))
            # Another session/run may have refreshed while this caller waited for the lock.
            try:
                result = codex_auth(valid_for_seconds, str(path))
            except _CodexTokenExpiry:
                if time.monotonic() >= end:
                    raise TimeoutError from None
                # Give the resolver the same validity threshold, plus a small
                # allowance for the subprocess and re-read just after refresh.
                minimum_ms = (valid_for_seconds + 3600 + 5) * 1000
                _minimal_pi_refresh(path, config or {}, end, minimum_ms)
                result = codex_auth(valid_for_seconds, str(path))
            success = True
            return result
    except (OSError, ValueError, KeyError, TypeError, RelayError, subprocess.SubprocessError):
        raise RelayError("Codex access token expires too soon; host Pi refresh failed") from None
    finally:
        _LOG.info(
            "Pi auth refresh account=%s result=%s",
            path.parent.name, "success" if success else "failed",
        )
        if on_refresh is not None:
            on_refresh(path.parent.name, success)


def _private_lock(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def account_covers(
    auth_file: Path, deadline: float, config: dict,
    on_refresh: Callable[[str, bool], None],
) -> bool:
    """Whether this account's host access token stays valid until the run deadline."""
    try:
        codex_auth_with_refresh(
            max(1, math.ceil(deadline - time.monotonic())), str(auth_file),
            config=config, deadline=deadline, on_refresh=on_refresh,
        )
    except (OSError, ValueError, KeyError, TypeError, RelayError):
        return False
    return True


def codex_quota(error: str) -> ProviderQuota | None:
    """Recognize quota exhaustion, not generic rate limits, auth or network errors."""
    if not re.search(
        r"\bThe usage limit has been reached\b|\bYou have hit your ChatGPT usage limit\b"
        r"|\busage_limit_reached\b",
        error,
        re.IGNORECASE,
    ):
        return None
    # Pi's SSE path renders resets_at as a rounded number of minutes; its
    # WebSocket path can retain the raw provider error instead.
    reset = re.search(r'\bresets_at["\s:=>]+(\d+(?:\.\d+)?)', error)
    if reset:
        return ProviderQuota(max(0, float(reset[1]) - time.time()))
    minutes = re.search(r"Try again in ~(\d+(?:\.\d+)?) min\.", error, re.IGNORECASE)
    return ProviderQuota(float(minutes[1]) * 60 if minutes else None)


@dataclass
class _CodexAuthRefresh:
    current: dict = field(repr=False)
    auth_file: str | None
    run_deadline: float
    wait_seconds: float
    config: dict = field(default_factory=dict, repr=False)
    on_refresh: Callable[[str, bool], None] | None = field(default=None, repr=False)
    failure_message: str = (
        "Codex authentication failed; log in again or refresh this account on the host"
    )

    def matches(self, error: str) -> bool:
        return bool(
            re.search(
                r"\b(?:authentication |access |auth )?token (?:has )?expired\b"
                r"|\btoken[_-]expired\b|\b401\b|\bunauthorized\b"
                r"|\binvalid[_ -](?:access[_ -])?token\b",
                error,
                re.IGNORECASE,
            )
        )

    def reload(self, deadline: float) -> bool:
        for attempt in range(2):
            try:
                candidate = codex_auth_with_refresh(
                    max(1, math.ceil(self.run_deadline - time.monotonic())), self.auth_file,
                    config=self.config, deadline=deadline, on_refresh=self.on_refresh,
                )[NAME]
            except (OSError, ValueError, KeyError, TypeError, RelayError):
                # Do not propagate credential parser contents or paths into run logs.
                raise RelayError(self.failure_message) from None
            old = self.current[NAME]
            if candidate["access"] != old["access"] or candidate["expires"] != old["expires"]:
                return True
            if not attempt:
                time.sleep(min(self.wait_seconds, max(0, deadline - time.monotonic())))
        return False


class _CodexRun(ProviderRun):
    def __init__(
        self, config: dict, runtime_env: Path, node_modules: Path,
        condition: Condition, closed: Callable[[], bool], record: Callable[..., None],
    ):
        self._config = config
        self._runtime_env = runtime_env
        self._node_modules = node_modules
        self._condition, self._closed, self._record = condition, closed, record
        self._active_auth: Path | None = None
        self._quota_accounts: list[Path] = []
        self._quota_until: dict[Path, float] = {}
        self._quota_switches = 0
        self._quota_waits = 0
        self._quota_wait_seconds = 0.0
        self._quota_waiting: dict[str, float] = {}

    def configure(self, config: dict) -> None:
        if self._active_auth is not None:
            config["auth_file"] = str(self._active_auth)

    def restart_note(self, resources: ProviderResources) -> str | None:
        recovery = resources.recovery
        if (
            isinstance(recovery, _CodexAuthRefresh)
            and self._active_auth is not None
            and recovery.auth_file != str(self._active_auth)
        ):
            return QUOTA_RESTART_NOTE
        return None

    def after_prompt(
        self,
        resources: ProviderResources,
        error: str | None,
        deadline: float,
        fields: dict,
        retries: set[str],
    ) -> Restart | None:
        refresh = resources.recovery
        if not isinstance(refresh, _CodexAuthRefresh):
            return None
        account = Path(refresh.auth_file) if refresh.auth_file else None
        if error and (quota := codex_quota(error)) is not None:
            if account is None:
                raise RecoveryError("Provider quota recovery requires an account file")
            retries.add("quota")
            self._quota_recover(account, quota, deadline, fields)
            return Restart(QUOTA_RESTART_NOTE)
        if "quota" in retries and not error:
            self._record(
                "provider_quota", **fields, action="resume", account=account.parent.name
                if account else "",
            )
            retries.remove("quota")
        if not error or not refresh.matches(error):
            return None
        if "auth" in retries:
            self._record("provider_auth_refresh", **fields, result="retry_exhausted")
            raise RecoveryError(refresh.failure_message)
        try:
            changed = refresh.reload(deadline)
        except RelayError as cause:
            self._record("provider_auth_refresh", **fields, result="reload_failed")
            raise RecoveryError(refresh.failure_message) from cause
        if not changed:
            self._record("provider_auth_refresh", **fields, result="unchanged")
            raise RecoveryError(refresh.failure_message)

        def finished(instance_id: str | None) -> None:
            if instance_id is None:
                self._record("provider_auth_refresh", **fields, result="relaunch_failed")
            else:
                self._record(
                    "provider_auth_refresh", **fields, result="restarted",
                    new_instance_id=instance_id,
                )
                retries.add("auth")

        return Restart(AUTH_RESTART_NOTE, finished)

    def quota_stats(self) -> dict:
        with self._condition:
            waiting = sum(time.monotonic() - start for start in self._quota_waiting.values())
            return {
                "switches": self._quota_switches,
                "waits": self._quota_waits,
                "wait_seconds": round(self._quota_wait_seconds + waiting, 3),
            }

    def token_refreshed(self, account: str, success: bool) -> None:
        self._record(
            "provider_token_refresh",
            account=account,
            result="success" if success else "failed",
        )

    def _quota_recover(
        self, account: Path, quota: ProviderQuota, deadline: float, fields: dict,
    ) -> None:
        """Share exhausted-account cooldowns and the selected billing account run-wide."""
        with self._condition:
            if not self._quota_accounts:
                fallbacks = [
                    Path(p).expanduser().resolve() for p in self._config.get("auth_fallbacks", [])
                ]
                self._quota_accounts = list(dict.fromkeys([account, *fallbacks]))
            delay = (
                QUOTA_RETRY_SECONDS if quota.reset_seconds is None else max(1, quota.reset_seconds)
            )
            self._quota_until[account] = time.monotonic() + delay
            self._condition.notify_all()
            while True:
                if self._closed():
                    raise RecoveryError("Role runner closed")
                now = time.monotonic()
                if now >= deadline:
                    raise RecoveryError(
                        "Run time budget exhausted while waiting for provider quota"
                    )
                preferred = self._active_auth or account
                accounts = list(dict.fromkeys([preferred, *self._quota_accounts]))
                # Accounts whose access token cannot cover the remaining run are retried later.
                # Recovered accounts that still cannot cover the run get a fresh cooldown, so the
                # wait below never computes a non-positive timeout and spins.
                ready = []
                for candidate in accounts:
                    if self._quota_until.get(candidate, 0) > now:
                        continue
                    # Host auth may block on I/O. Let other roles keep accounting
                    # and running while this role checks a fallback.
                    self._condition.release()
                    try:
                        eligible = account_covers(
                            candidate,
                            deadline,
                            self._config
                            | {
                                "runtime_env": str(self._runtime_env),
                                "node_modules": str(self._node_modules),
                            },
                            self.token_refreshed,
                        )
                    finally:
                        self._condition.acquire()
                    if self._closed():
                        raise RecoveryError("Role runner closed")
                    checked = time.monotonic()
                    if self._quota_until.get(candidate, 0) > checked:
                        continue  # Another role hit quota while the lock was released.
                    if eligible:
                        ready.append(candidate)
                    else:
                        self._quota_until[candidate] = checked + QUOTA_RETRY_SECONDS
                now = time.monotonic()
                if now >= deadline:
                    raise RecoveryError(
                        "Run time budget exhausted while waiting for provider quota"
                    )
                # Later probes can release the lock after an earlier account was checked.
                ready = [p for p in ready if self._quota_until.get(p, 0) <= now]
                # Try unused fallbacks in order before cycling recovered accounts.
                available = next((p for p in ready if p not in self._quota_until), None)
                if available is None:
                    available = next(iter(ready), None)
                if available is not None:
                    previous = self._active_auth or account
                    self._active_auth = available
                    if previous != available:
                        self._quota_switches += 1
                        self._record(
                            "provider_quota",
                            **fields,
                            action="switch",
                            account=available.parent.name,
                        )
                    self._condition.notify_all()
                    return
                first_ready = min(self._quota_until.get(p, 0) for p in accounts)
                seconds = min(deadline, first_ready) - now
                if seconds <= 0:
                    # A cooldown expired during another account's bounded Pi refresh.
                    continue
                self._quota_waits += 1
                key = fields["instance_id"]
                self._quota_waiting[key] = now
                self._record(
                    "provider_quota",
                    **fields,
                    action="wait",
                    account=account.parent.name,
                    retry_seconds=round(seconds, 3),
                )
                try:
                    self._condition.wait_for(
                        lambda: (
                            self._closed()
                            or any(
                                self._quota_until.get(p, 0) <= time.monotonic() for p in accounts
                            )
                        ),
                        timeout=seconds,
                    )
                finally:
                    self._quota_wait_seconds += time.monotonic() - self._quota_waiting.pop(key)


def snapshot(profile: Path, output: Path, model_id: str = MODEL) -> dict:
    """Copy one model descriptor from a Pi profile and scan it for known secrets."""
    store = load_json(profile / "models-store.json")
    models = store.get(NAME, {}).get("models", [])
    candidates = [m for m in models if m.get("id") == model_id]
    if len(candidates) != 1:
        raise RelayError(
            "Expected model missing from the existing local catalog; no refresh attempted"
        )
    model = copy.deepcopy(candidates[0])
    model.pop("provider", None)
    config_path = profile / "models.json"
    if config_path.exists():
        provider = load_json(config_path).get("providers", {}).get(NAME, {})
        if set(provider) - {"modelOverrides"}:
            raise RelayError(
                "Provider has custom routing/auth; manual isolated-profile setup required"
            )
        overrides = provider.get("modelOverrides", {}).get(model_id, {})
        if set(overrides) - {"contextWindow", "maxTokens", "cost", "reasoning", "thinkingLevelMap"}:
            raise RelayError("Unsupported model override; review before snapshotting")
        model.update(overrides)
    if set(model) - MODEL_FIELDS:
        raise RelayError("Unknown model descriptor fields; review before snapshotting")
    url = urlsplit(model.get("baseUrl", ""))
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query:
        raise RelayError("Model URL must be HTTPS without embedded credentials or query")
    write_json(output, {"providers": {NAME: {"models": [model]}}})
    from ..evidence import check_secrets

    check_secrets(output)
    return {
        "provider": NAME,
        "model": model_id,
        "context_window": model.get("contextWindow"),
        "output": str(output),
        "model_called": False,
        "credentials_copied": False,
    }


class CodexProvider(Provider):
    name = NAME

    def start_run(
        self,
        config: dict,
        runtime_env: Path,
        node_modules: Path,
        condition: Condition,
        closed: Callable[[], bool],
        record: Callable[..., None],
    ) -> ProviderRun:
        return _CodexRun(config, runtime_env, node_modules, condition, closed, record)

    def normalize_role_paths(self, config: dict, absolute: Callable[[str], Path]) -> None:
        # Legacy path handling also applies when the default model uses another provider.
        for override in config.get("roles", {}).values():
            if isinstance(override.get("auth_file"), str):
                override["auth_file"] = str(absolute(override["auth_file"]))
        if "auth_file" in config:
            config["auth_file"] = str(absolute(config["auth_file"]))
        self.validate_role("default", config)
        if "auth_fallbacks" in config:
            config["auth_fallbacks"] = [str(absolute(p)) for p in config["auth_fallbacks"]]

    def validate_role(self, role: str, config: dict) -> None:
        # Fallbacks are run-wide; the legacy algorithm does not read role overrides.
        if role == "default":
            fallbacks = config.get("auth_fallbacks", [])
            if not isinstance(fallbacks, list) or any(
                not isinstance(p, str) or not p for p in fallbacks
            ):
                raise RelayError("auth_fallbacks must be a list of auth file paths")

    def secret_files(self, config: dict | None = None) -> Mapping[str, str]:
        config = config or {}
        files = dict.fromkeys((DEFAULT_AUTH_FILE, default_auth_file()), "PI_OAUTH")
        for override in ({}, *config.get("roles", {}).values()):
            effective = config | override
            if effective.get("provider") != NAME:
                continue
            if path := effective.get("auth_file"):
                files[path] = "PI_OAUTH"
            files.update(dict.fromkeys(effective.get("auth_fallbacks", []), "PI_OAUTH"))
        return files

    def builtin_model(self, node_modules: Path, model_id: str) -> dict:
        """Read Pi's bundled Codex catalog without starting Pi or reading a login."""
        catalog = node_modules / "@earendil-works/pi-ai/dist/providers/data/openai-codex.json"
        return load_json(catalog)["openai-codex-responses"][f"chat:{model_id}"]

    def acquire(
        self,
        stack: ExitStack,
        run: Path,
        private: Path,
        config: dict,
        resources: ProviderResources,
        on_refresh: Callable[[str, bool], None] | None,
    ) -> None:
        auth = run / "pi-home/auth.json"
        auth_file = Path(config.get("auth_file") or default_auth_file()).expanduser().resolve()
        run_deadline = time.monotonic() + config["run_seconds"]
        entry = codex_auth_with_refresh(
            config["run_seconds"], str(auth_file), config=config,
            deadline=run_deadline, on_refresh=on_refresh,
        )
        resources.recovery = _CodexAuthRefresh(
            entry, str(auth_file), run_deadline, AUTH_REFRESH_WAIT_SECONDS, config, on_refresh
        )
        # Register cleanup before writing: partial write failures also clear auth.
        stack.callback(write_json, auth, {}, exclusive=False)
        write_json(auth, _sandbox_auth(entry[NAME]), exclusive=False)
        # Both Pi and pi-web-access accept the full Responses path as a base URL.
        route_model(run, NAME, RESPONSES_PATH)
        _route_web_search(auth.with_name("web-search.json"))
        resources.model_socket = private / "m.sock"
        # A quota switch relaunches the role with a new auth_file and a new relay.
        # Within a launch, read the selected file for every request (including after refresh).
        stack.enter_context(ModelRelay(
            resources.model_socket, run / "logs/network.jsonl", UPSTREAM_HOST, RESPONSES_PATH,
            lambda: _access_entry(auth_file)["access"],
        ))

    def snapshot(
        self, out: Path, *, profile_dir: Path | None, model: str | None, catalog: Path | None
    ) -> dict:
        if profile_dir is None:
            raise RelayError(f"--profile-dir is required for {NAME}")
        return snapshot(profile_dir, out, model or MODEL)


PROVIDER = CodexProvider()
