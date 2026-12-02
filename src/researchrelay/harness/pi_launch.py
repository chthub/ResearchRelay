"""Pi command line, read-only extension/skill mounts and per-role Pi home extras."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from ..agentbox import PROXY_URL, RestrictedMount
from ..common import RelayError, load_json, write_json

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE_ROOT.parents[1]
BUILTIN_EXTENSIONS = {"codemode", "tool_search"}
# The assembled task goes into Pi's system prompt from this read-only file.
TASK_IN_SANDBOX = "/task.md"


def role_config(config: dict, role: str | None) -> dict:
    override = config.get("roles", {}).get(role, {}) if role is not None else {}
    effective = config | override
    if "models" in override and "snapshot" not in override:
        effective.pop("snapshot", None)
    return effective


def resource_path(relative: str) -> Path:
    """Use checkout resources when available and packaged resources otherwise."""
    source = PROJECT / relative
    return source if source.exists() else PACKAGE_ROOT / relative


def _extension_mounts(config: dict) -> list[tuple[Path, str, str]]:
    """(host dir, sandbox dir, path Pi loads) for each configured extension."""
    mounts = []
    for index, item in enumerate(config["extensions"]):
        host = Path(item["mount"]).expanduser().resolve()
        inside = f"/opt/ext/{index}"
        mounts.append((host, inside, f"{inside}/{item['load']}".rstrip("/.")))
    return mounts


def web_search_config(path: Path) -> dict:
    """Load keyless settings. Web tools execute in the role sandbox."""
    value = load_json(path)
    if not isinstance(value, dict):
        raise RelayError(f"web_search_config must be an object: {path}")

    def has_credentials(item: object) -> bool:
        if isinstance(item, dict):
            for key, entry in item.items():
                field = re.sub(r"[^a-z]", "", key.lower())
                if entry and (
                    re.search(r"(apikey|apitoken|password|credential|authorization|cookie)", field)
                    or field in {"token", "headers", "searxngheaders"}
                ):
                    return True
                if has_credentials(entry):
                    return True
        elif isinstance(item, list):
            return any(has_credentials(entry) for entry in item)
        elif isinstance(item, str) and item.startswith(("https://", "http://")):
            url = urlsplit(item)
            return bool(url.username or url.password or url.query)
        return False

    if has_credentials(value):
        raise RelayError(f"web_search_config must use credential-free settings: {path}")
    return value


def install_pi_home_extras(
    pi_home: Path, agent_home: Path, config: dict, mounts: tuple[RestrictedMount, ...]
) -> None:
    """Seed a private web config and a writable LSP root over read-only servers."""
    for host, _, load in _extension_mounts(config):
        if not host.is_dir():
            raise RelayError(f"Extension directory missing: {host}")
    if config["web_search_config"]:
        web = web_search_config(Path(config["web_search_config"]).expanduser())
        if config["network"] == "logged_proxy":
            # The sandbox has no DNS: route fetches through the logging proxy explicitly and let
            # it resolve names (it only connects to public addresses).
            web["proxy"] = PROXY_URL
            web["ssrf"] = {**web.get("ssrf", {}), "trustEnvProxy": True}
        write_json(pi_home / "web-search.json", web, exclusive=False)
    if config["lsp_dir"]:
        agent_home.mkdir(parents=True, exist_ok=True)
        lsp = Path(config["lsp_dir"]).expanduser().resolve()
        local = agent_home / "lsp"
        for folder in ("logs", "pids", "cache", "registry"):
            (local / folder).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lsp / "lsp.lock.json", local / "lsp.lock.json")
        # bin/ holds absolute symlinks into lsp/packages, mounted read-only at its host path.
        if not (local / "bin").exists():
            shutil.copytree(lsp / "bin", local / "bin", symlinks=True)
        # The adapter reads lsp.json next to its state directory. Use sandbox paths only.
        roots = sorted({mount.target for mount in mounts if mount.source.is_dir()})
        lsp_config = agent_home / "lsp.json"
        lsp_config.unlink(missing_ok=True)
        write_json(lsp_config, {"additionalWorkspaceRoots": roots})


def skill_mounts(config: dict) -> list[tuple[Path, str]]:
    """(host dir, sandbox dir) for each configured skill, at /opt/skills/<directory name>."""
    mounts = [(Path(item).expanduser().resolve(), "") for item in config.get("skills", [])]
    names = [host.name for host, _ in mounts]
    if len(set(names)) != len(names):
        raise RelayError("Skill directory names must be unique")
    for host, _ in mounts:
        if not (host / "SKILL.md").is_file():
            raise RelayError(f"Skill directory without SKILL.md: {host}")
    return [(host, f"/opt/skills/{host.name}") for host, _ in mounts]


def read_only_mounts(config: dict) -> list[tuple[Path, str]]:
    mounts = [(host, inside) for host, inside, _ in _extension_mounts(config)]
    mounts.append((resource_path("pi-extensions/no-detach"), "/opt/relay/ext/no-detach"))
    rg = shutil.which("rg")
    if rg is None:
        raise RelayError("Missing agent prerequisite: rg (ripgrep)")
    mounts.append((Path(rg).resolve(strict=True), "/opt/relay/bin/rg"))
    mounts += skill_mounts(config)
    if config["lsp_dir"]:
        lsp = Path(config["lsp_dir"]).expanduser().resolve()
        mounts.append((lsp, str(lsp)))
    return mounts


def pi_args(config: dict) -> list[str]:
    return [
        "--mode",
        "rpc",
        "--provider",
        config["provider"],
        "--model",
        config["model"],
        "--thinking",
        config["thinking"],
        "--session-dir",
        "/pi/sessions",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-approve",
        "--offline",
        # Pi reads the file when the argument names one; argv then shows only the path.
        "--append-system-prompt",
        TASK_IN_SANDBOX,
        # codemode and tool_search are built-in extensions, which --no-extensions turns off;
        # load the requested ones explicitly and enable their tools.
        *(
            arg
            for tool in config["default_tools"]
            if tool.lstrip("+") in BUILTIN_EXTENSIONS
            for arg in ("-e", "builtin:" + tool.lstrip("+"))
        ),
        *(["--tools", ",".join(config["default_tools"])] if config["default_tools"] else []),
        *(arg for _, _, load in _extension_mounts(config) for arg in ("-e", load)),
        "-e",
        "/opt/relay/ext/no-detach/index.ts",
        # --no-skills stops discovery; skills named with --skill are still loaded.
        *(arg for _, inside in skill_mounts(config) for arg in ("--skill", inside)),
    ]
