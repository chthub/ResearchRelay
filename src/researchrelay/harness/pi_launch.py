"""Pi command line, read-only extension/skill mounts and per-role Pi home extras."""

from __future__ import annotations

import shutil
from pathlib import Path

from .. import providers
from ..agentbox import PROXY_URL
from ..common import RelayError, load_json, write_json

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE_ROOT.parents[1]
DEFAULT_TOOLS = ("read", "write", "edit", "bash")
BUILTIN_EXTENSIONS = {"codemode", "tool_search"}
# The assembled task goes into Pi's system prompt from this read-only file.
TASK_IN_SANDBOX = "/task.md"


def role_config(config: dict, role: str | None) -> dict:
    override = config.get("roles", {}).get(role, {}) if role is not None else {}
    return config | override


def descriptor_model(descriptor: dict, config: dict) -> dict:
    """Get the selected model's metadata, including provider built-ins and overrides."""
    provider_name, model_id = config["provider"], config["model"]
    provider = descriptor["providers"][provider_name]
    entries = provider.get("models", [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
        for entry in entries
    ):
        raise ValueError("Invalid models list")
    matches = [entry for entry in entries if entry["id"] == model_id]
    if not matches and (plugin := providers.find(provider_name)) is not None:
        builtin = plugin.builtin_model(Path(config["node_modules"]), model_id)
        if builtin is not None:
            matches = [builtin]
    if not matches:
        raise KeyError(model_id)
    if len(matches) != 1:
        raise ValueError("Expected one selected model")
    model = matches[0] | provider.get("modelOverrides", {}).get(model_id, {})
    if model.get("api") is None and "api" in provider:
        model["api"] = provider["api"]
    return model


def resource_path(relative: str) -> Path:
    """Use checkout resources when available and packaged resources otherwise."""
    source = PROJECT / relative
    return source if source.exists() else PACKAGE_ROOT / relative


def _extension_mounts(config: dict) -> list[tuple[Path, str, str]]:
    """(host dir, sandbox dir, path Pi loads) for each configured extension."""
    mounts = []
    for index, item in enumerate(config["extensions"]):
        host = Path(item["mount"]).expanduser().resolve()
        if not host.is_dir():
            raise RelayError(f"Extension directory missing: {host}")
        inside = f"/opt/ext/{index}"
        mounts.append((host, inside, f"{inside}/{item['load']}".rstrip("/.")))
    return mounts


def install_web_config(pi_home: Path, config: dict) -> None:
    if config["web_search_config"]:
        web = load_json(Path(config["web_search_config"]).expanduser())
        if config["network"] == "logged_proxy":
            # The sandbox has no DNS: let the logging proxy resolve public hosts.
            web["proxy"] = PROXY_URL
            web["ssrf"] = {**web.get("ssrf", {}), "trustEnvProxy": True}
        write_json(pi_home / "web-search.json", web, exclusive=False)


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
