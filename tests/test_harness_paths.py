"""Filesystem metadata records only mounts, not provider env or model commands."""

import json
from pathlib import Path

import pytest

from researchrelay.agentbox import RestrictedMount
from researchrelay.common import RelayError
from researchrelay.harness import pi_launch
from researchrelay.harness.agents import _mount_paths


def test_mount_snapshot_includes_permissions_overrides_and_temporary_roots():
    paths = _mount_paths(
        [
            "taskset",
            "--cpu-list",
            "0",
            "bwrap",
            "--unshare-user",
            "--ro-bind",
            "/public/data",
            "/inputs/data/train",
            "--ro-bind",
            "/private/host/request.jsonl",
            "/materials/host/request.jsonl",
            "--ro-bind",
            "/runtime/harness-accounting",
            "/opt/harness/harness-accounting",
            "--bind",
            "/worker",
            "/work",
            "--bind",
            "/profile",
            "/pi",
            "--ro-bind",
            "/profile/auth.json",
            "/pi/auth.json",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--dir",
            "/home/agent",
            "--symlink",
            "usr/bin",
            "/bin",
            "--setenv",
            "PRIVATE_TOKEN",
            "--ro-bind",
            "--",
            "/opt/node/bin/node",
            "--ro-bind",
            "not-a-mount",
            "/do-not-record",
        ]
    )
    by_target = {p["target"]: p for p in paths}
    assert by_target["/"]["mode"] == "ro"
    assert by_target["/inputs/data/train"]["source"] == "/public/data"
    assert by_target["/opt/harness/harness-accounting"]["mode"] == "ro"
    assert {p for p in by_target if p.startswith("/materials/host/")} == {
        "/materials/host/request.jsonl"
    }
    assert by_target["/work"]["mode"] == by_target["/pi"]["mode"] == "rw"
    assert by_target["/pi/auth.json"]["mode"] == "ro"
    assert by_target["/tmp"]["kind"] == "tmpfs"
    assert by_target["/proc"]["kind"] == "proc"
    assert by_target["/dev"]["kind"] == "dev"
    assert by_target["/bin"]["kind"] == "link"
    assert "/do-not-record" not in by_target
    assert "PRIVATE_TOKEN" not in str(paths)


def test_skills_are_mounted_read_only_and_loaded(tmp_path):
    skill = tmp_path / "paper-lookup"
    skill.mkdir()
    config = {"extensions": [], "lsp_dir": None, "default_tools": [], "skills": [str(skill)]}
    config |= {"provider": "glm-local", "model": "m", "thinking": "high"}
    with pytest.raises(RelayError, match="SKILL.md"):
        pi_launch.read_only_mounts(config)
    (skill / "SKILL.md").write_text("---\nname: paper-lookup\n---\n")
    assert (skill.resolve(), "/opt/skills/paper-lookup") in pi_launch.read_only_mounts(config)
    args = pi_launch.pi_args(config)
    assert args[args.index("--skill") + 1] == "/opt/skills/paper-lookup"
    assert "--no-skills" in args


def test_lsp_config_uses_only_sandbox_directory_mounts(tmp_path):
    lsp = tmp_path / "host" / "lsp"
    (lsp / "bin").mkdir(parents=True)
    (lsp / "lsp.lock.json").write_text("{}")
    user_config = lsp.parent / "lsp.json"
    user_config.write_text('{"warmup": false}')
    reference = tmp_path / "reference"
    reference.mkdir()
    notes = tmp_path / "notes.txt"
    notes.touch()
    mounts = (
        RestrictedMount(reference, "/materials/reference"),
        RestrictedMount(notes, "/inputs/data/notes"),
        RestrictedMount(reference, "/inputs/data/source"),
    )
    home = tmp_path / "role"
    agent_home = home / "home/.pi/agent"

    pi_launch.install_pi_home_extras(
        home, agent_home, {"extensions": [], "web_search_config": None, "lsp_dir": str(lsp)}, mounts
    )

    assert json.loads((agent_home / "lsp.json").read_text()) == {
        "additionalWorkspaceRoots": ["/inputs/data/source", "/materials/reference"]
    }
    assert user_config.read_text() == '{"warmup": false}'


def test_rg_mount_resolves_only_the_executable(tmp_path, monkeypatch):
    binary = tmp_path / "tools" / "rg"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\nexit 0\n")
    alias = tmp_path / "rg"
    alias.symlink_to(binary)
    monkeypatch.setattr(pi_launch.shutil, "which", lambda name: str(alias))
    config = {"extensions": [], "lsp_dir": None}
    assert (binary, "/opt/relay/bin/rg") in pi_launch.read_only_mounts(config)
    monkeypatch.setattr(pi_launch.shutil, "which", lambda name: None)
    with pytest.raises(RelayError, match="Missing agent prerequisite: rg"):
        pi_launch.read_only_mounts(config)


def test_task_goes_into_system_prompt_and_no_detach_is_always_loaded(tmp_path):
    config = {"extensions": [], "lsp_dir": None, "default_tools": []}
    config |= {"provider": "glm-local", "model": "m", "thinking": "high"}
    args = pi_launch.pi_args(config)
    assert args[args.index("--append-system-prompt") + 1] == pi_launch.TASK_IN_SANDBOX == "/task.md"
    assert args[args.index("-e") + 1] == "/opt/relay/ext/no-detach/index.ts"
    mounts = pi_launch.read_only_mounts(config)
    extension = Path(__file__).parents[1] / "pi-extensions/no-detach"
    assert (extension, "/opt/relay/ext/no-detach") in mounts
    assert (extension / "index.ts").is_file()
