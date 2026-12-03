"""Offline checks of the VEC launch wrapper."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from researchrelay.common import RelayError
from researchrelay.harness.task import read_json

ROOT = Path(__file__).resolve().parents[2]


def load_tools():
    spec = importlib.util.spec_from_file_location(
        "vec_launch_tools", ROOT / "examples/vec/launch_tools.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launch_tools_set_accepts_fallback_list_without_opening_credentials(tmp_path):
    tools = load_tools()
    config = {"provider": "openai-codex", "model": "model"}
    fallbacks = [str(tmp_path / "agent-alternate/auth.json")]
    tools.overrides(config, ["auth_fallbacks=" + json.dumps(fallbacks)])
    assert config["auth_fallbacks"] == fallbacks
    assert not Path(fallbacks[0]).exists()


def test_smoke_public_stages_and_no_launch(tmp_path, monkeypatch):
    tools = load_tools()
    repo = tmp_path / "repo"
    fixture = repo / "tests/fixtures"
    fixture.mkdir(parents=True)
    shutil_copy = shutil.copyfile
    shutil_copy(ROOT / "tests/fixtures/t2-fast-task.json", fixture / "t2-fast-task.json")
    public = tmp_path / "task-inputs/T2-research"
    (public / "data").mkdir(parents=True)
    (public / "panel").mkdir()
    (tmp_path / "task-inputs/share").mkdir()
    for stage in ("E7.25", "E8.0", "E8.75", "E9.5"):
        (public / f"data/{stage}.h5ad").write_text(stage)
    environment = tmp_path / "vec-agent"
    (environment / "envs/experiment/bin").mkdir(parents=True)
    (environment / "envs/experiment/bin/python").symlink_to(sys.executable)
    (environment / "node_modules").mkdir()
    skill = environment / "agent-skills/paper-lookup"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Synthetic skill\n")

    def export(_repo, _commit, out, *_args, **kwargs):
        assert kwargs["exact_commit"]
        (out / "tests/fixtures").mkdir(parents=True)
        shutil_copy(fixture / "t2-fast-task.json", out / "tests/fixtures/t2-fast-task.json")
        (out / "examples/vec").mkdir(parents=True)

    monkeypatch.setattr(tools, "export_source", export)
    monkeypatch.setattr(tools.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not launch"))
    out = tmp_path / "smoke"
    args = tools.parser().parse_args(
        [
            "smoke", "--out", str(out), "--root", str(tmp_path), "--repo", str(repo),
            "--cpus", "1", "--set", "web_search_config=null",
        ]
    )
    result = tools.prepare_smoke(args)
    assert not result["started"]
    task = read_json(out / "task.json")
    assert task["inputs"]["heart_reference"].endswith("E8.75.h5ad")
    assert (out / "public-standin-truth/embryo_truth.h5ad").read_text() == "E8.0"
    assert (out / "public-standin-truth/heart_truth.h5ad").read_text() == "E9.5"
    assert "-val" not in str(task["evaluator"])
    config = read_json(out / "runtime.json")
    assert config["provider"] == "glm-local" and config["candidates"] == 1
    assert [Path(extension["mount"]).name for extension in config["extensions"]] == [
        "npm", "pi-async-bash",
    ]
    assert "taskset -c" in result["run_command"] and "nohup" in result["run_command"]
    assert " audit --run " in result["audit_command"]
    assert not (out / "run").exists()


@pytest.mark.parametrize("name", ["t1", "t2", "t3"])
def test_named_task_uses_existing_prepare_defaults(tmp_path, monkeypatch, name):
    tools = load_tools()
    calls = []
    monkeypatch.setattr(tools.subprocess, "run", lambda command, **_: calls.append(command))
    args = tools.parser().parse_args(
        ["freeze", "--task", name, "--root", str(tmp_path), "--out", str(tmp_path / "out")]
    )
    tools.prepare_named_task(args, tmp_path)
    assert calls[0][2].endswith(f"prepare_{name}.py")
    assert ("--legacy-root" in calls[0]) == (name == "t1")
    assert ("--research" in calls[0]) == (name != "t1")
    assert args.task == tmp_path / "task/task.json"


def test_smoke_cpu_bounds(tmp_path):
    tools = load_tools()
    args = tools.parser().parse_args(
        ["smoke", "--out", str(tmp_path / "smoke"), "--root", str(tmp_path), "--cpus", "9"]
    )
    with pytest.raises(RelayError, match="CPU limit"):
        tools.prepare_smoke(args)


def test_named_task_with_reuse_still_regenerates_contract(tmp_path, monkeypatch):
    tools = load_tools()
    calls = []
    monkeypatch.setattr(tools.subprocess, "run", lambda command, **_: calls.append(command))
    args = tools.parser().parse_args(
        [
            "freeze",
            "--task",
            "t1",
            "--reuse",
            str(tmp_path),
            "--root",
            str(tmp_path),
            "--out",
            str(tmp_path / "next"),
        ]
    )
    tools.prepare_named_task(args, tmp_path)
    assert calls and calls[0][2].endswith("prepare_t1.py")
    assert args.task == tmp_path / "task/task.json" and args.run_prefix == "t1"
