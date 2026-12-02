"""VEC host-root defaults agree, without opening production inputs or running predictors.

The shared default root is the launcher's own --root default, taken from $VEC_ROOT.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/vec"


def default_root(monkeypatch) -> Path:
    monkeypatch.setenv("VEC_ROOT", "/vec-root")
    monkeypatch.syspath_prepend(str(EXAMPLE))
    launch = importlib.import_module("launch_tools")
    return launch.parser().parse_args(["freeze", "--out", "unused"]).root


@pytest.mark.parametrize("task", ["t1", "t2", "t3"])
def test_prepare_cli_defaults_to_launch_root(monkeypatch, tmp_path, task):
    root = default_root(monkeypatch)
    module = importlib.import_module(f"prepare_{task}")
    calls = []

    def prepare(root, output, *args, **kwargs):
        calls.append((root, output))
        return output / "task.json"

    monkeypatch.setattr(module, "prepare", prepare)
    output = tmp_path / task
    monkeypatch.setattr(sys, "argv", [f"prepare_{task}.py", "--out", str(output)])
    module.main()
    assert calls == [(root / "vec-agent" if task == "t1" else root, output)]


@pytest.mark.parametrize("command", ["freeze", "smoke"])
def test_launch_commands_share_root(monkeypatch, tmp_path, command):
    root = default_root(monkeypatch)
    module = importlib.import_module("launch_tools")
    args = module.parser().parse_args([command, "--out", str(tmp_path / "out")])
    assert args.root == root
    if command == "freeze":
        assert args.legacy_root is None  # Derived from --root by prepare_named_task.
