"""Targeted offline launch-tool checks: no model calls or Slurm submissions."""

from __future__ import annotations

import importlib.util
import io
import json
import runpy
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest

from researchrelay.common import RelayError
from researchrelay.harness import freeze as package
from researchrelay.harness import pi_launch
from researchrelay.harness.cli import dispatch, parser
from researchrelay.harness.evaluator import EvaluatorRunner
from researchrelay.harness.task import Task, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def load_tools():
    spec = importlib.util.spec_from_file_location(
        "vec_launch_tools", ROOT / "examples/vec/launch_tools.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def test_archive_dirty_patch_and_explicit_untracked(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "new.py").write_text("added\n")
    patch = (
        b"diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-old\n+new\n"
    )

    def git(command):
        arguments = command[3:]
        if arguments[:1] == ["status"]:
            return b" M code.py\n?? new.py\n"
        if arguments[:1] == ["rev-parse"]:
            return b"abcdef\n"
        if arguments[:1] == ["archive"]:
            return archive_bytes({"code.py": b"old\n"})
        if arguments[:1] == ["diff"]:
            return patch
        if arguments[:1] == ["ls-files"]:
            return b""
        raise AssertionError(command)

    monkeypatch.setattr(package.subprocess, "check_output", git)
    with pytest.raises(RelayError, match="uncommitted"):
        package.export_source(repo, "HEAD", tmp_path / "refused/source", False, [])
    assert not (tmp_path / "refused").exists()
    source = tmp_path / "allowed/source"
    package.export_source(repo, "HEAD", source, True, [Path("new.py")])
    assert (source / "code.py").read_text() == "new\n"
    assert (source / "new.py").read_text() == "added\n"
    assert b"new.py" in (source.parent / "source.patch").read_bytes()
    assert read_json(source.parent / "validation/source.json")["patch_applied"]


def test_quick_start_outputs_do_not_block_freeze(tmp_path):
    readme = (ROOT / "README.md").read_text().replace("\\\n", " ").splitlines()
    local = (ROOT / "examples/local/README.md").read_text().replace("\\\n", " ").splitlines()
    snapshot = next(line.split() for line in readme if " model-snapshot --provider " in line)
    copy = next(line.split() for line in readme if line.startswith("cp config/harness-runtime"))
    freeze = next(line.split() for line in local if " harness freeze --template-dir " in line)
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", ".gitignore"], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Add ignore rules",
        ],
        check=True,
    )
    for name in (snapshot[snapshot.index("--out") + 1], copy[2]):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    launch = repo / freeze[freeze.index("--out") + 1]
    package.export_source(repo, "HEAD", launch / "source", False, [])
    assert subprocess.check_output([*git, "status", "--porcelain"]) == b""


def test_exact_smoke_commit_ignores_dirty_without_applying_it(tmp_path, monkeypatch):
    def git(command):
        action = command[3]
        return {
            "status": b" M code.py",
            "rev-parse": b"abc",
            "archive": archive_bytes({"code.py": b"committed"}),
        }[action]

    monkeypatch.setattr(package.subprocess, "check_output", git)
    source = tmp_path / "source"
    package.export_source(tmp_path, "abc", source, False, [], exact_commit=True)
    assert (source / "code.py").read_bytes() == b"committed"
    assert (tmp_path / "source.patch").read_bytes() == b""


def test_role_windows_are_independent_and_auth_never_opened(tmp_path):
    descriptor = {
        "providers": {"openai-codex": {"models": [{"id": "model", "contextWindow": 500000}]}}
    }
    write_json(tmp_path / "pi-models.json", descriptor)
    out = tmp_path / "out"
    out.mkdir()
    config = {
        "provider": "openai-codex",
        "model": "model",
        "snapshot": str(tmp_path / "pi-models.json"),
        "auth_file": str(tmp_path / "absent-auth.json"),
        "roles": {"planner": {"contextWindow": 250000}},
    }
    package.snapshots(config, tmp_path, out)
    assert read_json(Path(config["snapshot"])) == descriptor
    planner = read_json(Path(config["roles"]["planner"]["snapshot"]))
    assert planner["providers"]["openai-codex"]["models"][0]["contextWindow"] == 250000
    assert "contextWindow" not in config["roles"]["planner"]
    assert not (out / "absent-auth.json").exists()


def test_launch_tools_set_accepts_fallback_list_without_opening_credentials(tmp_path):
    tools = load_tools()
    config = {"provider": "openai-codex", "model": "model"}
    fallbacks = [str(tmp_path / "agent-alternate/auth.json")]
    tools.overrides(config, ["auth_fallbacks=" + json.dumps(fallbacks)])
    assert config["auth_fallbacks"] == fallbacks
    assert not Path(fallbacks[0]).exists()


def test_package_comparison_normalizes_paths(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "compare_packages", ROOT / "examples/slurm/compare_packages.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    write_json(old / "task.json", {"baseline": str(old / "baseline")})
    write_json(new / "task.json", {"baseline": str(new / "baseline")})
    (old / "code.py").write_text("same")
    (new / "code.py").write_text("same")
    assert module.compare(old, new, [(str(old), str(new))])["counts"] == {
        "identical": 1,
        "path-only": 1,
    }


def test_auth_profile_rejected_before_read(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "read_json", lambda _: pytest.fail("must not open auth.json"))
    with pytest.raises(RelayError, match="never an auth"):
        package.snapshots(
            {"provider": "x", "model": "x", "snapshot": "auth.json"}, tmp_path, tmp_path
        )


def test_dotted_overrides_and_comparison():
    config = {"roles": {"worker": {"thinking": "max"}}, "candidates": 40}
    package.overrides(
        config,
        ['roles.worker.thinking="high"', "candidates=12", "roles.worker.compaction.enabled=true"],
    )
    assert config["roles"]["worker"]["compaction"] == {"enabled": True}
    assert package.differences({"candidates": 40}, {"candidates": 12}) == [
        {"field": "candidates", "old": 40, "new": 12}
    ]
    with pytest.raises(RelayError):
        package.overrides(config, ["missing-equals"])


@pytest.fixture
def offline_package(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    environment = tmp_path / "runtime-env"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").symlink_to(sys.executable)
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# Test skill\n")
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "predict.py").write_text("public baseline")
    task = {
        "name": "toy",
        "instructions": "offline fixture",
        "inputs": {"data": str(data), "program": str(ROOT / "src/researchrelay/harness/cli.py")},
        "outputs": ["predict.py"],
        "baseline": str(baseline),
        "evaluator": {"directory": str(ROOT / "task-code"), "command": ["/bin/true"]},
    }
    write_json(tmp_path / "task.json", task)
    write_json(
        tmp_path / "pi-models.json",
        {"providers": {"openai-codex": {"models": [{"id": "toy", "contextWindow": 500000}]}}},
    )
    runtime = {
        "provider": "openai-codex",
        "model": "toy",
        "thinking": "high",
        "snapshot": str(tmp_path / "pi-models.json"),
        "runtime_env": str(environment),
        "node_modules": str(data),
        "cpus": 2,
        "max_workers": 1,
        "candidates": 3,
        "seconds": 300,
        "model_calls": 20,
        "default_tools": ["+codemode"],
        "skills": ["skill"],
        "extensions": [],
    }
    write_json(tmp_path / "runtime.json", runtime)

    def export(_repo, _commit, source, _dirty, _untracked):
        harness = source / "src/researchrelay/harness"
        harness.mkdir(parents=True)
        (harness.parent / "__init__.py").write_text("")
        (harness / "__init__.py").write_text("")
        (harness / "cli.py").write_text("# offline fixture")
        (source / "task-code").mkdir()
        (harness / "__main__.py").write_text("import sys; print('offline ' + sys.argv[1])")
        (source.parent / "source-commit.txt").write_text("fixture-commit\n")
        (source.parent / "source.patch").write_text("")
        (source.parent / "validation").mkdir()

    monkeypatch.setattr(package, "export_source", export)
    original = subprocess.run
    calls = []

    def run(command, *args, **kwargs):
        calls.append(command)
        assert command[0] != "sbatch", "freeze checks must be offline"
        return original(command, *args, **kwargs)

    monkeypatch.setattr(package.subprocess, "run", run)
    return tmp_path, calls


@pytest.mark.parametrize("override", [False, True])
def test_freeze_rejects_private_inputs_in_effective_baseline_before_copy(
    offline_package, monkeypatch, override
):
    def copy_tree(*_args):
        pytest.fail("Freeze tried to copy the baseline before checking private inputs")

    monkeypatch.setattr(package, "copy_tree", copy_tree)
    root, _ = offline_package
    baseline = root / ("override" if override else "baseline")
    baseline.mkdir(exist_ok=True)
    truth = baseline / "expected.txt"
    truth.write_text("private truth")
    path = root / "task.json"
    value = read_json(path)
    value["evaluator"]["private_inputs"] = {"expected": str(truth)}
    write_json(path, value)
    out = root / "package"
    args = parser().parse_args(
        [
            "freeze",
            "--task",
            str(path),
            "--runtime",
            str(root / "runtime.json"),
            "--repo",
            str(ROOT),
            "--out",
            str(out),
            "--allow-dirty",
            *(["--baseline", str(baseline)] if override else []),
        ]
    )
    with pytest.raises(RelayError, match="Baseline.*private"):
        dispatch(args)
    assert not (out / "task/baseline").exists()


@pytest.mark.parametrize("invalid", [False, True])
def test_frozen_launcher_validates_wall_budget_before_spawning(tmp_path, monkeypatch, invalid):
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    root = tmp_path / "runs"
    write_json(
        package_dir / "deployment.json",
        {
            "output_root": str(root),
            "run_prefix": "test",
            "python": sys.executable,
            "job_name": "test",
        },
    )
    config = {"cpus": 2, **({"seconds": "invalid"} if invalid else {})}
    write_json(package_dir / "runtime.template.json", config)
    (package_dir / "task").mkdir()
    write_json(package_dir / "task/task.json", {"outputs": ["answer.txt"]})
    monkeypatch.setattr(sys, "argv", ["launch", "--package", str(package_dir)])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("RELAY_RUN_ID", "synthetic")
    monkeypatch.setattr("signal.signal", Mock())
    output = root / "test-synthetic"

    def start(*args, **kwargs):
        (output / "run").mkdir()
        write_json(
            output / "run/result.json",
            {"status": "completed", "shutdown_confirmed": True, "delivered": True},
        )
        delivery = output / "run/delivery"
        delivery.mkdir()
        (delivery / "answer.txt").write_text("42")
        return Mock(wait=Mock(return_value=0))

    spawn = Mock(side_effect=start)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    launch = runpy.run_path(str(ROOT / "examples/slurm/launch.py"))["main"]
    if invalid:
        with pytest.raises(ValueError, match="Runtime seconds"):
            launch()
        spawn.assert_not_called()
    else:
        assert launch() == 0 and (output / "_SUCCESS").is_file()
        spawn.assert_called_once()


@pytest.mark.integration
@pytest.mark.parametrize("installed", [False, True], ids=["checkout-layout", "installed-layout"])
def test_freeze_shell_invocation_and_sealing_with_stub_cli(offline_package, monkeypatch, installed):
    root, calls = offline_package
    if installed:
        wheel = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]
        site = root / "site-packages"
        includes = wheel["targets"]["wheel"]["force-include"]
        for source, target in includes.items():
            if source.startswith("examples/slurm/"):
                destination = site / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / source, destination)
        monkeypatch.setattr(package, "__file__", str(site / "researchrelay/harness/freeze.py"))
        monkeypatch.setattr(pi_launch, "PROJECT", root)
        monkeypatch.setattr(pi_launch, "PACKAGE_ROOT", site / "researchrelay")
    out = root / "package"
    args = parser().parse_args(
        [
            "freeze",
            "--task",
            str(root / "task.json"),
            "--runtime",
            str(root / "runtime.json"),
            "--repo",
            str(ROOT),
            "--out",
            str(out),
            "--allow-dirty",
            "--account",
            "PROJ0000",
            "--partition",
            "compute",
            "--python",
            str(ROOT / ".venv/bin/python"),
            "--log-dir",
            str(root / "logs"),
            "--set",
            'roles.worker.provider="glm-local"',
            "--set",
            'roles.worker.model="glm-5.3-flash-local"',
            "--set",
            "roles.planner.contextWindow=250000",
        ]
    )
    result = dispatch(args)
    assert result["sealed"] and not result["submitted"]
    assert all(
        item["returncode"] == 0 for item in read_json(out / "validation/checks.json")["checks"]
    )
    assert "offline check" in (out / "validation/startup-check.log").read_text()
    assert "offline prepare" in (out / "validation/startup-check.log").read_text()
    assert not any(path.stat().st_mode & 0o222 for path in [out, *out.rglob("*")])
    assert read_json(out / "runtime.template.json")["skills"] == [str(root / "skill")]
    assert read_json(out / "runtime.template.json")["memory_guard"] is True
    assert (out / "task/baseline/predict.py").read_text() == "public baseline"
    task = read_json(out / "task/task.json")
    assert task["evaluator"]["directory"] == str(out / "source/task-code")
    assert task["inputs"]["program"] == str(out / "source/src/researchrelay/harness/cli.py")
    assert "contextWindow" in (out / "README.md").read_text()
    assert (out / "glm-models.json").is_file()
    deployment = read_json(out / "deployment.json")
    assert deployment["python"] == str(ROOT / ".venv/bin/python")
    assert deployment["preflights"][0][-1] == "--version"
    assert not any("glm-pi" in str(command[0]) for command in calls)
    assert read_json(out / "runtime-comparison.json")["model_differences"] == [
        {"field": "planner", "old": 500000, "new": 250000},
        {"field": "worker", "old": 500000, "new": 210000},
    ]
    assert not any(command[0] == "sbatch" for command in calls)
    # Restore only this test's temporary tree so pytest can remove it.
    for path in [out, *out.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)


@pytest.mark.parametrize("execute", [False, pytest.param(True, marks=pytest.mark.integration)])
def test_freeze_defaults_cpus_and_captures_external_scorer(offline_package, execute):
    root, _ = offline_package
    runtime = read_json(root / "runtime.json")
    del runtime["cpus"]
    write_json(root / "runtime.json", runtime)
    scorer = root / "external-evaluator"
    scorer.mkdir()
    (scorer / "score.py").write_text("# original scorer\n")
    (scorer / "run").write_text(
        '#!/bin/sh\nprintf \'{"valid":true,"score":1}\' > "$2"\n'
    )
    (scorer / "run").chmod(0o755)
    # Absolute aliases into the source must refer to the frozen copy after sealing.
    (scorer / "entry").symlink_to(scorer / "run")
    scorer.chmod(0o500)  # A scorer can come from a sealed package.
    task = read_json(root / "task.json")
    task["evaluator"].update(directory=str(scorer), command=["/inputs/evaluator/entry"])
    write_json(root / "task.json", task)
    out = root / "package"
    args = parser().parse_args([
        "freeze", "--task", str(root / "task.json"), "--runtime", str(root / "runtime.json"),
        "--repo", str(ROOT), "--out", str(out), "--allow-dirty",
        "--template-dir", str(ROOT / "examples/local"),
        "--python", sys.executable, "--log-dir", str(root / "logs"),
    ])
    try:
        dispatch(args)
        (scorer / "score.py").write_text("# changed scorer\n")
        frozen = Path(read_json(out / "task/task.json")["evaluator"]["directory"])
        assert (frozen / "score.py").read_text() == "# original scorer\n"
        assert (frozen / "run").stat().st_mode & 0o700 == 0o500
        assert (frozen / "entry").is_symlink()
        assert (frozen / "entry").resolve() == frozen / "run"
        assert read_json(out / "runtime.template.json")["cpus"] == 1
        assert read_json(out / "deployment.json")["cpus"] == 1
        if execute:
            loaded = Task.load(out / "task/task.json")
            assert loaded.baseline is not None
            runner = EvaluatorRunner(
                loaded, root / "executions", runtime_env=Path(sys.prefix), cpus=1,
                deadline=time.monotonic() + 10,
            )
            try:
                assert runner.evaluate(loaded.baseline).score == 1
            finally:
                runner.close()
    finally:
        scorer.chmod(0o700)
        for path in (out, *out.rglob("*")):
            if path.is_dir():
                path.chmod(0o700)


@pytest.mark.parametrize("case", ["external-link", "nested-output", "public-descendant"])
def test_freeze_rejects_invalid_scorer_paths(offline_package, monkeypatch, case):
    root, _ = offline_package
    scorer = root / "scorer"
    scorer.mkdir()
    path = root / "task.json"
    task = read_json(path)
    task["evaluator"]["directory"] = str(scorer)
    out = root / "package"
    if case == "external-link":
        note = root / "note.txt"
        note.write_text("author note")
        (scorer / "note").symlink_to(note)
        error = "Evaluator symlink.*outside"
    elif case == "nested-output":
        out = scorer / "package"
        error = "Package directory.*inside.*evaluator"
    else:
        public = scorer / "files"
        public.mkdir()
        task["inputs"]["data"] = str(public)
        error = "Public inputs.*overlap.*evaluator directory"
    write_json(path, task)

    if case != "external-link":
        monkeypatch.setattr(package, "export_source", Mock(side_effect=AssertionError("too late")))
    args = parser().parse_args([
        "freeze", "--task", str(path), "--runtime", str(root / "runtime.json"),
        "--repo", str(ROOT), "--out", str(out), "--allow-dirty",
        "--template-dir", str(ROOT / "examples/local"),
    ])
    try:
        with pytest.raises(RelayError, match=error):
            dispatch(args)
        assert not (out / "task/evaluator").exists()
        if case != "external-link":
            assert not out.exists()
    finally:
        for candidate in (out, *out.rglob("*")):
            if candidate.is_dir():
                candidate.chmod(0o700)


def test_freeze_accepts_public_root_alias_and_delivery_reference(offline_package):
    root, _ = offline_package
    public = root / "data"
    (public / "README.md").write_text("public notes")
    alias = root / "current-data"
    alias.symlink_to(public, target_is_directory=True)
    reference = root / "reference.txt"
    reference.write_text("development reference")
    path = root / "task.json"
    task = read_json(path)
    task["inputs"]["data"] = str(alias)
    task["evaluator"].update(
        finalize=["/bin/true"],
        private_inputs={"reference": str(reference)},
        delivery_inputs={"reference": str(reference)},
    )
    write_json(path, task)
    out = root / "package"
    args = parser().parse_args([
        "freeze", "--task", str(path), "--runtime", str(root / "runtime.json"),
        "--repo", str(ROOT), "--out", str(out), "--allow-dirty",
        "--template-dir", str(ROOT / "examples/local"),
    ])
    try:
        assert dispatch(args)["sealed"]
        frozen = read_json(out / "task/task.json")
        assert frozen["inputs"]["data"] == str(public)
        assert frozen["evaluator"]["private_inputs"] == frozen["evaluator"]["delivery_inputs"]
        assert (out / "input-texts/data/README.md").read_text() == "public notes"
    finally:
        for candidate in (out, *out.rglob("*")):
            if candidate.is_dir():
                candidate.chmod(0o700)


@pytest.mark.parametrize("provider", ["openai-codex", "glm-local"])
def test_freeze_preserves_role_snapshot_override(offline_package, provider):
    root, _ = offline_package
    out = root / "package"
    runtime_path = root / "runtime.json"
    runtime = read_json(runtime_path)
    model = "toy" if provider == "openai-codex" else "glm-5.3-flash-local"
    models = {"providers": {provider: {"models": [{"id": model, "contextWindow": 123456}]}}}
    write_json(root / "worker.json", models)
    runtime["roles"] = {"worker": {"provider": provider, "model": model, "snapshot": "worker.json"}}
    write_json(runtime_path, runtime)
    args = parser().parse_args(
        [
            "freeze",
            "--task", str(root / "task.json"),
            "--runtime", str(runtime_path),
            "--repo", str(ROOT),
            "--out", str(out),
            "--allow-dirty",
            "--account", "PROJ0000",
            "--partition", "compute",
            "--log-dir", str(root / "logs"),
            "--set", 'roles.worker.snapshot="worker.json"',
        ]
    )
    assert dispatch(args)["sealed"]
    for path in [out, *out.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)
    config = read_json(out / "runtime.template.json")
    assert read_json(Path(config["roles"]["worker"]["snapshot"])) == models
    assert read_json(out / "runtime-comparison.json")["model_differences"] == []


def test_freeze_builtin_codex_model_override(offline_package):
    root, _ = offline_package
    runtime_path = root / "runtime.json"
    runtime = read_json(runtime_path)
    model = "gpt-6.1-sol"
    catalog = Path(runtime["node_modules"]) / "@earendil-works/pi-ai/dist/providers/data"
    catalog.mkdir(parents=True)
    write_json(catalog / "openai-codex.json", {
        "openai-codex-responses": {f"chat:{model}": {"id": model, "contextWindow": 500000}},
    })
    runtime["roles"] = {"worker": {
        "model": model,
        "snapshot": {"providers": {"openai-codex": {"modelOverrides": {
            model: {"contextWindow": 100000}
        }}}},
    }}
    write_json(runtime_path, runtime)
    out = root / "package"
    args = parser().parse_args([
        "freeze", "--task", str(root / "task.json"), "--runtime", str(runtime_path),
        "--repo", str(ROOT), "--out", str(out), "--allow-dirty",
        "--template-dir", str(ROOT / "examples/local"),
        "--set", "roles.worker.contextWindow=120000",
    ])
    try:
        assert dispatch(args)["sealed"]
        assert read_json(out / "runtime-comparison.json")["model_differences"] == [
            {"field": "worker", "old": 100000, "new": 120000}
        ]
        worker = read_json(out / "runtime.template.json")["roles"]["worker"]
        codex = read_json(Path(worker["snapshot"]))["providers"]["openai-codex"]
        assert codex["modelOverrides"][model] == {"contextWindow": 120000}
    finally:
        for path in (out, *out.rglob("*")):
            if path.is_dir():
                path.chmod(0o700)


@pytest.mark.parametrize("window", [None, 230000])
@pytest.mark.parametrize("inherited_provider", [False, True])
def test_freeze_reuse_refreshes_provider_snapshots(offline_package, window, inherited_provider):
    root, _ = offline_package
    tools = load_tools()
    runtime = read_json(root / "runtime.json")
    codex_snapshot = runtime["snapshot"]
    glm_roles = ("worker", "experiment_reviewer", "finish_reviewer")
    runtime["roles"] = {
        "planner": {"provider": "openai-codex", "model": "toy", "snapshot": codex_snapshot}
    }
    if inherited_provider:
        runtime.update(provider="glm-local", model="glm-5.3-flash-local")
    for role in glm_roles:
        old = root / f"{role}-models.json"
        write_json(
            old,
            {
                "providers": {
                    "glm-local": {
                        "models": [{"id": "glm-5.3-flash-local", "contextWindow": 250000}]
                    }
                }
            },
        )
        runtime["roles"][role] = {"snapshot": str(old)}
        if not inherited_provider:
            runtime["roles"][role].update(provider="glm-local", model="glm-5.3-flash-local")
    if inherited_provider:
        runtime["snapshot"] = runtime["roles"]["worker"]["snapshot"]
    reuse = root / "old"
    reuse.mkdir()
    runtime["skills"] = [str(root / "skill")]
    write_json(reuse / "runtime.template.json", runtime)
    write_json(reuse / "deployment.json", {})
    (reuse / "task").mkdir()
    shutil.copyfile(root / "task.json", reuse / "task/task.json")
    out = root / "refreshed"
    argv = [
        "freeze",
        "--reuse",
        str(reuse),
        "--repo",
        str(ROOT),
        "--out",
        str(out),
        "--allow-dirty",
        "--account",
        "PROJ0000",
        "--partition",
        "compute",
        "--log-dir",
        str(root / "logs"),
        "--root",
        str(root),
    ]
    if window is not None:
        argv += ["--set", f"roles.worker.contextWindow={window}"]
    result = tools.freeze(tools.parser().parse_args(argv))
    assert result["sealed"] and not result["submitted"]
    config = read_json(out / "runtime.template.json")
    assert package.model_windows(config) == {
        "planner": 500000,
        "worker": window or 210000,
        "experiment_reviewer": 210000,
        "finish_reviewer": 210000,
    }
    assert read_json(Path(config["roles"]["planner"]["snapshot"])) == read_json(
        Path(codex_snapshot)
    )
    for role in glm_roles:
        assert (
            read_json(root / f"{role}-models.json")["providers"]["glm-local"]["models"][0][
                "contextWindow"
            ]
            == 250000
        )
    for path in [out, *out.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)


def test_validation_failure_keeps_logs_unsealed(tmp_path, monkeypatch):
    (tmp_path / "validation").mkdir()
    monkeypatch.setattr(
        package.subprocess,
        "run",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, "", "failed"),
    )
    template = read_json(ROOT / "examples/slurm/template.json")
    checks = package.template_checks(template, {"script": tmp_path / "job.sbatch"})
    with pytest.raises(RelayError, match="not sealed"):
        package.validate(tmp_path, checks)
    assert len(read_json(tmp_path / "validation/checks.json")["checks"]) == 2
    assert (tmp_path / "validation/startup-check.log").read_text() == "failed"


def test_inherit_slurm_settings(tmp_path):
    (tmp_path / "old.sbatch").write_text(
        "#SBATCH --account=PROJ0000\n#SBATCH --time=14:00:00\n"
        "#SBATCH --cpus-per-task=24\n#SBATCH --mem=64G\n"
    )
    assert package.slurm_settings(tmp_path) == {
        "account": "PROJ0000",
        "time": "14:00:00",
        "cpus": 24,
        "mem": "64G",
    }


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


def test_input_texts_snapshot_is_fresh_and_small(tmp_path):
    from researchrelay.harness.freeze import snapshot_input_texts

    materials = tmp_path / "T1"
    (materials / "external").mkdir(parents=True)
    (materials / "README.md").write_text("current")
    (materials / "external/notes.json").write_text("{}")
    (materials / "data.h5ad").write_text("matrix")
    (materials / "big.md").write_bytes(b"x" * (1 << 20))
    task = {"inputs": {"materials": str(materials), "external": str(materials / "external")}}
    snapshot_input_texts(task, tmp_path / "out")
    files = sorted(
        p.relative_to(tmp_path / "out").as_posix()
        for p in (tmp_path / "out").rglob("*")
        if p.is_file()
    )
    assert files == ["materials/README.md", "materials/external/notes.json"]


def test_input_texts_snapshot_keys_copies_by_input_name(tmp_path):
    inputs = {}
    for name in ("training", "reference"):
        root = tmp_path / name / "materials"
        root.mkdir(parents=True)
        (root / "README.md").write_text(name)
        inputs[name] = str(root)

    out = tmp_path / "out"
    package.snapshot_input_texts({"inputs": inputs}, out)

    assert {
        file.relative_to(out).as_posix(): file.read_text() for file in out.rglob("*.md")
    } == {"training/README.md": "training", "reference/README.md": "reference"}


def test_input_texts_snapshot_skips_links_to_private_files_and_directories(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    truth = private / "truth.json"
    truth.write_text('{"expected": 42}')
    public = tmp_path / "public"
    public.mkdir()
    (public / "README.md").write_text("public")
    (public / "truth.json").symlink_to(truth)
    (public / "extra").symlink_to(private, target_is_directory=True)
    (public / "missing.md").symlink_to(private / "missing.md")
    out = tmp_path / "out"

    package.snapshot_input_texts({"inputs": {"data": str(public)}}, out)

    assert list((out / "data").iterdir()) == [out / "data/README.md"]


@pytest.mark.parametrize("link_in_baseline", [False, True], ids=["input-root", "baseline"])
def test_freeze_rejects_public_links_that_would_be_followed(offline_package, link_in_baseline):
    root, _ = offline_package
    private = root / "private"
    private.mkdir()
    truth = private / "truth.json"
    truth.write_text('{"expected": 42}')
    task_path = root / "task.json"
    task = read_json(task_path)
    task["evaluator"]["private_inputs"] = {"truth": str(truth)}
    if link_in_baseline:
        (root / "baseline/truth.json").symlink_to(truth)
    else:
        link = root / "link"
        link.symlink_to(private, target_is_directory=True)
        task["inputs"]["data"] = str(link)
    write_json(task_path, task)
    out = root / "package"
    args = parser().parse_args([
        "freeze", "--task", str(task_path), "--runtime", str(root / "runtime.json"),
        "--repo", str(ROOT), "--out", str(out), "--allow-dirty",
    ])

    with pytest.raises(RelayError, match="symlinks" if link_in_baseline else "private"):
        dispatch(args)
    assert not out.exists()
