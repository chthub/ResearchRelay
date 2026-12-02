"""Continuation time extensions preserve the frozen runtime's original seconds."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_harness_cli import runtime as runtime
from test_harness_engine import EXAMPLE, FakeEvaluator, ScriptedAgents
from test_harness_resume import source_run

from researchrelay.common import RelayError
from researchrelay.harness import agents, cli, evaluator
from researchrelay.harness.builtin_audit import audit
from researchrelay.harness.engine import Harness
from researchrelay.harness.resume import load_resume
from researchrelay.harness.runtime import runtime_config


def update_state(source, **fields):
    path = source / "result.json"
    state = json.loads(path.read_text()) | fields
    path.write_text(json.dumps(state))
    return state


@pytest.mark.parametrize("elapsed", [99, 100, 110])
def test_extension_allows_elapsed_at_or_over_original_limit(tmp_path, elapsed):
    source, task, config, limits = source_run(tmp_path)
    update_state(source, elapsed_seconds=elapsed)
    original = (source / "result.json").read_bytes()
    resume = load_resume(source, task, config, limits, extra_seconds=20)
    assert resume.effective_seconds(limits) == 120
    assert f"remaining: {120 - elapsed}s" in resume.plan(limits)
    assert config["seconds"] == limits.seconds == 100
    assert resume.state["time_extensions"][0]["seconds"] == 20
    assert resume.state["time_extensions"][0]["timestamp"].endswith("+00:00")
    assert (source / "result.json").read_bytes() == original


def test_extension_does_not_relax_runtime_comparison_or_other_budgets(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    with pytest.raises(RelayError, match="configuration and total budgets"):
        load_resume(source, task, config | {"seconds": 120}, limits, extra_seconds=20)
    update_state(source, model_calls=limits.model_calls)
    with pytest.raises(RelayError, match="exhausted"):
        load_resume(source, task, config, limits, extra_seconds=20)
    update_state(source, model_calls=3, elapsed_seconds=120)
    with pytest.raises(RelayError, match="exhausted"):
        load_resume(source, task, config, limits, extra_seconds=20)


def test_engine_persists_extension_event_and_inherits_next_resume(tmp_path):
    source, task, config, limits = source_run(tmp_path)
    resume = load_resume(source, task, config, limits, extra_seconds=20)
    backend = ScriptedAgents(answers=(42,))
    backend.model_calls = resume.model_calls
    output = tmp_path / "continued"
    result = Harness(
        task,
        output,
        agents=backend,
        evaluator=FakeEvaluator(),
        limits=limits,
        deadline=time.monotonic() + resume.effective_seconds(limits) - resume.elapsed,
    ).run(resume=resume)
    assert result["status"] == "completed"
    assert result["original_seconds"] == 100 and result["effective_seconds"] == 120
    assert (
        json.loads((output / "state.json").read_text())["time_extensions"]
        == result["time_extensions"]
    )
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    extended = [event for event in events if event["type"] == "time_budget_extended"]
    assert len(extended) == 1 and extended[0]["seconds"] == 20
    assert extended[0]["effective_seconds"] == 120
    report = audit(output, tmp_path / "audit")
    assert report["accounting"]["active_time_budget_seconds"] == 120
    assert report["accounting"]["time_extensions"] == result["time_extensions"]
    # Simulate another closure before delivery, retaining the first extension's record.
    shutil.rmtree(output / "delivery")
    update_state(output, status="interrupted", selection=None, delivered=False, elapsed_seconds=125)
    (output / "runtime-config.json").write_text(json.dumps(config))
    (output / "task-view.json").write_text(json.dumps(task.public_view()))
    (output / "evaluation-contract.json").write_text(json.dumps(task.evaluation_contract()))
    second = load_resume(output, task, config, limits, extra_seconds=30)
    assert second.effective_seconds(limits) == 150
    assert [item["seconds"] for item in second.state["time_extensions"]] == [20, 30]
    assert second.state["time_extensions"][0] == resume.state["time_extensions"][0]
    update_state(output, elapsed_seconds=115)
    inherited = load_resume(output, task, config, limits)
    assert inherited.effective_seconds(limits) == 120 and inherited.extra_seconds == 0


def test_cli_uses_effective_deadline_for_agents_evaluator_engine(tmp_path, monkeypatch):
    source, task, config, limits = source_run(tmp_path)
    update_state(source, elapsed_seconds=110)
    config |= {
        "cpus": 1,
        "runtime_env": "/fake",
        "node_modules": "/fake",
        "memory_guard": False,
        "provider": "openai-codex",
        "model": "fake",
        "thinking": "high",
    }
    (source / "runtime-config.json").write_text(json.dumps(config))
    monkeypatch.setattr(cli, "runtime_config", lambda *_args, **_kwargs: (config, limits))
    deadlines = []

    def resource(*_args, **kwargs):
        deadlines.append(kwargs["deadline"])
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(agents, "PiAgents", resource)
    monkeypatch.setattr(evaluator, "EvaluatorRunner", resource)

    def run(harness, *, resume):
        deadlines.append(harness.deadline)
        return {"effective_seconds": resume.effective_seconds(harness.limits)}

    monkeypatch.setattr(Harness, "run", run)
    args = cli.parser().parse_args(
        [
            "run",
            "--task",
            str(EXAMPLE),
            "--runtime",
            str(source / "runtime-config.json"),
            "--resume-from",
            str(source),
            "--extra-seconds",
            "20",
            "--out",
            str(tmp_path / "next"),
            "--approve",
        ]
    )
    before = time.monotonic()
    assert cli.dispatch(args) == {"effective_seconds": 120}
    assert len(deadlines) == 3 and all(before + 9 <= end <= before + 11 for end in deadlines)
    assert json.loads((tmp_path / "next/runtime-config.json").read_text())["seconds"] == 100
    assert "| Budget | 120s;" in (tmp_path / "next/run-plan.md").read_text()


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_cli_rejects_nonpositive_or_noninteger_extra_seconds(runtime, value):
    with pytest.raises(SystemExit):
        cli.parser().parse_args(
            ["prepare", "--task", str(EXAMPLE), "--runtime", str(runtime), "--extra-seconds", value]
        )


def test_extra_seconds_requires_resume(runtime):
    args = cli.parser().parse_args(
        [
            "prepare",
            "--task",
            str(EXAMPLE),
            "--runtime",
            str(runtime),
            "--extra-seconds",
            "10",
        ]
    )
    with pytest.raises(RelayError, match="requires --resume-from"):
        cli.dispatch(args)


@pytest.mark.integration
def test_launcher_startup_check_forwards_extra_seconds_offline(tmp_path, runtime):
    source, task, _, _ = source_run(tmp_path)
    config, _ = runtime_config(runtime, check_allocation=False)
    (source / "runtime-config.json").write_text(json.dumps(config))
    update_state(source, elapsed_seconds=25)
    package = tmp_path / "package"
    (package / "task").mkdir(parents=True)
    # The sum example uses task-relative paths; point to the original public fixture.
    (package / "task/task.json").symlink_to(EXAMPLE)
    (package / "runtime.template.json").write_text(json.dumps(config))
    (package / "deployment.json").write_text(json.dumps({"python": sys.executable}))
    root = Path(__file__).parents[1]
    (package / "source").symlink_to(root, target_is_directory=True)
    slurm = root / "src/researchrelay/deploy/slurm"
    shutil.copyfile(slurm / "launch.py", package / "launch.py")
    template = (slurm / "slurm.sbatch.in").read_text()
    assert '"${LAUNCH_DIR}/launch.py" "$@"' in template
    command = [
        sys.executable,
        "-B",
        str(package / "launch.py"),
        "--startup-check",
        "--resume-from",
        str(source),
        "--extra-seconds",
        "20",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "remaining: 15s" in result.stdout
    assert "model_calls=0 scorer_calls=0" in result.stdout
    assert not (package / "run").exists() and not (source / "events.jsonl").exists()
    invalid = subprocess.run(
        command[:4] + ["--extra-seconds", "20"], capture_output=True, text=True, timeout=15
    )
    assert invalid.returncode == 2 and "requires --resume-from" in invalid.stderr
