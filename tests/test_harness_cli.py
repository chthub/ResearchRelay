"""Generic entry points keep offline preparation separate from execution."""

import json
import shutil
import signal
import sys
from pathlib import Path

import pytest
from test_harness_engine import FakeEvaluator, ScriptedAgents

from researchrelay import cli as public_cli
from researchrelay.common import RelayError
from researchrelay.harness import cli
from researchrelay.harness.runtime import runtime_config
from researchrelay.harness.task import RESPONSE_FIELDS, Evaluation
from researchrelay.providers import claude

EXAMPLE = Path(__file__).parents[1] / "tests/fixtures/sum/task.json"


@pytest.fixture
def runtime(tmp_path):
    models = tmp_path / "models.json"
    models.write_text(json.dumps({
        "providers": {"openai-codex": {"models": [{"id": "example-model"}]}}
    }))
    environment, node_modules = tmp_path / "python", tmp_path / "node_modules"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").symlink_to(sys.executable)
    node_modules.mkdir()
    path = tmp_path / "runtime.json"
    path.write_text(
        json.dumps(
            {
                "provider": "openai-codex",
                "model": "example-model",
                "thinking": "high",
                "snapshot": "models.json",
                "runtime_env": "python",
                "node_modules": "node_modules",
                "auth_file": "missing-auth-is-not-read-during-prepare.json",
                "seconds": 20,
                "candidates": 2,
                "model_calls": 10,
                "cpus": 1,
            }
        )
    )
    return path


def test_check_accepts_inline_role_descriptor(runtime):
    config = json.loads(runtime.read_text())
    descriptor = {"providers": {"openai-codex": {"models": [{"id": "worker-model"}]}}}
    config["roles"] = {"worker": {"model": "worker-model", "snapshot": descriptor}}
    runtime.write_text(json.dumps(config))
    loaded, _ = runtime_config(runtime)
    assert loaded["roles"]["worker"]["snapshot"] == descriptor


def test_check_loads_web_config_with_headers(runtime):
    config = json.loads(runtime.read_text())
    config["roles"] = {"worker": {"web_search_config": "web.json"}}
    runtime.write_text(json.dumps(config))
    web = runtime.parent / "web.json"
    web.write_text(json.dumps({"searxng": {
        "baseUrl": "https://example.invalid",
        "headers": {"User-Agent": "offline-test"},
    }}))
    loaded, _ = runtime_config(runtime)
    assert loaded["roles"]["worker"]["web_search_config"] == str(web)


def test_check_rejects_numeric_role_thinking(runtime):
    config = json.loads(runtime.read_text())
    config["roles"] = {"worker": {"thinking": 4}}
    runtime.write_text(json.dumps(config))
    with pytest.raises(RelayError, match=r"roles\.worker\.thinking"):
        runtime_config(runtime)


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "not-in-pi"])
def test_check_validates_codex_model_override_against_pi_catalog(runtime, model):
    config = json.loads(runtime.read_text())
    config["model"] = model
    runtime.write_text(json.dumps(config))
    catalog = (
        runtime.parent / "node_modules"
        / "@earendil-works/pi-ai/dist/providers/data/openai-codex.json"
    )
    catalog.parent.mkdir(parents=True)
    catalog.write_text(json.dumps({"openai-codex-responses": {
        "chat:gpt-6.1-sol": {"id": "gpt-6.1-sol", "type": "chat", "contextWindow": 500000}
    }}))
    (runtime.parent / "models.json").write_text(json.dumps({
        "providers": {"openai-codex": {"modelOverrides": {model: {"contextWindow": 100000}}}}
    }))
    if model == "not-in-pi":
        with pytest.raises(RelayError, match="valid model descriptor"):
            runtime_config(runtime)
    else:
        loaded, _ = runtime_config(runtime)
        assert loaded["model"] == model


def test_check_requires_only_task_io_and_evaluator():
    args = cli.parser().parse_args(["check", "--task", str(EXAMPLE)])
    assert cli.dispatch(args) == {
        "task": "sum",
        "task_valid": True,
        "model_calls": 0,
        "scorer_calls": 0,
    }


@pytest.mark.parametrize("reported", [[], ["absolute_error", "missing"], ["error"]])
def test_check_requires_two_reported_baseline_values(tmp_path, monkeypatch, reported):
    from researchrelay.harness.evaluator import EvaluatorRunner

    package = tmp_path / "task"
    shutil.copytree(EXAMPLE.parent, package)
    baseline = package / "baseline"
    baseline.mkdir()
    (baseline / "answer.txt").write_text("42")
    task = package / "task.json"
    task.write_text(json.dumps({
        **json.loads(task.read_text()), "baseline": "baseline", "report_metrics": reported,
    }))
    calls = []

    def score(self, candidate, *, experiment):
        calls.append(experiment)
        assert candidate == baseline
        return Evaluation(True, 0, metrics={"absolute_error": 0, "error": {"a": 0, "b": 1}})

    monkeypatch.setattr(EvaluatorRunner, "evaluate", score)
    args = cli.parser().parse_args(["check", "--task", str(task)])
    if not reported:
        with pytest.raises(RelayError, match="at least two reported metrics"):
            cli.dispatch(args)
        assert not calls
    elif "missing" in reported:
        with pytest.raises(RelayError, match="missing reported metric: missing"):
            cli.dispatch(args)
        assert calls == [0]
    else:
        assert cli.dispatch(args)["scorer_calls"] == 1 and calls == [0]


@pytest.mark.parametrize("command", ["check", "prepare", "run"])
@pytest.mark.parametrize("role_override", [False, True])
@pytest.mark.parametrize("entrypoint", [public_cli, cli], ids=["researchrelay", "harness"])
def test_cli_reports_missing_model_descriptor(
    runtime, monkeypatch, capsys, command, role_override, entrypoint
):
    config = json.loads(runtime.read_text())
    missing = runtime.parent / "missing-models.json"
    if role_override:
        config["roles"] = {"worker": {"snapshot": missing.name}}
    else:
        config["snapshot"] = missing.name
    runtime.write_text(json.dumps(config))
    argv = ["researchrelay", "harness"] if entrypoint is public_cli else ["harness"]
    argv += [command, "--task", str(EXAMPLE), "--runtime", str(runtime)]
    if command == "run":
        argv += ["--out", str(runtime.parent / "run")]
    monkeypatch.setattr(sys, "argv", argv)
    assert entrypoint.main() == 2
    message = capsys.readouterr().err
    assert str(missing) in message
    assert ("roles.worker.snapshot" if role_override else "snapshot") in message


@pytest.mark.parametrize("command", ["check", "prepare"])
@pytest.mark.parametrize(
    ("change", "key", "location"),
    [
        ("corrupt", "snapshot", "models.json"),
        ("wrong_shape", "snapshot", "models.json"),
        ("no_python", "runtime_env", "python/bin/python"),
        ("missing_skill", "roles.worker.skills", "missing-skill"),
        ("tools_string", "default_tools", "runtime.json"),
        ("corrupt_web", "web_search_config", "web.json"),
        ("typo_role", "roles.wroker", "runtime.json"),
    ],
)
def test_offline_runtime_errors_name_key_and_path(runtime, command, change, key, location):
    config = json.loads(runtime.read_text())
    if change in {"corrupt", "wrong_shape"}:
        (runtime.parent / "models.json").write_text(
            "invalid {" if change == "corrupt" else '{"providers": []}'
        )
    elif change == "no_python":
        (runtime.parent / "python/bin/python").unlink()
    elif change == "missing_skill":
        config["roles"] = {"worker": {"skills": ["missing-skill"]}}
    elif change == "tools_string":
        config["default_tools"] = "bash,read"
    elif change == "typo_role":
        config["roles"] = {"wroker": {}}
    elif change == "corrupt_web":
        config["web_search_config"] = "web.json"
        (runtime.parent / "web.json").write_text("{")
    runtime.write_text(json.dumps(config))
    args = cli.parser().parse_args([command, "--task", str(EXAMPLE), "--runtime", str(runtime)])
    with pytest.raises(RelayError) as caught:
        cli.dispatch(args)
    assert key in str(caught.value) and str(runtime.parent / location) in str(caught.value)


@pytest.mark.parametrize("command", ["check", "prepare"])
@pytest.mark.parametrize(
    ("override", "message"),
    [({"provider": "typo"}, "worker.*typo"), ({"model": ""}, "worker.*explicit model")],
)
def test_offline_commands_reject_invalid_role_overrides(runtime, command, override, message):
    config = json.loads(runtime.read_text())
    config["roles"] = {"worker": override}
    runtime.write_text(json.dumps(config))
    args = cli.parser().parse_args([command, "--task", str(EXAMPLE), "--runtime", str(runtime)])
    with pytest.raises(RelayError, match=message):
        cli.dispatch(args)


@pytest.mark.parametrize("error_class", [FileNotFoundError, NotADirectoryError, PermissionError])
def test_cli_reports_only_path_from_path_error(monkeypatch, capsys, error_class):
    def fail(_args):
        raise error_class(1, "do not print this message", "descriptor.json")

    monkeypatch.setattr(sys, "argv", ["researchrelay", "doctor"])
    monkeypatch.setattr(public_cli, "dispatch", fail)
    assert public_cli.main() == 2
    assert capsys.readouterr().err == f"ERROR: {error_class.__name__}: 'descriptor.json'\n"


def test_prepare_reports_models_roles_mounts_and_baseline_without_credentials(runtime):
    args = cli.parser().parse_args(["prepare", "--task", str(EXAMPLE), "--runtime", str(runtime)])
    plan = cli.dispatch(args)["plan"]
    assert "example-model" in plan and "high" in plan
    assert all(role in plan for role in RESPONSE_FIELDS)
    assert "Evaluator only" in plan and "Scorer code only" in plan
    assert "Baseline | none" in plan
    assert "10 provider calls" in plan
    assert "Parallel assumption limit | 1" in plan
    assert "Worker repair retries | 1 per assumption" in plan
    assert runtime_config(runtime)[0]["max_worker_retries"] == 1
    assert runtime_config(runtime)[0]["memory_guard"] is True
    assert "GPU jobs" not in plan and "run_gpu" not in plan


def test_gpu_runtime_check_and_prepare_are_offline(runtime):
    config = json.loads(runtime.read_text())
    config["gpu"] = {
        "backend": "slurm",
        "max_gpus_per_job": 1,
        "max_minutes_per_job": 30,
        "max_running_jobs_per_experiment": 1,
        "max_jobs_per_experiment": 8,
        "max_gpu_hours": 40,
        "slurm": {
            "account": "project",
            "partition": "batch",
            "gpu_type": "a100",
            "cpus_per_gpu": 32,
            "memory_per_gpu": "80G",
        },
    }
    runtime.write_text(json.dumps(config))
    args = ["--task", str(EXAMPLE), "--runtime", str(runtime)]
    assert cli.dispatch(cli.parser().parse_args(["check", *args]))["task_valid"]
    plan = cli.dispatch(cli.parser().parse_args(["prepare", *args]))["plan"]
    assert "max_gpu_hours=40" in plan and "memory_per_gpu=80G" in plan
    roles = [line for line in plan.splitlines() if "run_gpu" in line]
    assert len(roles) == 1 and roles[0].startswith("| worker |")
    optional = ("max_running_jobs_per_experiment", "max_jobs_per_experiment", "max_gpu_hours")
    for key in optional:
        del config["gpu"][key]
    runtime.write_text(json.dumps(config))
    assert cli.dispatch(cli.parser().parse_args(["check", *args]))["task_valid"]
    plan = cli.dispatch(cli.parser().parse_args(["prepare", *args]))["plan"]
    gpu_row = next(line for line in plan.splitlines() if line.startswith("| GPU jobs |"))
    assert all(key not in gpu_row for key in optional)
    assert "None" not in gpu_row
    assert "max_gpus_per_job=1" in gpu_row and "max_minutes_per_job=30" in gpu_row


@pytest.mark.parametrize(
    ("model", "supported"),
    [
        (claude.MODEL, ("off", "low", "medium", "high", "xhigh", "max")),
        ("claude-opus-5-5", ("low", "medium", "high", "xhigh", "max")),
        ("claude-fable-5-1", ("minimal", "low", "medium", "high", "xhigh", "max")),
        ("claude-fable-5-2", ("minimal", "low", "medium", "high", "xhigh", "max")),
    ],
)
@pytest.mark.parametrize("thinking", ["off", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_offline_commands_validate_anthropic_thinking(runtime, model, supported, thinking):
    if not claude.CATALOG.is_file():
        pytest.skip("Pi Anthropic catalog missing")
    config = json.loads(runtime.read_text())
    snapshot = runtime.parent / "planner.json"
    claude.snapshot(claude.CATALOG, snapshot, model)
    config["roles"] = {
        "planner": {
            "provider": claude.NAME,
            "model": model,
            "snapshot": snapshot.name,
            "thinking": thinking,
        },
    }
    runtime.write_text(json.dumps(config))

    for command in ("check", "prepare"):
        args = cli.parser().parse_args([command, "--task", str(EXAMPLE), "--runtime", str(runtime)])
        if thinking not in supported:
            with pytest.raises(RelayError, match=f"planner: {model} does not support.*{thinking}"):
                cli.dispatch(args)
        else:
            result = cli.dispatch(args)
            if command == "prepare":
                assert f"| planner | anthropic/{model}; {thinking};" in result["plan"]
                assert "| worker | openai-codex/example-model;" in result["plan"]
            else:
                assert result["model_calls"] == 0


@pytest.mark.parametrize("mode", [None, "rolling", "invalid"])
def test_runtime_planner_mode(runtime, mode):
    config = json.loads(runtime.read_text())
    if mode is not None:
        config["planner_mode"] = mode
    runtime.write_text(json.dumps(config))
    if mode == "invalid":
        with pytest.raises(RelayError, match="planner_mode"):
            runtime_config(runtime)
    else:
        assert runtime_config(runtime)[1].planner_mode == (mode or "batch")


def test_fallback_accounts_resolve_without_reading_and_plan_uses_directory_names(runtime):
    config = json.loads(runtime.read_text())
    config["auth_file"] = "private-primary/agent-main/auth.json"
    config["auth_fallbacks"] = ["private-fallback/agent-alternate/auth.json"]
    runtime.write_text(json.dumps(config))
    checked, _ = runtime_config(runtime)
    assert checked["auth_fallbacks"] == [
        str(runtime.parent / "private-fallback/agent-alternate/auth.json")
    ]
    args = cli.parser().parse_args(["prepare", "--task", str(EXAMPLE), "--runtime", str(runtime)])
    plan = cli.dispatch(args)["plan"]
    assert "account=agent-main" in plan and "auth_fallbacks=agent-alternate" in plan
    assert "private-primary" not in plan and "private-fallback" not in plan


def test_worker_retries_can_be_disabled(runtime):
    config = json.loads(runtime.read_text())
    config["max_worker_retries"] = 0
    runtime.write_text(json.dumps(config))
    assert runtime_config(runtime)[1].max_worker_retries == 0


def test_run_requires_explicit_approval_before_importing_execution(runtime, tmp_path):
    output = tmp_path / "new-run"
    args = cli.parser().parse_args(
        [
            "run",
            "--task",
            str(EXAMPLE),
            "--runtime",
            str(runtime),
            "--out",
            str(output),
        ]
    )
    with pytest.raises(RelayError, match="approve"):
        cli.dispatch(args)
    assert not output.exists()


def test_run_refuses_existing_directory(runtime, tmp_path):
    args = cli.parser().parse_args(
        [
            "run",
            "--task",
            str(EXAMPLE),
            "--runtime",
            str(runtime),
            "--out",
            str(tmp_path),
            "--approve",
        ]
    )
    with pytest.raises(RelayError, match="new output directory"):
        cli.dispatch(args)


def test_cpu_run_closes_on_sigterm(runtime, tmp_path, monkeypatch):
    from researchrelay.harness import agents, evaluator

    out = tmp_path / "new-run"
    options = ["--task", str(EXAMPLE), "--runtime", str(runtime)]
    args = cli.parser().parse_args(["run", *options, "--out", str(out), "--approve"])
    monkeypatch.setattr(agents, "PiAgents", lambda *_args, **_kwargs: ScriptedAgents())
    monkeypatch.setattr(evaluator, "EvaluatorRunner", lambda *_args, **_kwargs: FakeEvaluator())
    monkeypatch.setattr(cli.Harness, "_research", lambda _self: signal.raise_signal(signal.SIGTERM))
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            cli.dispatch(args)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)
    result = json.loads((out / "result.json").read_text())
    assert result["status"] == "interrupted"
    assert result["phase"] == "closed" and result["shutdown_confirmed"]
    assert (
        "Continuation"
        in cli.dispatch(cli.parser().parse_args(["prepare", *options, "--resume-from", str(out)]))[
            "plan"
        ]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("seconds", 0),
        ("seconds", True),
        ("candidates", 0),
        ("model_calls", 1.5),
        ("cpus", 0),
        ("max_workers", 0),
        ("max_workers", 2),
        ("max_worker_retries", -1),
        ("max_worker_retries", True),
        ("max_worker_retries", 1.5),
        ("memory_guard", "false"),
        ("auth_fallbacks", "auth.json"),
        ("auth_fallbacks", [None]),
    ],
)
def test_runtime_budgets_are_explicit_and_valid(runtime, field, value):
    config = json.loads(runtime.read_text())
    config[field] = value
    runtime.write_text(json.dumps(config))
    with pytest.raises(RelayError):
        runtime_config(runtime)


def test_status_reads_small_state_file_without_replay(tmp_path):
    state = {"task": "example", "status": "running", "phase": "worker"}
    (tmp_path / "state.json").write_text(json.dumps(state))
    assert cli.dispatch(cli.parser().parse_args(["status", "--run", str(tmp_path)])) == state


def test_cli_exit_reports_execution_separately_from_goal():
    args = cli.parser().parse_args(
        ["run", "--task", "task", "--runtime", "runtime", "--out", "run"]
    )
    assert (
        cli.exit_code(args, {"status": "completed", "shutdown_confirmed": True, "goal_met": False})
        == 0
    )
    assert cli.exit_code(args, {"status": "incomplete", "shutdown_confirmed": True}) == 1
    assert cli.exit_code(args, {"status": "completed", "shutdown_confirmed": False}) == 1
