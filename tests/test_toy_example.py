"""examples/toy end to end: prepare -> CLI run -> real bwrap sandboxes, fake Pi, no model."""

import csv
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from researchrelay.harness import agents, cli
from researchrelay.runtime.providers import ProviderResources

PROJECT = Path(__file__).parents[1]
TOY = PROJECT / "examples/toy"
pytestmark = pytest.mark.integration


def test_toy_rejects_finite_predictions_that_overflow_squared_error(tmp_path):
    truth = tmp_path / "answers.csv"
    truth.write_text("y\n1\n2\n")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("y\n1e200\n2\n")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "private_inputs": {"answers": str(truth)}, "generated": str(tmp_path),
        "parameters": {"target_r2": 0.95},
    }))
    result = tmp_path / "result.json"
    subprocess.run(
        [sys.executable, str(TOY / "evaluator/score.py"), str(request), str(result)], check=True
    )
    result_data = json.loads(result.read_text())
    assert not result_data["valid"] and result_data["score"] is None


def test_toy_task_full_run_with_fake_model(tmp_path, monkeypatch):
    task_dir = tmp_path / "toy"
    subprocess.run(
        [sys.executable, "-I", str(TOY / "prepare.py"), "--out", str(task_dir)], check=True
    )
    task = json.loads((task_dir / "task.json").read_text())
    assert set(task["role_instructions"]) == set(cli.ROLES)
    assert "answers" not in task["inputs"]

    modules = tmp_path / "node_modules"
    fake = modules / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    fake.parent.mkdir(parents=True)
    shutil.copyfile(PROJECT / "tests/fixtures/harness_flow/fake_pi.cjs", fake)
    snapshot = tmp_path / "models.json"
    snapshot.write_text(json.dumps({"providers": {"openai-codex": {"models": [{"id": "fake"}]}}}))
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                "provider": "openai-codex",
                "model": "fake",
                "thinking": "high",
                "snapshot": str(snapshot),
                "runtime_env": sys.prefix,
                "node_modules": str(modules),
                "cpus": 1,
                "max_workers": 1,
                "seconds": 120,
                "candidates": 1,
                "model_calls": 5,
            }
        )
    )

    @contextmanager
    def no_provider(run, config, **kwargs):
        yield ProviderResources()

    monkeypatch.setattr(agents, "provider_runtime", no_provider)
    out = tmp_path / "run"
    args = cli.parser().parse_args(
        ["run", "--task", str(task_dir / "task.json"), "--runtime", str(runtime)]
        + ["--out", str(out), "--approve"]
    )
    result = cli.dispatch(args)

    # planner -> worker -> experiment review -> planner stop -> finish review.
    assert result["status"] == "completed" and result["shutdown_confirmed"], result
    assert result["model_calls"] == 5 and cli.exit_code(args, result) == 0
    assert result["delivered"] and result["goal_met"]
    baseline = result["baseline"]["evaluation"]
    experiment = result["history"][0]
    assert not baseline["passed"] and baseline["score"] < 0.7  # Straight line.
    assert experiment["accepted"] and experiment["evaluation"]["passed"]
    assert experiment["evaluation"]["score"] > 0.95 > baseline["score"]
    assert result["selection"]["number"] == 1
    assert "DEGREE = 5" in (out / "work/worker_reviewer1/output/predict.py").read_text()
    with (out / "delivery/predictions.csv").open() as handle:
        delivered = list(csv.DictReader(handle))
    assert len(delivered) == 200 and all(float(row["y"]) == float(row["y"]) for row in delivered)
    assert not (out / "delivery/METHOD.md").exists()

    # The held-out answers reach only the evaluator sandbox.
    events = (out / "events.jsonl").read_text()
    assert '"scoring_end"' in events and '"generation_end"' in events
    private = str((task_dir / "private").resolve())
    visible = [*(out / "work").rglob("*"), *(out / "agents").glob("*/host/request.jsonl")]
    for path in visible:
        if path.is_file():
            text = path.read_text(errors="replace")
            assert private not in text and "private_inputs" not in text, path
