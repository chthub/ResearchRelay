"""Only synthetic data: actual installed veckit behind the unchanged generic evaluator."""

from __future__ import annotations

import dataclasses
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from researchrelay.harness.evaluator import EvaluatorRunner
from researchrelay.harness.task import Evaluator, Task

EXAMPLE = Path(__file__).parents[2] / "examples/vec"
RUNTIME = Path(sys.prefix)
PYTHON = "/opt/venv/bin/python"


def data(path: Path, matrix: np.ndarray, *, coordinates: bool = True) -> None:
    result = ad.AnnData(
        X=matrix.astype(np.float32),
        obs=pd.DataFrame(
            {"celltype": ["a", "b"] * (len(matrix) // 2)},
            index=np.asarray([f"cell_{i}" for i in range(len(matrix))]),
        ),
        var=pd.DataFrame(index=np.asarray([f"gene_{i}" for i in range(matrix.shape[1])])),
    )
    if coordinates:
        result.obsm["spatial_3D"] = np.random.default_rng(71).normal(size=(len(matrix), 3))
    result.write_h5ad(path)


def fixture_task(tmp_path: Path, task_name: str):
    rng = np.random.default_rng(16)
    reference = rng.uniform(1, 3, (96, 42)).astype(np.float32)
    truth = reference.copy()
    truth[:, :12] += 1
    truth[:, 12:24] -= 0.6
    prediction = truth + rng.uniform(0, 0.1, truth.shape)
    for name, matrix in (
        ("reference", reference),
        ("truth", truth),
        ("prepared", prediction),
        ("delivery", prediction + 0.05),
    ):
        data(tmp_path / f"{name}.h5ad", matrix)
    panels = tmp_path / "panels"
    panels.mkdir()
    (panels / "genes.txt").write_text("\n".join(f"gene_{i}" for i in range(40)))
    module = runpy.run_path(str(EXAMPLE / "score.py"))
    weights = module["WEIGHTS"][task_name]
    anchors = {
        name: {"floor": 0, "ceiling": 1}
        if name in {"de_score", "de_direction", "occupancy_dice"}
        else {"floor": 1, "ceiling": 0}
        for name in weights
    }
    boards = (
        ["T2:heart:test_extrap", "T2:embryo:test_interp"]
        if task_name == "T2"
        else ["T1:val" if task_name == "T1" else "T3:gata4"]
    )
    panel = {
        "task": task_name,
        "genes_file": "genes.txt",
        "n_genes": 40,
        "min_cells": 32,
        "max_cells": 200,
        "anchors": anchors,
    }
    (panels / "index.json").write_text(json.dumps({board: panel for board in boards}))
    cases = [
        {
            "board": board,
            "reference": "reference",
            "truth": "truth",
            "prediction": f"prediction_{index}.h5ad",
            "prediction_input": "prepared",
            "delivery_prediction_input": "delivery_prepared",
        }
        for index, board in enumerate(boards)
    ]
    parameters = {
        "panel_input": "panels",
        "cases": cases,
        "sampling": {
            "fraction": 1,
            "seeds": [0, 1],
            "split_half": False,
            "half_seed": 0,
            "metric_seed": 0,
        },
    }
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    shutil.copyfile(EXAMPLE / "predict.py", candidate / "predict.py")
    task = Task(
        "vec_synthetic",
        "Synthetic transport test, not a scientific baseline",
        {
            "reference": tmp_path / "reference.h5ad",
            "prepared": tmp_path / "prepared.h5ad",
            "panels": panels,
        },
        ("predict.py",),
        Evaluator(
            EXAMPLE,
            (PYTHON, "-B", "/inputs/evaluator/score.py"),
            private_inputs={"truth": tmp_path / "truth.h5ad"},
            generate=(PYTHON, "-B", "/inputs/candidate/predict.py"),
            finalize=(PYTHON, "-B", "/inputs/candidate/predict.py"),
            delivery_inputs={"delivery_prepared": tmp_path / "delivery.h5ad"},
            parameters=parameters,
        ),
        tuple(case["prediction"] for case in cases),
    )
    return task, candidate


@pytest.mark.integration
@pytest.mark.parametrize("task_name", ["T1", "T2", "T3"])
def test_synthetic_vec_through_generic_evaluator(tmp_path: Path, task_name: str):
    task, candidate = fixture_task(tmp_path, task_name)
    instance = EvaluatorRunner(
        task, tmp_path / "evaluation", runtime_env=RUNTIME, cpus=1, deadline=time.monotonic() + 40
    )
    try:
        result = instance.evaluate(candidate, experiment=0)
        assert result.valid and result.score is not None and np.isfinite(result.score)
        assert not result.passed  # No scientific goal was selected.
        rows = result.metrics["rows"]
        assert len(rows) == 2 * len(task.evaluator.parameters["cases"])
        assert len({row["board"] for row in rows}) == (2 if task_name == "T2" else 1)
        assert result.metrics["loaded_h5ad_files"] == 2 + len(task.delivery_outputs)
        instance.deliver(candidate, tmp_path / "delivery", experiment=0)
        for filename in task.delivery_outputs:
            delivered = ad.read_h5ad(tmp_path / "delivery" / filename)
            assert tuple(delivered.var_names) == tuple(f"gene_{i}" for i in range(40))
            assert delivered.obsm["spatial_3D"].shape == (96, 3)
    finally:
        instance.close()


def request_for(task: Task, generated: Path) -> dict:
    return {
        "inputs": {name: str(path) for name, path in task.inputs.items()},
        "private_inputs": {name: str(path) for name, path in task.evaluator.private_inputs.items()},
        "generated": str(generated),
        "parameters": task.evaluator.parameters,
    }


@pytest.mark.integration
def test_one_read_per_h5ad_across_repeated_scoring(tmp_path: Path, monkeypatch):
    task, _ = fixture_task(tmp_path, "T1")
    generated = tmp_path / "generated"
    generated.mkdir()
    prediction = ad.read_h5ad(tmp_path / "prepared.h5ad")[:, :40].copy()
    prediction.write_h5ad(generated / task.delivery_outputs[0])
    calls = []
    original = ad.read_h5ad

    def read_once(path, *args, **kwargs):
        calls.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(ad, "read_h5ad", read_once)
    module = runpy.run_path(str(EXAMPLE / "score.py"))
    request = request_for(task, generated)
    request["parameters"] = {**request["parameters"], "scoring_workers": 1}
    result = module["evaluate"](request)
    assert result["valid"] and len(result["metrics"]["rows"]) == 2
    assert len(calls) == len(set(calls)) == 3


@pytest.mark.parametrize("issue", ["gene_order", "coordinates", "symlink", "structured_matrix"])
def test_invalid_prediction_is_diagnostic(tmp_path: Path, issue: str, monkeypatch):
    task, _ = fixture_task(tmp_path, "T2")
    generated = tmp_path / "generated"
    generated.mkdir()
    prediction = ad.read_h5ad(tmp_path / "prepared.h5ad")[:, :40].copy()
    if issue == "gene_order":
        prediction = prediction[:, ::-1].copy()
    elif issue == "coordinates":
        del prediction.obsm["spatial_3D"]
    elif issue == "structured_matrix":
        prediction.X = np.zeros(prediction.shape, dtype=[("a", "f4"), ("b", "f4")])
    for filename in task.delivery_outputs:
        if issue == "symlink":
            (generated / filename).symlink_to(tmp_path / "truth.h5ad")
        else:
            prediction.write_h5ad(generated / filename)
    module = runpy.run_path(str(EXAMPLE / "score.py"))
    panel = SimpleNamespace(score_task2_v2=None)
    monkeypatch.setattr(module["score_h5ad"], "_load_task_metrics", lambda _: (None, panel))
    result = module["evaluate"](request_for(task, generated))
    assert not result["valid"] and result["score"] is None and result["feedback"]


@pytest.mark.integration
@pytest.mark.parametrize("task_name", ["T2", "T3"])
def test_parallel_scoring_equals_serial_row_for_row(tmp_path: Path, task_name: str):
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("Parallel VEC scoring requires at least two schedulable CPUs")
    task, candidate = fixture_task(tmp_path, task_name)
    parameters = task.evaluator.parameters
    cases = [
        *parameters["cases"],
        {**parameters["cases"][0], "prediction": "second_forecast.h5ad", "weight": 2.0},
    ]
    results = []
    for workers in (1, 2):
        configured = dataclasses.replace(
            task,
            evaluator=dataclasses.replace(
                task.evaluator,
                parameters={**parameters, "cases": cases, "scoring_workers": workers},
            ),
        )
        runner = EvaluatorRunner(
            configured,
            tmp_path / f"workers_{workers}",
            runtime_env=RUNTIME,
            cpus=4,
            deadline=time.monotonic() + 90,
        )
        try:
            result = runner.evaluate(candidate, experiment=0)
            assert result.valid
            assert result.metrics.pop("scoring_workers") == workers
            results.append(result)
        finally:
            runner.close()
    assert results[0] == results[1]
    rows = results[1].metrics["rows"]
    expected = [
        (board, seed, case["prediction"], case.get("weight", 1.0))
        for board in dict.fromkeys(case["board"] for case in cases)
        for seed in parameters["sampling"]["seeds"]
        for case in cases
        if case["board"] == board
    ]
    assert [
        (row["board"], row["seed"], row["prediction"], row["weight"]) for row in rows
    ] == expected
    summary = runpy.run_path(str(EXAMPLE / "score.py"))["board_summary"]
    weights = runpy.run_path(str(EXAMPLE / "score.py"))["WEIGHTS"][task_name]
    assert results[1].metrics["board_summary"] == summary(
        rows, {case["board"]: weights for case in cases}
    )


def test_distinct_forecasts_on_the_same_board_are_scored(tmp_path, monkeypatch):
    task, _ = fixture_task(tmp_path, "T2")
    generated = tmp_path / "generated"
    generated.mkdir()
    case = task.evaluator.parameters["cases"][0]
    second = {**case, "prediction": "second_forecast.h5ad", "weight": 3.0}
    prediction = ad.read_h5ad(task.inputs["prepared"])[:, :40].copy()
    prediction.write_h5ad(generated / case["prediction"])
    prediction.X = np.asarray(prediction.X) * 2
    prediction.write_h5ad(generated / second["prediction"])

    scorer = runpy.run_path(str(EXAMPLE / "score.py"))
    weights = scorer["WEIGHTS"]["T2"]
    metrics = SimpleNamespace(train_frozen_probe=lambda *args, **kw: None)
    panel = SimpleNamespace(
        score_task2_v2=lambda x, *args, **kw: dict.fromkeys(weights, x.mean() / 10)
    )
    monkeypatch.setattr(scorer["score_h5ad"], "_load_task_metrics", lambda _: (metrics, panel))
    request = request_for(task, generated)
    request["parameters"] = {**request["parameters"], "cases": [case, second], "scoring_workers": 1}
    result = scorer["evaluate"](request)
    assert result["valid"]
    rows = result["metrics"]["rows"]
    assert [(r["seed"], r["prediction"], r["weight"]) for r in rows] == [
        (seed, item["prediction"], item.get("weight", 1))
        for seed in request["parameters"]["sampling"]["seeds"]
        for item in (case, second)
    ]
    assert rows[0]["score"] != rows[1]["score"]
    assert result["score"] == pytest.approx(sum(r["score"] * r["weight"] for r in rows) / 8)


@pytest.mark.parametrize(
    ("cpus", "tasks", "configured", "expected"),
    [
        (8, 30, None, 4),
        (24, 10, None, 10),
        (8, 30, 3, 3),
        (8, 30, 99, 4),
        (8, 2, 7, 2),
        (1, 30, None, 1),
    ],
)
def test_scoring_workers_limited_by_affinity_tasks_and_parameter(
    monkeypatch, cpus: int, tasks: int, configured: int | None, expected: int
):
    module = runpy.run_path(str(EXAMPLE / "score.py"))
    monkeypatch.setattr(module["os"], "sched_getaffinity", lambda _: set(range(cpus)))
    parameters = {} if configured is None else {"scoring_workers": configured}
    assert module["_worker_count"](parameters, tasks) == expected


@pytest.mark.parametrize("workers", [0, -1])
def test_scoring_workers_must_be_positive(workers: int):
    worker_count = runpy.run_path(str(EXAMPLE / "score.py"))["_worker_count"]
    with pytest.raises(ValueError, match="scoring_workers must be positive"):
        worker_count({"scoring_workers": workers}, 30)


def test_abs_transform_applies_to_value_and_both_anchors():
    transform = runpy.run_path(str(EXAMPLE / "score.py"))["transform"]
    score, _ = transform(
        {"scale_log_ratio": -0.1},
        {"scale_log_ratio": {"floor": -0.3, "ceiling": 0.01}},
        {"scale_log_ratio": 1.0},
    )
    assert score == pytest.approx(100 * 0.29 / (0.29 + 0.09))
    score, skills = transform(
        {"scale_log_ratio": None},
        {"scale_log_ratio": {"floor": -0.3, "ceiling": 0.01}},
        {"scale_log_ratio": 1.0},
    )
    assert score is None and skills == {"scale_log_ratio": 0.0}


def test_t1_transform_matches_current_protocol_formula():
    transform = runpy.run_path(str(EXAMPLE / "score.py"))["transform"]
    raw = {"de_score": 0.4, "de_direction": 0.3, "mmd_u": 0.02, "variogram": 0.001}
    anchors = {
        "de_score": {"floor": 0, "ceiling": 0.8464},
        "de_direction": {"floor": 0, "ceiling": 0.7901},
        "mmd_u": {"floor": 0.08359, "ceiling": 0.00406},
        "variogram": {"floor": 0.005219, "ceiling": 0.000158},
    }
    from vec_tools.validation_score import build_protocol, score_panel

    protocol = build_protocol(
        {"key": "T1:val", "task": "T1", "anchors": anchors},
        scorer_identity={"test": "formula only"},
    )
    module = runpy.run_path(str(EXAMPLE / "score.py"))
    score, _ = transform(raw, anchors, module["WEIGHTS"]["T1"])
    assert score == pytest.approx(score_panel(raw, protocol)["headline"])
