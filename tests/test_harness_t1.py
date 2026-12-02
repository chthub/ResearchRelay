"""T1 migration equivalence: old sampling/gates and new ordinary evaluator."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import shutil
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from threadpoolctl import threadpool_limits

from researchrelay.agentbox import RestrictedMount
from researchrelay.common import RelayError
from researchrelay.harness.contracts import Principal
from researchrelay.harness.evaluator import EvaluatorRunner
from researchrelay.harness.role_runtime import RuntimeContext, RuntimeRegistry
from researchrelay.harness.task import Evaluator, Task

PROJECT = Path(__file__).parents[1]
EXAMPLE = PROJECT / "examples/vec"
SUPPORT_FILES = (
    "parallel_runtime.py",
    "atlas_cache.py",
    "atlas_selection.py",
    "row_burden.py",
    "directional_consensus.py",
)
ANCHORS = {
    "de_score": {"floor": 0, "ceiling": 0.8464},
    "de_direction": {"floor": 0, "ceiling": 0.7901},
    "mmd_u": {"floor": 0.08359, "ceiling": 0.00406},
    "variogram": {"floor": 0.005219, "ceiling": 0.000158},
}


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("t1_score")


@pytest.mark.parametrize(
    "selection", ["default", "relative", "absolute", "cli", "custom", "custom_cli"]
)
def test_prepare_embeds_shared_and_t1_role_guidance(tmp_path, monkeypatch, capsys, selection):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    prepare_module = importlib.import_module("prepare_t1")
    root = tmp_path / "legacy"
    manifest_path = root / "outputs/team-inputs/t1-p3-task.json"
    package_name = (
        "t1-persistence-quota-8678271-exp25"
        if selection == "default"
        else "t1-shuffled-correction-rescore-8249203"
    )
    baseline_path = root / "outputs/baselines" / package_name / "baseline-package.json"
    for directory in (manifest_path.parent, baseline_path.parent, root / "source"):
        directory.mkdir(parents=True)
    source = root / "source/predict.py"
    source.write_text("# Original baseline source\n")
    if selection == "default":
        for name in SUPPORT_FILES:
            (source.parent / name).write_text(f"# Baseline support: {name}\n")
        for path in source.parent.iterdir():
            path.chmod(0o400)
        source.parent.chmod(0o500)
    # Task-owned public notes match the package name, not its directory name.
    companions = root / "task-inputs/T1/baseline/selected_method"
    companions.mkdir(parents=True)
    (companions.parent / "another_method").mkdir()
    (companions.parent / "another_method/METHOD.md").write_text("Wrong baseline\n")
    supplied_notes = selection in {"default", "custom", "custom_cli"}
    if supplied_notes:
        (companions / "METHOD.md").write_text("Selected method and evidence\n")
        (companions / "sources.json").write_text('{"external_sources": []}\n')
        (companions / "not-public.txt").write_text("Do not copy arbitrary files\n")
    protocol = root / "protocol.json"
    protocol.write_text(json.dumps({"ref": "local-protocol"}))
    manifest_path.write_text(
        json.dumps(
            {
                "metric_protocol_file": {"path": str(protocol)},
                "stage_files": {
                    stage: {"path": str(root / f"task-inputs/T1/data/{stage}.h5ad")}
                    for stage in ("E8.5", "E9.5", "E10.5")
                },
                "panel": {"index": {"path": str(root / "task-inputs/T1/panel/index.json")}},
            }
        )
    )
    baseline_path.write_text(
        json.dumps(
            {
                "name": "selected_method",
                "source_dir": "source",
                "source_files": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in source.parent.iterdir()
                },
                "entrypoint": "predict.py",
                "conditions": {
                    "metric_protocol_ref": "local-protocol",
                    "replications": [
                        {
                            "replicate_id": f"r{i}",
                            "training_seed": 100 + i,
                            "generation_seed": 100 + i,
                            "scorer_seeds": list(range(1000, 1010)),
                        }
                        for i in range(1, 11)
                    ],
                },
            }
        )
    )
    if selection == "default":
        helper = source.parent / SUPPORT_FILES[0]
        original = helper.read_bytes()
        helper.chmod(0o600)
        helper.write_bytes(original + b"# edited")
        rejected = tmp_path / "mismatched"
        with pytest.raises(ValueError, match="T1 cached baseline scores require source matching"):
            prepare_module.prepare(root, rejected)
        assert not rejected.exists()
        helper.write_bytes(original)
        helper.chmod(0o400)
    guidance_dir = EXAMPLE / "role-instructions"
    guidance_arg = None
    if selection.startswith("custom"):
        guidance_dir = tmp_path / "user-guidance"
        shutil.copytree(EXAMPLE / "role-instructions", guidance_dir)
        for name in ("planner.md", "t1-planner.md"):
            material = guidance_dir / name
            material.write_text(material.read_text() + "\nUser-edited research guidance.\n")
        monkeypatch.chdir(tmp_path)
        guidance_arg = Path("user-guidance")
    output = tmp_path / "prepared"
    if selection in {"cli", "custom_cli"}:
        monkeypatch.setattr(
            "sys.argv",
            [
                "prepare_t1.py",
                "--legacy-root",
                str(root),
                "--out",
                str(output),
                "--baseline-package",
                str(baseline_path.relative_to(root)),
            ]
            + (["--role-instructions-dir", str(guidance_arg)] if guidance_arg is not None else []),
        )
        prepare_module.main()
        path = Path(capsys.readouterr().out.strip())
    elif selection == "default":
        path = prepare_module.prepare(root, output)
    else:
        package_arg = baseline_path.relative_to(root) if selection == "relative" else baseline_path
        path = prepare_module.prepare(
            root, output, baseline_package=package_arg, role_instructions_dir=guidance_arg
        )
    value = json.loads(path.read_text())
    assert value["evaluator"]["private_inputs"]["baseline"] == str(baseline_path.resolve())
    assert "scoring_workers" not in value["evaluator"]["parameters"]
    assert value["evaluator"]["parameters"]["goal_score"] == 80.0
    assert value["documentation_files"] == ["sources.json"]
    assert value["inputs"]["baseline_source"] == str(path.parent / "baseline")
    assert "target is 80 headline points" in value["instructions"]
    assert "experiment 25 from run 8678271" in value["instructions"]
    assert "74.71624528244375 across 100 rows" in value["instructions"]
    assert "experiment 30 from\nrun 8596578) scored 74.45986614456889" in value["instructions"]
    assert "T1:test 68.10" in value["instructions"]
    assert "a\ndelivery must beat 68.10" in value["instructions"]
    guidance = value["role_instructions"]
    assert set(guidance) == {"planner", "worker", "experiment_reviewer", "finish_reviewer"}
    for role, text in guidance.items():
        assert text == (
            (guidance_dir / f"{role}.md").read_text()
            + "\n"
            + (guidance_dir / f"t1-{role}.md").read_text()
        )
    assert "request.parent_output_directory" in guidance["worker"]
    assert "including serial execution" in guidance["worker"]
    assert "atlas_selection.py synchronized" in guidance["worker"]
    assert "method_change = independent | tuning | same" in guidance["experiment_reviewer"]
    assert "contribution = supported | unsupported" in guidance["experiment_reviewer"]
    assert "Do not treat deviated/incomplete/error" in guidance["planner"]
    assert "uses another experiment slot as usual" in guidance["planner"]
    assert "at least two correctly implemented" in guidance["finish_reviewer"]
    assert "two genuinely different methods" in guidance["planner"]
    assert "method_change" not in value["instructions"]
    assert "goal_met" not in value["instructions"]
    assert (path.parent / "baseline/predict.py").read_text() == source.read_text()
    expected_files = {"predict.py"}
    if selection == "default":
        expected_files.update(SUPPORT_FILES)
        for name in SUPPORT_FILES:
            assert (path.parent / "baseline" / name).read_bytes() == (
                source.parent / name
            ).read_bytes()
    if supplied_notes:
        expected_files |= {"METHOD.md", "sources.json"}
        for filename in ("METHOD.md", "sources.json"):
            assert (path.parent / "baseline" / filename).read_bytes() == (
                companions / filename
            ).read_bytes()
    assert {item.name for item in (path.parent / "baseline").iterdir()} == expected_files
    assert (path.parent / "baseline").stat().st_mode & 0o200
    assert all((path.parent / "baseline" / name).stat().st_mode & 0o200 for name in expected_files)
    assert "prior_methods" not in value["inputs"]
    assert "source-supported independent method" not in guidance["worker"]
    if guidance_arg is not None:
        snapshot = path.read_bytes()
        (guidance_dir / "planner.md").write_text("Updated for the next run.\n")
        assert path.read_bytes() == snapshot
        updated = prepare_module.prepare(
            root,
            tmp_path / "next-prepared",
            baseline_package=baseline_path,
            role_instructions_dir=guidance_arg,
        )
        next_guidance = json.loads(updated.read_text())["role_instructions"]
        assert next_guidance["planner"] == (
            "Updated for the next run.\n\n" + (guidance_dir / "t1-planner.md").read_text()
        )
        assert guidance["planner"] != next_guidance["planner"]


@pytest.mark.parametrize("name", ["prepare_t2", "prepare_t3"])
@pytest.mark.parametrize("cli", [False, True])
def test_smoke_prepare_accepts_user_role_directory(tmp_path, monkeypatch, capsys, name, cli):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    prepare_module = importlib.import_module(name)
    root = tmp_path / "inputs"
    root.mkdir()
    guidance_dir = tmp_path / "user-guidance"
    guidance_dir.mkdir()
    expected = {}
    for role in ("planner", "worker", "experiment_reviewer", "finish_reviewer"):
        expected[role] = f"User-edited {role} guidance.\n"
        (guidance_dir / f"{role}.md").write_text(expected[role])
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "prepared"
    if cli:
        monkeypatch.setattr(
            "sys.argv",
            [
                name + ".py",
                "--root",
                str(root),
                "--out",
                str(output),
                "--role-instructions-dir",
                "user-guidance",
            ],
        )
        prepare_module.main()
        path = Path(capsys.readouterr().out.strip())
    else:
        path = prepare_module.prepare(root, output, role_instructions_dir=Path("user-guidance"))
    assert json.loads(path.read_text())["role_instructions"] == expected


@pytest.mark.parametrize(
    "cpus,limit,expected",
    [
        (16, None, 10),
        (16, 4, 4),
        (1, None, 1),
        (8, None, 8),
        (12, None, 10),
        (64, None, 10),
        (8, 20, 8),
        (16, 99, 10),
        (16, 0, None),
        (16, -1, None),
    ],
)
def test_scoring_worker_count_uses_affinity_and_optional_limit(
    module, monkeypatch, cpus, limit, expected
):
    monkeypatch.setattr(module.os, "sched_getaffinity", lambda _pid: set(range(cpus)))
    parameters = {} if limit is None else {"scoring_workers": limit}
    if expected is None:
        with pytest.raises(ValueError, match="scoring_workers must be positive"):
            module._worker_count(parameters)
    else:
        assert module._worker_count(parameters) == expected


def rows(module, gain=0.0):
    return [
        rep
        | {
            "scorer_seed": seed,
            "metric": 50.0 + gain,
            "components": {name: {"raw": 0.5, "skill": 50.0 + gain} for name in module.WEIGHTS},
        }
        for rep in module.REPLICATIONS
        for seed in module.SCORER_SEEDS
    ]


@pytest.mark.parametrize(
    "gain,real,meaningful",
    [(0, False, False), (0.5, True, False), (1, True, True), (-1, False, False)],
)
def test_seed_gate_effective_and_meaningful_improvement(module, gain, real, meaningful):
    measured, baseline = rows(module, gain), rows(module)
    result = module.compare(measured, baseline, 1.0)
    assert result["effective_improvement"] is real
    assert result["meaningful_improvement"] is meaningful


def test_method_coverage_keeps_numerical_gain_separate_from_final_goal(module):
    result = module.summary(rows(module, 1.2), rows(module), {"require_method_review": True})
    assert result["valid"] and not result["passed"]
    assert result["metrics"]["meaningful_improvement"]
    assert result["score"] > 50


@pytest.mark.parametrize("require_review", [False, True])
@pytest.mark.parametrize(
    "baseline_score,candidate_score,target_met,legacy_meaningful",
    [(75, 79.9, False, True), (75, 80, True, True), (79.8, 80, True, False)],
)
def test_absolute_score_target_replaces_plus_one_goal(
    module, require_review, baseline_score, candidate_score, target_met, legacy_meaningful
):
    result = module.summary(
        rows(module, candidate_score - 50),
        rows(module, baseline_score - 50),
        {"goal_score": 80, "require_method_review": require_review},
    )
    metrics = result["metrics"]
    assert metrics["headline"] == pytest.approx(candidate_score)
    assert metrics["goal_score"] == 80
    assert metrics["score_target_met"] is target_met
    assert metrics["effective_improvement"]
    assert metrics["meaningful_improvement"] is legacy_meaningful
    assert result["passed"] is (target_met and not require_review)


def test_absolute_score_target_still_requires_effective_gain(module):
    result = module.summary(rows(module, 30), rows(module, 30), {"goal_score": 80})
    assert result["metrics"]["score_target_met"]
    assert not result["metrics"]["effective_improvement"]
    assert not result["passed"]


@pytest.mark.parametrize("direction", [1, -1])
def test_summary_reports_component_means_and_true_weighted_gains(module, direction):
    measured, baseline = rows(module), rows(module)
    skill_gains = [-2.0, 3.0, 4.0, -1.0]
    for row_index, (candidate, reference) in enumerate(zip(measured, baseline, strict=True)):
        for index, name in enumerate(module.WEIGHTS):
            reference["components"][name] = {
                "raw": (index + 1) * 0.01 + row_index / 100000,
                "skill": 40 + index * 5 + row_index / 1000,
            }
            candidate["components"][name] = {
                "raw": reference["components"][name]["raw"]
                + direction * (index + 1) * 0.001
                + (row_index - 49.5) / 1000000,
                "skill": reference["components"][name]["skill"]
                + direction * skill_gains[index]
                + (row_index - 49.5) / 1000,
            }
        for row in (candidate, reference):
            row["metric"] = math.fsum(
                weight * row["components"][name]["skill"] for name, weight in module.WEIGHTS.items()
            )
    measured.reverse()
    result = module.summary(measured, baseline, {})
    metrics = result["metrics"]
    assert result["valid"]
    assert metrics["rows"] is measured
    assert metrics["headline"] - metrics["baseline_mean"] == pytest.approx(direction * 1.25)
    components = metrics["component_scores"]
    assert set(components) == set(module.WEIGHTS)
    for index, (name, weight) in enumerate(module.WEIGHTS.items()):
        component = components[name]
        raw = (index + 1) * 0.01 + 0.000495
        skill = 40 + index * 5 + 0.0495
        raw_delta = direction * (index + 1) * 0.001
        skill_delta = direction * skill_gains[index]
        assert component["baseline"] == pytest.approx({"raw": raw, "skill": skill})
        assert component["candidate"] == pytest.approx(
            {"raw": raw + raw_delta, "skill": skill + skill_delta}
        )
        assert component["delta"] == pytest.approx({"raw": raw_delta, "skill": skill_delta})
        assert component["weighted_gain"] == pytest.approx(weight * skill_delta)
    assert math.fsum(item["weighted_gain"] for item in components.values()) == pytest.approx(
        metrics["headline"] - metrics["baseline_mean"]
    )
    if direction < 0:
        assert result["score"] == metrics["selection_score"] == metrics["baseline_mean"]
        assert metrics["headline"] < result["score"]
        assert not result["passed"]
    else:
        assert result["score"] == metrics["selection_score"] == metrics["headline"]
        assert result["passed"]


@pytest.mark.parametrize("multi_source", [False, True])
def test_baseline_reuse_reads_small_source_only(module, data, tmp_path, monkeypatch, multi_source):
    original = tmp_path / "original"
    original.mkdir()
    (original / "predict.py").write_text("raise AssertionError('must not generate')\n")
    if multi_source:
        for name in SUPPORT_FILES:
            (original / name).write_text(f"# Baseline support: {name}\n")
    candidate = tmp_path / "unchanged-candidate"
    shutil.copytree(original, candidate)
    generated = tmp_path / "generated"
    generated.mkdir()
    (generated / "reuse-baseline.json").write_text("{}")
    (candidate / "METHOD.md").write_text("Public baseline method\n")
    (candidate / "sources.json").write_text('{"external_sources": []}\n')
    baseline_source = original if multi_source else original / "predict.py"
    request = {
        "candidate": str(candidate),
        "generated": str(generated),
        "inputs": {"panels": str(data["panels"]), "baseline_source": str(baseline_source)},
        "private_inputs": {
            "baseline": str(data["baseline"]),
            "protocol": str(data["protocol_path"]),
        },
        "parameters": {"reuse_baseline": True},
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("Cached baseline must not read expression matrices")

    monkeypatch.setattr(module, "load_matrix", forbidden)
    result = module.evaluate(request)
    assert result["valid"] and result["metrics"]["reused_baseline"]
    assert result["score"] == 50 and not result["passed"]
    if multi_source:
        for name in SUPPORT_FILES:
            helper = candidate / name
            helper.write_text("# Changed helper\n")
            assert not module.evaluate(request)["valid"]
            helper.unlink()
            assert not module.evaluate(request)["valid"]
            helper.write_bytes((original / name).read_bytes())
    (candidate / "extra.py").write_text("# Additional source\n")
    assert not module.evaluate(request)["valid"]
    (candidate / "extra.py").unlink()
    (candidate / "predict.py").write_text("print('changed source')\n")
    assert not module.evaluate(request)["valid"]


@pytest.mark.parametrize("multi_source", [False, True])
def test_program_reuses_baseline_with_public_companions(tmp_path, monkeypatch, multi_source):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    program = importlib.import_module("t1_program")
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "predict.py").write_text("raise AssertionError('must not generate')\n")
    (candidate / "METHOD.md").write_text("Method details\n")
    (candidate / "sources.json").write_text('{"external_sources": []}\n')
    original = tmp_path / "original"
    original.mkdir()
    (original / "predict.py").write_bytes((candidate / "predict.py").read_bytes())
    if multi_source:
        for helper in SUPPORT_FILES:
            (candidate / helper).write_text("raise AssertionError('must not import helper')\n")
            (original / helper).write_bytes((candidate / helper).read_bytes())
    baseline_source = original if multi_source else original / "predict.py"
    output = tmp_path / "output"
    output.mkdir()
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "candidate": str(candidate),
                "phase": "development",
                "inputs": {"baseline_source": str(baseline_source)},
                "parameters": {"reuse_baseline": True},
            }
        )
    )
    monkeypatch.setattr("sys.argv", ["t1_program.py", str(request), str(output)])
    program.main()
    assert json.loads((output / "reuse-baseline.json").read_text()) == {"reuse_baseline": True}
    assert list(output.iterdir()) == [output / "reuse-baseline.json"]


def test_variable_seed_gate_and_shuffled_rows_match(module):
    measured, baseline = rows(module), rows(module)
    for row in measured:
        row["metric"] += (row["training_seed"] - 105) / 10 + (row["scorer_seed"] - 1005) / 100
    measured.reverse()
    module.compare(measured, baseline, 1.0)
    with pytest.raises(ValueError, match="100 paired rows"):
        module.compare(measured[:-1], baseline, 1.0)


@pytest.fixture
def data(tmp_path, module):
    build_protocol = importlib.import_module("vec_tools.validation_score").build_protocol

    genes = [f"gene_{i}" for i in range(40)]
    rng = np.random.default_rng(81)
    reference = rng.uniform(0.5, 2.5, (600, 40)).astype(np.float32)
    truth = reference.copy()
    truth[:, :12] += 1.2
    truth[:, 12:24] -= 0.25
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    paths = {}
    for name, matrix in (("reference", reference), ("truth", truth)):
        path = tmp_path / (name + ".h5ad")
        ad.AnnData(
            X=sparse.csc_matrix(matrix),
            obs=pd.DataFrame(
                {"celltype": pd.Categorical(["a", "b"] * 300)},
                index=pd.Index([f"c{i}" for i in range(600)]),
            ),
            var=pd.DataFrame(index=pd.Index(genes)),
        ).write_h5ad(path)
        paths[name] = path
    for rep in module.REPLICATIONS:
        path = candidate / (rep["replicate_id"] + ".h5ad")
        ad.AnnData(
            X=sparse.csr_matrix(truth[:60]),
            obs=pd.DataFrame(index=pd.Index([f"p{i}" for i in range(60)])),
            var=pd.DataFrame(index=pd.Index(genes)),
        ).write_h5ad(path)
    panel = {
        "key": "T1:val",
        "task": "T1",
        "anchors": ANCHORS,
        "n_genes": 40,
        "genes_file": "genes.txt",
        "min_cells": 20,
        "max_cells": 100,
    }
    panels = tmp_path / "panels"
    panels.mkdir()
    (panels / "genes.txt").write_text("\n".join(genes) + "\n")
    (panels / "index.json").write_text(json.dumps({"T1:val": panel}))
    protocol = build_protocol(
        {"key": "T1:val", "task": "T1", "anchors": ANCHORS}, scorer_identity={"name": "synthetic"}
    )
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "rows": rows(module),
                "conditions": {
                    "replications": [
                        rep | {"scorer_seeds": module.SCORER_SEEDS} for rep in module.REPLICATIONS
                    ]
                },
            }
        )
    )
    return {
        **paths,
        "candidate": candidate,
        "panels": panels,
        "genes": genes,
        "protocol": protocol,
        "protocol_path": protocol_path,
        "baseline": baseline_path,
    }


def test_corrupt_t1_prediction_is_invalid_but_corrupt_truth_is_fatal(module, data):
    request = {
        "candidate": str(data["candidate"]),
        "inputs": {k: str(data[k]) for k in ("panels", "reference")},
        "private_inputs": {
            "baseline": str(data["baseline"]),
            "protocol": str(data["protocol_path"]),
            "truth": str(data["truth"]),
        },
        "parameters": {},
    }
    prediction = data["candidate"] / "r1.h5ad"
    valid_bytes = prediction.read_bytes()
    prediction.write_bytes(b"not an HDF5 file")
    evaluation = module.evaluate(request)
    assert not evaluation["valid"] and evaluation["score"] is None
    assert "Cannot read T1 prediction r1.h5ad" in evaluation["feedback"]
    prediction.write_bytes(valid_bytes)
    data["truth"].write_bytes(b"not an HDF5 file")
    with pytest.raises(OSError):
        module.evaluate(request)


def test_loader_avoids_identity_copy_and_still_reorders_genes(module, data, monkeypatch):
    original = module.element
    read = []

    def capture(node):
        value = original(node)
        if node.name == "/X":
            read.append(value)
        return value

    monkeypatch.setattr(module, "element", capture)
    matrix, _labels = module.load_matrix(data["reference"], data["genes"])
    assert matrix is read[0]
    reordered, _labels = module.load_matrix(data["reference"], data["genes"][::-1])
    assert np.array_equal(module.dense(reordered), module.dense(matrix)[:, ::-1])


@pytest.mark.parametrize("fail", [False, True])
def test_draw_only_reuses_fixed_default_de_genes_and_restores_function(
    module, data, monkeypatch, fail
):
    metrics, panel = module.score_h5ad._load_task_metrics("T1")
    namespace = panel.de_score.__globals__
    original = namespace["de_genes"]
    calls, snapshots = [], []
    current = {}

    def counted(condition, reference, *args, **kwargs):
        result = original(condition, reference, *args, **kwargs)
        calls.append((condition, reference, args))
        snapshots.append((result, [value.copy() for value in result]))
        return result

    def score(pred, labels, truth, truth_labels, reference, **kwargs):
        current.update(truth=truth, reference=reference, pred=pred)
        for _ in range(2):
            panel.de_score(pred, truth, reference)
            namespace["de_genes"](pred, reference, 0.05, 0.25)
            namespace["de_genes"](truth, reference, 0.1, 0.25)
        if fail:
            raise RuntimeError("deliberate score failure")
        return {name: 0.5 for name in module.WEIGHTS}

    pred, labels = module.load_matrix(data["candidate"] / "r1.h5ad", data["genes"], prediction=True)
    monkeypatch.setitem(namespace, "de_genes", counted)
    monkeypatch.setattr(panel, "score_task1_v2", score)
    monkeypatch.setattr(metrics, "train_frozen_probe", lambda *_args: object())
    monkeypatch.setattr(module.score_h5ad, "_load_task_metrics", lambda _task: (metrics, panel))
    monkeypatch.setattr(module, "REPLICATIONS", module.REPLICATIONS[:2])
    monkeypatch.setattr(
        module,
        "_SHARED",
        {
            "reference": module.load_matrix(data["reference"], data["genes"]),
            "truth": module.load_matrix(data["truth"], data["genes"]),
            "predictions": [(pred, labels)] * 2,
            "anchors": ANCHORS,
        },
    )
    if fail:
        with pytest.raises(RuntimeError, match="deliberate score failure"):
            module._draw(1000)
    else:
        assert len(module._draw(1000)) == 2
    assert namespace["de_genes"] is counted
    fixed = [
        call
        for call in calls
        if call[0] is current["truth"]
        and call[1] is current["reference"]
        and call[2] == (0.05, 0.25)
    ]
    assert len(fixed) == 1
    repetitions = 2 if fail else 4
    assert sum(call[0] is pred for call in calls) == repetitions
    assert sum(call[2] == (0.1, 0.25) for call in calls) == repetitions
    assert all(
        np.array_equal(value, saved)
        for result, copies in snapshots
        for value, saved in zip(result, copies, strict=True)
    )


def test_draw_uses_one_native_thread_for_probe_and_metrics(module, data, monkeypatch):
    metrics, panel = module.score_h5ad._load_task_metrics("T1")
    active = None
    observed = []

    @contextmanager
    def tracked_limits(*, limits):
        nonlocal active
        previous = active
        with threadpool_limits(limits=limits):
            active = limits
            try:
                yield
            finally:
                active = previous

    def probe(*_args):
        observed.append(("probe", active))
        return object()

    def metric(*_args, **_kwargs):
        observed.append(("metric", active))
        return {name: 0.5 for name in module.WEIGHTS}

    prediction = module.load_matrix(data["candidate"] / "r1.h5ad", data["genes"], prediction=True)
    monkeypatch.setattr(module, "threadpool_limits", tracked_limits)
    monkeypatch.setattr(module, "REPLICATIONS", module.REPLICATIONS[:2])
    monkeypatch.setattr(metrics, "train_frozen_probe", probe)
    monkeypatch.setattr(panel, "score_task1_v2", metric)
    monkeypatch.setattr(module.score_h5ad, "_load_task_metrics", lambda _task: (metrics, panel))
    monkeypatch.setattr(
        module,
        "_SHARED",
        {
            "reference": module.load_matrix(data["reference"], data["genes"]),
            "truth": module.load_matrix(data["truth"], data["genes"]),
            "predictions": [prediction] * 2,
            "anchors": ANCHORS,
        },
    )
    assert len(module._draw(1000)) == 2
    assert observed == [("probe", 1), ("metric", 1), ("metric", 1)]
    assert active is None


@pytest.mark.parametrize("phase", ["development", "delivery"])
@pytest.mark.parametrize("sandbox", [False, pytest.param(True, marks=pytest.mark.integration)])
def test_legacy_external_h5ad_path_uses_public_request_input(
    data, tmp_path, monkeypatch, phase, sandbox
):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    program = importlib.import_module("t1_program")
    panels = json.loads((data["panels"] / "index.json").read_text())
    panels["T1:test"] = panels["T1:val"] | {"key": "T1:test"}
    (data["panels"] / "index.json").write_text(json.dumps(panels))
    external = tmp_path / "public-external"
    atlas = external / "extended_mouse_atlas/atlas.h5ad"
    atlas.parent.mkdir(parents=True)
    atlas.write_bytes(data["reference"].read_bytes())
    candidate = tmp_path / "legacy-program"
    candidate.mkdir()
    source = candidate / "predict.py"
    source.write_text(
        "import json,sys\nfrom pathlib import Path\nimport anndata as ad\n"
        "r=json.loads(Path(sys.argv[1]).read_text())\n"
        "atlas=ad.read_h5ad('/inputs/task/external/extended_mouse_atlas/atlas.h5ad', backed='r')\n"
        "try:\n"
        "    reference=ad.read_h5ad(r['inputs'][0]['path'])\n"
        "    assert atlas.shape == reference.shape\n"
        "    for rep in r['replications']:\n"
        "        reference[:60].copy().write_h5ad(rep['output_path'])\n"
        "finally:\n"
        "    atlas.file.close()\n"
        "sys.exit(0)\n"
    )
    source_bytes = source.read_bytes()
    workspace = tmp_path / "shared/worker_reviewer1"
    output = workspace / "checks/output"
    output.mkdir(parents=True)
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "phase": phase,
                "candidate": str(candidate),
                "inputs": {
                    "external": str(external),
                    "panels": str(data["panels"]),
                    "reference": str(data["reference"]),
                },
                "parameters": {
                    phase: {
                        "board": "T1:test" if phase == "delivery" else "T1:val",
                        "target_stage": "E12.5" if phase == "delivery" else "E10.5",
                        "inputs": {"E9.5": "reference"},
                        "horizon": {"days": 2 if phase == "delivery" else 1},
                    },
                    "generation_config": {},
                    "replications": [
                        {
                            "replicate_id": f"r{i}",
                            "training_seed": 100 + i,
                            "generation_seed": 100 + i,
                        }
                        for i in range(1, 11)
                    ],
                },
            }
        )
    )
    original_read_h5ad = ad.read_h5ad
    if sandbox:
        value = json.loads(request.read_text())
        mounts = [
            RestrictedMount(candidate, "/inputs/candidate"),
            RestrictedMount(EXAMPLE / "t1_program.py", "/inputs/program.py"),
            RestrictedMount(request, "/inputs/request.json"),
        ]
        value["candidate"] = "/inputs/candidate"
        for name, host_path in value["inputs"].items():
            target = f"/inputs/data/{name}"
            mounts.append(RestrictedMount(Path(host_path), target))
            value["inputs"][name] = target
        request.write_text(json.dumps(value))
        context = RuntimeContext(
            principal=Principal("helper_test", "worker", "worker", "public_check", 1),
            spec_ref={"id": "helper_test", "sha256": "0" * 64},
            workspace=workspace,
            shared_workspace=workspace.parent,
            workspace_writable=True,
            logs=tmp_path / "helper-logs",
            runtime_env=PROJECT / ".venv",
            command=(
                "/opt/venv/bin/python",
                "-B",
                "/inputs/program.py",
                "/inputs/request.json",
                "/work/worker_reviewer1/checks/output",
            ),
            mounts=tuple(mounts),
            deadline=time.monotonic() + 30,
            rpc=False,
        )
        registry = RuntimeRegistry()
        handle = registry.launch(
            {"id": "helper", "kind": "evaluate", "target_role": "host", "payload": {}}, context
        )
        try:
            observed = handle.poll()
            while observed.closure is None and time.monotonic() < context.deadline:
                time.sleep(0.005)
                observed = handle.poll()
            assert observed.closure is not None
            assert observed.closure.returncode == 0, (context.logs / "stderr.log").read_text()
        finally:
            handle.stop(time.monotonic() + 1)
            handle.dispose()
        assert not (workspace.parent / "predict-request.json").exists()
    else:
        monkeypatch.setattr("sys.argv", ["t1_program.py", str(request), str(output)])
        program.main()
    assert ad.read_h5ad is original_read_h5ad
    assert source.read_bytes() == source_bytes
    expected = ["r1"] if phase == "delivery" else [f"r{i}" for i in range(1, 11)]
    forwarded = json.loads((output.parent / "predict-request.json").read_text())
    assert [rep["replicate_id"] for rep in forwarded["replications"]] == expected
    assert forwarded["replications"][0]["training_seed"] == 101
    assert forwarded["replications"][0]["generation_seed"] == 101
    assert {p.name for p in output.iterdir()} == {name + ".h5ad" for name in expected}
    assert len(json.loads(request.read_text())["parameters"]["replications"]) == 10
    prediction = ad.read_h5ad(output / "r1.h5ad")
    assert prediction.shape == (60, len(data["genes"]))
    assert list(prediction.var_names) == data["genes"]


@pytest.mark.integration
@pytest.mark.parametrize("bad_genes", [False, True])
def test_final_program_checks_output_even_after_system_exit_zero(data, tmp_path, bad_genes):
    panels = json.loads((data["panels"] / "index.json").read_text())
    panels["T1:test"] = panels["T1:val"] | {"key": "T1:test"}
    (data["panels"] / "index.json").write_text(json.dumps(panels))
    candidate = tmp_path / "program"
    candidate.mkdir()
    (candidate / "predict.py").write_text(
        "import json,sys\nfrom pathlib import Path\nimport anndata as ad\n"
        "r=json.loads(Path(sys.argv[1]).read_text())\n"
        "a=ad.read_h5ad(r['inputs'][0]['path'])[:60].copy()\n"
        + ("a=a[:,::-1].copy()\n" if bad_genes else "")
        + "a.write_h5ad(r['replications'][0]['output_path'])\nsys.exit(0)\n"
    )
    command = ("/opt/venv/bin/python", "-B", "/inputs/data/program")
    task = Task(
        "final_format",
        "Preserve final output checks",
        {
            "program": EXAMPLE / "t1_program.py",
            "panels": data["panels"],
            "reference": data["reference"],
        },
        ("predict.py",),
        Evaluator(
            EXAMPLE,
            command,
            parameters={
                "delivery": {
                    "board": "T1:test",
                    "target_stage": "E12.5",
                    "inputs": {"E10.5": "reference"},
                    "horizon": {"days": 2},
                },
                "generation_config": {},
                "replications": [
                    {"replicate_id": "r1", "training_seed": 101, "generation_seed": 101}
                ],
            },
        ),
    )
    runner = EvaluatorRunner(
        task,
        tmp_path / "final_runner",
        runtime_env=PROJECT / ".venv",
        cpus=1,
        deadline=time.monotonic() + 30,
    )
    try:
        if bad_genes:
            with pytest.raises(RelayError, match="Final prediction differs"):
                runner._run(command, candidate, phase="delivery")
        else:
            output = runner._run(command, candidate, phase="delivery")
            assert (output / "r1.h5ad").is_file()
    finally:
        runner.close()


@pytest.mark.integration
def test_multifile_baseline_reuse_through_ordinary_evaluator(data, tmp_path):
    original = tmp_path / "original-source"
    original.mkdir()
    for name in ("predict.py", *SUPPORT_FILES):
        (original / name).write_text("raise AssertionError('baseline must not execute')\n")
    candidate = tmp_path / "candidate-source"
    shutil.copytree(original, candidate)
    (candidate / "METHOD.md").write_text("Public method companion\n")
    (candidate / "sources.json").write_text('{"external_sources": []}\n')
    task = Task(
        "t1_cached_engineering",
        "Reuse unchanged multifile source without generation or matrix scoring",
        {
            "panels": data["panels"],
            "program": EXAMPLE / "t1_program.py",
            "baseline_source": original,
        },
        ("predict.py",),
        Evaluator(
            EXAMPLE,
            ("/opt/venv/bin/python", "-B", "/inputs/evaluator/t1_score.py"),
            private_inputs={"baseline": data["baseline"], "protocol": data["protocol_path"]},
            generate=("/opt/venv/bin/python", "-B", "/inputs/data/program"),
            parameters={"reuse_baseline": True},
        ),
    )
    runner = EvaluatorRunner(
        task,
        tmp_path / "cached-evaluation",
        runtime_env=PROJECT / ".venv",
        cpus=1,
        deadline=time.monotonic() + 60,
    )
    try:
        result = runner.evaluate(candidate)
    finally:
        runner.close()
    assert result.valid and result.metrics["reused_baseline"]
    assert result.metrics["headline"] == 50
    assert len(result.metrics["rows"]) == 100


@pytest.mark.integration
def test_hundred_rows_through_ordinary_evaluator(module, data, tmp_path):
    task = Task(
        "t1_engineering",
        "Score saved synthetic predictions",
        {"reference": data["reference"], "panels": data["panels"]},
        tuple(rep["replicate_id"] + ".h5ad" for rep in module.REPLICATIONS),
        Evaluator(
            EXAMPLE,
            ("/opt/venv/bin/python", "-B", "/inputs/evaluator/t1_score.py"),
            private_inputs={
                "truth": data["truth"],
                "baseline": data["baseline"],
                "protocol": data["protocol_path"],
            },
            parameters={"scoring_workers": 2, "goal_score": 80},
        ),
    )
    runner = EvaluatorRunner(
        task,
        tmp_path / "evaluation",
        runtime_env=PROJECT / ".venv",
        cpus=4,
        deadline=time.monotonic() + 60,
    )
    try:
        result = runner.evaluate(data["candidate"])
    finally:
        runner.close()
    assert result.valid
    assert len(result.metrics["rows"]) == 100
    assert result.metrics["seed_comparison"]["seeds"] == 10
    assert math.isfinite(result.metrics["headline"])
    assert result.metrics["goal_score"] == 80
    assert result.metrics["score_target_met"] == (result.metrics["headline"] >= 80)
    assert result.passed == (
        result.metrics["score_target_met"] and result.metrics["effective_improvement"]
    )
    assert result.metrics["effective_improvement"] == (
        result.metrics["seed_comparison"]["ci95"][0] > 0
    )
    serial_task = replace(
        task,
        evaluator=replace(
            task.evaluator, parameters={**task.evaluator.parameters, "scoring_workers": 1}
        ),
    )
    serial_runner = EvaluatorRunner(
        serial_task,
        tmp_path / "serial_evaluation",
        runtime_env=PROJECT / ".venv",
        cpus=4,
        deadline=time.monotonic() + 60,
    )
    try:
        serial = serial_runner.evaluate(data["candidate"])
    finally:
        serial_runner.close()
    assert serial == result
    assert [module.key(row) for row in result.metrics["rows"]] == [
        module.key(rep | {"scorer_seed": seed})
        for seed in module.SCORER_SEEDS
        for rep in module.REPLICATIONS
    ]
