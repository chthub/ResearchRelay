"""T2 three-board preparation, retained smoke bytes and phase-aware copy_last."""

from __future__ import annotations

import importlib
import json
import runpy
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/vec"
ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")
BOARDS = ["T2:embryo:val_interp", "T2:heart:val_interp", "T2:heart:val_extrap"]


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("custom_guidance", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_research_preparation(tmp_path, monkeypatch, capsys, cli, custom_guidance, override):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("prepare_t2")
    root = tmp_path / "inputs"
    root.mkdir()
    default_source = root / module.DEFAULT_BASELINE_SOURCE
    assert default_source == (
        root
        / (
            "vec-agent/outputs/baselines/"
            "t2-linear-quantile-embryo-8608888-rewritten/source"
        )
    )
    source = tmp_path / "copy-last" if override else default_source
    source.mkdir(parents=True)
    if override:
        (source / "t2_copy_last.py").write_bytes((EXAMPLE / "t2_copy_last.py").read_bytes())
    else:
        (source / "predict.py").write_text("# frozen experiment 1 entry fixture\n")
        (source / "METHOD.md").write_text("# Exact-label drift with local-neighborhood fallback\n")
        (source / "sources.json").write_text('{"external_resources": []}\n')
        (source / "nested").mkdir()
        (source / "nested/fixture.json").write_text('{"experiment": 20}\n')
    guidance = tmp_path / "guidance" if custom_guidance else EXAMPLE / "role-instructions"
    if custom_guidance:
        guidance.mkdir()
        for role in ROLES:
            (guidance / f"{role}.md").write_text(f"Shared {role}.")
            (guidance / f"t2-{role}.md").write_text(f"T2 {role}.")
    output = tmp_path / "prepared"
    if cli:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_t2.py",
                "--root",
                str(root),
                "--out",
                str(output),
                "--research",
                *(["--role-instructions-dir", str(guidance)] if custom_guidance else []),
                *(["--baseline-dir", str(source)] if override else []),
            ],
        )
        module.main()
        path = Path(capsys.readouterr().out.strip())
    else:
        path = module.prepare(
            root,
            output,
            guidance if custom_guidance else None,
            research=True,
            baseline_dir=source if override else None,
        )
    task = json.loads(path.read_text())
    assert task["name"] == "vec_t2_research"
    if override:
        assert "explicitly supplied baseline" in task["instructions"]
        assert module.FIXED_BASELINE not in task["instructions"]
        assert "overrides default experiment 1 from prior run 8608888" in task["instructions"]
    else:
        assert task["instructions"] == module.RESEARCH_INSTRUCTIONS
        assert module.FIXED_BASELINE in task["instructions"]
        assert "is experiment 1 from prior run 8608888" in task["instructions"]
    assert "50.89" in task["instructions"]
    assert "67.0499614846879 across 30 rows" in task["instructions"]
    assert "changes only embryo geometry" in task["instructions"]
    assert "sliced linear-quantile interpolation" in task["instructions"]
    assert "Both heart branches are unchanged" in task["instructions"]
    assert "pooled late-rank reliability/reflection from Galdos E16.5" in task["instructions"]
    assert "Morton pivotal visitation" in task["instructions"]
    assert "approved in final review" in task["instructions"]
    assert "scored on the official test boards" in task["instructions"]
    assert "has not undergone delivery or final review" not in task["instructions"]
    assert "unanchored bounded-affinity embryo placement" in task["instructions"]
    assert "anchored soft heart placement" in task["instructions"]
    assert "source-radius conditional contexts" in task["instructions"]
    assert "annotation-family abundance" in task["instructions"]
    assert (
        "(experiment 1 from prior run 8570222) scored 66.73215929174407"
        in task["instructions"]
    )
    assert "evaluated once per run" in task["instructions"]
    assert "at most five experiments" not in task["instructions"]
    assert task["outputs"] == ["predict.py"]
    assert task["documentation_files"] == ["sources.json"]
    assert task["delivery_outputs"] == ["embryo.h5ad", "heart.h5ad"]
    for role in ROLES:
        assert task["role_instructions"][role] == (
            (guidance / f"{role}.md").read_text() + "\n" + (guidance / f"t2-{role}.md").read_text()
        )
        assert len((EXAMPLE / f"role-instructions/t2-{role}.md").read_text().splitlines()) <= 30
    evaluator = task["evaluator"]
    parameters = evaluator["parameters"]
    assert parameters["sampling"] == {
        "fraction": 0.1,
        "seeds": list(range(1000, 1010)),
        "split_half": True,
        "half_seed": 0,
        "metric_seed": 0,
    }
    assert parameters["goal_score"] == 80
    cases = parameters["cases"]
    assert [case["board"] for case in cases] == BOARDS
    assert [case.get("delivery_board") for case in cases] == [
        "T2:embryo:test_interp",
        None,
        "T2:heart:test_extrap",
    ]
    assert [case["prediction"] for case in cases] == [
        "embryo.h5ad",
        "heart_interp.h5ad",
        "heart.h5ad",
    ]
    assert [task["inputs"][case["reference"]] for case in cases] == [
        str(root / f"task-inputs/T2-research/data/{stage}.h5ad")
        for stage in ("E7.25", "E8.25_late", "E9.5")
    ]
    assert [evaluator["private_inputs"][case["truth"]] for case in cases] == [
        str(root / f"task-inputs/T2-val/{stage}.h5ad") for stage in ("E7.5", "E8.5", "E10.5")
    ]
    assert evaluator["delivery_inputs"] == {
        "embryo_reference": str(root / "task-inputs/T2-val/E7.5.h5ad"),
        "heart_reference": str(root / "task-inputs/T2-val/E10.5.h5ad"),
    }
    materials = root / "task-inputs/T2-research"
    assert task["inputs"]["task_materials"] == str(materials)
    for name, directory in (("panels", "panel"), ("training", "data"), ("external", "external")):
        assert task["inputs"][name] == str(materials / directory)
    assert task["inputs"]["share"] == str(root / "task-inputs/share")
    assert task["inputs"]["late_galdos"] == str(
        root / "task-inputs/T1/external/galdos_wu_e16_5"
    )
    assert not any("T2-val" in path for path in task["inputs"].values())
    assert set(evaluator["private_inputs"]).isdisjoint(task["inputs"])
    assert all("-B" in evaluator[key] for key in ("command", "generate", "finalize"))
    baseline = Path(task["baseline"])
    assert baseline == output / "baseline"
    originals = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    copied = {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob("*") if p.is_file()}
    if override:
        assert copied.pop(Path("predict.py")) == (EXAMPLE / "t2_copy_last.py").read_bytes()
    assert copied == originals
    with pytest.raises(FileExistsError):
        module.prepare(root, output, research=True)


@pytest.mark.parametrize(
    ("document", "phrases"),
    [
        (
            "instructions",
            [
                "/inputs/data/late_galdos provides permitted late-stage external "
                "Galdos / Wu E16.5 RNA data",
                "See its README and the share rules for use and disclosure requirements",
                "when used, record its source, stage and subset in sources.json",
                "without development scores; the host scores after submission",
                "During repair discuss only scores already supplied",
                "same public request to generate parent and candidate",
                "the experiment's checks/ directory",
                "the supplied evaluation file",
                "parent's corresponding pair evaluation.json",
                "a compound gain alone does not isolate individual components",
                "not by globbing training",
                "gains there change development calibration only",
                "Final review independently inspects delivered H5AD",
                "completed=true alone does not validate content",
                "Do not regenerate or score delivery again",
            ],
        ),
        (
            "planner",
            ["Name changed boards and phases", "has no delivery board", "same-public-request"],
        ),
        (
            "worker",
            [
                "same public request",
                "the experiment's checks/ directory",
                "Do not request real delivery-only inputs",
                "without development scores",
                "During repair, discuss only scores already supplied",
                "Do not locate the latest reference by globbing training alone",
                "candidate's score as pending",
            ],
        ),
        (
            "experiment_reviewer",
            [
                "/work/baseline-evaluation.json",
                "the supplied evaluation file",
                "corresponding pair's evaluation.json",
                "supported component or whole-method claim",
                "gain does not isolate individual components",
                "without executing candidate code",
            ],
        ),
        (
            "finish_reviewer",
            [
                "/work/baseline-evaluation.json",
                "supported component or whole-method claim",
                "independently inspect delivered",
                "exact ordered genes, board cell bounds",
                "finite nonnegative expression and finite (n,3) spatial_3D",
                "completed=true alone is not a content-validation result",
                "do not generate or score again",
            ],
        ),
    ],
)
def test_research_guidance_boundaries(monkeypatch, document, phrases):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    if document == "instructions":
        content = importlib.import_module("prepare_t2").RESEARCH_INSTRUCTIONS
    else:
        content = (EXAMPLE / f"role-instructions/t2-{document}.md").read_text()
    normalized = " ".join(content.split())
    for phrase in phrases:
        assert phrase in normalized


@pytest.mark.parametrize("cli", [False, True])
def test_smoke_byte_identical(tmp_path, monkeypatch, capsys, cli):
    """Keep frozen smoke task bytes, with paths and current shared guidance substituted."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("prepare_t2")
    root = tmp_path / "inputs"
    root.mkdir()
    output = tmp_path / "smoke"
    if cli:
        monkeypatch.setattr(
            sys, "argv", ["prepare_t2.py", "--root", str(root), "--out", str(output)]
        )
        module.main()
        assert capsys.readouterr().out.strip() == str(output / "task.json")
    else:
        module.prepare(root, output)
    expected = (
        (Path(__file__).parent / "fixtures/t2-fast-task.json")
        .read_text()
        .replace("/EXAMPLE", str(EXAMPLE))
        .replace("/VEC_ROOT", str(root))
    )
    expected_task = json.loads(expected)
    expected_task["role_instructions"] = {
        role: (EXAMPLE / f"role-instructions/{role}.md").read_text() for role in ROLES
    }
    expected = json.dumps(expected_task, indent=2, ensure_ascii=False) + "\n"
    assert (output / "task.json").read_bytes() == expected.encode()
    assert sorted(path.name for path in output.iterdir()) == ["task.json"]


@pytest.mark.parametrize("phase", ["development", "delivery"])
@pytest.mark.parametrize("sparse_x", [False, True])
@pytest.mark.parametrize("cli", [False, True])
def test_copy_last(tmp_path, monkeypatch, phase, sparse_x, cli):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("t2_copy_last")
    panels = tmp_path / "panels"
    panels.mkdir()
    (panels / "development.txt").write_text("b\na\n")
    (panels / "delivery.txt").write_text("c\nb\n")
    index = {}
    for board in BOARDS:
        index[board] = {"genes_file": "development.txt", "min_cells": 2, "max_cells": 4}
    for board in ("T2:embryo:test_interp", "T2:heart:test_extrap"):
        index[board] = {"genes_file": "delivery.txt", "min_cells": 2, "max_cells": 3}
    (panels / "index.json").write_text(json.dumps(index))
    sources = []
    inputs = {"panels": str(panels)}
    cases = []
    for i, board in enumerate(BOARDS):
        # Include an uncapped development case (round(0.1 * 25) == 2).
        n = 25 if i == 1 else 60
        matrix = (np.arange(n * 3, dtype=np.float32) + 1000 * i).reshape(n, 3)
        data = ad.AnnData(X=sparse.csr_matrix(matrix) if sparse_x else matrix)
        data.var_names = ["a", "b", "c"]
        data.obsm["spatial_3D"] = matrix + 0.5
        reference = tmp_path / f"source{i}.h5ad"
        data.write_h5ad(reference)
        inputs[f"reference{i}"] = str(reference)
        case = {"board": board, "reference": f"reference{i}", "prediction": f"case{i}.h5ad"}
        if i != 1:
            case["delivery_board"] = "T2:embryo:test_interp" if i == 0 else "T2:heart:test_extrap"
        cases.append(case)
        sources.append(data)
    if phase == "delivery":
        # This case must be skipped before opening its reference or indexing a test board.
        inputs.pop("reference1")
    request = {
        "phase": phase,
        "inputs": inputs,
        "parameters": {
            "panel_input": "panels",
            "cases": cases,
            "sampling": {"fraction": 0.1, "seeds": list(range(1000, 1010))},
        },
    }
    output = tmp_path / "output"
    if cli:
        request_file = tmp_path / "request.json"
        request_file.write_text(json.dumps(request))
        monkeypatch.setattr(sys, "argv", ["predict.py", str(request_file), str(output)])
        runpy.run_path(str(EXAMPLE / "t2_copy_last.py"), run_name="__main__")
    else:
        module.predict(request, output)
    expected_files = []
    for i, source in enumerate(sources):
        if phase == "delivery" and i == 1:
            continue
        expected_files.append(f"case{i}.h5ad")
        result = ad.read_h5ad(output / f"case{i}.h5ad")
        cells = min(round(0.1 * source.n_obs), 3 if phase == "delivery" else 4)
        genes = ["c", "b"] if phase == "delivery" else ["b", "a"]
        rows = np.sort(np.random.default_rng(1000).choice(source.n_obs, cells, replace=False))
        assert result.shape == (cells, len(genes))
        assert result.var_names.tolist() == genes
        expected_x = source[rows, genes].X
        if sparse.issparse(expected_x):
            expected_x = expected_x.toarray()
        np.testing.assert_array_equal(result.X, expected_x)
        np.testing.assert_array_equal(result.obsm["spatial_3D"], source.obsm["spatial_3D"][rows])
        assert result.obs_names.tolist() == source.obs_names[rows].tolist()
    assert sorted(path.name for path in output.iterdir()) == expected_files


def test_insufficient_working_copy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("t2_copy_last")
    (tmp_path / "genes.txt").write_text("a\n")
    (tmp_path / "index.json").write_text(
        json.dumps({"board": {"genes_file": "genes.txt", "min_cells": 2, "max_cells": 4}})
    )
    data = ad.AnnData(X=np.ones((10, 1), dtype=np.float32))
    data.var_names = ["a"]
    data.write_h5ad(tmp_path / "source.h5ad")
    with pytest.raises(ValueError, match="Insufficient working-copy cells"):
        module.predict(
            {
                "phase": "development",
                "inputs": {"panels": str(tmp_path), "reference": str(tmp_path / "source.h5ad")},
                "parameters": {
                    "panel_input": "panels",
                    "sampling": {"fraction": 0.1, "seeds": [1000]},
                    "cases": [{"board": "board", "reference": "reference", "prediction": "x.h5ad"}],
                },
            },
            tmp_path / "output",
        )


def test_board_summary_reports_board_and_component_means(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    score = importlib.import_module("score")
    weights = {"de_score": 0.75, "mmd_u": 0.25}
    rows = [
        {
            "board": board,
            "seed": seed,
            "score": value,
            "raw": {"de_score": raw, "mmd_u": 0.1},
            "skills": {"de_score": skill, "mmd_u": 40.0},
        }
        for board, seed, value, raw, skill in [
            ("T2:a", 1000, 50.0, 0.2, 60.0),
            ("T2:a", 1001, 60.0, 0.4, 80.0),
            ("T2:b", 1000, 30.0, 0.1, 20.0),
        ]
    ]
    summary = score.board_summary(rows, {"T2:a": weights, "T2:b": weights})
    assert summary["T2:a"]["rows"] == 2
    assert summary["T2:a"]["score_mean"] == pytest.approx(55.0)
    assert summary["T2:a"]["raw_mean"]["de_score"] == pytest.approx(0.3)
    assert summary["T2:a"]["skill_mean"] == pytest.approx({"de_score": 70.0, "mmd_u": 40.0})
    assert summary["T2:a"]["weighted_skill"] == pytest.approx({"de_score": 52.5, "mmd_u": 10.0})
    assert summary["T2:b"]["score_mean"] == pytest.approx(30.0)
