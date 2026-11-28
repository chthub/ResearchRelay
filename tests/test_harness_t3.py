"""T3 research baseline preparation and the retained phase-aware identity control."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/vec"
ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_research_preparation(tmp_path, monkeypatch, capsys, cli, override):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("prepare_t3")
    root = tmp_path / "inputs"
    root.mkdir()
    default_source = root / module.DEFAULT_BASELINE_SOURCE
    assert default_source == (
        root
        / "vec-agent/outputs/baselines/t3-discrete-wt-budget-censor-8596580-rewritten/source"
    )
    source = tmp_path / "identity" if override else default_source
    source.mkdir(parents=True)
    if override:
        (source / "t3_identity.py").write_bytes((EXAMPLE / "t3_identity.py").read_bytes())
    else:
        (source / "predict.py").write_text("# frozen experiment-31 entry fixture\n")
        (source / "METHOD.md").write_text("# Entropy transport with contextual KO residuals\n")
        (source / "sources.json").write_text('{"external_resources": []}\n')
        (source / "context_stage.py").write_text("# imported helper fixture\n")
        (source / "legacy23").mkdir()
        (source / "legacy23/context_stage_coefficients.json").write_text('{"fixture": 27}\n')
    guidance = tmp_path / "guidance"
    guidance.mkdir()
    expected = {}
    for role in ROLES:
        (guidance / f"{role}.md").write_text(f"Shared {role}.")
        (guidance / f"t3-{role}.md").write_text(f"T3 {role}.")
        expected[role] = f"Shared {role}.\nT3 {role}."
    output = tmp_path / "prepared"
    if cli:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_t3.py",
                "--root",
                str(root),
                "--out",
                str(output),
                "--research",
                "--role-instructions-dir",
                str(guidance),
                *(["--baseline-dir", str(source)] if override else []),
            ],
        )
        module.main()
        path = Path(capsys.readouterr().out.strip())
    else:
        path = module.prepare(
            root, output, guidance, research=True, baseline_dir=source if override else None
        )
    value = json.loads(path.read_text())
    assert value["name"] == "vec_t3_research"
    assert value["documentation_files"] == ["sources.json"]
    assert value["role_instructions"] == expected
    assert value["evaluator"]["parameters"]["goal_score"] == 80
    assert value["evaluator"]["parameters"]["sampling"]["seeds"] == list(range(1000, 1010))
    assert value["evaluator"]["private_inputs"] == {
        "truth": str(root / "task-inputs/T3-val/E8.75_gata4_ko_2.h5ad")
    }
    assert str(root / "task-inputs/T3-val") not in value["inputs"].values()
    baseline = Path(value["baseline"])
    originals = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    copied = {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob("*") if p.is_file()}
    if override:
        assert copied.pop(Path("predict.py")) == (EXAMPLE / "t3_identity.py").read_bytes()
        assert "explicitly supplied baseline" in value["instructions"]
    else:
        assert module.FIXED_COMPARATOR in value["instructions"]
        assert "is experiment 31 from prior run 8596580" in value["instructions"]
    assert copied == originals
    assert "original development mean is 73.54826464370555 across 10 rows." in value["instructions"]
    assert (
        "(experiment 20 from prior run 8536866) scored 72.80246682756807. Development averages"
        in value["instructions"]
    )
    assert "50.95" in value["instructions"]
    assert "evaluated once per run" in value["instructions"]
    with pytest.raises(FileExistsError):
        module.prepare(root, output, guidance, research=True)


@pytest.mark.parametrize("phase", ["development", "delivery"])
def test_identity_uses_phase_panel_and_limits(tmp_path, monkeypatch, phase):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    identity = importlib.import_module("t3_identity")
    panels = tmp_path / "panels"
    panels.mkdir()
    (panels / "gata4.txt").write_text("a\nb\n")
    (panels / "bcatenin.txt").write_text("b\na\n")
    (panels / "index.json").write_text(
        json.dumps(
            {
                "T3:gata4": {"genes_file": "gata4.txt", "min_cells": 2, "max_cells": 4},
                "T3:bcatenin": {"genes_file": "bcatenin.txt", "min_cells": 2, "max_cells": 3},
            }
        )
    )
    wt = ad.AnnData(X=np.arange(12, dtype=np.float32).reshape(6, 2))
    wt.var_names = ["a", "b"]
    wt.obsm["spatial_3D"] = np.arange(18, dtype=np.float32).reshape(6, 3)
    reference = tmp_path / "wt.h5ad"
    wt.write_h5ad(reference)
    request = {
        "phase": phase,
        "inputs": {"panels": str(panels), "reference": str(reference)},
        "parameters": {
            "panel_input": "panels",
            "cases": [
                {
                    "board": "T3:gata4",
                    "delivery_board": "T3:bcatenin",
                    "reference": "reference",
                    "prediction": "prediction.h5ad",
                }
            ],
        },
    }
    output = tmp_path / "output"
    identity.predict(request, output)
    result = ad.read_h5ad(output / "prediction.h5ad")
    n = 4 if phase == "development" else 3
    genes = ["a", "b"] if phase == "development" else ["b", "a"]
    rows = np.linspace(0, 5, n, dtype=np.int64)
    assert result.var_names.tolist() == genes
    np.testing.assert_array_equal(result.X, wt[rows, genes].X)
    np.testing.assert_array_equal(result.obsm["spatial_3D"], wt.obsm["spatial_3D"][rows])
    assert list(output.iterdir()) == [output / "prediction.h5ad"]
