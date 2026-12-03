"""Synthetic stored evidence for the VEC closeout plugins."""

import importlib.util
import json
import statistics
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import sparse


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


def load(relative):
    spec = importlib.util.spec_from_file_location(
        Path(relative).stem, Path(__file__).parents[2] / relative
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate(n, values, parent=0, accepted=True):
    rows = [
        {
            "replicate_id": f"r{i + 1}",
            "training_seed": 101 + i,
            "generation_seed": 101 + i,
            "scorer_seed": 1000 + j,
            "metric": value,
            "components": {"extra_metric": {"raw": 2 * value, "skill": value}},
        }
        for i, value in enumerate(values)
        for j in range(10)
    ]
    source = "/materials/baseline" if parent == 0 else f"/work/worker_reviewer{parent}/output"
    return {
        "number": n,
        "status": "accepted" if accepted else "not_accepted",
        "instruction": f"Exact main parent is {source}/predict.py. Change only the support ranks.",
        "evaluation": {
            "score": statistics.mean(values),
            "metrics": {
                "headline": statistics.mean(values),
                "rows": list(reversed(rows)),
                "component_scores": {
                    "extra_metric": {"weighted_gain": 0.3 * statistics.mean(values)}
                },
            },
        },
    }


def test_t1_pairing_parent_lineage_components_and_windows(tmp_path, monkeypatch):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    values = [0.8, 1, 1.1] * 3 + [1.05]
    baseline = candidate(0, [0] * 10)
    first = candidate(1, values)
    second = candidate(2, [1] * 10, parent=1)
    rejected = candidate(3, [20] * 10, accepted=False)
    baseline_source = tmp_path / "baseline"
    put(baseline_source / "sources.json", {})
    (baseline_source / "predict.py").write_text("PAYLOAD=1\ndef predict(): return 0\n")
    baseline["candidate"] = str(baseline_source)
    for n, code in (
        (1, "PAYLOAD=1\ndef predict(): return 1\n"),
        (2, "PAYLOAD=2\ndef predict(): return 1\n"),
    ):
        path = root / f"work/worker_reviewer{n}/output/predict.py"
        path.parent.mkdir(parents=True)
        path.write_text(code)
    put(root / "result.json", {"baseline": baseline, "history": [first, second, rejected]})
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    plugin = load("examples/vec/vec_audit.py")
    monkeypatch.chdir(tmp_path)  # File plugins resolve the sibling helper without repo cwd.
    report = plugin.audit(root, out, {"half_size": 1})
    assert report["protocol"]["all_candidates_have_10_by_10_seeds"]
    entries = {e["number"]: e for e in report["experiments"]}
    gain = entries[2]["parent_gain"]
    differences = [1 - v for v in values]
    assert gain["mean"] == pytest.approx(statistics.mean(differences))
    sd = statistics.stdev(differences)
    assert gain["seed_sd"] == pytest.approx(sd)
    assert gain["ci95"] == pytest.approx(
        [
            statistics.mean(differences) - 2.262157 * sd / 10**0.5,
            statistics.mean(differences) + 2.262157 * sd / 10**0.5,
        ]
    )
    assert gain["row_denominator"] == 100 and gain["seed_denominator"] == 10
    assert gain["seeds_higher"] == sum(v > 0 for v in differences)
    assert gain["components"]["extra_metric"]["weighted_gain"] == pytest.approx(
        0.3 * (1 - statistics.mean(values))
    )
    lineage = report["candidate_lineage"]
    assert lineage["best_number"] == 2 and lineage["indistinguishable"] == [1, 2]
    entry = next(e for e in lineage["candidates"] if e["number"] == 2)
    assert entry["parent_chain"] == [2, 1, 0]
    assert entry["source_changes"]["changed"] == ["PAYLOAD"]
    assert "support ranks" in entry["component_change"]
    assert report["best_by_window"]["first"]["number"] == 1
    assert report["best_by_window"]["last"] is None  # Last experiment was rejected.
    assert report["deliveries"][0]["exists"] is False
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize(
    "problem", ["duplicate", "missing", "nan", "unknown_parent", "both_missing", "both_wrong_seed"]
)
def test_t1_incomplete_pairing_and_unknown_parent(tmp_path, problem):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    baseline, entry = candidate(0, [0] * 10), candidate(1, [1] * 10)
    rows = entry["evaluation"]["metrics"]["rows"]
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "nan":
        rows[0]["metric"] = float("nan")
    elif problem == "both_missing":
        baseline["evaluation"]["metrics"]["rows"].pop()
        rows.pop()
    elif problem == "both_wrong_seed":
        baseline["evaluation"]["metrics"]["rows"][0]["scorer_seed"] = 9000
        rows[0]["scorer_seed"] = 9000
    else:
        entry["instruction"] = "No parent or change information"
    put(root / "result.json", {"baseline": baseline, "history": [entry]})
    report = load("examples/vec/vec_audit.py").audit(root, out)
    experiment = report["experiments"][1]
    if problem == "unknown_parent":
        assert experiment["parent"] == "unknown"
        assert not experiment["parent_gain"]["complete_pairing"]
    else:
        assert not experiment["fixed_gain"]["complete_pairing"]


@pytest.mark.parametrize("encoding", ["csr", "csc", "dense"])
def test_t1_delivery_counts_actual_positive_genes(tmp_path, encoding):
    root, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    put(root / "result.json", {"baseline": candidate(0, [0] * 10), "history": []})
    panel = tmp_path / "panel"
    genes = [f"g{i}" for i in range(101)]
    put(
        panel / "index.json",
        {"T1:test": {"genes_file": "genes.txt", "min_cells": 1, "max_cells": 3}},
    )
    (panel / "genes.txt").write_text("\n".join(genes) + "\n")
    put(
        root / "agents/worker/host/paths.json",
        {"paths": [{"source": str(panel), "target": "/inputs/data/panels"}]},
    )
    delivery = root / "delivery/r1.h5ad"
    delivery.parent.mkdir()
    matrix = sparse.csr_matrix(
        (np.ones(103), np.array([*range(100), 0, 100, 0]), np.array([0, 102, 103])), shape=(2, 101)
    )
    matrix.data[101] = 0  # Explicit zero and duplicate gene 0 in row 0.
    with h5py.File(delivery, "w") as h:
        var = h.create_group("var")
        var.attrs["_index"] = "names"
        var.create_dataset("names", data=genes, dtype=h5py.string_dtype())
        if encoding == "dense":
            h.create_dataset("X", data=matrix.toarray())
        else:
            m = matrix if encoding == "csr" else matrix.tocsc()
            x = h.create_group("X")
            x.attrs["shape"] = (2, 101)
            x.attrs["encoding-type"] = encoding + "_matrix"
            for name in ("data", "indices", "indptr"):
                x.create_dataset(name, data=getattr(m, name))
    report = load("examples/vec/vec_audit.py").audit(root, out)
    delivery = report["deliveries"][0]
    assert delivery["passed"] and delivery["shape"] == [2, 101]
    assert delivery["positive_genes_per_cell"]["below_100"] == 1
    assert delivery["positive_genes_per_cell"]["denominator"] == 2
    assert delivery["positive_genes_per_cell"]["mean"] == 50.5
