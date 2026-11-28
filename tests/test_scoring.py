from argparse import Namespace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from vec_tools.scoring import PRIMARY, local_score, metric_health, scorer_identity

from researchrelay.common import RelayError, load_json


def scoring_fixture(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(915)
    cells, genes = 96, 64
    labels = np.repeat(["mock_A", "mock_B"], cells // 2)
    base = rng.uniform(0.5, 3, (2, genes))
    base[0, :8] += 3
    base[1, 8:16] += 3
    rate = np.repeat(base, cells // 2, axis=0)
    changed = rate.copy()
    changed[:, 16:24] *= 4
    changed[:, 24:32] *= 0.25
    coords = rng.normal(size=(cells, 3)).astype(np.float32)
    paths = {}
    for name, rates in (("reference", rate), ("target", changed), ("input", changed)):
        counts = rng.poisson(rates).astype(np.float32)
        matrix = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1000)
        data = ad.AnnData(
            X=matrix,
            obs=pd.DataFrame(
                {"celltype": labels}, index=np.asarray([f"mock_{i}" for i in range(cells)])
            ),
            var=pd.DataFrame(index=np.asarray([f"MOCK_{i}" for i in range(genes)])),
        )
        data.uns["vec_synthetic"] = True
        data.obsm["spatial_3D"] = coords.copy()
        path = directory / f"{name}.h5ad"
        data.write_h5ad(path)
        paths[name] = path
    return paths


def score_args(paths, output, task="T1"):
    return Namespace(
        **paths,
        out=output,
        task=task,
        setting="heart",
        seed=42,
        timeout_seconds=45,
        max_input_mib=128,
    )


@pytest.mark.parametrize("task", ["T1", "T2", "T3"])
@pytest.mark.integration
def test_pinned_scorer_end_to_end(tmp_path, task):
    pytest.importorskip("veckit")
    paths = scoring_fixture(tmp_path / "data")
    output = tmp_path / f"{task}.json"
    result = local_score(score_args(paths, output, task))
    assert result["synthetic"]
    assert result["health"]["primary_metrics_finite"]
    receipt = load_json(output.with_suffix(".provenance.json"))
    assert receipt["input_unchanged"]
    assert not receipt["prediction_equals_target"]
    assert not receipt["reference_equals_target"]
    assert receipt["scorer"]["source_hashes"]
    assert receipt["official_hidden_score"] is False


@pytest.mark.parametrize(
    "value,kind",
    [
        (None, "null"),
        (float("nan"), "nonfinite"),
        (float("inf"), "nonfinite"),
        ("0.2", "nonnumeric"),
    ],
)
def test_invalid_metric_not_silently_accepted(value, kind):
    metrics = dict.fromkeys(PRIMARY["T1"], 0.0)
    metrics["de_score"] = value
    report = metric_health({"metrics": metrics}, "T1")
    assert not report["primary_metrics_finite"]
    assert {"metric": "de_score", "kind": kind, "ranking_metric": True} in report["metric_problems"]


def test_missing_metrics_are_detected():
    report = metric_health({"metrics": {}}, "T1")
    assert not report["primary_metrics_finite"]
    assert len(report["metric_problems"]) == 4


def test_input_memory_guard_stops_before_scoring(tmp_path):
    pytest.importorskip("veckit")
    paths = scoring_fixture(tmp_path / "data")
    args = score_args(paths, tmp_path / "metrics.json")
    args.max_input_mib = 0.001
    with pytest.raises(RelayError, match="densifies"):
        local_score(args)
    assert not args.out.exists()
    assert not args.out.with_suffix(".console.log").exists()


@pytest.mark.integration
def test_scorer_provenance_is_locked():
    pytest.importorskip("veckit")
    identity = scorer_identity()
    assert identity["version"] == "0.1.1"
    assert "score_h5ad.py" in identity["source_hashes"]
