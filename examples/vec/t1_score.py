"""T1's locked 10 x 10 scoring and paired gate, outside the generic harness.

Only X, var names and celltype are read. Matrices are read once, shared read-only
with ordinary fork workers, and materialized in the historical memory order.
No data hashes, provenance replay, candidate imports or environment scans.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import score_h5ad
from scipy import sparse
from score import InvalidPrediction, relative, transform
from t1_program import unchanged_baseline
from threadpoolctl import threadpool_limits

REPLICATIONS = [
    {"replicate_id": f"r{i}", "training_seed": 100 + i, "generation_seed": 100 + i}
    for i in range(1, 11)
]
SCORER_SEEDS = list(range(1000, 1010))
WEIGHTS = {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20}
_SHARED: dict = {}


def key(row: dict) -> tuple:
    return tuple(
        row[name] for name in ("replicate_id", "training_seed", "generation_seed", "scorer_seed")
    )


def compare(rows: list[dict], baseline: list[dict], minimum_gain: float) -> dict:
    expected = {
        (*key(rep | {"scorer_seed": seed}),) for rep in REPLICATIONS for seed in SCORER_SEEDS
    }
    measured = {key(row): row["metric"] for row in rows}
    reference = {key(row): row["metric"] for row in baseline}
    if (
        len(rows) != 100
        or len(baseline) != 100
        or set(measured) != expected
        or set(reference) != expected
    ):
        raise ValueError("T1 comparison needs exactly the locked 100 paired rows")
    if not all(math.isfinite(value) for value in [*measured.values(), *reference.values()]):
        raise ValueError("Comparison metrics must all be finite")
    gains = [measured[key(row)] - reference[key(row)] for row in rows]
    by_seed = {}
    for row, gain in zip(rows, gains, strict=True):
        by_seed.setdefault(key(row)[:3], []).append(gain)
    seed_gains = [math.fsum(by_seed[rep]) / 10 for rep in sorted(by_seed)]
    mean = math.fsum(seed_gains) / 10
    sd = math.sqrt(math.fsum((gain - mean) ** 2 for gain in seed_gains) / 9)
    half = 2.262157 * sd / math.sqrt(10)  # Same rounded df=9 t value as the old owner.
    ci95 = [mean - half, mean + half]
    effective = ci95[0] > 0
    meaningful = effective and mean >= minimum_gain
    return {
        "gains": gains,
        "seed_comparison": {
            "seed_gains": seed_gains,
            "seeds": 10,
            "seeds_higher": sum(gain > 0 for gain in seed_gains),
            "mean": mean,
            "ci95": ci95,
        },
        "effective_improvement": effective,
        "meaningful_improvement": meaningful,
        "reason": "meaningful"
        if meaningful
        else "real_below_minimum"
        if effective
        else "not_significant",
    }


def element(node: object) -> Any:
    if not isinstance(node, (h5py.Group, h5py.Dataset)):
        raise ValueError("Invalid AnnData element")
    return ad.io.read_elem(node)


def load_matrix(path: Path, genes: list[str], *, prediction: bool = False) -> tuple:
    """Read only the expression matrix and the two needed index fields, once."""
    with h5py.File(path, "r") as handle:
        var = handle["var"]
        if not isinstance(var, h5py.Group):
            raise ValueError("Missing var table")
        names = list(map(str, element(var[var.attrs.get("_index", "_index")])))
        if len(names) != len(set(names)) or (prediction and names != genes):
            raise InvalidPrediction("Prediction genes/order differ from panel")
        columns = {name: i for i, name in enumerate(names)}
        if any(gene not in columns for gene in genes):
            raise ValueError("Input is missing panel genes")
        matrix = element(handle["X"])
        if not hasattr(matrix, "ndim") or matrix.ndim != 2:
            raise ValueError("Expression matrix must be two-dimensional")
        if names != genes:
            matrix = matrix[:, [columns[gene] for gene in genes]]
        matrix = matrix.astype(np.float32, copy=False)
        obs = handle["obs"]
        if not isinstance(obs, h5py.Group):
            raise ValueError("Missing obs table")
        if "celltype" in obs:
            labels = np.asarray(element(obs["celltype"])).astype(str)
        elif prediction:
            labels = np.full(matrix.shape[0], "NA")
        else:
            raise ValueError("Scorer truth/reference require celltype")
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(values).all() or (values < 0).any():
        raise InvalidPrediction("Expression must be finite and nonnegative")
    if prediction:
        matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    return matrix, labels


def dense(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _draw(seed: int) -> list[dict]:
    reference, ref_labels = _SHARED["reference"]
    target, target_labels = _SHARED["truth"]
    rng = np.random.default_rng(seed)
    nr, nt = round(0.1 * reference.shape[0]), round(0.1 * target.shape[0])
    if nr < 1 or nt < 2:
        raise ValueError("Too few cells for the locked subsampling protocol")
    ri = np.sort(rng.choice(reference.shape[0], nr, replace=False))
    ti = np.sort(rng.choice(target.shape[0], nt, replace=False))
    positions = np.random.default_rng(0).permutation(nt)[: nt // 2]
    # Preserve old validation_data.select_rows/_draw_worker reduction order.
    ref_x = np.asfortranarray(dense(reference[ri]))
    sampled = np.asfortranarray(dense(target[ti]))
    truth_x, truth_labels = sampled[positions], target_labels[ti][positions]
    del sampled, ref_labels
    metrics, panel = score_h5ad._load_task_metrics("T1")
    result = []
    de_globals = panel.de_score.__globals__
    de_genes = de_globals["de_genes"]
    de_defaults = panel.de_score.__defaults__
    fixed_genes = None

    def draw_de_genes(condition, reference, *args, **kwargs):
        nonlocal fixed_genes
        if condition is truth_x and reference is ref_x and args == de_defaults and not kwargs:
            if fixed_genes is None:
                fixed_genes = de_genes(condition, reference, *args, **kwargs)
            return fixed_genes
        return de_genes(condition, reference, *args, **kwargs)

    # The installed de_score only reads these arrays; restore its one global on exit.
    de_globals["de_genes"] = draw_de_genes
    try:
        # One native thread per draw leaves the CPU budget to the fork workers.
        with threadpool_limits(limits=1):
            probe = metrics.train_frozen_probe(truth_x, truth_labels)
            for rep, (pred_x, pred_labels) in zip(
                REPLICATIONS, _SHARED["predictions"], strict=True
            ):
                raw = panel.score_task1_v2(
                    pred_x, pred_labels, truth_x, truth_labels, ref_x, probe=probe, seed=0
                )
                primary = {
                    name: float(raw[name]) if raw.get(name) is not None else None
                    for name in WEIGHTS
                }
                headline, skills = transform(primary, _SHARED["anchors"], WEIGHTS)
                if headline is None:
                    raise InvalidPrediction("A required T1 ranking metric is missing or non-finite")
                result.append(
                    {
                        **rep,
                        "scorer_seed": seed,
                        "metric": headline,
                        "components": {
                            name: {"raw": primary[name], "skill": skills[name]} for name in WEIGHTS
                        },
                    }
                )
    finally:
        de_globals["de_genes"] = de_genes
    print(f"T1 draw {seed}: {len(result)} rows completed", flush=True)
    return result


def summary(
    rows: list[dict], baseline: list[dict], parameters: dict, *, reused: bool = False
) -> dict:
    comparison = compare(rows, baseline, float(parameters.get("minimum_gain", 1.0)))
    headline = math.fsum(row["metric"] for row in rows) / len(rows)
    baseline_mean = math.fsum(row["metric"] for row in baseline) / len(baseline)
    component_scores = {}
    for name, weight in WEIGHTS.items():
        candidate = {
            field: math.fsum(row["components"][name][field] for row in rows) / len(rows)
            for field in ("raw", "skill")
        }
        reference = {
            field: math.fsum(row["components"][name][field] for row in baseline) / len(baseline)
            for field in ("raw", "skill")
        }
        delta = {field: candidate[field] - reference[field] for field in ("raw", "skill")}
        component_scores[name] = {
            "candidate": candidate,
            "baseline": reference,
            "delta": delta,
            "weighted_gain": weight * delta["skill"],
        }
    # Keep legacy gain diagnostics, but allow the task to set an absolute target.
    goal_metrics = {}
    numerical_goal = comparison["meaningful_improvement"]
    if "goal_score" in parameters:
        goal_score = float(parameters["goal_score"])
        if not math.isfinite(goal_score):
            raise ValueError("goal_score must be finite")
        score_target_met = headline >= goal_score
        goal_metrics = {"goal_score": goal_score, "score_target_met": score_target_met}
        numerical_goal = score_target_met and comparison["effective_improvement"]
    # Non-significant candidates tie the fixed baseline; the planner selects delivery.
    selection_score = headline if comparison["effective_improvement"] else baseline_mean
    return {
        "valid": True,
        "score": selection_score,
        "passed": numerical_goal and not parameters.get("require_method_review", False),
        "metrics": {
            "rows": rows,
            "headline": headline,
            "baseline_mean": baseline_mean,
            "component_scores": component_scores,
            "selection_score": selection_score,
            **comparison,
            **goal_metrics,
            "reused_baseline": reused,
            "official_score": False,
        },
        "feedback": f"T1:val / E10.5: {comparison['reason']}; 100 paired rows / 10 seeds. "
        "Numerical gates are in metrics; task-defined method coverage needs final review.",
    }


def _worker_count(parameters: dict) -> int:
    capacity = max(1, len(os.sched_getaffinity(0)))
    workers = min(len(SCORER_SEEDS), capacity, int(parameters.get("scoring_workers", capacity)))
    if workers < 1:
        raise ValueError("scoring_workers must be positive")
    return workers


def evaluate(request: dict) -> dict:
    global _SHARED
    parameters = request["parameters"]
    panel_dir = Path(request["inputs"][parameters.get("panel_input", "panels")])
    panel = json.loads((panel_dir / "index.json").read_text())["T1:val"]
    genes = (panel_dir / relative(panel["genes_file"])).read_text().splitlines()
    if len(genes) != panel["n_genes"] or len(set(genes)) != len(genes):
        raise ValueError("Invalid T1 gene panel")
    package = json.loads(Path(request["private_inputs"]["baseline"]).read_text())
    baseline = package["rows"]
    protocol = json.loads(Path(request["private_inputs"]["protocol"]).read_text())
    if protocol["sampling"]["subsample_seeds"] != SCORER_SEEDS:
        raise ValueError("Protocol differs from locked T1 sampling seeds")
    anchors = {
        name: {k: protocol["metrics"][name][k] for k in ("floor", "ceiling")} for name in WEIGHTS
    }
    if anchors != panel["anchors"] or any(
        protocol["metrics"][name]["weight"] != WEIGHTS[name] for name in WEIGHTS
    ):
        raise ValueError("Protocol and panel metrics differ")
    if package["conditions"]["replications"] != [
        rep | {"scorer_seeds": SCORER_SEEDS} for rep in REPLICATIONS
    ]:
        raise ValueError("Baseline replication protocol differs")
    root = Path(request.get("generated", request["candidate"]))
    if parameters.get("reuse_baseline") and (root / "reuse-baseline.json").is_file():
        candidate = Path(request["candidate"])
        baseline_source = Path(request["inputs"]["baseline_source"])
        if not unchanged_baseline(candidate, baseline_source):
            return {
                "valid": False,
                "score": None,
                "passed": False,
                "feedback": "Baseline score reuse requires the unchanged complete source set",
            }
        return summary(baseline, baseline, parameters, reused=True)
    predictions = []
    try:
        for rep in REPLICATIONS:
            path = root / (rep["replicate_id"] + ".h5ad")
            if path.is_symlink() or not path.is_file():
                raise InvalidPrediction("Missing or symlinked T1 prediction")
            try:
                loaded = load_matrix(path, genes, prediction=True)
            except InvalidPrediction:
                raise
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                raise InvalidPrediction(
                    f"Cannot read T1 prediction {path.name}: {error}"
                ) from error
            if not panel["min_cells"] <= loaded[0].shape[0] <= panel["max_cells"]:
                raise InvalidPrediction("Prediction cells outside T1:val limits")
            predictions.append(loaded)
        _SHARED = {
            "predictions": predictions,
            "anchors": anchors,
            "reference": load_matrix(Path(request["inputs"]["reference"]), genes),
            "truth": load_matrix(Path(request["private_inputs"]["truth"]), genes),
        }
        workers = _worker_count(parameters)
        if workers == 1:
            draws = [_draw(seed) for seed in SCORER_SEEDS]
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("fork")
            ) as pool:
                draws = list(pool.map(_draw, SCORER_SEEDS))
        rows = [row for draw in draws for row in draw]
    except InvalidPrediction as error:
        return {"valid": False, "score": None, "passed": False, "feedback": str(error)}
    finally:
        _SHARED = {}
    return summary(rows, baseline, parameters)


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    result = evaluate(request)
    Path(sys.argv[2]).write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
