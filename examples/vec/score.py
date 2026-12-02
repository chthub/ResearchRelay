"""Ordinary VEC evaluator. Reads each H5AD once; no harness/domain imports or hashing."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import score_h5ad
from scipy import sparse
from threadpoolctl import threadpool_limits

_SHARED: list[dict] = []

WEIGHTS = {
    "T1": {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20},
    "T2": {
        "de_score": 0.125,
        "de_direction": 0.125,
        "mmd_u": 0.15,
        "variogram": 0.10,
        "d2_shape": 1 / 12,
        "occupancy_dice": 1 / 12,
        "scale_log_ratio": 1 / 12,
        "neighborhood_mmd": 0.25,
    },
    "T3": {
        "de_score": 0.30,
        "de_direction": 0.25,
        "severity_slope": 0.25,
        "mmd_u": 0.12,
        "variogram": 0.08,
    },
}
ABSOLUTE = {"scale_log_ratio", "severity_slope"}


class InvalidPrediction(ValueError):
    pass


def relative(value: str) -> str:
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError("Prediction names must be relative paths")
    return value


def transform(raw: dict, anchors: dict, weights: dict) -> tuple[float | None, dict]:
    if set(weights) != set(anchors) or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("Ranking weights must match anchors and sum to one")
    skills = {}
    complete = True
    for name, weight in weights.items():
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Metric weights must be finite and nonnegative")
        value = raw.get(name)
        floor, ceiling = (float(anchors[name][key]) for key in ("floor", "ceiling"))
        if not math.isfinite(floor) or not math.isfinite(ceiling) or floor == ceiling:
            raise ValueError("Anchors need distinct finite floor and ceiling")
        if value is None or not math.isfinite(value):
            skills[name] = 0.0
            complete = False
            continue
        if name in ABSOLUTE:
            value, floor, ceiling = abs(value), abs(floor), abs(ceiling)
        distance_floor = abs(ceiling - floor)
        distance = ceiling - value if ceiling > floor else value - ceiling
        denominator = distance_floor + distance
        skills[name] = 100.0 * (
            1.0 if denominator <= 1e-9 else min(distance_floor / denominator, 1.0)
        )
    return (sum(weights[name] * skills[name] for name in weights) if complete else None), skills


def board_summary(rows: list[dict], weights: dict[str, dict]) -> dict:
    """Per-board means of score, raw metrics, skills and weighted skill contributions."""
    boards: dict[str, list[dict]] = {}
    for row in rows:
        boards.setdefault(row["board"], []).append(row)
    summary = {}
    for board, items in boards.items():
        scores = [row["score"] for row in items if row["score"] is not None]
        names = list(items[0]["skills"])
        board_weights = weights[board]

        def mean(values: list) -> float | None:
            finite = [float(value) for value in values if value is not None]
            return sum(finite) / len(finite) if len(finite) == len(values) else None

        skills = {name: mean([row["skills"][name] for row in items]) for name in names}
        summary[board] = {
            "rows": len(items),
            "score_mean": sum(scores) / len(scores) if len(scores) == len(items) else None,
            "raw_mean": {name: mean([row["raw"].get(name) for row in items]) for name in names},
            "skill_mean": skills,
            "weighted_skill": {
                name: None if skills[name] is None else board_weights[name] * skills[name]
                for name in names
            },
        }
    return summary


def _worker_count(parameters: dict, tasks: int) -> int:
    capacity = max(1, len(os.sched_getaffinity(0)) // 2)
    workers = min(capacity, tasks, int(parameters.get("scoring_workers", capacity)))
    if workers < 1:
        raise ValueError("scoring_workers must be positive")
    return workers


def _init_worker() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(min(2, len(os.sched_getaffinity(0))))


def _draw(job: tuple[int, int]) -> list[dict]:
    group_index, seed = job
    group = _SHARED[group_index]
    reference, truth = group["reference"], group["truth"]
    sampling = group["sampling"]
    fraction = float(sampling["fraction"])
    rng = np.random.default_rng(seed)
    nr, nt = round(fraction * len(reference[0])), round(fraction * len(truth[0]))
    if nr < 1 or nt < 2:
        raise ValueError("Sampling produced too few reference/truth cells")
    ri = np.sort(rng.choice(len(reference[0]), nr, replace=False))
    ti = np.sort(rng.choice(len(truth[0]), nt, replace=False))
    if sampling["split_half"]:
        ti = ti[np.random.default_rng(sampling["half_seed"]).permutation(nt)[: nt // 2]]
    ref_x, true_x, true_ct = reference[0][ri], truth[0][ti], truth[2][ti]
    if len(np.unique(true_ct)) < 2:
        raise ValueError("Truth partition needs at least two celltype labels for probe")
    rows = []
    # Probe fitting is much faster with one thread on the development boards.
    with threadpool_limits(limits=1):
        probe = group["metrics"].train_frozen_probe(true_x, true_ct)
    # Two metric threads preserve the locked rows; one changes a rounded T2 MMD.
    with threadpool_limits(limits=min(2, len(os.sched_getaffinity(0)))):
        for case, pred in group["predictions"]:
            if group["task"] == "T1":
                args = (pred[0], pred[2], true_x, true_ct, ref_x)
            else:
                args = (pred[0], pred[1], pred[2], true_x, truth[1][ti], true_ct, ref_x)
            raw = group["function"](*args, probe=probe, seed=sampling["metric_seed"])
            weights = case.get("weights", WEIGHTS[group["task"]])
            anchors = case.get("anchors", group["panel"].get("anchors"))
            if anchors is None:
                raise ValueError("This board has no anchors; supply explicit case anchors")
            primary = {
                name: float(raw[name])
                if raw.get(name) is not None and math.isfinite(float(raw[name]))
                else None
                for name in weights
            }
            score, skills = transform(primary, anchors, weights)
            weight = float(case.get("weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Case weights must be finite positive numbers")
            rows.append(
                {
                    "board": group["board"],
                    "prediction": case["prediction"],
                    "seed": seed,
                    "raw": primary,
                    "skills": skills,
                    "score": score,
                    "weight": weight,
                }
            )
    return rows


def evaluate(request: dict) -> dict:
    global _SHARED
    parameters = request["parameters"]
    cases = parameters["cases"]
    if not cases:
        raise ValueError("At least one explicit scoring case is required")
    if len({case["board"] for case in cases}) != len(cases):
        raise ValueError("Each scoring case must use a distinct board")
    panel_dir = Path(request["inputs"][parameters["panel_input"]])
    panels = json.loads((panel_dir / "index.json").read_text())
    sampling = parameters["sampling"]
    seeds = sampling["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Explicit unique sampling seeds are required")
    fraction = float(sampling["fraction"])
    if not 0 < fraction <= 1:
        raise ValueError("Sampling fraction must be in (0, 1]")
    loaded: dict[Path, ad.AnnData] = {}
    selected: dict[tuple, tuple] = {}
    modules = {}
    groups: dict[tuple, list] = {}
    rows = []
    board_weights: dict[str, dict] = {}

    def load(path: Path, genes: tuple[str, ...], task: str, prediction: bool = False):
        path = path.resolve(strict=True)
        if path not in loaded:
            loaded[path] = ad.read_h5ad(path)
        key = (path, genes, task, prediction)
        if key in selected:
            return selected[key]
        data = loaded[path]
        error = InvalidPrediction if prediction else ValueError
        if not data.var_names.is_unique or not data.n_obs or not data.n_vars:
            raise error("Empty matrix or duplicate genes")
        if prediction and tuple(data.var_names) != genes:
            raise error("Prediction gene order must exactly match the board panel")
        if not set(genes).issubset(data.var_names):
            raise error("Input is missing board panel genes")
        aligned = data[:, list(genes)]
        matrix = aligned.X
        if matrix is None:
            raise error("Expression matrix is missing")
        matrix = (
            sparse.csr_matrix(matrix).toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        )
        matrix = np.asarray(matrix, dtype=np.float32)
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise error("Expression must be finite nonnegative, already-normalized data")
        coordinates = None
        if task in {"T2", "T3"}:
            if "spatial_3D" not in aligned.obsm:
                raise error("T2/T3 require obsm['spatial_3D']")
            coordinates = np.asarray(aligned.obsm["spatial_3D"], dtype=np.float32)
            if coordinates.shape != (data.n_obs, 3) or not np.isfinite(coordinates).all():
                raise error("spatial_3D must be finite cells x 3")
        labels = (
            np.asarray(aligned.obs["celltype"]).astype(str)
            if "celltype" in aligned.obs
            else np.full(data.n_obs, "NA")
        )
        selected[key] = (matrix, coordinates, labels)
        return selected[key]

    try:
        for case in cases:
            board = case["board"]
            panel = panels[board]
            groups.setdefault((board, case["reference"], case["truth"]), []).append(case)
            if panel["task"] not in WEIGHTS:
                raise ValueError("Unsupported VEC task")
        for (board, reference_name, truth_name), predictions in groups.items():
            panel = panels[board]
            task = panel["task"]
            genes = tuple((panel_dir / relative(panel["genes_file"])).read_text().splitlines())
            if not genes or len(genes) != len(set(genes)) or len(genes) != panel["n_genes"]:
                raise ValueError("Invalid board gene panel")
            reference = load(Path(request["inputs"][reference_name]), genes, task)
            truth = load(Path(request["private_inputs"][truth_name]), genes, task)
            if task not in modules:
                modules[task] = score_h5ad._load_task_metrics(task)
            metrics, metric_panel = modules[task]
            function = getattr(
                metric_panel,
                {"T1": "score_task1_v2", "T2": "score_task2_v2", "T3": "score_task3_v2"}[task],
            )
            prepared = []
            for case in predictions:
                prediction_path = Path(request["generated"])
                for part in Path(relative(case["prediction"])).parts:
                    prediction_path = prediction_path / part
                    if prediction_path.is_symlink():
                        raise InvalidPrediction("Generated predictions cannot contain symlinks")
                try:
                    pred = load(prediction_path, genes, task, prediction=True)
                except (OSError, KeyError, ValueError) as error:
                    raise InvalidPrediction(str(error)) from error
                if not panel["min_cells"] <= len(pred[0]) <= panel["max_cells"]:
                    raise InvalidPrediction("Prediction cell count is outside board limits")
                prepared.append((case, pred))
                board_weights[board] = dict(case.get("weights", WEIGHTS[task]))
            _SHARED.append(
                {
                    "board": board,
                    "task": task,
                    "panel": panel,
                    "sampling": sampling,
                    "reference": reference,
                    "truth": truth,
                    "predictions": prepared,
                    "metrics": metrics,
                    "function": function,
                }
            )
        loaded_count = len(loaded)
        # Only aligned arrays are needed in children; release the original AnnData objects.
        loaded.clear()
        jobs = [(index, seed) for index in range(len(_SHARED)) for seed in seeds]
        workers = _worker_count(parameters, len(jobs))
        if workers == 1:
            draws = [_draw(job) for job in jobs]
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("fork"), initializer=_init_worker
            ) as pool:
                draws = list(pool.map(_draw, jobs))
        rows = [row for draw in draws for row in draw]
    except InvalidPrediction as error:
        return {
            "valid": False,
            "score": None,
            "passed": False,
            "metrics": {"rows": rows},
            "feedback": str(error),
        }
    finally:
        _SHARED = []
    complete = all(row["score"] is not None for row in rows)
    score = (
        sum(row["weight"] * row["score"] for row in rows) / sum(row["weight"] for row in rows)
        if complete
        else None
    )
    goal = parameters.get("goal_score")
    return {
        "valid": complete,
        "score": score,
        "passed": score is not None and goal is not None and score >= float(goal),
        "metrics": {
            "rows": rows,
            "board_summary": board_summary(rows, board_weights),
            "loaded_h5ad_files": loaded_count,
            "scoring_workers": workers,
            "official_score": False,
        },
        "feedback": "Local VEC evaluation; no goal configured"
        if goal is None
        else "Local VEC evaluation; explicit goal_score applied",
    }


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    result = evaluate(request)
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
