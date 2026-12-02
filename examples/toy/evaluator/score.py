"""Locked toy scorer: R^2 of the generated predictions on the private answers.

Usage: score.py REQUEST_JSON RESULT_JSON. Runs in the evaluator sandbox, the only place
the answers are mounted. It reads the files the candidate generated and never imports or
executes candidate code.
"""

import csv
import json
import math
import sys
from pathlib import Path


def column(path: Path, name: str) -> list[float]:
    with path.open(newline="") as handle:
        return [float(row[name]) for row in csv.DictReader(handle)]


def score(request: dict) -> dict:
    truth = column(Path(request["private_inputs"]["answers"]), "y")
    try:
        predicted = column(Path(request["generated"]) / "predictions.csv", "y")
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        return invalid(f"predictions.csv must have a numeric column y: {error}")
    if len(predicted) != len(truth):
        return invalid(f"expected {len(truth)} predictions, got {len(predicted)}")
    if not all(math.isfinite(value) for value in predicted):
        return invalid("predictions must be finite")
    mean = math.fsum(truth) / len(truth)
    total = math.fsum((t - mean) ** 2 for t in truth)
    try:
        residual = math.fsum((p - t) ** 2 for p, t in zip(predicted, truth, strict=True))
    except OverflowError:
        return invalid("prediction errors are too large to score")
    r2 = 1 - residual / total
    if not math.isfinite(r2):
        return invalid("prediction errors are too large to score")
    rmse = math.sqrt(residual / len(truth))
    target = request["parameters"]["target_r2"]
    return {
        "valid": True,
        "score": r2,
        "passed": r2 >= target,
        "metrics": {"r2": r2, "rmse": rmse, "target_r2": target},
        "feedback": f"held-out R^2 {r2:.4f} (target {target}), RMSE {rmse:.4f}",
    }


def invalid(feedback: str) -> dict:
    return {"valid": False, "score": None, "passed": False, "feedback": feedback}


if __name__ == "__main__":
    result = score(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(result) + "\n")
