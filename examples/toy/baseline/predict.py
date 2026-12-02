"""Fixed toy baseline: a least-squares line through the training points.

Usage: predict.py REQUEST_JSON OUTPUT_DIRECTORY
"""

import csv
import json
import sys
from pathlib import Path
from statistics import linear_regression


def column(path: str, name: str) -> list[float]:
    with open(path, newline="") as handle:
        return [float(row[name]) for row in csv.DictReader(handle)]


request = json.loads(Path(sys.argv[1]).read_text())
inputs = request["inputs"]
slope, intercept = linear_regression(column(inputs["train"], "x"), column(inputs["train"], "y"))
predictions = (slope * x + intercept for x in column(inputs["query"], "x"))
with open(Path(sys.argv[2]) / "predictions.csv", "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["y"])
    writer.writerows([f"{value:.6f}"] for value in predictions)
