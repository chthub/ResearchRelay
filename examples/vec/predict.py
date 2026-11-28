"""Engineering example: package explicitly supplied forecasts, not a scientific baseline.

Replace this candidate program with a model for research. Each case explicitly names
its already-predicted public input; nothing is inferred from private scoring files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    parameters = request["parameters"]
    panels = Path(request["inputs"][parameters["panel_input"]])
    index = json.loads((panels / "index.json").read_text())
    for case in parameters["cases"]:
        delivery = request["phase"] == "delivery"
        board = case.get("delivery_board", case["board"]) if delivery else case["board"]
        key = "delivery_prediction_input" if delivery else "prediction_input"
        source = Path(request["inputs"][case[key]])
        data = ad.read_h5ad(source)
        genes = (panels / index[board]["genes_file"]).read_text().splitlines()
        name = case["prediction"]
        if name.startswith("/") or any(p in {"", ".", ".."} for p in name.split("/")):
            raise ValueError("Prediction filename must be relative")
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        data[:, genes].copy().write_h5ad(destination)


if __name__ == "__main__":
    main()
