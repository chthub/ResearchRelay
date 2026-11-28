"""Matched-WT identity predictor for the generic T3 program ABI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


def predict(request: dict, output: Path) -> None:
    parameters, inputs = request["parameters"], request["inputs"]
    panel_dir = Path(inputs[parameters["panel_input"]])
    panels = json.loads((panel_dir / "index.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for case in parameters["cases"]:
        board = case["delivery_board"] if request["phase"] == "delivery" else case["board"]
        panel = panels[board]
        genes = (panel_dir / panel["genes_file"]).read_text().splitlines()
        reference = ad.read_h5ad(inputs[case["reference"]])
        cells = min(reference.n_obs, panel["max_cells"])
        if cells < panel["min_cells"]:
            raise ValueError(f"Insufficient WT cells for {board}")
        rows = np.linspace(0, reference.n_obs - 1, cells, dtype=np.int64)
        source = reference[rows, genes]
        matrix = source.X
        if matrix is None:
            raise ValueError("WT expression matrix is missing")
        matrix = (
            sparse.csr_matrix(matrix).toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        )
        prediction = ad.AnnData(X=np.asarray(matrix, dtype=np.float32))
        prediction.obs_names = source.obs_names.tolist()
        prediction.var_names = genes
        prediction.obsm["spatial_3D"] = np.asarray(
            source.obsm["spatial_3D"], dtype=np.float32
        ).copy()
        destination = output / case["prediction"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        prediction.write_h5ad(destination)


if __name__ == "__main__":
    predict(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
