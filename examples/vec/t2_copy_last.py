"""T2 copy_last on a fixed released-stage working copy, using the generic ABI."""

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
    sampling = parameters["sampling"]
    output.mkdir(parents=True, exist_ok=True)
    for case in parameters["cases"]:
        if request["phase"] == "delivery":
            if "delivery_board" not in case:
                continue
            board = case["delivery_board"]
        else:
            board = case["board"]
        panel = panels[board]
        genes = (panel_dir / panel["genes_file"]).read_text().splitlines()
        reference = ad.read_h5ad(inputs[case["reference"]])
        # Official floors copy every cell of the 10% scorer working copy.
        # Its original draw is unpublished: freeze the first declared local draw.
        cells = min(round(float(sampling["fraction"]) * reference.n_obs), panel["max_cells"])
        if cells < panel["min_cells"]:
            raise ValueError(f"Insufficient working-copy cells for {board}")
        rows = np.sort(
            np.random.default_rng(sampling["seeds"][0]).choice(
                reference.n_obs, cells, replace=False
            )
        )
        source = reference[rows, genes]
        matrix = source.X
        if matrix is None:
            raise ValueError("Preceding-stage expression matrix is missing")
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
