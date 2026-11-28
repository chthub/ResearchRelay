"""Exercise the full T1 matrix shape without allocating a dense 129 MB array."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from vec_tools.contract import Panel, validate

from researchrelay.common import write_json


def test_full_t1_shape_sparse(tmp_path):
    genes = [f"MOCK_GENE_{i}" for i in range(32285)]
    (tmp_path / "mock.genes.txt").write_text("\n".join(genes) + "\n")
    write_json(
        tmp_path / "index.json",
        {
            "T1:mock": {
                "n_genes": 32285,
                "genes_file": "mock.genes.txt",
                "min_cells": 1000,
                "max_cells": 5118,
                "needs_coords": False,
            },
        },
    )
    cells = 1000
    matrix = sparse.csr_matrix(
        (np.full(cells, np.log1p(1), dtype=np.float32), (np.arange(cells), np.arange(cells))),
        shape=(cells, len(genes)),
    )
    data = ad.AnnData(X=matrix, var=pd.DataFrame(index=np.asarray(genes)))
    data.uns["vec_synthetic"] = True
    data.write_h5ad(tmp_path / "prediction.h5ad")
    report = validate(tmp_path / "prediction.h5ad", Panel.load(tmp_path, "T1:mock"))
    assert report["cells"] == 1000
    assert report["genes"] == 32285
    assert report["synthetic"] is True
