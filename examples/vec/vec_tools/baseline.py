"""Deterministic sampled copy_last/wt_identity. No double normalization.

The floor model comes from the board's index record (https://virtualembryo.ai/challenge/baselines):
copy_last (T1/T2) returns the last observed training stage's cells, on T2 with their 3D coordinates;
wt_identity (T3) returns the matched wild type at the target stage, keeping its coordinates. Which
file is that stage is the operator's choice and is recorded, never guessed from the data.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from researchrelay.common import RelayError, require_new, sha256, write_json

from .contract import COORDS, Panel, validate

SOURCE_ROLE = {
    "copy_last": "last observed training stage before the target (official T1/T2 floor)",
    "wt_identity": "matched wild type at the target stage (official T3 floor)",
}


def floor_model(panel: Panel) -> str:
    if panel.floor_model is not None:
        return panel.floor_model
    # Legacy/mock indexes without floor_model: the task decides, as on the baselines page.
    return "wt_identity" if panel.task == "T3" else "copy_last"


def _conditions(data) -> dict[str, int] | None:
    if "condition" not in data.obs:
        return None
    counts = data.obs["condition"].astype(str).value_counts()
    return {str(k): int(v) for k, v in counts.items() if v > 0}


def copy_last(
    source: Path,
    output: Path,
    panel: Panel,
    *,
    cells: int | None = None,
    seed: int = 0,
    normalization: str,
) -> dict:
    if normalization != "log1p_normalized":
        raise RelayError("Confirm input normalization explicitly; no automatic transformation")
    require_new(output)
    receipt = output.with_suffix(".provenance.json")
    require_new(receipt)
    method = floor_model(panel)
    data = ad.read_h5ad(source, backed="r")
    try:
        conditions = _conditions(data)
        if method == "wt_identity" and conditions and panel.target_ko:
            # Released T3 files label genotype in obs['condition']; a knockout is not the wild type.
            ko = [c for c in conditions if panel.target_ko.lower() in c.lower()]
            if ko:
                raise RelayError(f"wt_identity source contains target knockout cells: {ko}")
        if not data.var_names.is_unique:
            raise RelayError("Source has duplicate gene names")
        missing = set(panel.genes) - set(data.var_names)
        if missing:
            raise RelayError(f"Source is missing {len(missing)} panel genes")
        n = max(panel.min_cells, min(data.n_obs, panel.max_cells, 2000)) if cells is None else cells
        if not panel.min_cells <= n <= min(panel.max_cells, data.n_obs):
            raise RelayError("Requested sample violates cell limits or requires replacement")
        source_cells = data.n_obs
        rows = np.sort(np.random.default_rng(seed).choice(data.n_obs, n, replace=False))
        selected = data[rows, list(panel.genes)].to_memory()
        if selected.X is None:
            raise RelayError("Source has no expression matrix")
        matrix = (
            sparse.csr_matrix(selected.X) if sparse.issparse(selected.X) else np.asarray(selected.X)
        )
        prediction = ad.AnnData(
            X=matrix.astype(np.float32),
            obs=pd.DataFrame(index=np.asarray([f"pred_{i}" for i in range(n)])),
            var=pd.DataFrame(index=np.asarray(panel.genes)),
        )
        prediction.uns["vec_synthetic"] = bool(data.uns.get("vec_synthetic", False))
        for key in panel.obsm_required:
            if key not in selected.obsm:
                raise RelayError(f"Source lacks obsm['{key}'] needed for this board")
            values = np.asarray(selected.obsm[key], dtype=np.float32)
            # The scorer reads only x, y, z; carry the source stage's own frame and units unchanged.
            prediction.obsm[key] = values[:, :3] if key == COORDS else values
        for key in panel.obs_required:
            if key not in selected.obs:
                raise RelayError(f"Source lacks obs['{key}'] needed for this board")
            prediction.obs[key] = selected.obs[key].to_numpy()
        output.parent.mkdir(parents=True, exist_ok=True)
        prediction.write_h5ad(output, compression="gzip")
    finally:
        data.file.close()
    result = validate(output, panel)
    write_json(
        receipt,
        {
            **result,
            "method": f"sampled_{method}",
            "floor_model": method,
            "source_role": SOURCE_ROLE[method],
            "source_cells": source_cells,
            "source_conditions": conditions,
            "target_ko": panel.target_ko,
            "setting": panel.setting,
            "seed": seed,
            "source_sha256": sha256(source),
            "normalization_assertion": normalization,
            "normalization_source": "operator declaration, not inferred from numeric values",
            "agent_generated": False,
            "sampled_without_replacement": True,
        },
    )
    return result


def make_fixture(directory: Path) -> dict:
    """Tiny, unmistakably synthetic fixture. No biological claims or official eligibility."""
    directory.mkdir(parents=True, exist_ok=False)
    genes = [f"MOCK_GENE_{i}" for i in range(12)]
    rng = np.random.default_rng(42)
    counts = rng.poisson(2, (40, len(genes))).astype(np.float32)
    # A documented synthetic normalization, not an assumption about the official release.
    normalized = counts / counts.sum(axis=1, keepdims=True) * 100
    data = ad.AnnData(
        X=np.log1p(normalized),
        obs=pd.DataFrame(
            {"celltype": ["mock_A"] * 20 + ["mock_B"] * 20},
            index=np.asarray([f"mock_{i}" for i in range(40)]),
        ),
        var=pd.DataFrame(index=np.asarray(genes)),
    )
    data.uns["vec_synthetic"] = True
    data.obsm["spatial_3D"] = rng.normal(size=(40, 3)).astype(np.float32)
    data.write_h5ad(directory / "synthetic.h5ad")
    (directory / "mock.genes.txt").write_text("\n".join(genes) + "\n")
    write_json(
        directory / "index.json",
        {
            f"{task}:mock": {
                "n_genes": len(genes),
                "genes_file": "mock.genes.txt",
                "min_cells": 10,
                "max_cells": 30,
                "needs_coords": task != "T1",
            }
            for task in ("T1", "T2", "T3")
        },
    )
    return {"synthetic_only": True, "path": str(directory), "cells": 40, "genes": 12}
