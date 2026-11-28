"""Memory-bounded inventory of an authorized AnnData file; never infer normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
from scipy import sparse

from researchrelay.common import RelayError, load_json, sha256

from .contract import Panel


def inspect_data(path: Path, panel: Panel | None = None, *, chunk_cells: int = 128) -> dict:
    if chunk_cells <= 0:
        raise RelayError("chunk_cells must be positive")
    data = ad.read_h5ad(path, backed="r")
    try:
        if data.X is None or len(data.X.shape) != 2 or not data.n_obs or not data.n_vars:
            raise RelayError("Data must have a nonempty two-dimensional expression matrix")
        if np.dtype(data.X.dtype).kind not in "fiu":
            raise RelayError("Expression matrix must contain real numeric values")
        n_values = data.n_obs * data.n_vars
        negative = nonfinite = nonzero = 0
        total = 0.0
        minimum = maximum = None
        zero_library_cells = 0
        sparse_input = None
        for start in range(0, data.n_obs, chunk_cells):
            block = data.X[start : start + chunk_cells]
            is_sparse = sparse.issparse(block)
            sparse_input = is_sparse
            if is_sparse:
                block = sparse.csr_matrix(block)
                block.sum_duplicates()
                # Explicit stored zeros are not expression; count them as implicit zeros.
                block.eliminate_zeros()
                values = np.asarray(cast(Any, block).data)
                shape = cast(tuple[int, int], block.shape)
                implicit_zeros = shape[0] * shape[1] - block.nnz
                row_nonzeros = np.asarray(block.getnnz(axis=1))
            else:
                values = np.asarray(block)
                implicit_zeros = 0
                row_nonzeros = np.count_nonzero(values, axis=1)
            zero_library_cells += int(np.count_nonzero(row_nonzeros == 0))
            finite = np.isfinite(values)
            nonfinite += int(values.size - np.count_nonzero(finite))
            valid = values[finite]
            negative += int(np.count_nonzero(valid < 0))
            nonzero += int(np.count_nonzero(valid))
            total += float(np.sum(valid, dtype=np.float64))
            if valid.size or implicit_zeros:
                low = float(valid.min()) if valid.size else 0.0
                high = float(valid.max()) if valid.size else 0.0
                if implicit_zeros:
                    low, high = min(low, 0.0), max(high, 0.0)
                minimum = low if minimum is None else min(minimum, low)
                maximum = high if maximum is None else max(maximum, high)
        if not np.isfinite(total):
            raise RelayError("Expression sum overflowed; inspect the input scale")
        celltypes = None
        missing_labels = None
        if "celltype" in data.obs:
            labels = data.obs["celltype"]
            missing_labels = int(labels.isna().sum())
            celltypes = {str(k): int(v) for k, v in labels.value_counts().items() if v > 0}
        panel_report = None
        if panel:
            present = set(data.var_names)
            missing = [gene for gene in panel.genes if gene not in present]
            panel_report = {
                "board": panel.board,
                "genes_required": len(panel.genes),
                "missing_genes": len(missing),
                "extra_genes": len(present - set(panel.genes)),
                "exact_order": tuple(data.var_names) == panel.genes,
                "can_align": not missing and data.var_names.is_unique,
                "index_sha256": panel.index_sha256,
                "genes_sha256": panel.genes_sha256,
            }
        coordinates = None
        if "spatial_3D" in data.obsm:
            coords = np.asarray(data.obsm["spatial_3D"])
            coordinates = {"shape": list(coords.shape), "finite": bool(np.isfinite(coords).all())}
        digest = sha256(path)
        receipt_path = path.with_suffix(path.suffix + ".source.json")
        receipt = None
        if receipt_path.exists():
            source = load_json(receipt_path)
            receipt = {
                "receipt_sha256": sha256(receipt_path),
                "matches_file": source.get("sha256") == digest,
                "official_checksum_verified": source.get("official_checksum_verified") is True,
            }
        finite_values = n_values - nonfinite
        return {
            "file": path.name,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "cells": data.n_obs,
            "genes": data.n_vars,
            "dtype": str(data.X.dtype),
            "sparse": sparse_input,
            "synthetic": bool(data.uns.get("vec_synthetic", False)),
            "unique_gene_names": bool(data.var_names.is_unique),
            "expression": {
                "total_values": n_values,
                "finite_values": finite_values,
                "nonfinite_values": nonfinite,
                "negative_values": negative,
                "nonzero_finite_values": nonzero,
                "zero_expression_cells": zero_library_cells,
                "minimum_finite": minimum,
                "maximum_finite": maximum,
                "mean_finite": total / finite_values if finite_values else None,
                "finite_nonnegative": nonfinite == 0 and negative == 0,
            },
            "celltypes": celltypes,
            "missing_celltype_labels": missing_labels,
            "panel": panel_report,
            "coordinates": coordinates,
            "download_receipt": receipt,
            "normalization_verified": False,
            "log1p_metadata_present": "log1p" in data.uns,
            "normalization_note": "Values/metadata alone cannot prove normalization.",
            "cell_count_note": "Submission cell limits do not apply to training files.",
        }
    finally:
        data.file.close()
