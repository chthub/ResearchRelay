"""Public-panel and saved spatial prediction checks; never open private truth."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from researchrelay.harness.runfiles import frozen_task, mount_snapshots, read_json


def _names(group):
    return group[group.attrs.get("_index", "_index")].asstr()[:].tolist()


def _matrix(group) -> Any:
    """HDF5's dynamic array/sparse encoding boundary, without densifying CSR/CSC."""
    import h5py
    import numpy as np
    from scipy import sparse

    if isinstance(group, h5py.Dataset):
        return np.asarray(group[:])
    constructor = (
        sparse.csc_matrix if group.attrs["encoding-type"] == "csc_matrix" else sparse.csr_matrix
    )
    return constructor(
        (group["data"][:], group["indices"][:], group["indptr"][:]),
        shape=tuple(group.attrs["shape"]),
    )


def check(run: Path, parameters: dict, *, wt_mapping: bool = False) -> list[dict]:
    import h5py
    import numpy as np
    from scipy import sparse

    mounts = {
        m["target"]: m.get("source") for snapshot in mount_snapshots(run) for m in snapshot["paths"]
    }
    panel_source = mounts.get("/inputs/data/" + parameters.get("panel_input", "panels"))
    panel_root = Path(panel_source) if panel_source else None
    panels = read_json(panel_root / "index.json", strict=True) if panel_root else {}
    cases = parameters.get("cases", [])
    if not cases and wt_mapping:
        cases = [
            {
                "board": "T3:gata4",
                "delivery_board": "T3:bcatenin",
                "prediction": "prediction.h5ad",
                "reference": "reference",
            }
        ]
    checks = []
    for case in cases:
        if not case.get("delivery_board"):
            continue
        filename, board = case["prediction"], case["delivery_board"]
        path = run / "delivery" / filename
        result = {"file": filename, "board": board, "exists": path.is_file()}
        if not path.is_file():
            result["passed"] = False
            checks.append(result)
            continue
        panel = panels.get(board)
        expected = (
            (panel_root / panel["genes_file"]).read_text().splitlines()
            if panel and panel_root
            else None
        )
        handle: Any = h5py.File(path, "r")
        with handle as h:
            x = _matrix(h["X"])
            values = x.data if sparse.issparse(x) else x
            finite = bool(np.isfinite(values).all() and (values >= 0).all())
            if sparse.issparse(x):
                x = x.tocsr()
                x.sum_duplicates()
                x.eliminate_zeros()
                positives = np.asarray((x > 0).sum(axis=1)).ravel()
                counts = x.astype(np.float64).copy()
                counts.data = np.expm1(counts.data)
                totals = np.asarray(counts.sum(axis=1)).ravel()
            else:
                positives = np.count_nonzero(x > 0, axis=1)
                totals = np.expm1(x.astype(np.float64)).sum(axis=1)
            genes, ids = _names(h["var"]), _names(h["obs"])
            coordinates = np.asarray(h["obsm/spatial_3D"][:]) if "obsm/spatial_3D" in h else None
            coordinate_shape = coordinates is not None and coordinates.shape == (x.shape[0], 3)
            coordinate_finite = (
                bool(np.isfinite(coordinates).all()) if coordinates is not None else False
            )
            bounds = [panel["min_cells"], panel["max_cells"]] if panel else None
            result.update(
                shape=list(x.shape),
                ordered_panel=genes == expected if expected is not None else None,
                gene_count_matches=x.shape[1] == len(expected) if expected is not None else None,
                finite_nonnegative=finite,
                unique_ids=len(ids) == len(set(ids)) == x.shape[0],
                unique_genes=len(genes) == len(set(genes)) == x.shape[1],
                bounds=bounds,
                cells_in_bounds=bounds[0] <= x.shape[0] <= bounds[1] if bounds else None,
                coordinates=list(coordinates.shape) if coordinates is not None else None,
                coordinate_shape=coordinate_shape,
                coordinates_finite=coordinate_finite,
                positive_genes_per_cell={
                    "denominator": x.shape[0],
                    "mean": float(np.mean(positives)),
                    "min": int(positives.min()),
                    "quantiles": np.quantile(positives, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
                    "below_100": int(np.sum(positives < 100)),
                    "below_500": int(np.sum(positives < 500)),
                },
                cp10k_range=[float(totals.min()), float(totals.max())]
                if np.isfinite(totals).all()
                else None,
                max_cp10k_error=float(np.max(abs(totals - 10000)))
                if np.isfinite(totals).all()
                else None,
            )
            result["passed"] = all(
                result[k] is True
                for k in (
                    "ordered_panel",
                    "gene_count_matches",
                    "finite_nonnegative",
                    "unique_ids",
                    "unique_genes",
                    "cells_in_bounds",
                    "coordinate_shape",
                    "coordinates_finite",
                )
            )
            result["uns_keys"] = list(h.get("uns", {}))
            if wt_mapping:
                genotype = h.get("uns", {}).get("requested_genotype")
                result["requested_genotype"] = (
                    genotype.asstr()[()]
                    if isinstance(genotype, h5py.Dataset) and genotype.shape == ()
                    else None
                )
                # Only a source already declared as a PUBLIC role input is eligible.
                # No evaluator.private_inputs or private delivery overrides are opened.
                reference = mounts.get("/inputs/data/" + case.get("reference", "reference"))
                mapping: dict[str, Any] = {
                    "status": "unknown",
                    "source": "public_role_reference_mount",
                }
                task_path = frozen_task(run)
                private = (
                    read_json(task_path, strict=True).get("evaluator", {}).get("private_inputs", {})
                    if task_path
                    else {}
                )
                blocked = reference and (
                    any(part in {"T2-val", "T3-val"} for part in Path(reference).parts)
                    or any(
                        Path(reference).resolve() == Path(p).resolve()
                        or Path(p).resolve() in Path(reference).resolve().parents
                        for p in private.values()
                    )
                )
                if blocked:
                    mapping["reason"] = "Reference is private; contents not opened"
                if reference and not blocked and Path(reference).is_file():
                    wt_handle: Any = h5py.File(reference, "r")
                    with wt_handle as wt:
                        wt_ids = _names(wt["obs"])
                        wt_genes = _names(wt["var"])
                        index = {name: i for i, name in enumerate(wt_ids)}
                        gene_index = {name: i for i, name in enumerate(wt_genes)}
                        known = (
                            len(index) == len(wt_ids)
                            and all(name in index for name in ids)
                            and all(g in gene_index for g in genes)
                        )
                        mapping.update(
                            status="checked", source_rows_found=known, wt_rows=len(wt_ids)
                        )
                        if known:
                            rows = np.array([index[name] for name in ids])
                            cols = [gene_index[g] for g in genes]
                            wt_coords = np.asarray(wt["obsm/spatial_3D"][:])[rows].astype(
                                np.float32
                            )
                            mapping["coordinate_match_exact_float32"] = (
                                coordinates is not None and np.array_equal(coordinates, wt_coords)
                            )
                            mapping["linspace_rows_exact"] = np.array_equal(
                                rows, np.linspace(0, len(wt_ids) - 1, len(ids), dtype=np.int64)
                            )
                            # Match the prior closeouts' float32 expression comparison.
                            original = _matrix(wt["X"])[rows][:, cols]
                            original = (
                                original.toarray()
                                if sparse.issparse(original)
                                else np.asarray(original)
                            )
                            dense = x.toarray() if sparse.issparse(x) else np.asarray(x)
                            mapping["changed_rows"] = int(np.any(dense != original, axis=1).sum())
                            mapping["expression_comparison"] = (
                                "Exact stored values on matched public WT IDs/panel; "
                                "not prediction accuracy"
                            )
                result["wt_mapping"] = mapping
        checks.append(result)
    return checks
