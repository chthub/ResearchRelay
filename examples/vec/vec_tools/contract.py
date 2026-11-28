"""Board-specific structural checks; normalization requires independent provenance.

Every requirement comes from the board's own record in the published panels/index.json
(gene panel, cell limits, obs/obsm keys, floor model), plus the file rules on
https://virtualembryo.ai/challenge/evaluation?section=submissions&task={1,2,3}.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
from scipy import sparse

from researchrelay.common import RelayError, load_json, sha256

COORDS = "spatial_3D"
# Floor models named on https://virtualembryo.ai/challenge/baselines, with the tasks they anchor.
FLOOR_MODELS = {"copy_last": frozenset({"T1", "T2"}), "wt_identity": frozenset({"T3"})}
T2_SETTINGS = frozenset({"heart", "embryo"})
_KEY = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _names(record: dict, field: str) -> tuple[str, ...]:
    values = record.get(field) or []
    if not isinstance(values, list) or not all(
        isinstance(v, str) and _KEY.fullmatch(v) for v in values
    ):
        raise RelayError(f"Invalid {field} in index")
    if len(set(values)) != len(values):
        raise RelayError(f"Duplicate {field} in index")
    return tuple(values)


@dataclass(frozen=True)
class Panel:
    board: str
    genes: tuple[str, ...]
    min_cells: int
    max_cells: int
    needs_coords: bool
    index_sha256: str
    genes_sha256: str
    task: str = ""
    setting: str | None = None
    split: str | None = None
    target_ko: str | None = None
    floor_model: str | None = None
    obs_required: tuple[str, ...] = ()
    obsm_required: tuple[str, ...] = ()
    # Metrics with published floor/ceiling anchors are the ones that enter the board's rank.
    ranking_metrics: tuple[str, ...] = ()

    @classmethod
    def load(cls, directory: Path, board: str) -> Panel:
        index = directory / "index.json"
        records = load_json(index)
        if board not in records:
            raise RelayError(f"Unknown board: {board}; refresh public metadata")
        record = records[board]
        filename = record["genes_file"]
        if Path(filename).name != filename:
            raise RelayError("Unsafe gene-panel filename")
        gene_path = directory / filename
        genes = tuple(gene_path.read_text().splitlines())
        if not genes or any(not gene.strip() for gene in genes) or len(set(genes)) != len(genes):
            raise RelayError("Empty/duplicate gene panel")
        if len(genes) != record["n_genes"]:
            raise RelayError("Panel length differs from index")
        digest = sha256(gene_path)
        expected = record.get("genes_sha256")
        canonical = hashlib.sha256("\n".join(genes).encode()).hexdigest()
        # Official index hashes the ordered names WITHOUT a trailing newline.
        # Keep the raw byte hash as well for exact-file reproducibility.
        if expected and (
            len(expected) < 16
            or not any(value.startswith(expected) for value in (digest, canonical))
        ):
            raise RelayError("Panel SHA-256 differs from published index")
        lo, hi = int(record["min_cells"]), int(record["max_cells"])
        if not 0 < lo <= hi:
            raise RelayError("Invalid cell limits")
        task = board.split(":", 1)[0]
        if task not in ("T1", "T2", "T3") or record.get("task", task) != task:
            raise RelayError("Board task prefix differs from index task")
        needs_coords = bool(record.get("needs_coords"))
        obs_required = _names(record, "obs_required")
        obsm_required = _names(record, "obsm_required")
        if needs_coords and COORDS not in obsm_required:
            # Older/mock indexes only carry needs_coords; it still means obsm['spatial_3D'].
            obsm_required = (*obsm_required, COORDS)
        if COORDS in obsm_required and not needs_coords:
            raise RelayError("Index requires spatial_3D but needs_coords is false")
        if task in ("T2", "T3") and not needs_coords:
            raise RelayError("T2/T3 boards must require 3D coordinates")
        floor = record.get("floor_model")
        if floor is not None and task not in FLOOR_MODELS.get(floor, ()):
            raise RelayError(f"Unsupported floor_model {floor!r} for {task}; update the code")
        setting = record.get("setting")
        if task == "T2":
            if setting is not None and (
                setting not in T2_SETTINGS or board.split(":")[1] != setting
            ):
                raise RelayError("T2 setting differs from board name or is unknown")
        elif setting is not None:
            raise RelayError("Only T2 boards have a setting")
        target_ko = record.get("target_ko")
        if target_ko is not None and (task != "T3" or not isinstance(target_ko, str)):
            raise RelayError("target_ko is only valid on T3 boards")
        anchors = record.get("anchors") or {}
        if not isinstance(anchors, dict):
            raise RelayError("Invalid anchors in index")
        return cls(
            board,
            genes,
            lo,
            hi,
            needs_coords,
            sha256(index),
            digest,
            task=task,
            setting=setting,
            split=record.get("split"),
            target_ko=target_ko,
            floor_model=floor,
            obs_required=obs_required,
            obsm_required=obsm_required,
            ranking_metrics=tuple(sorted(anchors)),
        )


def _check_obsm(data: ad.AnnData, key: str) -> dict:
    if key not in data.obsm:
        raise RelayError(f"Missing obsm['{key}']")
    values = np.asarray(data.obsm[key])
    if values.ndim != 2 or values.shape[0] != data.n_obs:
        raise RelayError(f"obsm['{key}'] must have shape [n_cells, k]")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise RelayError(f"obsm['{key}'] must be finite and numeric")
    if key != COORDS:
        return {}
    # Official rule: cells x 3 or more, only the first three columns are read.
    if values.shape[1] < 3:
        raise RelayError("spatial_3D must be finite with shape [n_cells, >=3]")
    xyz = values[:, :3].astype(np.float64)
    rms = float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))
    warnings = []
    if values.shape[1] > 3:
        warnings.append("spatial_3D has more than 3 columns; the scorer reads only the first 3")
    if rms == 0:
        warnings.append("spatial_3D has zero spread; scale_log_ratio is undefined")
    return {"coordinate_columns": int(values.shape[1]), "warnings": warnings}


def validate(path: Path, panel: Panel, *, max_bytes: int = 1200 * 1024**2) -> dict:
    if path.stat().st_size > max_bytes:
        raise RelayError("Prediction exceeds upload size cap")
    data = ad.read_h5ad(path, backed="r")
    try:
        if not panel.min_cells <= data.n_obs <= panel.max_cells:
            raise RelayError(
                f"Cell count {data.n_obs} outside [{panel.min_cells}, {panel.max_cells}]"
            )
        if tuple(data.var_names) != panel.genes:
            raise RelayError("Gene names/order do not exactly match the board panel")
        if data.X is None or len(data.X.shape) != 2:
            raise RelayError("Missing two-dimensional X")
        dtype = str(data.X.dtype)
        if np.dtype(data.X.dtype).kind not in "fiu":
            raise RelayError("X must be a real numeric matrix")
        # Stream rows: do not densify the full transcriptome.
        for start in range(0, data.n_obs, 256):
            block = data.X[start : start + 256]
            values = np.asarray(cast(Any, block).data if sparse.issparse(block) else block)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise RelayError("X contains negative or non-finite values")
        for key in panel.obs_required:
            if key not in data.obs or bool(data.obs[key].isna().any()):
                raise RelayError(f"Missing or incomplete obs['{key}']")
        coords: dict = {}
        for key in panel.obsm_required:
            coords |= _check_obsm(data, key)
        return {
            "structural_ok": True,
            "board": panel.board,
            "task": panel.task,
            "cells": data.n_obs,
            "genes": data.n_vars,
            "dtype": dtype,
            "obs_checked": list(panel.obs_required),
            "obsm_checked": list(panel.obsm_required),
            "coordinate_columns": coords.get("coordinate_columns"),
            "warnings": coords.get("warnings", []),
            "floor_model": panel.floor_model,
            "sha256": sha256(path),
            "synthetic": bool(data.uns.get("vec_synthetic", False)),
            "normalization_verified": False,
            "normalization_note": "Finite/nonnegative checks cannot prove log1p normalization.",
            "coordinate_units_verified": False,
            "index_sha256": panel.index_sha256,
            "genes_sha256": panel.genes_sha256,
        }
    finally:
        data.file.close()
