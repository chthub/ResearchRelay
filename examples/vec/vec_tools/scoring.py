"""Pinned local raw metrics with explicit provenance and numeric health checks."""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from researchrelay.common import RelayError, load_json, require_new, sha256, utc_now, write_json

from .contract import COORDS, Panel, validate

COMMIT = "cc3859ab2a2305efc4544815d3f44f660efa77d4"
PRIMARY = {
    "T1": {"de_score", "de_direction", "mmd_u", "variogram"},
    "T2": {
        "de_score",
        "de_direction",
        "mmd_u",
        "variogram",
        "d2_shape",
        "occupancy_dice",
        "scale_log_ratio",
        "neighborhood_mmd",
    },
    "T3": {"de_score", "de_direction", "severity_slope", "mmd_u", "variogram"},
}


def scorer_identity() -> dict:
    try:
        dist = importlib.metadata.distribution("veckit")
    except importlib.metadata.PackageNotFoundError:
        raise RelayError(
            "Install pinned optional scorer: uv sync --locked --extra scoring"
        ) from None
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if (
        direct.get("url") != "https://github.com/aristoteleo/veckit.git"
        or direct.get("vcs_info", {}).get("commit_id") != COMMIT
    ):
        raise RelayError("Installed scorer does not match the approved pinned Git commit")
    source_hashes = {}
    for file in dist.files or []:
        if file.suffix == ".py":
            # Record the actual installed code, not only its declared package version.
            path = Path(str(dist.locate_file(file)))
            source_hashes[str(file)] = sha256(path)
    return {"version": dist.version, "commit": COMMIT, "source_hashes": source_hashes}


def metric_health(payload: dict, task: str, ranking: set[str] | None = None) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("metrics"), dict):
        raise RelayError("Scorer output is missing its metric dictionary")
    metrics = payload["metrics"]
    ranked = PRIMARY[task] if ranking is None else ranking
    problems = []
    for name in sorted(set(metrics) | ranked):
        value = metrics.get(name)
        if name not in metrics:
            kind = "missing"
        elif value is None:
            kind = "null"
        elif type(value) not in (int, float):
            kind = "nonnumeric"
        elif not math.isfinite(value):
            kind = "nonfinite"
        else:
            continue
        problems.append({"metric": name, "kind": kind, "ranking_metric": name in ranked})
    return {
        "primary_metrics_finite": not any(p["ranking_metric"] for p in problems),
        "all_metrics_finite": not problems,
        "metric_problems": problems,
    }


def _board(args) -> tuple[Panel | None, str | None]:
    """Optional board context: panel, cell limits, obsm keys, setting and ranked metrics."""
    board, panel_dir = getattr(args, "board", None), getattr(args, "panel_dir", None)
    if bool(board) != bool(panel_dir):
        raise RelayError("Specify both --panel-dir and --board, or neither")
    setting = getattr(args, "setting", None)
    if not board or not panel_dir:
        return None, (setting or "heart") if args.task == "T2" else None
    panel = Panel.load(Path(panel_dir), board)
    if panel.task != args.task:
        raise RelayError(f"--task {args.task} differs from board task {panel.task}")
    if args.task != "T2":
        return panel, None
    if setting and panel.setting and setting != panel.setting:
        raise RelayError(f"--setting {setting} differs from board setting {panel.setting}")
    return panel, setting or panel.setting or "heart"


def _align(path: Path, panel: Panel, role: str, output: Path) -> Path:
    """Subset a target/reference stage to the board panel (veckit takes it from the reference).

    Boards use the ordered intersection of the stages they load (e.g. the embryo boards drop two
    genes the earlier stages never measured), so a released stage can carry extra genes.
    """
    data = ad.read_h5ad(path, backed="r")
    try:
        if not data.var_names.is_unique:
            raise RelayError(f"{role} has duplicate gene names")
        if tuple(data.var_names) == panel.genes:
            return path
        missing = set(panel.genes) - set(data.var_names)
        if missing:
            raise RelayError(f"{role} is missing {len(missing)} board panel genes")
        selected = data[:, list(panel.genes)].to_memory()
    finally:
        data.file.close()
    matrix = selected.X
    if matrix is None:
        raise RelayError(f"{role} has no expression matrix")
    aligned = ad.AnnData(
        X=sparse.csr_matrix(matrix) if sparse.issparse(matrix) else np.asarray(matrix),
        obs=pd.DataFrame(index=selected.obs_names.copy()),
        var=pd.DataFrame(index=np.asarray(panel.genes)),
    )
    if "celltype" in selected.obs:
        aligned.obs["celltype"] = selected.obs["celltype"].to_numpy()
    if COORDS in selected.obsm:
        aligned.obsm[COORDS] = np.asarray(selected.obsm[COORDS])
    aligned.uns["vec_synthetic"] = bool(selected.uns.get("vec_synthetic", False))
    aligned.write_h5ad(output)
    return output


def local_score(args) -> dict:
    identity = scorer_identity()
    if args.timeout_seconds <= 0 or args.max_input_mib <= 0:
        raise RelayError("Scoring time and memory guards must be positive")
    if "login" in os.uname().nodename:
        raise RelayError("Run local scoring on an allocated compute node")
    panel, setting = _board(args)
    outputs = [
        args.out,
        args.out.with_suffix(".provenance.json"),
        args.out.with_suffix(".console.log"),
    ]
    aligned_paths = {
        role: args.out.with_suffix(f".{role}.aligned.h5ad") for role in ("target", "reference")
    }
    for output in [*outputs, *aligned_paths.values()]:
        require_new(output)
    structural = validate(args.input, panel) if panel else None
    records = {}
    dense_bytes = 0
    for role in ("input", "target", "reference"):
        path = getattr(args, role).resolve()
        if not path.is_file():
            raise RelayError(f"Missing {role} file")
        data = ad.read_h5ad(path, backed="r")
        try:
            if not data.n_obs or not data.n_vars:
                raise RelayError(f"Empty {role} expression matrix")
            if args.task in ("T2", "T3") and COORDS not in data.obsm:
                raise RelayError(
                    f"{role} lacks obsm['{COORDS}'] required by the {args.task} scorer"
                )
            if role == "target" and (
                "celltype" not in data.obs or data.obs["celltype"].astype(str).nunique() < 2
            ):
                raise RelayError("target needs obs['celltype'] with >=2 types for the frozen probe")
            genes = len(panel.genes) if panel else data.n_vars
            dense_bytes += data.n_obs * genes * 4
            records[role] = {
                "path": str(path),
                "sha256": sha256(path),
                "cells": data.n_obs,
                "genes": data.n_vars,
                "synthetic": bool(data.uns.get("vec_synthetic", False)),
            }
        finally:
            data.file.close()
    if dense_bytes > args.max_input_mib * 1024**2:
        raise RelayError(
            "Scorer densifies all three inputs; dense input estimate exceeds guard. "
            "Allocate more memory or design an explicitly recorded subsampling step."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored = {role: Path(records[role]["path"]) for role in records}
    if panel:
        for role, aligned in aligned_paths.items():
            scored[role] = _align(scored[role], panel, role, aligned)
            if scored[role] == aligned:
                records[role]["aligned_to_panel"] = {
                    "path": str(aligned),
                    "sha256": sha256(aligned),
                }
    command = [
        sys.executable,
        "-m",
        "score_h5ad",
        "--task",
        args.task,
        "--input",
        str(scored["input"]),
        "--target",
        str(scored["target"]),
        "--wt" if args.task == "T3" else "--reference",
        str(scored["reference"]),
        "--seed",
        str(args.seed),
        "--out",
        str(args.out),
    ]
    if args.task == "T2":
        assert setting is not None
        command.extend(["--setting", setting])
    ranking = set(panel.ranking_metrics) if panel and panel.ranking_metrics else PRIMARY[args.task]
    # Limit thread use for the initial integration. These are not scientific experiments.
    env = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[variable] = "1"
    started = time.monotonic()
    started_utc = utc_now()
    timed_out = False
    proc = None
    log = args.out.with_suffix(".console.log")
    with log.open("x") as handle:
        try:
            proc = subprocess.Popen(
                command, stdout=handle, stderr=subprocess.STDOUT, env=env, start_new_session=True
            )
            try:
                proc.wait(timeout=args.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    assert proc is not None
    report = {
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "official_hidden_score": False,
        "task": args.task,
        "seed": args.seed,
        "setting": setting,
        "board": panel.board if panel else None,
        "board_contract": None
        if panel is None
        else {
            "index_sha256": panel.index_sha256,
            "genes_sha256": panel.genes_sha256,
            "floor_model": panel.floor_model,
            "target_ko": panel.target_ko,
            "split": panel.split,
            "structural_ok": bool(structural and structural["structural_ok"]),
        },
        "ranking_metrics": sorted(ranking),
        "ranking_metrics_source": "board anchors in index.json"
        if panel and panel.ranking_metrics
        else "built-in task default",
        "files": records,
        "synthetic": any(record["synthetic"] for record in records.values()),
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "scorer": identity,
        "dense_input_bytes": dense_bytes,
        "memory_note": "Input estimate only; metrics/PCA/temporary copies need extra memory.",
        "input_unchanged": all(sha256(Path(r["path"])) == r["sha256"] for r in records.values()),
        "prediction_equals_target": records["input"]["sha256"] == records["target"]["sha256"],
        "reference_equals_target": records["reference"]["sha256"] == records["target"]["sha256"],
        "warning": "Local raw metrics. Use website ranking weights, not code comments.",
    }
    report["runtime_warning"] = "RuntimeWarning" in log.read_text(errors="replace")
    try:
        if timed_out:
            raise RelayError(f"Local scoring timed out; inspect {log}")
        if proc.returncode != 0:
            raise RelayError(f"Local scoring failed; inspect {log}")
        if not report["input_unchanged"]:
            raise RelayError("Scoring inputs changed during execution")
        payload = load_json(args.out)
        report["health"] = metric_health(payload, args.task, ranking)
        report["result_sha256"] = sha256(args.out)
        if not report["health"]["primary_metrics_finite"]:
            raise RelayError(
                "Local scoring produced invalid ranking metrics; see provenance and raw log"
            )
    finally:
        write_json(args.out.with_suffix(".provenance.json"), report)
    return {
        "local_score_file": str(args.out),
        "log": str(log),
        "official_hidden_score": False,
        "synthetic": report["synthetic"],
        "health": report["health"],
        "runtime_warning": report["runtime_warning"],
    }
