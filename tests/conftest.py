import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from vec_tools.baseline import make_fixture

from researchrelay import evidence
from researchrelay.common import write_json

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/public/2026-10-25-verified/index.json"


@pytest.fixture
def isolated_secret_scan(tmp_path, monkeypatch):
    """Give credential scanners only test-owned input files and environment variables."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(evidence, "PI_AUTH_FILE", str(tmp_path / "pi-auth.json"))
    for name in ("RELAY_DEEPSEEK_KEY_FILE", "RELAY_CLAUDE_KEY_FILE", "RELAY_GLM_TOKEN_FILE"):
        monkeypatch.setenv(name, str(tmp_path / name))
    for name in tuple(os.environ):
        if any(term in name.upper() for term in ("TOKEN", "API_KEY", "SECRET")):
            if name != "RELAY_GLM_TOKEN_FILE":
                monkeypatch.delenv(name, raising=False)


def pytest_addoption(parser):
    parser.addoption(
        "--full-suite",
        action="store_true",
        help="Allow the full suite, including integration; existing opt-in gates remain.",
    )


def pytest_configure(config):
    if config.getoption("help") or config.getoption("markers"):
        return
    if config.getoption("full_suite"):
        return
    selected = config.getoption("file_or_dir")
    if not selected:
        raise pytest.UsageError(
            "Specify test files/node IDs for targeted checks; use --full-suite for a full run."
        )
    test_root = config.rootpath / "tests"
    for node_id in selected:
        path = (config.invocation_params.dir / node_id.split("::", 1)[0]).resolve()
        if not path.is_relative_to(test_root.resolve()) or not path.is_file():
            raise pytest.UsageError(
                "Targeted checks require explicit files under tests/ (optionally ::test_name); "
                "directory-wide runs require --full-suite."
            )
    if not config.option.markexpr:
        config.option.markexpr = "not integration"


# Contract fields of the current T2/T3 boards, copied from the 2026-10-25 panels/index.json
# snapshot (data/ is untracked, so tests carry their own copy). Panels, cell limits and anchor
# values are replaced by small synthetic stand-ins; only the anchor names are kept.
BOARD_CONTRACTS = {
    "T2:heart:val_interp": {
        "task": "T2",
        "setting": "heart",
        "split": "val_interp",
        "target_ko": None,
        "floor_model": "copy_last",
        "needs_coords": True,
        "obs_required": [],
        "obsm_required": ["spatial_3D"],
    },
    "T2:heart:val_extrap": {
        "task": "T2",
        "setting": "heart",
        "split": "val_extrap",
        "target_ko": None,
        "floor_model": "copy_last",
        "needs_coords": True,
        "obs_required": [],
        "obsm_required": ["spatial_3D"],
    },
    "T2:embryo:val_interp": {
        "task": "T2",
        "setting": "embryo",
        "split": "val_interp",
        "target_ko": None,
        "floor_model": "copy_last",
        "needs_coords": True,
        "obs_required": [],
        "obsm_required": ["spatial_3D"],
    },
    "T3:gata4": {
        "task": "T3",
        "setting": None,
        "split": "val",
        "target_ko": "gata4",
        "floor_model": "wt_identity",
        "needs_coords": True,
        "obs_required": [],
        "obsm_required": ["spatial_3D"],
    },
}
T2_ANCHORS = [
    "d2_shape",
    "de_direction",
    "de_score",
    "mmd_u",
    "neighborhood_mmd",
    "occupancy_dice",
    "scale_log_ratio",
    "variogram",
]
T3_ANCHORS = ["de_direction", "de_score", "mmd_u", "severity_slope", "variogram"]
MOCK_GENES = 40
# The embryo boards drop genes the earlier stages never measured (Casp4, Pnliprp1).
DROPPED = {"T2:embryo:val_interp": 2}


@pytest.fixture
def fixture_dir(tmp_path: Path) -> Path:
    path = tmp_path / "fixture"
    make_fixture(path)
    return path


def write_stage(
    path: Path,
    genes: list[str],
    *,
    cells: int,
    seed: int,
    scale: float = 1.0,
    up: slice | None = None,
    down: slice | None = None,
    condition: str | None = None,
) -> Path:
    """Synthetic log1p-normalized 3D-MERFISH-like stage. No biological meaning."""
    # Per-gene baseline shared by all stages (keyed by gene number), so stages differ only by
    # sampling noise and the planted change.
    shared = np.random.default_rng(0).uniform(0.5, 3, (2, MOCK_GENES))
    shared[0, :6] += 3
    shared[1, 6:12] += 3
    base = shared[:, [int(gene.rsplit("_", 1)[1]) for gene in genes]]
    rng = np.random.default_rng(seed)
    labels = np.repeat(["mock_A", "mock_B"], cells // 2)
    rate = np.repeat(base, cells // 2, axis=0)
    if up is not None:
        rate[:, up] *= 4
    if down is not None:
        rate[:, down] *= 0.25
    counts = rng.poisson(rate).astype(np.float32)
    matrix = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 1000)
    obs = pd.DataFrame(
        {"celltype": labels}, index=np.asarray([f"{path.stem}_{i}" for i in range(cells)])
    )
    if condition is not None:
        obs["condition"] = condition
    data = ad.AnnData(
        X=matrix.astype(np.float32), obs=obs, var=pd.DataFrame(index=np.asarray(genes))
    )
    # Ellipsoid tissue, in the stage's own frame and units.
    data.obsm["spatial_3D"] = (rng.normal(size=(cells, 3)) * [3, 2, 1] * scale).astype(np.float32)
    data.uns["vec_synthetic"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(path)
    return path


def make_board_fixture(directory: Path, board: str) -> dict:
    """Mock panel + index record for one real board, plus synthetic source/target stages."""
    contract = BOARD_CONTRACTS[board]
    key = f"{board}:mock"
    all_genes = [f"MOCK_GENE_{i}" for i in range(MOCK_GENES)]
    panel = all_genes[DROPPED.get(board, 0) :]
    directory.mkdir(parents=True, exist_ok=True)
    genes_file = key.replace(":", "__") + ".genes.txt"
    (directory / genes_file).write_text("\n".join(panel) + "\n")
    anchors = T3_ANCHORS if contract["task"] == "T3" else T2_ANCHORS
    write_json(
        directory / "index.json",
        {
            key: {
                **contract,
                "key": key,
                "n_genes": len(panel),
                "genes_file": genes_file,
                "min_cells": 30,
                "max_cells": 60,
                "anchors": {name: {"floor": 0.0, "ceiling": 1.0} for name in anchors},
            }
        },
    )
    t3 = contract["task"] == "T3"
    # T2: the preceding stage lacks the dropped genes; T3: the matched WT has the full panel.
    source = write_stage(
        directory / ("wt.h5ad" if t3 else "reference.h5ad"),
        all_genes if t3 else panel,
        cells=80,
        seed=1,
        condition="WT" if t3 else None,
    )
    target = write_stage(
        directory / "target.h5ad",
        all_genes,
        cells=70,
        seed=2,
        scale=1.0 if t3 else 1.5,
        up=slice(12, 20),
        down=slice(20, 28),
        condition="Gata4_KO" if t3 else None,
    )
    return {"board": key, "panel_dir": directory, "source": source, "target": target}


@pytest.fixture(params=list(BOARD_CONTRACTS))
def board_fixture(request, tmp_path: Path) -> dict:
    return make_board_fixture(tmp_path / "board", request.param)


