"""T2 (spatial) and T3 (knockout) board contracts, floors and local scoring on synthetic data."""

from argparse import Namespace

import anndata as ad
import numpy as np
import pytest
from conftest import BOARD_CONTRACTS, SNAPSHOT, T2_ANCHORS, T3_ANCHORS, write_stage
from vec_tools.baseline import copy_last
from vec_tools.contract import Panel, validate
from vec_tools.scoring import local_score

from researchrelay.common import RelayError, load_json, write_json

# Shared rejection paths need one board per task; happy paths retain all four boards.
REPRESENTATIVE_BOARDS = ["T2:heart:val_interp", "T3:gata4"]


def floor(fixture, tmp_path, **kwargs):
    panel = Panel.load(fixture["panel_dir"], fixture["board"])
    output = tmp_path / "prediction.h5ad"
    copy_last(fixture["source"], output, panel, normalization="log1p_normalized", **kwargs)
    return output, panel


def drop_coords(data):
    del data.obsm["spatial_3D"]


def rewrite(path, change):
    data = ad.read_h5ad(path)
    data = change(data) or data
    data.write_h5ad(path)


def test_snapshot_matches_embedded_contracts():
    if not SNAPSHOT.is_file():
        pytest.skip("Local public snapshot not present")
    index = load_json(SNAPSHOT)
    for board, contract in BOARD_CONTRACTS.items():
        record = index[board]
        assert {k: record[k] for k in contract} == contract
        anchors = T3_ANCHORS if contract["task"] == "T3" else T2_ANCHORS
        assert sorted(record["anchors"]) == anchors
        panel = Panel.load(SNAPSHOT.parent, board)
        assert panel.obsm_required == ("spatial_3D",)
        assert (panel.min_cells, panel.max_cells) == (record["min_cells"], record["max_cells"])


def test_panel_carries_board_contract(board_fixture):
    panel = Panel.load(board_fixture["panel_dir"], board_fixture["board"])
    contract = BOARD_CONTRACTS[board_fixture["board"].removesuffix(":mock")]
    assert panel.task == contract["task"]
    assert panel.floor_model == contract["floor_model"]
    assert panel.target_ko == contract["target_ko"]
    assert panel.setting == contract["setting"]
    assert panel.obsm_required == ("spatial_3D",)
    assert set(panel.ranking_metrics) == set(T3_ANCHORS if panel.task == "T3" else T2_ANCHORS)


def test_floor_baseline_is_valid(board_fixture, tmp_path):
    output, panel = floor(board_fixture, tmp_path)
    report = validate(output, panel)
    assert report["structural_ok"] and report["synthetic"]
    assert report["cells"] == 60  # default sample clipped to the board maximum
    assert report["coordinate_columns"] == 3
    assert report["warnings"] == []
    receipt = load_json(output.with_suffix(".provenance.json"))
    assert receipt["floor_model"] == panel.floor_model
    assert receipt["method"] == f"sampled_{panel.floor_model}"
    data = ad.read_h5ad(output)
    source = ad.read_h5ad(board_fixture["source"])
    assert tuple(data.var_names) == panel.genes
    assert data.obsm["spatial_3D"].dtype == np.float32
    # Coordinates are carried from the source stage in its own frame and units.
    coords = {tuple(row) for row in source.obsm["spatial_3D"]}
    assert all(tuple(row) in coords for row in data.obsm["spatial_3D"])


@pytest.mark.parametrize("board_fixture", REPRESENTATIVE_BOARDS, indirect=True)
@pytest.mark.parametrize(
    "mutation,message",
    [
        ("missing", "spatial_3D"),
        ("two_columns", "spatial_3D"),
        ("nan", "spatial_3D"),
        ("text", "spatial_3D"),
        ("order", "Gene names/order"),
        ("few_cells", "outside"),
        ("negative", "negative"),
    ],
)
def test_invalid_predictions_rejected(board_fixture, tmp_path, mutation, message):
    output, panel = floor(board_fixture, tmp_path)

    def change(data):
        if mutation == "missing":
            del data.obsm["spatial_3D"]
        elif mutation == "two_columns":
            data.obsm["spatial_3D"] = data.obsm["spatial_3D"][:, :2]
        elif mutation == "nan":
            data.obsm["spatial_3D"][0, 1] = np.inf
        elif mutation == "text":
            data.obsm["spatial_3D"] = np.full((data.n_obs, 3), "x")
        elif mutation == "order":
            return data[:, ::-1].copy()
        elif mutation == "few_cells":
            return data[: panel.min_cells - 1].copy()
        else:
            data.X[0, 0] = -1

    rewrite(output, change)
    with pytest.raises(RelayError, match=message):
        validate(output, panel)


def test_extra_coordinate_columns_accepted_with_warning(board_fixture, tmp_path):
    output, panel = floor(board_fixture, tmp_path)

    def change(data):
        data.obsm["spatial_3D"] = np.hstack([data.obsm["spatial_3D"], np.ones((data.n_obs, 1))])

    rewrite(output, change)
    report = validate(output, panel)
    assert report["coordinate_columns"] == 4
    assert any("first 3" in warning for warning in report["warnings"])


def test_obs_required_is_read_from_index(board_fixture, tmp_path):
    output, _ = floor(board_fixture, tmp_path)
    index_path = board_fixture["panel_dir"] / "index.json"
    index = load_json(index_path)
    index[board_fixture["board"]]["obs_required"] = ["condition"]
    write_json(index_path, index, exclusive=False)
    panel = Panel.load(board_fixture["panel_dir"], board_fixture["board"])
    with pytest.raises(RelayError, match="obs\\['condition'\\]"):
        validate(output, panel)


def test_source_without_coordinates_fails(board_fixture, tmp_path):
    rewrite(board_fixture["source"], drop_coords)
    with pytest.raises(RelayError, match="spatial_3D"):
        floor(board_fixture, tmp_path)


@pytest.mark.parametrize("board_fixture", REPRESENTATIVE_BOARDS, indirect=True)
@pytest.mark.parametrize(
    "field,value,message",
    [
        ("floor_model", "copy_last_v9", "floor_model"),
        ("needs_coords", False, "spatial_3D|coordinates"),
        ("task", "T1", "task"),
    ],
)
def test_inconsistent_index_rejected(board_fixture, field, value, message):
    index_path = board_fixture["panel_dir"] / "index.json"
    index = load_json(index_path)
    index[board_fixture["board"]][field] = value
    write_json(index_path, index, exclusive=False)
    with pytest.raises(RelayError, match=message):
        Panel.load(board_fixture["panel_dir"], board_fixture["board"])


def test_wrong_floor_for_task_rejected(board_fixture):
    index_path = board_fixture["panel_dir"] / "index.json"
    index = load_json(index_path)
    record = index[board_fixture["board"]]
    record["floor_model"] = "copy_last" if record["task"] == "T3" else "wt_identity"
    write_json(index_path, index, exclusive=False)
    with pytest.raises(RelayError, match="floor_model"):
        Panel.load(board_fixture["panel_dir"], board_fixture["board"])


def test_t2_setting_must_match_board_name(tmp_path):
    from conftest import make_board_fixture

    fixture = make_board_fixture(tmp_path / "b", "T2:heart:val_interp")
    index_path = fixture["panel_dir"] / "index.json"
    index = load_json(index_path)
    index[fixture["board"]]["setting"] = "embryo"
    write_json(index_path, index, exclusive=False)
    with pytest.raises(RelayError, match="setting"):
        Panel.load(fixture["panel_dir"], fixture["board"])


def test_wt_identity_refuses_knockout_source(tmp_path):
    from conftest import make_board_fixture

    fixture = make_board_fixture(tmp_path / "b", "T3:gata4")
    fixture["source"] = fixture["target"]  # the Gata4 KO stage is not the wild type
    with pytest.raises(RelayError, match="knockout"):
        floor(fixture, tmp_path)


def score_args(fixture, prediction, output, **extra):
    task = fixture["board"].split(":")[0]
    values = {
        "input": prediction,
        "target": fixture["target"],
        "reference": fixture["source"],
        "out": output,
        "task": task,
        "setting": None,
        "seed": 42,
        "timeout_seconds": 60,
        "max_input_mib": 128,
        "board": fixture["board"],
        "panel_dir": fixture["panel_dir"],
    }
    values.update(extra)
    return Namespace(**values)


@pytest.mark.integration
def test_floor_scores_locally_with_finite_ranking_metrics(board_fixture, tmp_path):
    pytest.importorskip("veckit")
    prediction, panel = floor(board_fixture, tmp_path)
    output = tmp_path / "score.json"
    result = local_score(score_args(board_fixture, prediction, output))
    assert result["synthetic"]
    assert result["health"]["primary_metrics_finite"]
    assert not result["runtime_warning"]
    metrics = load_json(output)["metrics"]
    for name in panel.ranking_metrics:
        assert np.isfinite(metrics[name]), name
    receipt = load_json(output.with_suffix(".provenance.json"))
    assert receipt["board"] == board_fixture["board"]
    assert receipt["ranking_metrics"] == sorted(panel.ranking_metrics)
    assert receipt["setting"] == panel.setting
    assert receipt["board_contract"]["structural_ok"]
    assert receipt["input_unchanged"]
    # Only the embryo board's target carries genes outside the panel and needs an aligned copy.
    aligned = receipt["files"]["target"].get("aligned_to_panel")
    assert (aligned is not None) == (len(panel.genes) < 40)
    if panel.task == "T3":
        # wt_identity has no response of its own: the finite worst-severity floor, log(1e-3).
        assert metrics["severity_slope"] == pytest.approx(np.log(1e-3), abs=1e-3)


@pytest.mark.integration
def test_scoring_validates_input_against_board(board_fixture, tmp_path):
    prediction, _ = floor(board_fixture, tmp_path)
    rewrite(prediction, drop_coords)
    pytest.importorskip("veckit")
    args = score_args(board_fixture, prediction, tmp_path / "score.json")
    with pytest.raises(RelayError, match="spatial_3D"):
        local_score(args)
    assert not args.out.with_suffix(".console.log").exists()


@pytest.mark.integration
def test_scoring_rejects_conflicting_task_or_setting(tmp_path):
    pytest.importorskip("veckit")
    from conftest import make_board_fixture

    fixture = make_board_fixture(tmp_path / "b", "T2:embryo:val_interp")
    prediction, _ = floor(fixture, tmp_path)
    with pytest.raises(RelayError, match="setting"):
        local_score(score_args(fixture, prediction, tmp_path / "a.json", setting="heart"))
    with pytest.raises(RelayError, match="task"):
        local_score(score_args(fixture, prediction, tmp_path / "b.json", task="T3"))


@pytest.mark.integration
def test_target_needs_celltypes_for_probe(tmp_path):
    pytest.importorskip("veckit")
    from conftest import make_board_fixture

    fixture = make_board_fixture(tmp_path / "b", "T3:gata4")
    prediction, _ = floor(fixture, tmp_path)
    fixture["target"] = write_stage(
        tmp_path / "one_type.h5ad", [f"MOCK_GENE_{i}" for i in range(40)], cells=40, seed=3
    )

    def one_type(data):
        data.obs["celltype"] = "only"

    rewrite(fixture["target"], one_type)
    with pytest.raises(RelayError, match="celltype"):
        local_score(score_args(fixture, prediction, tmp_path / "c.json"))
