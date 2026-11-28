import json

import anndata as ad
import numpy as np
import pytest
from scipy import sparse
from vec_tools.contract import Panel
from vec_tools.inspect_data import inspect_data

from researchrelay.common import RelayError, sha256, write_json


def test_inventory_does_not_impose_submission_cell_limits(fixture_dir):
    report = inspect_data(fixture_dir / "synthetic.h5ad", Panel.load(fixture_dir, "T1:mock"))
    assert report["cells"] == 40  # Submission cap is 30, input is still valid.
    assert report["genes"] == 12
    assert sum(report["celltypes"].values()) == 40
    assert report["panel"]["exact_order"]
    assert report["normalization_verified"] is False
    assert report["expression"]["finite_nonnegative"]


@pytest.mark.parametrize("make_sparse", [False, True])
def test_numeric_summary_matches_numpy(fixture_dir, make_sparse):
    path = fixture_dir / "synthetic.h5ad"
    data = ad.read_h5ad(path)
    matrix = np.asarray(data.X).copy()
    matrix[0] = 0
    data.X = sparse.csr_matrix(matrix) if make_sparse else matrix
    data.write_h5ad(path)
    report = inspect_data(path, chunk_cells=7)
    stats = report["expression"]
    assert stats["zero_expression_cells"] == 1
    assert stats["nonzero_finite_values"] == np.count_nonzero(matrix)
    assert stats["minimum_finite"] == float(matrix.min())
    assert stats["maximum_finite"] == float(matrix.max())
    assert stats["mean_finite"] == pytest.approx(float(matrix.mean()), abs=1e-6)


def test_nonfinite_values_produce_strict_json_report(fixture_dir):
    path = fixture_dir / "synthetic.h5ad"
    data = ad.read_h5ad(path)
    matrix = np.asarray(data.X).copy()
    matrix[0, :3] = [np.nan, np.inf, -1]
    data.X = matrix
    data.write_h5ad(path)
    report = inspect_data(path)
    assert report["expression"]["nonfinite_values"] == 2
    assert report["expression"]["negative_values"] == 1
    assert report["expression"]["finite_nonnegative"] is False
    json.dumps(report, allow_nan=False)


def test_download_receipt_is_verified_not_trusted(fixture_dir):
    path = fixture_dir / "synthetic.h5ad"
    receipt = path.with_suffix(".h5ad.source.json")
    write_json(receipt, {"sha256": sha256(path), "official_checksum_verified": True})
    assert inspect_data(path)["download_receipt"]["matches_file"]
    write_json(receipt, {"sha256": "0" * 64}, exclusive=False)
    assert not inspect_data(path)["download_receipt"]["matches_file"]


def test_zero_shape_is_rejected(tmp_path):
    path = tmp_path / "empty.h5ad"
    ad.AnnData(X=np.zeros((0, 4))).write_h5ad(path)
    with pytest.raises(RelayError, match="nonempty"):
        inspect_data(path)
