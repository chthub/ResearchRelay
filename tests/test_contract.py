import anndata as ad
import numpy as np
import pytest
from scipy import sparse
from vec_tools.baseline import copy_last
from vec_tools.contract import Panel, validate

from researchrelay.common import RelayError, load_json, write_json


def predict(fixture_dir, tmp_path, board="T1:mock", **kwargs):
    panel = Panel.load(fixture_dir, board)
    output = tmp_path / "prediction.h5ad"
    copy_last(
        fixture_dir / "synthetic.h5ad", output, panel, normalization="log1p_normalized", **kwargs
    )
    return output, panel


@pytest.mark.parametrize("board", ["T1:mock", "T2:mock", "T3:mock"])
def test_baselines_are_valid_and_synthetic(fixture_dir, tmp_path, board):
    output, panel = predict(fixture_dir, tmp_path, board)
    report = validate(output, panel)
    assert report["cells"] == 30
    assert report["synthetic"] is True
    assert report["normalization_verified"] is False
    data = ad.read_h5ad(output)
    assert data.X is not None
    assert data.X.dtype == np.float32
    assert ("spatial_3D" in data.obsm) == (board != "T1:mock")


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
@pytest.mark.parametrize("sparse_matrix", [False, True])
def test_bad_values_rejected(fixture_dir, tmp_path, value, sparse_matrix):
    output, panel = predict(fixture_dir, tmp_path)
    data = ad.read_h5ad(output)
    matrix = np.asarray(data.X).copy()
    matrix[0, 0] = value
    data.X = sparse.csr_matrix(matrix) if sparse_matrix else matrix
    data.write_h5ad(output)
    with pytest.raises(RelayError, match="negative or non-finite"):
        validate(output, panel)


def test_sparse_valid(fixture_dir, tmp_path):
    output, panel = predict(fixture_dir, tmp_path)
    data = ad.read_h5ad(output)
    data.X = sparse.csr_matrix(data.X)
    data.write_h5ad(output)
    assert validate(output, panel)["structural_ok"]


def test_wrong_gene_order(fixture_dir, tmp_path):
    output, panel = predict(fixture_dir, tmp_path)
    data = ad.read_h5ad(output)
    data[:, ::-1].copy().write_h5ad(output)
    with pytest.raises(RelayError, match="Gene names/order"):
        validate(output, panel)


@pytest.mark.parametrize("count", [0, 9, 31, 100])
def test_invalid_count(fixture_dir, tmp_path, count):
    with pytest.raises(RelayError, match="sample"):
        predict(fixture_dir, tmp_path, cells=count)


def test_file_size(fixture_dir, tmp_path):
    output, panel = predict(fixture_dir, tmp_path)
    with pytest.raises(RelayError, match="size cap"):
        validate(output, panel, max_bytes=1)


@pytest.mark.parametrize("mutation", ["missing", "shape", "nan"])
def test_invalid_coords(fixture_dir, tmp_path, mutation):
    output, panel = predict(fixture_dir, tmp_path, "T2:mock")
    data = ad.read_h5ad(output)
    if mutation == "missing":
        del data.obsm["spatial_3D"]
    elif mutation == "shape":
        data.obsm["spatial_3D"] = np.ones((data.n_obs, 2))
    else:
        data.obsm["spatial_3D"][0, 0] = np.nan
    data.write_h5ad(output)
    with pytest.raises(RelayError, match="spatial_3D"):
        validate(output, panel)


def test_no_overwrite_and_determinism(fixture_dir, tmp_path):
    output, panel = predict(fixture_dir, tmp_path, seed=7)
    with pytest.raises(RelayError, match="overwrite"):
        copy_last(
            fixture_dir / "synthetic.h5ad", output, panel, seed=7, normalization="log1p_normalized"
        )
    other = tmp_path / "other.h5ad"
    copy_last(
        fixture_dir / "synthetic.h5ad", other, panel, seed=7, normalization="log1p_normalized"
    )
    np.testing.assert_array_equal(ad.read_h5ad(output).X, ad.read_h5ad(other).X)


def test_reorders_source_to_panel(fixture_dir, tmp_path):
    source = fixture_dir / "synthetic.h5ad"
    data = ad.read_h5ad(source)
    data[:, ::-1].copy().write_h5ad(source)
    output, panel = predict(fixture_dir, tmp_path)
    assert tuple(ad.read_h5ad(output).var_names) == panel.genes


def test_normalization_must_be_declared(fixture_dir, tmp_path):
    with pytest.raises(RelayError, match="normalization"):
        copy_last(
            fixture_dir / "synthetic.h5ad",
            tmp_path / "p.h5ad",
            Panel.load(fixture_dir, "T1:mock"),
            normalization="raw_counts",
        )


def test_bad_panel_hash(fixture_dir):
    index = load_json(fixture_dir / "index.json")
    index["T1:mock"]["genes_sha256"] = "0" * 64
    write_json(fixture_dir / "index.json", index, exclusive=False)
    with pytest.raises(RelayError, match="SHA-256"):
        Panel.load(fixture_dir, "T1:mock")


def test_official_canonical_panel_hash(fixture_dir):
    import hashlib

    genes = (fixture_dir / "mock.genes.txt").read_text().splitlines()
    canonical = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    index = load_json(fixture_dir / "index.json")
    index["T1:mock"]["genes_sha256"] = canonical[:16]
    write_json(fixture_dir / "index.json", index, exclusive=False)
    panel = Panel.load(fixture_dir, "T1:mock")
    assert panel.genes == tuple(genes)
    assert panel.genes_sha256 != canonical  # Raw file includes its trailing newline.


def test_missing_genes_fail(fixture_dir, tmp_path):
    source = fixture_dir / "synthetic.h5ad"
    data = ad.read_h5ad(source)
    data[:, :-1].copy().write_h5ad(source)
    with pytest.raises(RelayError, match="missing"):
        predict(fixture_dir, tmp_path)
