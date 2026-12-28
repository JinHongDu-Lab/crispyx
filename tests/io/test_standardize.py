"""standardize_dataset relabels a dataset without copying its matrices."""

from __future__ import annotations

import shutil

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx.io.stream as cxm_io_stream
from crispyx.io.backed import read_backed
from crispyx.preprocessing.metadata import standardize_dataset


@pytest.fixture
def raw(tmp_path):
    rng = np.random.default_rng(0)
    X = sp.random(60, 20, density=0.3, format="csr", dtype=np.float32, random_state=rng)
    obs = pd.DataFrame(
        {"gene_target": ["CTRL"] * 10 + ["Non-Targeting"] * 30 + ["A"] * 20},
        index=[f"c{i}" for i in range(60)],
    )
    adata = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(20)]))
    adata.layers["counts"] = X.copy()
    adata.obsm["X_pca"] = rng.normal(size=(60, 3))
    path = tmp_path / "data" / "raw.h5ad"
    path.parent.mkdir()
    adata.write(path)
    return path, adata


def _standardize(path, out):
    return standardize_dataset(path, perturbation_column="gene_target", control_label="Non-Targeting",
                               gene_name_column=None, output_dir=out)


def test_metadata_is_rewritten_and_the_matrices_are_linked(raw, tmp_path):
    path, source = raw
    std = _standardize(path, tmp_path / "results")
    with h5py.File(std, "r") as f:
        assert isinstance(f.get("X", getlink=True), h5py.ExternalLink)
        assert isinstance(f["layers"].get("counts", getlink=True), h5py.ExternalLink)
        assert not isinstance(f.get("obsm", getlink=True), h5py.ExternalLink)
    result = ad.read_h5ad(std)
    assert (result.X != source.X).nnz == 0
    assert (result.layers["counts"] != source.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(result.obsm["X_pca"], source.obsm["X_pca"])
    # CTRL is a gene here, not the control.
    assert result.obs["perturbation"].value_counts().to_dict() == {"control": 30, "A": 20, "CTRL": 10}


def test_the_link_survives_moving_source_and_cache_together(raw, tmp_path):
    path, source = raw
    _standardize(path, tmp_path / "results")
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(str(tmp_path / "data"), moved / "data")
    shutil.move(str(tmp_path / "results"), moved / "results")
    backed = read_backed(moved / "results" / ".cache" / "standardized_raw.h5ad")
    try:
        assert (backed.X[:5] != source.X[:5]).nnz == 0
    finally:
        backed.file.close()


def test_the_link_reaches_the_source_from_a_folder_reached_through_a_symlink(raw, tmp_path):
    """Results in a folder that is a symlink into a deeper one: the link
    climbs from where the folder really is, as the operating system resolves
    its "..", so the file opens by either name."""
    path, source = raw
    real = tmp_path / "deep" / "a" / "b"
    real.mkdir(parents=True)
    (tmp_path / "results").symlink_to(real)
    std = _standardize(path, tmp_path / "results")
    for name in (std, real / std.relative_to(tmp_path / "results")):
        backed = read_backed(name)
        try:
            assert (backed.X[:5] != source.X[:5]).nnz == 0
        finally:
            backed.file.close()


def test_a_source_that_is_a_symlink_is_linked_by_the_file_it_points_to(raw, tmp_path):
    """data/raw.h5ad is a symlink to one version in shared storage: the
    standardized file links that version, so repointing the symlink to
    another does not pair its metadata with the other's matrices."""
    path, source = raw
    store = tmp_path / "store"
    (store / "v1").mkdir(parents=True)
    (store / "v2").mkdir()
    shutil.move(path, store / "v1" / "raw.h5ad")
    other = source.copy()
    other.X = source.X * 2
    other.write(store / "v2" / "raw.h5ad")
    try:
        path.symlink_to(store / "v1" / "raw.h5ad")
    except OSError:  # pragma: no cover - Windows without the right to make symlinks
        pytest.skip("symlinks cannot be made here")
    std = _standardize(path, tmp_path / "results")
    path.unlink()
    path.symlink_to(store / "v2" / "raw.h5ad")
    backed = read_backed(std)
    try:
        assert (backed.X[:5] != source.X[:5]).nnz == 0
    finally:
        backed.file.close()


def test_writes_into_the_standardized_file_never_reach_the_source(raw, tmp_path):
    path, _ = raw
    before = path.read_bytes()
    std = _standardize(path, tmp_path / "results")
    with h5py.File(std, "r+") as f:
        f["obsm"].create_dataset("X_umap", data=np.zeros((60, 2)))
        f["layers"].create_dataset("extra", data=np.zeros(3))
    assert path.read_bytes() == before


def test_data_bytes_count_the_linked_matrix(raw, tmp_path):
    from crispyx.io.stream import h5ad_data_bytes

    path, _ = raw
    std = _standardize(path, tmp_path / "results")
    with h5py.File(path, "r") as f:
        x_bytes = sum(f["X"][k].id.get_storage_size() for k in f["X"])
    assert h5ad_data_bytes(std) >= x_bytes


def test_qc_on_a_standardized_file_sizes_from_the_linked_matrix(raw, tmp_path, monkeypatch, capsys):
    """QC's in-memory/streaming choice uses the data's size, not the
    metadata file's (a 4.5M-cell screen was loaded whole and OOM-killed)."""
    from crispyx.preprocessing import qc

    path, _ = raw
    std = _standardize(path, tmp_path / "results")
    seen = []
    real = cxm_io_stream.h5ad_data_bytes
    monkeypatch.setattr(qc, "h5ad_data_bytes", lambda p: seen.append(real(p)) or seen[-1])
    qc.quality_control_summary(std, perturbation_column="perturbation", control_label="control",
                               min_genes=1, min_cells_per_perturbation=1, min_cells_per_gene=1,
                               output_path=tmp_path / "qc.h5ad", verbose=False)
    assert seen and seen[0] >= h5py.File(path, "r")["X/data"].id.get_storage_size()


def test_a_gene_without_a_symbol_keeps_its_var_name(raw, tmp_path):
    """And a DataFrame in ``varm`` is indexed by the new names, as anndata 0.12 requires."""
    path, _ = raw
    adata = ad.read_h5ad(path)
    adata.var["symbol"] = [None, *(f"S{i}" for i in range(1, 19)), None]
    adata.varm["scores"] = pd.DataFrame({"s": np.arange(20.0)}, index=adata.var_names)
    adata.write_h5ad(path)
    out = ad.read_h5ad(standardize_dataset(path, "gene_target", "Non-Targeting", "symbol", tmp_path / "out"))
    assert list(out.var_names) == ["g0", *(f"S{i}" for i in range(1, 19)), "g19"]
    assert list(out.varm["scores"].index) == list(out.var_names)
    np.testing.assert_array_equal(out.varm["scores"]["s"], np.arange(20.0))
