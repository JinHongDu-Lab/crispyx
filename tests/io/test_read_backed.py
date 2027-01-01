"""read_backed: X and layers stay on disk; the other slots are read as
anndata's backed mode reads them."""

from __future__ import annotations

import gc
import weakref

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata.io import write_elem

import crispyx as cx
from crispyx.io.backed import read_backed


@pytest.fixture
def path(tmp_path):
    rng = np.random.default_rng(0)
    counts = sp.random(60, 12, density=0.3, format="csr", dtype=np.float32, random_state=0)
    counts.data = np.ceil(counts.data * 10)
    adata = ad.AnnData(
        counts.copy(),
        obs=pd.DataFrame({"g": pd.Categorical(list("ab") * 30)}, index=[f"c{i}" for i in range(60)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(12)]),
    )
    adata.layers["counts"] = counts.copy()
    adata.layers["csc"] = counts.tocsc()
    adata.layers["dense"] = counts.toarray()
    adata.obsm["X_pca"] = rng.normal(size=(60, 3))
    adata.obsp["conn"] = sp.random(60, 60, density=0.1, format="csr", random_state=1)
    adata.uns["note"] = "hello"
    adata.raw = adata
    out = tmp_path / "a.h5ad"
    adata.write(out)
    return out


def test_a_failed_read_leaves_no_handle_open(path):
    """A file whose layers no longer fit it (its var lost, say) raises, and
    can be rewritten while that error is still held: the read closed it."""
    with h5py.File(path, "r+") as f:
        del f["var"]
    with pytest.raises(ValueError) as caught:
        read_backed(path)
    with h5py.File(path, "w"):  # truncating a file this process holds open fails
        pass
    assert caught.type is ValueError


def test_layers_stay_on_disk_and_read_as_sliced(path):
    expected = ad.read_h5ad(path)
    backed = read_backed(path)
    try:
        for key in ("counts", "csc", "dense"):
            layer = backed.layers[key]
            assert not isinstance(layer, (np.ndarray, sp.spmatrix)), key
            block = layer[5:9]
            block = block.toarray() if sp.issparse(block) else np.asarray(block)
            want = expected.layers[key][5:9]
            np.testing.assert_array_equal(block, want.toarray() if sp.issparse(want) else want)
        assert backed.isbacked and backed.obs["g"].tolist() == expected.obs["g"].tolist()
        np.testing.assert_array_equal(backed.obsm["X_pca"], expected.obsm["X_pca"])
        assert sp.issparse(backed.obsp["conn"]) and backed.uns["note"] == "hello"
        assert backed.raw is not None and backed.raw.var_names.tolist() == expected.raw.var_names.tolist()
        assert backed[:7].layers["counts"].shape == (7, 12)
        np.testing.assert_array_equal(backed.to_memory().layers["dense"], expected.layers["dense"])
    finally:
        backed.file.close()


def test_the_anndata_wrapper_and_functions_on_a_layer_use_it(path, tmp_path):
    result = cx.AnnData(path)
    try:
        assert not isinstance(result.backed.layers["counts"], (np.ndarray, sp.spmatrix))
    finally:
        result.close()
    from_layer = cx.pb.aggregate(path, groupby="g", method="sum", layer="counts", min_cells=1,
                                 output_path=tmp_path / "pb.h5ad", verbose=False)
    from_x = cx.pb.aggregate(path, groupby="g", method="sum", min_cells=1,
                             output_path=tmp_path / "pb_x.h5ad", verbose=False)
    np.testing.assert_allclose(_dense(from_layer.backed.X[:]), _dense(from_x.backed.X[:]))
    from_layer.close()
    from_x.close()


def test_uns_lists_and_reads_a_key_without_the_backed_anndata(path, monkeypatch):
    """The wrapper's uns lists its keys from the file and reads a key alone:
    opening the backed AnnData would read every uns entry, obsm and obsp."""
    import crispyx.io.backed as cxm_io_backed

    def refuse(*args, **kwargs):
        raise AssertionError("the backed AnnData was opened")

    monkeypatch.setattr(cxm_io_backed, "read_backed", refuse)
    wrapper = cx.AnnData(path)
    try:
        assert list(wrapper.uns) == ["note"] and len(wrapper.uns) == 1 and "absent" not in wrapper.uns
        assert wrapper.uns["note"].load() == "hello"
    finally:
        wrapper.close()


def _dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


@pytest.mark.parametrize("dense", [False, True])
def test_read_rows_csc_is_the_rows_as_csc(tmp_path, dense):
    """read_rows_csc builds the selected rows' CSC in two passes over chunks of
    rows; it is the CSR rows converted, with stored zeros dropped."""
    from crispyx.io.stream import read_rows_csc

    rng = np.random.default_rng(0)
    counts = sp.random(97, 23, density=0.2, random_state=1, format="csr", dtype=np.float32)
    counts.data = np.round(counts.data * 10)  # some become stored zeros
    path = tmp_path / "x.h5ad"
    ad.AnnData(counts.toarray() if dense else counts).write_h5ad(path)
    rows = np.sort(rng.choice(97, 60, replace=False))
    got = read_rows_csc(path, rows, chunk_rows=7)
    want = counts[rows].tocsc()
    want.eliminate_zeros()
    assert sp.isspmatrix_csc(got) and got.dtype == np.float32
    np.testing.assert_array_equal(got.indptr, want.indptr)
    np.testing.assert_array_equal(got.indices, want.indices)
    np.testing.assert_array_equal(got.data, want.data)


@pytest.mark.parametrize("dense", [False, True])
def test_read_rows_csc_indexes_in_the_dtype_its_size_needs(tmp_path, monkeypatch, dense):
    """The indices are built in the dtype _index_dtype gives for the rows'
    non-zeros and shape, as the indptr is: scipy widens both to int64 when
    either needs it, which from 2**31 non-zeros copied int32 indices. The
    stand-in _index_dtype gives int64, as for that size."""
    from crispyx.io import stream

    counts = sp.random(97, 23, density=0.2, random_state=1, format="csr", dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData(counts.toarray() if dense else counts).write_h5ad(path)
    asked, filled = [], []
    scatter = stream._scatter_band

    def index_dtype(nnz, shape):
        asked.append((nnz, shape))
        return np.int64

    def scatter_band(*args):
        filled.append(args[-1].dtype)  # the indices being filled
        scatter(*args)

    monkeypatch.setattr(stream, "_index_dtype", index_dtype)
    monkeypatch.setattr(stream, "_scatter_band", scatter_band)
    rows = np.arange(10, 90)
    got = stream.read_rows_csc(path, rows, chunk_rows=7)
    assert asked == [(counts[rows].nnz, (rows.size, 23))]
    assert filled and set(filled) == {np.dtype(np.int64)}
    np.testing.assert_array_equal(got.toarray(), counts[rows].toarray())


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_read_rows_csc_of_no_rows_is_in_the_files_dtype(tmp_path, fmt):
    from crispyx.io.stream import read_rows_csc

    counts = sp.random(9, 4, density=0.5, random_state=0, format="csr", dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData({"csr": counts, "csc": counts.tocsc(), "dense": counts.toarray()}[fmt]).write_h5ad(path)
    got = read_rows_csc(path, np.array([], dtype=np.int64))
    assert sp.isspmatrix_csc(got) and got.shape == (0, 4) and got.dtype == np.float32


@pytest.mark.parametrize("mode", ["r", "r+"])
def test_a_backed_object_is_written_with_its_layers(tmp_path, mode):
    """Into its own file, whose layers anndata deletes first, and another."""
    path, X = tmp_path / "a.h5ad", np.arange(12, dtype=np.float32).reshape(4, 3)
    layers = {"csr": sp.csr_matrix(X), "csc": sp.csc_matrix(X), "dense": X}
    ad.AnnData(X, layers=layers).write_h5ad(path)
    for write in (lambda a: a.write_h5ad(), lambda a: a.write_h5ad(path), lambda a: a.write_h5ad(tmp_path / "b.h5ad"),
                  lambda a: a.copy(tmp_path / "c.h5ad")):
        backed = read_backed(path, mode)
        backed.obs["z"] = 1.0
        write(backed)
        backed.file.close()
    for name in "abc":
        written = ad.read_h5ad(tmp_path / f"{name}.h5ad")
        assert written.obs["z"].tolist() == [1.0] * 4
        for key in layers:
            np.testing.assert_array_equal(sp.csr_matrix(written.layers[key]).toarray(), X)


def test_a_backed_object_with_raw_is_not_written_into_its_own_file(tmp_path):
    """anndata deletes raw there, then looks for it."""
    path, X = tmp_path / "a.h5ad", np.eye(3, dtype=np.float32)
    adata = ad.AnnData(X, layers={"counts": X})
    adata.raw = adata.copy()
    adata.write_h5ad(path)
    backed = read_backed(path, "r+")
    for write in (backed.write_h5ad, lambda: backed.write_h5ad(path), lambda: backed.copy(path)):
        with pytest.raises(ValueError, match="holds raw"):
            write()
    backed.write_h5ad(tmp_path / "b.h5ad")
    backed.file.close()
    for name in "ab":
        written = ad.read_h5ad(tmp_path / f"{name}.h5ad")
        np.testing.assert_array_equal(written.raw.X, X)
        np.testing.assert_array_equal(written.layers["counts"], X)


def test_a_backed_object_is_a_plain_anndata_freed_when_dropped(tmp_path):
    """anndata looks up its writers by the exact class (zarr, an element of
    another file), and an object dropped unclosed closes its file at once."""
    path, X = tmp_path / "a.h5ad", np.eye(3, dtype=np.float32)
    ad.AnnData(X, layers={"counts": sp.csr_matrix(X)}).write_h5ad(path)
    backed = read_backed(path)
    assert type(backed) is ad.AnnData
    with h5py.File(tmp_path / "other.h5", "w") as handle:
        write_elem(handle, "mod", backed)
    held = weakref.ref(backed)
    gc.disable()
    try:
        del backed
        assert held() is None
    finally:
        gc.enable()
