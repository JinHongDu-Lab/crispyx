"""H5adWriter writes an h5ad a block of cells at a time."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx

N_GENES = 12


def _var():
    return pd.DataFrame({"symbol": [f"G{i}" for i in range(N_GENES)]}, index=[f"g{i}" for i in range(N_GENES)])


def _blocks(seed=0):
    """Blocks of different sizes and kinds: dense, CSR, CSC, one with no cells."""
    rng = np.random.default_rng(seed)
    out, start = [], 0
    for n, kind in ((7, "dense"), (0, "csr"), (5, "csr"), (9, "csc"), (1, "dense")):
        x = (rng.random((n, N_GENES)) < 0.3) * rng.integers(1, 9, (n, N_GENES))
        obs = pd.DataFrame(
            {"batch": pd.Categorical(np.resize(["a", "b"], n), categories=["a", "b"]), "n": np.arange(n) + start,
             "label": [f"l{i}" for i in range(start, start + n)]},
            index=[f"cell{i}" for i in range(start, start + n)],
        )
        convert = {"dense": np.asarray, "csr": sp.csr_matrix, "csc": sp.csc_matrix}[kind]
        out.append((convert(x.astype(np.float64)), obs, convert(x * 10)))
        start += n
    return out


def test_blocks_give_the_file_anndata_writes(tmp_path):
    blocks = _blocks()
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), uns={"source": "model"}, verbose=False) as writer:
        for x, obs, counts in blocks:
            writer.append(x, obs=obs, layers={"counts": counts})
    got = ad.read_h5ad(tmp_path / "w.h5ad")
    stacked = np.vstack([x.toarray() if sp.issparse(x) else x for x, _, _ in blocks])
    assert sp.issparse(got.X) and got.X.format == "csr" and got.X.dtype == np.float32
    assert got.X.has_canonical_format and (got.X.data != 0).all()
    np.testing.assert_array_equal(got.X.toarray(), stacked)
    np.testing.assert_array_equal(got.layers["counts"].toarray(), stacked * 10)
    # Text reads back as object or as pandas's string dtype, by anndata version.
    pd.testing.assert_frame_equal(got.obs, pd.concat([obs for _, obs, _ in blocks]), check_dtype=False)
    assert isinstance(got.obs["batch"].dtype, pd.CategoricalDtype) and got.obs["n"].dtype.kind == "i"
    pd.testing.assert_frame_equal(got.var, _var())
    assert got.uns["source"] == "model"


def test_zeros_and_repeated_entries_and_dtype(tmp_path):
    x = sp.csr_matrix((np.array([0.0, 2.0, 3.0]), np.array([1, 4, 4]), np.array([0, 3])), shape=(1, N_GENES))
    before = x.copy()
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), dtype="int32", verbose=False) as writer:
        writer.append(x)
    np.testing.assert_array_equal(x.toarray(), before.toarray())  # the caller's block is not changed
    assert x.nnz == 3
    got = ad.read_h5ad(tmp_path / "w.h5ad")
    assert got.X.dtype == np.int32 and got.X.nnz == 1 and got.X[0, 4] == 5


def test_cells_are_numbered_without_obs(tmp_path):
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        writer.append(np.ones((2, N_GENES)))
        writer.append(np.ones((3, N_GENES)))
    assert list(ad.read_h5ad(tmp_path / "w.h5ad").obs_names) == ["0", "1", "2", "3", "4"]


def test_no_block_writes_a_file_of_no_cells(tmp_path, capsys):
    cx.H5adWriter(tmp_path / "w.h5ad", var=_var()).close()
    got = ad.read_h5ad(tmp_path / "w.h5ad")
    assert got.shape == (0, N_GENES) and list(got.var_names) == list(_var().index)
    assert "0 cells × 12 genes" in capsys.readouterr().out


def test_errors(tmp_path):
    writer = cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False)
    writer.append(np.ones((2, N_GENES)), obs=pd.DataFrame(index=["a", "b"]), layers={"counts": np.ones((2, N_GENES))})
    with pytest.raises(ValueError, match="every block has 12 columns"):
        writer.append(np.ones((2, 3)))
    with pytest.raises(ValueError, match="obs has 1 rows for 2 cells"):
        writer.append(np.ones((2, N_GENES)), obs=pd.DataFrame(index=["c"]), layers={"counts": np.ones((2, N_GENES))})
    with pytest.raises(ValueError, match=r"layers \[\]; the file's are \['counts'\]"):
        writer.append(np.ones((2, N_GENES)), obs=pd.DataFrame(index=["c", "d"]))
    with pytest.raises(ValueError, match=r"layers\['counts'\] has 1 rows for 2 cells"):
        writer.append(np.ones((2, N_GENES)), obs=pd.DataFrame(index=["c", "d"]), layers={"counts": np.ones((1, N_GENES))})
    for names in (["c", "c"], ["a", "e"]):
        with pytest.raises(ValueError, match="cell names repeat"):
            writer.append(np.ones((2, N_GENES)), obs=pd.DataFrame(index=names), layers={"counts": np.ones((2, N_GENES))})
    writer.close()
    assert ad.read_h5ad(tmp_path / "w.h5ad").n_obs == 2  # the refused blocks wrote nothing
    with pytest.raises(ValueError, match="append after close"):
        writer.append(np.ones((1, N_GENES)))
    with pytest.raises(ValueError, match="already closed"):
        writer.close()


def test_an_error_inside_the_block_leaves_nothing(tmp_path):
    path = tmp_path / "w.h5ad"
    path.write_text("an earlier file")
    with pytest.raises(RuntimeError, match="generator failed"):
        with cx.H5adWriter(path, var=_var(), verbose=False) as writer:
            writer.append(np.ones((2, N_GENES)))
            raise RuntimeError("generator failed")
    assert path.read_text() == "an earlier file"  # replaced only by a finished file
    assert sorted(p.name for p in tmp_path.iterdir()) == ["w.h5ad"]


def test_a_writer_dropped_unclosed_leaves_nothing(tmp_path):
    writer = cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False)
    writer.append(np.ones((2, N_GENES)))
    del writer
    assert list(tmp_path.iterdir()) == []


def test_int64_indptr_on_disk_and_the_callers_block_untouched(tmp_path):
    """Room for over 2**31 non-zeros in later appends, without changing the
    matrix the caller passed."""
    import h5py

    block = sp.csr_matrix(np.eye(3, N_GENES, dtype=np.float32))
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        writer.append(block, layers={"counts": block})
        writer.append(block, layers={"counts": block})
    assert block.indptr.dtype == block.indices.dtype == np.int32
    with h5py.File(tmp_path / "w.h5ad", "r") as f:
        assert f["X/indptr"].dtype == f["layers/counts/indptr"].dtype == np.int64


def test_obs_columns_checked_and_layers_in_any_order(tmp_path):
    """A block whose obs columns differ from the first's fails on append, not
    on close; layers may come in another order."""
    x = np.eye(2, N_GENES)
    with pytest.raises(ValueError, match="obs columns"):
        with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
            writer.append(x, obs=pd.DataFrame({"label": ["a", "b"]}, index=["c0", "c1"]))
            writer.append(x)
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        writer.append(x, layers={"a": x, "b": 2 * x})
        writer.append(x, layers={"b": 2 * x, "a": x})
    out = ad.read_h5ad(tmp_path / "w.h5ad")
    np.testing.assert_array_equal(out.layers["b"].toarray(), 2 * np.vstack([x, x]))


def test_close_inside_the_block_and_layers_set_by_the_first_stored_block(tmp_path):
    x = np.eye(2, N_GENES)
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        with pytest.raises(ValueError, match="obs has 1 rows"):  # nothing stored: layers not fixed
            writer.append(x, obs=pd.DataFrame(index=["c0"]), layers={"counts": x})
        writer.append(x, layers={"raw": x})
        writer.close().close()
    assert [k for k in ad.read_h5ad(tmp_path / "w.h5ad").layers if k is not None] == ["raw"]
    with pytest.raises(ValueError, match="float16"):
        cx.H5adWriter(tmp_path / "f.h5ad", var=_var(), dtype="float16")


def test_obs_column_kinds_checked_on_append_and_categories_merged(tmp_path):
    x = np.eye(2, N_GENES)
    with pytest.raises(ValueError, match=r"obs\['n'\] holds string"):
        with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
            writer.append(x, obs=pd.DataFrame({"n": [1, 2]}, index=["c0", "c1"]))
            writer.append(x, obs=pd.DataFrame({"n": ["t", "u"]}, index=["c2", "c3"]))
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        writer.append(x, obs=pd.DataFrame({"n": [1, 2], "g": pd.Categorical(["x", "y"])}, index=["c0", "c1"]))
        writer.append(x, obs=pd.DataFrame({"n": [0.5, 1.5], "g": pd.Categorical(["z", "z"])}, index=["c2", "c3"]))
    obs = ad.read_h5ad(tmp_path / "w.h5ad").obs
    assert isinstance(obs["g"].dtype, pd.CategoricalDtype)
    assert list(obs["g"]) == ["x", "y", "z", "z"] and set(obs["g"].cat.categories) == {"x", "y", "z"}
    np.testing.assert_array_equal(obs["n"], [1, 2, 0.5, 1.5])


def test_text_with_missing_values_is_written_as_anndata_writes_it(tmp_path):
    """Missing text, in a block of its own or among strings, as in obs and var."""
    x = np.eye(2, N_GENES)
    var = _var()
    var.loc["g0", "symbol"] = None
    with cx.H5adWriter(tmp_path / "w.h5ad", var=var, verbose=False) as writer:
        writer.append(x, obs=pd.DataFrame({"label": ["a", "b"]}, index=["c0", "c1"]))
        writer.append(x, obs=pd.DataFrame({"label": [None, "c"]}, index=["c2", "c3"]))
    got = ad.read_h5ad(tmp_path / "w.h5ad")
    assert got.obs["label"].isna().tolist() == [False, False, True, False]
    assert list(got.obs["label"].dropna()) == ["a", "b", "c"]
    assert got.var["symbol"].isna().tolist() == [True] + [False] * (N_GENES - 1)


def test_categories_of_another_dtype_or_order_are_unioned(tmp_path):
    """Number categories of two widths, and ordered categoricals with other
    categories: every block's categories, in order of appearance."""
    x = np.eye(2, N_GENES)
    with cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False) as writer:
        writer.append(x, obs=pd.DataFrame({"dose": pd.Categorical([1, 2]),
                                           "grade": pd.Categorical(["lo", "hi"], categories=["lo", "hi"], ordered=True)},
                                          index=["c0", "c1"]))
        writer.append(x, obs=pd.DataFrame({"dose": pd.Categorical([1.5, 1.5]),
                                           "grade": pd.Categorical(["mid", "lo"], categories=["lo", "mid"], ordered=True)},
                                          index=["c2", "c3"]))
    obs = ad.read_h5ad(tmp_path / "w.h5ad").obs
    np.testing.assert_array_equal(obs["dose"].astype(float), [1, 2, 1.5, 1.5])
    assert list(obs["grade"].cat.categories) == ["lo", "hi", "mid"] and obs["grade"].cat.ordered
    assert list(obs["grade"]) == ["lo", "hi", "mid", "lo"]


def test_var_or_uns_h5ad_cannot_hold_fails_before_any_block(tmp_path):
    with pytest.raises(Exception, match="No method registered for writing <class .set.>"):
        cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), uns={"run": {1, 2}}, verbose=False)
    assert list(tmp_path.iterdir()) == []


def test_a_layer_name_with_a_slash_is_refused_before_anything_is_written(tmp_path):
    x = np.eye(2, N_GENES)
    writer = cx.H5adWriter(tmp_path / "w.h5ad", var=_var(), verbose=False)
    with pytest.raises(ValueError, match="cannot hold '/'"):
        writer.append(x, layers={"a/b": x})
    writer.append(x)
    assert writer.close().shape == (2, N_GENES)
