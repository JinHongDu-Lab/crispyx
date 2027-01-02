"""write_obs_columns / write_var_columns / rename_obs_categories: only the
named columns are written, the file grows by them alone, and a kill at any
point leaves a table the next crispyx call finishes."""

from __future__ import annotations

import os
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata.io import write_elem

import crispyx as cx
from crispyx.io.h5 import (
    _SWAP_SCRATCH,
    _SWAP_TARGET,
    _column_order,
    load_obs,
    load_var,
    rename_obs_categories,
    write_obs,
    write_obs_columns,
    write_var_columns,
)


def _file(tmp_path, n=2_000):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {"line": pd.Categorical(rng.choice(["a", "b", "c"], n)), "x": rng.random(n)},
        index=[f"CELL{i:07d}" for i in range(n)],
    )
    var = pd.DataFrame({"chrom": ["1", "X"]}, index=["g0", "g1"])
    path = tmp_path / "f.h5ad"
    ad.AnnData(np.ones((n, 2), dtype=np.float32), obs=obs, var=var).write(path)
    return path


def test_columns_are_written_as_write_obs_writes_them(tmp_path):
    (tmp_path / "other").mkdir()
    path, other = _file(tmp_path), _file(tmp_path / "other")
    n = 2_000
    new = {
        "donor": np.array(["d1", "d2"] * (n // 2)),          # few values: categorical
        "barcode2": np.array([f"b{i}" for i in range(n)]),   # all distinct: text
        "age": pd.array([1, None] * (n // 2), dtype="Int64"),
        "x": np.arange(n, dtype=np.float64),                 # overwritten
    }
    write_obs_columns(path, new)
    write_obs(other, load_obs(other).assign(**new))
    a, b = load_obs(path), load_obs(other)
    pd.testing.assert_frame_equal(a, b)
    assert isinstance(a["donor"].dtype, pd.CategoricalDtype)
    assert list(a.columns) == ["line", "x", "donor", "barcode2", "age"]
    ad.read_h5ad(path)  # anndata reads it


def test_untouched_columns_and_the_index_are_not_rewritten(tmp_path):
    path = _file(tmp_path)
    with h5py.File(path) as f:
        before = {k: f[f"obs/{k}"].id.get_offset() if isinstance(f[f"obs/{k}"], h5py.Dataset) else None
                  for k in ("_index", "x")}
    write_obs_columns(path, {"y": np.zeros(2_000)})
    with h5py.File(path) as f:
        assert before == {k: f[f"obs/{k}"].id.get_offset() if isinstance(f[f"obs/{k}"], h5py.Dataset) else None
                          for k in ("_index", "x")}


def test_the_file_grows_by_the_column_not_the_table(tmp_path):
    """write_obs leaves the old table's space unused; a column write adds
    about the column."""
    n = 50_000  # the ~10 kB of metadata three writes add stays well under n
    obs = pd.DataFrame({"x": np.random.default_rng(0).random(n)}, index=[f"CELL{i:09d}" for i in range(n)])
    path = tmp_path / "big.h5ad"
    ad.AnnData(np.ones((n, 1), dtype=np.float32), obs=obs).write(path)
    size = os.path.getsize(path)
    for _ in range(3):
        write_obs_columns(path, {"flag": np.ones(n, dtype=bool)})
    grown = os.path.getsize(path) - size
    assert grown < 4 * n  # three 1-byte columns and metadata; the index alone is ~13 bytes a cell
    size = os.path.getsize(path)
    write_obs(path, load_obs(path))
    assert os.path.getsize(path) - size > 10 * n


def test_series_must_carry_the_files_index(tmp_path):
    path = _file(tmp_path)
    obs = load_obs(path)
    write_obs_columns(path, {"y": obs["x"] * 2})
    assert np.allclose(load_obs(path)["y"], obs["x"] * 2)
    with pytest.raises(ValueError, match="index is not the file's"):
        write_obs_columns(path, {"y": obs["x"].iloc[::-1]})
    with pytest.raises(ValueError, match="has 3 values"):
        write_obs_columns(path, {"y": [1, 2, 3]})
    with pytest.raises(ValueError, match="index"):
        write_obs_columns(path, {"_index": np.zeros(2_000)})


def test_var_columns(tmp_path):
    path = _file(tmp_path)
    write_var_columns(path, {"is_x": np.array([False, True])})
    assert load_var(path)["is_x"].tolist() == [False, True]
    assert load_var(path)["chrom"].tolist() == ["1", "X"]


def test_rename_categories_touches_the_categories_only(tmp_path):
    path = _file(tmp_path)
    before = load_obs(path)["line"]
    with h5py.File(path) as f:
        codes_offset = f["obs/line/codes"].id.get_offset()
    rename_obs_categories(path, "line", {"a": "alpha"})
    after = load_obs(path)["line"]
    assert after.tolist() == before.astype(str).replace({"a": "alpha"}).tolist()
    assert list(after.cat.categories) == ["alpha", "b", "c"]
    with h5py.File(path) as f:
        assert f["obs/line/codes"].id.get_offset() == codes_offset


def test_rename_merging_categories_recodes(tmp_path):
    path = _file(tmp_path)
    before = load_obs(path)["line"].astype(str)
    rename_obs_categories(path, "line", {"c": "a"})
    after = load_obs(path)["line"]
    assert list(after.cat.categories) == ["a", "b"]
    assert after.astype(str).tolist() == before.replace({"c": "a"}).tolist()


def test_a_refused_column_leaves_the_file_readable(tmp_path):
    path = tmp_path / "a.h5ad"
    ad.AnnData(np.eye(3, dtype=np.float32)).write_h5ad(path)
    with pytest.raises(Exception, match="No method registered for writing"):
        cx.write_obs_columns(path, {"date": pd.date_range("2020", periods=3)})
    assert ad.read_h5ad(path).shape == (3, 3)


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_renamed_rows_reach_the_dataframes_beside_the_table(tmp_path, axis):
    path = tmp_path / "a.h5ad"
    adata = ad.AnnData(np.eye(3, dtype=np.float32))
    scores = pd.DataFrame({"s": [1.0, 2.0, 3.0]}, index=["0", "1", "2"])
    getattr(adata, f"{axis}m")["scores"] = scores
    adata.write_h5ad(path)
    names = ["a", "b", "\u03b2"]
    getattr(cx, f"write_{axis}")(path, getattr(adata, axis).set_axis(names))
    written = ad.read_h5ad(path)
    assert list(getattr(written, f"{axis}_names")) == names
    pd.testing.assert_frame_equal(getattr(written, f"{axis}m")["scores"], scores.set_axis(names), check_index_type=False)


def test_rename_refuses_unknown_categories_and_non_categorical_columns(tmp_path):
    path = _file(tmp_path)
    with pytest.raises(KeyError, match="no categories"):
        rename_obs_categories(path, "line", {"zzz": "a"})
    with pytest.raises(TypeError, match="not categorical"):
        rename_obs_categories(path, "x", {"a": "b"})
    with pytest.raises(KeyError, match="no column"):
        rename_obs_categories(path, "nope", {"a": "b"})


def _scratch_write(f, target, value):
    """What _swap_member writes before its renames: the new element in the
    root scratch group, its destination in an attribute."""
    scratch = f.require_group(_SWAP_SCRATCH)
    key = str(len(scratch))
    write_elem(scratch, key, value)
    scratch[key].attrs[_SWAP_TARGET] = target


@pytest.mark.parametrize("stage", ["written", "old_moved", "order_updated"])
def test_a_killed_column_swap_is_finished_by_the_next_read(tmp_path, stage):
    """The three points a kill can leave _swap_member at, for an existing
    column ("x") and a new one ("y"); a write cut off mid-way is undone."""
    path = _file(tmp_path)
    n = 2_000
    with h5py.File(path, "r+") as f:
        obs = f["obs"]
        for name in ("x", "y"):
            _scratch_write(f, f"/obs/{name}", np.full(n, 7.0))
            if stage in ("old_moved", "order_updated") and name in obs:
                obs.move(name, f"{name}.__old__")
            if stage == "order_updated" and name == "y":
                obs.attrs["column-order"] = [*_column_order(obs), "y"]
    back = load_obs(path)  # finishes the swap first
    if stage == "written":  # cut off before any rename: nothing changed
        assert not np.allclose(back["x"], 7.0) and "y" not in back
    else:  # the old element moved away: the complete new one is in place
        assert np.allclose(back["x"], 7.0)
        assert ("y" in back) == (stage == "order_updated")
    with h5py.File(path) as f:
        assert _SWAP_SCRATCH not in f and not [k for k in f["obs"] if "__" in k]
        assert not any(_SWAP_TARGET in f["obs"][k].attrs for k in f["obs"])
    ad.read_h5ad(path)


def test_a_killed_category_rename_is_finished(tmp_path):
    path = _file(tmp_path)
    with h5py.File(path, "r+") as f:
        _scratch_write(f, "/obs/line/categories", np.array(["A", "B", "C"]))
        f["obs/line"].move("categories", "categories.__old__")
    assert list(load_obs(path)["line"].cat.categories) == ["A", "B", "C"]


def test_no_temporary_name_reaches_column_order(tmp_path):
    """anndata 0.13.5 lists any element written into a dataframe group as a
    column; the new element is written outside it."""
    path = _file(tmp_path)
    write_obs_columns(path, {"x": np.zeros(2_000), "z": np.ones(2_000)})
    with h5py.File(path) as f:
        assert _column_order(f["obs"]) == ["line", "x", "z"] and _SWAP_SCRATCH not in f



def test_a_dataframe_of_new_columns_is_written_as_it_is(tmp_path):
    path = _file(tmp_path)
    obs = load_obs(path)
    flags = pd.DataFrame({"low": obs["x"] < 0.1, "high": obs["x"] > 0.9}, index=obs.index)
    write_obs_columns(path, flags)
    back = load_obs(path)
    assert back["low"].tolist() == flags["low"].tolist() and back["high"].tolist() == flags["high"].tolist()


def test_rename_refuses_number_categories(tmp_path):
    """Integer categories renamed to text would turn every category to text
    (2 no longer matching 2) or mix types anndata cannot store."""
    path = _file(tmp_path)
    write_obs_columns(path, {"k": pd.Categorical(np.arange(2_000) % 3)})
    with pytest.raises(TypeError, match="int64 categories"):
        rename_obs_categories(path, "k", {"1": "one"})
    assert list(load_obs(path)["k"].cat.categories) == [0, 1, 2]


def test_a_read_only_file_missing_a_swapped_column_is_refused(tmp_path):
    """Killed with the old column moved aside, and the file then readable
    but not writable: an error naming the column, not a table without it."""
    path = _file(tmp_path)
    with h5py.File(path, "r+") as f:
        _scratch_write(f, "/obs/x", np.full(2_000, 7.0))
        f["obs"].move("x", "x.__old__")
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):  # running as root
            pytest.skip("the file stays writable")
        with pytest.raises(OSError, match=r"obs\['x'\]"):
            load_obs(path)
    finally:
        path.chmod(0o644)
    assert np.allclose(load_obs(path)["x"], 7.0)


def test_a_read_only_file_with_harmless_leftovers_reads(tmp_path):
    path = _file(tmp_path)
    before = load_obs(path)
    with h5py.File(path, "r+") as f:
        _scratch_write(f, "/obs/x", np.full(2_000, 7.0))  # killed before any rename
    path.chmod(0o444)
    try:
        pd.testing.assert_frame_equal(load_obs(path), before)
    finally:
        path.chmod(0o644)


def test_column_writes_raise_no_warning(tmp_path):
    """The categorical conversion goes through AnnData, which warns about a
    non-text index; a column write shows nothing."""
    path = _file(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write_obs_columns(path, {"x": np.zeros(2_000), "label": np.where(np.arange(2_000) % 2, "a", "b")})
    assert not caught, [str(w.message) for w in caught]


@pytest.mark.parametrize("spare", [[], ["black"]])
def test_merged_categories_keep_the_first_ones_colour(tmp_path, spare):
    path = tmp_path / "a.h5ad"
    obs = pd.DataFrame({"g": pd.Categorical(["a", "b", "c", "d"])}, index=list("wxyz"))
    ad.AnnData(np.eye(4, dtype=np.float32), obs=obs, uns={"g_colors": ["red", "green", "blue", "grey", *spare]}).write_h5ad(path)
    rename_obs_categories(path, "g", {"c": "a"})
    written = ad.read_h5ad(path)
    assert list(written.obs["g"].cat.categories) == ["a", "b", "d"]
    assert list(written.uns["g_colors"]) == ["red", "green", "grey"]
