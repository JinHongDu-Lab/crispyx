"""sort_by_perturbation writes the source's rows in perturbation order."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx._core.grouping as cxm__core_grouping
import crispyx.de.nb_glm as cxm_de_nb_glm
import crispyx.de.t_test as cxm_de_t_test
import crispyx.io.convert as cxm_io_convert
import crispyx.io.readers as cxm_io_readers
import crispyx.io.subset as cxm_io_subset
from crispyx._core.checkpoint import read_stamp
from crispyx.io.backed import resolve_output_path
from crispyx.io.subset import perturbation_sort_order, sort_by_perturbation


def _screen(tmp_path, fmt: str):
    rng = np.random.default_rng(3)
    n_cells, n_genes = 500, 40
    labels = rng.choice(["ctrl", "A", "B", "C", "D"], n_cells)
    counts = sp.random(n_cells, n_genes, density=0.2, format="csr", random_state=4, dtype=np.float32)
    counts.data = np.ceil(counts.data * 9)
    counts[7] = 0  # an empty row
    counts.eliminate_zeros()
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    path = tmp_path / f"{fmt}.h5ad"
    matrix = counts.toarray() if fmt == "dense" else counts.asformat(fmt)
    ad.AnnData(matrix, obs=obs, var=var).write_h5ad(path)
    return path, counts, labels


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("bands", ["one", "several", "spilled"])
def test_sorted_rows_match_the_reference(tmp_path, monkeypatch, fmt, bands):
    path, counts, labels = _screen(tmp_path, fmt)
    if bands != "one":  # several row bands: one pass over the source each, or one pass spilling the rest
        for _module in (cxm_io_convert, cxm_io_readers, cxm_io_subset):
            monkeypatch.setattr(_module, "_conversion_buffer_budget_bytes", lambda _limit, _name=None: 2_000)
    if bands == "spilled":
        monkeypatch.setattr(cxm_io_convert, "_page_cache_is_charged", lambda: True)  # as in a Slurm job
        monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: tmp_path)
        passes = []
        real = cxm_io_convert._source_chunks
        for _module in (cxm_io_convert, cxm_io_subset):
            monkeypatch.setattr(_module, "_source_chunks",
                                lambda *args: (passes.append(args), real(*args))[1])
    out = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "sorted.h5ad",
                               chunk_size=64, verbose=False)
    order = perturbation_sort_order(labels, "ctrl")
    result = ad.read_h5ad(out)
    if fmt == "dense":
        assert isinstance(result.X, np.ndarray)
    else:
        assert sp.isspmatrix_csr(result.X) or isinstance(result.X, sp.csr_array)
        assert result.X.has_sorted_indices
    if bands == "spilled" and fmt == "csr":
        assert len(passes) == 1                       # the source read once
    got = result.X if isinstance(result.X, np.ndarray) else result.X.toarray()
    np.testing.assert_array_equal(got, counts[order].toarray())
    assert list(result.obs_names) == [f"c{i}" for i in order]
    assert result.uns["sorting_metadata"]["sorted_by"] == "perturbation"


def test_contiguous_ranges_keeps_only_single_runs():
    from crispyx._core.grouping import contiguous_ranges

    assert contiguous_ranges(np.array([], dtype=str)) == {}
    assert contiguous_ranges(np.array(["c", "c", "a", "b", "b"])) == {
        "c": slice(0, 2), "a": slice(2, 3), "b": slice(3, 5)}
    # "a" split over two runs is left out; the rest are still ranges.
    assert contiguous_ranges(np.array(["a", "b", "a", "c"])) == {"b": slice(1, 2), "c": slice(3, 4)}


def test_sorted_file_stores_no_per_label_map(tmp_path):
    """One HDF5 dataset per label in uns made every backed open of a
    genome-wide sorted file take over a second; the ranges come from obs."""
    import h5py

    path, _, _ = _screen(tmp_path, "csr")
    out = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "sorted.h5ad", verbose=False)
    with h5py.File(out, "r") as handle:
        assert set(handle["uns/sorting_metadata"]) == {"original_path", "sorted_by", "control_label", "timestamp"}


def test_sorted_copy_of_an_older_layout_is_rewritten(tmp_path):
    import h5py

    path, _, _ = _screen(tmp_path, "csr")
    out = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "sorted.h5ad", verbose=False)
    with h5py.File(out, "r+") as handle:  # as a 0.2.18 copy: sorted layout 3
        del handle["uns/crispyx/schema"]
        handle["uns/crispyx/schema"] = 3
    sort_by_perturbation(path, "perturbation", "ctrl", output_path=out, verbose=False)
    assert read_stamp(out)["schema"] == "0.3.0"


def test_filtering_a_file_sorted_by_an_earlier_release_drops_its_row_map():
    from crispyx.io.subset import filtered_sorting_metadata

    obs = pd.DataFrame({"perturbation": ["ctrl", "ctrl", "B"]})
    old = {"sorted_by": "perturbation", "control_label": "ctrl", "original_path": "raw.h5ad", "timestamp": "t",
           "n_perturbations": 3, "perturbation_boundaries": {"ctrl": [0, 3], "A": [3, 5], "B": [5, 6]},
           "sort_order": [0, 1, 2, 3, 4, 5]}
    kept = filtered_sorting_metadata({"sorting_metadata": old}, obs)["sorting_metadata"]
    assert kept == {"sorted_by": "perturbation", "control_label": "ctrl", "original_path": "raw.h5ad", "timestamp": "t"}


def test_chunk_starts_follow_the_selected_runs():
    from crispyx.io.stream import chunk_starts

    assert chunk_starts(10, 4, selected=np.ones(10, dtype=bool)) == [0, 4, 8]  # all selected: the grid
    selected = np.zeros(20, dtype=bool)
    selected[[2, 3, 4, 5, 6, 15, 16]] = True
    assert chunk_starts(20, 4, selected=selected) == [2, 6, 15]  # gaps skipped, chunks at run starts
    assert chunk_starts(20, 4, selected=np.zeros(20, dtype=bool)) == []
    with pytest.raises(ValueError, match="start_chunk"):  # no fixed grid to resume a selection on
        chunk_starts(20, 4, start_chunk=1, selected=selected)


def _log_screen(tmp_path):
    rng = np.random.default_rng(5)
    labels = rng.choice(["ctrl"] * 4 + [f"G{i}" for i in range(12)], 600)
    counts = rng.poisson(3, (labels.size, 15)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(labels.size)])
    path = tmp_path / "scattered.h5ad"
    ad.AnnData(sp.csr_matrix(np.log1p(counts)), obs=obs).write_h5ad(path)
    return path, labels


def test_t_test_on_a_subset_reads_only_its_rows_of_a_sorted_file(tmp_path, monkeypatch):
    import crispyx as cx

    path, labels = _log_screen(tmp_path)
    sorted_path = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "s.h5ad", verbose=False)
    real = cxm__core_grouping._add_group_moments
    rows_read = []
    monkeypatch.setattr(cxm_de_t_test, "_add_group_moments",
                        lambda block, *args: (rows_read.append(block.shape[0]), real(block, *args))[1])
    kw = dict(perturbation_column="perturbation", control_label="ctrl", perturbations=["G3", "G7"],
              cell_chunk_size=32, verbose=False, min_pct_ctrl=0.0, min_pct_pert=0.0, min_mean_ctrl=0.0,
              min_mean_pert=0.0)
    on_sorted = cx.t_test(sorted_path, output_path=tmp_path / "t_sorted.h5ad", **kw)
    wanted = int(np.isin(labels, ["ctrl", "G3", "G7"]).sum())
    assert wanted <= sum(rows_read) < wanted + 3 * 32  # each range's last chunk may run past it
    rows_read.clear()
    on_scattered = cx.t_test(path, output_path=tmp_path / "t_scattered.h5ad", **kw)
    full = cx.t_test(path, output_path=tmp_path / "t_full.h5ad", **{**kw, "perturbations": None})
    for label in ("G3", "G7"):
        for result in (on_scattered, full):
            np.testing.assert_allclose(on_sorted[label].statistic, result[label].statistic, rtol=1e-10)
            np.testing.assert_allclose(on_sorted[label].pvalue, result[label].pvalue, rtol=1e-10)


def test_nb_glm_names_its_result_after_the_callers_file_and_reuses_it(tmp_path, monkeypatch):
    """The sorted copy is an implementation detail: without output_path the
    result is named after the file the caller gave, where a repeated call
    looks for it."""
    path, _, _ = _screen(tmp_path, "csr")
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    kw = dict(perturbation_column="perturbation", control_label="ctrl", n_jobs=1, verbose=False)
    first = cxm_de_nb_glm.nb_glm_test(path, **kw)
    assert (tmp_path / "csr_sorted.h5ad").exists()
    assert first.result_path == resolve_output_path(path, suffix="nb_glm")

    def sorted_input(*args, **kwargs):
        raise AssertionError("fitted again instead of reusing the result")

    monkeypatch.setattr(cxm_de_nb_glm, "_sorted_input", sorted_input)
    assert cxm_de_nb_glm.nb_glm_test(path, **kw).result_path == first.result_path
@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("bands", ["one", "several", "spilled"])
def test_layers_and_cell_slots_follow_the_cells(tmp_path, monkeypatch, fmt, bands):
    path, counts, labels = _screen(tmp_path, fmt)
    if bands != "one":
        for _module in (cxm_io_convert, cxm_io_readers, cxm_io_subset):
            monkeypatch.setattr(_module, "_conversion_buffer_budget_bytes", lambda _limit, _name=None: 2_000)
    if bands == "spilled":  # as in a Slurm job: the later bands spilled to a scratch folder named for the layer
        monkeypatch.setattr(cxm_io_convert, "_page_cache_is_charged", lambda: True)
        monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: tmp_path)
    a = ad.read_h5ad(path)
    rng = np.random.default_rng(5)
    a.layers["dense"] = counts.toarray() * 2
    a.layers["csc"] = sp.csc_matrix(counts * 3)
    a.layers["csr"] = sp.csr_matrix(counts * 4)
    a.obsm["X_pca"] = rng.random((a.n_obs, 3))
    a.obsm["frame"] = pd.DataFrame({"u": np.arange(a.n_obs)}, index=a.obs_names)
    a.obsp["distances"] = sp.random(a.n_obs, a.n_obs, density=0.01, format="csr", random_state=6)
    a.varm["PCs"] = rng.random((a.n_vars, 3))
    a.raw = a.copy()
    a.write_h5ad(path)
    with pytest.warns(UserWarning, match="`.raw`"):
        out = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "s.h5ad", chunk_size=64,
                                   verbose=False)
    order = perturbation_sort_order(labels, "ctrl")
    got = ad.read_h5ad(out)
    assert list(got.obs_names) == list(a.obs_names[order])
    assert isinstance(got.layers["dense"], np.ndarray)
    np.testing.assert_array_equal(got.layers["dense"], a.layers["dense"][order])
    for key in ("csc", "csr"):
        assert sp.issparse(got.layers[key]) and got.layers[key].format == "csr"
        np.testing.assert_array_equal(got.layers[key].toarray(), a.layers[key].toarray()[order])
    np.testing.assert_array_equal(got.X.toarray() if sp.issparse(got.X) else got.X, counts.toarray()[order])
    np.testing.assert_array_equal(got.obsm["X_pca"], a.obsm["X_pca"][order])
    assert list(got.obsm["frame"]["u"]) == list(order)
    np.testing.assert_array_equal(got.obsp["distances"].toarray(), a.obsp["distances"].toarray()[order][:, order])
    np.testing.assert_array_equal(got.varm["PCs"], a.varm["PCs"])
    assert got.raw is None


def test_unused_categories_are_kept(tmp_path):
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(["A", "ctrl", "B", "ctrl"], categories=["ctrl", "A", "B", "C"])},
        index=[f"c{i}" for i in range(4)],
    )
    source = tmp_path / "s.h5ad"
    ad.AnnData(sp.csr_matrix(np.eye(4, 3, dtype=np.float32)), obs=obs).write(source)
    out = sort_by_perturbation(source, perturbation_column="perturbation", control_label="ctrl",
                               output_path=tmp_path / "sorted.h5ad", verbose=False)
    sorted_obs = ad.read_h5ad(out).obs
    assert list(sorted_obs["perturbation"].cat.categories) == ["ctrl", "A", "B", "C"]
    assert list(sorted_obs["perturbation"])[:2] == ["ctrl", "ctrl"]
