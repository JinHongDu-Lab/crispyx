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
import crispyx.preprocessing.normalize as cxm_pp_normalize
import crispyx.preprocessing.qc as cxm_pp_qc
import crispyx.preprocessing.sample as cxm_pp_sample
from crispyx._core.checkpoint import read_stamp
from crispyx.io.backed import resolve_output_path
from crispyx.io.subset import perturbation_sort_order, sort_by_perturbation


def _fails(message: str):
    def fail(*args, **kwargs):
        raise AssertionError(message)
    return fail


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
        monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: True)  # as in a Slurm job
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


def test_csc_column_chunks_are_sized_from_their_non_zeros():
    """A column holds up to one non-zero per cell, so chunk_size columns of a
    CSC screen can hold far more than the budget: the chunk is halved until
    every run of that many columns fits, down to one column."""
    from crispyx.io.subset import _columns_per_chunk

    even = np.cumsum([0] + [10] * 16)
    assert _columns_per_chunk(even, 4096, per_entry_bytes=1, budget_bytes=1e9) == 16
    assert _columns_per_chunk(even, 8, per_entry_bytes=1, budget_bytes=1e9) == 8
    assert _columns_per_chunk(even, 4096, per_entry_bytes=1, budget_bytes=45) == 4
    one_dense = np.cumsum([0] + [10] * 7 + [100] + [10] * 8)
    assert _columns_per_chunk(one_dense, 4096, per_entry_bytes=1, budget_bytes=125) == 2
    assert _columns_per_chunk(one_dense, 4096, per_entry_bytes=1, budget_bytes=50) == 1


def test_a_csc_source_is_read_in_column_chunks_that_fit_the_budget(tmp_path, monkeypatch):
    path, counts, labels = _screen(tmp_path, "csc")
    budget = 20_000
    monkeypatch.setattr(cxm_io_subset, "_conversion_buffer_budget_bytes", lambda _limit, _name=None: budget)
    read = []
    real = cxm_io_subset._source_chunks

    def recording(*args):
        for major0, chunk in real(*args):
            read.append(chunk.nnz)
            yield major0, chunk

    monkeypatch.setattr(cxm_io_subset, "_source_chunks", recording)
    out = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "sorted.h5ad", verbose=False)
    # Three chunks' float32 values, int32 indices and 8-byte output rows per non-zero.
    assert max(read) * 3 * (4 + 4 + 8) <= budget
    order = perturbation_sort_order(labels, "ctrl")
    np.testing.assert_array_equal(ad.read_h5ad(out).X.toarray(), counts[order].toarray())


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


@pytest.mark.parametrize("derive", [
    "write_filtered_subset", "subsample", "qc_summary in memory", "qc_summary streamed", "collapse_genes",
    "normalize_total_log1p", "normalize_total_log1p in memory", "downsample_counts", "recover_counts",
])
def test_a_file_derived_from_a_sorted_copy_does_not_pass_for_it(tmp_path, derive):
    """Its provenance stamp is the copy's, not the derived file's."""
    path, _, _ = _screen(tmp_path, "csr")
    copy = sort_by_perturbation(path, "perturbation", "ctrl", output_path=tmp_path / "sorted.h5ad", verbose=False)
    assert read_stamp(copy)["kind"] == "sorted"
    out = tmp_path / "derived.h5ad"
    if derive == "write_filtered_subset":
        cxm_io_subset.write_filtered_subset(copy, cell_mask=np.arange(500) % 2 == 0, gene_mask=np.ones(40, dtype=bool),
                                            output_path=out)
    elif derive == "subsample":
        cxm_pp_sample.subsample(copy, n=50, output_path=out, verbose=False)
    elif derive.startswith("qc_summary"):
        cxm_pp_qc.quality_control_summary(
            copy, perturbation_column="perturbation", control_label="ctrl", min_genes=1, min_cells_per_perturbation=1,
            min_cells_per_gene=1, output_path=out, force_streaming=derive.endswith("streamed"), verbose=False,
        )
    elif derive == "collapse_genes":
        cxm_pp_normalize.collapse_genes(copy, out, by=[f"G{i // 2}" for i in range(40)], verbose=False)
    elif derive.startswith("normalize_total_log1p"):
        source = ad.read_h5ad(copy) if derive.endswith("in memory") else copy
        cxm_pp_normalize.normalize_total_log1p(source, out, verbose=False)
    elif derive == "downsample_counts":
        cxm_pp_normalize.downsample_counts(copy, out, counts_per_cell=5, verbose=False)
    else:  # from normalised counts that carry the copy's stamp
        normalised = tmp_path / "normalised.h5ad"
        cxm_pp_normalize.normalize_total_log1p(copy, normalised, verbose=False)
        adata, counts = ad.read_h5ad(normalised), ad.read_h5ad(copy)
        adata.obs["n_counts"] = np.asarray(counts.X.sum(axis=1)).ravel()
        adata.uns["crispyx"] = counts.uns["crispyx"]
        adata.write_h5ad(normalised)
        cxm_pp_normalize.recover_counts(normalised, out, n_counts_column="n_counts", verbose=False)
    assert out.exists() and read_stamp(out) is None


def test_a_copy_is_known_by_the_control_label_that_orders_it(tmp_path, monkeypatch, capsys):
    """A copy sorted with the control label left to be found is reused by a
    call that names that label, and the other way round, reading obs alone,
    not the source's matrices or embeddings, and printing nothing when
    quiet; another control label writes it again, and one that names no
    cell writes nothing."""
    path, _, _ = _screen(tmp_path, "csr")
    out = tmp_path / "sorted.h5ad"
    sort_by_perturbation(path, "perturbation", None, output_path=out, verbose=False)
    real, written = cxm_io_subset._write_sorted_sparse, []
    monkeypatch.setattr(cxm_io_subset, "_write_sorted_sparse",
                        lambda *args, **kwargs: (written.append(args[2]), real(*args, **kwargs))[1])
    capsys.readouterr()
    with monkeypatch.context() as patched:
        patched.setattr(cxm_io_subset, "read_backed", _fails("read the whole source to reuse its copy"))
        sort_by_perturbation(path, "perturbation", "ctrl", output_path=out, verbose=False)
        sort_by_perturbation(path, "perturbation", None, output_path=out, verbose=False)
        with pytest.raises(ValueError, match="control_label 'ctlr' names no cell"):
            sort_by_perturbation(path, "perturbation", "ctlr", output_path=out, verbose=False)
    assert written == [] and capsys.readouterr().out == ""
    sort_by_perturbation(path, "perturbation", "A", output_path=out, verbose=False)
    assert written == ["X"]


def _anndata_07_screen(path, labels):
    """An h5ad as anndata 0.7 wrote it (dataframe encoding 0.1.0), which
    anndata still reads: a categorical column is integer codes whose
    ``categories`` attribute refers to ``obs/__categories/<column>``."""
    import h5py

    text = h5py.string_dtype()
    categories = np.array(sorted(set(labels)))

    def frame(f, key, index, columns):
        group = f.create_group(key)
        group.attrs.update({"encoding-type": "dataframe", "encoding-version": "0.1.0", "_index": "_index"})
        group.attrs.create("column-order", np.array(list(columns), dtype=object), dtype=text)
        group.create_dataset("_index", data=np.array(index, dtype=object), dtype=text)
        for name, values in columns.items():
            known = group.create_dataset(f"__categories/{name}", data=categories.astype(object), dtype=text)
            known.attrs["ordered"] = False
            group.create_dataset(name, data=np.searchsorted(categories, values).astype(np.int8))
            group[name].attrs["categories"] = known.ref

    with h5py.File(path, "w") as f:
        f.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        f.create_dataset("X", data=np.random.default_rng(0).poisson(2, (labels.size, 6)).astype(np.float32))
        frame(f, "obs", [f"c{i}" for i in range(labels.size)], {"perturbation": labels})
        frame(f, "var", [f"g{i}" for i in range(6)], {})
        f.create_group("uns")


@pytest.mark.parametrize("layout", ["anndata 0.7", "read-only, its obs rewrite interrupted"])
def test_the_labels_are_read_as_the_obs_table_decodes_them(tmp_path, layout):
    """The labels come from obs as its table reader decodes it: codes and
    categories in anndata 0.7's layout, and the new table of a rewrite
    killed between its moves, left as it is in a file crispyx cannot write."""
    import os
    import stat

    import h5py
    from anndata.io import write_elem

    from crispyx.io.h5 import load_obs

    labels = np.random.default_rng(1).choice(["ctrl", "A", "B"], 90)
    path = tmp_path / "screen.h5ad"
    if layout == "anndata 0.7":
        _anndata_07_screen(path, labels)
    else:
        obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(labels.size)])
        ad.AnnData(np.ones((labels.size, 6), dtype=np.float32), obs=obs).write_h5ad(path)
        with h5py.File(path, "r+") as f:
            write_elem(f, "obs.__new__", load_obs(path).assign(h=1))
            f.move("obs", "obs.__old__")
        os.chmod(path, stat.S_IRUSR)
    try:
        for control_label in ("ctrl", None):
            out = sort_by_perturbation(path, "perturbation", control_label, output_path=tmp_path / "s.h5ad",
                                       force=True, verbose=False)
            got = ad.read_h5ad(out).obs["perturbation"].astype(str).to_numpy()
            np.testing.assert_array_equal(got, labels[perturbation_sort_order(labels, "ctrl")])
    finally:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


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
        monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: True)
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


def test_unused_var_categories_are_kept(tmp_path):
    adata = ad.AnnData(sp.csr_matrix(np.eye(4, dtype=np.float32)), obs=pd.DataFrame({"perturbation": list("baba")},
                       index=list("wxyz")))
    adata.var["kind"] = pd.Categorical(["p", "q", "p", "q"], categories=["p", "q", "unused"])
    adata.write_h5ad(tmp_path / "a.h5ad")
    out = cxm_io_subset.sort_by_perturbation(tmp_path / "a.h5ad", control_label="a", output_path=tmp_path / "s.h5ad")
    assert list(ad.read_h5ad(out).var["kind"].cat.categories) == ["p", "q", "unused"]
