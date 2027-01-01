"""Tests for cx.pp.subsample / crispyx.preprocessing.sample.subsample.

Covers: exact n vs. frac, single- and multi-column stratification, unit="cell"
vs. unit="<column>" cluster sampling, drop_insufficient behavior, reproducibility,
and that write_filtered_subset (the shared streaming writer) now carries
obsm/obsp/varm/layers/uns through a filtered/subsampled output, warning-and-
skipping `.raw`.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.io.subset as cxm_io_subset
from crispyx.io.subset import write_filtered_subset


def _make_h5ad(
    tmp_path: Path,
    *,
    n_cells_per_group: dict[str, int],
    n_genes: int = 20,
    batches_per_group: dict[str, list[str]] | None = None,
    seed: int = 0,
    with_extra_slots: bool = False,
    with_raw: bool = False,
) -> Path:
    """Build a small synthetic h5ad with a 'pert' obs column (and optionally
    'batch'), returning its path.
    """
    rng = np.random.default_rng(seed)
    perts, batches = [], []
    for pert, n in n_cells_per_group.items():
        perts.extend([pert] * n)
        if batches_per_group is not None:
            choices = batches_per_group[pert]
            batches.extend(rng.choice(choices, size=n).tolist())
    n_cells = len(perts)
    counts = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)

    obs_dict = {"pert": perts}
    if batches_per_group is not None:
        obs_dict["batch"] = batches
    obs = pd.DataFrame(obs_dict, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_genes)])

    adata = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    if with_extra_slots:
        adata.obsm["X_pca"] = rng.normal(size=(n_cells, 3)).astype(np.float32)
        adata.varm["PCs"] = rng.normal(size=(n_genes, 3)).astype(np.float32)
        conn = sp.random(n_cells, n_cells, density=0.05, random_state=seed, format="csr")
        adata.obsp["connectivities"] = conn
        adata.varp["gene_net"] = sp.random(n_genes, n_genes, density=0.1, random_state=seed, format="csr")
        adata.layers["counts2"] = (counts * 2).astype(np.float32)
        adata.uns["some_key"] = "hello"
    if with_raw:
        adata.raw = adata

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "data.h5ad"
    adata.write(path)
    return path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["write_filtered_subset", "subsample", "downsample_counts", "recover_counts",
                                  "collapse_genes"])
def test_the_estimate_counts_the_widths_each_writer_stores(tmp_path, monkeypatch, name):
    """Five writers share one upper bound, the input's non-zeros, but each
    stores its own widths: the input's float64 values or float32, and int32
    indices or int64 from 2**31 non-zeros (a stand-in threshold here). The
    estimate counts what the writer stores, not the widest of them."""
    import h5py

    from crispyx._core.budget import estimate_sparse_output_bytes
    from crispyx.io import stream
    from crispyx.preprocessing import normalize

    monkeypatch.setattr(normalize, "_index_dtype", lambda nnz, shape: np.int64)
    monkeypatch.setattr(stream, "_index_dtype", lambda nnz, shape: np.int64)
    rng = np.random.default_rng(3)
    counts = rng.poisson(2.0, (40, 12)).astype(np.float64)
    counts[np.arange(40), np.arange(40) % 12] = 1  # no empty cell; a 1 in each, as recover_counts needs
    if name == "recover_counts":  # log-normalised input
        counts = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    var = pd.DataFrame({"symbol": [f"G{j}" for j in range(12)]}, index=[f"g{j}" for j in range(12)])
    obs = pd.DataFrame({"group": ["a", "b"] * 20}, index=[f"c{i}" for i in range(40)])
    path = tmp_path / "input.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write(path)
    out = tmp_path / "out.h5ad"
    run = {
        "write_filtered_subset": lambda: write_filtered_subset(path, cell_mask=np.ones(40, bool),
                                                               gene_mask=np.ones(12, bool), output_path=out),
        "subsample": lambda: cx.pp.subsample(path, frac=1.0, output_path=out),
        "downsample_counts": lambda: cx.pp.downsample_counts(path, out, counts_per_cell=10**6, verbose=False),
        "recover_counts": lambda: cx.pp.recover_counts(path, output_path=out, verbose=False),
        "collapse_genes": lambda: cx.pp.collapse_genes(path, output_path=out, by="symbol", verbose=False),
    }[name]
    run()
    with h5py.File(out, "r") as f:
        stored = f["X/data"].dtype.itemsize, f["X/indices"].dtype.itemsize
    nnz = sp.csr_matrix(counts).nnz
    expected = estimate_sparse_output_bytes(nnz, value_itemsize=stored[0], index_itemsize=stored[1])
    assert cx.estimate_disk_usage(name, path, output_path=out)["output"].required_bytes == expected


def test_requires_exactly_one_of_n_or_frac(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 10, "control": 10})
    with pytest.raises(TypeError):
        cx.pp.subsample(path)
    with pytest.raises(TypeError):
        cx.pp.subsample(path, n=5, frac=0.5)


def test_unknown_groupby_column_raises(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 10, "control": 10})
    with pytest.raises(KeyError):
        cx.pp.subsample(path, n=1, groupby="does_not_exist")


def test_output_path_equal_to_input_raises_and_keeps_input(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 30, "control": 30})
    before = ad.read_h5ad(path).X.toarray()
    with pytest.raises(ValueError, match="is the input file"):
        cx.pp.subsample(path, n=10, groupby=None, output_path=path, verbose=False)
    np.testing.assert_array_equal(ad.read_h5ad(path).X.toarray(), before)


@pytest.mark.parametrize("name, writer", [
    ("data.h5ad", lambda path: cx.pp.normalize_total_log1p(path, output_path=path, verbose=False)),
    ("data.h5ad", lambda path: cx.pp.convert_to_csc(path, output_path=path, verbose=False)),
    ("data.h5ad", lambda path: cxm_io_subset.sort_by_perturbation(path, perturbation_column="pert",
                                                             control_label="control", output_path=path)),
    # The default output name, given this data_name, is the input's own.
    ("data_cx_log1p.h5ad", lambda path: cx.pp.normalize_total_log1p(
        path, normalize=False, data_name="data_cx_log1p", verbose=False)),
], ids=["normalize", "convert_to_csc", "sort_by_perturbation", "default_name"])
def test_every_writer_refuses_to_overwrite_its_input(tmp_path, name, writer):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 30, "control": 30})
    path = path.rename(path.with_name(name))
    before = ad.read_h5ad(path).X.toarray()
    with pytest.raises(ValueError, match="is the input file"):
        writer(path)
    np.testing.assert_array_equal(ad.read_h5ad(path).X.toarray(), before)


def test_interrupted_subset_leaves_no_output(tmp_path, monkeypatch):
    """A subset killed mid-write leaves neither the output nor a partial."""

    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 30, "control": 30})
    out = tmp_path / "out.h5ad"

    def boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cxm_io_subset, "_stream_write_matrix_subset", boom)
    with pytest.raises(KeyboardInterrupt):
        write_filtered_subset(
            path, cell_mask=np.ones(60, bool), gene_mask=np.ones(20, bool), output_path=out,
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data.h5ad"]


def test_csc_source_is_subset_from_a_csr_copy(tmp_path):
    """Row-streaming CSC re-reads the whole matrix per chunk; the subset is
    written from a temporary CSR copy instead, removed afterwards."""
    path = _make_h5ad(tmp_path / "src", n_cells_per_group={"A": 30, "control": 30}, with_extra_slots=True)
    adata = ad.read_h5ad(path)
    adata.X = sp.csc_matrix(adata.X)
    adata.write(path)
    cell_mask = np.arange(60) % 3 == 0
    gene_mask = np.arange(20) % 2 == 0
    out = tmp_path / "out" / "subset.h5ad"
    write_filtered_subset(path, cell_mask=cell_mask, gene_mask=gene_mask, output_path=out,
                          chunk_size=7, format_mismatch_policy="convert")
    got = ad.read_h5ad(out)
    np.testing.assert_array_equal(got.X.toarray(), adata.X.toarray()[cell_mask][:, gene_mask])
    np.testing.assert_array_equal(got.layers["counts2"].toarray(),
                                  np.asarray(adata.layers["counts2"])[cell_mask][:, gene_mask])
    assert sorted(p.name for p in out.parent.iterdir()) == ["subset.h5ad"]


def test_unknown_unit_column_raises(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 10, "control": 10})
    with pytest.raises(KeyError):
        cx.pp.subsample(path, n=1, unit="does_not_exist")


# ---------------------------------------------------------------------------
# Exact n / frac, stratification
# ---------------------------------------------------------------------------

def test_exact_n_global_no_groupby(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 30, "control": 30})
    out = cx.pp.subsample(path, n=10, groupby=None, verbose=False)
    assert out.n_obs == 10


def test_frac_per_group(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 40, "B": 20, "control": 40})
    out = cx.pp.subsample(path, frac=0.5, groupby="pert", verbose=False)
    counts = out.obs["pert"].value_counts()
    assert counts.get("A", 0) == 20
    assert counts.get("B", 0) == 10
    assert counts.get("control", 0) == 20


def test_n_per_group_caps_every_stratum(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 40, "B": 40, "control": 40})
    out = cx.pp.subsample(path, n=15, groupby="pert", verbose=False)
    counts = out.obs["pert"].value_counts()
    assert (counts == 15).all()
    assert out.n_obs == 45


def test_multi_column_groupby_strata(tmp_path):
    path = _make_h5ad(
        tmp_path,
        n_cells_per_group={"A": 40, "control": 40},
        batches_per_group={"A": ["b1", "b2"], "control": ["b1", "b2"]},
    )
    out = cx.pp.subsample(path, n=5, groupby=["pert", "batch"], verbose=False)
    combo_counts = out.obs.groupby(["pert", "batch"], observed=True).size()
    assert (combo_counts == 5).all()


# ---------------------------------------------------------------------------
# unit="<column>" cluster sampling
# ---------------------------------------------------------------------------

def test_cluster_sampling_no_partial_unit_leakage(tmp_path):
    path = _make_h5ad(
        tmp_path,
        n_cells_per_group={"A": 60, "control": 60},
        batches_per_group={
            "A": ["b1", "b2", "b3", "b4"],
            "control": ["b1", "b2", "b3", "b4"],
        },
        seed=1,
    )
    out = cx.pp.subsample(path, n=2, groupby="pert", unit="batch", verbose=False)

    src = cx.read_backed(path)
    src_obs = src.obs.copy()
    src.file.close()

    for pert_value, sub in out.obs.groupby("pert", observed=True):
        kept_batches = set(sub["batch"].unique())
        # every kept batch's cells for this stratum must ALL be present
        for b in kept_batches:
            expected = int(((src_obs["pert"] == pert_value) & (src_obs["batch"] == b)).sum())
            actual = int((sub["batch"] == b).sum())
            assert actual == expected
        # no batch outside the kept set leaks in
        stratum_batches = set(src_obs.loc[src_obs["pert"] == pert_value, "batch"].unique())
        assert kept_batches <= stratum_batches
        assert len(kept_batches) == 2


# ---------------------------------------------------------------------------
# drop_insufficient behavior
# ---------------------------------------------------------------------------

def test_drop_insufficient_default_drops_small_group(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 3, "control": 40})
    with pytest.warns(UserWarning, match="dropped"):
        out = cx.pp.subsample(path, n=10, groupby="pert", verbose=False)
    counts = out.obs["pert"].value_counts()
    assert counts.get("A", 0) == 0
    assert counts.get("control", 0) == 10


def test_drop_insufficient_false_keeps_small_group_in_full(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 3, "control": 40})
    with pytest.warns(UserWarning, match="kept in full"):
        out = cx.pp.subsample(
            path, n=10, groupby="pert", drop_insufficient=False, verbose=False,
        )
    counts = out.obs["pert"].value_counts()
    assert counts.get("A", 0) == 3
    assert counts.get("control", 0) == 10


def test_n_zero_is_not_treated_as_insufficient(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 3, "control": 40})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = cx.pp.subsample(path, n=0, groupby="pert", verbose=False)
    subsample_warnings = [w for w in record if "pp.subsample" in str(w.message)]
    assert not subsample_warnings
    assert out.n_obs == 0


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_reproducible_with_same_random_state(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 50, "control": 50}, seed=3)
    out1 = cx.pp.subsample(
        path, n=10, groupby="pert", random_state=42,
        output_path=tmp_path / "out1.h5ad", verbose=False,
    )
    out2 = cx.pp.subsample(
        path, n=10, groupby="pert", random_state=42,
        output_path=tmp_path / "out2.h5ad", verbose=False,
    )
    assert list(out1.obs_names) == list(out2.obs_names)


def test_different_random_state_differs(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 50, "control": 50}, seed=3)
    out1 = cx.pp.subsample(
        path, n=10, groupby="pert", random_state=1,
        output_path=tmp_path / "out1.h5ad", verbose=False,
    )
    out2 = cx.pp.subsample(
        path, n=10, groupby="pert", random_state=2,
        output_path=tmp_path / "out2.h5ad", verbose=False,
    )
    assert list(out1.obs_names) != list(out2.obs_names)


def test_result_independent_of_chunk_size(tmp_path):
    path = _make_h5ad(tmp_path, n_cells_per_group={"A": 50, "control": 50}, seed=4)
    out1 = cx.pp.subsample(
        path, n=10, groupby="pert", chunk_size=8,
        output_path=tmp_path / "out1.h5ad", verbose=False,
    )
    out2 = cx.pp.subsample(
        path, n=10, groupby="pert", chunk_size=4096,
        output_path=tmp_path / "out2.h5ad", verbose=False,
    )
    assert list(out1.obs_names) == list(out2.obs_names)


# ---------------------------------------------------------------------------
# Slot preservation (write_filtered_subset)
# ---------------------------------------------------------------------------

def test_subsample_preserves_extra_slots(tmp_path):
    path = _make_h5ad(
        tmp_path, n_cells_per_group={"A": 40, "control": 40},
        with_extra_slots=True, seed=5,
    )
    out = cx.pp.subsample(path, n=10, groupby="pert", verbose=False)

    src_mem = ad.read_h5ad(path)
    out_mem = ad.read_h5ad(out.path)

    mask = src_mem.obs_names.isin(out_mem.obs_names)
    assert mask.sum() == out_mem.n_obs

    np.testing.assert_allclose(out_mem.obsm["X_pca"], src_mem.obsm["X_pca"][mask])
    np.testing.assert_allclose(out_mem.varm["PCs"], src_mem.varm["PCs"])
    np.testing.assert_allclose(
        out_mem.obsp["connectivities"].toarray(),
        src_mem.obsp["connectivities"][mask][:, mask].toarray(),
    )
    np.testing.assert_allclose(out_mem.varp["gene_net"].toarray(), src_mem.varp["gene_net"].toarray())
    out_counts2 = out_mem.layers["counts2"]
    out_counts2 = out_counts2.toarray() if sp.issparse(out_counts2) else out_counts2
    np.testing.assert_allclose(out_counts2, src_mem.layers["counts2"][mask])
    assert out_mem.uns["some_key"] == "hello"


def test_write_filtered_subset_preserves_extra_slots_directly(tmp_path):
    """Item 1 regression: the shared writer used by pp.filter_cells/etc. too."""
    path = _make_h5ad(
        tmp_path, n_cells_per_group={"A": 20, "control": 20},
        with_extra_slots=True, seed=6,
    )
    src_mem = ad.read_h5ad(path)
    cell_mask = np.zeros(src_mem.n_obs, dtype=bool)
    cell_mask[::2] = True
    gene_mask = np.ones(src_mem.n_vars, dtype=bool)

    out_path = tmp_path / "filtered.h5ad"
    write_filtered_subset(path, cell_mask=cell_mask, gene_mask=gene_mask, output_path=out_path)
    out_mem = ad.read_h5ad(out_path)

    assert out_mem.n_obs == int(cell_mask.sum())
    np.testing.assert_allclose(out_mem.obsm["X_pca"], src_mem.obsm["X_pca"][cell_mask])
    np.testing.assert_allclose(out_mem.varm["PCs"], src_mem.varm["PCs"])
    np.testing.assert_allclose(
        out_mem.obsp["connectivities"].toarray(),
        src_mem.obsp["connectivities"][cell_mask][:, cell_mask].toarray(),
    )
    np.testing.assert_allclose(out_mem.varp["gene_net"].toarray(), src_mem.varp["gene_net"].toarray())
    out_counts2 = out_mem.layers["counts2"]
    out_counts2 = out_counts2.toarray() if sp.issparse(out_counts2) else out_counts2
    np.testing.assert_allclose(out_counts2, src_mem.layers["counts2"][cell_mask])
    assert out_mem.uns["some_key"] == "hello"


@pytest.mark.parametrize("all_genes", [True, False])
def test_write_filtered_subset_skips_unselected_chunks(tmp_path, all_genes):
    """Rows kept only in a middle band (whole chunks unselected), from a CSR
    source whose rows store their columns out of order."""
    rng = np.random.default_rng(3)
    dense = rng.poisson(0.6, size=(60, 9)).astype(np.float32)
    matrix = sp.csr_matrix(dense)
    for row in range(matrix.shape[0]):  # reverse each row's column order
        lo, hi = matrix.indptr[row], matrix.indptr[row + 1]
        matrix.indices[lo:hi] = matrix.indices[lo:hi][::-1]
        matrix.data[lo:hi] = matrix.data[lo:hi][::-1]
    matrix.has_sorted_indices = False
    path = tmp_path / "unsorted.h5ad"
    ad.AnnData(matrix, var=pd.DataFrame(index=[f"g{i}" for i in range(9)])).write(path)
    cell_mask = np.zeros(60, dtype=bool)
    cell_mask[23:31] = True
    cell_mask[33] = True
    gene_mask = np.ones(9, dtype=bool) if all_genes else np.arange(9) % 3 != 1

    out_path = tmp_path / "band.h5ad"
    write_filtered_subset(path, cell_mask=cell_mask, gene_mask=gene_mask, output_path=out_path, chunk_size=5)
    out = ad.read_h5ad(out_path)
    np.testing.assert_array_equal(out.X.toarray(), dense[cell_mask][:, gene_mask])
    rows = np.split(out.X.indices, out.X.indptr[1:-1])
    assert all(np.all(np.diff(row) > 0) for row in rows)  # anndata expects sorted rows


def test_write_filtered_subset_disk_warning_counts_values_at_their_width(tmp_path, monkeypatch):
    """The space checked for bounds what is written: float64 values take 8
    bytes each, not the 4 of float32. ``estimate_disk_usage`` counts them
    so for every call that writes through it."""
    import h5py

    path = tmp_path / "f64.h5ad"
    ad.AnnData(sp.random(300, 40, density=0.3, format="csr", dtype=np.float64, random_state=0)).write(path)
    asked = []
    monkeypatch.setattr(cxm_io_subset, "warn_if_disk_space_low", lambda required, *args, **kwargs: asked.append(required))
    out = tmp_path / "out.h5ad"
    write_filtered_subset(path, cell_mask=np.ones(300, bool), gene_mask=np.ones(40, bool), output_path=out)
    with h5py.File(out, "r") as f:
        assert f["X/data"].dtype == np.float64
        written = f["X/data"].nbytes + f["X/indices"].nbytes
    assert len(asked) == 1 and written <= asked[0]
    for name in ("write_filtered_subset", "subsample", "qc_summary"):
        assert cx.estimate_disk_usage(name, path)["output"].required_bytes == asked[0], name


def test_write_filtered_subset_subsets_varp_by_gene_mask(tmp_path):
    """varp is gene-by-gene, so it must be subset along gene_mask, not cell_mask."""
    path = _make_h5ad(
        tmp_path, n_cells_per_group={"A": 20, "control": 20},
        with_extra_slots=True, seed=13,
    )
    src_mem = ad.read_h5ad(path)
    cell_mask = np.ones(src_mem.n_obs, dtype=bool)
    gene_mask = np.zeros(src_mem.n_vars, dtype=bool)
    gene_mask[::2] = True

    out_path = tmp_path / "filtered_genes.h5ad"
    write_filtered_subset(path, cell_mask=cell_mask, gene_mask=gene_mask, output_path=out_path)
    out_mem = ad.read_h5ad(out_path)

    assert out_mem.n_vars == int(gene_mask.sum())
    np.testing.assert_allclose(
        out_mem.varp["gene_net"].toarray(),
        src_mem.varp["gene_net"][gene_mask][:, gene_mask].toarray(),
    )


def test_write_filtered_subset_warns_and_drops_raw(tmp_path):
    path = _make_h5ad(
        tmp_path, n_cells_per_group={"A": 20, "control": 20}, with_raw=True, seed=7,
    )
    src_mem = ad.read_h5ad(path)
    cell_mask = np.ones(src_mem.n_obs, dtype=bool)
    gene_mask = np.ones(src_mem.n_vars, dtype=bool)
    out_path = tmp_path / "filtered.h5ad"

    with pytest.warns(UserWarning, match="raw"):
        write_filtered_subset(path, cell_mask=cell_mask, gene_mask=gene_mask, output_path=out_path)

    out_mem = ad.read_h5ad(out_path)
    assert out_mem.raw is None


def test_sparse_and_table_embeddings_follow_the_kept_rows(tmp_path):
    """``obsm``/``varm`` entries that are sparse matrices or DataFrames are
    subset in their own kind, columns' names and types included."""
    rng = np.random.default_rng(0)
    cells, genes = [f"c{i}" for i in range(12)], [f"g{i}" for i in range(5)]
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(2.0, (12, 5)).astype(np.float32)),
                       obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))
    adata.obsm["sparse"] = sp.csr_matrix(rng.poisson(0.5, (12, 4)).astype(np.float32))
    adata.obsm["table"] = pd.DataFrame({"score": rng.normal(size=12), "kind": pd.Categorical(["a", "b"] * 6)},
                                       index=cells)
    adata.varm["table"] = pd.DataFrame({"weight": np.arange(5.0), "name": list("vwxyz")}, index=genes)
    path, out = tmp_path / "in.h5ad", tmp_path / "out.h5ad"
    adata.write_h5ad(path)
    keep_cells, keep_genes = np.arange(12) % 3 != 0, np.array([True, False, True, True, False])
    write_filtered_subset(path, cell_mask=keep_cells, gene_mask=keep_genes, output_path=out)
    expected, written = ad.read_h5ad(path)[keep_cells, keep_genes].copy(), ad.read_h5ad(out)
    assert sp.issparse(written.obsm["sparse"])
    np.testing.assert_array_equal(written.obsm["sparse"].toarray(), expected.obsm["sparse"].toarray())
    pd.testing.assert_frame_equal(written.obsm["table"], expected.obsm["table"])
    pd.testing.assert_frame_equal(written.varm["table"], expected.varm["table"])


def test_a_dropped_category_takes_its_colour_along(tmp_path):
    adata = ad.AnnData(sp.csr_matrix(np.eye(4, dtype=np.float32)))
    adata.obs["cluster"] = pd.Categorical(list("abcb"))
    adata.uns["cluster_colors"] = ["red", "green", "blue"]
    adata.obs["line"] = pd.Categorical(["K562"] * 4)
    adata.uns["line_colors"] = {"K562": "red"}  # not as Scanpy stores them: left as it is
    adata.write_h5ad(tmp_path / "a.h5ad")
    keep = np.array([False, True, True, True])
    write_filtered_subset(tmp_path / "a.h5ad", cell_mask=keep, gene_mask=np.ones(4, dtype=bool),
                          output_path=tmp_path / "s.h5ad")
    written = ad.read_h5ad(tmp_path / "s.h5ad")
    assert list(written.obs["cluster"].cat.categories) == ["b", "c"]
    assert list(written.uns["cluster_colors"]) == ["green", "blue"]
    assert dict(written.uns["line_colors"]) == {"K562": "red"}
