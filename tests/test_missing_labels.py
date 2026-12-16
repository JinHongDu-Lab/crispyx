"""A cell without a label, batch or stratum, and a gene without a symbol, are
treated alike on pandas 2 and 3. ``astype(str)`` writes a missing value as the
string "nan" on pandas 2 (a group of its own) and keeps it missing on pandas 3
(where it broke sorting and file writes); each test here failed on at least
one of them."""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import crispyx as cx  # noqa: E402
from crispyx._core.grouping import UNLABELLED  # noqa: E402
from crispyx.de.logreg import logreg_test  # noqa: E402
from crispyx.io.backed import resolve_control_label  # noqa: E402
from crispyx.io.h5 import load_obs  # noqa: E402
from crispyx.io.subset import sort_by_perturbation  # noqa: E402
from crispyx.plotting import _plot_adata  # noqa: E402
from crispyx.preprocessing.metadata import normalise_perturbation_labels, standardize_dataset  # noqa: E402
from crispyx.preprocessing.qc import quality_control_summary  # noqa: E402

KEPT = ["A", "NTC"]  # the labels with at least 10 cells


def _screen(tmp_path: Path, *, layout: str = "csr", log: bool = False) -> Path:
    """186 cells in random order: 60 controls (``NTC``), 60 of A, 6 of B and
    60 without a label, as many as pass a cell-count filter (as pandas 2's
    group "nan" did). Those 60 have no batch, nor have one control and two
    cells of A; the second gene has no symbol."""
    rng = np.random.default_rng(0)
    labels = np.array(["NTC"] * 60 + ["A"] * 60 + ["B"] * 6 + [None] * 60, dtype=object)
    batch = np.array(["b1", "b2"] * 93, dtype=object)
    batch[pd.isna(labels)] = None
    batch[[0, 60, 61]] = None  # one control, two cells of A
    order = rng.permutation(labels.size)
    counts = rng.poisson(3.0, size=(labels.size, 30)).astype(np.float32)
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(labels[order]), "batch": pd.Categorical(batch[order])},
        index=[f"c{i}" for i in range(labels.size)],
    )
    var = pd.DataFrame(
        {"gene_symbols": pd.Categorical(["G0", None] + [f"G{j}" for j in range(2, 30)])},
        index=[f"g{j}" for j in range(30)],
    )
    matrix = (sp.csr_matrix if layout == "csr" else sp.csc_matrix)(np.log1p(counts) if log else counts)
    path = tmp_path / f"screen_{layout}{'_log' if log else ''}.h5ad"
    ad.AnnData(matrix, obs=obs, var=var).write_h5ad(path)
    return path


def _labels(path: Path) -> pd.Series:
    return load_obs(path)["perturbation"].astype(object)


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize(("write", "streaming"), [(False, False), (True, False), (True, True)])
def test_qc_keeps_no_cell_without_a_perturbation_label(tmp_path, layout, write, streaming):
    """Masks only, in memory, and streamed by rows (CSR) or columns (CSC)."""
    path = _screen(tmp_path, layout=layout)
    result = quality_control_summary(
        path, perturbation_column="perturbation", min_genes=1, min_cells_per_perturbation=10,
        min_cells_per_gene=1, force_streaming=streaming, output_path=tmp_path / "qc.h5ad" if write else None,
        verbose=False,
    )
    labels = _labels(path)
    assert result.cell_mask.tolist() == labels.isin(KEPT).tolist()
    assert sorted(result.perturbation_keep) == KEPT
    if write:
        assert sorted(pd.unique(_labels(tmp_path / "qc.h5ad"))) == KEPT
        result.filtered.close()


def test_filter_perturbations_counts_no_group_of_unlabelled_cells(tmp_path):
    path = _screen(tmp_path)
    mask, counts = cx.pp.filter_perturbations(
        path, perturbation_column="perturbation", min_cells=10, return_counts=True, verbose=False,
    )
    assert mask.tolist() == _labels(path).isin(KEPT).tolist()
    assert sorted(counts.index) == ["A", "B", "NTC"]


def test_control_label_is_inferred_past_missing_labels():
    labels = np.array(["NTC", np.nan, "A", UNLABELLED], dtype=object)
    assert resolve_control_label(labels, None, verbose=False) == "NTC"


def test_sorting_puts_the_unlabelled_cells_in_one_block(tmp_path):
    path = _screen(tmp_path)
    labels = _labels(sort_by_perturbation(path, output_path=tmp_path / "sorted.h5ad", verbose=False))
    assert labels.size == 186 and labels.iloc[0] == "NTC"
    runs = labels.fillna("<none>")
    assert (runs != runs.shift()).sum() == 4  # NTC, then A, B and the unlabelled cells, each once


def _mean_reducer() -> cx.BatchReducer:
    def initialize(width):
        return {"n": 0, "sum": np.zeros(width)}

    def update(state, block):
        block = np.asarray(block, dtype=np.float64)
        state["n"] += block.shape[0]
        state["sum"] += block.sum(axis=0)

    def finalize(state):
        return cx.BatchStatistic(state["sum"] / state["n"], state["n"])

    return cx.BatchReducer(initialize, update, finalize)


def test_batch_process_makes_no_group_of_unlabelled_cells(tmp_path):
    """Nor counts their missing batch: they are left out whatever it is."""
    path = _screen(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cx.tl.batch_process(
            path, _mean_reducer(), groupby="perturbation", batch_column="batch", statistic_name="mean",
            output_path=tmp_path / "batch.h5ad", verbose=False,
        )
    result.close()
    assert sorted(ad.read_h5ad(tmp_path / "batch.h5ad").obs_names) == ["A", "B", "NTC"]
    reported = [str(w.message) for w in caught if "missing 'batch'" in str(w.message)]
    assert len(reported) == 1 and "3 cells have a missing 'batch' value" in reported[0]


def test_normalized_effects_list_no_batch_of_cells_without_one(tmp_path):
    path = _screen(tmp_path)
    cx.pb.normalized_effects(
        path, perturbation_column="perturbation", batch_column="batch", output_path=tmp_path / "effects.h5ad",
        verbose=False,
    ).close()
    assert sorted(ad.read_h5ad(tmp_path / "effects.h5ad").uns["batch_ids"]) == ["b1", "b2"]


def test_subsample_draws_no_cell_with_a_missing_stratum_or_unit(tmp_path):
    path = _screen(tmp_path)
    with pytest.warns(UserWarning, match="60 cells have no value in 'perturbation' and are not drawn"):
        out = cx.pp.subsample(path, n=5, groupby="perturbation", output_path=tmp_path / "cells.h5ad", verbose=False)
    assert out.obs["perturbation"].value_counts().to_dict() == {"A": 5, "B": 5, "NTC": 5}
    out.close()
    with pytest.warns(UserWarning, match="63 cells have no value in 'perturbation' or 'batch' and are not drawn"):
        out = cx.pp.subsample(
            path, n=1, groupby="perturbation", unit="batch", output_path=tmp_path / "units.h5ad", verbose=False,
        )
    assert out.obs["perturbation"].notna().all() and out.obs["batch"].notna().all()
    assert sorted(out.obs.groupby("perturbation", observed=True)["batch"].nunique().items()) == [
        ("A", 1), ("B", 1), ("NTC", 1)
    ]
    out.close()


def test_normalising_labels_leaves_a_missing_label_missing(tmp_path):
    path = _screen(tmp_path)
    standardized = _labels(standardize_dataset(path, "perturbation", None, None, tmp_path / "standardized"))
    assert standardized.isna().sum() == 60 and sorted(standardized.dropna().unique()) == ["A", "B", "control"]
    labels = normalise_perturbation_labels(path, "perturbation", inplace=False)
    assert labels.isna().sum() == 60 and sorted(labels.dropna().unique()) == ["A", "B", "NTC"]
    normalise_perturbation_labels(path, "perturbation", canonical_control="control")
    assert _labels(path).isna().sum() == 60 and sorted(_labels(path).dropna().unique()) == ["A", "B", "control"]


def test_perturbation_counts_plot_has_no_bar_for_unlabelled_cells(tmp_path):
    path = _screen(tmp_path)
    ax = cx.pl.qc_perturbation_counts(data=path, perturbation_column="perturbation", show=False)
    assert sorted(t.get_text() for t in ax.get_xticklabels()) == ["A", "B", "NTC"]
    plt.close("all")


def test_a_gene_without_a_symbol_is_named_by_its_var_name(tmp_path):
    """pandas 2 named it "nan"; pandas 3 could not write the result."""
    path = _screen(tmp_path, log=True)
    result = cx.t_test(
        path, perturbation_column="perturbation", control_label="NTC", gene_name_column="gene_symbols",
        output_path=tmp_path / "t.h5ad", verbose=False,
    )
    assert list(ad.read_h5ad(result.result_path).var_names[:3]) == ["G0", "g1", "G2"]
    result = logreg_test(
        path, perturbation_column="perturbation", control_label="NTC", gene_name_column="gene_symbols",
        output_path=tmp_path / "logreg.h5ad", verbose=False,
    )
    assert list(ad.read_h5ad(result.result_path).var_names[:3]) == ["G0", "g1", "G2"]


def test_dendrogram_from_x_pca_uses_scanpys_current_argument(tmp_path):
    """Scanpy 1.13 renamed ``use_rep`` to ``use`` and warns on the old name."""
    rng = np.random.default_rng(1)
    n, g = 300, 80
    X = np.log1p(rng.poisson(rng.gamma(0.5, 1.0, g), (n, g)))
    obs = pd.DataFrame({"cluster": pd.Categorical(rng.choice(list("abcde"), n))}, index=[f"c{i}" for i in range(n)])
    adata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))
    sc.pp.pca(adata, n_comps=10)
    path = tmp_path / "wide.h5ad"
    adata.write_h5ad(path)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*use_rep.*", category=FutureWarning)
        got = _plot_adata(path, ["g1"], ["cluster"], use_raw=None, layer=None, gene_symbols=None,
                          dendrogram=["cluster"], name="pl.test")
    sc.tl.dendrogram(adata, "cluster")  # on X_pca, as Scanpy picks above 50 genes
    np.testing.assert_allclose(got.uns["dendrogram_cluster"]["linkage"], adata.uns["dendrogram_cluster"]["linkage"])
