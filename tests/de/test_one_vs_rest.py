"""One-vs-rest markers: ``reference="rest"`` in ``cx.tl.rank_genes_groups``,
checked against ``sc.tl.rank_genes_groups(reference="rest")``."""

from __future__ import annotations

import functools

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

import crispyx as cx
from crispyx.de.result import RankGenesGroupsResult

NO_FILTERS = dict(min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0)


LOGREG = pytest.param(functools.partial(cx.tl.rank_genes_groups, method="logreg"), id="logreg")


def _clusters(n_per: int = 40, n_genes: int = 30, seed: int = 0) -> ad.AnnData:
    """Four clusters, each with its own markers; log-normalised and sparse.
    Gene 0 is detected in cluster ``c1`` only; the last gene in no cell."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(["c0", "c1", "c2", "c3"], n_per)
    means = rng.uniform(0.2, 2.0, n_genes)[None, :].repeat(4, axis=0)
    for k in range(4):
        means[k, 1 + 3 * k : 4 + 3 * k] *= 4
    counts = rng.poisson(means[np.repeat(np.arange(4), n_per)]).astype(np.float32)
    counts[labels != "c1", 0] = 0
    counts[:, -1] = 0
    adata = ad.AnnData(sp.csr_matrix(counts), obs=pd.DataFrame({"cluster": labels}, index=[f"cell{i}" for i in range(len(labels))]),
                       var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def _markers(path, out, **kwargs) -> RankGenesGroupsResult:
    cx.tl.rank_genes_groups(path, groupby="cluster", reference="rest", output_path=out, verbose=False, **kwargs)
    return RankGenesGroupsResult(out)


def _scanpy(adata: ad.AnnData, method: str, groups="all") -> dict[str, pd.DataFrame]:
    adata = adata.copy()
    sc.tl.rank_genes_groups(adata, "cluster", groups=groups, reference="rest", method=method,
                            tie_correct=True, pts=True, corr_method="benjamini-hochberg")
    names = adata.uns["rank_genes_groups"]["names"].dtype.names
    return {g: sc.get.rank_genes_groups_df(adata, g).set_index("names").loc[adata.var_names] for g in names}


@pytest.mark.parametrize("fmt", ["csc", "csr"])
@pytest.mark.parametrize("method", ["wilcoxon", "t-test"])
def test_one_vs_rest_matches_scanpy(tmp_path, method, fmt):
    adata = _clusters()
    stored = adata.copy()
    stored.X = sp.csc_matrix(adata.X) if fmt == "csc" else adata.X
    path = tmp_path / "clusters.h5ad"
    stored.write_h5ad(path)
    result = _markers(path, tmp_path / f"{method}.h5ad", method=method, **NO_FILTERS)
    expected = _scanpy(adata, method)
    assert result.groups == ["c0", "c1", "c2", "c3"]
    for g, i in zip(result.groups, range(4)):
        want = expected[g]
        tested = np.isfinite(np.asarray(result.pvalues[i]))
        # Scanpy tests a gene detected in no cell (score 0, p 1); crispyx does not.
        assert tested.tolist() == [True] * 29 + [False]
        np.testing.assert_allclose(np.asarray(result.statistics[i])[tested], want["scores"][tested], rtol=1e-5)
        np.testing.assert_allclose(np.asarray(result.pvalues[i])[tested], want["pvals"][tested], rtol=1e-5, atol=1e-300)
        np.testing.assert_allclose(np.asarray(result.logfoldchanges[i])[tested], want["logfoldchanges"][tested], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(result.pts[i]), want["pct_nz_group"], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(result.pts_rest[i]), want["pct_nz_reference"], rtol=1e-6)
    # Gene 0 is a marker of c1 only: tested, though the rest never expresses it.
    assert result.pts_rest[1][0] == 0 and result.statistics[1][0] > 3


@pytest.mark.parametrize("scanpy_format", [False, True])
def test_rest_ranks_up_regulated_genes_first(tmp_path, scanpy_format):
    """Markers are ranked as Scanpy ranks them, by score rather than by its
    magnitude, in the result, Scanpy's ``uns`` and the table read from either."""
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    out = tmp_path / "markers.h5ad"
    cx.wilcoxon_test(path, groupby="cluster", reference="rest", output_path=out, scanpy_format=scanpy_format,
                     verbose=False, **NO_FILTERS)
    result = RankGenesGroupsResult(out)
    expected = adata.copy()
    sc.tl.rank_genes_groups(expected, "cluster", reference="rest", method="wilcoxon", tie_correct=True)
    for i, group in enumerate(result.groups):
        # Scanpy also ranks the gene no cell expresses (score 0); crispyx puts it last, untested.
        want = [name for name in expected.uns["rank_genes_groups"]["names"][group] if name != "g29"] + ["g29"]
        assert result.genes[np.asarray(result.order[i])].tolist() == want
        assert cx.pl.rank_genes_groups_df(out, group=group)["names"].tolist() == want


def test_rest_includes_groups_not_tested(tmp_path):
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    result = _markers(path, tmp_path / "c2.h5ad", perturbations=["c2"], **NO_FILTERS)
    want = _scanpy(adata, "wilcoxon", groups=["c2"])["c2"]
    assert result.groups == ["c2"]
    tested = np.isfinite(np.asarray(result.statistics[0]))
    np.testing.assert_allclose(np.asarray(result.statistics[0])[tested], want["scores"][tested], rtol=1e-5)


def test_logreg_rest_describes_groups_against_the_groups_not_fitted_too(tmp_path):
    """logreg's model of a selection is fitted on the selected groups only, as
    Scanpy's, but its logfoldchanges, pts and pts_rest are t_test's: each
    group against every other labelled cell, those of groups left out too."""
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    selected = ["c0", "c1"]
    logreg = _markers(path, tmp_path / "logreg.h5ad", method="logreg", perturbations=selected)
    t = _markers(path, tmp_path / "t.h5ad", method="t-test", perturbations=selected, **NO_FILTERS)
    assert logreg.groups == t.groups == selected
    tested = np.isfinite(np.asarray(t.logfoldchanges))
    assert tested[:, :-1].all()  # all but the gene no cell expresses
    np.testing.assert_allclose(np.asarray(logreg.logfoldchanges)[tested], np.asarray(t.logfoldchanges)[tested],
                               rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(logreg.pts_rest), np.asarray(t.pts_rest))
    np.testing.assert_array_equal(np.asarray(logreg.pts), np.asarray(t.pts))
    only_selected = tmp_path / "selected.h5ad"
    adata[adata.obs["cluster"].isin(selected)].copy().write_h5ad(only_selected)
    fitted = _markers(only_selected, tmp_path / "fitted.h5ad", method="logreg")
    np.testing.assert_allclose(np.asarray(logreg.statistics), np.asarray(fitted.statistics), rtol=1e-6, atol=1e-9)


def test_unlabelled_cells_are_in_no_comparison(tmp_path):
    adata = _clusters()
    labelled = adata.obs["cluster"].to_numpy() != "c3"
    adata.obs["cluster"] = adata.obs["cluster"].where(labelled)  # c3 unlabelled
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    result = _markers(path, tmp_path / "r.h5ad", **NO_FILTERS)
    want = _scanpy(adata[labelled].copy(), "wilcoxon")
    assert result.groups == ["c0", "c1", "c2"]
    tested = np.isfinite(np.asarray(result.statistics[0]))
    np.testing.assert_allclose(np.asarray(result.statistics[0])[tested], want["c0"]["scores"][tested], rtol=1e-5)


def test_rest_result_is_read_by_the_plots_and_scanpy_format(tmp_path):
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    out = tmp_path / "markers.h5ad"
    cx.wilcoxon_test(path, groupby="cluster", reference="rest", output_path=out, scanpy_format=True, verbose=False)
    result = RankGenesGroupsResult(out)
    table = cx.pl.rank_genes_groups_df(out, group="c1")
    assert {"names", "scores", "pvals_adj"} <= set(table.columns)
    stored = ad.read_h5ad(out)
    assert "pts_rest" in stored.layers and "pts_rest" not in stored.var
    with h5py.File(out, "r") as handle:
        assert handle["uns/rank_genes_groups/params"].attrs["reference"] == "rest"
    np.testing.assert_array_equal(stored.uns["rank_genes_groups"]["full"]["pts_rest"], stored.layers["pts_rest"])
    materialised = cx.pl.materialize_rank_genes_groups(out)
    assert "pts_rest" in materialised.uns["rank_genes_groups"]
    assert result.control_label == "rest"


def test_rest_is_refused_where_it_does_not_apply(tmp_path):
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    with pytest.raises(ValueError, match="'nb_glm' needs a control label"):
        cx.tl.rank_genes_groups(path, groupby="cluster", reference="rest", method="nb_glm", verbose=False)
    with pytest.raises(ValueError, match="neither batch_column"):
        cx.wilcoxon_test(path, groupby="cluster", reference="rest", batch_column="cluster", verbose=False)


@pytest.mark.parametrize("test", [cx.wilcoxon_test, cx.t_test])
def test_rest_with_an_empty_selection_writes_an_empty_result(tmp_path, test):
    adata = _clusters()
    path = tmp_path / "clusters.h5ad"
    adata.write_h5ad(path)
    test(path, groupby="cluster", reference="rest", perturbations=[], output_path=tmp_path / "empty.h5ad",
         verbose=False)
    assert RankGenesGroupsResult(tmp_path / "empty.h5ad").groups == []


@pytest.mark.parametrize("test", [cx.wilcoxon_test, cx.t_test, LOGREG])
def test_rest_with_a_group_named_rest_raises(tmp_path, test):
    adata = _clusters()
    adata.obs["cluster"] = adata.obs["cluster"].replace("c3", "rest")
    path = tmp_path / "named.h5ad"
    adata.write_h5ad(path)
    with pytest.raises(ValueError, match="a group is named 'rest'"):
        test(path, groupby="cluster", reference="rest", output_path=tmp_path / "r.h5ad", verbose=False)


@pytest.mark.parametrize("test", [cx.wilcoxon_test, cx.t_test, LOGREG])
def test_rest_with_one_group_raises(tmp_path, test):
    adata = _clusters()
    adata.obs["cluster"] = "c0"
    path = tmp_path / "one.h5ad"
    adata.write_h5ad(path)
    with pytest.raises(ValueError, match="at least two labelled groups"):
        test(path, groupby="cluster", reference="rest", output_path=tmp_path / "r.h5ad", verbose=False)


def test_a_marker_of_a_large_group_keeps_its_fold_change(tmp_path):
    """The rest's sum is what the group's leaves of the total: both in float64."""
    n = 100_000
    X = np.full((n + 100, 2), 3.3, dtype=np.float32)
    X[:, 1] = np.random.default_rng(0).uniform(0.5, 1.5, n + 100)
    X[n:, 0] = 0
    X[n, 0] = 0.01
    obs = pd.DataFrame({"cluster": np.repeat(["big", "small"], [n, 100])}, index=np.arange(n + 100).astype(str))
    ad.AnnData(sp.csr_matrix(X), obs=obs).write_h5ad(tmp_path / "x.h5ad")
    got = _markers(tmp_path / "x.h5ad", tmp_path / "de.h5ad", method="wilcoxon", **NO_FILTERS)
    means = np.expm1([X[:n].mean(axis=0, dtype=np.float64), X[n:].mean(axis=0, dtype=np.float64)]) + 1e-9
    np.testing.assert_allclose(got["big"].logfoldchanges, np.log2(means[0] / means[1]), rtol=1e-6)
