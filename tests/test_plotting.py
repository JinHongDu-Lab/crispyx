from __future__ import annotations

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import crispyx as cx  # noqa: E402
from crispyx.de.t_test import t_test
from crispyx.plotting import (
    materialize_rank_genes_groups,
    plot_ma,
    plot_qc_perturbation_counts,
    plot_qc_summary,
    plot_top_genes_bar,
    plot_volcano,
    rank_genes_groups_df,
)
from crispyx.preprocessing.qc import quality_control_summary


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("plotting")
    rng = np.random.default_rng(0)
    n_cells = 30
    n_genes = 25
    X = rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32)
    obs = pd.DataFrame(
        {
            "perturbation": np.repeat(["control", "pert1", "pert2"], n_cells // 3),
        }
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)])
    adata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=var)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    data_path = tmp_path / "toy.h5ad"
    adata.write(data_path)
    return data_path


def test_materialize_rank_genes_groups(small_dataset, tmp_path):
    result = t_test(
        small_dataset,
        perturbation_column="perturbation",
        control_label="control",
        cell_chunk_size=10,
        n_jobs=1,
        output_path=tmp_path / "toy.h5ad",
    )
    adata_plot = materialize_rank_genes_groups(result.result_path, n_genes=10)
    rgg = adata_plot.uns["rank_genes_groups"]
    assert "names" in rgg
    assert rgg["names"].shape[0] == 10
    assert set(rgg["names"].dtype.names or []) == {"pert1", "pert2"}


def test_de_plotting_functions(small_dataset, tmp_path):
    pytest.importorskip("matplotlib")
    result = t_test(
        small_dataset,
        perturbation_column="perturbation",
        control_label="control",
        cell_chunk_size=10,
        n_jobs=1,
        output_path=tmp_path / "toy.h5ad",
    )
    df = rank_genes_groups_df(result.result_path, group="pert1", n_genes=50)
    assert len(df) == 25 and set(df["group"]) == {"pert1"}
    ax = plot_volcano(de_df=df, group="pert1", show=False)
    assert ax.collections[0].get_offsets().shape == (25, 2)  # one point per gene
    assert ax.get_title() == "Volcano: pert1"
    ax = plot_top_genes_bar(de_df=df, group="pert1", topn=10, show=False)
    assert len(ax.patches) == 10
    # the table's ranking by magnitude, down-regulated genes included
    assert [bar.get_width() for bar in ax.patches][::-1] == list(df["scores"][:10])
    both = rank_genes_groups_df(result.result_path, group=["pert1", "pert2"], n_genes=50)
    ax = plot_top_genes_bar(de_df=both, group="pert2", topn=10, show=False)
    pert2 = both[both["group"] == "pert2"]
    assert [bar.get_width() for bar in ax.patches][::-1] == list(pert2["scores"][:10])
    with pytest.raises(KeyError, match="pertX"):
        plot_top_genes_bar(de_df=both, group="pertX", show=False)
    ax = plot_ma(
        data=small_dataset,
        de_result=result.result_path,
        group="pert1",
        reference="control",
        perturbation_column="perturbation",
        mean_mode="raw",
        n_genes=50,
        show=False,
    )
    assert ax.collections[0].get_offsets().shape == (25, 2)


def test_ma_plot_against_the_rest_compares_with_every_other_labelled_cell(tmp_path):
    """A result tested against the rest records "rest" as its reference: the
    MA plot's reference is then every labelled cell outside the group, as
    the test's was, not a group named "rest"."""
    rng = np.random.default_rng(1)
    labels = pd.Categorical(np.repeat(["control", "pert1", "pert2"], 10), categories=["control", "pert1", "pert2"])
    labels[[0, 1]] = np.nan  # two cells in no group, and so in no rest
    X = np.log1p(rng.poisson(2.0, size=(30, 12))).astype(np.float32)  # t_test refuses counts
    path = tmp_path / "rest.h5ad"
    ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(30)]),
               var=pd.DataFrame(index=[f"gene_{j}" for j in range(12)])).write(path)
    result = t_test(path, perturbation_column="perturbation", control_label="rest", n_jobs=1,
                    output_path=tmp_path / "markers.h5ad")
    ax = plot_ma(data=path, de_result=result.result_path, group="pert1", show=False)
    assert ax.get_title() == "MA plot: pert1 vs rest"
    group = np.arange(30) // 10 == 1
    rest = ~group & (np.arange(30) >= 2)
    expected = np.log1p((X[group].mean(axis=0) + X[rest].mean(axis=0)) / 2)  # mean_mode="raw"
    plotted = np.concatenate([points.get_offsets()[:, 0] for points in ax.collections])
    np.testing.assert_allclose(np.sort(plotted), np.sort(expected), rtol=1e-6)


def test_rank_genes_groups_df_gives_float32_statistics_as_float64(small_dataset, tmp_path):
    """A result stores its z-scores as float32; the table gives them as float64,
    so a rounded table holds (and prints) the rounded values."""
    result = t_test(
        small_dataset,
        perturbation_column="perturbation",
        control_label="control",
        n_jobs=1,
        output_path=tmp_path / "toy.h5ad",
    )
    with h5py.File(result.result_path, "r") as handle:
        assert handle["layers/z_score"].dtype == np.float32
    df = rank_genes_groups_df(result.result_path, group="pert1")
    assert (df.drop(columns=["names", "group"]).dtypes == np.float64).all()
    assert df["scores"].round(3).tolist() == np.round(df["scores"].to_numpy(np.float64), 3).tolist()


def test_qc_plotting_functions(small_dataset, tmp_path):
    pytest.importorskip("matplotlib")
    qc = quality_control_summary(
        small_dataset,
        perturbation_column="perturbation",
        control_label="control",
        min_genes=1,
        min_cells_per_perturbation=2,
        min_cells_per_gene=1,
        output_path=tmp_path / "toy.h5ad",
    )
    ax = plot_qc_perturbation_counts(
        data=small_dataset,
        perturbation_column="perturbation",
        cell_mask=qc.cell_mask,
        show=False,
    )
    # One bar per perturbation, each with its 10 kept cells.
    assert [bar.get_height() for bar in ax.patches] == [10, 10, 10]
    axes = plot_qc_summary(qc, min_genes=1, min_cells_per_gene=1, show=False)
    assert len(axes) == 2 and all(a.has_data() for a in axes)


# ============================================================================
# Feature 5: plot_overlap_heatmap
# ============================================================================

from crispyx.de.overlap import compute_overlap
from crispyx.plotting import plot_overlap_heatmap


def _overlap():
    return compute_overlap({"A": {"x", "y", "z"}, "B": {"y", "z", "w"}, "C": {"z"}})


@pytest.mark.parametrize(
    "metric, annot, title, cells",
    [
        ("jaccard", True, "Jaccard similarity", ["1.00", "0.50", "0.33"]),
        ("count", True, "Overlap counts", ["3", "2", "1"]),
        ("jaccard", False, "Jaccard similarity", []),
    ],
    ids=["jaccard", "count", "no-annotations"],
)
def test_plot_overlap_heatmap(metric, annot, title, cells):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    ax = plot_overlap_heatmap(_overlap(), metric=metric, annot=annot)
    assert ax.get_title() == title
    assert [t.get_text() for t in ax.get_yticklabels()] == ["A", "B", "C"]
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == (9 if annot else 0)
    # Row A: A-A, A-B, A-C.
    assert texts[:3] == cells
    plt.close("all")


def test_plot_overlap_heatmap_uses_the_given_axes_and_title():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    _, provided = plt.subplots()
    assert plot_overlap_heatmap(_overlap(), ax=provided, title="My Title") is provided
    assert provided.get_title() == "My Title"
    plt.close("all")


def _cohort(tmp_path, fmt: str = "csr"):
    rng = np.random.default_rng(0)
    n, g = 300, 40
    X = np.log1p(rng.poisson(rng.gamma(0.5, 1.0, g), (n, g)) * rng.uniform(0.5, 1.5, (n, 1)))
    obs = pd.DataFrame({"cluster": pd.Categorical(rng.choice(["a", "b", "c"], n)),
                        "pct_counts_mt": rng.uniform(0, 20, n)}, index=[f"c{i}" for i in range(n)])
    var = pd.DataFrame({"symbol": [f"S{j}" for j in range(g)]}, index=[f"g{j}" for j in range(g)])
    adata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=var)
    stored = adata.copy()
    if fmt != "csr":
        stored.X = X if fmt == "dense" else sp.csc_matrix(X)
    path = tmp_path / f"cohort_{fmt}.h5ad"
    stored.write_h5ad(path)
    return path, adata


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_plot_data_holds_only_the_listed_genes(tmp_path, fmt):
    from crispyx.plotting import _plot_adata

    path, adata = _cohort(tmp_path, fmt)
    kw = dict(use_raw=None, layer=None, dendrogram=None, name="pl.test")
    got = _plot_adata(path, ["g7", "g2", "g7", "g30"], ["cluster"], gene_symbols=None, **kw)
    assert got.var_names.tolist() == ["g7", "g2", "g30"] and got.obs.columns.tolist() == ["cluster"]
    np.testing.assert_allclose(got.X.toarray(), adata[:, ["g7", "g2", "g30"]].X.toarray())
    by_symbol = _plot_adata(path, ["S30"], [], gene_symbols="symbol", **kw)
    np.testing.assert_allclose(by_symbol.X.toarray(), adata[:, ["g30"]].X.toarray())
    with pytest.raises(KeyError, match="not in var_names: nope"):
        _plot_adata(path, ["g1", "nope"], [], gene_symbols=None, **kw)
    # A file with no cells gives no rows, not an error from stacking none.
    empty = tmp_path / f"empty_{fmt}.h5ad"
    adata[:0].copy().write_h5ad(empty) if fmt == "csr" else ad.AnnData(
        np.zeros((0, adata.n_vars), np.float32) if fmt == "dense" else sp.csc_matrix((0, adata.n_vars)),
        obs=adata.obs.iloc[:0], var=adata.var).write_h5ad(empty)
    assert _plot_adata(empty, ["g7", "g2"], ["cluster"], gene_symbols=None, **kw).shape == (0, 2)


def test_dotplot_matches_scanpy(tmp_path):
    path, adata = _cohort(tmp_path, "csc")
    genes = {"first": ["g1", "g5"], "second": ["g9"]}
    expected = sc.pl.dotplot(adata, genes, "cluster", standard_scale="var", return_fig=True, show=False)
    got = cx.pl.dotplot(path, genes, "cluster", standard_scale="var", return_fig=True, show=False)
    pd.testing.assert_frame_equal(got.dot_size_df, expected.dot_size_df)
    pd.testing.assert_frame_equal(got.dot_color_df, expected.dot_color_df)
    by_symbol = cx.pl.dotplot(path, ["S1"], "cluster", gene_symbols="symbol", return_fig=True, show=False)
    assert by_symbol.dot_size_df.columns.tolist() == ["S1"]
    plt.close("all")


def test_violin_reads_genes_and_obs_columns(tmp_path):
    path, adata = _cohort(tmp_path)
    axes = cx.pl.violin(path, ["g3", "pct_counts_mt"], "cluster", show=False, stripplot=False)
    assert axes is not None
    with pytest.raises(KeyError, match="not in var_names: nope"):
        cx.pl.violin(path, ["nope"], show=False)
    plt.close("all")


def _processed(tmp_path):
    """A file as Scanpy leaves it: log-normalised values in raw, scaled X,
    the clusters' colours and a stored dendrogram and PCA."""
    path, adata = _cohort(tmp_path)
    adata.raw = adata
    sc.pp.scale(adata)
    adata.uns["cluster_colors"] = ["#111111", "#222222", "#333333"]
    sc.pp.pca(adata, n_comps=5)
    adata.write_h5ad(path)
    return path, adata


def test_plots_read_raw_and_the_files_colours_as_scanpy(tmp_path):
    """use_raw=None plots raw when the file has one, as Scanpy does; the
    groups' colours and a dendrogram from X_pca come from the file."""
    path, adata = _processed(tmp_path)
    for use_raw in (None, False):
        expected = sc.pl.dotplot(adata, ["g1", "g5"], "cluster", use_raw=use_raw, return_fig=True, show=False)
        got = cx.pl.dotplot(path, ["g1", "g5"], "cluster", use_raw=use_raw, return_fig=True, show=False)
        pd.testing.assert_frame_equal(got.dot_color_df, expected.dot_color_df)
    expected = sc.pl.dotplot(adata.copy(), ["g1", "g5"], "cluster", dendrogram=True, return_fig=True, show=False)
    got = cx.pl.dotplot(path, ["g1", "g5"], "cluster", dendrogram=True, return_fig=True, show=False)
    assert got.categories_order == expected.categories_order
    with pytest.raises(ValueError, match="use_raw=True or layer, not both"):
        cx.pl.dotplot(path, ["g1"], "cluster", use_raw=True, layer="x", show=False)
    axes = cx.pl.violin(path, ["g3"], "cluster", show=False, stripplot=False)
    colours = [matplotlib.colors.to_hex(c.get_facecolor()[0]) for c in axes.collections[:3]]
    assert colours == adata.uns["cluster_colors"]
    plt.close("all")


def test_dendrogram_from_the_files_pca_above_50_genes(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n, g = 300, 80
    X = np.log1p(rng.poisson(rng.gamma(0.5, 1.0, g), (n, g)) * rng.uniform(0.5, 1.5, (n, 1)))
    obs = pd.DataFrame({"cluster": pd.Categorical(rng.choice(list("abcde"), n))}, index=[f"c{i}" for i in range(n)])
    adata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))
    path = tmp_path / "wide.h5ad"
    adata.write_h5ad(path)
    with pytest.raises(ValueError, match=r"dendrogram=True needs the file's obsm\['X_pca'\]"):
        cx.pl.dotplot(path, ["g1"], "cluster", dendrogram=True, show=False)
    sc.pp.pca(adata, n_comps=10)
    adata.write_h5ad(path)
    expected = sc.pl.dotplot(adata.copy(), ["g1", "g2"], "cluster", dendrogram=True, return_fig=True, show=False)
    got = cx.pl.dotplot(path, ["g1", "g2"], "cluster", dendrogram=True, return_fig=True, show=False)
    assert got.categories_order == expected.categories_order
    plt.close("all")
    # With a stored dendrogram, X_pca is not read.
    from crispyx import plotting
    from crispyx.plotting import _plot_adata

    sc.tl.dendrogram(adata, "cluster")
    adata.write_h5ad(path)
    real = plotting.read_elem
    read = []
    monkeypatch.setattr(plotting, "read_elem", lambda node: read.append(node.name) or real(node))
    _plot_adata(path, ["g1"], ["cluster"], gene_symbols=None, use_raw=None, layer=None, dendrogram=["cluster"],
                name="pl.test")
    assert "/obsm/X_pca" not in read
