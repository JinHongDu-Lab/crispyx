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


@pytest.fixture
def embedded(tmp_path):
    """A file with a PCA and UMAP embedding, a gene per colour scale and
    stored colours; its gene names are the integers Scanpy's lookup could
    mistake for positions."""
    rng = np.random.default_rng(0)
    adata = ad.AnnData(
        rng.poisson(2.0, (40, 6)).astype(np.float32),
        obs=pd.DataFrame({"group": pd.Categorical(["a", "b"] * 20)}, index=[f"c{i}" for i in range(40)]),
        var=pd.DataFrame(index=[str(i) for i in range(6)]),
    )
    adata.obsm["X_pca"] = rng.normal(size=(40, 3))
    adata.obsm["X_umap"] = rng.normal(size=(40, 2))
    adata.varm["PCs"] = rng.normal(size=(6, 3))
    adata.uns["pca"] = {"variance": np.array([3.0, 2.0, 1.0]), "variance_ratio": np.array([0.5, 0.3, 0.2])}
    adata.uns["group_colors"] = np.array(["#112233", "#445566"], dtype=object)
    path = tmp_path / "embedded.h5ad"
    adata.write_h5ad(path)
    return path


@pytest.mark.parametrize("name", ["pca", "umap"])
@pytest.mark.parametrize("color", ["3", "group"])
def test_embedding_plots_colour_as_scanpy_does(embedded, name, color):
    """A gene's values and the file's stored colours, not zeros and defaults."""
    def colours(ax):
        ax.figure.canvas.draw()  # a gene's values become colours when drawn
        points = ax.collections[0].get_facecolors()
        plt.close("all")
        return points

    drawn = colours(getattr(cx.pl, name)(embedded, color=color, show=False))
    expected = colours(getattr(sc.pl, name)(ad.read_h5ad(embedded), color=color, show=False))
    assert len(np.unique(drawn, axis=0)) > 1
    np.testing.assert_allclose(drawn, expected)


@pytest.mark.parametrize("call", [
    lambda path: cx.pl.pca(path, color="absent", show=False),
    lambda path: cx.pl.umap(path, color="absent", show=False),
    lambda path: cx.pl.pca_variance_ratio(path, show=False),
    lambda path: cx.pl.pca_loadings(path, show=False),
])
def test_embedding_plots_close_the_file(embedded, call):
    """Whether the plot was drawn or refused, the file can be written next."""
    try:
        call(embedded)
    except (KeyError, ValueError):
        pass
    plt.close("all")
    with h5py.File(embedded, "r+"):
        pass


def test_plots_take_the_result_a_test_reopened(small_dataset, tmp_path):
    """``RankGenesGroupsResult``, as its path does."""
    from crispyx.de.result import RankGenesGroupsResult

    written = t_test(small_dataset, perturbation_column="perturbation", control_label="control",
                     output_path=tmp_path / "t.h5ad")
    result = RankGenesGroupsResult(written.result_path)
    pd.testing.assert_frame_equal(rank_genes_groups_df(result, group="pert1"),
                                  rank_genes_groups_df(written.result_path, group="pert1"))


def test_volcano_and_ma_draw_only_the_group_of_a_table_of_several(small_dataset, tmp_path):
    result = t_test(small_dataset, perturbation_column="perturbation", control_label="control",
                    output_path=tmp_path / "t.h5ad")
    table = rank_genes_groups_df(result.result_path, group=["pert1", "pert2"])

    def n_drawn(ax):
        n = sum(len(c.get_offsets()) for c in ax.collections)
        plt.close("all")
        return n

    assert n_drawn(plot_volcano(de_df=table, group="pert2", show=False)) == 25
    ma = {"de_result": result.result_path, "de_df": table, "show": False}
    assert n_drawn(plot_ma(data=small_dataset, group="pert2", **ma)) == 25
    with pytest.raises(KeyError, match="pert3"):
        plot_volcano(de_df=table, group="pert3", show=False)


def test_ma_plot_of_a_test_that_named_genes_by_a_column(small_dataset, tmp_path):
    adata = ad.read_h5ad(small_dataset)
    adata.var["symbol"] = [f"SYM{i}" for i in range(adata.n_vars)]
    path = tmp_path / "symbols.h5ad"
    adata.write_h5ad(path)
    result = t_test(path, perturbation_column="perturbation", control_label="control", gene_name_column="symbol",
                    output_path=tmp_path / "t.h5ad")
    with pytest.raises(ValueError, match="gene_name_column"):
        plot_ma(data=path, de_result=result.result_path, group="pert1", show=False)
    ax = plot_ma(data=path, de_result=result.result_path, group="pert1", gene_name_column="symbol", show=False)
    assert sum(len(c.get_offsets()) for c in ax.collections) == 25
    plt.close("all")


@pytest.mark.parametrize("name", ["pca", "umap"])
def test_embedding_plots_draw_what_a_backed_object_holds(embedded, name):
    """Its new columns and embeddings, and a view's cells alone, by gene too."""
    held, backed = ad.read_h5ad(embedded), ad.read_h5ad(embedded, backed="r")
    for adata in (held, backed):
        adata.obs["cluster"] = pd.Categorical(["u", "v", "w", "w"] * 10)
        adata.obsm[f"X_{name}"] = np.asarray(adata.obsm[f"X_{name}"]) + 5
    rows = np.arange(40) % 4 != 0
    for color in ("cluster", "3", pd.Index(["group", "2"])):
        for ours, theirs in ((backed, held.copy()), (backed[rows], held[rows].copy()), (held, held.copy())):
            drawn = getattr(cx.pl, name)(ours, color=color, show=False)
            expected = getattr(sc.pl, name)(theirs, color=color, show=False)
            for ax, reference in zip(np.ravel(drawn), np.ravel(expected), strict=True):
                np.testing.assert_allclose(ax.collections[0].get_offsets(), reference.collections[0].get_offsets())
            plt.close("all")
    assert list(held.uns) == list(ad.read_h5ad(embedded).uns)  # the caller's object is left as it was
    backed.file.close()


def test_umap_takes_gene_symbols_as_scanpy_does(embedded, tmp_path):
    """A symbol, a ``var_name`` or an ``obs`` column, though ``raw`` has no such column."""
    adata = ad.read_h5ad(embedded)
    adata.raw = adata.copy()
    adata.var["symbol"] = [f"S{i}" for i in range(6)]
    path = tmp_path / "symbols.h5ad"
    adata.write_h5ad(path)
    for color in ("S3", "3", "group"):
        cx.pl.umap(path, color=color, gene_symbols="symbol", show=False)
        plt.close("all")
    with pytest.raises(KeyError, match="S99"):
        cx.pl.umap(path, color="S99", gene_symbols="symbol", show=False)


@pytest.mark.parametrize("raw", [False, True])
def test_umap_takes_the_first_gene_of_a_repeated_symbol(embedded, tmp_path, raw):
    """Though ``color`` names another gene of that symbol before it, or ``raw`` holds it first."""
    adata = ad.read_h5ad(embedded)
    if raw:
        adata.raw = adata[:, ::-1].copy()
    adata.var["symbol"] = ["S0", "TWICE", "S2", "TWICE", "S4", "S5"]
    path = tmp_path / "symbols.h5ad"
    adata.write_h5ad(path)
    kwargs = {"color": ["3", "TWICE"], "gene_symbols": "symbol", "sort_order": False, "show": False}
    expected = [ax.collections[0].get_array() for ax in sc.pl.umap(adata.copy(), **kwargs)]
    for data in (path, adata):
        for ax, reference in zip(cx.pl.umap(data, **kwargs), expected, strict=True):
            np.testing.assert_allclose(ax.collections[0].get_array(), reference)
        plt.close("all")


def test_ma_plot_leaves_out_a_repeated_symbol(small_dataset, tmp_path):
    adata = ad.read_h5ad(small_dataset)
    adata.var["symbol"] = ["TWICE", "TWICE", *(f"SYM{i}" for i in range(2, adata.n_vars))]
    path = tmp_path / "symbols.h5ad"
    adata.write_h5ad(path)
    result = t_test(path, perturbation_column="perturbation", control_label="control", gene_name_column="symbol",
                    output_path=tmp_path / "t.h5ad")
    with pytest.warns(UserWarning, match="1 gene names are repeated"):
        ax = plot_ma(data=path, de_result=result.result_path, group="pert1", gene_name_column="symbol", show=False)
    assert sum(len(c.get_offsets()) for c in ax.collections) == 23
    plt.close("all")
    adata.var["symbol"] = "SAME"
    adata.write_h5ad(path)
    with pytest.warns(UserWarning, match="are repeated"), pytest.raises(ValueError, match="None of the DE genes"):
        plot_ma(data=path, de_result=result.result_path, group="pert1", gene_name_column="symbol", show=False)


def test_two_genes_of_one_name_are_two_bars():
    table = pd.DataFrame({"names": ["A", "SAME", "SAME"], "scores": [3.0, 2.0, 1.0], "group": "p"})
    ax = plot_top_genes_bar(de_df=table, group="p", show=False)
    assert sorted((bar.get_y() + bar.get_height() / 2, bar.get_width()) for bar in ax.patches) == [(0, 1), (1, 2), (2, 3)]
    assert [label.get_text() for label in ax.get_yticklabels()] == ["SAME", "SAME", "A"]
    plt.close("all")


def test_volcano_of_a_table_filtered_to_nothing_is_empty(small_dataset, tmp_path):
    result = t_test(small_dataset, perturbation_column="perturbation", control_label="control",
                    output_path=tmp_path / "t.h5ad")
    table = rank_genes_groups_df(result.result_path, group="pert1")
    ax = plot_volcano(de_df=table[table["pvals_adj"] < 0], group="pert1", show=False)
    assert sum(len(c.get_offsets()) for c in ax.collections) == 0
    plt.close("all")


@pytest.mark.parametrize("held", ["backed", "in memory"])
def test_embedding_plots_colour_by_a_gene_beside_repeated_names(embedded, monkeypatch, held):
    """And a backed object's gene is read in chunks, not with all of X."""
    adata = ad.read_h5ad(embedded)
    adata.X = sp.csr_matrix(adata.X)
    adata.var_names = ["twice", "twice", "2", "3", "4", "5"]
    adata.write_h5ad(embedded)
    if held == "backed":
        adata = ad.read_h5ad(embedded, backed="r")
        real = type(adata.X).__getitem__

        def rows_only(self, index):
            assert not isinstance(index, tuple), "anndata reads all of a CSR matrix to select columns"
            return real(self, index)

        monkeypatch.setattr(type(adata.X), "__getitem__", rows_only)
    points = cx.pl.umap(adata, color="3", sort_order=False, show=False).collections[0]
    monkeypatch.undo()
    np.testing.assert_array_equal(np.asarray(points.get_array()), ad.read_h5ad(embedded).X.toarray()[:, 3])
    plt.close("all")
