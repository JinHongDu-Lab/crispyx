"""cx.tl.rank_genes_groups and the plotting readers on every DE method's file."""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.de.methods as cxm_de_methods
import crispyx.de.nb_glm as cxm_de_nb_glm
import crispyx.de.t_test as cxm_de_t_test
import crispyx.de.wilcoxon as cxm_de_wilcoxon


@pytest.fixture(autouse=True)
def _no_garbage_collection(monkeypatch):
    """The Wilcoxon test collects garbage after each gene chunk, which is
    most of a run's time at this size and changes no value
    (``test_release_freed_memory.py`` covers the call itself)."""
    monkeypatch.setattr(cxm_de_wilcoxon, "release_freed_memory", lambda: None)


@pytest.fixture(scope="module")
def screen(tmp_path_factory):
    root = tmp_path_factory.mktemp("rgg")
    rng = np.random.default_rng(1)
    n_genes = 60
    labels = np.array(["control"] * 150 + ["A"] * 60 + ["B"] * 60)
    mu = rng.gamma(0.8, 2.0, n_genes)
    effect = np.ones((3, n_genes))
    effect[1:, :10] = rng.lognormal(0, 1.0, (2, 10))
    group = np.array([{"control": 0, "A": 1, "B": 2}[x] for x in labels])
    counts = rng.negative_binomial(2, 2 / (2 + mu[None] * effect[group])).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(labels.size)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write(root / "counts.h5ad")
    norm = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4).astype(np.float32)
    ad.AnnData(sp.csr_matrix(norm), obs=obs, var=var).write(root / "norm.h5ad")
    return root


METHODS = {
    "t-test": (cxm_de_t_test.t_test, "norm.h5ad"),
    "wilcoxon": (cxm_de_wilcoxon.wilcoxon_test, "norm.h5ad"),
    "nb_glm": (cxm_de_nb_glm.nb_glm_test, "counts.h5ad"),
}


@pytest.mark.parametrize("method", list(METHODS))
def test_rank_genes_groups_and_readers_report_the_stored_values(screen, tmp_path, method):
    """With and without Scanpy's structure in the file. The wrapper's result
    does not depend on scanpy_format, so it runs once and is held to both."""
    fn, source = METHODS[method]
    common = dict(perturbation_column="perturbation", control_label="control", verbose=False)
    direct = {
        scanpy_format: fn(screen / source, output_path=tmp_path / f"direct_{scanpy_format}.h5ad",
                          scanpy_format=scanpy_format, **common)
        for scanpy_format in (False, True)
    }
    wrapped = cx.tl.rank_genes_groups(
        screen / source, method=method, output_path=tmp_path / "wrapped.h5ad", **common,
    )
    # The wrapper returns the method's own result file.
    wrapped_mem = wrapped.to_memory()
    assert wrapped_mem.uns["method"] == ("t_test" if method == "t-test" else method)
    # X holds the method's own effect size.
    x_field = {"t-test": "mean_difference", "wilcoxon": "auc", "nb_glm": "logfoldchanges"}[method]
    for result in direct.values():
        np.testing.assert_array_equal(wrapped_mem.X, getattr(result, x_field))
        np.testing.assert_array_equal(wrapped_mem.var["pts_rest"].to_numpy(), result.pts_rest[0])
    wrapped.close()

    for path, expected in (
        (direct[False].result_path, [direct[False]]),
        (direct[True].result_path, [direct[True]]),
        (wrapped.path, list(direct.values())),
    ):
        for group in ("A", "B"):
            df = cx.pl.rank_genes_groups_df(path, group=group)
            assert (df["pts_rest"] > 0).any()
            for result in expected:
                row = list(result.groups).index(group)
                genes = list(result.genes)
                idx = np.array([genes.index(name) for name in df["names"]])
                np.testing.assert_array_equal(df["pvals"].to_numpy(), result.pvalues[row, idx])
                np.testing.assert_array_equal(df["logfoldchanges"].to_numpy(), result.logfoldchanges[row, idx])
                np.testing.assert_array_equal(df["pts"].to_numpy(), result.pts[row, idx])
                np.testing.assert_array_equal(df["pts_rest"].to_numpy(), result.pts_rest[row, idx])

        mat = cx.pl.materialize_rank_genes_groups(path, n_genes=5)
        rgg = mat.uns["rank_genes_groups"]
        assert {"names", "scores", "logfoldchanges", "pvals", "pts", "pts_rest"} <= set(rgg)
        assert set(rgg["pts_rest"].dtype.names) == {"A", "B"}

    with h5py.File(direct[True].result_path, "r") as f:
        full = f["uns/rank_genes_groups/full"]
        np.testing.assert_array_equal(full["pts_rest"][()], np.asarray(direct[True].pts_rest))
        np.testing.assert_array_equal(full["logfoldchanges"][()], direct[True].logfoldchanges)


def test_an_nb_offset_result_materialises_its_log_fold_changes(screen, tmp_path):
    """nb_offset_test stores the log fold change as X like nb_glm_test
    (de.methods.METHODS); the Scanpy readers took only nb_glm's X."""
    direct = cx.tl.nb_offset_test(
        screen / "counts.h5ad", perturbation_column="perturbation", control_label="control",
        output_path=tmp_path / "offset.h5ad", verbose=False, min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0,
        min_mean_pert=0, min_total_count=0,
    )
    row = list(direct.groups).index("A")
    df = cx.pl.rank_genes_groups_df(direct.result_path, group="A")
    genes = list(direct.genes)
    idx = np.array([genes.index(name) for name in df["names"]])
    np.testing.assert_array_equal(df["logfoldchanges"].to_numpy(), direct.logfoldchanges[row, idx])
    rgg = cx.pl.materialize_rank_genes_groups(direct.result_path, n_genes=5).uns["rank_genes_groups"]
    assert "logfoldchanges" in rgg


@pytest.mark.parametrize("method", list(METHODS))
def test_rank_genes_groups_writes_where_output_path_says(screen, tmp_path, method):
    """The wrapper takes ``output_path`` as the functions behind it do."""
    target = tmp_path / "results" / f"{method}.h5ad"
    target.parent.mkdir()
    result = cx.tl.rank_genes_groups(
        screen / METHODS[method][1], method=method, output_path=target,
        perturbation_column="perturbation", control_label="control", verbose=False,
    )
    assert target.is_file() and str(result.path) == str(target)
    result.close()


SOURCES = {"wilcoxon": "norm.h5ad", "t_test": "norm.h5ad", "logreg": "norm.h5ad", "nb_glm": "counts.h5ad",
           "nb_offset": "counts.h5ad"}


@pytest.mark.parametrize("name", list(cxm_de_methods.METHODS))
def test_each_test_stores_the_name_it_is_listed_under(screen, tmp_path, name):
    """The result reader finds a file's fields by the name the file stores,
    so a test listed under another name would write files nothing reads."""
    entry = cxm_de_methods.METHODS[name]
    result = entry.function(screen / SOURCES[name], perturbation_column="perturbation", control_label="control",
                            output_path=tmp_path / "result.h5ad", verbose=False)
    assert result.method == name
    assert np.asarray(result.statistics).shape == (2, 60)


def test_rank_genes_groups_passes_every_option_of_the_method_through(screen, tmp_path):
    """Options the wrapper does not name go to the method's function as
    they are: here nb_glm_test's cell filters and Scanpy's structure."""
    common = dict(method="nb_glm", perturbation_column="perturbation", control_label="control", verbose=False)
    loose = cx.tl.rank_genes_groups(screen / "counts.h5ad", output_path=tmp_path / "loose.h5ad", **common)
    strict = cx.tl.rank_genes_groups(
        screen / "counts.h5ad", output_path=tmp_path / "strict.h5ad", min_cells_ctrl=1000, scanpy_format=True,
        **common,
    )
    assert np.isfinite(np.asarray(loose.layers["pvalue"])).any()
    assert np.isnan(np.asarray(strict.layers["pvalue"])).all()  # 150 control cells, fewer than asked for
    assert "rank_genes_groups" in strict.uns and "rank_genes_groups" not in loose.uns
    with pytest.raises(TypeError, match="nb_glm_test takes no batch_column"):
        cx.tl.rank_genes_groups(screen / "counts.h5ad", output_path=tmp_path / "x.h5ad", batch_column="b", **common)


@pytest.mark.parametrize("method", ["stats", "full"])
def test_shrinking_a_scanpy_format_result_shrinks_scanpys_copy(screen, tmp_path, method):
    cxm_de_nb_glm.nb_glm_test(screen / "counts.h5ad", perturbation_column="perturbation", control_label="control",
                              scanpy_format=True, output_path=tmp_path / "nb.h5ad", verbose=False)
    shrunk = cx.tl.shrink_lfc(tmp_path / "nb.h5ad", method=method, output_path=tmp_path / "shrunk.h5ad", verbose=False)
    for group in ("A", "B"):
        table = cx.pl.rank_genes_groups_df(tmp_path / "shrunk.h5ad", group).set_index("names")
        np.testing.assert_array_equal(table.loc[list(shrunk[group].genes), "logfoldchanges"], shrunk[group].logfoldchanges)


def test_scanpy_format_takes_a_name_outside_ascii(screen, tmp_path):
    adata = ad.read_h5ad(screen / "norm.h5ad")
    adata.obs["perturbation"] = adata.obs["perturbation"].astype(str).replace({"A": "TGFβ"})
    adata.write_h5ad(tmp_path / "norm.h5ad")
    result = cxm_de_t_test.t_test(tmp_path / "norm.h5ad", perturbation_column="perturbation", control_label="control",
                                  scanpy_format=True, output_path=tmp_path / "de.h5ad", verbose=False)
    table = cx.pl.rank_genes_groups_df(tmp_path / "de.h5ad", "TGFβ").set_index("names")
    np.testing.assert_array_equal(table.loc[list(result["TGFβ"].genes), "logfoldchanges"], result["TGFβ"].logfoldchanges)
    names = cx.pl.materialize_rank_genes_groups(tmp_path / "de.h5ad", n_genes=5).uns["rank_genes_groups"]["names"]
    assert set(names.dtype.names) == {"TGFβ", "B"}


def test_rankings_of_other_genes_than_the_files_raise(screen, tmp_path):
    """Subsetting a result's genes leaves uns as it was: its columns would be read under other genes' names."""
    cxm_de_t_test.t_test(screen / "norm.h5ad", perturbation_column="perturbation", control_label="control",
                         scanpy_format=True, output_path=tmp_path / "de.h5ad", verbose=False)
    ad.read_h5ad(tmp_path / "de.h5ad")[:, 5:].copy().write_h5ad(tmp_path / "part.h5ad")
    for read in (lambda: cx.pl.rank_genes_groups_df(tmp_path / "part.h5ad", "A", n_genes=3),
                 lambda: cx.pl.materialize_rank_genes_groups(tmp_path / "part.h5ad", n_genes=3)):
        with pytest.raises(ValueError, match="genes were subset after the test"):
            read()
