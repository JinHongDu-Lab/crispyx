"""DESeq2 on one perturbation against the controls: against a control summary
(glm.fit_two_group_deseq2), and with covariates on the cells (glm.fit_glm_deseq2)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from packaging.version import Version

import crispyx.de.nb_glm as cxm_de_nb_glm
from crispyx.de.glm import build_design_matrix, fit_glm_deseq2, fit_two_group_deseq2, summarize_controls

pydeseq2 = pytest.importorskip("pydeseq2")

# The fitted mean is held at ``min_mu`` in the Wald weights, and in the IRLS
# means the gene-wise dispersions are fitted at (designs with covariates), by
# R DESeq2, by crispyx (NBGLMBatchFitter._wald_weights) and by PyDESeq2 from
# 0.7. Before 0.7 PyDESeq2 took the fitted mean itself for both; it is what
# CI's Python 3.10 and 3.11 jobs install (0.6 and later need Python 3.12).
_PYDESEQ2_UNFLOORED = Version(pydeseq2.__version__) < Version("0.7")


def _screen(seed=0, n_ctrl=400, n_pert=150, n_genes=300, batch_sd=0.0):
    """Controls and one perturbation; 0.3 to 30 counts per cell, dispersions
    scattered around a DESeq2-shaped trend, 30 genes moved. Each cell is in
    one of three batches, with gene effects of SD ``batch_sd`` (log scale)."""
    rng = np.random.default_rng(seed)
    labels = np.array(["ctrl"] * n_ctrl + ["KO1"] * n_pert)
    mu = rng.lognormal(np.log(3), 1.2, n_genes)
    alpha = (0.05 + 0.6 / mu) * rng.lognormal(0, 0.5, n_genes)
    lfc = np.zeros(n_genes)
    lfc[rng.choice(n_genes, 30, replace=False)] = rng.normal(0, 1, 30)
    sf = rng.lognormal(0, 0.3, labels.size)
    batch = rng.integers(0, 3, labels.size)
    mean = mu[None, :] * sf[:, None] * np.exp(rng.normal(0, batch_sd, (3, n_genes)))[batch]
    mean[labels == "KO1"] *= np.exp(lfc)
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean)).astype(np.float64)
    if batch_sd:
        return counts, labels, sf, np.array([f"b{b}" for b in batch])
    return counts, labels, sf


def _one_process():
    """PyDESeq2's inference on this process: these fits take less time than
    starting its default one worker process per core."""
    from pydeseq2.default_inference import DefaultInference

    return DefaultInference(n_cpus=1)


def _pydeseq2(counts, labels, sf, batch=None):
    """PyDESeq2's steps on control + KO1 with the given size factors (no
    Cook's refit or filtering, which crispyx does not do), on ``~ condition``
    or, given batches, ``~ batch + condition``."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    df = pd.DataFrame(counts.astype(int), columns=[f"g{i}" for i in range(counts.shape[1])])
    meta = pd.DataFrame({"condition": labels}, index=df.index)
    if batch is not None:
        meta["batch"] = batch
    dds = DeseqDataSet(counts=df, metadata=meta, design="~condition" if batch is None else "~batch + condition",
                       refit_cooks=False, quiet=True, inference=_one_process())
    dds.obs["size_factors"] = sf
    dds.layers["normed_counts"] = dds.X / sf[:, None]
    dds.var["_normed_means"] = dds.layers["normed_counts"].mean(0)
    for step in ("fit_genewise_dispersions", "fit_dispersion_trend", "fit_dispersion_prior",
                 "fit_MAP_dispersions", "fit_LFC", "calculate_cooks"):
        getattr(dds, step)()
    stats = DeseqStats(dds, contrast=["condition", "KO1", "ctrl"], cooks_filter=False,
                       independent_filter=False, quiet=True, inference=_one_process())
    stats.summary()
    return dds, stats.results_df


def _floor_free(dds, sf, min_mu=0.5):
    """The genes whose dispersions and statistics are compared with
    PyDESeq2's: all of them from PyDESeq2 0.7, and before 0.7 those whose
    fitted mean is below the floor in no cell (most of them), since only
    there do the two treat the floor alike."""
    if not _PYDESEQ2_UNFLOORED:
        return np.ones(dds.n_vars, dtype=bool)
    mu = sf[:, None] * np.exp(dds.obsm["design_matrix"].to_numpy() @ dds.varm["LFC"].to_numpy().T)
    free = mu.min(axis=0) >= min_mu
    assert free.mean() > 0.5
    return free


def _z_tolerances(covariates):
    """Bounds on the median and the largest difference in z over the compared
    genes. With covariates and PyDESeq2 before 0.7 they are twice as wide:
    the floored genes' gene-wise dispersions differ, which moves the trend
    and the prior every gene is shrunk with."""
    return (2e-3, 0.1) if covariates and _PYDESEQ2_UNFLOORED else (1e-3, 0.05)


def _fit(counts, labels, sf, bin_width=0.02, blocks=1):
    ctrl = labels == "ctrl"
    rows = np.array_split(np.arange(ctrl.sum()), blocks)
    summary = summarize_controls(
        [(r, sp.csr_matrix(counts[ctrl][r])) for r in rows], sf[ctrl], counts.shape[1], bin_width=bin_width
    )
    return summary, fit_two_group_deseq2(summary, counts[~ctrl], sf[~ctrl], bin_width=bin_width)


@pytest.fixture(scope="module")
def screen_and_reference():
    counts, labels, sf = _screen()
    return counts, labels, sf, _pydeseq2(counts, labels, sf)


def test_matches_pydeseq2_given_the_same_size_factors(screen_and_reference, pydeseq2_helper):
    """Every step agrees with PyDESeq2 run on the same cells and size
    factors. Where PyDESeq2's gene-wise optimiser stops at min_disp, its own
    loss is higher there than at our estimate (low-count genes whose
    moments start is clipped to the bound)."""
    fit_lin_mu, nb_nll = pydeseq2_helper("fit_lin_mu"), pydeseq2_helper("nb_nll")

    counts, labels, sf, (dds, ref) = screen_and_reference
    _, res = _fit(counts, labels, sf)
    theirs = dds.var["genewise_dispersions"].to_numpy()
    at_bound = theirs <= 1e-8 * 1.0001
    assert at_bound.sum() < 0.1 * at_bound.size
    np.testing.assert_allclose(res.genewise_dispersion[~at_bound], theirs[~at_bound], rtol=1e-3)
    X = np.column_stack([np.ones(labels.size), (labels == "KO1").astype(float)])
    for g in np.flatnonzero(at_bound):
        y = counts[:, g]
        mu = fit_lin_mu(y, sf, X, 0.5)

        def loss(a, y=y, mu=mu):
            w = mu / (1 + mu * a)
            return nb_nll(y, mu, a) + 0.5 * np.linalg.slogdet((X.T * w) @ X)[1]

        assert loss(res.genewise_dispersion[g]) <= loss(theirs[g])

    np.testing.assert_allclose(res.map_dispersion, dds.var["MAP_dispersions"], rtol=2e-2)
    np.testing.assert_allclose(res.lfc, ref["log2FoldChange"] * np.log(2), atol=1e-3)
    dz = np.abs(res.statistic - ref["stat"].to_numpy())[_floor_free(dds, sf)]
    assert np.median(dz) < 1e-3 and dz.max() < 0.05
    assert res.converged.all()


def _bound_losses_are_lower(res, dds, counts, design, sf, nb_nll):
    """Where PyDESeq2's gene-wise optimiser stops at min_disp, our estimate has
    the lower Cox-Reid loss at PyDESeq2's own means. "At" is within 1%: its
    L-BFGS-B can stop just short of the bound (1.0014e-8 with numpy 1.26 and
    SciPy 1.16)."""

    theirs = dds.var["genewise_dispersions"].to_numpy()
    at_bound = theirs <= 1e-8 * 1.01
    assert at_bound.sum() < 0.1 * at_bound.size
    for g in np.flatnonzero(at_bound):
        y, mu = counts[:, g], dds.layers["_mu_hat"][:, g]

        def loss(a, y=y, mu=mu):
            w = mu / (1 + mu * a)
            return nb_nll(y, mu, a) + 0.5 * np.linalg.slogdet((design.T * w) @ design)[1]

        assert loss(res.genewise_dispersion[g]) <= loss(theirs[g])
    return at_bound


def test_glm_with_a_covariate_matches_pydeseq2_given_the_same_size_factors(pydeseq2_helper):
    """fit_glm_deseq2 on ~ batch + condition agrees with PyDESeq2 step by step:
    gene-wise dispersions to 1e-3 (where PyDESeq2's optimiser does not stop at
    min_disp), the trend fitted to the same gene-wise values, and the Wald
    statistics. The MAP and final dispersions differ by the trend those
    min_disp genes move (about 5 % here), which moves z by at most 0.05."""
    from crispyx.de.glm import fit_dispersion_trend

    counts, labels, sf, batch = _screen(seed=2, batch_sd=0.3)
    dds, ref = _pydeseq2(counts, labels, sf, batch)
    design, columns = build_design_matrix(
        pd.DataFrame({"batch": batch}), covariate_columns=["batch"],
        perturbation_indicator=(labels == "KO1").astype(float), intercept=True,
    )
    res = fit_glm_deseq2(design, counts, sf, columns.index("perturbation"))
    at_bound = _bound_losses_are_lower(res, dds, counts, design, sf, pydeseq2_helper("nb_nll"))
    theirs = dds.var["genewise_dispersions"].to_numpy()
    free = _floor_free(dds, sf)
    np.testing.assert_allclose(res.genewise_dispersion[~at_bound & free], theirs[~at_bound & free], rtol=1e-3)
    np.testing.assert_allclose(
        fit_dispersion_trend(dds.var["_normed_means"].to_numpy(), theirs), dds.var["fitted_dispersions"], rtol=1e-4,
    )
    np.testing.assert_allclose(res.map_dispersion[free], dds.var["MAP_dispersions"][free], rtol=0.1)
    np.testing.assert_allclose(res.lfc[free], (ref["log2FoldChange"] * np.log(2))[free], atol=1e-3)
    dz = np.abs(res.statistic - ref["stat"].to_numpy())[free]
    assert np.median(dz) < 1e-3 and dz.max() < 0.05
    assert res.converged.all()
    assert res.coef.shape == (counts.shape[1], design.shape[1])
    np.testing.assert_array_equal(res.coef[:, columns.index("perturbation")], res.lfc)


@pytest.mark.parametrize("fit", ["two_group", "glm"])
def test_a_given_dispersion_is_tested_at_and_genewise_ones_without_shrinkage(screen_and_reference, fit):
    """dispersion= holds every gene at that value; shrink=False tests at the
    gene-wise estimates. Both engines, the same answers."""
    counts, labels, sf, _ = screen_and_reference
    ctrl = labels == "ctrl"
    if fit == "two_group":
        summary = summarize_controls([(np.arange(ctrl.sum()), sp.csr_matrix(counts[ctrl]))], sf[ctrl],
                                     counts.shape[1])

        def run(**kw):
            return fit_two_group_deseq2(summary, counts[~ctrl], sf[~ctrl], **kw)
    else:
        design = np.column_stack([np.ones(labels.size), (~ctrl).astype(float)])

        def run(**kw):
            return fit_glm_deseq2(design, counts, sf, 1, **kw)

    fixed = run(dispersion=0.2)
    np.testing.assert_array_equal(fixed.dispersion, 0.2)
    assert np.isnan(fixed.genewise_dispersion).all() and np.isnan(fixed.prior_var)
    genewise = run(shrink=False)
    np.testing.assert_array_equal(genewise.dispersion, genewise.genewise_dispersion)
    assert np.isnan(genewise.map_dispersion).all()
    shrunk = run()
    np.testing.assert_allclose(genewise.genewise_dispersion, shrunk.genewise_dispersion)
    assert not np.allclose(genewise.statistic, shrunk.statistic)


def test_binned_controls_match_the_exact_summary(screen_and_reference):
    """Size-factor bins of the default width give what one bin per distinct
    size factor (exact) gives. The largest gaps are low-count genes whose mean
    crosses the floor min_mu inside a bin (control mean near 0.5 here)."""
    counts, labels, sf, _ = screen_and_reference
    exact = _fit(counts, labels, sf, bin_width=0)[1]
    binned = _fit(counts, labels, sf, bin_width=0.02)[1]
    for field in ("genewise_dispersion", "map_dispersion", "dispersion"):
        np.testing.assert_allclose(getattr(binned, field), getattr(exact, field), rtol=5e-4)
    np.testing.assert_allclose(binned.se, exact.se, rtol=1e-4)
    np.testing.assert_allclose(binned.lfc, exact.lfc, atol=1e-4)


@pytest.mark.parametrize("size_factor_method, covariates", [
    ("libsize", False),
    ("deseq2", False),
    ("libsize", True),
])
def test_nb_glm_test_matches_pydeseq2_given_the_same_size_factors(tmp_path, size_factor_method, covariates):
    """End to end: nb_glm_test agrees with PyDESeq2 on each perturbation's
    cells, given the size factors nb_glm_test computes; without covariates
    through the control summary, with a batch covariate on the cells."""
    median_tol, max_tol = _z_tolerances(covariates)
    import anndata as ad

    from crispyx.de.nb_glm import _global_size_factors, nb_glm_test

    rng = np.random.default_rng(1)
    counts, labels, _, batch = _screen(seed=1, n_pert=300, batch_sd=0.3 if covariates else 1e-12)
    labels = labels.copy()
    labels[labels == "KO1"] = np.where(rng.random((labels == "KO1").sum()) < 0.5, "KO1", "KO2")
    path = tmp_path / "screen.h5ad"
    obs = pd.DataFrame({"perturbation": labels, "batch": batch})
    ad.AnnData(counts.astype(np.float32), obs=obs).write(path)
    result = nb_glm_test(
        path, perturbation_column="perturbation", control_label="ctrl", size_factor_method=size_factor_method,
        covariates=["batch"] if covariates else None, n_jobs=2, verbose=False, output_path=tmp_path / "de.h5ad",
        min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0, min_cells_ctrl=0,
        min_cells_pert=0, min_total_count=0,
    )
    sf = _global_size_factors(path, size_factor_method, 2048, labels, "ctrl")
    for name in ("KO1", "KO2"):
        keep = np.isin(labels, ["ctrl", name])
        sub = labels[keep].copy()
        sub[sub == name] = "KO1"
        dds, ref = _pydeseq2(counts[keep], sub, sf[keep], batch[keep] if covariates else None)
        z = result[name].statistic
        dz = np.abs(z - ref["stat"].to_numpy())[_floor_free(dds, sf[keep])]
        assert np.median(dz) < median_tol and dz.max() < max_tol, (name, np.median(dz), dz.max())


def test_control_summary_does_not_depend_on_the_blocks(screen_and_reference):
    """Streaming the controls in several blocks gives the same summary, and
    its count histogram holds every count (some above the dense table's 64)."""
    counts, labels, sf, _ = screen_and_reference
    one, _ = _fit(counts, labels, sf, blocks=1)
    many, _ = _fit(counts, labels, sf, blocks=7)
    for field in ("s_mom", "y_mom", "norm_mean", "total", "nnz", "hist_ptr", "hist_val", "hist_cnt"):
        np.testing.assert_allclose(getattr(many, field), getattr(one, field), rtol=1e-12)
    ctrl = counts[labels == "ctrl"]
    assert ctrl.max() > 64
    by_gene = np.bincount(np.repeat(np.arange(ctrl.shape[1]), np.diff(one.hist_ptr)),
                          weights=one.hist_val * one.hist_cnt, minlength=ctrl.shape[1])
    np.testing.assert_allclose(by_gene, ctrl.sum(axis=0))


def _three_targets(tmp_path, covariates):
    """Controls and KO1-KO3 (one simulated perturbation split three ways), with batches."""
    import anndata as ad

    rng = np.random.default_rng(3)
    counts, labels, _, batch = _screen(seed=3, n_pert=360, batch_sd=0.3 if covariates else 1e-12)
    labels = labels.copy()
    labels[labels == "KO1"] = rng.choice(["KO1", "KO2", "KO3"], (labels == "KO1").sum())
    path = tmp_path / "screen.h5ad"
    ad.AnnData(counts.astype(np.float32), obs=pd.DataFrame({"perturbation": labels, "batch": batch})).write(path)
    return path, counts, labels, batch


_NO_FILTERS = dict(min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0, min_cells_ctrl=0,
                   min_cells_pert=0, min_total_count=0)


@pytest.mark.parametrize("covariates", [False, True], ids=["condition", "batch"])
def test_perturbations_fitted_together_match_pydeseq2_with_one_factor(tmp_path, covariates):
    """targets_per_fit=3: the controls and KO1-KO3 in one model, the
    perturbation a factor of four levels (as a pseudo-bulk analysis fits many
    targets at once), against PyDESeq2 fitted the same way with a contrast
    per perturbation."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    from crispyx.de.nb_glm import _global_size_factors, nb_glm_test

    path, counts, labels, batch = _three_targets(tmp_path, covariates)
    result = nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl",
                         covariates=["batch"] if covariates else None, targets_per_fit=3, min_mu=0.5,
                         n_jobs=2, verbose=False, output_path=tmp_path / "de.h5ad", **_NO_FILTERS)
    sf = _global_size_factors(path, "libsize", 2048, labels, "ctrl")
    df = pd.DataFrame(counts.astype(int), columns=[f"g{i}" for i in range(counts.shape[1])])
    meta = pd.DataFrame({"condition": labels, "batch": batch}, index=df.index)
    dds = DeseqDataSet(counts=df, metadata=meta, design="~batch + condition" if covariates else "~condition",
                       refit_cooks=False, quiet=True, inference=_one_process())
    dds.obs["size_factors"] = sf
    dds.layers["normed_counts"] = dds.X / sf[:, None]
    dds.var["_normed_means"] = dds.layers["normed_counts"].mean(0)
    for step in ("fit_genewise_dispersions", "fit_dispersion_trend", "fit_dispersion_prior",
                 "fit_MAP_dispersions", "fit_LFC", "calculate_cooks"):
        getattr(dds, step)()
    free = _floor_free(dds, sf)
    median_tol, max_tol = _z_tolerances(covariates)
    for name in ("KO1", "KO2", "KO3"):
        stats = DeseqStats(dds, contrast=["condition", name, "ctrl"], cooks_filter=False,
                           independent_filter=False, quiet=True, inference=_one_process())
        stats.summary()
        dz = np.abs(result[name].statistic - stats.results_df["stat"].to_numpy())[free]
        assert np.median(dz) < median_tol and np.nanmax(dz) < max_tol, (name, np.median(dz), np.nanmax(dz))


def test_perturbations_are_fitted_in_groups_of_targets_per_fit(tmp_path):
    """targets_per_fit=2 on three perturbations, in the order given: KO1 and
    KO2 together, KO3 on its own -- the same fit as targets_per_fit=1 gives
    it."""
    from crispyx.de.nb_glm import nb_glm_test

    path, *_ = _three_targets(tmp_path, covariates=True)
    kw = dict(perturbation_column="perturbation", control_label="ctrl", covariates=["batch"], n_jobs=1,
              verbose=False, **_NO_FILTERS)
    paired = nb_glm_test(path, targets_per_fit=2, perturbations=["KO1", "KO2", "KO3"],
                         output_path=tmp_path / "paired.h5ad", **kw)
    alone = nb_glm_test(path, perturbations=["KO1", "KO3"], output_path=tmp_path / "alone.h5ad", **kw)
    np.testing.assert_allclose(paired["KO3"].statistic, alone["KO3"].statistic, rtol=1e-10, equal_nan=True)
    assert not np.allclose(paired["KO1"].statistic, alone["KO1"].statistic, equal_nan=True)


@pytest.mark.parametrize("kwargs, match", [
    (dict(targets_per_fit=0), "positive integer"),
    (dict(targets_per_fit=2, lfc_shrinkage_type="apeglm"), "shrink_lfc"),
])
def test_targets_per_fit_is_validated(tmp_path, kwargs, match):
    from crispyx.de.nb_glm import nb_glm_test

    path, *_ = _three_targets(tmp_path, covariates=False)
    with pytest.raises(ValueError, match=match):
        nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl", verbose=False,
                    output_path=tmp_path / "de.h5ad", **kwargs)


def test_every_perturbation_fitted_together_is_estimated_as_an_effect():
    """With more perturbations than other columns, the ones after the first are
    still effects under test, not nuisance group levels the structured
    solver bounds at clip_group (10): a fold change of e^11.5 is reported."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(5), [200, 50, 50, 50, 50])  # controls, then four perturbations
    design = np.column_stack([np.ones(groups.size)] + [(groups == k).astype(float) for k in range(1, 5)])
    lfc = np.zeros((5, 20))
    lfc[3, 0] = 11.5
    counts = rng.poisson(5.0 * np.exp(lfc[groups])).astype(np.float64)
    res = fit_glm_deseq2(design, counts, np.ones(groups.size), 1, protected_columns=(2, 3, 4), min_mu=1e-6)
    observed = np.log(counts[groups == 3, 0].mean() / counts[groups == 0, 0].mean())
    assert res.coef[0, 3] == pytest.approx(observed, abs=1e-6)


def test_sparse_and_dense_perturbed_counts_give_the_same_fit(screen_and_reference):
    counts, labels, sf, _ = screen_and_reference
    summary, dense = _fit(counts, labels, sf)
    sparse = fit_two_group_deseq2(summary, sp.csr_matrix(counts[labels != "ctrl"]), sf[labels != "ctrl"])
    for key in ("lfc", "se", "dispersion", "genewise_dispersion"):
        np.testing.assert_allclose(getattr(sparse, key), getattr(dense, key), rtol=1e-10, equal_nan=True)


def test_prior_variance_has_its_floor_when_no_gene_is_above_the_dispersion_floor():
    """Constant counts put every gene-wise dispersion at its lower bound, so no
    gene enters the residual MAD; the prior variance is still 0.25, not NaN."""
    counts = np.full((60, 5), 3.0)
    labels = np.array(["ctrl"] * 40 + ["KO1"] * 20)
    for fit in (_fit(counts, labels, np.ones(60))[1],
                fit_glm_deseq2(np.column_stack([np.ones(60), labels == "KO1"]), counts, np.ones(60), 1)):
        assert fit.prior_var == 0.25
        assert np.isfinite(fit.dispersion).all()


def test_a_sequential_fit_with_covariates_restores_the_numba_thread_count(tmp_path):
    import numba

    from crispyx.de.nb_glm import nb_glm_test

    path, *_ = _three_targets(tmp_path, covariates=True)
    before = numba.get_num_threads()
    nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl", covariates=["batch"], n_jobs=1,
                perturbations=["KO1"], verbose=False, output_path=tmp_path / "de.h5ad")
    assert numba.get_num_threads() == before


def test_given_size_factors_follow_their_cells_into_the_sorted_copy(tmp_path, monkeypatch):
    """Size factors are given in the input's row order; when nb_glm_test sorts
    the input by perturbation first, each cell keeps its own."""

    path, counts, labels, _ = _three_targets(tmp_path, covariates=False)
    sf = np.random.default_rng(1).lognormal(0, 0.4, labels.size)
    kw = dict(perturbation_column="perturbation", control_label="ctrl", size_factors=sf, verbose=False)
    unsorted = cxm_de_nb_glm.nb_glm_test(path, output_path=tmp_path / "unsorted.h5ad", **kw)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    sorted_ = cxm_de_nb_glm.nb_glm_test(path, output_path=tmp_path / "sorted.h5ad", **kw)
    assert (tmp_path / "screen_sorted.h5ad").exists()
    for name in ("KO1", "KO2", "KO3"):
        np.testing.assert_allclose(sorted_[name].statistic, unsorted[name].statistic, rtol=1e-8, equal_nan=True)


def test_the_sorting_step_is_printed_and_the_copy_reused(tmp_path, monkeypatch, capsys):

    path, *_ = _three_targets(tmp_path, covariates=False)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    # The whole file is sorted whatever is tested; one perturbation is fitted.
    kw = dict(perturbation_column="perturbation", control_label="ctrl", n_jobs=1, perturbations=["KO1"])
    cxm_de_nb_glm.nb_glm_test(path, output_path=tmp_path / "a.h5ad", **kw)
    out = capsys.readouterr().out
    assert "[cx] nb_glm_test: the cells of each perturbation are scattered through screen.h5ad" in out
    assert "[cx] sort_by_perturbation: Saving → " in out and "cells reordered into 4 contiguous groups" in out
    cxm_de_nb_glm.nb_glm_test(path, output_path=tmp_path / "b.h5ad", **kw)
    assert "[cx] sort_by_perturbation: reusing the perturbation-sorted copy" in capsys.readouterr().out
    cxm_de_nb_glm.nb_glm_test(path, output_path=tmp_path / "c.h5ad", verbose=False, **kw)
    assert "sort" not in capsys.readouterr().out


def test_rank_genes_groups_passes_the_nb_glm_options(tmp_path):
    import crispyx as cx

    path, *_ = _three_targets(tmp_path, covariates=False)
    result = cx.tl.rank_genes_groups(path, method="nb_glm", perturbation_column="perturbation",
                                     control_label="ctrl", output_path=tmp_path / "rgg.h5ad", verbose=False,
                                     targets_per_fit=3, size_factor_method="geomeans", min_mu=0.5,
                                     shrink_dispersion=False)
    assert result.uns["targets_per_fit"].load() == 3
    assert result.uns["size_factor_method"].load() == "geomeans"
    assert result.uns["min_mu"].load() == 0.5
    with pytest.raises(TypeError, match="fit_method"):
        cx.tl.rank_genes_groups(path, method="nb_glm", perturbation_column="perturbation",
                                control_label="ctrl", output_path=tmp_path / "rgg.h5ad", fit_method="joint")


def test_a_gene_held_at_a_bound_is_not_reported_converged():
    """Convergence is judged on the full Newton step, so a gene whose log mean
    the fit clips at 30 (and so stops moving) is not reported converged, while
    an ordinary gene beside it is."""
    rng = np.random.default_rng(0)
    sf_c, sf_t = rng.lognormal(0, 0.3, 300), rng.lognormal(0, 0.3, 3)
    controls = rng.negative_binomial(20, 20 / (20 + 1e3 * sf_c[:, None]), size=(300, 2)).astype(float)
    perturbed = np.column_stack([3e3 * sf_t, 1e14 * sf_t])  # e^30 is ~1.1e13
    summary = summarize_controls([(np.arange(300), sp.csr_matrix(controls))], sf_c, 2)
    fit = fit_two_group_deseq2(summary, perturbed, sf_t, dispersion=0.05)
    np.testing.assert_array_equal(fit.converged, [True, False])


@pytest.mark.parametrize("covariate", [False, True])
def test_gene_blocks_and_sparse_counts_do_not_change_the_fit(covariate):
    """Every step but the trend and prior is per gene, so fitting the genes 37
    at a time from sparse counts gives what one dense block gives -- with the
    means from a linear model (two groups) and from IRLS (a covariate). Not
    bit for bit: a block rounds its least squares and IRLS differently, which
    moves where the dispersion search (tol 1e-6 on log dispersion) stops."""
    counts, labels, sf, batch = _screen(seed=3, n_genes=120, batch_sd=0.3)
    design, columns = build_design_matrix(
        pd.DataFrame({"batch": batch}), covariate_columns=["batch"] if covariate else [],
        perturbation_indicator=(labels == "KO1").astype(float), intercept=True,
    )
    genes = np.arange(0, 120, 2)
    one = fit_glm_deseq2(design, counts, sf, columns.index("perturbation"), genes, min_mu=1e-6)
    blocked = fit_glm_deseq2(design, sp.csr_matrix(counts), sf, columns.index("perturbation"), genes,
                             min_mu=1e-6, block_genes=37)
    for field in one.__dataclass_fields__:
        np.testing.assert_allclose(getattr(blocked, field), getattr(one, field), rtol=1e-5, err_msg=field)
    # The same rows given as row blocks (as nb_glm_test passes the controls
    # and a perturbation's cells) are the same matrix.
    stacked = fit_glm_deseq2(design, [sp.csc_matrix(counts[:200]), counts[200:]], sf,
                             columns.index("perturbation"), genes, min_mu=1e-6, block_genes=37)
    for field in one.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(stacked, field), getattr(blocked, field), err_msg=field)


def test_apeglm_refits_do_not_depend_on_the_thread_count():
    """The kernel refits each gene on one thread: the result is that of one
    thread for all."""
    from crispyx.de.glm import shrink_lfc_apeglm

    counts, labels, sf = _screen(seed=4, n_genes=40)
    design = np.column_stack([np.ones(labels.size), (labels == "KO1").astype(float)])
    fit = fit_glm_deseq2(design, counts, sf, 1, min_mu=1e-6)
    mle = np.where(fit.converged[None, :], fit.coef.T, np.nan)
    kw = dict(shrink_index=1, prior_scale=1.0, min_mu=0.0)
    one = shrink_lfc_apeglm(counts, design, sf, fit.dispersion, mle, fit.coef_se[:, 1], n_jobs=1, **kw)
    threads = shrink_lfc_apeglm(counts, design, sf, fit.dispersion, mle, fit.coef_se[:, 1], n_jobs=4, **kw)
    for a, b in zip(one, threads):
        np.testing.assert_array_equal(a, b)
    assert np.isfinite(one[0][1]).sum() > 30


def _apeglm_objective(beta, y, X, offset, dispersion, prior_scale):
    """apeGLM's negative log posterior for one gene, shrinking column 1, as
    PyDESeq2's nbinomGLM has it, and its gradient."""
    size = 1.0 / dispersion
    scale = max(1.0, y.sum() / 1e6)
    eta = X @ beta + offset
    mu = np.exp(eta)
    value = np.sum((y + size) * np.logaddexp(eta, np.log(size)) - y * eta) / scale
    grad = X.T @ ((y + size) * mu / (mu + size) - y) / scale
    value += beta[0] ** 2 / (2 * 15.0**2) + np.log1p((beta[1] / prior_scale) ** 2)
    grad[0] += beta[0] / 15.0**2
    grad[1] += 2 * beta[1] / (prior_scale**2 + beta[1] ** 2)
    return value, grad


def test_apeglm_refits_reach_the_posterior_mode():
    """Under a small prior scale a gene's posterior can have a mode near its
    MLE and a lower one near no effect, and a refit from the MLE alone stops
    in the first. Each refit reaches the lowest objective of a tight L-BFGS-B
    started from the MLE and from 13 fold changes over [-3, 3]."""
    from scipy.optimize import minimize

    from crispyx.de.glm import shrink_lfc_apeglm

    counts, labels, sf = _screen(seed=2)
    design = np.column_stack([np.ones(labels.size), (labels == "KO1").astype(float)])
    fit = fit_glm_deseq2(design, counts, sf, 1, min_mu=1e-6)
    genes = np.where(fit.converged & (np.abs(fit.coef[:, 1]) > 0.2))[0]
    mle = fit.coef.T[:, genes]
    shrunk, _, _ = shrink_lfc_apeglm(counts[:, genes], design, sf, fit.dispersion[genes], mle,
                                     fit.coef_se[genes, 1], prior_scale=0.05, n_jobs=1)
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2,
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=2000))
    stuck = 0
    for i, g in enumerate(genes):
        args = (counts[:, g], design, np.log(sf), fit.dispersion[g], 0.05)
        starts = [mle[:, i]] + [np.array([mle[0, i], b]) for b in np.linspace(-3, 3, 13)]
        best = min(minimize(_apeglm_objective, x0, args=args, **tight).fun for x0 in starts)
        stuck += minimize(_apeglm_objective, mle[:, i], args=args, **tight).fun > best + 1e-6 * abs(best)
        assert _apeglm_objective(shrunk[:, i], *args)[0] <= best + 1e-12 * max(abs(best), 1.0)
    assert stuck >= 1  # a gene whose MLE start stops in the higher mode


@pytest.mark.parametrize("covariate", [False, True])
def test_fits_are_the_same_on_one_thread_and_several(covariate):
    """fit_glm_deseq2's IRLS fits each gene on one thread, in the numba
    kernel, with no BLAS: the result does not depend on the thread count (the
    NumPy batches it replaced did, by 1e-6 in z under OpenBLAS)."""
    import numba

    counts, labels, sf, batch = _screen(seed=5, n_genes=30, batch_sd=0.3)
    design, columns = build_design_matrix(
        pd.DataFrame({"batch": batch}), covariate_columns=["batch"] if covariate else [],
        perturbation_indicator=(labels == "KO1").astype(float), intercept=True,
    )
    previous = numba.get_num_threads()
    fits = []
    try:
        for threads in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(threads)
            fits.append(fit_glm_deseq2(design, counts, sf, columns.index("perturbation"), min_mu=1e-6))
    finally:
        numba.set_num_threads(previous)
    for field in fits[0].__dataclass_fields__:
        np.testing.assert_array_equal(getattr(fits[1], field), getattr(fits[0], field), err_msg=field)
