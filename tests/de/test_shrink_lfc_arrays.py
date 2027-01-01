"""tl.shrink_lfc_arrays, the closed-form apeGLM posterior mode, and the
apeGLM refits' kernel."""

from __future__ import annotations

import time

import anndata as ad
import h5py
import numba
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar

import crispyx as cx
from crispyx.de.glm import cauchy_map, shrink_lfc_apeglm_from_stats
from crispyx.de.kernels import APEGLM_SCAN_KINKS, _apeglm_map, _apeglm_scan_points


def _objective(b, m, se, scale):
    return (b - m) ** 2 / (2 * se ** 2) + np.log1p(b ** 2 / scale ** 2)


def test_cauchy_map_is_the_global_minimum():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 3, 3000)
    se = np.exp(rng.normal(-1, 1.5, 3000))
    for scale in (0.02, 0.4, 1.0):
        got = cauchy_map(m, se, scale)
        for i in range(0, 3000, 37):
            bracket = (min(0.0, m[i]) - 1, max(0.0, m[i]) + 1)
            best = minimize_scalar(_objective, args=(m[i], se[i], scale), bounds=bracket, method="bounded",
                                   options={"xatol": 1e-10})
            assert _objective(got[i], m[i], se[i], scale) <= best.fun + 1e-9
        assert (np.abs(got) <= np.abs(m) + 1e-12).all() and (np.sign(got) * np.sign(m) >= 0).all()


def test_cauchy_map_edge_cases_and_shapes():
    got = cauchy_map([[np.nan, 1.0], [1.0, 2.0]], [[1.0, 0.0], [np.inf, 0.5]], 0.5)
    assert got.shape == (2, 2)
    assert np.isnan(got[0, 0]) and got[0, 1] == 1.0 and np.isnan(got[1, 0])
    assert 0 < got[1, 1] < 2.0
    per_entry = cauchy_map(np.full(4, 2.0), np.full(4, 0.5), np.array([0.1, 0.5, 1.0, 10.0]))
    assert (np.diff(per_entry) > 0).all()  # a wider prior shrinks less


def test_from_stats_uses_the_closed_form():
    rng = np.random.default_rng(1)
    m, se = rng.normal(0, 2, 500), np.exp(rng.normal(-1, 1, 500))
    m[3], se[7] = np.nan, 0.0
    lfc, post_se, converged, _ = shrink_lfc_apeglm_from_stats(m, se, prior_scale=0.3, use_gene_specific_prior=False)
    valid = np.isfinite(m) & (se > 0)
    np.testing.assert_allclose(lfc[valid], cauchy_map(m, se, 0.3)[valid])
    assert converged[valid].all() and not converged[~valid].any()
    assert np.isnan(lfc[3]) and lfc[7] == m[7]  # invalid entries keep the MLE
    assert np.isfinite(post_se[valid]).all() and (post_se[valid] > 0).all()


def test_shrink_lfc_arrays_excludes_floors_and_reports_the_prior():
    rng = np.random.default_rng(2)
    lfc = rng.normal(0, 0.5, (6, 50))
    se = np.full((6, 50), 0.3)
    lfc[:, 0] = -14.0      # a floored knockdown: every count zero in the perturbed cells
    se[:, 0] = 200.0
    lfc[1, 5] = np.nan
    plain = cx.tl.shrink_lfc_arrays(lfc, se)
    assert isinstance(plain, cx.ShrunkLFC) and plain.lfc.shape == (6, 50)
    assert np.abs(plain.lfc[:, 0]).max() < 0.01          # shrunk to ~0
    assert np.isnan(plain.lfc[1, 5]) and np.isnan(plain.se[1, 5])
    assert (plain.se[np.isfinite(plain.se)] > 0).all()
    assert (np.abs(plain.lfc[np.isfinite(plain.lfc)]) <= np.abs(lfc[np.isfinite(lfc)]) + 1e-12).all()

    own = np.zeros((6, 50), dtype=bool)
    own[np.arange(6), 0] = True
    floor = np.full((6, 1), np.nan)
    floor[:3, 0] = -3.9
    kept = cx.tl.shrink_lfc_arrays(lfc, se, exclude=own, floor=floor)
    np.testing.assert_array_equal(kept.lfc[:3, 0], -3.9)           # floored and kept as given
    np.testing.assert_array_equal(kept.lfc[3:, 0], -14.0)          # no floor: kept as given
    np.testing.assert_array_equal(kept.se[:, 0], 200.0)            # an excluded entry keeps its SE
    np.testing.assert_allclose(kept.lfc[:, 1:], plain.lfc[:, 1:], atol=1e-6)  # the other entries hardly move
    assert kept.prior_scale != plain.prior_scale                   # the excluded column left the prior
    fixed = cx.tl.shrink_lfc_arrays(lfc, se, prior_scale=0.25)
    assert fixed.prior_scale == 0.25
    with pytest.raises(ValueError, match="shape"):
        cx.tl.shrink_lfc_arrays(lfc, se[:, :10])


def test_the_pooled_centre_is_unbiased_for_low_counts():
    # No effect anywhere, 5 expected reads per perturbation. A perturbation that by chance has more reads
    # has a higher fold change and a smaller SE, so a precision-weighted centre drifts up; the pooled one does not.
    rng = np.random.default_rng(0)
    n, g, expected = 2000, 20, 5.0
    k = rng.poisson(expected, (n, g)).astype(float)
    with np.errstate(divide="ignore"):
        lfc = np.where(k > 0, np.log(k / expected), -10.0)
        se = np.where(k > 0, 1 / np.sqrt(k), 100.0)
    lfc[:3], se[:3] = 9.0, 8.0                           # upward fits where the dispersion is large
    lfc[3:13], se[3:13] = 3.0, 0.2                       # a few perturbations that strongly induce every gene
    precision_weighted = (lfc / se ** 2).sum(0) / (1 / se ** 2).sum(0)
    assert np.median(precision_weighted) > 0.05          # the bias this guards against
    out = cx.tl.shrink_lfc_arrays(lfc, se, centre="pooled", n_cells=np.full(n, 50))
    assert np.abs(out.centre).max() < 0.05               # pulled by neither kind
    assert abs(np.median(np.nanmedian(out.lfc[13:], axis=0))) < 0.03
    assert out.lfc[3, 0] > 2.5                           # a strong effect keeps its size


def test_a_pooled_centre_keeps_the_shared_response():
    rng = np.random.default_rng(3)
    shared = rng.normal(0, 0.5, 40)                       # every perturbation moves these genes alike,
    shared[:3] = [2.0, -2.0, 1.5]                         # some far beyond 3 SE of zero
    lfc = shared + rng.normal(0, 0.05, (300, 40))
    se = np.full(lfc.shape, 0.2)
    lfc[0, 0], se[0, 0] = -12.0, 150.0                    # a floor: every count zero
    zero = cx.tl.shrink_lfc_arrays(lfc, se)
    pooled = cx.tl.shrink_lfc_arrays(lfc, se, centre="pooled")
    assert zero.centre is None and pooled.centre.shape == (40,)
    np.testing.assert_allclose(pooled.centre, shared, atol=0.05)
    assert np.abs(pooled.lfc.mean(0) - shared).max() < 0.05
    assert np.abs(pooled.lfc[0, 0] - pooled.centre[0]) < 0.01      # a floor goes to the centre, not 0
    assert pooled.prior_scale < zero.prior_scale                    # the prior fits the deviations

    sizes = rng.integers(10, 500, 300)                    # every entry is within 3 SE of its gene's median
    weighted = cx.tl.shrink_lfc_arrays(lfc, se, centre="pooled", n_cells=sizes)
    expected = np.log((sizes[:, None] * np.exp(lfc)).sum(0) / sizes.sum())   # the floor counts as ~0
    np.testing.assert_allclose(weighted.centre, expected)

    own = np.zeros(lfc.shape, dtype=bool)
    own[:, 1] = True                                       # an excluded column has no centre and is kept
    kept = cx.tl.shrink_lfc_arrays(lfc, se, centre="pooled", exclude=own)
    assert kept.centre[1] == 0.0
    np.testing.assert_array_equal(kept.lfc[:, 1], lfc[:, 1])

    with pytest.raises(ValueError, match="perturbations x genes"):
        cx.tl.shrink_lfc_arrays(lfc[0], se[0], centre="pooled")
    with pytest.raises(ValueError, match="n_cells"):
        cx.tl.shrink_lfc_arrays(lfc, se, centre="pooled", n_cells=sizes[:5])
    with pytest.raises(ValueError, match="centre"):
        cx.tl.shrink_lfc_arrays(lfc, se, centre="mean")


def _two_groups(control, perturbed):
    """Counts, design (intercept, perturbed) and the MLE of two groups of
    cells of size factor 1: each group's mean."""
    y = np.r_[control, perturbed].astype(np.float64)
    X = np.column_stack([np.ones(y.size), np.r_[np.zeros(len(control)), np.ones(len(perturbed))]])
    mle = np.array([np.log(np.mean(control)), np.log(np.mean(perturbed) / np.mean(control))])
    return y, X, mle


def _refit(y, X, start, dispersion, prior_scale, min_mu=0.0, offset=None):
    offset = np.zeros(y.size) if offset is None else offset
    coef, se, converged = _apeglm_map(y[:, None], X, offset, np.array([dispersion]), start[:, None].copy(),
                                      np.array([1.0]), prior_scale, 15.0, 1, 100, min_mu)
    return coef[:, 0], se[0], converged[0]


def _floored_objective(beta, y, X, dispersion, prior_scale, min_mu, offset=0.0):
    """apeGLM's negative log posterior with the mean floored at ``min_mu``
    (counts under 1e6, so unscaled), and its gradient; ``offset`` is the
    cells' log size factors."""
    size, log_floor = 1.0 / dispersion, np.log(min_mu)
    linear = offset + X @ beta
    eta = np.maximum(linear, log_floor)
    mu = np.exp(eta)
    value = np.sum((y + size) * np.logaddexp(eta, np.log(size)) - y * eta)
    grad = X.T @ np.where(linear < log_floor, 0.0, (y + size) * mu / (mu + size) - y)
    value += beta[0] ** 2 / (2 * 15.0**2) + np.log1p((beta[1] / prior_scale) ** 2)
    grad[0] += beta[0] / 15.0**2
    grad[1] += 2 * beta[1] / (prior_scale**2 + beta[1] ** 2)
    return value, grad


@pytest.mark.parametrize("prior_scale", [0.165, 0.1], ids=["mode at the effect", "mode near no effect"])
def test_unfloored_apeglm_from_a_floored_mle_reaches_the_mode(prior_scale):
    """nb_glm_test(lfc_shrinkage_type="apeglm") and shrink_lfc(method="full")
    refit without a mean floor from an MLE fitted with one (min_mu 0.5 by
    default for bulk counts), which for a gene of low mean lies near no
    effect. The run from there stopped at the mode near no effect where the
    one at the effect is lower."""
    y, X, mle = _two_groups(np.repeat([0, 1, 2, 3], [327, 62, 9, 2]), np.repeat([0, 1], [95, 5]))
    floored_mle = np.array([-0.83, -0.29])
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=(y, X, 5.4, prior_scale, 1e-300),
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    best = min((minimize(_floored_objective, x0, **tight) for x0 in (mle, [mle[0], 0.0])), key=lambda res: res.fun)
    assert (abs(best.x[1]) > 0.9) == (prior_scale == 0.165)
    for start in (floored_mle, mle):
        coef, _, converged = _refit(y, X, start, 5.4, prior_scale)
        assert converged
        np.testing.assert_allclose(coef, best.x, atol=1e-5)


@pytest.mark.parametrize("control_mean, dispersion", [(0.7, 0.4), (0.9, 0.7), (1.2, 1.0)])
def test_unfloored_apeglm_of_a_knockout_stops_at_its_mode_before_no_effect(control_mean, dispersion):
    """Without a count in the perturbed cells the likelihood is flat at its
    maximum, some -13; the first step from there went the whole way to no
    effect, over the mode between."""
    control = np.random.default_rng(0).negative_binomial(1 / dispersion, 1 / (1 + dispersion * control_mean), 300)
    y, X, _ = _two_groups(control, np.full(15, 1e-6))
    y[300:] = 0
    prior_scale = 0.12
    start = np.array([np.log(control.mean()), np.log(1e-6) - np.log(control.mean())])
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=(y, X, dispersion, prior_scale, 1e-300),
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    best = min((minimize(_floored_objective, [start[0], b], **tight) for b in (-5.0, -3.0, -2.0, 0.0)),
               key=lambda res: res.fun)
    assert best.x[1] < -1
    coef, _, converged = _refit(y, X, start, dispersion, prior_scale)
    assert converged
    np.testing.assert_allclose(coef, best.x, atol=1e-4)


def test_floored_apeglm_reaches_a_mode_away_from_both_starts():
    """Under a mean floor the posterior can have its mode away from both the
    MLE and no effect. Here (56 control cells, 16 perturbed cells with one
    count between them, min_mu 0.5) both runs stopped near no effect, their
    objective 0.56 above that of a multi-start L-BFGS-B's mode, at a fold
    change of -0.76."""
    y, X, mle = _two_groups(np.repeat([0, 1, 2, 3, 5], [18, 21, 11, 5, 1]), np.r_[np.zeros(15), 1])
    args = (y, X, 0.193, 0.0451, 0.5)
    coef, _, converged = _refit(y, X, mle, 0.193, 0.0451, min_mu=0.5)
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=args,
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    starts = [mle] + [np.array([mle[0], b]) for b in np.linspace(-4, 4, 33)]
    best = min((minimize(_floored_objective, x0, **tight) for x0 in starts), key=lambda res: res.fun)
    assert best.x[1] == pytest.approx(-0.76, abs=0.01)
    assert converged
    assert _floored_objective(coef, *args)[0] <= best.fun + 1e-9 * abs(best.fun)
    np.testing.assert_allclose(coef, best.x, atol=1e-4)


@pytest.mark.parametrize(
    ("control", "perturbed", "dispersion", "fold_change"),
    [
        (np.repeat([0, 1, 2, 3, 4, 5], [22, 18, 9, 3, 3, 1]), np.zeros(16), 0.978, -0.70),
        (np.repeat([0, 1, 2, 3, 4, 5], [16, 5, 4, 1, 3, 1]), np.repeat([0, 1], [29, 1]), 1.1376, -0.55),
    ],
    ids=["56+16", "30+30"],
)
def test_floored_apeglm_follows_the_kink_of_perturbed_cells_with_one_size_factor(control, perturbed, dispersion,
                                                                                  fold_change):
    """Perturbed cells that share a size factor reach the floor at one kink,
    which a plain Newton step cannot follow: they all leave the floor in it.
    With every size factor 1, min_mu 0.5 and prior scale 0.1, both genes here
    have their mode on that kink. With 56 control cells and 16 perturbed cells
    without a count, the refit stopped near no effect, 0.23 above the mode's
    objective. With 30 of each, the run from the start stopped on the kink,
    but the run from no effect ended lower, and the refit stopped there, 0.28
    above it."""
    y = np.r_[control, perturbed].astype(np.float64)
    X = np.column_stack([np.ones(y.size), np.r_[np.zeros(control.size), np.ones(perturbed.size)]])
    start = np.log([control.mean() + 0.05, (perturbed.mean() + 0.05) / (control.mean() + 0.05)])  # group means + 0.05
    args = (y, X, dispersion, 0.1, 0.5)
    coef, _, converged = _refit(y, X, start, dispersion, 0.1, min_mu=0.5)
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=args,
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    starts = [start] + [np.array([start[0], b]) for b in np.linspace(-4, 4, 33)]
    best = min((minimize(_floored_objective, x0, **tight) for x0 in starts), key=lambda res: res.fun)
    assert best.x[1] == pytest.approx(fold_change, abs=0.01)
    assert converged
    # Within the refit's tolerance: its last softening, over 1e-7 of the log
    # mean, ends a little off the kink (4e-8 in the log mean, here).
    assert _floored_objective(coef, *args)[0] <= best.fun + 1e-8 * abs(best.fun)
    np.testing.assert_allclose(coef, best.x, atol=1e-4)


def test_floored_apeglm_softens_the_higher_start_run_after_following_the_lowest_end():
    """The softened run from where the higher start run stopped comes after
    the lowest end's polish and follow, so that it can only lower what they
    reach. Here (3 control cells with counts 2, 1 and 3, 16 perturbed cells
    with one count between them, log size factors of standard deviation
    0.12, min_mu 0.5, from a floored MLE with its fold change at the bound),
    the run from no effect ends lowest, and following it down reaches the
    mode, where the floor holds every cell and the fold change is 0. When
    the softened run came first, it ended on a kink at a fold change of
    -1.15, a little lower than the run from no effect, and the follow,
    starting there instead, stayed: 0.14 above the mode's objective."""
    y = np.r_[2, 1, 3, np.zeros(6), 1, np.zeros(9)]
    X = np.column_stack([np.ones(y.size), np.r_[np.zeros(3), np.ones(16)]])
    offset = np.array([0.12, -0.25, -0.07, 0.02, -0.17, 0.06, -0.17, -0.06, 0.04, -0.01, -0.07, 0.12, -0.05, 0.13,
                       0.16, 0.07, -0.11, 0.01, 0.17])
    args = (y, X, 0.16, 0.24, 0.5, offset)
    coef, _, converged = _refit(y, X, np.array([0.75, -30.0]), 0.16, 0.24, min_mu=0.5, offset=offset)
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=args,
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    starts = [np.array([a, b]) for a in np.linspace(-2, 2, 5) for b in np.linspace(-4, 4, 9)]
    best = min((minimize(_floored_objective, x0, **tight) for x0 in starts), key=lambda res: res.fun)
    np.testing.assert_allclose(best.x, [-0.863, 0.0], atol=1e-3)
    assert converged
    assert _floored_objective(coef, *args)[0] <= best.fun + 1e-9 * abs(best.fun)
    np.testing.assert_allclose(coef, best.x, atol=1e-4)


def test_floored_apeglm_leaves_the_plateau_where_the_floor_holds_every_cell():
    """With min_mu above every size factor, the floor holds every cell at no
    effect, where the likelihood is flat and the priors have their minimum,
    so a run that ends there stays. Here (30 control cells with 75 counts
    between them, 30 perturbed cells without one, every size factor 1,
    min_mu 2, from the MLE fitted with the floor), every run ended at no
    effect, 0.096 above the mode's objective, where the control cells are
    above the floor and the perturbed cells at it, at a fold change of
    -0.13."""
    control = [0, 0, 4, 3, 0, 4, 0, 8, 0, 8, 1, 8, 2, 0, 2, 7, 1, 5, 5, 1, 2, 3, 4, 1, 0, 1, 3, 1, 1, 0]
    y = np.r_[control, np.zeros(30)]
    X = np.column_stack([np.ones(60), np.r_[np.zeros(30), np.ones(30)]])
    start = np.array([0.9163, -1.2231])
    args = (y, X, 4.363, 0.6346, 2.0)
    coef, _, converged = _refit(y, X, start, 4.363, 0.6346, min_mu=2.0)
    tight = dict(method="L-BFGS-B", jac=True, bounds=[(-30, 30)] * 2, args=args,
                 options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000))
    starts = [start] + [np.array([a, b]) for a in np.linspace(-2, 2, 5) for b in np.linspace(-4, 4, 9)]
    best = min((minimize(_floored_objective, x0, **tight) for x0 in starts), key=lambda res: res.fun)
    np.testing.assert_allclose(best.x, [0.822, -0.129], atol=1e-3)
    assert _floored_objective(np.zeros(2), *args)[0] > best.fun + 0.09
    assert converged
    # Within the refit's tolerance, as the mode is on the perturbed cells' kink.
    assert _floored_objective(coef, *args)[0] <= best.fun + 1e-8 * abs(best.fun)
    np.testing.assert_allclose(coef, best.x, atol=1e-4)


def test_floored_scan_takes_every_kink_of_a_few_cells_and_a_fixed_number_of_many():
    """A floored refit scans its shrunk coefficient over PyDESeq2's grid and
    the kinks, where the cells it moves reach the floor: each distinct kink of
    a few cells, or of many cells with a few size factors, and of many
    distinct kinks, a fixed number evenly spaced in rank, so that the scan's
    cost grows with the cells and not with their square."""
    rng = np.random.default_rng(0)
    beta, log_floor = np.array([0.5, -1.0]), np.log(0.5)
    grid = np.linspace(-30, 30, 60)
    few = rng.normal(0, 0.3, 150)  # 20,000 cells over 150 size factors, 90% of them on one
    repeated = rng.permutation(np.r_[np.full(18_000, few[0]), np.resize(few[1:], 2_000)])
    for offset in (rng.normal(0, 0.3, 50), np.zeros(1_000), repeated, rng.normal(0, 0.3, 20_000)):
        kinks = np.unique(log_floor - offset - beta[0])
        values = _apeglm_scan_points(np.ones((offset.size, 2)), offset, beta, 1, log_floor)
        if kinks.size > APEGLM_SCAN_KINKS:
            kinks = kinks[np.arange(APEGLM_SCAN_KINKS) * (kinks.size - 1) // (APEGLM_SCAN_KINKS - 1)]
        np.testing.assert_array_equal(values, np.union1d(grid, kinks))
    assert values.size == grid.size + APEGLM_SCAN_KINKS


def test_floored_refit_time_grows_linearly_with_the_perturbed_cells():
    """A guard against a scan over every kink, whose cost grows with the
    square of the perturbed cells: ten times the perturbed cells take about
    ten times as long (100 times with every kink). The two are timed against
    each other on one thread, in CPU time and best of three, so that neither
    a slow runner nor other processes on it change the ratio much; the
    genes' means are far above the floor, so that the scan is most of the
    time."""
    rng = np.random.default_rng(0)
    n_ctrl, n_few, n_many, n_genes = 2_000, 2_000, 20_000, 2
    perturbed = np.r_[np.zeros(n_ctrl), np.ones(n_many)]
    offset = rng.normal(0, 0.3, perturbed.size)
    mean = 100.0 * np.exp(offset - 0.3 * perturbed)
    counts = rng.negative_binomial(10, (10 / (10 + mean))[:, None], (perturbed.size, n_genes)).astype(np.float64)
    X = np.column_stack([np.ones(perturbed.size), perturbed])
    start = np.repeat([[np.log(100.0)], [-0.3]], n_genes, axis=1)

    def refit(rows):
        return _apeglm_map(np.ascontiguousarray(counts[:rows]), X[:rows], offset[:rows], np.full(n_genes, 0.1),
                           start.copy(), np.ones(n_genes), 0.5, 15.0, 1, 100, 0.5)

    def best_of_three(rows):
        times = []
        for _ in range(3):
            begin = time.process_time()
            refit(rows)
            times.append(time.process_time() - begin)
        return min(times)

    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        refit(n_ctrl + n_few)  # compiles the kernel, if no other test has
        ratio = best_of_three(n_ctrl + n_many) / best_of_three(n_ctrl + n_few)
    finally:
        numba.set_num_threads(threads)
    assert ratio < 30


def _observed_se(beta, y, X, dispersion, prior_scale):
    """The shrunk coefficient's standard error as PyDESeq2's nbinomGLM has
    it: from the inverse of the observed information, weight
    mu (1 + alpha y) / (1 + alpha mu)^2, plus the priors' curvature."""
    mu = np.exp(X @ beta)
    weight = mu * (1 + dispersion * y) / (1 + dispersion * mu) ** 2
    s2, b2 = prior_scale**2, beta[1] ** 2
    hessian = (X.T * weight) @ X + np.diag([1 / 15.0**2, 2 * (s2 - b2) / (s2 + b2) ** 2])
    return np.sqrt(np.linalg.solve(hessian, [0.0, 1.0])[1])


#: 52 control cells and one perturbed cell with 1,544 counts, dispersion
#: 19.1, prior scale 0.735: the expected information plus the Cauchy
#: prior's curvature, negative beyond its scale, was negative at the mode,
#: and the standard error was floored to 1e-5.
_WEAK = dict(control=np.repeat([0, 1, 2, 3, 4, 6, 8, 9, 14, 28, 50, 54], [37, 4, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1]),
             perturbed=[1544], dispersion=19.1, prior_scale=0.735)


def test_apeglm_standard_error_is_the_observed_posterior_curvature():
    y, X, mle = _two_groups(_WEAK["control"], _WEAK["perturbed"])
    coef, se, converged = _refit(y, X, mle, _WEAK["dispersion"], _WEAK["prior_scale"])
    assert converged and coef[1] == pytest.approx(3.28, abs=0.01)
    assert se == pytest.approx(_observed_se(coef, y, X, _WEAK["dispersion"], _WEAK["prior_scale"]), rel=1e-10)
    assert 1.5 < se < 2.0


def test_apeglm_standard_error_matches_pydeseq2():
    distributions = pytest.importorskip("pydeseq2.distributions")  # 0.6 on, whose nbinomGLM Hessian is symmetric
    y, X, mle = _two_groups(_WEAK["control"], _WEAK["perturbed"])
    coef, se, _ = _refit(y, X, mle, _WEAK["dispersion"], _WEAK["prior_scale"])
    beta, inverse_hessian, _ = distributions.nbinomGLM(X, y, 1 / _WEAK["dispersion"], np.zeros(y.size), 15.0,
                                                        _WEAK["prior_scale"])
    np.testing.assert_allclose(beta, coef, atol=1e-3)
    assert se == pytest.approx(np.sqrt(abs(inverse_hessian[1, 1])), rel=1e-3)


def test_a_prior_scale_at_its_lower_bound_is_reported(recwarn):
    """Noise alone puts the estimate at its bound, where nearly every entry
    goes to the centre; a scale the caller gives is not an estimate."""
    rng = np.random.default_rng(0)
    se = np.full((20, 500), 0.2)
    noise = rng.normal(0, 0.9 * se)
    with pytest.warns(UserWarning, match=r"shrink_lfc_arrays: the estimated prior scale is at its lower bound \(0.001\)"):
        assert cx.tl.shrink_lfc_arrays(noise, se).prior_scale == 1e-3
    recwarn.clear()
    cx.tl.shrink_lfc_arrays(noise, se, prior_scale=1e-3)
    cx.tl.shrink_lfc_arrays(noise + rng.normal(0, 0.5, se.shape), se)
    assert not recwarn


@pytest.mark.parametrize("mode", ["global", "per_comparison"])
def test_shrink_lfc_reports_a_global_prior_scale_at_its_bound(tmp_path, recwarn, mode):
    """A single comparison may well be at the bound (no effect), so only the
    scale of the whole result is reported."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(5.0, (300, 60)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": np.repeat(["ctrl", "A", "B"], 100)}, index=[f"c{i}" for i in range(300)])
    path = tmp_path / "counts.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=obs).write_h5ad(path)
    result = cx.nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl",
                            output_path=tmp_path / "de.h5ad", verbose=False)
    with h5py.File(result.result_path, "r+") as handle:  # standard errors larger than the spread
        handle["layers/standard_error"][...] = handle["layers/standard_error"][:] * 3
    recwarn.clear()
    cx.shrink_lfc(result.result_path, prior_scale_mode=mode, output_path=tmp_path / "shrunk.h5ad", verbose=False)
    said = [w for w in recwarn if "lower bound" in str(w.message)]
    assert len(said) == (1 if mode == "global" else 0)
