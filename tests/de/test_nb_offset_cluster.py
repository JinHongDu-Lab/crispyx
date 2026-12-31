"""nb_offset_test(cluster=...): a between-cluster variance of the fold
change, pooled over perturbations, added to the Wald variance."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.de.nb_offset import _TAU2_LEVELS, _cluster_variance, _fit_offset_group, _tau2_level


def _clustered_screen(path, *, tau2, n_ctrl=4000, n_genes=150, alpha=0.2, seed=0):
    """Null perturbations (no effect) whose guides each shift every gene by
    b ~ N(0, tau2); sizes and guides per perturbation vary."""
    rng = np.random.default_rng(seed)
    sizes, guides = [20, 60, 200, 600], [1, 2, 4]
    labels, guide, effect = ["control"] * n_ctrl, ["ntc"] * n_ctrl, [np.zeros(n_genes)] * n_ctrl
    k = 0
    for size in sizes:
        for n_guides in guides:
            for _ in range(4):
                shifts = rng.normal(0, np.sqrt(tau2), (n_guides, n_genes))
                for cell in range(size):
                    g = cell % n_guides
                    labels.append(f"p{k}")
                    guide.append(f"p{k}_g{g}")
                    effect.append(shifts[g])
                k += 1
    effect = np.asarray(effect)
    n = len(labels)
    base = np.exp(rng.uniform(np.log(0.5), np.log(20), n_genes))
    depth = np.exp(rng.normal(0, 0.3, n))
    mu = depth[:, None] * base[None, :] * np.exp(effect)
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "guide": guide}, index=[f"c{i}" for i in range(n)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)
    return obs


NO_FILTERS = dict(min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0, min_total_count=0)


def _fit(path, out, **kwargs):
    return ad.read_h5ad(cx.tl.nb_offset_test(
        path, perturbation_column="perturbation", control_label="control", output_path=out, verbose=False,
        lfc_base="ln", **NO_FILTERS, **kwargs,
    ).result_path)


def _z_variance_by_size(result, obs):
    size = obs["perturbation"].value_counts()[result.obs_names].to_numpy()
    z = result.layers["z_score"]
    return {s: float(np.nanvar(z[size == s])) for s in np.unique(size)}


def test_the_cluster_variance_calibrates_z_at_every_perturbation_size(tmp_path):
    obs = _clustered_screen(tmp_path / "s.h5ad", tau2=0.05)
    wald = _fit(tmp_path / "s.h5ad", tmp_path / "wald.h5ad")
    clustered = _fit(tmp_path / "s.h5ad", tmp_path / "cl.h5ad", cluster="guide")
    wald_var, cl_var = _z_variance_by_size(wald, obs), _z_variance_by_size(clustered, obs)
    assert wald_var[600] > 5 and wald_var[600] > wald_var[20]  # the inflation grows with the cells
    for size, var in cl_var.items():
        assert 0.8 < var < 1.25, (size, var)
    tau2 = clustered.var["cluster_variance"].to_numpy()
    assert 0.035 < np.median(tau2) < 0.065
    np.testing.assert_array_equal(clustered.X, wald.X)  # beta is unchanged
    np.testing.assert_allclose(clustered.layers["standard_error_model"], wald.layers["standard_error"])
    n_guides = obs.groupby("perturbation")["guide"].nunique()[clustered.obs_names].to_numpy()
    np.testing.assert_array_equal(clustered.obs["n_clusters"], n_guides)
    effective = clustered.layers["clusters_effective"]
    assert np.allclose(np.nanmedian(effective, axis=1), n_guides, rtol=0.05)
    assert np.isfinite(clustered.uns["cluster_variance_pooled"]) and clustered.uns["cluster"] == "guide"


def test_without_a_cluster_effect_the_standard_error_stays_the_wald_one(tmp_path):
    _clustered_screen(tmp_path / "s.h5ad", tau2=0.0, n_genes=60)
    clustered = _fit(tmp_path / "s.h5ad", tmp_path / "cl.h5ad", cluster="guide")
    assert np.median(clustered.var["cluster_variance"]) < 0.003
    ratio = clustered.layers["standard_error"] / clustered.layers["standard_error_model"]
    assert np.nanmedian(ratio) < 1.05


def test_guides_of_unequal_strength_are_not_taken_for_noise(tmp_path):
    """One guide in three carries a fifth of its perturbation's effects. That
    spread went into the pooled tau^2 and so into every standard error: null
    perturbations had a z-score variance of 0.3."""
    rng = np.random.default_rng(0)
    n_genes, n_ctrl, per_guide, alpha = 200, 4000, 80, 0.2
    base = np.exp(rng.uniform(np.log(1), np.log(15), n_genes))
    labels, guide, effect = ["control"] * n_ctrl, ["ntc"] * n_ctrl, [np.zeros((n_ctrl, n_genes))]
    for k in range(40):
        null = k >= 30
        shift = np.where(rng.random(n_genes) < 0.2, rng.normal(0, 0.8, n_genes), 0.0) * (not null)
        for g in range(1 if null and k % 2 else 3):
            labels += [f"{'null' if null else 'p'}{k}"] * per_guide
            guide += [f"{k}_g{g}"] * per_guide
            effect.append(np.tile(shift * (0.2 if g == 0 else 1.0), (per_guide, 1)))
    depth = np.exp(rng.normal(0, 0.3, len(labels)))
    mu = depth[:, None] * base * np.exp(np.vstack(effect))
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "guide": guide}, index=[f"c{i}" for i in range(len(labels))])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(
        tmp_path / "s.h5ad")
    result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    nulls = result.obs_names.str.startswith("null")
    assert 0.8 < np.nanvar(result.layers["z_score"][nulls]) < 1.2
    assert np.median(result.var["cluster_variance"]) < 0.001


class _KnownBaseline:
    """A baseline known without error: one unit, no variance."""

    n_units = 1

    def floats_per_gene(self, n_pairs, n_groups):
        return 1

    def __init__(self, n_cells):
        self._cells = np.arange(n_cells)

    def unit_rows(self, cells):
        return sp.csr_matrix(np.ones((self._cells[cells].size, 1)))

    def form(self, a, b, cols):
        return np.zeros(cols.size)

    def grouped_form(self, pairs, pair_unit, pair_group, n_groups, cols):
        return np.zeros(cols.size)


def test_cluster_scores_and_information_match_statsmodels():
    """U_c and I_c behind the cluster variance are the per-cell GLM scores
    and expected information statsmodels computes, summed by cluster."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(4)
    n, alpha = 300, 0.3
    base = np.exp(rng.normal(1.0, 0.3, n))
    clusters = rng.integers(0, 4, n)
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * base * np.exp(0.4 + 0.3 * (clusters - 1.5))))
    fit = _fit_offset_group(
        sp.csr_matrix(y[:, None].astype(np.float64)), lambda sl, cols: base[sl, None], np.array([alpha]),
        np.array([0]), _KnownBaseline(n), min_mu=1e-6, max_iter=100, tol=1e-12, block_cells=64, block_bytes=1e9,
        clusters=clusters,
    )
    model = sm.GLM(y, np.ones((n, 1)), family=sm.families.NegativeBinomial(alpha=alpha), offset=np.log(base))
    params = model.fit(tol=1e-12).params
    np.testing.assert_allclose(fit["lfc"][0], params[0], atol=1e-8)
    score = model.score_obs(params)[:, 0]
    info = np.abs(model.hessian_factor(params, observed=False))  # mu / (1 + alpha mu) per cell
    u_c = np.bincount(clusters, weights=score)
    i_c = np.bincount(clusters, weights=info)
    total = i_c.sum()
    np.testing.assert_allclose(fit["se"][0], 1 / np.sqrt(total), rtol=1e-6)
    np.testing.assert_allclose(fit["cluster_w2"][0], (i_c ** 2).sum() / total ** 2, rtol=1e-6)
    np.testing.assert_allclose(fit["cluster_excess"][0], (u_c ** 2).sum() - (total - (i_c ** 2).sum() / total),
                               rtol=1e-6)


def test_the_moment_estimate_pools_and_falls_back():
    excess, b, n = np.zeros((3, _TAU2_LEVELS.size, 4))
    excess[0], b[0], n[0] = [1.0, 2.0, -5.0, 0.3], [10.0, 10.0, 10.0, 1.0], [12, 12, 12, 3]
    tau2, pooled, own = _cluster_variance(excess, b, n)
    assert pooled == pytest.approx(max((1 + 2 - 5 + 0.3) / 31, 0))
    np.testing.assert_allclose(tau2[:3], [0.1, 0.2, 0.0])
    assert tau2[3] == pooled and own.tolist() == [True, True, True, False]
    zero, nan, own = _cluster_variance(*np.zeros((3, _TAU2_LEVELS.size, 2)))
    assert np.isnan(nan) and (zero == 0).all() and not own.any()


def test_each_gene_decides_by_its_own_tau2_which_effects_are_clear():
    """Fold changes far beyond the model's standard error are effects in a
    gene whose clusters agree, and noise in one whose clusters vary."""
    se, w2 = np.full(3, 0.05), np.full(3, 1 / 3)
    np.testing.assert_array_equal(_tau2_level(np.array([0.1, -0.5, 60.0]), se, w2), [0, 8, _TAU2_LEVELS.size - 1])
    assert _TAU2_LEVELS[7] < ((0.5 / 3) ** 2 - 0.05 ** 2) * 3 <= _TAU2_LEVELS[8]
    # Three genes with 12 perturbations. In the first, two have a clear effect
    # and guides of unequal strength. In the second, half pass for effects by
    # the model's standard error alone, as its clusters vary; the others, small
    # ones, happen to show no spread. In the third, eight have effects: too few
    # are left without them, so none is left out.
    excess, b, n = np.zeros((3, _TAU2_LEVELS.size, 3))
    b[0], n[0], excess[0] = [10.0, 6.0, 4.0], [10, 6, 4], [0.004, 0.0, 0.0]
    b[8], n[8], excess[8] = [2.0, 6.0, 0.0], [2, 6, 0], [0.32, 1.2, 0.0]
    b[10, 2], n[10, 2], excess[10, 2] = 8.0, 8, 0.8
    tau2, pooled, own = _cluster_variance(excess, b, n)
    np.testing.assert_allclose(tau2, [0.0004, 0.1, 0.8 / 12])
    assert own.all() and pooled == pytest.approx(0.004 / 20)


def test_missing_cluster_labels_among_perturbed_cells_are_refused(tmp_path):
    _clustered_screen(tmp_path / "s.h5ad", tau2=0.0, n_genes=10, n_ctrl=300)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata.obs.loc[adata.obs_names[-1], "guide"] = None
    adata.write(tmp_path / "m.h5ad")
    with pytest.raises(ValueError, match="missing for 1 tested cells"):
        _fit(tmp_path / "m.h5ad", tmp_path / "o.h5ad", cluster="guide")


def test_with_cluster_on_the_strata_tau2_leaves_out_the_baseline_variance(tmp_path):
    """Donors as strata and clusters, 30 controls each: every perturbed cell's
    baseline is its donor's, so each donor's score also carries that
    baseline's error, which tau^2 must not take for a cluster effect."""
    rng = np.random.default_rng(2)
    n_donors, n_ctrl, n_pert, per_donor, n_genes, alpha = 4, 30, 24, 25, 80, 0.3
    donor = np.concatenate([np.repeat(np.arange(n_donors), n_ctrl),
                            np.tile(np.repeat(np.arange(n_donors), per_donor), n_pert)])
    labels = ["control"] * (n_donors * n_ctrl) + [f"p{k}" for k in range(n_pert) for _ in range(n_donors * per_donor)]
    base = np.exp(rng.uniform(np.log(0.5), np.log(10), n_genes))
    mu = np.exp(rng.normal(0, 0.3, donor.size))[:, None] * base * np.exp(rng.normal(0, 0.4, (n_donors, n_genes))[donor])
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "donor": [f"d{d}" for d in donor]},
                       index=[f"c{i}" for i in range(donor.size)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(
        tmp_path / "d.h5ad")
    result = _fit(tmp_path / "d.h5ad", tmp_path / "o.h5ad", strata="donor", cluster="donor", dispersion=alpha)
    assert result.uns["cluster_variance_pooled"] < 0.005  # 0.02 when the baseline's error is left in
