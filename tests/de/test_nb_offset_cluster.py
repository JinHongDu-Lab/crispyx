"""nb_offset_test(cluster=...): a between-cluster variance of the fold
change, pooled over perturbations, added to the Wald variance."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.de.nb_offset import (
    _TAU2_LEVELS,
    _cluster_variance,
    _control_cluster_expectation,
    _control_cluster_sums,
    _control_cluster_table,
    _control_cluster_variance,
    _ControlClusters,
    _fit_offset_group,
    _offset_baseline,
    _tau2_level,
)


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


def _write_guide_screen(path, groups, *, n_genes=150, alpha=0.2, seed=0):
    """``groups``: (label, guide, cells, the guide's shift of every gene)."""
    rng = np.random.default_rng(seed)
    base = np.exp(rng.uniform(np.log(1), np.log(15), n_genes))
    cells = [size for _, _, size, _ in groups]
    depth = np.exp(rng.normal(0, 0.3, sum(cells)))
    mu = depth[:, None] * base * np.exp(np.repeat([shift for *_, shift in groups], cells, axis=0))
    obs = pd.DataFrame({"perturbation": np.repeat([label for label, *_ in groups], cells),
                        "guide": np.repeat([guide for _, guide, *_ in groups], cells)}).rename(index=str)
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)
    return depth


@pytest.mark.parametrize("tau2", [0.0, 0.03])
def test_tau2_comes_from_the_control_guides(tmp_path, tau2, monkeypatch):
    """Perturbations with one guide each, so none tells tau^2, beside a few
    whose two guides differ over every gene, as when they target different
    promoters: what those differ by is not the others' noise. A few doublets
    whose top guide is a control one, controls with a tested guide and cells
    without a label leave the control guides the controls'."""
    rng = np.random.default_rng(1)

    def shift(sd=0.0):
        return rng.normal(0, np.sqrt(tau2 + sd ** 2), 150)

    groups = [("control", f"ntc{g}", int(rng.integers(40, 200)), shift()) for g in range(60)]
    groups += [(f"null{k}", f"n{k}", 300, shift()) for k in range(30)]
    groups += [(f"two{k}", f"t{k}_{g}", 300, shift(0.3)) for k in range(12) for g in range(2)]
    groups += [("doublet", "ntc0", 60, shift()), ("control", "n0", 3, shift()), (None, "ntc1", 2000, shift())]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups)
    result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    assert result.uns["cluster_variance_from"] == "controls"
    assert result.uns["cluster_variance_pooled"] == pytest.approx(tau2, abs=0.004)
    nulls = result.obs_names.str.startswith("null")
    assert 0.75 < np.nanvar(result.layers["z_score"][nulls]) < 1.25
    # the controls' counts a few guides at a time, the larger guides' a block at a time, give the same
    monkeypatch.setattr("crispyx._core.budget.Budget.share", lambda self, fraction, item, floor=0.0: 8e5)
    again = _fit(tmp_path / "s.h5ad", tmp_path / "o2.h5ad", cluster="guide", size_factors=depth)
    np.testing.assert_allclose(again.var["cluster_variance"], result.var["cluster_variance"], rtol=1e-6)


def test_clusters_the_controls_share_or_lack_leave_tau2_to_the_perturbations(tmp_path):
    """Donors: also where only a perturbation found in few of them is tested,
    the others' controls hold no other tested cell but are no guides."""
    rng = np.random.default_rng(2)
    groups = [("control", f"d{d}", 200, np.zeros(150)) for d in range(12)]
    groups += [("few", "d0", 50, np.zeros(150)), ("few", "d1", 50, np.zeros(150))]
    groups += [(f"p{k}", f"d{d}", 25, rng.normal(0, 0.2, 150)) for k in range(12) for d in range(12)]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # donors are not guides: nothing to warn of
        result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    assert result.uns["cluster_variance_from"] == "perturbations"
    assert result.uns["cluster_variance_pooled"] == pytest.approx(0.04, abs=0.01)
    few = _fit(tmp_path / "s.h5ad", tmp_path / "f.h5ad", cluster="guide", size_factors=depth, perturbations=["few"])
    assert few.uns["cluster_variance_from"] == "perturbations"
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata.obs["guide"] = np.where(adata.obs["perturbation"] == "control", None, adata.obs["guide"].astype(str))
    adata.write(tmp_path / "m.h5ad")
    lacking = _fit(tmp_path / "m.h5ad", tmp_path / "m_o.h5ad", cluster="guide", size_factors=depth)
    np.testing.assert_allclose(lacking.var["cluster_variance"], result.var["cluster_variance"])


def test_too_few_control_guides_are_said_to_leave_tau2_to_the_perturbations(tmp_path):
    groups = [("control", f"ntc{g}", 200, np.zeros(150)) for g in range(6)]
    groups += [(f"p{k}", f"p{k}_{g}", 40, np.zeros(150)) for k in range(12) for g in range(2)]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups)
    with pytest.warns(UserWarning, match="worth 6.0 of equal size, fewer than the 10"):
        result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    assert result.uns["cluster_variance_from"] == "perturbations"
    with pytest.warns(UserWarning, match="covariates are given"):
        adata = ad.read_h5ad(tmp_path / "s.h5ad")
        adata.obs["lane"] = np.resize(["a", "b"], adata.n_obs)
        adata.write(tmp_path / "c.h5ad")
        _fit(tmp_path / "c.h5ad", tmp_path / "c_o.h5ad", cluster="guide", covariates=["lane"], size_factors=depth)


def test_the_control_guides_that_raise_tau2_are_named(tmp_path):
    """Two control guides shift the same genes: the result lists them first,
    with about the pooled tau^2 that a run without their cells gives."""
    shift = np.where(np.arange(150) < 50, 0.8, 0.0)
    groups = [("control", f"ntc{g}", 120, shift if g in (4, 9) else np.zeros(150)) for g in range(30)]
    groups += [(f"p{k}", f"p{k}", 60, np.zeros(150)) for k in range(3)]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups)
    result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    table, pooled = result.uns["cluster_variance_controls"], result.uns["cluster_variance_pooled"]
    assert set(table.index[:2]) == {"ntc4", "ntc9"} and len(table) == 30
    assert (table["n_cells"] == 120).all()
    assert table["tau2"].iloc[:2].min() > 20 * table["tau2"].iloc[2:].abs().max()
    assert np.average(table["tau2"]) == pytest.approx(pooled, rel=0.05)  # guides of equal size
    obs = ad.read_h5ad(tmp_path / "s.h5ad", backed="r").obs
    for left_out, expected in ((table.index[:1], table["pooled_without"].iloc[0]), (table.index[:2], 0.0)):
        keep = ~obs["guide"].isin(left_out).to_numpy()
        again = _fit(tmp_path / "s.h5ad", tmp_path / "again.h5ad", cluster="guide", size_factors=depth, cell_mask=keep)
        assert again.uns["cluster_variance_pooled"] == pytest.approx(expected, abs=0.1 * pooled)


def test_control_guides_that_each_bring_tau2_to_zero_are_still_ranked():
    excess, names = np.array([3.0, 10.0, -5.0, -6.0]), np.array(list("ABCD"))
    table = _control_cluster_table(excess, np.ones(4), np.ones(4, bool), np.full(4, 50), names)
    assert list(table.index) == ["B", "A", "C", "D"]
    assert list(table["tau2"]) == [10.0, 3.0, -5.0, -6.0] and (table["pooled_without"] >= 0).all()


def _write_lanes(path, lanes, *, n_genes=300, seed=0):
    """``lanes``: for each, its guides' shifts of every gene; 150 cells a guide, sparse counts."""
    rng = np.random.default_rng(seed)
    rows = [(f"l{k}_{g}", f"l{k}", shift) for k, guides in enumerate(lanes) for g, shift in enumerate(guides)]
    obs = pd.DataFrame({"perturbation": "control", "guide": np.repeat([g for g, *_ in rows], 150),
                        "lane": np.repeat([lane for _, lane, _ in rows], 150)})
    shifts = np.repeat([shift for *_, shift in rows], 150)
    obs = pd.concat([obs, pd.DataFrame({"perturbation": "p", "guide": "p", "lane": "l0"}, index=range(50))]).reset_index(drop=True)
    mu = np.exp(rng.uniform(np.log(0.2), np.log(3), n_genes)) * np.exp(np.r_[shifts, np.zeros(50)])[:, None]
    ad.AnnData(sp.csr_matrix(rng.negative_binomial(5, 5 / (5 + mu)).astype(np.float32)), obs=obs.rename(index=str)).write(path)
    return np.ones(len(obs))


def test_the_control_guides_own_tau2_does_not_depend_on_their_lanes_size(tmp_path):
    """No guide has an effect: 30 share a lane, 18 lie in three lanes of six."""
    means = []
    for seed in range(4):
        ones = _write_lanes(tmp_path / "s.h5ad", [[0.0] * 30] + [[0.0] * 6] * 3, seed=seed)
        result = _fit(tmp_path / "s.h5ad", tmp_path / f"o{seed}.h5ad", cluster="guide", strata="lane", size_factors=ones)
        table = result.uns["cluster_variance_controls"]
        assert len(table) == 48
        large = table.index.str.startswith("l0")
        means.append([table["tau2"][large].mean(), table["tau2"][~large].mean()])
    np.testing.assert_allclose(np.mean(means, axis=0), 0.0, atol=6e-4)


def test_control_guides_that_cannot_be_told_from_their_lane_mates_are_not_judged(tmp_path):
    """One of two guides in a lane has an effect: the other's residual is its mirror image."""
    ones = _write_lanes(tmp_path / "s.h5ad", [[0.0] * 20, [0.5, 0.0], [0.0] * 2])
    table = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", strata="lane",
                 size_factors=ones).uns["cluster_variance_controls"]
    assert len(table) == 24 and table.index[:20].str.startswith("l0").all()
    assert table[["tau2", "pooled_without"]].iloc[:20].notna().all(axis=None)
    assert table[["tau2", "pooled_without"]].iloc[20:].isna().all(axis=None) and (table["n_cells"] == 150).all()


def test_a_control_guide_of_most_of_the_cells_is_warned_of(tmp_path):
    shift = np.where(np.arange(150) < 50, 0.5, 0.0)
    groups = [("control", "large", 2500, shift)] + [("control", f"ntc{g}", 60, np.zeros(150)) for g in range(40)]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups + [("p", "p", 60, np.zeros(150))])
    with pytest.warns(UserWarning, match="no control cluster of obs\\['guide'\\] can be told from the others"):
        result = _fit(tmp_path / "s.h5ad", tmp_path / "o.h5ad", cluster="guide", size_factors=depth)
    table = result.uns["cluster_variance_controls"]
    assert len(table) == 41 and table["tau2"].isna().all() and table.loc["large", "n_cells"] == 2500


def _control_tau2(guide, strata, mean, tau2, *, n_genes=600, alpha=0.3):
    """The control clusters' moment estimate over simulated controls, the
    shrunk ones, and the clusters' effective number."""
    rng = np.random.default_rng(0)
    n, n_strata = guide.size, strata.max() + 1
    s = np.exp(rng.normal(0, 0.4, n))
    shift = np.vstack([rng.normal(0, np.sqrt(tau2), (guide.max() + 1, n_genes)), np.zeros(n_genes)])  # -1: no guide
    base = np.exp(rng.uniform(*np.log(mean), n_genes)) * np.exp(rng.normal(0, 0.3, (n_strata, n_genes)))
    mu = s[:, None] * base[strata] * np.exp(shift[guide])
    y = sp.csr_matrix(rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(float))
    baseline = _offset_baseline([(np.arange(n), y)], s, strata, n_strata, n_genes, dispersion=alpha, shrink=False)
    design = _ControlClusters(guide, strata, s, n_strata)
    sums = np.zeros((4, n_genes))
    for c, weight in enumerate(design.weight):
        cells = np.flatnonzero(guide == c)
        part = _control_cluster_sums([(y[cells], s[cells], strata[cells])], baseline, block_cells=300)
        sums += part * np.array([weight, weight ** 2, weight ** 2, weight ** 2])[:, None]
    offset, b, _ = _control_cluster_expectation(design, baseline)
    excess = sums[0] - offset
    return excess / b, _control_cluster_variance(excess, b, *sums[1:]), design.effective


_GUIDES = np.random.default_rng(1).integers(0, 20, 2400)


@pytest.mark.parametrize("guide, strata, mean, effective", [
    (_GUIDES, np.repeat(np.arange(60), 40), (4, 12), 20),
    (_GUIDES, np.repeat(np.arange(600), 4), (0.05, 1), 20),  # few controls a stratum: the prior holds the baseline
    (np.repeat(np.arange(20), [1000] + [100] * 19), np.zeros(2900, int), (1, 10), 14.6),  # a guide of a third of them
    (np.r_[_GUIDES, np.full(2400, -1)], np.tile(np.arange(5), 960), (1, 10), 20),  # half of them of no known guide
], ids=["strata", "small strata", "a large guide", "no guide"])
def test_tau2_from_the_control_guides_is_unbiased(guide, strata, mean, effective):
    """The baseline is fitted to the very cells, which takes a part of every
    guide's score: more where strata are small or a guide large."""
    for tau2 in (0.0, 0.05):
        _, (shrunk, pooled), found = _control_tau2(guide, strata, mean, tau2)
        assert found == pytest.approx(effective, rel=0.05)
        assert pooled == pytest.approx(tau2, abs=0.001 if tau2 == 0 else 0.005)
        assert np.median(shrunk) == pytest.approx(tau2, abs=0.001 if tau2 == 0 else 0.006)


def test_the_genes_estimates_are_shrunk_by_their_noise():
    raw, (shrunk, _), _ = _control_tau2(_GUIDES, np.repeat(np.arange(60), 40), (4, 12), 0.05)
    assert np.std(shrunk) < 0.35 * np.std(raw)  # one tau^2 for all: the estimates' spread, a third of it, is noise


def test_clusters_of_one_cell_do_not_count_as_noise():
    """Clones, or guides by donor: many hold one cell. They tell nothing of
    tau^2, and the genes that vary most keep theirs all the same."""
    guide = np.r_[np.repeat(np.arange(30), 100), np.arange(30, 2030)]
    truth = np.where(np.arange(600) < 60, 0.03, 0.001)
    _, (shrunk, _), effective = _control_tau2(guide, np.zeros(guide.size, int), (1, 10), truth)
    assert effective == pytest.approx(30, rel=0.05)
    assert shrunk[:60].mean() == pytest.approx(0.03, rel=0.15)
    assert shrunk[60:].mean() == pytest.approx(0.001, abs=0.0005)


@pytest.mark.parametrize("guide, strata", [
    (np.repeat(np.arange(20), 100), np.repeat(np.arange(20), 100)),  # each guide in a stratum of its own
    (np.r_[np.zeros(3000, int), np.arange(1, 12)], np.zeros(3011, int)),  # one group and a few stray cells
])
def test_control_guides_that_cannot_tell_tau2_do_not_count(guide, strata):
    assert _ControlClusters(guide, strata, np.ones(guide.size), strata.max() + 1).effective < 2


def test_genes_whose_guides_vary_more_keep_their_own_tau2():
    rng = np.random.default_rng(3)
    truth = np.where(np.arange(2000) < 200, 0.2, 0.002)
    info = rng.uniform(20, 200, (100, 1)) * np.ones(2000)
    excess = info * (1 + truth * info) * rng.chisquare(1, info.shape) - info
    tau2, _ = _control_cluster_variance(*(x.sum(axis=0) for x in (excess, info ** 2, info ** 2, info ** 3, info ** 4)))
    assert 0.17 < tau2[:200].mean() < 0.23 and tau2[200:].mean() < 0.01


def test_one_gene_that_varies_far_more_leaves_the_others_shrunk():
    rng = np.random.default_rng(5)
    truth = np.where(np.arange(2000) < 1, 5.0, 0.02)
    info = np.full((20, 2000), 200.0)
    excess = info * (1 + truth * info) * rng.chisquare(1, info.shape) - info
    sums = [x.sum(axis=0) for x in (excess, info ** 2, info ** 2, info ** 3, info ** 4)]
    tau2, _ = _control_cluster_variance(*sums)
    assert tau2[0] == pytest.approx(sums[0][0] / sums[1][0])  # its own estimate, not pulled to the others'
    others = tau2[1:]
    assert np.median(others) == pytest.approx(0.02, rel=0.1)
    assert np.mean((others < 0.01) | (others > 0.04)) < 0.02  # a gene's own estimate from 20 guides is, in one of ten


def test_a_gene_that_dominates_the_pooled_tau2_keeps_its_own():
    """Its share of the information sets the noise the genes are first held
    against, wide enough to hide it."""
    info = np.r_[12000.0, np.full(2000, 100.0)] * np.ones((10, 1))
    truth = np.r_[1.0, np.full(2000, 0.01)]
    excess = info * (1 + truth * info) - info  # each cluster at its expectation
    tau2, pooled = _control_cluster_variance(
        *(x.sum(axis=0) for x in (excess, info ** 2, info ** 2, info ** 3, info ** 4)))
    assert pooled > 0.8
    np.testing.assert_allclose(tau2, truth, rtol=1e-6)


def test_chance_counts_in_one_guide_are_not_taken_for_a_large_tau2():
    """Genes with 4 to 40 counts in all the controls together."""
    guide = np.repeat(np.arange(20), 100)
    raw, (shrunk, _), _ = _control_tau2(guide, np.zeros(2000, int), (0.002, 0.02), 0.01, n_genes=4000)
    assert np.mean(raw > 0.5) > 0.1
    assert np.mean(shrunk > 0.5) < 0.004


def test_dense_float16_counts_give_the_same_tau2(tmp_path):
    rng = np.random.default_rng(6)
    groups = [("control", f"ntc{g}", 40, rng.normal(0, 0.2, 150)) for g in range(15)]
    groups += [(f"p{k}", f"p{k}", 40, np.zeros(150)) for k in range(3)]
    depth = _write_guide_screen(tmp_path / "s.h5ad", groups)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata.X = adata.X.toarray().astype(np.float16)
    adata.write(tmp_path / "dense.h5ad")
    sparse, dense = (
        _fit(tmp_path / f"{name}.h5ad", tmp_path / f"{name}_o.h5ad", cluster="guide", size_factors=depth)
        for name in ("s", "dense")
    )
    assert dense.uns["cluster_variance_from"] == "controls"
    np.testing.assert_allclose(dense.var["cluster_variance"], sparse.var["cluster_variance"], rtol=1e-6)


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
