"""tl.nb_offset_test: each perturbation on its own cells, the controls as a
fixed per-stratum baseline."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.optimize import minimize

import crispyx as cx
import crispyx._core.budget as cxm__core_budget
import crispyx.de.nb_glm as cxm_de_nb_glm
import crispyx.de.nb_offset as cxm_de_nb_offset
import crispyx.io.backed as cxm_io_backed
import crispyx.io.subset as cxm_io_subset
from crispyx._core.checkpoint import reuse_mismatch, run_fingerprint
from crispyx.de.nb_offset import _design_baseline, _DesignVariance, _offset_baseline, _StrataVariance

NO_FILTERS = dict(min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0, min_total_count=0)


def _screen(path: Path, *, n_ctrl=3000, n_strata=6, n_pert=10, cells_per=30, n_genes=60, alpha=0.3, seed=1,
            zero_stratum_gene=None):
    """Controls spread over strata with stratum effects, small perturbations
    with planted effects on the first 20 genes; returns the true betas and
    the per-gene base means."""
    rng = np.random.default_rng(seed)
    strata = np.concatenate([rng.integers(0, n_strata, n_ctrl), rng.integers(0, n_strata, n_pert * cells_per)])
    labels = np.array(["control"] * n_ctrl + [f"p{k}" for k in range(n_pert) for _ in range(cells_per)])
    n = labels.size
    depth = np.exp(rng.normal(0, 0.4, n))
    base = np.exp(rng.uniform(np.log(0.05), np.log(20), n_genes))
    stratum_effect = rng.normal(0, 0.5, (n_strata, n_genes))
    beta = np.zeros((n_pert, n_genes))
    planted = min(20, n_genes)
    beta[:, :planted] = rng.normal(0, 1.0, (n_pert, planted))
    pert = np.full(n, -1)
    pert[n_ctrl:] = np.repeat(np.arange(n_pert), cells_per)
    effect = np.where(pert[:, None] >= 0, beta[np.maximum(pert, 0)], 0.0)
    mu = depth[:, None] * base[None, :] * np.exp(stratum_effect[strata] + effect)
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    if zero_stratum_gene is not None:
        stratum, gene = zero_stratum_gene
        counts[(strata == stratum) & (labels == "control"), gene] = 0
        counts[(strata == stratum) & (labels == "p0"), gene] = 5
    obs = pd.DataFrame({"perturbation": labels, "stratum": [f"s{b}" for b in strata]},
                       index=[f"c{i}" for i in range(n)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)
    return beta, base


def _run(path, out, **kwargs):
    return ad.read_h5ad(cx.tl.nb_offset_test(
        path, perturbation_column="perturbation", control_label="control", output_path=out, verbose=False,
        force=True, **kwargs,
    ).result_path)


def test_agrees_with_the_joint_cell_glm_with_a_stratum_covariate(tmp_path):
    beta, base = _screen(tmp_path / "s.h5ad")
    offset = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", strata="stratum", lfc_base="ln", **NO_FILTERS)
    joint = ad.read_h5ad(cx.nb_glm_test(
        tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", covariates=["stratum"],
        dispersion=0.3, lfc_base="ln", output_path=tmp_path / "glm.h5ad", n_jobs=1, verbose=False, **NO_FILTERS,
    ).result_path)
    well = (base >= 0.5)[None, :] & np.isfinite(offset.X) & np.isfinite(joint.X)
    assert np.median(np.abs(offset.X - joint.X)[well]) < 0.05
    ratio = (offset.layers["standard_error"] / joint.layers["standard_error"])[well]
    assert 0.9 < np.median(ratio) < 1.1
    # the planted effects are recovered
    planted = well[:, :20]
    assert np.corrcoef(offset.X[:, :20][planted], beta[:, :20][planted])[0, 1] > 0.9
    # the control-only dispersion is near the truth on well-expressed genes
    assert 0.2 < np.median(offset.layers["dispersion"][0][base >= 0.5]) < 0.45
    assert offset.uns["method"] == "nb_offset" and offset.uns["n_strata"] == 6
    assert offset.layers["converged"][np.isfinite(offset.X)].all()
    assert (offset.obs["n_genes_tested"] > 50).all()


def test_one_stratum_matches_the_two_group_fit_at_a_fixed_dispersion(tmp_path):
    _screen(tmp_path / "s.h5ad", n_strata=1)
    offset = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", dispersion=0.3, lfc_base="ln", **NO_FILTERS)
    two = ad.read_h5ad(cx.nb_glm_test(
        tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", dispersion=0.3,
        lfc_base="ln", output_path=tmp_path / "glm.h5ad", verbose=False, **NO_FILTERS,
    ).result_path)
    ok = np.isfinite(offset.X) & np.isfinite(two.X)
    assert np.median(np.abs(offset.X - two.X)[ok]) < 0.05
    assert offset.uns["dispersion_source"] == "given"
    np.testing.assert_allclose(offset.layers["dispersion"], 0.3)


def test_a_stratum_without_control_counts_of_a_gene_does_not_send_beta_to_the_bound(tmp_path):
    _screen(tmp_path / "s.h5ad", zero_stratum_gene=(2, 30))
    offset = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", strata="stratum", lfc_base="ln", **NO_FILTERS)
    value = offset.X[0, 30]
    assert np.isfinite(value) and value < 10  # the prior keeps the baseline above zero
    se = offset.layers["standard_error"]
    assert np.isfinite(se[0, 30]) and se[0, 30] < 5 * np.nanmedian(se[:, 30])  # and its variance finite


def test_cells_of_strata_without_controls_are_left_out(tmp_path):
    _screen(tmp_path / "s.h5ad")
    obs = cx.load_obs(tmp_path / "s.h5ad")
    obs["stratum"] = obs["stratum"].astype(str)
    obs.loc[obs["perturbation"] == "p1", "stratum"] = "orphan"          # all of p1 in a stratum with no control
    obs.loc[(obs["perturbation"] == "p2").to_numpy() & (np.arange(len(obs)) % 2 == 0), "stratum"] = "orphan"
    cx.write_obs(tmp_path / "s.h5ad", obs)
    with pytest.warns(UserWarning, match="no control cell"):
        result = cx.tl.nb_offset_test(
            tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", strata="stratum",
            output_path=tmp_path / "off.h5ad", verbose=False, **NO_FILTERS,
        )
    got = ad.read_h5ad(result.result_path)
    assert np.isnan(got.X[got.obs_names.get_loc("p1")]).all()
    assert np.isfinite(got.X[got.obs_names.get_loc("p2")]).sum() > 40
    # the filters and pts describe the fitted cells, not the ones left out
    counts = ad.read_h5ad(tmp_path / "s.h5ad").X.toarray()
    fitted = ((obs["perturbation"] == "p2") & (obs["stratum"] != "orphan")).to_numpy()
    np.testing.assert_allclose(got.layers["pts"][got.obs_names.get_loc("p2")], (counts[fitted] > 0).mean(axis=0),
                               rtol=1e-6)


def test_a_csc_file_is_warned_about(tmp_path):
    _screen(tmp_path / "s.h5ad", n_ctrl=300, n_pert=3)
    a = ad.read_h5ad(tmp_path / "s.h5ad")
    ad.AnnData(sp.csc_matrix(a.X), obs=a.obs, var=a.var).write(tmp_path / "csc.h5ad")
    with pytest.warns(UserWarning, match="CSC format"):
        result = cx.tl.nb_offset_test(
            tmp_path / "csc.h5ad", perturbation_column="perturbation", control_label="control", strata="stratum",
            output_path=tmp_path / "off.h5ad", verbose=False, **NO_FILTERS,
        )
    assert np.isfinite(ad.read_h5ad(result.result_path).X).any()


def test_the_sorting_step_is_printed(tmp_path, monkeypatch, capsys):

    _screen(tmp_path / "s.h5ad", n_ctrl=300, n_pert=3)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    cx.tl.nb_offset_test(tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control",
                         strata="stratum", output_path=tmp_path / "off.h5ad", **NO_FILTERS)
    out = capsys.readouterr().out
    assert "[cx] nb_offset_test: the cells of each perturbation are scattered through s.h5ad" in out
    assert "[cx] sort_by_perturbation: Saving → " in out and (tmp_path / "s_sorted.h5ad").exists()


def test_result_is_independent_of_the_cell_block_size(tmp_path):
    _screen(tmp_path / "s.h5ad", n_pert=3, cells_per=200)
    big = _run(tmp_path / "s.h5ad", tmp_path / "a.h5ad", strata="stratum", **NO_FILTERS)
    small = _run(tmp_path / "s.h5ad", tmp_path / "b.h5ad", strata="stratum", memory_limit_gb=1e-5, **NO_FILTERS)
    np.testing.assert_allclose(big.X, small.X, rtol=1e-8, atol=1e-10, equal_nan=True)


def test_log2_layers_and_shrink_lfc_on_the_result(tmp_path):
    _screen(tmp_path / "s.h5ad")
    result = cx.tl.nb_offset_test(
        tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", strata="stratum",
        output_path=tmp_path / "off.h5ad", verbose=False,
    )
    got = ad.read_h5ad(result.result_path)
    # the standard errors are in X's base, and the result keeps no ln-scale copies
    np.testing.assert_allclose(got.layers["z_score"], got.X / got.layers["standard_error"], rtol=1e-6,
                               equal_nan=True)
    assert not {"logfoldchange_raw_ln", "standard_error_ln"} & set(got.layers)
    assert result.method == "nb_offset" and result["p0"].logfoldchanges.shape == (60,)
    shrunk = ad.read_h5ad(cx.shrink_lfc(result.result_path, verbose=False).result_path)
    finite = np.isfinite(got.X)
    assert np.isfinite(shrunk.X[finite]).all()
    assert (np.abs(shrunk.X[finite]) <= np.abs(got.X[finite]) + 1e-9).all()
    with pytest.raises(ValueError, match="method='full'"):
        cx.shrink_lfc(result.result_path, method="full", verbose=False)


def test_a_result_of_in_memory_data_names_no_file_of_counts(tmp_path):
    """The scratch copy an in-memory AnnData is read from is removed when the
    call returns, so the result does not name it: it shipped an absolute
    temporary path."""
    _screen(tmp_path / "s.h5ad", n_pert=2, n_genes=12)
    from_file = _run(tmp_path / "s.h5ad", tmp_path / "file.h5ad", strata="stratum")
    assert from_file.uns["original_dataset_path"] == "s.h5ad"
    from_memory = _run(ad.read_h5ad(tmp_path / "s.h5ad"), tmp_path / "memory.h5ad", strata="stratum")
    assert "original_dataset_path" not in from_memory.uns
    np.testing.assert_array_equal(from_memory.X, from_file.X)


def test_given_dispersion_per_gene_and_bad_shapes(tmp_path):
    _screen(tmp_path / "s.h5ad", n_genes=12)
    alpha = np.linspace(0.1, 0.5, 12)
    got = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", dispersion=alpha, **NO_FILTERS)
    np.testing.assert_allclose(got.layers["dispersion"][3], alpha)
    with pytest.raises(ValueError, match="expected one value or"):
        _run(tmp_path / "s.h5ad", tmp_path / "x.h5ad", dispersion=alpha[:5])
    with pytest.raises(ValueError, match="positive and finite"):
        _run(tmp_path / "s.h5ad", tmp_path / "x.h5ad", dispersion=-1.0)
    with pytest.raises(KeyError, match="'nope'"):
        _run(tmp_path / "s.h5ad", tmp_path / "x.h5ad", strata="nope")


def test_an_existing_result_is_reused(tmp_path):
    _screen(tmp_path / "s.h5ad", n_genes=12)
    kwargs = dict(perturbation_column="perturbation", control_label="control", strata="stratum",
                  output_path=tmp_path / "off.h5ad", verbose=False)
    first = cx.tl.nb_offset_test(tmp_path / "s.h5ad", **kwargs)
    mtime = first.result_path.stat().st_mtime_ns
    again = cx.tl.nb_offset_test(tmp_path / "s.h5ad", **kwargs)
    assert again.result_path.stat().st_mtime_ns == mtime
    assert cx.tl.nb_offset_test(tmp_path / "s.h5ad", force=True, **kwargs).result_path.stat().st_mtime_ns != mtime


def test_an_empty_selection_writes_an_empty_result_for_every_test(tmp_path):
    _screen(tmp_path / "s.h5ad", n_genes=12, n_pert=2)
    log = cx.pp.normalize_total_log1p(tmp_path / "s.h5ad", output_path=tmp_path / "log.h5ad", verbose=False)
    calls = [
        (cx.nb_glm_test, tmp_path / "s.h5ad", {}),
        (cx.tl.nb_offset_test, tmp_path / "s.h5ad", {"strata": "stratum"}),
        (cx.t_test, log.filename, {}),
        (cx.wilcoxon_test, log.filename, {}),
        (cx.wilcoxon_test, log.filename, {"batch_column": "stratum"}),
    ]
    for i, (fn, path, kwargs) in enumerate(calls):
        result = fn(path, perturbation_column="perturbation", control_label="control", perturbations=[],
                    output_path=tmp_path / f"empty{i}.h5ad", verbose=False, **kwargs)
        assert len(result) == 0 and np.asarray(result.pvalues).shape == (0, 12)
        assert ad.read_h5ad(result.result_path).shape == (0, 12)
    # a file with nothing but controls still raises when no selection is given
    obs = cx.load_obs(tmp_path / "s.h5ad")
    obs["perturbation"] = "control"
    cx.write_obs(tmp_path / "s.h5ad", obs)
    with pytest.raises(ValueError, match="No perturbation groups"):
        cx.nb_glm_test(tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control",
                       output_path=tmp_path / "none.h5ad", verbose=False)


def _units(path: Path, *, n_ctrl=1500, n_strata=8, n_pert=8, units_per=12, n_genes=50, alpha=0.2, seed=5):
    """Pseudo-bulk-like units: a stratum and a continuous covariate (log cells
    per unit) shape every unit's mean; the controls are many, the
    perturbations few units each."""
    rng = np.random.default_rng(seed)
    n = n_ctrl + n_pert * units_per
    strata = rng.integers(0, n_strata, n)
    logn = rng.normal(1.0, 0.3, n)
    labels = np.array(["control"] * n_ctrl + [f"p{k}" for k in range(n_pert) for _ in range(units_per)])
    base = np.exp(rng.uniform(np.log(1), np.log(50), n_genes))
    stratum_effect = rng.normal(0, 0.4, (n_strata, n_genes))
    slope = rng.normal(0.8, 0.2, n_genes)
    beta = np.zeros((n_pert, n_genes))
    beta[:, :15] = rng.normal(0, 0.8, (n_pert, 15))
    pert = np.full(n, -1)
    pert[n_ctrl:] = np.repeat(np.arange(n_pert), units_per)
    effect = np.where(pert[:, None] >= 0, beta[np.maximum(pert, 0)], 0.0)
    mu = base[None, :] * np.exp(stratum_effect[strata] + slope[None, :] * (logn[:, None] - 1.0) + effect)
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "stratum": [f"s{b}" for b in strata], "logn": logn},
                       index=[f"u{i}" for i in range(n)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)
    return beta


def test_covariates_fit_the_controls_once_and_agree_with_the_joint_glm(tmp_path):
    beta = _units(tmp_path / "u.h5ad")
    offset = _run(tmp_path / "u.h5ad", tmp_path / "off.h5ad", covariates=["stratum", "logn"], dispersion=0.2,
                  lfc_base="ln", min_mu=0.5, **NO_FILTERS)
    joint = ad.read_h5ad(cx.nb_glm_test(
        tmp_path / "u.h5ad", perturbation_column="perturbation", control_label="control",
        covariates=["stratum", "logn"], dispersion=0.2, lfc_base="ln", min_mu=0.5,
        output_path=tmp_path / "glm.h5ad", n_jobs=1, verbose=False, **NO_FILTERS,
    ).result_path)
    ok = np.isfinite(offset.X) & np.isfinite(joint.X)
    assert ok.mean() > 0.95
    assert np.median(np.abs(offset.X - joint.X)[ok]) < 0.05
    assert 0.9 < np.median((offset.layers["standard_error"] / joint.layers["standard_error"])[ok]) < 1.1
    assert np.corrcoef(offset.X[:, :15][ok[:, :15]], beta[:, :15][ok[:, :15]])[0, 1] > 0.9
    assert list(offset.uns["covariates"]) == ["stratum", "logn"] and offset.uns["strata"] == ""
    # the dispersion estimated from the controls alone is near the truth
    estimated = _run(tmp_path / "u.h5ad", tmp_path / "est.h5ad", covariates=["stratum", "logn"], min_mu=0.5,
                     **NO_FILTERS)
    assert 0.1 < np.median(estimated.layers["dispersion"][0]) < 0.4
    assert estimated.uns["dispersion_source"] == "controls"


def test_covariate_levels_without_controls_drop_their_cells_and_both_designs_raise(tmp_path):
    _units(tmp_path / "u.h5ad")
    obs = cx.load_obs(tmp_path / "u.h5ad")
    obs["stratum"] = obs["stratum"].astype(str)
    obs.loc[obs["perturbation"] == "p1", "stratum"] = "orphan"
    cx.write_obs(tmp_path / "u.h5ad", obs)
    with pytest.warns(UserWarning, match="no control cell"):
        result = cx.tl.nb_offset_test(
            tmp_path / "u.h5ad", perturbation_column="perturbation", control_label="control",
            covariates=["stratum", "logn"], output_path=tmp_path / "off.h5ad", verbose=False, **NO_FILTERS,
        )
    got = ad.read_h5ad(result.result_path)
    assert np.isnan(got.X[got.obs_names.get_loc("p1")]).all()
    assert np.isfinite(got.X[got.obs_names.get_loc("p0")]).sum() > 40
    with pytest.raises(ValueError, match="not both"):
        cx.tl.nb_offset_test(tmp_path / "u.h5ad", perturbation_column="perturbation", control_label="control",
                             strata="stratum", covariates=["logn"], output_path=tmp_path / "x.h5ad", verbose=False)


@pytest.mark.parametrize("column, kwargs", [
    ("stratum", dict(strata="stratum")),
    ("stratum", dict(covariates=["stratum", "logn"], dispersion=0.2)),
    ("logn", dict(covariates=["stratum", "logn"], dispersion=0.2)),
], ids=["strata", "categorical covariate", "numeric covariate"])
def test_a_used_cell_without_a_value_raises_and_an_unused_one_is_ignored(tmp_path, column, kwargs):
    """The same error on pandas 2 and 3 (whose ``astype(str)`` keeps NaN) for a
    control without a stratum or covariate; a cell the test does not use may
    lack one, and the result is as if it had one."""
    path = tmp_path / "u.h5ad"
    _units(path)
    obs = cx.load_obs(path)
    obs.loc[obs.index[0], column] = np.nan  # a control
    cx.write_obs(path, obs)
    with pytest.raises(ValueError, match=rf"obs\['{column}'\] is missing for 1 cells used as controls or tested"):
        _run(path, tmp_path / "x.h5ad", **kwargs, **NO_FILTERS)
    obs.loc[obs.index[0], "perturbation"] = np.nan  # the same cell, now in no group
    cx.write_obs(path, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nor is it a perturbed cell without a baseline
        got = _run(path, tmp_path / "off.h5ad", **kwargs, **NO_FILTERS)
    obs.loc[obs.index[0], column] = obs.loc[obs.index[1], column]
    cx.write_obs(path, obs)
    want = _run(path, tmp_path / "want.h5ad", **kwargs, **NO_FILTERS)
    np.testing.assert_allclose(got.X, want.X, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert got.uns["n_strata"] == want.uns["n_strata"]  # no stratum of its own


def test_only_a_tested_cell_needs_a_cluster(tmp_path):
    """A cell no comparison reads -- of a perturbation left out of
    ``perturbations``, or without a label -- may lack a cluster, and the
    result is as if it had one; a tested cell may not."""
    path = tmp_path / "u.h5ad"
    _units(path)
    obs = cx.load_obs(path)
    cell = obs.index[obs["perturbation"] == "p0"][0]
    obs.loc[cell, "stratum"] = np.nan
    cx.write_obs(path, obs)
    kwargs = dict(cluster="stratum", dispersion=0.3, **NO_FILTERS)
    with pytest.raises(ValueError, match=r"obs\['stratum'\] is missing for 1 tested cells"):
        _run(path, tmp_path / "x.h5ad", **kwargs)
    assert list(_run(path, tmp_path / "untested.h5ad", perturbations=["p1"], **kwargs).obs_names) == ["p1"]
    obs.loc[cell, "perturbation"] = np.nan  # in no group
    cx.write_obs(path, obs)
    got = _run(path, tmp_path / "got.h5ad", **kwargs)
    obs.loc[cell, "stratum"] = "s0"
    cx.write_obs(path, obs)
    want = _run(path, tmp_path / "want.h5ad", **kwargs)
    np.testing.assert_allclose(got.X, want.X, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert got.obs["n_clusters"].tolist() == want.obs["n_clusters"].tolist()


def test_nb_glm_covariate_path_reports_its_fits_and_timing(tmp_path, capsys):
    _units(tmp_path / "u.h5ad", n_ctrl=300, n_pert=4, units_per=10, n_genes=20)
    cx.nb_glm_test(
        tmp_path / "u.h5ad", perturbation_column="perturbation", control_label="control", covariates=["stratum"],
        targets_per_fit=2, dispersion=0.2, output_path=tmp_path / "glm.h5ad", verbose=True, n_jobs=1, **NO_FILTERS,
    )
    out = capsys.readouterr().out
    assert "2 fits of up to 2 perturbation(s) with the 300 controls" in out
    assert "first fit took" in out and "1 more with 1 worker(s)" in out


def test_the_dispersion_is_unbiased_over_many_small_strata():
    """The residuals are about each stratum's own baseline, which costs a
    degree of freedom per stratum: subtracting the full Poisson term biased
    alpha down by 1/n_b, to the floor over hundreds of two-cell strata."""

    rng = np.random.default_rng(3)
    alpha, n_genes = 0.3, 400
    for n_strata, per_stratum in ((300, 2), (200, 3), (6, 500)):
        n = n_strata * per_stratum
        strata = np.repeat(np.arange(n_strata), per_stratum)
        s = np.exp(rng.normal(0, 0.4, n))
        base = np.exp(rng.uniform(np.log(1), np.log(20), n_genes))
        mu = s[:, None] * base[None, :] * np.exp(rng.normal(0, 0.5, (n_strata, n_genes))[strata])
        y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float64)
        baseline = _offset_baseline(
            iter([(np.arange(n), sp.csr_matrix(y))]), s, strata, n_strata, n_genes, dispersion=None, shrink=True,
        )
        assert 0.2 < np.median(baseline.dispersion_raw) < 0.4, (n_strata, per_stratum)
    # a stratum of one control contributes nothing: alone, no dispersion is estimable
    baseline = _offset_baseline(
        iter([(np.arange(3), sp.csr_matrix(y[:3]))]), s[:3], np.arange(3), 3, n_genes, dispersion=None, shrink=True,
    )
    assert np.isnan(baseline.dispersion_raw).all()


def test_a_selection_of_only_the_control_raises(tmp_path):
    _screen(tmp_path / "s.h5ad", n_genes=12, n_pert=2)
    for fn in (cx.nb_glm_test, cx.tl.nb_offset_test):
        with pytest.raises(ValueError, match="No perturbation groups"):
            fn(tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control",
               perturbations=["control"], output_path=tmp_path / "x.h5ad", verbose=False)


class _RecordingBacked:
    """A backed AnnData whose ``X`` records how each read indexes it."""

    def __init__(self, backed, keys: list):
        self._backed, self._keys = backed, keys

    def __getattr__(self, name):
        return getattr(self._backed, name)

    @property
    def X(self):
        inner, keys = self._backed.X, self._keys

        class _Proxy:
            def __getitem__(self, key):
                keys.append(key)
                return inner[key]

            def __getattr__(self, name):
                return getattr(inner, name)

        return _Proxy()


def test_a_sorted_input_is_read_one_slice_per_group(tmp_path, monkeypatch):
    """A slice of a backed CSR matrix is one read of its data and indices;
    an index array is reads per row, minutes over a million cells."""

    _screen(tmp_path / "s.h5ad", n_ctrl=300, n_pert=3)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    keys: list = []
    real_read_backed = cxm_io_backed.read_backed
    monkeypatch.setattr(cxm_de_nb_offset, "read_backed", lambda path, *a, **k: _RecordingBacked(real_read_backed(path, *a, **k), keys))
    result = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", strata="stratum", **NO_FILTERS)
    assert (tmp_path / "s_sorted.h5ad").exists() and np.isfinite(result.X).any()
    rows = [key[0] if isinstance(key, tuple) else key for key in keys]
    assert rows and all(isinstance(row, slice) for row in rows), [type(r) for r in rows]
    # the unsorted file's scattered groups are still read by index
    unsorted = _run(tmp_path / "s_sorted.h5ad", tmp_path / "off2.h5ad", strata="stratum", **NO_FILTERS)
    np.testing.assert_allclose(result.X, unsorted.X, equal_nan=True)


def test_the_cell_block_is_shared_between_the_threads(tmp_path, monkeypatch):
    """Every thread fits a block at once, so a thread's block is its share
    of the tenth of the budget, not the whole tenth n_threads times over."""
    _screen(tmp_path / "s.h5ad", n_ctrl=200, n_pert=2, n_genes=60)
    seen: list[int] = []
    real = cxm_de_nb_offset._fit_offset_group

    def recording(*args, block_cells, **kwargs):
        seen.append(block_cells)
        return real(*args, block_cells=block_cells, **kwargs)

    monkeypatch.setattr(cxm_de_nb_offset, "_fit_offset_group", recording)
    budget_gb = 60 * 8 * 5 * 4096 * 10 / 1e9  # a tenth of it holds 4096 cells of 60 genes in five arrays
    _run(tmp_path / "s.h5ad", tmp_path / "one.h5ad", memory_limit_gb=budget_gb, n_jobs=1, **NO_FILTERS)
    _run(tmp_path / "s.h5ad", tmp_path / "four.h5ad", memory_limit_gb=budget_gb, n_jobs=4, **NO_FILTERS)
    assert seen[0] == 4096 and seen[-1] == 1024, seen


def test_a_stratum_baseline_moves_from_the_pooled_mean_only_as_far_as_its_expected_count_allows():
    # 2 strata of 500 controls. Gene 0 is rare (one read, in stratum 0): stratum 1 expected ~0.5 reads and saw
    # none, which says little. Gene 1 has 1000 reads, all in stratum 0: stratum 1 expected ~500, so it is absent.
    counts = sp.lil_matrix((1000, 2))
    counts[0, 0] = 1
    counts[:500, 1] = 2
    strata = np.repeat([0, 1], 500)
    base = _offset_baseline([(np.arange(1000), counts.tocsr())], np.ones(1000), strata, 2, 2, dispersion=0.1,
                            shrink=True)
    pooled = base.pooled_mean
    assert 0.5 < base.mean[1, 0] / pooled[0] < 1.0       # one cell of prior put it at pooled / 501
    assert base.mean[1, 1] / pooled[1] < 0.01
    one = _offset_baseline([(np.arange(1000), counts.tocsr())], np.ones(1000), np.zeros(1000, int), 1, 2,
                           dispersion=0.1, shrink=True)
    np.testing.assert_allclose(one.mean[0], one.pooled_mean)


def test_shrink_lfc_on_a_file_matches_the_arrays_with_its_options(tmp_path):
    _screen(tmp_path / "s.h5ad")
    fit = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", strata="stratum", **NO_FILTERS)
    source = tmp_path / "off.h5ad"
    ln, se = fit.X * np.log(2), fit.layers["standard_error"] * np.log(2)
    own = sp.lil_matrix(ln.shape, dtype=bool)
    own[0, 0] = own[1, 1] = True
    floor = np.full((ln.shape[0], 1), np.nan)
    floor[0] = -2.0
    cells = np.arange(1, ln.shape[0] + 1)
    shrunk = ad.read_h5ad(cx.shrink_lfc(
        source, exclude=own.tocoo(), floor=floor, centre="pooled", n_cells=cells, data_name="pooled", verbose=False,
    ).result_path)
    expected = cx.tl.shrink_lfc_arrays(ln, se, exclude=own.toarray(), floor=floor, centre="pooled", n_cells=cells)
    np.testing.assert_allclose(shrunk.X * np.log(2), expected.lfc, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(shrunk.layers["standard_error"] * np.log(2), expected.se, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(shrunk.var["shrinkage_centre"] * np.log(2), expected.centre, rtol=1e-10)
    assert shrunk.uns["shrinkage_centre"] == "pooled"
    assert shrunk.uns["apeglm_prior_scale"] == pytest.approx(expected.prior_scale)
    plain = ad.read_h5ad(cx.shrink_lfc(source, data_name="plain", verbose=False).result_path)
    exact = tmp_path / "new" / "exact.h5ad"  # its folder is created
    assert cx.tl.shrink_lfc(source, output_path=exact, verbose=False).result_path == exact
    with pytest.raises(ValueError, match="is the input file"):
        cx.tl.shrink_lfc(source, output_path=source, verbose=False)
    np.testing.assert_allclose(plain.X * np.log(2), cx.tl.shrink_lfc_arrays(ln, se).lfc, rtol=1e-10, equal_nan=True)
    # Re-shrinking the pooled result toward zero drops its stale centre.
    again = ad.read_h5ad(cx.shrink_lfc(tmp_path / "pooled.h5ad", data_name="again", verbose=False).result_path)
    assert "shrinkage_centre" not in again.var and again.uns["shrinkage_centre"] == "zero"
    # Per comparison: each row with its own prior scale.
    each = ad.read_h5ad(cx.shrink_lfc(
        source, exclude=own, floor=floor, prior_scale_mode="per_comparison", data_name="each", verbose=False,
    ).result_path)
    for i in range(ln.shape[0]):
        row = cx.tl.shrink_lfc_arrays(ln[i], se[i], exclude=own.toarray()[i], floor=floor[i])
        np.testing.assert_allclose(each.X[i] * np.log(2), row.lfc, rtol=1e-10, equal_nan=True)
    with pytest.raises(ValueError, match="method='stats'"):
        cx.shrink_lfc(source, centre="pooled", method="full", verbose=False)


def test_controls_without_residual_degrees_of_freedom(tmp_path):
    """One control unit per batch: the dispersion cannot be estimated, and at a
    given one the saturated control fit converges (its deviance is ~0, which
    a convergence test relative to the deviance alone never settles on)."""
    rng = np.random.default_rng(0)
    labels = ["control", "control"] + [f"p{k}" for k in range(6) for _ in range(2)]
    n, n_genes = len(labels), 80
    mu = np.exp(rng.uniform(np.log(5), np.log(5000), n_genes)) * rng.lognormal(0, 0.2, n)[:, None]
    counts = rng.negative_binomial(20, 20 / (20 + mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "batch": ["b1", "b2"] * (n // 2), "stratum": [f"s{i}" for i in range(n)]},
                       index=[f"u{i}" for i in range(n)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(
        tmp_path / "u.h5ad")
    for design in ({"covariates": ["batch"]}, {"strata": "stratum"}):
        with pytest.raises(ValueError, match="no residual degrees of freedom"):
            _run(tmp_path / "u.h5ad", tmp_path / "x.h5ad", **design)
    got = _run(tmp_path / "u.h5ad", tmp_path / "o.h5ad", covariates=["batch"], dispersion=0.05,
               size_factor_method="deseq2", **NO_FILTERS)
    assert np.isfinite(got.X).all()


def _near_poisson_screen(path: Path, n_ctrl=400, n_genes=300, alpha=0.05, seed=0):
    """Every gene at dispersion ``alpha`` with control means just above 0.5,
    where the moment estimate's sampling SD is about the dispersion itself."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.5, 1.5, n_genes)
    labels = np.array(["control"] * n_ctrl + ["P1"] * 50)
    s = rng.lognormal(0, 0.2, labels.size)
    y = rng.poisson(rng.gamma(1 / alpha, alpha * np.outer(s, mu))).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "stratum": np.where(np.arange(labels.size) % 2, "a", "b")},
                       index=[f"c{i}" for i in range(labels.size)])
    ad.AnnData(sp.csr_matrix(y), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)


def test_the_control_dispersion_is_shrunk_toward_the_trend(tmp_path):
    """Unshrunk, a quarter of these genes have a sample variance below
    Poisson and are tested at the floor 1e-8; the MAP keeps every gene near
    the truth."""
    _near_poisson_screen(tmp_path / "s.h5ad")
    kwargs = dict(strata="stratum", lfc_base="ln", min_cells_ctrl=0, min_cells_pert=0, **NO_FILTERS)
    shrunk = _run(tmp_path / "s.h5ad", tmp_path / "on.h5ad", **kwargs)
    raw = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", shrink_dispersion=False, **kwargs)
    dispersion = shrunk.layers["dispersion"][0]
    assert dispersion.min() > 0.01
    assert 0.04 < np.median(dispersion) < 0.06
    assert 0.25 <= shrunk.uns["dispersion_prior_var"] < 1
    # the gene-wise estimates and the trend are reported either way
    np.testing.assert_allclose(shrunk.layers["dispersion_raw"], raw.layers["dispersion_raw"])
    np.testing.assert_allclose(shrunk.layers["dispersion_trend"], raw.layers["dispersion_trend"])
    unshrunk = raw.layers["dispersion"][0]
    # (the few genes below 0.5 counts per unit size factor are at the trend)
    assert (np.isclose(unshrunk, raw.layers["dispersion_raw"][0])
            | np.isclose(unshrunk, raw.layers["dispersion_trend"][0])).all()
    assert (unshrunk <= 1e-7).sum() > 30
    assert np.isnan(raw.uns["dispersion_prior_var"])
    # Poisson standard errors on the floored genes, wider ones once shrunk
    floored = unshrunk <= 1e-7
    assert (shrunk.layers["standard_error"][0][floored] > raw.layers["standard_error"][0][floored]).all()


def test_the_map_leaves_precise_estimates_and_genes_far_above_the_trend():
    """With thousands of controls the estimates hardly move; a gene far
    above the trend keeps its own estimate (DESeq2's outlier rule)."""
    rng = np.random.default_rng(4)
    n, n_genes = 4000, 400
    base = np.exp(rng.uniform(np.log(1), np.log(20), n_genes))
    alpha = np.full(n_genes, 0.2)
    alpha[:5] = 5.0
    s = np.exp(rng.normal(0, 0.3, n))
    strata = rng.integers(0, 4, n)
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * s[:, None] * base)).astype(np.float64)
    shrunk, raw = (_offset_baseline(iter([(np.arange(n), sp.csr_matrix(y))]), s, strata, 4, n_genes,
                                    dispersion=None, shrink=shrink) for shrink in (True, False))
    np.testing.assert_allclose(shrunk.dispersion[:5], raw.dispersion[:5])
    np.testing.assert_allclose(shrunk.dispersion[5:], raw.dispersion[5:], rtol=0.15)


def test_the_covariate_baseline_honours_shrink_dispersion(tmp_path):
    _screen(tmp_path / "s.h5ad", n_ctrl=600, n_genes=40, n_pert=2)
    kwargs = dict(covariates=["stratum"], lfc_base="ln", **NO_FILTERS)
    shrunk = _run(tmp_path / "s.h5ad", tmp_path / "on.h5ad", **kwargs)
    raw = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", shrink_dispersion=False, **kwargs)
    tested = np.isfinite(raw.layers["dispersion"][0])
    np.testing.assert_allclose(raw.layers["dispersion"][0][tested], raw.layers["dispersion_raw"][0][tested])
    assert not np.allclose(shrunk.layers["dispersion"][0][tested], shrunk.layers["dispersion_raw"][0][tested])
    assert np.isfinite(shrunk.uns["dispersion_prior_var"]) and np.isnan(raw.uns["dispersion_prior_var"])


def test_the_trend_is_rescaled_to_the_median_of_the_estimates():
    """The parametric trend rescaled to the typical estimate around it: a
    third of the estimates clipped at the floor or a long upper tail move
    the scale little, a panel of a few hundred genes (one bin) keeps the
    trend's rise toward low means, and bins mostly at the floor are left
    out rather than pulling the trend to it."""
    from crispyx.de.glm import median_scaled_trend

    rng = np.random.default_rng(5)
    means = np.exp(rng.uniform(np.log(0.5), np.log(50), 4000))
    shape = 0.05 + 0.3 / means
    everyone = np.ones(means.size, dtype=bool)
    estimates = 0.6 * shape * np.exp(rng.normal(0, 0.3, means.size))
    estimates[rng.random(means.size) < 1 / 3] = 1e-8
    estimates[rng.random(means.size) < 0.05] *= 20
    scaled = median_scaled_trend(means, 2 * shape, everyone, estimates)
    assert 0.45 < np.median(scaled / shape) < 0.65
    # one bin: a single scale, the shape kept
    few = slice(0, 300)
    small = median_scaled_trend(means[few], 2 * shape[few], everyone[few], 0.6 * shape[few])
    np.testing.assert_allclose(small / shape[few], 0.6)
    # the low-mean bins mostly clipped: dropped, the rest set the scale
    clipped = 0.6 * shape.copy()
    clipped[means < np.quantile(means, 0.2)] = 1e-8
    np.testing.assert_allclose(median_scaled_trend(means, 2 * shape, everyone, clipped) / shape, 0.6)
    # nothing usable: the trend unchanged
    np.testing.assert_allclose(median_scaled_trend(means, shape, everyone, np.full(means.size, 1e-8)), shape)


def test_the_moment_estimate_variance_matches_simulation():
    """The MAP's likelihood width: the delta-method variance in the sample
    variance and the sample mean (without the mean's share it was about
    twice too large near one count per cell)."""
    from crispyx.de.glm import _moment_variance

    rng = np.random.default_rng(6)
    n, n_genes = 500, 4000
    for alpha, mean in ((0.3, 3.0), (0.2, 1.0)):
        y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean), (n, n_genes)).astype(np.float64)
        base = _offset_baseline(iter([(np.arange(n), sp.csr_matrix(y))]), np.ones(n), np.zeros(n, int), 1, n_genes,
                                dispersion=None, shrink=False)
        model = _moment_variance(alpha, mean, n, n - 1)
        assert 0.85 < base.dispersion_raw.var() / model < 1.15, (alpha, mean)


def _subset(path, out, cells, genes):
    cxm_io_subset.write_filtered_subset(path, cell_mask=cells, gene_mask=genes, output_path=out)
    return out


@pytest.mark.parametrize("method", ["libsize", "geomeans", "deseq2"])
@pytest.mark.parametrize("design", [{}, {"strata": "stratum"}, {"covariates": ["stratum"]}])
def test_masks_give_the_result_of_the_subset_file(tmp_path, method, design):
    """cell_mask / gene_mask: the function on the file write_filtered_subset
    would write, size factors and dispersions included."""
    _screen(tmp_path / "s.h5ad", n_ctrl=1500, n_genes=40)
    obs = cx.load_obs(tmp_path / "s.h5ad")
    rng = np.random.default_rng(3)
    cells = rng.random(len(obs)) < 0.7
    cells &= ~obs["perturbation"].eq("p9").to_numpy()  # a perturbation the mask drops altogether
    genes = np.ones(40, dtype=bool)
    genes[[3, 17, 25]] = False
    sub = _subset(tmp_path / "s.h5ad", tmp_path / "sub.h5ad", cells, genes)
    args = dict(size_factor_method=method, **design, **NO_FILTERS)
    want = _run(sub, tmp_path / "want.h5ad", **args)
    got = _run(tmp_path / "s.h5ad", tmp_path / "got.h5ad", cell_mask=cells, gene_mask=genes, **args)
    assert list(got.obs_names) == list(want.obs_names) and "p9" not in got.obs_names
    assert list(got.var_names) == list(want.var_names)
    for layer in ("standard_error", "dispersion", "pvalue"):
        np.testing.assert_allclose(got.layers[layer], want.layers[layer], rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(got.X, want.X, rtol=1e-6, atol=1e-9, equal_nan=True)


def test_given_size_factors_are_cleaned_over_the_kept_cells(tmp_path):
    """Invalid factors take the kept cells' median, as on the subset file,
    not the file's; no valid kept factor is an error even if others are."""
    _screen(tmp_path / "s.h5ad", n_ctrl=1000, n_genes=20)
    n = len(cx.load_obs(tmp_path / "s.h5ad"))
    rng = np.random.default_rng(4)
    cells = rng.random(n) < 0.6
    factors = rng.uniform(0.5, 1.5, n)
    factors[~cells] *= 20  # the dropped cells far larger
    factors[np.flatnonzero(cells)[::7]] = 0.0  # some kept ones invalid
    sub = _subset(tmp_path / "s.h5ad", tmp_path / "sub.h5ad", cells, np.ones(20, dtype=bool))
    want = _run(sub, tmp_path / "want.h5ad", size_factors=factors[cells], **NO_FILTERS)
    got = _run(tmp_path / "s.h5ad", tmp_path / "got.h5ad", cell_mask=cells, size_factors=factors, **NO_FILTERS)
    np.testing.assert_allclose(got.X, want.X, rtol=1e-6, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(got.layers["standard_error"], want.layers["standard_error"], rtol=1e-6,
                               equal_nan=True)
    factors[cells] = np.nan
    with pytest.raises(ValueError, match="cell_mask selects"):
        _run(tmp_path / "s.h5ad", tmp_path / "bad.h5ad", cell_mask=cells, size_factors=factors)


def test_masks_by_name_agree_with_boolean_masks_and_enter_the_fingerprint(tmp_path):
    _screen(tmp_path / "s.h5ad", n_ctrl=800, n_genes=20)
    obs, var = cx.load_obs(tmp_path / "s.h5ad"), cx.load_var(tmp_path / "s.h5ad")
    cells = np.arange(len(obs)) % 3 > 0
    genes = np.arange(20) < 15
    by_bool = _run(tmp_path / "s.h5ad", tmp_path / "a.h5ad", cell_mask=cells, gene_mask=genes, **NO_FILTERS)
    by_name = _run(tmp_path / "s.h5ad", tmp_path / "b.h5ad", cell_mask=list(obs.index[cells]),
                   gene_mask=list(var.index[genes]), **NO_FILTERS)
    np.testing.assert_array_equal(by_bool.X, by_name.X)
    out = tmp_path / "c.h5ad"
    kwargs = dict(perturbation_column="perturbation", control_label="control", output_path=out, verbose=False)
    first = ad.read_h5ad(cx.tl.nb_offset_test(tmp_path / "s.h5ad", cell_mask=cells, **kwargs).result_path).X
    other = ad.read_h5ad(cx.tl.nb_offset_test(tmp_path / "s.h5ad", cell_mask=~cells, **kwargs).result_path).X
    assert not np.allclose(first, other, equal_nan=True)  # another mask is not the reused result
    with pytest.raises(KeyError, match="not obs_names"):
        _run(tmp_path / "s.h5ad", tmp_path / "d.h5ad", cell_mask=["nope"])
    with pytest.raises(ValueError, match="shape"):
        _run(tmp_path / "s.h5ad", tmp_path / "d.h5ad", gene_mask=np.ones(3, dtype=bool))


@pytest.mark.parametrize("design", ["none", "strata", "covariates"])
def test_with_few_controls_the_standard_error_carries_the_baseline_variance(tmp_path, design):
    """With 60 controls against 100 cells per perturbation the baseline's own
    variance is as large as the fit's; the standard error then matches the
    joint GLM's, where a fixed baseline would put it about 0.6 times lower.
    Genes under 0.5 counts are left out, where the joint fit's ``min_mu``
    floor raises its information."""
    _, base = _screen(tmp_path / "s.h5ad", n_ctrl=60, n_strata=1 if design == "none" else 3, n_pert=4, cells_per=100,
            n_genes=80)
    covariates = {"none": None, "strata": ["stratum"], "covariates": ["stratum"]}[design]
    offset = _run(tmp_path / "s.h5ad", tmp_path / "off.h5ad", dispersion=0.3, lfc_base="ln", **NO_FILTERS,
                  **({"strata": "stratum"} if design == "strata" else {"covariates": covariates} if covariates else {}))
    joint = ad.read_h5ad(cx.nb_glm_test(
        tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", covariates=covariates,
        dispersion=0.3, lfc_base="ln", output_path=tmp_path / "glm.h5ad", n_jobs=1, verbose=False, **NO_FILTERS,
    ).result_path)
    ok = np.isfinite(offset.X) & np.isfinite(joint.X) & (base >= 0.5)
    ratio = (offset.layers["standard_error"] / joint.layers["standard_error"])[ok]
    assert 0.98 < np.median(ratio) < 1.07


def _baseline_mean(sy, s1):
    """_offset_baseline's closed form: the strata's means from their control totals."""
    pooled = sy.sum(0) / s1.sum()
    return pooled * (sy + 1) / (pooled * s1[:, None] + 1)


def test_the_stratum_baseline_is_the_maximum_likelihood_mean():
    """Weighted as the perturbations' fits weigh their cells, not sum y / sum
    s: here counts are not proportional to depth, and the two are up to 0.2
    apart. The prior's one count is lost among thousands."""
    rng = np.random.default_rng(5)
    n, alpha = 6000, 0.5
    strata, s = rng.integers(0, 2, n), np.exp(rng.normal(0, 0.6, n))
    mu = np.array([3.0, 8.0, 20.0]) * s[:, None] ** np.array([0.5, 1.0, 1.5])
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(float)
    base = _offset_baseline([(np.arange(n), sp.csr_matrix(y))], s, strata, 2, 3, dispersion=alpha, shrink=False)
    for b in range(2):
        yb, sb = y[strata == b], s[strata == b, None]
        fitted = plain = yb.sum(0) / sb.sum()
        for _ in range(100):
            w = 1 / (1 + alpha * sb * fitted)
            fitted = (w * yb).sum(0) / (w * sb).sum(0)
        assert np.abs(np.log(plain / fitted)).max() > 0.05
        np.testing.assert_allclose(np.log(base.mean[b] / fitted), 0, atol=5e-3)


def test_a_large_group_of_controls_shows_no_fold_change_where_counts_are_not_proportional_to_depth(tmp_path):
    """Null groups of 3,000 cells: the baseline sum y / sum s, against fits
    that weigh deep cells less, gave them the same fold change whatever their
    size, and z-scores of variance 13."""
    rng = np.random.default_rng(6)
    n_genes, alpha = 120, 0.4
    labels = np.array(["control"] * 12000 + [f"p{k}" for k in range(4) for _ in range(3000)])
    s = np.exp(rng.normal(0, 0.6, labels.size))
    mu = np.exp(rng.uniform(np.log(1), np.log(20), n_genes)) * s[:, None] ** rng.uniform(0.5, 1.5, n_genes)
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float32)
    obs = pd.DataFrame({"perturbation": labels, "stratum": rng.choice(["a", "b", "c"], labels.size)},
                       index=[f"c{i}" for i in range(labels.size)])
    ad.AnnData(sp.csr_matrix(y), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(
        tmp_path / "s.h5ad")
    for strata in (None, "stratum"):
        z = _run(tmp_path / "s.h5ad", tmp_path / "o.h5ad", strata=strata, size_factors=s, **NO_FILTERS).layers["z_score"]
        assert 0.7 < np.nanvar(z) < 1.3, strata


def test_the_stratum_baseline_variance_is_the_delta_method_of_its_weighted_totals():
    rng = np.random.default_rng(3)
    n, alpha = 300, 0.4
    strata = rng.integers(0, 3, n)
    s = np.exp(rng.normal(0, 0.3, n))
    counts = sp.csr_matrix(rng.negative_binomial(2, 0.4, (n, 4)).astype(float))
    base = _offset_baseline([(np.arange(n), counts)], s, strata, 3, 4, dispersion=alpha, shrink=False)
    s1 = np.bincount(strata, s)
    w = 1 / (1 + alpha * s[:, None] * base.mean[strata])  # the cells' weights, and their sums by stratum
    weighted = np.vstack([(w * s[:, None])[strata == b].sum(0) for b in range(3)])
    totals = np.vstack([(w * counts.toarray())[strata == b].sum(0) for b in range(3)]) * s1[:, None] / weighted
    np.testing.assert_allclose(base.mean, _baseline_mean(totals, s1), rtol=5e-3)
    # d ln mean[b] / d Y[b'] by central differences, gene by gene, at the fitted totals
    fitted = s1[:, None] * base.mean
    jac = np.zeros((4, 3, 3))
    for b in range(3):
        step = np.zeros_like(fitted)
        step[b] = 1e-4 * fitted[b]
        diff = np.log(_baseline_mean(fitted + step, s1)) - np.log(_baseline_mean(fitted - step, s1))
        jac[:, :, b] = (diff / (2 * step[b])).T
    v = s1[:, None] ** 2 * base.mean / weighted  # Var sum w y = sum w s mu
    # a perturbation whose cells are in strata 0 and 2 only: stratum 1 still enters through the pooled mean
    codes = np.array([0, 2, 2, 0])
    sums = rng.uniform(1, 5, (2, 4))  # its information by stratum (0, 2)
    q = np.zeros((4, 3))
    q[:, [0, 2]] = sums.T
    expected = np.einsum("gb,gbc,cg,gdc,gd->g", q, jac, v, jac, q)
    expected += (q ** 2 / (fitted.T + 1) ** 2).sum(axis=1)  # the prior's one count, as uncertain as an observed one
    variance = _StrataVariance(base, codes)
    cols = np.arange(4)
    np.testing.assert_allclose(variance.form(sums, sums, cols), expected, rtol=5e-3)
    other = rng.uniform(1, 5, (2, 4))
    np.testing.assert_allclose(variance.form(sums, other, cols), variance.form(other, sums, cols))
    # the clusters' forms in one pass, from (cluster, unit) pair sums
    pairs, pair_unit, pair_group = rng.uniform(1, 5, (3, 4)), np.array([0, 1, 0]), np.array([0, 0, 1])
    by_cluster = [np.zeros((2, 4)) for _ in range(2)]
    for row, unit, group in zip(pairs, pair_unit, pair_group):
        by_cluster[group][unit] += row
    np.testing.assert_allclose(variance.grouped_form(pairs, pair_unit, pair_group, 2, cols),
                               sum(variance.form(a, a, cols) for a in by_cluster))


def test_the_covariate_baseline_information_is_the_glm_covariance():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(6)
    n, alpha = 400, 0.2
    design = np.column_stack([np.ones(n), rng.integers(0, 2, n), rng.normal(0, 0.5, n)])
    s = np.exp(rng.normal(0, 0.3, n))
    mu = s[:, None] * np.exp(design @ np.array([[1.5, 2.0], [0.4, -0.3], [0.6, 0.2]]))
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(float)
    base = _design_baseline(sp.csc_matrix(counts), s, design, np.zeros((0, 3)), dispersion=alpha, shrink=False, min_mu=1e-8,
                            block_genes=2, threads=2, spare_bytes=1e9)
    for g in range(2):
        fit = sm.GLM(counts[:, g], design, family=sm.families.NegativeBinomial(alpha=alpha), offset=np.log(s)).fit(
            tol=1e-12)
        np.testing.assert_allclose(base.coef[g], fit.params, rtol=1e-5)
        np.testing.assert_allclose(np.linalg.inv(base.information[g]), fit.cov_params(), rtol=1e-4)
    variance = _DesignVariance(base, design[:5])
    cols = np.arange(2)
    xbar = rng.normal(0, 1, (3, 2))
    expected = [xbar[:, g] @ np.linalg.inv(base.information[g]) @ xbar[:, g] for g in range(2)]
    np.testing.assert_allclose(variance.form(xbar, xbar, cols), expected, rtol=1e-10)
    pairs, pair_unit, pair_group = rng.normal(0, 1, (4, 2)), np.array([0, 2, 1, 2]), np.array([0, 0, 1, 1])
    by_cluster = [np.zeros((3, 2)) for _ in range(2)]
    for row, unit, group in zip(pairs, pair_unit, pair_group):
        by_cluster[group][unit] += row
    np.testing.assert_allclose(variance.grouped_form(pairs, pair_unit, pair_group, 2, cols),
                               sum(variance.form(a, a, cols) for a in by_cluster), rtol=1e-10)


def test_a_levels_prior_is_the_stratum_baselines():
    """With Poisson counts and one covariate, a level's baseline is the
    closed form of a stratum's, a level without a count of a gene included."""
    rng = np.random.default_rng(11)
    codes = np.repeat([0, 1, 2], [5, 60, 80])
    design = np.column_stack([np.ones(codes.size), codes == 1, codes == 2]).astype(float)
    s = np.exp(rng.normal(0, 0.3, codes.size))
    counts = rng.poisson(s[:, None] * np.array([0.05, 0.4, 3.0, 50.0]), (codes.size, 4)).astype(float)
    counts[codes == 0, :3] = 0
    counts[codes == 1, 1] = 0
    kw = dict(dispersion=1e-12, shrink=False)
    strata = _offset_baseline([(np.arange(codes.size), sp.csr_matrix(counts))], s, codes, 3, 4, **kw)
    base = _design_baseline(sp.csc_matrix(counts), s, design, np.unique(design, axis=0), min_mu=0, block_genes=4,
                            threads=1, spare_bytes=1e9, **kw)
    means = np.exp(base.coef @ design[[0, 5, 65]].T).T
    np.testing.assert_allclose(means, strata.mean, rtol=1e-6)


def test_the_covariate_baseline_is_the_mode_under_its_prior():
    rng = np.random.default_rng(12)
    n, alpha = 90, 0.4
    a, b, x = np.repeat([0, 1], [6, 84]), rng.integers(0, 3, n), rng.normal(0, 1, n)
    design = np.column_stack([np.ones(n), a == 1, b == 1, b == 2, x]).astype(float)
    levels = np.vstack([design[codes == level].mean(axis=0) for codes in (a, b) for level in np.unique(codes)])
    s = np.exp(rng.normal(0, 0.3, n))
    counts = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * s[:, None] * np.array([0.3, 2.0]))).astype(float)
    counts[a == 0] = 0
    base = _design_baseline(sp.csc_matrix(counts), s, design, levels, dispersion=alpha, shrink=False, min_mu=0,
                            block_genes=2, threads=1, spare_bytes=1e9)
    for g in range(2):
        y, pooled = counts[:, g], counts[:, g].sum() / s.sum()

        def loss(coef, y=y, pooled=pooled):
            mu, prior = s * np.exp(design @ coef), np.exp(levels @ coef) / pooled
            return ((y + 1 / alpha) * np.log1p(alpha * mu) - y * np.log(mu)).sum() + (prior - np.log(prior)).sum()

        best = minimize(loss, [np.log(pooled), 0, 0, 0, 0], method="BFGS", options={"gtol": 1e-7})
        np.testing.assert_allclose(base.coef[g], best.x, atol=1e-4)


def test_every_expressed_gene_has_a_baseline_at_a_large_dispersion():
    """Rare bursts of counts: full scoring steps go back and forth forever."""
    rng = np.random.default_rng(0)
    n, n_genes = 600, 400
    batch, s = rng.integers(0, 4, n), rng.lognormal(0, 0.7, n)
    s /= s.mean()
    x = np.log(s) + rng.normal(0, 0.3, n)
    bursts = rng.random((n, n_genes)) < rng.choice([0.01, 0.02, 0.05, 0.2], n_genes)
    mu = s[:, None] * np.exp(rng.normal(0, 0.3, (4, n_genes)))[batch]
    mu *= np.where(bursts, rng.choice([3, 10, 50, 300], n_genes), 0.02)
    counts = rng.negative_binomial(2, 1 / (1 + 0.5 * mu)).astype(float)
    design = np.column_stack([np.ones(n), batch == 1, batch == 2, batch == 3, x]).astype(float)
    levels = np.vstack([design[batch == level].mean(axis=0) for level in range(4)])
    base = _design_baseline(sp.csc_matrix(counts), s, design, levels, dispersion=None, shrink=True, min_mu=0.5,
                            block_genes=n_genes, threads=2, spare_bytes=1e9)
    tested = (counts.sum(axis=0) > 0) & np.isfinite(base.dispersion)
    assert base.dispersion[tested].max() > 50
    assert np.isfinite(base.coef[tested]).all()


@pytest.fixture(scope="module")
def few_controls(tmp_path_factory):
    """No perturbation effect; three batches, with 8, 150 and 150 controls."""
    rng = np.random.default_rng(0)
    n_genes, n_controls = 2000, [8, 150, 150]
    labels = np.repeat(["control", "p1", "p2"], [sum(n_controls), 150, 150])
    batch = np.r_[np.repeat(["a", "b", "c"], n_controls), rng.choice(["a", "b", "c"], 300)]
    mu = np.exp(rng.normal(-1.5, 1.3, n_genes)) * np.exp(rng.normal(0, 0.2, (3, n_genes)))[pd.factorize(batch)[0]]
    counts = rng.negative_binomial(2, 1 / (1 + 0.5 * mu * rng.lognormal(0, 0.4, (labels.size, 1)))).astype(np.float32)
    path = tmp_path_factory.mktemp("few") / "s.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=pd.DataFrame({"perturbation": labels, "batch": batch},
               index=[f"c{i}" for i in range(labels.size)])).write_h5ad(path)
    return path


@pytest.mark.parametrize("design", [{"covariates": ["batch"]}, {"strata": "batch"}], ids=["covariates", "strata"])
def test_a_batch_of_few_controls_gives_no_false_hits_and_a_warning(few_controls, tmp_path, design):
    """A gene none of the batch's controls express has a baseline there, not zero."""
    with pytest.warns(UserWarning, match=r"too few controls in batch=a \(8 controls, 3\d% of the perturbed cells\)"):
        got = _run(few_controls, tmp_path / "o.h5ad", **design)
    assert (got.layers["pvalue_adj"] < 0.05).sum(axis=1).max() <= 4
    unseen = np.asarray(ad.read_h5ad(few_controls).X[:8].sum(axis=0)).ravel() == 0
    pvalues = got.layers["pvalue"][:, unseen]
    assert np.nanmean(pvalues < 0.05) < 0.12


def test_batches_with_enough_controls_give_no_warning(few_controls, tmp_path):
    keep = (cx.load_obs(few_controls)["batch"] != "a").to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(few_controls, tmp_path / "o.h5ad", covariates=["batch"], cell_mask=keep)


@pytest.mark.parametrize(
    "n, k, n_genes, blocks",
    [(300, 4, 7, (2, 5, 7)),
     (12_000, 30, 7, (2, 7)),  # over two of gram_batched's 64 MB chunks
     (300, 4, 600, (600, 150))],  # one product of 600 genes, four of 150
)
def test_the_covariate_baseline_information_does_not_depend_on_the_threads(n, k, n_genes, blocks):
    """The products' shapes follow from block_genes and the design's shape,
    never the threads (BLAS sums a product of another shape in another
    order), and the threads form the weights one value at a time."""
    rng = np.random.default_rng(7)
    design = np.column_stack([np.ones(n), rng.normal(0, 0.5, (n, k - 1))])
    s = np.exp(rng.normal(0, 0.3, n))
    mu = s[:, None] * np.exp(1.0 + design[:, 1:] @ rng.normal(0, 0.3 / np.sqrt(k - 1), (k - 1, n_genes)))
    counts = sp.csc_matrix(rng.negative_binomial(5, 5 / (5 + mu)).astype(float))
    levels = design[:2]
    for block_genes in blocks:
        one = _design_baseline(counts, s, design, levels, dispersion=0.2, shrink=False, min_mu=0.5,
                               block_genes=block_genes, threads=1, spare_bytes=1e9)
        for threads in (2, 64):
            got = _design_baseline(counts, s, design, levels, dispersion=0.2, shrink=False, min_mu=0.5,
                                   block_genes=block_genes, threads=threads, spare_bytes=1e9)
            assert np.array_equal(got.information, one.information), (block_genes, threads)


def test_the_covariate_baseline_information_fits_what_the_budget_leaves(monkeypatch):
    """With little beside the information, the waves, their sums and
    gram_batched's buffer each take at most a quarter of it, for the same
    information."""
    rng = np.random.default_rng(8)
    n, k, n_genes, spare = 300, 6, 200, 2e5
    design = np.column_stack([np.ones(n), rng.normal(0, 0.5, (n, k - 1))])
    s = np.exp(rng.normal(0, 0.3, n))
    mu = s[:, None] * np.exp(1.0 + design[:, 1:] @ rng.normal(0, 0.1, (k - 1, n_genes)))
    counts = sp.csc_matrix(rng.negative_binomial(5, 5 / (5 + mu)).astype(float))
    kw = dict(dispersion=0.2, shrink=False, min_mu=0.5, block_genes=n_genes, threads=4)
    levels = design[:2]
    roomy = _design_baseline(counts, s, design, levels, spare_bytes=1e9, **kw)
    calls = []
    gram = cxm_de_nb_offset.gram_batched
    monkeypatch.setattr(cxm_de_nb_offset, "gram_batched", lambda x, w, target_mb: calls.append((w.shape, target_mb))
                        or gram(x, w, target_mb=target_mb))
    tight = _design_baseline(counts, s, design, levels, spare_bytes=spare, **kw)
    assert len(calls) > 1
    for (cells, genes), target_mb in calls:
        assert 8 * cells * genes <= spare / 4 and 16 * genes * k * k <= spare / 4 and target_mb * 1e6 <= spare / 4
    np.testing.assert_allclose(tight.information, roomy.information, rtol=1e-9)



def test_nb_offset_test_finds_the_control_among_the_masked_cells_when_it_sorts_first(tmp_path, monkeypatch):
    """With a cell mask and the control label left to be found, the control
    is the one among the cells kept, whether or not the input is sorted
    first: a second control-like label outside the mask is not considered."""
    path, labels = _masked_screen(tmp_path)
    fitted = {}
    for sort in (False, True):
        monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, _sort=sort, **kwargs: _sort)
        result = cxm_de_nb_offset.nb_offset_test(
            path, perturbation_column="perturbation", cell_mask=labels != "non-targeting",
            output_path=tmp_path / f"offset_{sort}.h5ad", verbose=False, n_jobs=1,
        )
        fitted[sort] = list(ad.read_h5ad(result.result_path).obs_names)
    assert fitted[False] == fitted[True] == ["P1", "P2"]


def _masked_screen(tmp_path):
    rng = np.random.default_rng(0)
    labels = rng.permutation(np.array(["ctrl"] * 60 + ["non-targeting"] * 30 + ["P1"] * 30 + ["P2"] * 30))
    counts = np.maximum(rng.poisson(20, size=(labels.size, 30)), 1).astype(np.float32)
    path = tmp_path / "screen.h5ad"
    ad.AnnData(counts, obs=pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(labels.size)]),
               var=pd.DataFrame(index=[f"g{i}" for i in range(30)])).write_h5ad(path)
    return path, labels


def _link_or_skip(link, target):
    try:
        link.symlink_to(target)
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")


def test_a_control_label_outside_the_mask_is_refused_before_the_sorted_copy_is_touched(tmp_path, monkeypatch):
    """A given control label that only cells outside the mask carry is
    refused before the shared sorted copy is ordered by it, so the results
    computed from that copy keep their counts."""
    path, labels = _masked_screen(tmp_path)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    cxm_de_nb_glm.nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl",
                              output_path=tmp_path / "glm.h5ad", verbose=False, n_jobs=1)
    message = "no cell kept by cell_mask in obs column 'perturbation' is labelled 'non-targeting'"
    with pytest.raises(ValueError, match=message):
        cxm_de_nb_offset.nb_offset_test(
            path, perturbation_column="perturbation", control_label="non-targeting",
            cell_mask=labels != "non-targeting", output_path=tmp_path / "offset.h5ad", verbose=False, n_jobs=1,
        )
    with h5py.File(tmp_path / "screen_sorted.h5ad", "r") as handle:
        assert handle["uns/sorting_metadata/control_label"][()].decode() == "ctrl"


@pytest.mark.parametrize("test, mask", [("nb_glm_test", False), ("nb_offset_test", False), ("nb_offset_test", True)])
def test_a_mistyped_control_label_is_named_before_anything_is_sorted(tmp_path, monkeypatch, test, mask):
    """Named as a label no cell carries, with a mask too, not as one the
    mask leaves out."""
    path, labels = _masked_screen(tmp_path)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    fit = getattr(cxm_de_nb_glm if test == "nb_glm_test" else cxm_de_nb_offset, test)
    keep = {"cell_mask": labels != "non-targeting"} if mask else {}
    with pytest.raises(ValueError, match="no cell in obs column 'perturbation' is labelled 'ctlr'"):
        fit(path, perturbation_column="perturbation", control_label="ctlr", output_path=tmp_path / "out.h5ad",
            verbose=False, n_jobs=1, **keep)
    assert not (tmp_path / "screen_sorted.h5ad").exists()


@pytest.mark.parametrize("what", ["a user's h5ad", "a DE result", "a dangling link"])
@pytest.mark.parametrize("test", ["nb_glm_test", "nb_offset_test"])
def test_the_sorted_copy_replaces_nothing_but_a_sorted_copy(tmp_path, monkeypatch, capsys, test, what):
    """Refused before the sorted-copy notice is printed or anything is written."""
    path, _ = _masked_screen(tmp_path)
    there = tmp_path / "screen_sorted.h5ad"  # the copy's name
    if what == "a user's h5ad":
        adata = ad.read_h5ad(path)
        adata.obs["my_annotation"] = "kept"
        adata.write_h5ad(there)
    elif what == "a DE result":
        cxm_de_nb_glm.nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl", output_path=there,
                                  verbose=False, n_jobs=1)
    else:  # to a copy on a volume since unmounted
        _link_or_skip(there, tmp_path / "unmounted" / "screen_sorted.h5ad")
    state = os.readlink(there) if there.is_symlink() else there.read_bytes()
    capsys.readouterr()
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    fit = getattr(cxm_de_nb_glm if test == "nb_glm_test" else cxm_de_nb_offset, test)
    with pytest.raises(FileExistsError, match="screen_sorted.h5ad, but that path holds something without a crispyx"):
        fit(path, perturbation_column="perturbation", control_label="ctrl", output_path=tmp_path / "out.h5ad",
            verbose=True, n_jobs=1)
    assert "perturbation-sorted copy" not in capsys.readouterr().out
    assert (os.readlink(there) if there.is_symlink() else there.read_bytes()) == state


@pytest.mark.parametrize("stale", [False, True])
def test_a_link_to_the_sorted_copy_is_reused_or_replaced(tmp_path, monkeypatch, stale):
    """A copy kept elsewhere through a link at its name is reused; once the
    input is written again, the new copy replaces the link, as every crispyx
    output does, after the free space of the link's folder, where it is
    written, is checked."""
    path, _ = _masked_screen(tmp_path)
    (tmp_path / "big_volume").mkdir()
    copy = cxm_io_subset.sort_by_perturbation(path, "perturbation", "ctrl", verbose=False,
                                              output_path=tmp_path / "big_volume" / "screen_sorted.h5ad")
    there = tmp_path / "screen_sorted.h5ad"
    _link_or_skip(there, copy)
    if stale:  # the input written again since
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    before = copy.read_bytes()
    measured = []
    real_disk_usage = cxm__core_budget.shutil.disk_usage
    monkeypatch.setattr(cxm__core_budget.shutil, "disk_usage",
                        lambda place: (measured.append(Path(place).resolve()), real_disk_usage(place))[1])
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    cxm_de_nb_glm.nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl",
                              output_path=tmp_path / "out.h5ad", verbose=False, n_jobs=1)
    assert copy.read_bytes() == before  # the file the link named, as it was
    if stale:
        assert not there.is_symlink()
    else:
        assert there.is_symlink() and os.path.samefile(there, copy)
    big_volume = (tmp_path / "big_volume").resolve()
    assert not any(big_volume in (place, *place.parents) for place in measured)
    fingerprint = run_fingerprint(path, params={"perturbation_column": "perturbation", "control_label": "ctrl"})
    assert reuse_mismatch(there, "sorted", fingerprint) is None


@pytest.mark.parametrize("what", ["another control label", "another input", "an older layout"])
def test_a_sorted_copy_a_call_cannot_reuse_is_written_again(tmp_path, monkeypatch, what):
    """A sorted copy crispyx wrote of another input, in another order or
    layout, is crispyx's to write again."""
    path, _ = _masked_screen(tmp_path)
    there = tmp_path / "screen_sorted.h5ad"
    source = path
    if what == "another input":
        (tmp_path / "other").mkdir()
        source, _ = _masked_screen(tmp_path / "other")
    control = "non-targeting" if what == "another control label" else "ctrl"
    cxm_io_subset.sort_by_perturbation(source, "perturbation", control, output_path=there, verbose=False)
    if what == "an older layout":
        with h5py.File(there, "r+") as handle:
            stamp = handle["uns/crispyx"]
            attrs = dict(stamp["schema"].attrs)
            del stamp["schema"]
            stamp.create_dataset("schema", data="0.2.0", dtype=h5py.string_dtype())
            stamp["schema"].attrs.update(attrs)
    fingerprint = run_fingerprint(path, params={"perturbation_column": "perturbation", "control_label": "ctrl"})
    assert reuse_mismatch(there, "sorted", fingerprint) is not None
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    cxm_de_nb_glm.nb_glm_test(path, perturbation_column="perturbation", control_label="ctrl",
                              output_path=tmp_path / "out.h5ad", verbose=False, n_jobs=1)
    assert reuse_mismatch(there, "sorted", fingerprint) is None


@pytest.mark.parametrize("test", ["nb_glm_test", "nb_offset_test"])
def test_a_control_label_found_is_announced_once(tmp_path, monkeypatch, capsys, test):
    """Found once, before the input is sorted, not again by the sort and
    the fit that follow."""
    screen, labels = _masked_screen(tmp_path)
    path = tmp_path / "kept.h5ad"  # one control-like label among the cells
    ad.read_h5ad(screen)[labels != "non-targeting"].copy().write_h5ad(path)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    fit = getattr(cxm_de_nb_glm if test == "nb_glm_test" else cxm_de_nb_offset, test)
    fit(path, perturbation_column="perturbation", size_factors=np.ones(int((labels != "non-targeting").sum())),
        output_path=tmp_path / "out.h5ad", verbose=True, n_jobs=1)
    assert capsys.readouterr().out.count("Inferred control label") == 1


def test_nb_offset_test_leaves_the_covariate_information_what_it_does_not_hold(tmp_path, monkeypatch):
    """nb_offset_test gives the information's waves the budget less what is
    held beside them (the information, the controls' counts, the designs),
    and a twentieth of the budget where that leaves less."""
    _units(tmp_path / "s.h5ad", n_ctrl=300, n_pert=4, n_genes=30)
    budget, seen = 1e6, {}
    baseline = cxm_de_nb_offset._design_baseline

    def spy(counts, s, design, levels, **kw):
        seen.update(spare=kw["spare_bytes"], design=design.nbytes,
                    counts=counts.data.nbytes + counts.indices.nbytes + counts.indptr.nbytes)
        out = baseline(counts, s, design, levels, **kw)
        seen["information"] = out.information.nbytes
        return out

    monkeypatch.setattr(cxm_de_nb_offset, "_design_baseline", spy)
    monkeypatch.setattr(cxm__core_budget, "_resolve_memory_limit_bytes", lambda *args, **kw: budget)
    _run(tmp_path / "s.h5ad", tmp_path / "out.h5ad", n_jobs=1, covariates=["stratum", "logn"], dispersion=0.2,
         min_mu=0.5, **NO_FILTERS)
    held = seen["information"] + seen["counts"] + 2 * seen["design"]
    assert 0.05 * budget < seen["spare"] <= budget - held
    # held past 95% of a budget the information alone fits: the floor
    budget = held / 0.98
    assert seen["information"] <= 0.9 * budget
    _run(tmp_path / "s.h5ad", tmp_path / "out.h5ad", n_jobs=1, covariates=["stratum", "logn"], dispersion=0.2,
         min_mu=0.5, **NO_FILTERS)
    assert seen["spare"] == 0.05 * budget


def test_the_ledger_shows_what_each_phase_holds_and_shares(tmp_path, capsys):
    """With verbose=2 the call prints its budget's ledger: the covariate
    controls' inputs and information held, each step's share, and the
    inputs freed before the perturbations' fits."""
    _screen(tmp_path / "s.h5ad", n_ctrl=400, n_pert=2, n_genes=30)
    cx.tl.nb_offset_test(
        tmp_path / "s.h5ad", perturbation_column="perturbation", control_label="control", covariates=["stratum"],
        output_path=tmp_path / "off.h5ad", verbose=2, n_jobs=1, **NO_FILTERS,
    )
    ledger = next(line for line in capsys.readouterr().out.splitlines() if "memory budget" in line)
    # an entry is "<item>, <amount>[ held| freed]": an item may hold a comma, an amount never does
    items = [entry.rsplit(", ", 1)[0] for entry in ledger.split(": ", 2)[2].split("; ")]
    assert items == [
        "the controls' counts and the designs", "the controls' fit, a block of genes at a time",
        "the controls' coefficient information", "the controls' fit's per-gene arrays", "the information's waves",
        "the controls' counts and the designs", "the controls' fit's per-gene arrays",
        "the fits' blocks of cells, one per thread",
    ]


def test_nb_offset_test_fits_the_covariate_controls_within_what_their_inputs_leave(tmp_path, monkeypatch):
    """The controls' fit takes gene blocks of eight dense controls x genes
    arrays within half of the budget less the counts and designs it holds:
    100 genes where the budget is those inputs and 100 genes' arrays twice."""
    _units(tmp_path / "s.h5ad", n_ctrl=300, n_pert=4, n_genes=400)
    seen = {}
    baseline = cxm_de_nb_offset._design_baseline

    def spy(counts, s, design, levels, **kw):
        seen.update(block_genes=kw["block_genes"], n_ctrl=design.shape[0], design=design.nbytes,
                    counts=counts.data.nbytes + counts.indices.nbytes + counts.indptr.nbytes)
        return baseline(counts, s, design, levels, **kw)

    monkeypatch.setattr(cxm_de_nb_offset, "_design_baseline", spy)
    kwargs = dict(covariates=["stratum", "logn"], dispersion=0.2, min_mu=0.5, n_jobs=1, **NO_FILTERS)
    _run(tmp_path / "s.h5ad", tmp_path / "out.h5ad", **kwargs)
    one_gene = seen["n_ctrl"] * 8 * 8
    budget = seen["counts"] + 2 * seen["design"] + 2 * 100 * one_gene
    assert budget * 0.5 / one_gene > 110  # the whole budget would give the fit more genes
    monkeypatch.setattr(cxm__core_budget, "_resolve_memory_limit_bytes", lambda *args, **kw: budget)
    _run(tmp_path / "s.h5ad", tmp_path / "out.h5ad", **kwargs)
    assert 64 <= seen["block_genes"] <= 100

@pytest.mark.parametrize("design", ["strata", "covariates"])
def test_the_final_pass_by_gene_blocks_gives_the_one_block_result(tmp_path, monkeypatch, design):
    """A budget of 30 kB leaves the final pass a gene or two at a time; on
    20 kB the covariate baseline's information alone (19 kB) is refused."""
    if design == "strata":
        _screen(tmp_path / "s.h5ad", n_ctrl=300, n_pert=4, cells_per=40, n_genes=30)
        kwargs = dict(strata="stratum", cluster="stratum", dispersion=0.3)
    else:
        _units(tmp_path / "s.h5ad", n_ctrl=300, n_pert=4, n_genes=30)
        kwargs = dict(covariates=["stratum", "logn"], cluster="stratum", dispersion=0.2, min_mu=0.5)
    whole = _run(tmp_path / "s.h5ad", tmp_path / "whole.h5ad", n_jobs=1, **kwargs, **NO_FILTERS)
    monkeypatch.setattr(cxm__core_budget, "_resolve_memory_limit_bytes", lambda *args, **kw: 3e4)
    blocked = _run(tmp_path / "s.h5ad", tmp_path / "blocked.h5ad", n_jobs=1, **kwargs, **NO_FILTERS)
    # the cell blocks shrink with the budget too, so sums may differ in their last bits
    np.testing.assert_allclose(blocked.X, whole.X, rtol=1e-10, equal_nan=True)
    for layer in whole.layers:
        np.testing.assert_allclose(blocked.layers[layer], whole.layers[layer], rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(blocked.var["cluster_variance"], whole.var["cluster_variance"], rtol=1e-10)
    if design == "covariates":
        monkeypatch.setattr(cxm__core_budget, "_resolve_memory_limit_bytes", lambda *args, **kw: 2e4)
        with pytest.raises(MemoryError, match="coefficient information"):
            _run(tmp_path / "s.h5ad", tmp_path / "refused.h5ad", n_jobs=1, **kwargs, **NO_FILTERS)


def test_a_gene_whose_controls_lie_below_the_mean_floor_shows_no_false_effect(tmp_path):
    """At min_mu 0.5 a perturbation's mean was held up to the floor while the
    controls' was not, so a gene of low mean came out up-regulated with
    nothing changed, at p 1e-16."""
    n, means = 600, np.r_[0.1, 0.2, 0.4, np.full(27, 5.0)]
    obs = pd.DataFrame({"perturbation": ["ctrl"] * 400 + ["P0"] * 200, "stratum": ["a", "b"] * 300},
                       index=[f"c{i}" for i in range(n)])
    path = tmp_path / "null.h5ad"
    ad.AnnData(sp.csr_matrix(np.random.default_rng(0).poisson(means, (n, 30)).astype(np.float32)),
               obs=obs).write_h5ad(path)
    kw = dict(perturbation_column="perturbation", control_label="ctrl", size_factors=np.ones(n), min_mu=0.5,
              verbose=False)
    for k, baseline in enumerate(({}, {"strata": "stratum"}, {"covariates": ["stratum"]})):
        result = cx.nb_offset_test(path, output_path=tmp_path / f"{k}.h5ad", **kw, **baseline)
        assert 0 <= np.asarray(result.logfoldchanges)[0, :3].min() and np.asarray(result.pvalues)[0].min() > 1e-3


def test_the_stacked_solve_matches_numpy_and_marks_a_matrix_not_definite():
    from crispyx.de.kernels import _cholesky_solve_stack

    rng = np.random.default_rng(0)
    root = rng.normal(size=(5, 7, 12))
    matrices, rhs = root @ root.transpose(0, 2, 1), rng.normal(size=(3, 7, 4))
    which = np.array([4, 0, 2])
    np.testing.assert_allclose(_cholesky_solve_stack(matrices, which, rhs), np.linalg.solve(matrices[which], rhs),
                               rtol=1e-8)
    matrices[0] = 0
    solved = _cholesky_solve_stack(matrices, which, rhs)
    assert np.isnan(solved[1]).all() and np.isfinite(solved[[0, 2]]).all()


@pytest.mark.parametrize("moved", [False, True])
def test_neither_the_input_nor_its_sorted_copy_is_written_over(tmp_path, monkeypatch, moved):
    """A large scattered input is tested through a sorted copy, which the
    result names as its counts; the input itself is not replaced either."""
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *a, **k: True)
    folder = tmp_path / "project"
    folder.mkdir()
    _screen(folder / "screen.h5ad", n_ctrl=300, n_pert=2)
    path = folder / "screen.h5ad"
    kw = dict(perturbation_column="perturbation", control_label="control", verbose=False)
    for test in (cx.nb_offset_test, cx.nb_glm_test):
        with pytest.raises(ValueError, match="is the input file"):
            test(path, output_path=folder / "screen_sorted.h5ad", **kw)
    cx.nb_offset_test(path, output_path=folder / "de.h5ad", **kw)
    if moved:
        folder = folder.rename(tmp_path / "moved")
    before = (folder / "screen.h5ad").read_bytes()
    for name in ("screen", "screen_sorted"):
        with pytest.raises(ValueError, match="is the input file"):
            cx.shrink_lfc(folder / "de.h5ad", output_path=folder / f"{name}.h5ad", verbose=False)
    assert (folder / "screen.h5ad").read_bytes() == before
