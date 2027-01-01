"""pp.compare_controls: are unassigned cells like cells with a non-targeting guide?"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import crispyx as cx


def _screen(tmp_path, shift):
    """Four non-targeting guides (60 cells each) and 400 unassigned cells; in
    the unassigned cells 20 genes are scaled by ``shift``."""
    rng = np.random.default_rng(0)
    n_genes = 100
    guides = np.array([f"NT{k}" for k in range(4) for _ in range(60)] + ["unassigned"] * 400)
    mu = rng.lognormal(np.log(5), 1.0, n_genes)
    mean = np.tile(mu, (guides.size, 1)) * rng.lognormal(0, 0.2, guides.size)[:, None]
    mean[np.ix_(guides == "unassigned", np.arange(20))] *= shift
    counts = rng.negative_binomial(5, 5 / (5 + mean)).astype(np.float32)
    path = tmp_path / "screen.h5ad"
    ad.AnnData(counts, obs=pd.DataFrame({"guide": guides}, index=[f"c{i}" for i in range(guides.size)]),
               var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)
    return path


@pytest.mark.parametrize("shift", [1.0, 3.0], ids=["alike", "shifted"])
def test_compare_controls_flags_reference_cells_that_differ(tmp_path, shift):
    path = _screen(tmp_path, shift)
    table = cx.pp.compare_controls(path, guide_column="guide", controls=[f"NT{k}" for k in range(4)],
                                   reference="unassigned", work_dir=tmp_path / "work", n_jobs=1, verbose=False)
    guides = table.drop(index="all control guides")
    assert list(guides.index) == ["NT0", "NT1", "NT2", "NT3"]
    assert (guides["cells"] == 60).all() and table.loc["all control guides", "cells"] == 240
    assert (tmp_path / "work" / "compare_controls.csv").exists()
    # against other genuine controls: next to nothing either way
    assert guides["vs other controls: hits"].max() <= 2
    if shift == 1.0:
        assert guides["vs reference: hits"].max() <= 2
        assert table.loc["all control guides", "vs reference: hits"] <= 2
    else:  # the shifted genes are found against the reference, not among the guides
        assert (guides["vs reference: hits"] >= 15).all()
        assert table.loc["all control guides", "vs reference: hits"] >= 18


def test_control_guide_correlation_shows_guides_that_share_variation(tmp_path):
    """NT0 and NT1 share a shift in 30 genes (a batch, an off-target effect):
    their deviation profiles correlate; unrelated guides do not."""
    rng = np.random.default_rng(1)
    n_genes = 300
    guides = np.array([f"NT{k}" for k in range(5) for _ in range(150)] + ["unassigned"] * 600)
    mean = np.tile(rng.lognormal(np.log(8), 1.0, n_genes), (guides.size, 1))
    shared = np.isin(guides, ["NT0", "NT1"])
    mean[np.ix_(shared, np.arange(30))] *= 2.5
    mean[np.ix_(guides == "unassigned", np.arange(30, 60))] *= 2.0
    counts = rng.negative_binomial(10, 10 / (10 + mean)).astype(np.float32)
    path = tmp_path / "screen.h5ad"
    ad.AnnData(counts, obs=pd.DataFrame({"guide": guides}, index=[f"c{i}" for i in range(guides.size)]),
               var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)
    corr = cx.pp.control_guide_correlation(path, guide_column="guide", controls=[f"NT{k}" for k in range(5)],
                                           reference="unassigned", chunk_size=100)
    assert list(corr.index) == [f"NT{k}" for k in range(5)] + ["unassigned (reference)"]
    assert corr.attrs["n_cells"]["NT0"] == 150 and corr.attrs["n_cells"]["unassigned (reference)"] == 600
    np.testing.assert_allclose(np.diag(corr), 1.0)
    assert corr.loc["NT0", "NT1"] > 0.5
    others = corr.loc[["NT2", "NT3", "NT4"], ["NT2", "NT3", "NT4"]].to_numpy()
    assert np.abs(others[np.triu_indices(3, 1)]).max() < corr.loc["NT0", "NT1"]
    ax = cx.pl.control_guide_correlation(corr)
    assert [t.get_text() for t in ax.get_yticklabels()][0].endswith(")")


def test_control_guide_correlation_within_strata_leaves_the_guides_own(tmp_path):
    """NT0 to NT3 lie mostly in lane b, which shifts 100 genes: they correlate
    through it. NT4 and NT5 share a shift of their own in both lanes."""
    rng = np.random.default_rng(2)
    n_genes, n_guides = 300, 10
    guides = np.repeat([f"NT{k}" for k in range(n_guides)], 200)
    lane = np.where(rng.random(guides.size) < np.where(np.isin(guides, ["NT0", "NT1", "NT2", "NT3"]), 0.8, 0.2), "b", "a")
    mean = np.tile(rng.lognormal(np.log(8), 1.0, n_genes), (guides.size, 1))
    mean[np.ix_(lane == "b", np.arange(100))] *= 2.0
    mean[np.ix_(np.isin(guides, ["NT4", "NT5"]), np.arange(200, 230))] *= 1.8
    obs = pd.DataFrame({"guide": guides, "lane": lane}).rename(index=str)
    path = tmp_path / "screen.h5ad"
    ad.AnnData(rng.negative_binomial(10, 10 / (10 + mean)).astype(np.float32), obs=obs,
               var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)
    kw = dict(guide_column="guide", controls=[f"NT{k}" for k in range(n_guides)], chunk_size=300)
    plain, within = cx.pp.control_guide_correlation(path, **kw), cx.pp.control_guide_correlation(path, strata="lane", **kw)
    lanes = np.triu_indices(4, 1)
    assert plain.iloc[:4, :4].to_numpy()[lanes].min() > 0.7
    assert np.abs(within.iloc[:4, :4].to_numpy()[lanes]).max() < 0.4
    assert within.loc["NT4", "NT5"] > 0.7

    obs.loc["0", "lane"] = np.nan
    cx.write_obs(path, obs)
    with pytest.raises(ValueError, match="missing for 1 of the cells"):
        cx.pp.control_guide_correlation(path, strata="lane", **kw)


def _guide_file(path, groups, *, n_genes=300, seed=0):
    """``groups``: (guide, lane, cells, the guide's fold change of the first 60 genes)."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(np.log(8), 1.0, n_genes)
    first = np.arange(n_genes) < 60
    counts = np.vstack([rng.negative_binomial(10, 10 / (10 + base * np.where(first, fold, 1.0)), (size, n_genes))
                        for _, _, size, fold in groups]).astype(np.float32)
    obs = pd.DataFrame({name: np.repeat([group[i] for group in groups], [group[2] for group in groups])
                        for i, name in enumerate(("guide", "lane"))}).rename(index=str)
    ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)
    return dict(guide_column="guide", controls=[f"NT{k}" for k in range(9)])


def test_a_large_control_guide_does_not_make_the_others_correlate(tmp_path):
    """NT0 has an effect and 15 times the cells of the others in lane a, whose average it would be."""
    groups = [("NT0", "a", 1500, 1.6)] + [(f"NT{k}", lane, 100, 1.0) for k in range(1, 9) for lane in "ab"]
    kw = _guide_file(tmp_path / "s.h5ad", groups)
    with pytest.warns(UserWarning, match="worth fewer than 5 of equal size .* the guides NT0"):
        within = cx.pp.control_guide_correlation(tmp_path / "s.h5ad", strata="lane", **kw)
    assert len(within) == 8 and abs(np.median(within.to_numpy()[np.triu_indices(8, 1)])) < 0.2


@pytest.mark.parametrize("groups", [
    [(f"NT{k}", f"lane{k // 2}", 200, 1.8 if k < 2 else 1.0) for k in range(8)],  # two guides a lane mirror each other
    [(f"NT{k}", f"lane{(k + j) % 8}", 200 if j == 0 else 1, 1.0) for k in range(8) for j in range(2)],  # stray cells
    [("NT0", "a", 1500, 1.6)] + [(f"NT{k}", "a", 100, 1.0) for k in range(1, 9)],  # one guide is most of the cells
], ids=["pairs", "stray cells", "a large guide"])
def test_strata_that_cannot_tell_one_guide_from_the_others_are_refused(tmp_path, groups):
    kw = _guide_file(tmp_path / "s.h5ad", groups)
    with pytest.raises(ValueError, match="in strata whose control guides are worth 5 of equal size"):
        cx.pp.control_guide_correlation(tmp_path / "s.h5ad", strata="lane", **kw)


def test_one_stratum_gives_the_correlation_without_strata(tmp_path):
    kw = _guide_file(tmp_path / "s.h5ad", [(f"NT{k}", "a", 50 + 40 * k, 1.0 + 0.1 * (k % 3)) for k in range(9)])
    plain = cx.pp.control_guide_correlation(tmp_path / "s.h5ad", **kw)
    pd.testing.assert_frame_equal(plain, cx.pp.control_guide_correlation(tmp_path / "s.h5ad", strata="lane", **kw))


def test_strata_of_few_control_guides_are_left_out_and_said(tmp_path):
    """NT0 is alone in lane x, and most of NT1 in lane y; the reference lies in lanes a and z."""
    groups = [("NT0", "x", 100, 1.0), ("NT1", "y", 80, 1.0), ("NT1", "a", 60, 1.0)]
    groups += [(f"NT{k}", "a", 100, 1.0) for k in range(2, 7)] + [("none", "a", 60, 1.0), ("none", "z", 40, 1.0)]
    kw = _guide_file(tmp_path / "s.h5ad", groups)
    with pytest.warns(UserWarning, match=r"220 of 840 cells .* \(40 of them reference cells\), and with them the guides NT0\."):
        corr = cx.pp.control_guide_correlation(tmp_path / "s.h5ad", strata="lane", reference="none", **kw)
    assert corr.attrs["n_cells"] == {"NT1": 60, **{f"NT{k}": 100 for k in range(2, 7)}, "none (reference)": 60}
    assert np.isfinite(corr.to_numpy()).all()
    cx.pl.control_guide_correlation(corr)
    _guide_file(tmp_path / "far.h5ad", groups[:-2] + [("none", "z", 40, 1.0)])
    with pytest.raises(ValueError, match="no reference cell lies in a stratum"):
        cx.pp.control_guide_correlation(tmp_path / "far.h5ad", strata="lane", reference="none", **kw)


def test_compare_controls_needs_two_control_guides(tmp_path):
    path = _screen(tmp_path, 1.0)
    with pytest.raises(ValueError, match="at least two control guides"):
        cx.pp.compare_controls(path, guide_column="guide", controls=["NT0"], reference="unassigned",
                               work_dir=tmp_path / "work", verbose=False)


def test_compare_controls_refuses_nb_glm_arguments_it_sets_itself(tmp_path):
    path = _screen(tmp_path, 1.0)
    with pytest.raises(TypeError, match="force"):
        cx.pp.compare_controls(path, guide_column="guide", controls=["NT0", "NT1"], reference="unassigned",
                               work_dir=tmp_path / "work", force=False)
