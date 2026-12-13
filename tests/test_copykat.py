"""tl.copykat: CopyKAT's method with known normal cells, streamed."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.singlecell import cnv


def _tumour(tmp_path, n: int = 700, per_chromosome: int = 400, seed: int = 0):
    """Counts of 300 normal cells, 250 with chr3 gained and the first half of
    chr5 lost, 150 with chr6 gained as well; six chromosomes; some of the
    normal cells marked as the known reference."""
    rng = np.random.default_rng(seed)
    names = [f"chr{k}" for k in range(1, 7)]
    g = per_chromosome * len(names)
    chromosome = np.repeat(names, per_chromosome)
    start = np.concatenate([np.sort(rng.choice(100_000_000, per_chromosome, replace=False)) for _ in names])
    var = pd.DataFrame({"chromosome": chromosome, "start": start, "end": start + 5_000}, index=[f"g{j}" for j in range(g)])
    kind = np.repeat(["normal", "a", "b"], [300, 250, 150])[:n]
    ratio = {"normal": np.ones(g), "a": np.ones(g), "b": np.ones(g)}
    for k in ("a", "b"):
        ratio[k][chromosome == "chr3"] = 1.5
        ratio[k][(chromosome == "chr5") & (np.arange(g) % per_chromosome < per_chromosome // 2)] = 0.5
    ratio["b"][chromosome == "chr6"] = 1.5
    counts = rng.poisson(rng.gamma(0.8, 1.5, g) * np.vstack([ratio[k] for k in kind]) * rng.uniform(0.6, 1.6, (n, 1)))
    obs = pd.DataFrame({
        "kind": kind,
        "known": np.where((kind == "normal") & (rng.random(n) < 0.7), "normal", "other"),
        "sample": np.where(rng.random(n) < 0.5, "s1", "s2"),
    }, index=[f"c{i}" for i in range(n)])
    path = tmp_path / "tumour.h5ad"
    ad.AnnData(sp.csr_matrix(counts.astype(np.float32)), obs=obs, var=var).write_h5ad(path)
    return path, obs, var


def _cell_types(tmp_path, tumour: dict[str, bool], per_chromosome: int = 400, seed: int = 0, others: int = 400,
                odd_reference: bool = False):
    """Counts of nine normal cell types (100 cells each per sample, all the
    reference) and ``others`` cells of another type per sample, each type with its
    own expression program (5% of the genes three times higher); in a sample
    marked ``True`` the other type has chr3 gained and the first half of chr5
    lost too. With ``odd_reference``, normal type n1 is 1.6 times higher on
    chr1-chr4 (a reference group far from the rest). Six chromosomes."""
    rng = np.random.default_rng(seed)
    names = [f"chr{k}" for k in range(1, 7)]
    g = per_chromosome * len(names)
    chromosome = np.repeat(names, per_chromosome)
    start = np.concatenate([np.sort(rng.choice(100_000_000, per_chromosome, replace=False)) for _ in names])
    var = pd.DataFrame({"chromosome": chromosome, "start": start, "end": start + 5_000}, index=[f"g{j}" for j in range(g)])
    sizes = {**{f"n{i}": 100 for i in range(1, 10)}, "other": others}
    program = {k: np.where(rng.random(g) < 0.05, 3.0, 1.0) for k in sizes}
    if odd_reference:
        program["n1"] = program["n1"] * np.where(np.isin(chromosome, ["chr1", "chr2", "chr3", "chr4"]), 1.6, 1.0)
    changed = np.ones(g)
    changed[chromosome == "chr3"] = 1.5
    changed[(chromosome == "chr5") & (np.arange(g) % per_chromosome < per_chromosome // 2)] = 0.5
    mean, blocks, obs = rng.gamma(0.8, 1.5, g), [], []
    for sample, has_tumour in tumour.items():
        kind = np.repeat(list(sizes), list(sizes.values()))
        ratio = np.vstack([program[k] * (changed if has_tumour and k == "other" else 1) for k in kind])
        blocks.append(rng.poisson(mean * ratio * rng.uniform(0.6, 1.6, (len(kind), 1))))
        obs.append(pd.DataFrame({"type": kind, "known": np.where(kind == "other", "other", "normal"), "sample": sample}))
    obs = pd.concat(obs, ignore_index=True)
    obs.index = [f"c{i}" for i in range(len(obs))]
    path = tmp_path / "cell_types.h5ad"
    ad.AnnData(sp.csr_matrix(np.vstack(blocks).astype(np.float32)), obs=obs, var=var).write_h5ad(path)
    return path, obs


def _checked(path, **kwargs):
    """copykat on :func:`_cell_types`, and its warnings other than CopyKAT's 7,000 genes (not
    other libraries': pandas 3 deprecations from anndata, say)."""
    with pytest.warns(UserWarning) as record:
        cx.tl.copykat(path, reference_key="known", reference_cat="normal", groupby="type", verbose=False, **kwargs)
    own = [str(w.message) for w in record if str(w.message).startswith("tl.copykat:")]
    return ad.read_h5ad(path), [message for message in own if "7,000" not in message]


def test_a_split_by_copy_number_is_checked_against_the_reference_groups(tmp_path):
    path, obs = _cell_types(tmp_path, {"s1": True})
    stored, warned = _checked(path)
    assert warned == []
    calls = stored.obs["copykat_pred"].to_numpy()
    assert (calls == np.where(obs["type"] == "other", "aneuploid", "diploid")).all()
    uns = stored.uns["copykat"]
    clusters, groups = uns["clusters"].iloc[0], uns["reference_groups"]
    assert clusters["aneuploid_found"] and clusters["genome_share"] > uns["cutoff"] + 0.1
    assert sorted(groups["group"]) == [f"n{i}" for i in range(1, 10)] and (groups["cells"] == 100).all()
    assert uns["cutoff"] == groups["genome_share"].max()


def test_a_split_without_copy_number_change_calls_every_cell_diploid(tmp_path):
    path, _ = _cell_types(tmp_path, {"s1": False})
    stored, warned = _checked(path)
    assert (stored.obs["copykat_pred"] == "diploid").all()
    clusters = stored.uns["copykat"]["clusters"].iloc[0]
    assert not clusters["aneuploid_found"] and clusters["genome_share"] <= stored.uns["copykat"]["cutoff"]
    assert clusters["aneuploid"] > 0  # the split was made, and found to be no copy-number change
    assert len(warned) == 1 and "all cells (0." in warned[0] and "every cell of these batches is called diploid" in warned[0]


def test_each_batch_gets_its_own_verdict_against_the_pooled_groups(tmp_path):
    path, obs = _cell_types(tmp_path, {"s1": True, "s2": False})
    stored, warned = _checked(path, batch_key="sample")
    calls, sample = stored.obs["copykat_pred"].to_numpy(), obs["sample"].to_numpy()
    assert (calls[sample == "s1"] == np.where(obs["type"][sample == "s1"] == "other", "aneuploid", "diploid")).all()
    assert (calls[sample == "s2"] == "diploid").all()
    clusters = stored.uns["copykat"]["clusters"].set_index("batch")["aneuploid_found"]
    assert clusters.to_dict() == {"s1": True, "s2": False}
    assert len(warned) == 1 and warned[0].startswith("tl.copykat: s2 (0.")
    assert stored.uns["copykat"]["reference_groups"]["batch"].value_counts().to_dict() == {"s1": 9, "s2": 9}


def test_an_aneuploid_cluster_smaller_than_the_reference_groups_is_not_confirmed(tmp_path):
    # 60 tumour cells: their cut is copy number, but a mean of 60 cells is noisier than the
    # groups of 100 reference cells the limit comes from, so the check cannot confirm it.
    path, obs = _cell_types(tmp_path, {"s1": True}, others=60)
    stored, warned = _checked(path)
    clusters = stored.uns["copykat"]["clusters"].iloc[0]
    assert clusters["aneuploid"] < 100 and not clusters["aneuploid_found"]
    assert (stored.obs["copykat_pred"] == "diploid").all()
    assert len(warned) == 1 and "smaller than min_group_cells=100" in warned[0] and "all cells (" in warned[0]


def test_a_high_cut_off_names_the_reference_group_setting_it(tmp_path):
    path, _ = _cell_types(tmp_path, {"s1": True}, odd_reference=True)
    stored, warned = _checked(path)
    cutoff = stored.uns["copykat"]["cutoff"]
    groups = stored.uns["copykat"]["reference_groups"].set_index("group")["genome_share"]
    assert cutoff > 0.25 and groups.idxmax() == "n1"
    high = [w for w in warned if "cut-off is" in w]
    assert len(high) == 1 and "reference group 'n1' (100 cells)" in high[0]
    assert f"over {cutoff:.0%} of the genome" in high[0]
    # The usual reference stays below it, with no such warning.
    path, _ = _cell_types(tmp_path, {"s1": True})
    stored, warned = _checked(path)
    assert stored.uns["copykat"]["cutoff"] <= 0.25 and not any("cut-off is" in w for w in warned)


def test_too_few_reference_groups_leave_the_split_unchecked(tmp_path):
    path, _, _ = _tumour(tmp_path)
    # The reference cells are one group, with no other reference cells beside it.
    with pytest.warns(UserWarning, match=r"0 group\(s\) of at least min_group_cells=100 reference cells, fewer than "
                                         r"the 9 needed .* without checking"):
        cx.tl.copykat(path, reference_key="known", reference_cat="normal", groupby="kind", min_reference_cells=50,
                      verbose=False)
    # Three groups of about 70 reference cells, beside about 140 others: eligible at min_group_cells=50, still too few.
    cx.write_obs(path, cx.load_obs(path).assign(kind=lambda o: np.where(
        o["kind"] == "normal", "normal" + pd.Series(np.arange(len(o)) % 3, index=o.index).astype(str), o["kind"])))
    with pytest.warns(UserWarning, match=r"3 group\(s\) of at least min_group_cells=50 .* fewer than the 9"):
        cx.tl.copykat(path, reference_key="known", reference_cat="normal", groupby="kind", min_reference_cells=50,
                      min_group_cells=50, verbose=False)
    with pytest.warns(UserWarning, match=r"0 group\(s\) .* \(no groupby\), fewer than the 9"):
        cx.tl.copykat(path, reference_key="known", reference_cat="normal", min_reference_cells=50, verbose=False)


def _run(path, **kwargs):
    kwargs = {"reference_key": "known", "reference_cat": "normal", "min_reference_cells": 50, "verbose": False, **kwargs}
    with pytest.warns(UserWarning) as record:  # the reference here is one cell type: the split goes unchecked
        cx.tl.copykat(path, **kwargs)
    assert any("CopyKAT asks for 7,000" in str(w.message) for w in record)
    return ad.read_h5ad(path)


def test_smoothing_is_the_local_level_smoother():
    """The banded solve gives the smoothed state of a random walk observed
    with noise, as statsmodels' Kalman smoother does."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(0, 0.1, 120)) + rng.normal(0, 1, 120)
    model = sm.tsa.UnobservedComponents(y, "local level")
    expected = model.smooth([1.0, 0.01]).smoothed_state[0]  # irregular and level variances
    got = cnv._dlm_smooth(y[None, :], [0, 120], 0.01)[0]
    np.testing.assert_allclose(got, expected, atol=1e-4)
    # Stretches are smoothed apart; a single gene is left as it is.
    apart = cnv._dlm_smooth(np.vstack([y, 2 * y]), [0, 50, 51, 120], 0.01)
    np.testing.assert_allclose(apart[0, :50], cnv._dlm_smooth(y[None, :50], [0, 50], 0.01)[0])
    assert apart[0, 50] == y[50] and np.allclose(apart[1], 2 * apart[0])


def test_gamma_ks_distance():
    from scipy.stats import gamma, ks_2samp

    shape, rate = np.array([26.0, 30.0, 26.0]), np.array([26.0, 26.0, 26.0])
    other_shape, other_rate = np.array([26.0, 26.0, 40.0]), np.array([26.0, 26.0, 26.0])
    got = cnv._gamma_ks(shape, rate, other_shape, other_rate)
    assert got[0] == 0
    for k in (1, 2):
        draws = [gamma(a[k], scale=1 / b[k]).rvs(200_000, random_state=k) for a, b in ((shape, rate), (other_shape, other_rate))]
        assert abs(got[k] - ks_2samp(*draws).statistic) < 0.01


def test_windows_are_blocks_of_genes():
    var = pd.DataFrame({
        "chromosome": ["chr2"] * 7 + ["chr1"] * 3 + ["chrM"],
        "start": [70, 10, 30, 20, 60, 50, 40, 5, 3, 4, 1], "end": [75, 15, 35, 25, 65, 55, 45, 9, 9, 9, 2],
    }, index=[f"g{j}" for j in range(11)])
    order, window_of, chr_pos, windows = cnv._gene_blocks(var, 3)
    assert var.index[order].tolist() == ["g8", "g9", "g7", "g1", "g3", "g2", "g6", "g5", "g4", "g0"]  # chr1, then chr2
    assert window_of.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2] and chr_pos == {"chr1": 0, "chr2": 1}  # the tail joins
    assert windows["genes"].tolist() == [3, 3, 4] and windows["first_gene"].tolist() == ["g8", "g1", "g6"]
    assert windows["start"].tolist() == [3, 10, 40] and windows["end"].tolist() == [9, 35, 75]
    assert cnv._gene_blocks(var, 100)[3]["genes"].tolist() == [3, 7]  # fewer genes than a window: one block


def test_aneuploid_cells_and_their_segments(tmp_path):
    path, obs, _ = _tumour(tmp_path)
    stored = _run(path, groupby="kind")
    calls = stored.obs["copykat_pred"]
    assert calls.cat.categories.tolist() == ["aneuploid", "diploid", "not defined"]
    assert (calls[obs["kind"] == "normal"] == "diploid").all() and (calls[obs["kind"] != "normal"] == "aneuploid").all()
    uns = stored.uns["copykat"]
    values, windows = stored.obsm["X_copykat"], uns["windows"]
    assert values.shape == (700, len(windows)) and values.dtype == np.float32 and windows["genes"].sum() <= 2400
    clusters = uns["clusters"].iloc[0]
    assert (clusters["diploid"], clusters["aneuploid"]) == (300, 400) and clusters["reference_in_aneuploid"] == 0
    # One group of reference cells: the split stands unchecked.
    assert np.isnan(clusters["genome_share"]) and clusters["aneuploid_found"] and np.isnan(uns["cutoff"])
    assert "pvalue" not in uns["clusters"].columns
    # Gains and losses show on their chromosomes alone; the half of chr5 lost ends at a breakpoint.
    table = cx.tl.cnv_summary(path, "kind", use_rep="copykat").set_index("kind")
    assert table.loc["a", "chr3"] > 0.08 and table.loc["a", "chr5"] < -0.04 and table.loc["b", "chr6"] > 0.08
    assert table.loc["normal"].drop(["cells", "score"]).abs().max() < 0.02 and abs(table.loc["a", "chr1"]) < 0.03
    chr5 = windows.index[windows["chromosome"] == "chr5"]
    lost = values[(obs["kind"] != "normal").to_numpy()][:, chr5].mean(axis=0)
    half = len(chr5) // 2
    assert lost[:half - 1].max() < -0.1 < lost[half + 1:].min()
    segments = uns["segments"]
    middle = chr5[half]
    assert ((segments["first_window"] - middle).abs() <= 1).any()
    assert segments["genes"].sum() == windows["genes"].sum() and (segments["batch"] == "all cells").all()
    # Each cell is centred over its genes.
    np.testing.assert_allclose(values @ windows["genes"].to_numpy(), 0, atol=1e-2)


def test_one_excluded_gene_as_a_string(tmp_path):
    path, _, _ = _tumour(tmp_path)
    assert _run(path, exclude_genes="g0").uns["copykat"]["windows"]["first_gene"].iloc[0] != "g0"
    assert _run(path).uns["copykat"]["windows"]["first_gene"].iloc[0] == "g0"


def test_cells_left_out_are_not_defined(tmp_path):
    path, obs, var = _tumour(tmp_path)
    adata = ad.read_h5ad(path)
    X = adata.X.toarray()
    X[5, 30:] = 0                                           # fewer than min_genes genes
    X[9, (var["chromosome"] == "chr2").to_numpy()] = 0      # no gene on one chromosome
    adata.X = sp.csr_matrix(X)
    adata.write_h5ad(path)
    stored = _run(path)
    assert stored.obs["copykat_pred"].iloc[[5, 9]].tolist() == ["not defined", "not defined"]
    assert not stored.obsm["X_copykat"][[5, 9]].any() and (stored.obs["copykat_pred"] == "not defined").sum() == 2


def test_batches_are_run_apart_and_chunks_do_not_matter(tmp_path, monkeypatch):
    path, obs, _ = _tumour(tmp_path)
    # Every placed gene kept, so that a sample alone keeps the same ones.
    genes = {"low_dr": 0, "up_dr": 0}
    together = _run(path, batch_key="sample", groupby="kind", chunk_size=90, **genes)
    assert sorted(together.uns["copykat"]["clusters"]["batch"]) == ["s1", "s2"]
    for sample in ("s1", "s2"):
        rows = (obs["sample"] == sample).to_numpy()
        alone = tmp_path / f"{sample}.h5ad"
        ad.read_h5ad(path)[rows].write_h5ad(alone)
        expected = _run(alone, groupby="kind", **genes)
        np.testing.assert_allclose(together.obsm["X_copykat"][rows], expected.obsm["X_copykat"], atol=1e-5)
        assert (together.obs["copykat_pred"][rows].to_numpy() == expected.obs["copykat_pred"].to_numpy()).all()
    # Nor does the memory limit, which decides how many batches' reference cells are read at a time.
    monkeypatch.setattr(cnv, "_resolve_memory_limit_bytes", lambda *a: 1e12)
    one_read = _run(path, batch_key="sample", groupby="kind", chunk_size=90, **genes)
    np.testing.assert_array_equal(one_read.obsm["X_copykat"], together.obsm["X_copykat"])
    monkeypatch.undo()
    other = _run(path, batch_key="sample", groupby="kind", chunk_size=700, **genes)
    np.testing.assert_allclose(other.obsm["X_copykat"], together.obsm["X_copykat"], atol=1e-5)
    # More cells than Ward's method takes: the others join the nearer cluster.
    monkeypatch.setattr(cnv, "_WARD_CELLS", 120)
    sampled = _run(path, groupby="kind")
    kind = obs["kind"].to_numpy()
    assert (sampled.obs["copykat_pred"].to_numpy() == np.where(kind == "normal", "diploid", "aneuploid")).all()


def test_groups_that_occur_and_cells_without_one(tmp_path):
    """The consensus profiles are those of the batch and group pairs that
    occur; a cell without a group still gets its values and call."""
    path, obs, _ = _tumour(tmp_path)
    plain = _run(path, batch_key="sample", groupby="kind")
    # Each sample its own group labels: 6 pairs of 2 x 6, none shared.
    cx.write_obs(path, obs.assign(own=obs["sample"] + "_" + obs["kind"]))
    own = _run(path, batch_key="sample", groupby="own")
    np.testing.assert_array_equal(own.obsm["X_copykat"], plain.obsm["X_copykat"])
    unlabelled = obs.assign(own=(obs["sample"] + "_" + obs["kind"]).where(np.arange(len(obs)) % 5 > 0))
    cx.write_obs(path, unlabelled)
    some = _run(path, batch_key="sample", groupby="own")
    assert (some.obs["copykat_pred"] != "not defined").all()
    assert (some.obs["copykat_pred"].to_numpy() == plain.obs["copykat_pred"].to_numpy()).mean() > 0.99
    cx.write_obs(path, obs.assign(own=np.nan))  # no group at all: each batch as one
    assert (_run(path, batch_key="sample", groupby="own").obs["copykat_pred"] != "not defined").all()


def test_a_chromosome_with_too_few_genes_is_left_out(tmp_path):
    """Fewer genes than a cell must detect there would leave every cell out."""
    path, _, var = _tumour(tmp_path)
    var = var.copy()
    var.loc[var.index[:3], "chromosome"] = "chr7"
    cx.write_var(path, var)
    with pytest.warns(UserWarning, match="chr7 left out: fewer than n_gene_chr=5 genes"):
        cx.tl.copykat(path, reference_key="known", reference_cat="normal", min_reference_cells=50, verbose=False)
    stored = ad.read_h5ad(path)
    assert "chr7" not in stored.uns["copykat"]["chr_pos"] and (stored.obs["copykat_pred"] != "not defined").all()


def test_arguments_and_memory_are_checked_before_the_passes(tmp_path, monkeypatch):
    """A wrong chunk_size before any read; a limit the result, or the result
    and the fewest cells of a chunk, do not fit in before the smoothing."""
    path, _, _ = _tumour(tmp_path)
    kwargs = {"reference_key": "known", "reference_cat": "normal", "min_reference_cells": 50, "verbose": False}
    windows = len(_run(path).uns["copykat"]["windows"])
    monkeypatch.setattr(cnv, "_dlm_smooth", lambda *a: pytest.fail("the smoothing pass ran"))
    for limit, message in [
        (1_000, rf"the values of 700 cells on {windows} windows need 0.00 GB, more than the 0.00 GB available"),
        (8 * 700 * windows + 1_000, r"beside 0.00 GB for the result and 0.00 GB for the profiles of 1 groups .*, "
                                     r"a block of 2,048 cells read back needs 0.\d+ GB over [\d,]+ genes"),
    ]:
        monkeypatch.setattr(cnv, "_resolve_memory_limit_bytes", lambda *a, limit=limit: limit)
        with pytest.warns(UserWarning, match="CopyKAT asks for 7,000"), pytest.raises(MemoryError, match=message):
            cx.tl.copykat(path, **kwargs)
    monkeypatch.setattr(cnv, "_open_matrix", lambda *a: pytest.fail("a pass ran"))
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        cx.tl.copykat(path, chunk_size=-3, **kwargs)


def test_copykat_errors(tmp_path):
    path, _, var = _tumour(tmp_path)
    kwargs = {"reference_key": "known", "reference_cat": "normal", "verbose": False}
    with pytest.raises(ValueError, match=r"obs\['known'\] has no \['nromal'\]"):
        cx.tl.copykat(path, reference_key="known", reference_cat=["normal", "nromal"], verbose=False)
    normalised = tmp_path / "lognorm.h5ad"
    adata = ad.read_h5ad(path)
    adata.X = adata.X.log1p()
    adata.write_h5ad(normalised)
    with pytest.raises(ValueError, match="the matrix holds values that are not counts"):
        cx.tl.copykat(normalised, **kwargs)
    adata.var_names = ["g0", *adata.var_names[:-1]]
    adata.write_h5ad(normalised)
    with pytest.raises(ValueError, match="var_names are not unique"):
        cx.tl.copykat(normalised, **kwargs)
    with pytest.raises(KeyError, match="obs has no column 'cluster'"):
        cx.tl.copykat(path, groupby="cluster", **kwargs)
    with pytest.raises(ValueError, match=r"fewer than min_reference_cells=1000 reference cells in all cells \(\d+\)"):
        cx.tl.copykat(path, min_reference_cells=1000, **kwargs)
    with pytest.raises(KeyError, match="the file has no layer 'counts'"):
        cx.tl.copykat(path, layer="counts", **kwargs)
    with pytest.raises(ValueError, match="no cell has min_genes=5000 detected genes"):
        cx.tl.copykat(path, min_genes=5000, **kwargs)
    for bad in ({"dlm_ratio": 0}, {"win_size": 0}):
        with pytest.raises(ValueError, match="win_size must be at least 1 and dlm_ratio positive"):
            cx.tl.copykat(path, **bad, **kwargs)
    names = var["chromosome"].str.removeprefix("chr")
    cx.write_var(path, var.assign(chromosome=names))
    with pytest.raises(ValueError, match="no gene is left on a chromosome named 'chr\\*'"):
        cx.tl.copykat(path, **kwargs)
    cx.write_var(path, var)
    cx.write_var(path, var.drop(columns="end"))
    with pytest.raises(ValueError, match=r"var has no \['end'\]: add the genes' positions"):
        cx.tl.copykat(path, **kwargs)
