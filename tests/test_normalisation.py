"""Regression tests to ensure streaming normalisation matches Scanpy."""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import norm, rankdata
from scipy.stats import t as t_dist

import crispyx.io.h5 as cxm_io_h5
import crispyx.io.stream as cxm_io_stream
from crispyx.de.methods import t_test, wilcoxon_test
from crispyx.de.statistics import _tie_correction
from crispyx.effects.pseudobulk import compute_normalized_effects
from crispyx.io.backed import ensure_gene_symbol_column


def _to_dense(matrix):
    """Convert sparse or dense matrix to numpy array."""
    if sp.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


@pytest.fixture
def small_adata(tmp_path):
    counts = np.array(
        [
            [1, 0, 3, 0],
            [0, 2, 1, 0],
            [4, 0, 0, 1],
            [3, 1, 0, 0],
            [0, 0, 2, 2],
            [1, 0, 1, 3],
        ],
        dtype=float,
    )
    obs = pd.DataFrame(
        {
            "perturbation": ["ctrl", "ctrl", "A", "A", "B", "B"],
        },
        index=[f"cell_{i}" for i in range(counts.shape[0])],
    )
    var = pd.DataFrame(
        {"gene_symbols": ["G1", "G2", "G3", "G4"]},
        index=[f"g{i}" for i in range(counts.shape[1])],
    )
    # Use sparse matrix for t_test compatibility
    adata = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    path = tmp_path / "small.h5ad"
    adata.write(path)
    return path, adata


def _log_normalise_sparse(adata: ad.AnnData, path: Path) -> ad.AnnData:
    """Return a log-normalised sparse copy written to ``path``."""

    normalised = adata.copy()
    sc.pp.normalize_total(normalised, target_sum=1e4)
    sc.pp.log1p(normalised)
    normalised.X = sp.csr_matrix(normalised.X)
    normalised.write(path)
    return normalised


def _assert_t_test_matches_scanpy(path, adata, tmp_path):
    # t_test expects normalized/log-transformed data
    # Create normalized version for testing
    norm_adata = adata.copy()
    sc.pp.normalize_total(norm_adata, target_sum=1e4)
    sc.pp.log1p(norm_adata)
    norm_adata.X = sp.csr_matrix(norm_adata.X) if not sp.issparse(norm_adata.X) else norm_adata.X
    norm_path = tmp_path / "small_norm.h5ad"
    norm_adata.write(norm_path)
    
    results = t_test(
        norm_path,
        perturbation_column="perturbation",
        control_label="ctrl",
        gene_name_column="gene_symbols",
        cell_chunk_size=2,
        output_dir=tmp_path,
    )

    output_path = tmp_path / "small_norm_cx_t_test.h5ad"
    assert output_path.exists()

    # Use the same normalized adata for expected values
    ctrl_mask = norm_adata.obs["perturbation"] == "ctrl"
    ctrl_data = _to_dense(norm_adata[ctrl_mask].X)
    ctrl_mean = ctrl_data.mean(axis=0)
    if ctrl_data.shape[0] > 1:
        ctrl_var = ctrl_data.var(axis=0, ddof=1)
    else:
        ctrl_var = np.zeros_like(ctrl_mean)
    raw_ctrl_X = adata[ctrl_mask].X
    ctrl_expr = np.asarray(_to_dense(raw_ctrl_X) > 0).sum(axis=0).ravel()

    for label, result in results.items():
        mask = norm_adata.obs["perturbation"] == label
        pert_data = _to_dense(norm_adata[mask].X)
        mean = pert_data.mean(axis=0)
        if pert_data.shape[0] > 1:
            var = pert_data.var(axis=0, ddof=1)
        else:
            var = np.zeros_like(mean)
        effect = mean - ctrl_mean
        n_ctrl = ctrl_data.shape[0]
        n_pert = pert_data.shape[0]
        var_term_ctrl = ctrl_var / n_ctrl
        var_term_pert = var / n_pert
        se = np.sqrt(var_term_ctrl + var_term_pert)
        raw_pert_X = adata[mask].X
        pert_expr = np.asarray(_to_dense(raw_pert_X) > 0).sum(axis=0).ravel()
        total_expr = ctrl_expr + pert_expr
        valid = se > 0
        z = np.zeros_like(effect)
        pvalue = np.ones_like(effect)
        z[valid] = effect[valid] / se[valid]
        # Welch-Satterthwaite degrees of freedom for Welch's t-test
        numerator = (var_term_ctrl + var_term_pert) ** 2
        denominator = np.zeros_like(numerator)
        if n_ctrl > 1:
            denominator += (var_term_ctrl ** 2) / (n_ctrl - 1)
        if n_pert > 1:
            denominator += (var_term_pert ** 2) / (n_pert - 1)
        df_welch = np.where(denominator > 0, numerator / denominator, 1e6)
        df_welch = np.clip(df_welch, 1.0, None)
        pvalue[valid] = 2 * t_dist.sf(np.abs(z[valid]), df_welch[valid])

        # Use looser tolerance due to float32 intermediate values in crispyx
        # (matches scanpy's approach for memory efficiency)
        np.testing.assert_allclose(result.mean_difference, effect, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(result.statistic, z, rtol=1e-3, atol=0.1)
        # p-values need slightly looser tolerance for Welch df calculations with float32 intermediates
        np.testing.assert_allclose(result.pvalue, pvalue, rtol=1e-3, atol=1e-6)
        assert result.result_path == output_path


@pytest.mark.parametrize("method", ["mean_log1p", "log_mean"])
def test_normalized_effects_match_scanpy(small_adata, tmp_path, method):
    """mean_log1p: mean(log1p(x)) - control; log_mean: log1p(mean(x)) - control."""
    path, adata = small_adata
    result = compute_normalized_effects(
        path,
        perturbation_column="perturbation",
        control_label="ctrl",
        method=method,
        gene_name_column="gene_symbols",
        chunk_size=2,
        output_dir=tmp_path,
    )
    assert result.path == tmp_path / "small_cx_normalized_effects.h5ad"
    result_mem = result.to_memory()
    result.close()

    sc_adata = adata.copy()
    sc.pp.normalize_total(sc_adata, target_sum=1e4)
    if method == "mean_log1p":
        sc.pp.log1p(sc_adata)
    values = _to_dense(sc_adata.X)
    labels = sc_adata.obs["perturbation"].to_numpy()

    def summary(mask):
        mean = values[mask].mean(axis=0)
        return mean if method == "mean_log1p" else np.log1p(mean)

    control = summary(labels == "ctrl")
    expected = np.vstack([summary(labels == label) - control for label in result_mem.obs.index])
    assert list(result_mem.var_names) == sc_adata.var["gene_symbols"].to_list()
    np.testing.assert_allclose(result_mem.X, expected, rtol=1e-8, atol=1e-8)


def test_t_test_matches_scanpy(small_adata, tmp_path):
    path, adata = small_adata
    _assert_t_test_matches_scanpy(path, adata, tmp_path)


def test_t_test_accepts_integer_counts(small_adata, tmp_path):
    path, adata = small_adata
    adata_int = adata.copy()
    # Convert to sparse integer matrix
    adata_int.X = sp.csr_matrix(np.asarray(adata_int.X.toarray(), dtype=np.int32))
    int_path = tmp_path / "small_int.h5ad"
    adata_int.write(int_path)

    _assert_t_test_matches_scanpy(int_path, adata_int, tmp_path)


def test_wilcoxon_test_matches_scanpy(small_adata, tmp_path):
    path, adata = small_adata
    norm_path = tmp_path / "small_log_norm.h5ad"
    norm_adata = _log_normalise_sparse(adata, norm_path)
    results = wilcoxon_test(
        norm_path,
        perturbation_column="perturbation",
        control_label="ctrl",
        gene_name_column="gene_symbols",
        chunk_size=2,
        output_dir=tmp_path,
    )

    output_path = tmp_path / "small_log_norm_cx_wilcoxon.h5ad"
    assert output_path.exists()

    log_data = np.asarray(norm_adata.X.toarray())
    ctrl_mask = norm_adata.obs["perturbation"] == "ctrl"
    control_values = log_data[ctrl_mask]
    control_n = float(control_values.shape[0])

    for label, result in results.items():
        mask = norm_adata.obs["perturbation"] == label
        pert_values = log_data[mask]
        pert_n = float(pert_values.shape[0])

        effects = []
        stats = []
        pvals = []
        for gene in range(adata.n_vars):
            combined = np.concatenate([pert_values[:, gene], control_values[:, gene]])[:, None]
            ranks = rankdata(combined, axis=0)
            rank_sum = float(ranks[: pert_values.shape[0]].sum())
            tie = float(_tie_correction(ranks)[0])
            expected = pert_n * (pert_n + control_n + 1.0) / 2.0
            std = float(np.sqrt(tie * pert_n * control_n * (pert_n + control_n + 1.0) / 12.0))
            u_stat = float(rank_sum - pert_n * (pert_n + 1.0) / 2.0)
            effect = u_stat / (control_n * pert_n)  # AUC
            if std == 0 or np.isnan(std):
                # Every value tied: crispyx reports the test as undefined
                # (NaN), where Scanpy reports z = 0, p = 1.
                effects.append(np.nan)
                stats.append(np.nan)
                pvals.append(np.nan)
            else:
                effects.append(effect)
                z = (rank_sum - expected) / std
                stats.append(float(z))
                pvals.append(float(2 * norm.sf(abs(z))))

        np.testing.assert_allclose(result.auc, np.asarray(effects), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(result.statistic, np.asarray(stats), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(result.pvalue, np.asarray(pvals), atol=1e-9, rtol=1e-7)
        assert result.result_path == output_path


def test_ensure_gene_symbol_column_fallback_to_index():
    counts = np.zeros((2, 2))
    obs = pd.DataFrame(index=["cell1", "cell2"])
    var = pd.DataFrame(
        {"Ensembl_ID": ["ENS0001", "ENS0002"]},
        index=["GeneA", "GeneB"],
    )
    adata = ad.AnnData(counts, obs=obs, var=var)

    names = ensure_gene_symbol_column(adata, "gene_symbols")

    assert list(names) == ["GeneA", "GeneB"]


def test_t_test_with_n_jobs(small_adata, tmp_path):
    """Test that t_test works with n_jobs parameter."""
    path, adata = small_adata
    norm_path = tmp_path / "small_norm_njobs.h5ad"
    _log_normalise_sparse(adata, norm_path)
    
    # Run with n_jobs=2
    results_parallel = t_test(
        norm_path,
        perturbation_column="perturbation",
        control_label="ctrl",
        gene_name_column="gene_symbols",
        cell_chunk_size=2,
        output_dir=tmp_path,
        data_name="parallel",
        n_jobs=2,
    )
    
    # Run without parallelization
    results_serial = t_test(
        norm_path,
        perturbation_column="perturbation",
        control_label="ctrl",
        gene_name_column="gene_symbols",
        cell_chunk_size=2,
        output_dir=tmp_path,
        data_name="serial",
        n_jobs=1,
    )
    
    # Results should be identical
    assert set(results_parallel.keys()) == set(results_serial.keys())
    for label in results_parallel.keys():
        np.testing.assert_allclose(
            results_parallel[label].mean_difference,
            results_serial[label].mean_difference,
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            results_parallel[label].statistic,
            results_serial[label].statistic,
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            results_parallel[label].pvalue,
            results_serial[label].pvalue,
            rtol=1e-10,
            atol=1e-10,
        )


def test_wilcoxon_format_mismatch_policy(small_adata, tmp_path, caplog):
    """CSR source: "convert" streams from a temporary CSC copy beside the
    output and matches running on the CSR source directly ("off"); "warn"
    emits one quantified UserWarning; the copy never outlives the call."""
    import logging


    path, adata = small_adata
    norm_path = tmp_path / "small_log_norm_wilcoxon.h5ad"
    _log_normalise_sparse(adata, norm_path)  # written as CSR
    assert cxm_io_h5.get_matrix_storage_format(norm_path) == "csr"
    common = dict(
        perturbation_column="perturbation", control_label="ctrl",
        gene_name_column="gene_symbols", chunk_size=2,
    )

    out_dir = tmp_path / "converted"
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        converted = wilcoxon_test(
            norm_path, output_path=out_dir / "de.h5ad",
            format_mismatch_policy="convert", **common,
        )
    assert not any("slower" in r.getMessage() for r in caplog.records)
    assert sorted(p.name for p in out_dir.iterdir()) == ["de.h5ad"]

    caplog.clear()
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"):
        native = wilcoxon_test(
            norm_path, output_path=tmp_path / "native.h5ad",
            format_mismatch_policy="off", **common,
        )
    assert not any("slower" in r.getMessage() for r in caplog.records)

    assert set(converted.keys()) == set(native.keys())
    for label in converted.keys():
        for field in ("auc", "statistic", "pvalue", "pvalue_adj"):
            np.testing.assert_allclose(
                getattr(converted[label], field), getattr(native[label], field),
                rtol=1e-10, atol=1e-10, err_msg=f"{label}.{field}",
            )

    caplog.clear()
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"), pytest.warns(
        UserWarning, match=r"wilcoxon_test: X is stored as CSR.*re-reads the whole matrix",
    ):
        wilcoxon_test(
            norm_path, output_path=tmp_path / "warned.h5ad",
            format_mismatch_policy="warn", **common,
        )
    assert len([r for r in caplog.records if "slower" in r.getMessage()]) == 1

    with pytest.raises(ValueError, match="format_mismatch_policy"):
        wilcoxon_test(
            norm_path, output_path=tmp_path / "bad.h5ad",
            format_mismatch_policy="maybe", **common,
        )
    # n_jobs was never read by any Wilcoxon path and is gone.
    with pytest.raises(TypeError, match="n_jobs"):
        wilcoxon_test(norm_path, output_path=tmp_path / "n_jobs.h5ad", n_jobs=2, **common)


def _deseq2_ratio(X):
    """DESeq2's median-of-ratios size factors of the rows of X (genes with a zero dropped)."""
    used = X[:, (X > 0).all(axis=0)].astype(np.float64)
    return np.median(used / np.exp(np.log(used).mean(axis=0)), axis=1)


def _control_reference_screen(tmp_path, *, sparse_gene=True, name="screen.h5ad", drop=None):
    """60 controls and two perturbations of 25 cells over 40 genes, every gene
    expressed in every control; KO1 never expresses gene 3, KO2 misses gene 5
    in one cell; gene 30 is absent from some controls when ``sparse_gene``."""
    rng = np.random.default_rng(3)
    labels = np.array(["ctrl"] * 60 + ["KO1"] * 25 + ["KO2"] * 25)
    X = rng.poisson(lam=6, size=(labels.size, 40)).astype(np.float32) + 1
    X *= rng.uniform(0.5, 2.0, size=(labels.size, 1)).round(1)
    X = np.round(X)
    X[labels == "KO1", 3] = 0
    X[np.flatnonzero(labels == "KO2")[0], 5] = 0
    if sparse_gene:
        X[:10, 30] = 0
    keep = np.ones(labels.size, dtype=bool) if drop is None else labels != drop
    obs = pd.DataFrame({"perturbation": labels[keep]}, index=[f"c{i}" for i in np.flatnonzero(keep)])
    path = tmp_path / name
    ad.AnnData(X=sp.csr_matrix(X[keep]), obs=obs).write_h5ad(path)
    return path, X[keep], labels[keep]


@pytest.mark.parametrize("chunk_size", [7, 1000])
def test_control_reference_size_factors_follow_deseq2_with_a_control_reference(tmp_path, chunk_size):
    """Controls: DESeq2's ratio on the controls alone. Perturbed cells: the
    controls' reference over the reference genes expressed in every cell of
    their perturbation. Independent of the chunking."""
    from crispyx.de.size_factors import _control_reference_size_factors

    path, X, labels = _control_reference_screen(tmp_path)
    got = _control_reference_size_factors(path, labels, "ctrl", chunk_size=chunk_size)

    ctrl = X[labels == "ctrl"].astype(np.float64)
    reference = (ctrl > 0).all(axis=0)
    assert not reference[30] and reference[3] and reference[5]
    geo = np.exp(np.log(ctrl[:, reference]).mean(axis=0))
    expected = np.empty(labels.size)
    expected[labels == "ctrl"] = _deseq2_ratio(ctrl)
    for label, missing in (("KO1", 3), ("KO2", 5)):
        genes = np.flatnonzero(reference)
        kept = genes != missing
        cells = X[labels == label][:, genes[kept]].astype(np.float64)
        expected[labels == label] = np.median(cells / geo[kept], axis=1)
    np.testing.assert_allclose(got, expected / np.exp(np.log(expected).mean()), rtol=1e-12)


def test_control_size_factors_do_not_depend_on_the_perturbations(tmp_path):
    """Leaving a perturbation out of the file leaves every control's factor
    (and the other perturbation's) unchanged, so a comparison's controls are
    the same whatever else the screen holds."""
    from crispyx.de.size_factors import _control_reference_size_factors

    path, _, labels = _control_reference_screen(tmp_path, name="all.h5ad")
    fewer, _, fewer_labels = _control_reference_screen(tmp_path, name="fewer.h5ad", drop="KO1")
    full = _control_reference_size_factors(path, labels, "ctrl")
    part = _control_reference_size_factors(fewer, fewer_labels, "ctrl")
    # equal up to the rescaling to geometric mean 1, which the dropped cells change
    ratio = full[labels != "KO1"] / part
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)


def test_control_reference_size_factors_fall_back_to_geomeans_on_sparse_controls(tmp_path):
    """With fewer than five genes counted in every control (most single-cell
    data), "deseq2" gives the "geomeans" factors."""
    from crispyx.de.size_factors import _control_geomeans_size_factors, _control_reference_size_factors

    rng = np.random.default_rng(5)
    labels = np.array(["ctrl"] * 40 + ["KO1"] * 20)
    X = rng.poisson(lam=1.0, size=(labels.size, 25)).astype(np.float32)
    X[:, :3] += 1  # three genes in every cell: below the five the ratio method needs
    path = tmp_path / "sparse.h5ad"
    ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"perturbation": labels})).write_h5ad(path)
    np.testing.assert_array_equal(
        _control_reference_size_factors(path, labels, "ctrl"), _control_geomeans_size_factors(path, labels, "ctrl")
    )


@pytest.mark.parametrize("chunk_size", [7, 1000])
def test_library_size_factors_are_totals_at_geometric_mean_one(tmp_path, chunk_size):
    from crispyx.de.size_factors import _library_size_factors

    path, X, _ = _control_reference_screen(tmp_path)
    totals = X.sum(axis=1).astype(np.float64)
    np.testing.assert_allclose(_library_size_factors(path, chunk_size=chunk_size),
                               totals / np.exp(np.log(totals).mean()), rtol=1e-12)


@pytest.mark.parametrize("chunk_size", [7, 1000])
def test_geomeans_size_factors_follow_causarray_with_a_control_reference(tmp_path, chunk_size):
    """causarray's comp_size_factor(method="geomeans") with the controls as
    reference: genes with control mean >= 2 (here fewer than 100 genes, so the
    highest-mean 100, i.e. all), geometric means of the controls' non-zero
    counts, each cell's median ratio over those genes it counts."""
    from crispyx.de.size_factors import _control_geomeans_size_factors

    path, X, labels = _control_reference_screen(tmp_path)
    got = _control_geomeans_size_factors(path, labels, "ctrl", chunk_size=chunk_size)
    ctrl = X[labels == "ctrl"].astype(np.float64)
    logged = np.where(ctrl > 0, np.log(np.where(ctrl > 0, ctrl, 1)), 0.0)
    geo = np.exp(logged.sum(axis=0) / (ctrl > 0).sum(axis=0))
    expected = np.array([np.median(row[row > 0] / geo[row > 0]) for row in X.astype(np.float64)])
    np.testing.assert_allclose(got, expected / np.exp(np.log(expected).mean()), rtol=1e-12)


def test_geomeans_size_factors_use_well_counted_genes_only(tmp_path):
    """Genes with a control mean below 2 are left out once at least 100 genes
    pass, so the many counts of 1 and 2 do not dilute the depth signal."""
    from crispyx.de.size_factors import _control_geomeans_size_factors

    rng = np.random.default_rng(7)
    labels = np.array(["ctrl"] * 80 + ["KO1"] * 20)
    lam = np.r_[np.full(150, 8.0), np.full(150, 0.3)]
    X = rng.poisson(lam, size=(labels.size, lam.size)).astype(np.float32)
    path = tmp_path / "mixed.h5ad"
    ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"perturbation": labels})).write_h5ad(path)
    got = _control_geomeans_size_factors(path, labels, "ctrl")
    ctrl = X[labels == "ctrl"].astype(np.float64)
    keep = ctrl.mean(axis=0) >= 2
    assert 100 <= keep.sum() < lam.size
    logged = np.where(ctrl > 0, np.log(np.where(ctrl > 0, ctrl, 1)), 0.0)
    geo = np.exp(logged.sum(axis=0) / (ctrl > 0).sum(axis=0))
    expected = np.array([np.median((row / geo)[keep & (row > 0)]) for row in X.astype(np.float64)])
    np.testing.assert_allclose(got, expected / np.exp(np.log(expected).mean()), rtol=1e-12)


def _write_fmt(path, X, fmt):
    obs = pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])])
    var = pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])])
    Xf = X.tocsr() if fmt == "csr" else X.tocsc()
    ad.AnnData(X=Xf, obs=obs, var=var).write_h5ad(path)


def test_normalize_csc_format_mismatch_policy(tmp_path, caplog):
    """normalize_total_log1p on CSC: convert/warn/off parity and warning behavior."""
    import logging
    import tempfile

    from crispyx.preprocessing.normalize import normalize_total_log1p

    rng = np.random.default_rng(3)
    n, g = 200, 30
    X = sp.random(n, g, density=0.2, random_state=3,
                  data_rvs=lambda s: rng.integers(1, 12, s)).tocsr()
    X.data = X.data.astype(np.float32)
    csr_p = tmp_path / "csr.h5ad"
    csc_p = tmp_path / "csc.h5ad"
    _write_fmt(csr_p, X, "csr")
    _write_fmt(csc_p, X, "csc")

    def load(p):
        return ad.read_h5ad(p).X.toarray()

    # Reference output from the CSR source.
    normalize_total_log1p(csr_p, tmp_path / "ref.h5ad", verbose=False)
    ref = load(tmp_path / "ref.h5ad")

    # convert policy: identical output, no slow-axis warning, temp cleaned up.
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"):
        normalize_total_log1p(csc_p, tmp_path / "conv.h5ad",
                              format_mismatch_policy="convert", verbose=False)
    assert np.allclose(ref, load(tmp_path / "conv.h5ad"), atol=1e-5)
    assert not [r for r in caplog.records if "slower" in r.getMessage()]
    assert not list(Path(tempfile.gettempdir()).glob("cx_norm_*"))

    # warn policy: exactly one warning, output still correct.
    caplog.clear()
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"):
        normalize_total_log1p(csc_p, tmp_path / "warn.h5ad",
                              format_mismatch_policy="warn", verbose=False)
    assert len([r for r in caplog.records if "slower" in r.getMessage()]) == 1
    assert np.allclose(ref, load(tmp_path / "warn.h5ad"), atol=1e-5)

    # off policy: no warning.
    caplog.clear()
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"):
        normalize_total_log1p(csc_p, tmp_path / "off.h5ad",
                              format_mismatch_policy="off", verbose=False)
    assert not [r for r in caplog.records if "slower" in r.getMessage()]


def test_normalize_invalid_policy_raises(tmp_path):
    from crispyx.preprocessing.normalize import normalize_total_log1p

    X = sp.random(20, 10, density=0.3, random_state=0).tocsr()
    X.data = X.data.astype(np.float32)
    p = tmp_path / "x.h5ad"
    _write_fmt(p, X, "csr")
    with pytest.raises(ValueError, match="format_mismatch_policy"):
        normalize_total_log1p(p, tmp_path / "o.h5ad", format_mismatch_policy="bogus")


def _make_h5ad_with_extra_slots(tmp_path, *, seed=0, n_obs=25, n_vars=9, with_raw=False):
    from crispyx.preprocessing.normalize import (  # noqa: F401  (import kept local to mirror other tests)
        normalize_total_log1p,
    )

    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(5.0, size=(n_obs, n_vars)).astype(np.float32))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_vars)])
    adata = ad.AnnData(counts, obs=obs, var=var)
    adata.obsm["X_pca"] = rng.normal(size=(n_obs, 3)).astype(np.float32)
    adata.varm["PCs"] = rng.normal(size=(n_vars, 3)).astype(np.float32)
    adata.obsp["conn"] = sp.random(n_obs, n_obs, density=0.05, random_state=seed, format="csr")
    adata.varp["gene_net"] = sp.random(n_vars, n_vars, density=0.1, random_state=seed, format="csr")
    adata.layers["counts2"] = (counts * 2).astype(np.float32)
    adata.uns["some_key"] = "hello"
    if with_raw:
        adata.raw = adata

    path = tmp_path / "extra_slots.h5ad"
    adata.write(path)
    return path


def test_normalize_total_log1p_preserves_extra_slots(tmp_path):
    from crispyx.preprocessing.normalize import normalize_total_log1p

    path = _make_h5ad_with_extra_slots(tmp_path, seed=20)
    src = ad.read_h5ad(path)
    out = normalize_total_log1p(path, tmp_path / "out.h5ad", verbose=False)
    om = out.to_memory()

    np.testing.assert_allclose(om.obsm["X_pca"], src.obsm["X_pca"])
    np.testing.assert_allclose(om.varm["PCs"], src.varm["PCs"])
    np.testing.assert_allclose(om.obsp["conn"].toarray(), src.obsp["conn"].toarray())
    np.testing.assert_allclose(om.varp["gene_net"].toarray(), src.varp["gene_net"].toarray())
    out_counts2 = om.layers["counts2"]
    out_counts2 = out_counts2.toarray() if sp.issparse(out_counts2) else out_counts2
    src_counts2 = src.layers["counts2"]
    src_counts2 = src_counts2.toarray() if sp.issparse(src_counts2) else src_counts2
    np.testing.assert_allclose(out_counts2, src_counts2)
    assert om.uns["some_key"] == "hello"


def test_normalize_total_log1p_warns_and_drops_raw(tmp_path):
    from crispyx.preprocessing.normalize import normalize_total_log1p

    path = _make_h5ad_with_extra_slots(tmp_path, seed=21, with_raw=True)
    with pytest.warns(UserWarning, match="raw"):
        out = normalize_total_log1p(path, tmp_path / "out.h5ad", verbose=False)
    assert out.to_memory().raw is None


def test_normalize_total_log1p_empty_matrix_preserves_slots_and_returns_anndata(tmp_path):
    """Item 3-style regression: an all-zero X must not short-circuit before
    the slot copy-through, and the empty branch must return an AnnData
    handle (not a bare path)."""
    from crispyx.io.backed import AnnData as CxAnnData
    from crispyx.preprocessing.normalize import normalize_total_log1p

    path = _make_h5ad_with_extra_slots(tmp_path, seed=22, n_obs=15, n_vars=6)
    src_backed = ad.read_h5ad(path)
    src_backed.X = sp.csr_matrix(src_backed.X.shape, dtype=src_backed.X.dtype)
    empty_path = tmp_path / "empty.h5ad"
    src_backed.write(empty_path)

    out = normalize_total_log1p(empty_path, tmp_path / "out.h5ad", verbose=False)
    assert isinstance(out, CxAnnData)
    om = out.to_memory()
    assert om.X.nnz == 0
    np.testing.assert_allclose(om.obsm["X_pca"], src_backed.obsm["X_pca"])
    assert om.uns["some_key"] == "hello"


def test_normalize_convert_policy_keeps_non_x_slots_of_csc_source(tmp_path):
    """The temporary CSR copy carries X only; uns/layers/obsm must still come
    from the CSC source and reach the output, exactly as for a CSR source."""
    from crispyx.preprocessing.normalize import normalize_total_log1p

    rng = np.random.default_rng(5)
    n, g = 40, 12
    X = sp.random(n, g, density=0.3, random_state=5,
                  data_rvs=lambda s: rng.integers(1, 9, s)).tocsr()
    X.data = X.data.astype(np.float32)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(g)])
    adata = ad.AnnData(X=X.tocsc(), obs=obs, var=var)
    adata.layers["counts"] = X.copy()
    adata.obsm["X_pca"] = rng.normal(size=(n, 3))
    adata.uns["guide_map"] = {"a": "b"}
    csc_p = tmp_path / "csc_slots.h5ad"
    adata.write_h5ad(csc_p)

    out = tmp_path / "conv_slots.h5ad"
    normalize_total_log1p(csc_p, out, format_mismatch_policy="convert", verbose=False)
    result = ad.read_h5ad(out)
    assert "counts" in result.layers
    np.testing.assert_array_equal(result.layers["counts"].toarray(), X.toarray())
    np.testing.assert_allclose(result.obsm["X_pca"], adata.obsm["X_pca"])
    assert result.uns["guide_map"] == {"a": "b"}


def test_wilcoxon_rejects_bad_policy_before_returning_cached_result(small_adata, tmp_path):
    path, adata = small_adata
    norm_path = tmp_path / "small_cached.h5ad"
    _log_normalise_sparse(adata, norm_path)
    common = dict(
        perturbation_column="perturbation", control_label="ctrl",
        gene_name_column="gene_symbols", chunk_size=2, output_path=tmp_path / "cached.h5ad",
    )
    wilcoxon_test(norm_path, **common)
    assert common["output_path"].exists()
    with pytest.raises(ValueError, match="format_mismatch_policy"):
        wilcoxon_test(norm_path, format_mismatch_policy="convrt", **common)
