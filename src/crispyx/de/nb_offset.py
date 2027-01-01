"""The fixed-offset negative binomial test: each perturbation on its own cells, the controls as
a fixed baseline per stratum or per design."""

from __future__ import annotations

import base64
import logging
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from scipy.stats import norm

from .._core import messages as _messages
from .._core.budget import (
    Budget,
    _releasing,
    _resolve_n_jobs,
    drop_read_cache,
    warn_if_disk_space_low,
)
from .._core.checkpoint import (
    _chunk_rows,
    _create_progress_context,
    _get_checkpoint_interval,
    _row_blocks,
    raise_if_interrupt,
)
from .._core.grouping import (
    UNLABELLED,
    group_indicator,
    label_strings,
    perturbation_candidates,
    resolve_group_reference_aliases,
)
from ..io.backed import (
    AnnData,
    _refuse_overwriting_input,
    accepts_in_memory,
    ensure_gene_symbol_column,
    read_backed,
    resolve_control_label,
    resolve_data_path,
)
from ..io.h5 import _write_columns
from ..io.stream import _ensure_csr, _validate_counts_chunk, read_matrix_rows, read_rows_csc
from ..io.subset import _resolve_axis_mask
from .driver import (
    _checkpoint_fingerprint,
    _finish_result,
    _print_de_perturbation_verbose,
    _print_de_summary,
    _result_disk_bytes,
    _result_obs,
    _resumable_result,
    _start,
)
from .glm import (
    build_design_matrix,
    check_full_rank,
    fit_dispersion_trend,
    fit_glm_deseq2,
    map_moment_dispersion,
    median_scaled_trend,
)
from .kernels import ETA_MAX, ETA_MIN, _cholesky_solve_stack, gram_batched
from .nb_glm import (
    _DENSE_ARRAYS_PER_FIT,
    _MIN_BLOCK_GENES,
    _SIZE_FACTOR_METHODS,
    _counts_path_uns,
    _default_min_mu,
    _global_size_factors,
    _group_rows,
    _nb_glm_matrices,
    _nb_glm_testable_genes,
    _require_values,
    _sorted_input,
    _storage_format_warning_csc,
)
from .result import RankGenesGroupsResult
from .size_factors import _OUTSIDE as _OUTSIDE_MASK
from .size_factors import _validate_size_factors

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _OffsetBaseline:
    """The control cells of a screen reduced to what :func:`nb_offset_test`
    needs: per stratum and gene the baseline mean ``mean[b, g]`` (NaN for a
    stratum without controls), the per-gene dispersion to test at, the
    controls' per-gene expressing-cell counts and totals for the filters, and
    the delta method's pieces of the baseline's variance (0 for a stratum
    without controls). With ``Y_b`` the stratum's control total, ``eta_b =
    ln mean[b]`` moves with ``Y_b'`` as ``inv_y[b] delta(b, b') + shrink[b]``,
    ``inv_y[b] = 1 / (Y_b + 1)`` and ``shrink[b] = (1 - gamma_b) / (S m)``,
    ``gamma_b = m S1_b / (m S1_b + 1)`` (the pooled mean ``m = sum Y / S``
    moves every stratum's baseline), all taken at the fitted totals ``Y_b =
    S1_b mu_b`` (the observed ones with one stratum): at the observed totals
    a sparse stratum whose controls saw fewer counts than expected would
    weigh far more than its expectation does. ``Var Y_b = v[b] = S1_b^2 mu_b /
    sum_i w_i s_i``, ``w_i = 1 / (1 + alpha s_i mu_b)`` the weights ``Y_b`` is
    summed with (:func:`_offset_baseline`). All of them follow from ``mean``, the strata's
    exposures, the dispersion and two per-gene sums, so these are
    what is held (no further strata x genes array); :class:`_StrataVariance`
    forms the rest for the genes it needs."""

    mean: np.ndarray            # (strata, genes)
    has_controls: np.ndarray    # (strata,)
    s1: np.ndarray              # (strata,): sum s over the stratum's controls
    depths: np.ndarray          # (depths,): the size factors the weights are taken at
    s1_at: np.ndarray           # (strata, depths): s1 split between them
    pooled_fit: np.ndarray      # (genes,): m from the fitted totals, sum_b S1_b mu_b / S
    var_sum: np.ndarray         # (genes,): v summed over strata
    pooled_mean: np.ndarray     # (genes,): sum y / sum s over every control
    dispersion: np.ndarray      # (genes,)
    dispersion_raw: np.ndarray  # (genes,)
    dispersion_trend: np.ndarray  # (genes,)
    prior_var: float            # the MAP's prior variance (NaN: not shrunk)
    nnz: np.ndarray             # (genes,)
    total: np.ndarray           # (genes,)
    n_cells: int


# Depths at which the baseline's weights 1 / (1 + alpha s mu) are taken, a
# cell's counts split between the two around its own: a linear interpolation
# in log s, off by under 0.01 when they are a factor of 2 apart.
_N_DEPTHS = 8


def _split_by_depth(s: np.ndarray, strata: np.ndarray, n_strata: int, depths: np.ndarray) -> sp.csr_matrix:
    """The ``(n_strata * depths) x cells`` matrix that sums cells by stratum
    and depth, each cell shared between the two of ``depths`` around it."""
    position = np.interp(np.log(s), np.log(depths), np.arange(depths.size))
    lower = np.minimum(position.astype(np.int64), max(depths.size - 2, 0))
    upper = np.minimum(lower + 1, depths.size - 1)
    share = position - lower
    first = strata * depths.size
    return sp.csr_matrix(
        (np.r_[1.0 - share, share], (np.r_[first + lower, first + upper], np.tile(np.arange(s.size), 2))),
        shape=(n_strata * depths.size, s.size),
    )


def _weighted_exposure(s1_at: np.ndarray, depths: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """``sum_i w_i s_i`` per stratum and gene, ``w_i = 1 / (1 + s_i scale)``,
    ``scale = alpha mu`` (strata x genes)."""
    return sum(at[:, None] / (1.0 + depth * scale) for at, depth in zip(s1_at.T, depths))


def _offset_baseline(
    blocks, size_factors: np.ndarray, strata: np.ndarray, n_strata: int, n_genes: int,
    *, dispersion: "float | np.ndarray | None", shrink: bool, min_mean_for_dispersion: float = 0.5,
) -> _OffsetBaseline:
    """One pass over the control cells.

    ``blocks`` yields ``(rows, csr)``: positions into ``size_factors`` /
    ``strata``, which hold the controls', and those cells' counts. The
    baseline of stratum ``b`` is ``m_g (Y + 1) / (m_g S + 1)`` over its
    controls, ``S = sum s``: the stratum's mean with a prior worth one count
    at the pooled control mean ``m_g`` (one stratum: exactly ``m_g``). ``Y``
    is the stratum's total weighted as the perturbations' fits weigh their
    cells, ``S sum w y / sum w s`` with ``w = 1 / (1 + alpha s mu_b)``, so
    without the prior ``mu_b`` is the NB maximum-likelihood estimate. With
    the plain total, ``sum y / sum s``, the two sides weigh deep cells
    differently, and for a gene whose counts are not proportional to depth
    any group of control cells, too, has a fold change: small, but the same
    whatever its size, so its z-score grows with the cells. The weights
    depend on the baseline and the dispersion, known after the pass, so it
    keeps the counts at :data:`_N_DEPTHS` depths. A stratum whose controls have no count
    of a gene departs from ``m_g`` only as far as its expected count
    ``m_g sum s`` says that is informative: a gene expressed in other donors
    only stays small, while a rare gene that happens to miss a stratum's
    controls stays near ``m_g``. A prior worth one cell instead put such a
    stratum at ``m_g / (sum s + 1)``, hundreds of times too low, and with the
    large dispersion of a rare gene, where zero counts carry little
    information, one count among the perturbed cells then raised ``beta`` by
    6-10 with a standard error above 5. With
    ``dispersion=None`` the dispersion is the method-of-moments estimate
    pooled over strata, from ``E sum (y - s mu_b)^2`` over a stratum's
    controls, for genes with a pooled mean of at least
    ``min_mean_for_dispersion`` counts per unit size factor, and the
    parametric mean-dispersion trend through them for the others. The
    residuals are about the stratum's own plain mean ``mu_b = sum y / S``,
    which takes a degree of freedom from each stratum: with
    ``Var y = s mu + alpha s^2 mu^2``, ``E sum (y - s mu_b)^2 = mu (S -
    s2/S) + alpha mu^2 (s2 - 2 s3/S + s2^2/S^2)`` (``s2``, ``s3`` the sums
    of ``s^2``, ``s^3``), the ``(n-1)/n`` of a sample variance when the
    size factors are equal. Subtracting the full Poisson term ``mu S``
    instead would bias ``alpha`` down by ``1/n_b`` per stratum, to the floor
    across hundreds of small strata; a stratum of one control contributes
    nothing. The trend is the parametric one fitted from
    ``min_mean_for_dispersion`` up; genes below that mean are tested at it.
    Above, it is rescaled to the running median of the estimates around it
    (:func:`~crispyx.de.glm.median_scaled_trend`), and with ``shrink`` those
    genes are tested at DESeq2's MAP toward it
    (:func:`~crispyx.de.glm.map_moment_dispersion`): near that mean the
    estimate's sampling SD is as large as the dispersion, so without it a
    gene whose controls happen to vary less than Poisson sits at the floor
    1e-8 and is tested as Poisson.
    """
    s_all = np.asarray(size_factors, dtype=np.float64)
    low, high = np.quantile(s_all, [0.005, 0.995])
    depths = np.geomspace(low, high, _N_DEPTHS) if high > low else np.array([low])
    y_at = np.zeros((n_strata * depths.size, n_genes), dtype=np.float32)
    s1_at = np.zeros(n_strata * depths.size)
    syy = np.zeros((n_strata, n_genes)) if dispersion is None else None
    ssy = np.zeros((n_strata, n_genes)) if dispersion is None else None
    s1 = np.zeros(n_strata)
    s2 = np.zeros(n_strata)
    s3 = np.zeros(n_strata)
    n_per_stratum = np.zeros(n_strata, dtype=np.int64)
    nnz = np.zeros(n_genes, dtype=np.int64)
    total = np.zeros(n_genes)
    n_cells = 0
    for rows, block in blocks:
        csr = sp.csr_matrix(block, dtype=np.float64)
        csr.sum_duplicates()
        csr.eliminate_zeros()
        rows = np.asarray(rows)
        b, s = strata[rows], s_all[rows]
        onehot = group_indicator(b, n_strata)
        for start in range(0, rows.size, 256):  # the product has two entries for each count
            few = slice(start, start + 256)
            split = _split_by_depth(s[few], b[few], n_strata, depths)
            part = split @ csr[few]
            y_at[np.repeat(np.arange(part.shape[0]), np.diff(part.indptr)), part.indices] += part.data
            s1_at += split @ s[few]
        if dispersion is None:
            syy += (onehot @ csr.multiply(csr)).toarray()
            ssy += (onehot @ (sp.diags(s) @ csr)).toarray()
        s1 += np.bincount(b, weights=s, minlength=n_strata)
        s2 += np.bincount(b, weights=s * s, minlength=n_strata)
        s3 += np.bincount(b, weights=s * s * s, minlength=n_strata)
        n_per_stratum += np.bincount(b, minlength=n_strata)
        nnz += np.bincount(csr.indices, minlength=n_genes)
        total += np.asarray(csr.sum(axis=0)).ravel()
        n_cells += rows.size
    has_controls = s1 > 0
    y_at = y_at.reshape(n_strata, depths.size, n_genes)
    s1_at = s1_at.reshape(n_strata, depths.size)
    pooled = total / s1.sum()
    blocks_of_genes = [slice(start, start + 512) for start in range(0, n_genes, 512)]
    if dispersion is not None:
        final = np.broadcast_to(np.asarray(dispersion, dtype=np.float64), (n_genes,)).astype(np.float64)
        raw = trend = np.full(n_genes, np.nan)
        prior_var = float("nan")
    else:
        # A stratum of one control has no residual about its own mean (both
        # its terms are zero in exact arithmetic) and is left out.
        usable = has_controls & (n_per_stratum >= 2)
        estimate = np.full(n_genes, np.nan)
        S, S2, S3 = (x[usable][:, None] for x in (s1, s2, s3))
        for part in blocks_of_genes:
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = y_at[usable, :, part].sum(axis=1, dtype=np.float64) / S
                residual_ss = syy[usable, part] - 2 * mu * ssy[usable, part] + mu ** 2 * S2
                numerator = (residual_ss - mu * (S - S2 / S)).sum(axis=0)
                estimate[part] = numerator / (mu ** 2 * (S2 - 2 * S3 / S + S2 ** 2 / S ** 2)).sum(axis=0)
        del syy, ssy
        raw = np.where(np.isfinite(estimate), np.clip(estimate, 1e-8, None), np.nan)
        genewise = (pooled >= min_mean_for_dispersion) & np.isfinite(raw)
        trend = fit_dispersion_trend(pooled, np.where(genewise, raw, np.nan))
        if genewise.any():
            trend[genewise] = median_scaled_trend(pooled, trend, genewise, raw)[genewise]
        final = np.where(genewise, raw, trend)
        prior_var = float("nan")
        if shrink and genewise.any():
            # the cells behind the estimate, their residual degrees of
            # freedom, and each gene's mean count at their mean size factor
            n_used = int(n_per_stratum[usable].sum())
            df = n_used - int(usable.sum())
            mean_count = pooled[genewise] * s1[usable].sum() / n_used
            final[genewise], prior_var = map_moment_dispersion(
                estimate[genewise], mean_count, trend[genewise], n_used, df,
            )
    # The strata's means at the dispersion tested at, from the plain ones: a
    # change of the mean moves the weights of both sums alike, so each round
    # leaves a small part of the last one's error. A gene is final once its
    # means settle, whatever the others in its block do. With them, the two
    # per-gene sums behind the delta method (see _StrataVariance).
    mean = np.full((n_strata, n_genes), np.nan)
    pooled_fit, var_sum = np.zeros((2, n_genes))
    at_held, s1_held = s1_at[has_controls], s1[has_controls][:, None]
    for part in blocks_of_genes:
        y_held, alpha = y_at[has_controls, :, part], final[part]
        weighted = y_held.sum(axis=1, dtype=np.float64)
        held, settled = np.zeros(weighted.shape), np.zeros(alpha.size, dtype=bool)
        for _ in range(50):
            prior_mean = weighted.sum(axis=0) / s1.sum()
            new = prior_mean * (weighted + 1.0) / (prior_mean * s1_held + 1.0)
            near = (np.abs(new - held) <= 1e-7 * new).all(axis=0)
            held = np.where(settled, held, new)
            settled |= near
            if settled.all():
                break
            scale = alpha * held
            weighted = sum(y_held[:, k] / (1.0 + depth * scale) for k, depth in enumerate(depths))
            weighted *= s1_held / _weighted_exposure(at_held, depths, scale)
        mean[has_controls, part] = held
        pooled_fit[part] = (s1_held * held).sum(axis=0) / s1.sum()
        var_sum[part] = (s1_held ** 2 * held / _weighted_exposure(at_held, depths, alpha * held)).sum(axis=0)
    return _OffsetBaseline(
        mean=mean, has_controls=has_controls, s1=s1, depths=depths, s1_at=s1_at,
        pooled_fit=pooled_fit, var_sum=var_sum, pooled_mean=pooled, dispersion=final,
        dispersion_raw=raw, dispersion_trend=trend, prior_var=prior_var, nnz=nnz, total=total, n_cells=n_cells,
    )


@dataclass(frozen=True)
class _DesignBaseline:
    """The controls fitted once on a covariate design: per gene the
    coefficients (NaN where the fit did not converge), their Fisher
    information ``X0' W0 X0``, the levels' prior included (the inverse of
    their covariance), the
    dispersion to test at, and the controls' per-gene counts for the
    filters."""

    coef: np.ndarray            # (genes, columns)
    information: np.ndarray     # (genes, columns, columns)
    dispersion: np.ndarray
    dispersion_raw: np.ndarray
    dispersion_trend: np.ndarray
    prior_var: float
    nnz: np.ndarray
    total: np.ndarray
    n_cells: int


def _design_baseline(
    control_counts: sp.csc_matrix, size_factors: np.ndarray, design: np.ndarray, levels: np.ndarray,
    *, dispersion: "float | np.ndarray | None", shrink: bool, min_mu: float, block_genes: int, threads: int,
    spare_bytes: float,
) -> _DesignBaseline:
    """The controls' GLM on ``design`` (intercept first), with DESeq2's
    dispersion steps on the controls alone unless ``dispersion`` is given
    (the MAP step only with ``shrink``):
    :func:`~crispyx.de.glm.fit_glm_deseq2` with no coefficient under test.
    ``levels`` holds a row for each level of the categorical covariates, the
    mean design row of its controls, and each level has the prior
    :func:`_offset_baseline` gives a stratum, one count at the pooled control
    mean (:func:`_with_level_prior`): without it a level whose controls have
    no count of a gene has a baseline of zero, against which a count or two
    among the perturbed cells is a large effect. The
    fitted means are the baseline of any cell with the same covariates. The
    coefficients' information ``X0' W0 X0`` takes the weights
    ``mu / (1 + alpha mu)`` from the fitted means alone (held at ``min_mu``
    as the baseline holds them), so it needs no pass over the counts. It is
    formed in waves, each held in one genes x cells array: as many genes as
    fill 256 MB, at most ``block_genes``, and fewer when the design's columns
    would make the sums' two arrays pass 256 MB. Both 256 MB, and
    :func:`gram_batched`'s 64 MB buffer, shrink to a quarter of
    ``spare_bytes`` (what the budget leaves beside the information) when
    that is less. In each wave one product gives the linear predictors, up
    to eight of ``threads`` threads turn rows of them into weights in place
    (each value alike on any split, so the result does not depend on
    ``threads``), and one :func:`gram_batched` call sums them. BLAS is called
    from this thread alone: OpenBLAS called from several threads at once
    costs much per call."""
    fit = fit_glm_deseq2(
        design, [control_counts], size_factors, 0, dispersion=dispersion, shrink=shrink, min_mu=min_mu,
        block_genes=block_genes,
    )
    coef = np.where(fit.coef_converged[:, None], fit.coef, np.nan)
    share = min(256e6, spare_bytes / 4)
    buffer_mb = min(64.0, spare_bytes / 4e6)
    workers = max(1, min(threads, 8))
    if len(levels):
        coef = _with_level_prior(coef, control_counts, size_factors, design, levels, fit.dispersion,
                                 share=share, buffer_mb=buffer_mb, workers=workers)
    pooled = np.asarray(control_counts.sum(axis=0), dtype=np.float64).ravel() / size_factors.sum()
    n_genes, k = coef.shape
    information = np.empty((n_genes, k, k))
    step = max(1, min(block_genes, int(share // (8 * design.shape[0])), int(share // (16 * k * k))))

    def to_weights(rows: np.ndarray, alpha: np.ndarray) -> None:
        # mu = s exp(eta) held at min_mu, then mu / (1 + alpha mu) as 1 / (1/mu + alpha)
        with np.errstate(over="ignore", invalid="ignore"):
            np.clip(rows, ETA_MIN, ETA_MAX, out=rows)
            np.exp(rows, out=rows)
            np.maximum(rows, min_mu, out=rows)
            rows *= size_factors
            np.reciprocal(rows, out=rows)
            rows += alpha[:, None]
            np.reciprocal(rows, out=rows)

    with ThreadPoolExecutor(max_workers=workers) as pool:  # joblib waits ~10 ms a call, and there are many
        for start in range(0, n_genes, step):
            cols = slice(start, min(start + step, n_genes))
            weights = coef[cols] @ design.T
            bounds = np.linspace(0, weights.shape[0], min(workers, weights.shape[0]) + 1).astype(int)
            alpha = fit.dispersion[cols]
            rows = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
            list(pool.map(to_weights, [weights[r] for r in rows], [alpha[r] for r in rows]))
            information[cols] = gram_batched(design, weights.T, target_mb=buffer_mb)
            del weights
            if len(levels):
                information[cols] += gram_batched(levels, _level_counts(coef[cols], levels, pooled[cols]).T,
                                                  target_mb=buffer_mb)
    return _DesignBaseline(
        coef=coef, information=information, dispersion=fit.dispersion, dispersion_raw=fit.genewise_dispersion,
        dispersion_trend=fit.trend,
        prior_var=float(fit.prior_var), nnz=np.asarray(control_counts.getnnz(axis=0)).ravel(),
        total=np.asarray(control_counts.sum(axis=0), dtype=np.float64).ravel(), n_cells=control_counts.shape[0],
    )


def _level_counts(coef: np.ndarray, levels: np.ndarray, pooled: np.ndarray) -> np.ndarray:
    """The expectation (genes x levels) of each level's prior count, which is
    1 where the level's fitted mean is the ``pooled`` one."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(np.clip(coef @ levels.T, ETA_MIN, ETA_MAX)) / pooled[:, None]


def _with_level_prior(
    coef: np.ndarray, counts: sp.csc_matrix, size_factors: np.ndarray, design: np.ndarray, levels: np.ndarray,
    dispersion: np.ndarray, *, share: float, buffer_mb: float, workers: int, tol: float = 1e-4, max_iter: int = 1000,
) -> np.ndarray:
    """The controls' coefficients with a prior worth one count per level.

    The fit's maximum likelihood ``coef`` maximises the controls' NB
    likelihood; here each row ``x_l`` of ``levels`` adds one Poisson
    observation, a count of 1 with the exposure ``1 / m`` that expects 1 at
    the pooled control mean ``m``: for one covariate and Poisson counts,
    exactly the stratum baseline ``m (sum y + 1) / (m sum s + 1)``. A level
    with many counts keeps its estimate, one with none stays near ``m``
    unless many were expected, and the maximum is finite for every gene the
    controls express, so genes whose own fit did not converge have a
    baseline too. Fisher scoring at the dispersions given, from ``coef``, or
    from the pooled mean where that did not converge or puts a level more
    than ``exp(5)`` from it; a step moves no fitted log mean by more than 2,
    a gene whose steps turn back by as much halves them from then on, and one
    below ``tol`` is a gene's last. ``workers`` threads form the weights, a
    gene's alike on any split. The genes are taken as many at a time as keep
    three genes x cells arrays, and the information's two, within ``share``
    bytes (``buffer_mb`` as in :func:`gram_batched`). NaN where the controls
    have no count or ``tol`` is not reached."""
    pooled = np.asarray(counts.sum(axis=0), dtype=np.float64).ravel() / size_factors.sum()
    expressed = np.flatnonzero(pooled > 0)
    out = np.full_like(coef, np.nan)
    step = max(1, int(share // (8 * max(3 * design.shape[0], 2 * design.shape[1] ** 2))))

    def score_and_weights(y: np.ndarray, residual: np.ndarray, weights: np.ndarray, alpha: np.ndarray) -> None:
        # from eta in weights: (y - mu) / (1 + alpha mu), mu / (1 + alpha mu)
        np.clip(weights, ETA_MIN, ETA_MAX, out=weights)
        np.exp(weights, out=weights)
        weights *= size_factors
        np.subtract(y, weights, out=residual)
        shrunk = alpha * weights
        shrunk += 1.0
        residual /= shrunk
        weights /= shrunk

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, expressed.size, step):
            genes = expressed[start:start + step]
            log_pooled = np.log(pooled[genes])
            b = coef[genes]
            with np.errstate(invalid="ignore"):
                far = ~(np.abs(b @ levels.T - log_pooled[:, None]) <= 5).all(axis=1)  # NaN is far too
            b[far] = 0.0
            b[far, 0] = log_pooled[far]
            moving, damping, last = np.arange(genes.size), np.ones(genes.size), np.zeros_like(b)
            y = counts[:, genes].toarray(order="F").T.astype(np.float64)
            for _ in range(max_iter):
                cols = genes[moving]
                residual, weights = np.empty_like(y), b[moving] @ design.T
                bounds = np.linspace(0, cols.size, min(workers, cols.size) + 1).astype(int)
                parts = [slice(first, last) for first, last in zip(bounds[:-1], bounds[1:])]
                list(pool.map(score_and_weights, [y[r] for r in parts], [residual[r] for r in parts],
                              [weights[r] for r in parts], [dispersion[cols[r], None] for r in parts]))
                prior = _level_counts(b[moving], levels, pooled[cols])
                information = gram_batched(design, weights.T, target_mb=buffer_mb)
                information += gram_batched(levels, prior.T, target_mb=buffer_mb)
                score = residual @ design + (1.0 - prior) @ levels
                del residual, weights
                change = _cholesky_solve_stack(information, np.arange(cols.size), score[:, :, None])[:, :, 0]
                largest = np.maximum(np.abs(change @ design.T).max(axis=1), np.abs(change @ levels.T).max(axis=1))
                # Past the maximum and back by as much: with a large dispersion the expected information can
                # be so far below the observed that full steps never settle.
                bouncing = (change * last[moving]).sum(axis=1) < -0.5 * (last[moving] ** 2).sum(axis=1)
                damping[moving[bouncing]] *= 0.5
                last[moving] = change
                b[moving] += change * (damping[moving] * 2.0 / np.maximum(largest, 2.0))[:, None]
                settled = largest < tol
                out[cols[settled]] = b[moving[settled]]
                going = ~settled & np.isfinite(largest)
                if not going.any():
                    break
                if not going.all():
                    moving, y = moving[going], y[going]
    return out


class _StrataVariance:
    """The stratified baseline's variance as one perturbation's fit sees it.

    Its units are the strata of the perturbation's cells, a cell's row of
    :meth:`unit_rows` marking its stratum. An error ``eta_err`` in the
    strata's log baselines moves ``beta`` by ``-sum_b q_b eta_err_b``, ``q_b
    = I_b / I`` the strata's shares of the information, so ``Var beta`` gains
    ``q' C q``, ``C = D diag(v) D'`` with ``D[b, b'] = inv_y[b] delta(b, b')
    + shrink[b]`` (:class:`_OffsetBaseline`): ``sum_b' (q_b' inv_y[b'] +
    sum_b q_b shrink[b])^2 v[b']``, the
    outer sum over every stratum with controls, since the pooled mean ties
    them all. With several strata the prior's one count is as uncertain as
    an observed one, the stratum's own mean being anywhere around the pooled
    one: ``q_b^2 inv_y[b]^2`` more, so that a stratum whose controls hold no
    information has a variance near 1, not near 0. :meth:`form` is the
    bilinear form ``a' C b`` of two sums by unit (units x genes);
    :meth:`grouped_form` is ``sum_c A_c' C A_c`` over
    several such sums, one per cluster, given by (cluster, unit) pair."""

    def __init__(self, baseline: _OffsetBaseline, codes: np.ndarray):
        self._baseline = baseline
        self._strata, self._units = np.unique(codes, return_inverse=True)
        self.n_units = self._strata.size
        # the perturbation's strata's means, gathered once (rows first, the
        # fast way): no larger than the stratum table base_of gathers
        self._mean = baseline.mean[self._strata]
        self._cols = None

    def floats_per_gene(self, n_pairs: int, n_groups: int) -> int:
        """The dense floats the final pass holds at its peak per gene: the
        pair sums with their block's product and the forms' four products of
        them, the unit sums, B and the pieces with their temporaries, and the
        clusters' scores, information and the forms' sums by cluster."""
        return 6 * n_pairs + 10 * self.n_units + 8 * n_groups

    def unit_rows(self, cells: "slice | np.ndarray") -> sp.csr_matrix:
        units = self._units[cells]
        return sp.csr_matrix((np.ones(units.size), units, np.arange(units.size + 1)), shape=(units.size, self.n_units))

    def _pieces(self, cols: np.ndarray) -> tuple[np.ndarray, ...]:
        """``inv_y^2 v`` (with the prior's variance), ``inv_y v`` and
        ``shrink`` for the perturbation's strata and the genes ``cols`` (every
        stratum here has controls), and ``v`` summed over all strata."""
        if self._cols is not cols:
            base = self._baseline
            s1 = base.s1[self._strata, None]
            mu = self._mean[:, cols]
            fitted = s1 * mu
            inv_y = 1.0 / (fitted + 1.0)
            var_cross = inv_y * s1 * fitted / _weighted_exposure(
                base.s1_at[self._strata], base.depths, base.dispersion[cols] * mu,
            )
            pooled = base.pooled_fit[cols]
            with np.errstate(divide="ignore"):
                shrink = np.where(pooled > 0, 1.0 / ((pooled * s1 + 1.0) * (base.s1.sum() * pooled)), 0.0)
            prior = inv_y * inv_y if base.s1.size > 1 else 0.0
            self._cols = cols
            self._cache = (inv_y * var_cross + prior, var_cross, shrink, base.var_sum[cols])
        return self._cache

    def form(self, a: np.ndarray, b: np.ndarray, cols: np.ndarray) -> np.ndarray:
        diagonal, cross, shrink, var_sum = self._pieces(cols)
        pull_a, cross_a = np.einsum("ug,ug->g", a, shrink), np.einsum("ug,ug->g", a, cross)
        if b is a:
            pull_b, cross_b = pull_a, cross_a
        else:
            pull_b, cross_b = np.einsum("ug,ug->g", b, shrink), np.einsum("ug,ug->g", b, cross)
        return (np.einsum("ug,ug,ug->g", a, b, diagonal) + pull_a * cross_b + pull_b * cross_a
                + pull_a * pull_b * var_sum)

    def grouped_form(self, pairs: np.ndarray, pair_unit: np.ndarray, pair_group: np.ndarray, n_groups: int,
                     cols: np.ndarray) -> np.ndarray:
        diagonal, cross, shrink, var_sum = self._pieces(cols)
        by_group = group_indicator(pair_group, n_groups)
        pull = by_group @ (pairs * shrink[pair_unit])
        crossed = by_group @ (pairs * cross[pair_unit])
        return (np.einsum("pg,pg,pg->g", pairs, pairs, diagonal[pair_unit]) + 2.0 * np.einsum("cg,cg->g", pull, crossed)
                + np.einsum("cg,cg->g", pull, pull) * var_sum)


class _DesignVariance:
    """The covariate baseline's variance as one perturbation's fit sees it:
    its units are the design's columns, a cell's row of :meth:`unit_rows`
    its design row, and an error in the coefficients moves ``beta`` by
    ``-xbar' coef_err``, ``xbar = sum_i I_i x_i / I``, so ``Var beta`` gains
    ``xbar' (X0' W0 X0)^-1 xbar``. The forms (as :class:`_StrataVariance`'s)
    solve with each gene's information rather than inverting it."""

    def __init__(self, baseline: _DesignBaseline, design_rows: np.ndarray):
        self._baseline, self._design = baseline, design_rows
        self.n_units = design_rows.shape[1]

    def floats_per_gene(self, n_pairs: int, n_groups: int) -> int:
        """The dense floats the final pass holds at its peak per gene: the
        pair sums with their block's product and B's, the unit sums, the
        clusters' sums by column and their solve, and the clusters' scores
        and information."""
        k = self.n_units
        return 3 * n_pairs + 4 * k + 2 * k * n_groups + 8 * n_groups

    def unit_rows(self, cells: "slice | np.ndarray") -> sp.csr_matrix:
        return sp.csr_matrix(self._design[cells])

    def _solve(self, rhs: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """``(X0' W0 X0)^-1 rhs`` per gene of ``cols``, ``rhs`` (genes x columns x m)."""
        return _cholesky_solve_stack(self._baseline.information, cols, rhs)

    def form(self, a: np.ndarray, b: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return np.einsum("kg,gk->g", a, self._solve(np.ascontiguousarray(b.T)[:, :, None], cols)[:, :, 0])

    def grouped_form(self, pairs: np.ndarray, pair_unit: np.ndarray, pair_group: np.ndarray, n_groups: int,
                     cols: np.ndarray) -> np.ndarray:
        sums = np.zeros((cols.size, self.n_units, n_groups))
        sums[:, pair_unit, pair_group] = pairs.T
        return np.einsum("gkc,gkc->g", sums, self._solve(sums, cols))


def _fit_offset_group(
    y: sp.csr_matrix, base_of: "Callable[[slice, np.ndarray], np.ndarray]", alpha: np.ndarray, genes: np.ndarray,
    variance: "_StrataVariance | _DesignVariance", *, min_mu: float, max_iter: int, tol: float, block_cells: int,
    block_bytes: float, clusters: np.ndarray | None = None,
) -> dict:
    """One perturbation's cells against a baseline: for each gene the
    one-parameter NB fit of ``y_i ~ NB(base_i exp(beta), alpha_g)`` by Fisher
    scoring, from the Poisson start ``ln(sum y / sum base)``, where
    ``base_of(cells, genes)`` gives the cells' baseline means (size factor
    times the control mean) for those genes as a dense block. ``beta`` is
    held above ``ln(min_mu) - ln(mean baseline)`` (the fitted-mean floor), or
    0 where the baseline itself is below the floor, and
    below ``ETA_MAX``; its variance is ``1/I``, ``I`` the Fisher information
    at the optimum, plus the baseline's own, ``variance.form(A, A) / I^2``
    with ``A`` the information summed by ``variance``'s units (the cells'
    strata, or their design rows). A gene whose step falls below ``tol`` is
    final, and the iterations cover only the tested genes still moving, so
    their cost follows those rather than every gene. The cells are taken
    ``block_cells`` at a time, so a large perturbation is never dense at
    once. Returns natural-log ``lfc``, ``se``, ``converged`` and
    ``intercept`` (the log of the cells' mean expected count under the
    baseline), NaN off ``genes`` and where the baseline is zero or
    undefined.

    With ``clusters`` (each cell's cluster, coded ``0 .. G-1``), also each
    cluster's score ``U_c`` and information ``I_c`` at the optimum, reduced
    per gene to what :func:`_cluster_variance` needs (see there):
    ``cluster_excess`` (``sum U_c^2`` less its expectation without a
    cluster effect), ``cluster_b`` (the coefficient of ``tau^2`` in that
    expectation), ``cluster_w2`` (``sum (I_c / I)^2``) and ``informative``
    (cells in two clusters, and ``beta`` converged inside its bounds). The
    expectation includes the baseline's error, which moves ``U_c`` by
    ``-a_c' eta_err``, ``a_c = A_c - (I_c / I) A``: ``sum_c form(a_c, a_c)``,
    which vanishes when every cluster has the perturbation's shares of the
    units. Expanded, ``sum_c form(a_c, a_c) = sum_c form(A_c, A_c) - 2 form(B,
    A) / I + form(A, A) sum_c I_c^2 / I^2`` with ``B = sum_c I_c A_c``; the
    ``A_c`` are summed by (cluster, unit) pair, as many as the pairs the
    cells hold (guides x lanes, or the donors), never clusters x units, and
    this final pass runs over blocks of genes, as many at a time as keep
    its arrays (``variance.floats_per_gene`` of them per gene) within
    ``block_bytes``: one block, unless the pairs or the design's columns
    are many."""
    n_cells, n_genes = y.shape
    blocks = [slice(start, min(start + block_cells, n_cells)) for start in range(0, n_cells, block_cells)]
    genes = np.asarray(genes, dtype=np.intp)
    bsum = np.zeros(len(genes))
    for sl in blocks:
        bsum += base_of(sl, genes).sum(axis=0)
    ok = np.isfinite(bsum) & (bsum > 0)
    genes, bsum = genes[ok], bsum[ok]
    if genes.size < n_genes:
        y = y[:, genes].tocsr()  # column j of y is gene genes[j] from here on
    ysum = np.asarray(y.sum(axis=0)).ravel()
    lo = np.full(len(genes), ETA_MIN)
    with np.errstate(divide="ignore"):
        if min_mu > 0:
            lo = np.minimum(np.log(min_mu) - np.log(bsum / n_cells), 0.0)
        beta = np.clip(np.log(ysum / bsum), lo, ETA_MAX)
    converged = np.zeros(len(genes), dtype=bool)
    # The genes each iteration computes: narrowed to the unconverged ones
    # once they are at most 3/4 of it, since gathering a new set of columns
    # costs more than computing a few finished genes again.
    work, cols, y_work = np.arange(len(genes)), genes, y
    for _ in range(max_iter):
        moving = ~converged[work]
        if not moving.any():
            break
        if moving.sum() <= 0.75 * work.size:
            work, y_work = work[moving], y_work[:, np.flatnonzero(moving)].tocsr()
            cols = genes[work]
        a = alpha[cols]
        score = np.zeros(work.size)
        info = np.zeros(work.size)
        for sl in blocks:
            mu = base_of(sl, cols) * np.exp(beta[work])
            w = 1.0 / (1.0 + a * mu)
            score += np.asarray(y_work[sl].multiply(w).sum(axis=0)).ravel() - (mu * w).sum(axis=0)
            info += (mu * w).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where(info > 0, np.clip(beta[work] + score / info, lo[work], ETA_MAX), beta[work])
        moving = ~converged[work]  # computed again, as narrowing may have changed work
        update = work[moving]
        converged[update] = np.abs(new[moving] - beta[update]) < tol
        beta[update] = new[moving]
    # The final pass: the information, summed by (cluster, unit) pair (by
    # unit, without clusters) through each cell's row of unit_rows.
    groups = np.zeros(n_cells, dtype=np.intp) if clusters is None else clusters
    n_groups = int(groups.max()) + 1 if n_cells else 0
    rows = variance.unit_rows(slice(None))
    keys = np.repeat(groups, np.diff(rows.indptr)) * variance.n_units + rows.indices
    pair_keys, pair_of = np.unique(keys, return_inverse=True)
    pair_group, pair_unit = np.divmod(pair_keys, variance.n_units)
    rows = sp.csr_matrix((rows.data, pair_of, rows.indptr), shape=(n_cells, pair_keys.size))
    by_unit = group_indicator(pair_unit, variance.n_units)
    out = {key: np.full(n_genes, np.nan) for key in ("lfc", "se", "intercept")}
    if clusters is not None:
        out.update({key: np.full(n_genes, np.nan) for key in ("cluster_excess", "cluster_b", "cluster_w2")})
        out["informative"] = np.zeros(n_genes, dtype=bool)
    step = max(1, int(block_bytes // (8 * variance.floats_per_gene(pair_keys.size, n_groups))))
    for start in range(0, len(genes), step):
        part = slice(start, start + step)
        cols, beta_part = genes[part], beta[part]
        y_part = y if clusters is None or step >= len(genes) else y[:, part]  # read for the clusters' scores
        info, pairs = np.zeros(cols.size), np.zeros((pair_keys.size, cols.size))
        if clusters is not None:
            score_c, info_c = np.zeros((n_groups, cols.size)), np.zeros((n_groups, cols.size))
        for sl in blocks:
            mu = base_of(sl, cols) * np.exp(beta_part)
            w = 1.0 / (1.0 + alpha[cols] * mu)
            mu_w = mu * w
            info += mu_w.sum(axis=0)
            pairs += rows[sl].T @ mu_w
            if clusters is not None:
                onehot = group_indicator(clusters[sl], n_groups)
                score_c += np.asarray((onehot @ y_part[sl].multiply(w)).todense()) - onehot @ mu_w
                info_c += onehot @ mu_w
        units = by_unit @ pairs
        with np.errstate(divide="ignore", invalid="ignore"):
            baseline_quad = variance.form(units, units, cols)
            out["se"][cols] = np.where(info > 0, np.sqrt(1.0 / info + baseline_quad / info ** 2), np.nan)
        if clusters is None:
            continue
        own = variance.grouped_form(pairs, pair_unit, pair_group, n_groups, cols)
        weighted = by_unit @ (info_c[pair_group] * pairs)  # B
        with np.errstate(divide="ignore", invalid="ignore"):
            sq = (info_c ** 2).sum(axis=0)
            baseline_part = own - 2.0 * variance.form(weighted, units, cols) / info + sq / info ** 2 * baseline_quad
            out["cluster_excess"][cols] = (score_c ** 2).sum(axis=0) - (info - sq / info) - baseline_part
            b = sq - 2.0 * (info_c ** 3).sum(axis=0) / info + sq ** 2 / info ** 2
            out["cluster_b"][cols] = b
            out["cluster_w2"][cols] = sq / info ** 2
        interior = converged[part] & (beta_part > lo[part] + 1e-8) & (beta_part < ETA_MAX)
        out["informative"][cols] = ((info_c > 0).sum(axis=0) >= 2) & interior & (b > 0)
    out["converged"] = np.zeros(n_genes, dtype=bool)
    out["lfc"][genes] = beta
    out["intercept"][genes] = np.log(bsum / n_cells)
    out["converged"][genes] = converged
    out["n_fit"] = int(genes.size)
    return out


# Clusters of control cells, by their effective number, that tau^2 needs to be estimated from them.
_MIN_CONTROL_CLUSTERS = 10
# How many a stratum needs for what one of them does to be told from what its neighbours there do.
_MIN_STRATUM_CLUSTERS = 5
# How alike the controls and the other cells may lie over the clusters (0: none shared, as guides; 1: the same shares,
# as donors) for the controls' to be their own. Not 0: a doublet's guide may be a control one.
_MAX_SHARED_CLUSTERS = 0.1
# Else from the perturbations: the informative ones (cells in two clusters) a gene needs for its own.
_MIN_CLUSTER_PERTURBATIONS = 10
# A perturbation with a fold change of this many standard errors has a clear
# effect on the gene, and is left out of its tau^2 (see _cluster_variance).
_CLUSTER_MAX_Z = 3.0
# The values of tau^2 those standard errors are tried with, a gene's sums kept
# for each: at infinity no perturbation is left out.
_TAU2_LEVELS = np.array([0.0, *(0.001 * 2.0 ** np.arange(12)), np.inf])


class _ControlClusters:
    """How the clusters of control cells lie over the strata, and what that
    makes of the moments ``tau^2`` is estimated from.

    ``clusters`` codes each control's cluster (-1: none, in the baseline
    only). A control cell has no effect, so with its score ``r_i = w_i (y_i -
    mu_i)`` and information ``I_i`` at the baseline, a cluster's ``U_c^2 - sum
    r_i^2``, ``U_c = sum r_i``, sums the products of pairs of its cells: 0 on
    average without a cluster effect, whatever the dispersion, and with one
    ``tau^2`` times their information. But the baseline was fitted to these
    very cells, and moves in stratum ``b`` by ``kappa_b / A_b`` times the sum
    of its scores (``A_b`` its information, ``kappa_b = Y_b / (Y_b + 1)`` what
    the prior's one count leaves). That takes from each cluster's score its
    share ``p_cb`` of every other's, and of its own. With ``p_cb`` the
    cluster's share of the stratum's exposure, whatever the gene, the sum over clusters
    has an expectation in closed form, ``offset + b tau^2``
    (:meth:`expectation`), exact also where a cluster holds most of a stratum
    or a stratum few cells.

    A cluster is weighted by ``1 / e_c``, its exposure: by the pairs alone, one
    large group (controls "unassigned" to a guide) would outweigh all guides.
    ``effective`` is the number of clusters of equal weight that would tell as
    much, near 0 when each has a stratum to itself: then its effect cannot be
    told from the stratum's."""

    def __init__(self, clusters: np.ndarray, strata: np.ndarray, s: np.ndarray, n_strata: int):
        n_clusters = int(clusters.max(initial=-1)) + 1
        exposure = np.bincount(strata, weights=s, minlength=n_strata)
        known = clusters >= 0
        share = s[known] / exposure[strata[known]]
        shape, at = (n_clusters, n_strata), (clusters[known], strata[known])
        p = sp.csr_matrix((share, at), shape=shape)
        cells = sp.csr_matrix((share ** 2, at), shape=shape)  # sum of p_i^2 over the cluster's cells in the stratum
        self.weight = 1.0 / np.bincount(clusters[known], weights=s[known], minlength=n_clusters)
        weigh = sp.diags(self.weight)
        squared, both = p.multiply(p).tocsr(), (p.T @ p).toarray()
        # E sum_c weight_c (...) as forms in A (strata) and kappa A
        self._own = (p.T @ weigh @ p).toarray()
        self._pull = (p.T @ weigh @ squared).toarray()
        self._others = self._own * both
        self._pairs = (weigh @ (squared - cells)).tocsr()
        self._cells = self.weight @ cells, self.weight @ cells.multiply(p).tocsr(), np.diag(both)
        # each cluster's part of b at A = exposure, kappa = 1
        reach = p @ sp.diags(exposure)
        info = np.asarray(reach.sum(axis=1)).ravel()
        cell_part = cells @ (exposure ** 2 * (1.0 + np.diag(both))) - 2.0 * cells.multiply(p) @ exposure ** 2
        part = self.weight * (
            info ** 2 - 2.0 * info * (squared @ exposure)
            + np.asarray(reach.multiply(reach @ both).sum(axis=1)).ravel() - cell_part
        )
        part = np.where(part > 1e-9 * self.weight * info ** 2, part, 0.0)
        self.effective = float(part.sum() ** 2 / (part ** 2).sum()) if part.any() else 0.0
        self.part = part / max(part.sum(), 1e-300)
        # a stratum's clusters are worth 1 / sum_c p_cb^2 of equal size
        self.distinct = (part > 0) & (reach @ np.diag(both) * _MIN_STRATUM_CLUSTERS <= info * (1.0 + 1e-9))

    def expectation(self, info: np.ndarray, kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``offset`` and ``b`` per gene, from the strata's information and
        ``kappa`` (strata x genes), and each cluster's part of ``offset``
        summed over the genes."""
        moved = kappa * info
        sizes, shares, squares = (x[:, None] for x in self._cells)
        taken = (2.0 * kappa - kappa ** 2) * info
        offset = -np.asarray(self._pairs.sum(axis=0)).ravel() @ taken
        b = (
            np.einsum("bg,bg->g", info, self._own @ info) - 2.0 * np.einsum("bg,bg->g", info, self._pull @ moved)
            + np.einsum("bg,bg->g", moved, self._others @ moved)
            - (info ** 2 * (sizes * (1.0 + kappa ** 2 * squares) - 2.0 * kappa * shares)).sum(axis=0)
        )
        return offset, b, -self._pairs @ taken.sum(axis=1)


def _control_cluster_sums(
    blocks: Iterable[tuple[sp.csr_matrix, np.ndarray, np.ndarray]], baseline: _OffsetBaseline, *, block_cells: int,
) -> np.ndarray:
    """One control cluster's ``U^2 - sum r_i^2`` (:class:`_ControlClusters`)
    and the three parts of its variance, ``P``, ``P^2 / I`` and ``P^2``, per
    gene (:func:`_control_cluster_variance`), from ``blocks`` of its cells:
    their counts, size factors and strata."""
    score, info, score_sq, info_sq = np.zeros((4, baseline.dispersion.size))
    for y, s, strata in blocks:
        for start in range(0, y.shape[0], block_cells):
            sl = slice(start, start + block_cells)
            r = s[sl, None] * baseline.mean[strata[sl]]  # mu, then mu w, then the scores: three arrays at a time
            w = 1.0 / (1.0 + baseline.dispersion * r)
            r *= w
            info += r.sum(axis=0)
            info_sq += np.einsum("ig,ig->g", r, r)
            w *= y[sl].toarray()
            np.subtract(w, r, out=r)
            score += r.sum(axis=0)
            score_sq += np.einsum("ig,ig->g", r, r)
    pairs = info ** 2 - info_sq
    return np.stack([score ** 2 - score_sq, pairs, pairs ** 2 / np.where(info > 0, info, 1.0), pairs ** 2])


def _control_cluster_expectation(
    design: _ControlClusters, baseline: _OffsetBaseline,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:meth:`_ControlClusters.expectation` at the baseline, by blocks of genes."""
    n_genes = baseline.dispersion.size
    (offset, b), of_clusters = np.zeros((2, n_genes)), np.zeros(design.part.size)
    held = baseline.has_controls
    for start in range(0, n_genes, 1024):
        part = slice(start, start + 1024)
        mu = np.where(held[:, None], baseline.mean[:, part], 0.0)
        info = mu * _weighted_exposure(baseline.s1_at, baseline.depths, baseline.dispersion[part] * mu)
        fitted = baseline.s1[:, None] * mu
        kappa = fitted / (fitted + 1.0) if held.size > 1 else np.ones_like(fitted)
        offset[part], b[part], taken = design.expectation(info, kappa)
        of_clusters += taken
    return offset, b, of_clusters


def _control_cluster_variance(excess: np.ndarray, b: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    """The between-cluster variance ``tau^2`` of each gene from the clusters
    of control cells: ``excess`` is the weighted sum of their moments less its
    offset, ``b`` its coefficient (:class:`_ControlClusters`), and ``v0`` to
    ``v2`` the sums of ``weight^2`` times ``P``, ``P^2 / I`` and ``P^2``.

    A gene's own estimate is ``excess / b``. A cluster's moment sums the
    products of pairs of its cells, whose information is ``P = I^2 - sum
    I_i^2``: 0 for a cluster of one cell, which tells nothing and adds no
    noise. With scores about normal the estimate has the sampling variance ``v = 2
    sum weight^2 (P + 2 tau^2 P^2 / I + tau^4 P^2) / b^2`` (the middle term for
    cells of equal information), taken at the genes' mean ``tau^2``:
    with 20 or 30 control guides it is wider than most ``tau^2`` are, and a
    perturbation of more cells than a guide would pay for every gene whose
    estimate came out high. So the estimates are shrunk toward their mean by
    how much of their spread that explains: ``m + V / (V + v) (excess / b -
    m)``, ``V`` the variance of ``tau^2`` between genes (DerSimonian and Laird's
    moment estimate) and ``m`` the mean weighted by ``1 / (V + v)``. Many
    guides, or genes that differ, keep each gene its own; with neither, all
    get about the pooled one, ``sum excess / sum b``. A gene far above
    ``m`` keeps its own estimate and is left out of ``m``, ``V`` and the level
    ``v`` is taken at: one that varies far more than the rest would make ``V``
    wide enough to leave every gene its noise. Far is 3 standard deviations
    ``sqrt(V + v)``, and more by the estimate's skew (Cornish and Fisher's
    first term, for Poisson counts): of a gene with few control counts, two
    or three that fall in one guide are chance. Clipped at 0. Returns ``(tau2, pooled)``."""
    told = b > 0
    if not told.any():
        return np.zeros(b.size), 0.0
    pooled = max(float(excess[told].sum() / b[told].sum()), 0.0)
    estimate = excess[told] / b[told]
    # the cut in standard deviations, with the skew that n clusters of information I give the estimate
    n, info = b[told] ** 2 / v2[told], v1[told] / v0[told]
    cut = 3.0 + 4.0 / 3.0 * (8.0 ** 0.5 + 2.0 ** 0.5 / info) / np.sqrt(n)
    level, bulk = pooled, np.ones(estimate.size, dtype=bool)
    for _ in range(100):
        noise = 2.0 * (v0 + 2.0 * level * v1 + level ** 2 * v2)[told] / b[told] ** 2
        within, weight = estimate[bulk], 1.0 / noise[bulk]
        mean = np.average(within, weights=weight)
        freedom = weight.sum() - (weight ** 2).sum() / weight.sum()
        spread = float((weight * (within - mean) ** 2).sum()) - (within.size - 1)
        between = max(spread / freedom, 0.0) if freedom > 0 else 0.0
        mean = np.average(within, weights=1.0 / (between + noise[bulk]))
        last, last_size, level = level, bulk.sum(), max(mean, 0.0)
        bulk &= estimate <= mean + cut * np.sqrt(between + noise)
        if bulk.sum() == last_size and abs(level - last) <= 1e-3 * level:
            break
    tau2 = np.full(b.size, max(mean, 0.0))
    shrunk = mean + between / (between + noise) * (estimate - mean)
    tau2[told] = np.maximum(np.where(bulk, shrunk, estimate), 0.0)
    return tau2, pooled


def _control_cluster_table(
    excess: np.ndarray, b: np.ndarray, distinct: np.ndarray, cells: np.ndarray, names: np.ndarray,
) -> pd.DataFrame:
    """What each control cluster adds to the pooled ``tau^2``, ``sum excess /
    sum b``, those that raise it most first; NaN, and last, for those not
    ``distinct``. The baseline is not fitted again without each, so
    ``pooled_without`` is approximate for one that holds much of its strata."""
    own, without = np.full((2, excess.size), np.nan)
    own[distinct] = excess[distinct] / b[distinct]
    without[distinct] = (excess.sum() - excess[distinct]) / (b.sum() - b[distinct])
    table = pd.DataFrame({"n_cells": cells, "tau2": own, "pooled_without": np.maximum(without, 0.0)},
                         index=pd.Index(names[:cells.size].astype(str), name="cluster"))
    return table.iloc[np.argsort(without, kind="stable")]  # not clipped: several may bring it to 0


def _tau2_level(lfc: np.ndarray, se: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """The first of :data:`_TAU2_LEVELS` at which each fold change is under
    :data:`_CLUSTER_MAX_Z` standard errors ``sqrt(se^2 + tau^2 w2)``."""
    return np.searchsorted(_TAU2_LEVELS, ((lfc / _CLUSTER_MAX_Z) ** 2 - se ** 2) / w2)


def _cluster_variance(excess: np.ndarray, b: np.ndarray, n: np.ndarray):
    """The between-cluster variance ``tau^2`` of each gene's fold change, by
    the method of moments pooled over perturbations, where the controls have
    too few clusters of their own (:func:`_control_cluster_variance`).

    In cluster ``c`` of a perturbation the fold change is ``beta + b_c``,
    ``Var b_c = tau^2``. With ``U_c`` and ``I_c`` the cluster's score and
    information at the fitted ``beta`` (``I = sum I_c``), ``E sum U_c^2 =
    sum I_c (1 - I_c / I) + tau^2 (sum I_c^2 - 2 sum I_c^3 / I + (sum
    I_c^2)^2 / I^2)``: the first term is the expectation without a cluster
    effect, less the degree of freedom ``beta`` takes, as for the controls'
    dispersion. ``excess`` and ``b`` (levels x genes) are sums over the
    informative perturbations, ``n`` of them, whose :func:`_tau2_level` is
    that level: of ``sum U_c^2`` less the first term, and of the coefficient
    of ``tau^2``.

    A perturbation with a clear effect on the gene is left out. Guides that
    knock their target down unequally carry unequal parts of that effect, a
    spread in proportion to it which a perturbation without an effect does
    not have; pooled, it would make the test of every other perturbation
    conservative. What is clear depends on ``tau^2`` itself, by the gene: a
    level fits a gene when it is at least twice the estimate from the
    perturbations kept there (twice, as an estimate can fall short by
    chance). The bound then leaves out few perturbations without an effect,
    however much the gene's clusters vary, and so hardly biases ``tau^2``.

    A gene with at least :data:`_MIN_CLUSTER_PERTURBATIONS` informative
    perturbations gets its own estimate. It starts with none left out and
    goes down to the first level that fits, estimating again, while half that
    many are kept: at a low level the few small perturbations left could give
    a gene that varies an estimate near 0. The other genes get the estimate
    pooled over every gene, each at the lowest level that fits it, where the
    fewest effects are left and one gene's error averages out. Estimates are
    clipped at 0.
    Returns ``(tau2, pooled, own)``, ``own`` marking the genes with their own
    estimate; ``pooled`` is NaN when no perturbation is informative (and
    ``tau2`` 0)."""
    excess, b, n = (np.cumsum(sums, axis=0) for sums in (excess, b, n))
    if b[-1].sum() <= 0:
        return np.zeros(b.shape[1]), float("nan"), np.zeros(b.shape[1], dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = np.maximum(excess / b, 0.0)
    genes = np.arange(b.shape[1])
    lowest = np.argmax(2.0 * estimate <= _TAU2_LEVELS[:, None], axis=0), genes
    pooled = max(float(excess[lowest].sum() / b[lowest].sum()), 0.0)
    level = np.full(genes.size, _TAU2_LEVELS.size - 1)
    while True:
        lower = np.minimum(np.searchsorted(_TAU2_LEVELS, 2.0 * estimate[level, genes]), level)
        lower = np.where(2 * n[lower, genes] >= _MIN_CLUSTER_PERTURBATIONS, lower, level)
        if (lower == level).all():
            break
        level = lower
    own = n[-1] >= _MIN_CLUSTER_PERTURBATIONS
    return np.where(own, estimate[level, genes], pooled), pooled, own


def _sparse_levels(
    factors: "list[tuple[str, np.ndarray, np.ndarray]]", control_rows: np.ndarray, perturbed_rows: np.ndarray,
    size_factors: np.ndarray, pooled: np.ndarray, dispersion: np.ndarray,
) -> list[str]:
    """The levels, described, whose controls tell little of their own
    baselines: for half of the genes (their ``pooled`` control means and
    ``dispersion``) the level's log mean has a standard error above 0.4 from
    its controls alone, and at least a twentieth of the perturbed cells are
    compared with it. There the prior, near the pooled mean, weighs in, the
    estimate's errors are far from normal, and a gene that differs between
    levels can pass for an effect. ``factors`` lists each categorical
    column's name, level names and codes by cell."""
    found = []
    if not pooled.size or not perturbed_rows.size:
        return found
    for column, names, codes in factors:
        if len(names) < 2:  # one level: its baseline is the pooled mean
            continue
        exposure = np.bincount(codes[control_rows], weights=size_factors[control_rows], minlength=len(names))
        n_controls = np.bincount(codes[control_rows], minlength=len(names))
        share = np.bincount(codes[perturbed_rows], minlength=len(names)) / perturbed_rows.size
        for level in np.flatnonzero((n_controls > 0) & (share >= 0.05)):
            information = n_controls[level] / (n_controls[level] / (exposure[level] * pooled) + dispersion)
            if np.median(information) >= 1 / 0.4 ** 2:
                continue
            found.append(f"{column}={names[level]!s} ({n_controls[level]} controls, {share[level]:.0%} of the perturbed cells)")
    return found


def _nb_offset_matrices(cluster: bool) -> dict[str, "np.typing.DTypeLike"]:
    """An ``nb_offset_test`` result's matrices, by key: an unshrunk
    ``nb_glm_test`` result's, and with ``cluster`` the model standard error
    and the effective number of clusters."""
    return {
        **_nb_glm_matrices(shrunk=False),
        **({"layers/standard_error_model": np.float64, "layers/clusters_effective": np.float32} if cluster else {}),
    }


@accepts_in_memory
def nb_offset_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    strata: str | None = None,
    covariates: Iterable[str] | None = None,
    cluster: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    cell_mask: "ArrayLike | Sequence[str] | None" = None,
    gene_mask: "ArrayLike | Sequence[str] | None" = None,
    size_factors: ArrayLike | None = None,
    size_factor_method: Literal["libsize", "geomeans", "deseq2"] = "libsize",
    dispersion: float | ArrayLike | None = None,
    shrink_dispersion: bool = True,
    min_mu: float | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    chunk_size: int = 2048,
    min_cells_expressed: int = 0,
    min_pct_ctrl: float = 0.01,
    min_pct_pert: float = 0.002,
    min_cells_ctrl: int = 1,
    min_cells_pert: int = 1,
    min_mean_ctrl: float = 0.05,
    min_mean_pert: float = 0.005,
    min_total_count: float = 1.0,
    lfc_base: Literal["log2", "ln"] = "log2",
    corr_method: Literal["benjamini-hochberg", "bonferroni"] = "benjamini-hochberg",
    data_name: str | None = None,
    output_path: str | Path | None = None,
    scanpy_format: bool = False,
    verbose: int | bool = True,
    memory_limit_gb: float | None = None,
    n_jobs: int | None = None,
    resume: bool = True,
    checkpoint_interval: int | None = None,
    force: bool = False,
) -> RankGenesGroupsResult:
    """Negative binomial test of each perturbation on its own cells, with the
    controls as a fixed per-stratum baseline.

    For gene *g* in a cell *i* of stratum *b*, the model is
    ``y_i ~ NB(s_i m_bg exp(beta), alpha_g)``: ``m_bg`` is the control cells'
    mean in the stratum (counts per unit size factor), fixed from one pass
    over the controls, and ``beta`` is the one parameter fitted per
    perturbation and gene, on the perturbation's cells only. This is the
    cell-level :func:`~crispyx.nb_glm_test` with ``covariates=[strata]`` whose
    stratum effects are taken from the controls rather than estimated
    jointly, which they dominate anyway when every stratum holds thousands
    of control cells against a perturbation's handful: on such screens the
    two agree to a few percent in ``beta`` and its standard error
    (:doc:`/nb_glm`). The difference is cost. The joint fit holds every
    control cell in each fit and solves a design with one column per stratum
    (hundreds, for lane x donor); this fit reads the controls once and then
    each perturbation's own cells, so a genome-wide screen whose
    perturbations have 20-40 cells spread one per stratum, where no
    pseudo-bulk unit can be formed and the joint fit takes days, runs in
    minutes.

    The baseline comes in two forms. With ``strata``, one categorical
    column, it is the stratum's control mean, its cells weighted as the
    perturbations' fits weigh theirs (so that a group of control cells has no
    fold change against it also where counts are not proportional to depth),
    with a prior worth one count at
    the pooled control mean ``m_g``, so that a stratum whose controls happen
    to have no count of a gene, where few were expected, stays near ``m_g``
    rather than near zero (which would send a single count among the
    perturbed cells to a large ``beta``), while a gene that many expected
    counts show is absent from a stratum keeps a small baseline there; no
    design matrix is built, so it suits hundreds of thousands of cells over
    hundreds of lane x donor strata. The dispersion is then ``dispersion``
    as given (one value, or one per gene), or the method-of-moments estimate
    from the controls pooled over strata, with the parametric
    mean-dispersion trend for genes below 0.5 counts per unit size factor:
    ``a0 + a1 / mean`` fitted on the genes above, evaluated at each gene's
    own mean, and flat (PyDESeq2's trimmed-mean fallback) when those genes
    show no rise toward low means. Below that mean the gene-wise moment
    estimates are too noisy to use: with a few thousand controls about half
    of those under 0.1 counts clip at zero, so their median sits far below
    the dispersion they estimate. Above it, with ``shrink_dispersion`` (the
    default), each gene is tested at DESeq2's maximum a posteriori
    dispersion: the moment estimate's sampling distribution (normal, with
    the delta-method variance of a moment estimate) times a log-normal
    prior around the trend rescaled to the running median of the estimates
    (the parametric fit follows the mean dispersion, above the typical one
    by the spread's skew), whose variance is the spread of the estimates about the trend
    less their sampling variance, at least 0.25; a gene more than two
    residual SDs above the trend keeps its estimate, as in DESeq2. Near 0.5
    counts the estimate's sampling SD, about ``sqrt(2 / n) / mean``, is as
    large as typical dispersions, so unshrunk a gene whose controls happen
    to vary less than Poisson is tested at the floor 1e-8, as Poisson. The
    controls must leave residual degrees of freedom for this estimate (a
    stratum with two controls; more control units than design columns);
    otherwise pass ``dispersion``.
    With ``covariates``, any design (one-hot levels and continuous terms
    such as the log cells per pseudo-bulk unit), the controls' GLM on
    ``~ covariates`` is fitted once with DESeq2's dispersion steps on the
    controls alone (:func:`~crispyx.de.glm.fit_glm_deseq2`, its MAP step with
    ``shrink_dispersion``), and each cell's
    baseline is its fitted control mean, floored at ``min_mu``. Each level
    of a categorical covariate has the stratum's prior, one count at the
    pooled control mean, so a gene that none of a level's controls express
    keeps a baseline there. This is the
    pseudo-bulk analogue of the stratum baseline: ``nb_glm_test`` with the
    same covariates refits the whole control set in every fit of
    ``targets_per_fit`` perturbations, here it is fitted once. Cells whose
    stratum or level has no control carry no baseline and are left out,
    with a warning. ``beta`` is fitted by Fisher scoring from its Poisson
    start, held above the fitted-mean floor implied by ``min_mu`` and below
    ``exp(20)``. Its standard error is ``sqrt(1/I + V_base)``: the Wald
    variance at the optimum plus the baseline's own, by the delta method
    (with ``strata``, through each stratum's control total and the pooled
    mean; with ``covariates``, ``xbar' (X0' W0 X0)^-1 xbar`` for the
    perturbation's information-weighted mean design row ``xbar``). Its
    share is about ``N_pert / N_ctrl``: negligible with many controls, as
    large as the Wald variance when the controls are as few as a
    perturbation's cells. A stratum or level whose controls are too few to
    tell most genes' level there (a standard error above 0.4 in the log
    mean) is warned about when it holds 5% of the perturbed cells or more:
    where it differs strongly from the others, some false hits remain.

    The result has the layout of :func:`~crispyx.nb_glm_test`'s (``X`` the fold
    change in ``lfc_base``, ``standard_error``, ``z_score``, ``pvalue``,
    ``pvalue_adj``, ``intercept``, ``dispersion``, ``pts``, ``converged``),
    so :func:`~crispyx.tl.shrink_lfc` and every reader of an NB-GLM result accept it;
    ``uns["method"]`` is ``"nb_offset"``. The expression filters are
    :func:`~crispyx.nb_glm_test`'s, with the same defaults; with
    ``min_cells_pert=0`` a pair with no count among the perturbed cells is
    fitted to the fitted-mean floor, and ``pts == 0`` marks it (a gene with
    no control count has no baseline and stays NaN). An existing output is
    reused when it was computed from the same input and arguments
    (:ref:`auto-reload`).

    Parameters
    ----------
    data
        Path to an h5ad file of raw counts, or a backed AnnData. An
        in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    perturbation_column, groupby
        obs column with the perturbation labels (``groupby`` is Scanpy's name
        for it).
    control_label, reference
        The control label (``reference`` is Scanpy's name); inferred from
        common patterns when None.
    strata
        obs column of the stratum each cell belongs to (10x lane, donor, or
        their combination as one string column). None, without
        ``covariates``, fits one stratum, the plain two-group comparison.
    covariates
        obs columns of the controls' design instead of ``strata`` (not
        both): string or categorical columns are one-hot encoded, numeric
        ones enter as they are. The controls' design must have full rank.
    cluster
        obs column of the unit a perturbation's cells share beyond the
        model: the guide (guides knock down unequally), the donor or the
        clone (combine columns into one first, as for ``strata``). The
        model's standard error treats a perturbation's cells as independent,
        so it understates the uncertainty more the more cells a
        perturbation has: its variance ``1/I`` shrinks with the cells,
        while a cluster's own departure from the perturbation's effect
        does not average out. With ``cluster``, each cluster's fold change
        is ``beta + b_c`` with ``Var b_c = tau^2``, and the standard error is
        ``sqrt(1/I + V_base + tau^2 sum_c (I_c/I)^2)``, ``I_c`` the cluster's share of
        the information: a perturbation with one guide gets the whole
        ``tau^2``, one with four equal guides a quarter. ``tau^2`` is
        estimated per gene by the method of moments from the clusters'
        scores, less their share of the baseline's error. When the
        controls' clusters hold few other cells, as guides do, and are worth
        10 of equal size or more, it comes from those, which have no effect to
        carry unequally, each gene's estimate shrunk toward the genes' mean by
        its noise. Otherwise, as for donors or with ``covariates``, it is pooled over the perturbations with cells in at least
        two clusters and no clear effect on the gene (a fold change under
        three standard errors, ``tau^2`` included), and a gene with fewer
        than 10 such perturbations gets the estimate pooled over all genes.
        (A sandwich estimate from a perturbation's 2-4 guides alone is too
        variable to test with, and undefined for one guide.) ``beta`` is
        unchanged. Also stored: ``standard_error_model`` (``sqrt(1/I + V_base)``), ``clusters_effective``
        (``1 / sum_c (I_c/I)^2``),
        ``var["cluster_variance"]`` (``tau^2``, natural-log scale),
        ``obs["n_clusters"]``, ``uns["cluster_variance_pooled"]``,
        ``uns["cluster_variance_from"]`` (``"controls"`` or
        ``"perturbations"``) and, from the controls,
        ``uns["cluster_variance_controls"]``: a table of their clusters
        (``n_cells``, the cluster's own ``tau2`` over all genes, and about the
        pooled ``tau^2`` without it, ``pooled_without``), those that raise it
        most first. The last two are NaN for a cluster in strata whose
        clusters are worth fewer than 5 of equal size, where one with an
        effect is not told from the others.
        ``tau^2`` is the spread of the genes a perturbation leaves alone,
        which decide the false-discovery rate; unequal knockdown also
        spreads a strong effect in proportion to its size, which the
        standard error does not include. With ``strata`` on the same column
        (donor), the donors' main effects are in the baseline and ``tau^2``
        is the donor-by-perturbation spread.
    gene_name_column
        var column with gene symbols; None uses ``var_names``.
    perturbations
        The perturbations to test; None tests every non-control label. An
        empty list writes an empty result.
    cell_mask, gene_mask
        The cells and genes to analyse: a boolean array over the file's
        cells (genes), or a sequence of obs (var) names. The result is the
        one this function gives on the file :func:`~crispyx.write_filtered_subset`
        would write with these masks, without writing it: the controls, the
        size factors (``"libsize"``: totals over the kept genes) and the
        dispersions come from the kept cells and genes only, and the result
        holds the kept genes. The fits read the kept cells only; the
        size-factor pass skips stretches of cells outside ``cell_mask``.
    size_factors, size_factor_method
        As in :func:`~crispyx.nb_glm_test`: per-cell factors as given (one per cell
        of the file; with ``cell_mask``, those of the kept cells are used),
        or computed once for all (kept) cells by the method.
    dispersion
        The NB dispersion to test at, one value or one per gene of the file
        (with ``gene_mask``, those of the kept genes are used), e.g. a
        control-only estimate. None estimates it from the controls as
        described above.
    shrink_dispersion
        If True (default), test at the MAP dispersions toward the trend
        (genes far above it keep their gene-wise one, as in DESeq2); if
        False, at the gene-wise ones, where a gene with less than Poisson
        variance among the controls sits at 1e-8. The layers
        ``dispersion_raw`` and ``dispersion_trend`` hold the gene-wise
        estimates and the trend either way (without ``covariates``, rescaled
        from 0.5 counts up), and ``uns["dispersion_prior_var"]``
        the prior variance (NaN when not shrunk). Ignored with ``dispersion``.
    min_mu
        Floor on fitted means, as in :func:`~crispyx.nb_glm_test`; None chooses 1e-6
        for single cells and 0.5 for pseudo-bulk from the share of zeros.
    max_iter, tol
        Fisher-scoring iterations and the step below which a gene counts as
        converged.
    chunk_size
        Cells read per block when computing size factors.
    min_cells_expressed, min_pct_ctrl, min_pct_pert, min_cells_ctrl, min_cells_pert, min_mean_ctrl, min_mean_pert, min_total_count
        :func:`~crispyx.nb_glm_test`'s expression filters, with its defaults.
    lfc_base
        ``"log2"`` (default) or ``"ln"`` for ``X`` and ``standard_error``.
    corr_method
        ``"benjamini-hochberg"`` or ``"bonferroni"``, per perturbation.
    data_name, output_path
        The output file: ``output_path`` as given, else beside the input
        with the ``nb_offset`` suffix or ``data_name``.
    scanpy_format
        Also write Scanpy's ``uns["rank_genes_groups"]``.
    verbose
        Print progress.
    memory_limit_gb
        Bounds the cells a fit holds dense at a time, and with
        ``covariates`` the genes the control fit holds dense at a time
        (``None``: the memory available). The baseline itself is
        ``strata x genes`` floats, and 48 bytes for each more while it is
        formed (32 with ``dispersion`` given), whatever the limit, or with ``covariates`` the controls'
        sparse counts plus ``genes x columns`` coefficients and their
        information (``X0' W0 X0`` per gene, for the baseline's variance),
        ``genes x columns^2`` float64 held for the whole run: a
        ``MemoryError`` is raised before the controls' fit when that array
        alone would take over 90% of the budget.
    n_jobs
        Perturbations fitted concurrently, in threads (None or -1: all
        cores). The controls are read once, each perturbation's cells once.
    resume
        If True (default), continue an interrupted run from its last
        checkpoint, skipping the perturbations it had finished (the pass over
        the controls is repeated). Only a checkpoint from this crispyx
        version and a call with the same input and result-affecting
        parameters is used (``n_jobs`` and ``memory_limit_gb`` may differ);
        any other is discarded with a warning. Partial results live in a
        hidden ``.<output name>.resume`` directory until the output is
        written. False, or ``force=True``, starts over.
    checkpoint_interval
        Perturbations between checkpoint saves; None chooses one from the
        number of perturbations.
    force
        Recompute even when a reusable output exists.

    Returns
    -------
    RankGenesGroupsResult
        One row per perturbation; see :func:`~crispyx.nb_glm_test`.
    """
    name = "nb_offset_test"
    if perturbations is not None:
        perturbations = [str(p) for p in perturbations]
    covariates = list(covariates or [])
    if strata is not None and covariates:
        raise ValueError(f"{name}: give strata or covariates, not both (a stratum column can be one of the covariates)")
    call_args = dict(locals())
    call_args.pop("name")
    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column, groupby=groupby, control_label=control_label,
        reference=reference, fn_name=name,
    )
    if min_mu is not None and min_mu < 0:
        raise ValueError(f"min_mu must be >= 0, got {min_mu}")
    if size_factors is None and size_factor_method not in _SIZE_FACTOR_METHODS:
        raise ValueError(f"size_factor_method must be 'libsize', 'geomeans' or 'deseq2', not {size_factor_method!r}")
    if lfc_base not in ("log2", "ln"):
        raise ValueError(f"lfc_base must be 'log2' or 'ln', got {lfc_base!r}")
    if dispersion is not None:
        dispersion = np.asarray(dispersion, dtype=np.float64)
        if not np.isfinite(dispersion).all() or (dispersion <= 0).any():
            raise ValueError(f"{name}: dispersion must be positive and finite")

    path = resolve_data_path(data)
    cell_mask = _resolve_axis_mask(cell_mask, path, "obs", name="cell_mask")
    gene_mask = _resolve_axis_mask(gene_mask, path, "var", name="gene_mask")
    call_args.update(cell_mask=cell_mask, gene_mask=gene_mask)  # names and booleans that agree, one result
    path, output_path, fingerprint, reused = _start(
        path, call_args, method="nb_offset", data_name=data_name, output_path=output_path,
        perturbation_column=perturbation_column, control_label=control_label, force=force, verbose=verbose,
    )
    if reused is not None:
        return reused
    resume = resume and not force

    storage_format = _storage_format_warning_csc(path, name)
    backed = read_backed(path)
    try:
        kept_genes = np.arange(backed.n_vars) if gene_mask is None else np.flatnonzero(gene_mask)
        if storage_format == "csc":
            sample = backed.X[:, kept_genes[:256]]
            if cell_mask is not None:
                sample = sample[cell_mask]
        else:
            sample = backed.X[np.flatnonzero(cell_mask)[:1024] if cell_mask is not None else slice(0, 1024)]
            if gene_mask is not None:
                sample = sample[:, kept_genes]
        for column in (perturbation_column, strata, cluster, *covariates):
            if column is not None and column not in backed.obs.columns:
                raise KeyError(f"Column '{column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}")
        if size_factors is not None:
            size_factors = _validate_size_factors(size_factors, backed.n_obs, cell_mask)
        input_labels = label_strings(backed.obs[perturbation_column])  # as sort_by_perturbation orders them
        if dispersion is not None and dispersion.ndim and dispersion.shape != (backed.n_vars,):
            raise ValueError(
                f"{name}: dispersion has shape {dispersion.shape}; expected one value or ({backed.n_vars},)"
            )
    finally:
        backed.file.close()
    gene_columns = None if gene_mask is None else kept_genes  # the columns read from every block
    n_genes = kept_genes.size
    if dispersion is not None and dispersion.ndim:
        dispersion = dispersion[kept_genes]
    _validate_counts_chunk(sample, context=name)
    if min_mu is None:
        min_mu = _default_min_mu(sample, verbose=verbose, name=name)
    del sample  # 1024 cells' (or 256 genes') counts, unbudgeted

    # The control label among the cells kept, found once and checked before
    # a sorted copy, shared with other calls, is ordered by it.
    kept_input = input_labels if cell_mask is None else input_labels[cell_mask]
    control_label = resolve_control_label(kept_input, control_label)
    if not (kept_input == control_label).any():
        outside = cell_mask is not None and (input_labels == control_label).any()  # else a typo, mask or not
        raise ValueError(
            f"Control group contains no cells: no cell{' kept by cell_mask' if outside else ''} in obs "
            f"column {perturbation_column!r} is labelled {control_label!r}"
        )
    del kept_input
    path, size_factors, cell_mask = _sorted_input(
        path, perturbation_column=perturbation_column, control_label=control_label, size_factors=size_factors,
        input_labels=input_labels if size_factors is not None or cell_mask is not None else None, fn_name=name,
        verbose=verbose, memory_limit_gb=memory_limit_gb, cell_mask=cell_mask,
    )
    _refuse_overwriting_input([path], output_path)  # the sorted copy, now the input
    del input_labels

    backed = read_backed(path)
    try:
        gene_symbols = np.asarray(ensure_gene_symbol_column(backed, gene_name_column))[kept_genes]
        labels = label_strings(backed.obs[perturbation_column])
        if cell_mask is not None:
            # Cells outside the mask carry a label no candidate or control has.
            labels = np.where(cell_mask, labels.astype(object), _OUTSIDE_MASK)
        kept_labels = labels if cell_mask is None else labels[cell_mask]
        candidates = perturbation_candidates(kept_labels, control_label, perturbations)
        control_mask = labels == control_label
        control_rows = np.flatnonzero(control_mask)
        if control_rows.size == 0:
            raise ValueError("Control group contains no cells")
        observed = set(pd.unique(labels))
        for label in candidates:
            if label not in observed:
                raise ValueError(f"Perturbation '{label}' contains no cells")
        # A cell outside the controls and the tested perturbations is never
        # read, so its stratum or covariate may be missing.
        used = control_mask | pd.Index(labels).isin(candidates)  # a hash lookup: np.isin on strings loops
        if strata is None:
            stratum_codes, stratum_names = np.zeros(labels.size, dtype=np.int64), np.array(["all"])
        else:
            _require_values(backed.obs, strata, used, name)
            # The strata of the cells used, so none is empty; the others' code is never read.
            stratum_codes = np.zeros(labels.size, dtype=np.int64)
            stratum_codes[used], stratum_names = pd.factorize(label_strings(backed.obs[strata])[used])
        factors = [(strata, stratum_names, stratum_codes)]  # each categorical column's levels, coded by cell
        cluster_codes = control_clusters = None
        if cluster is not None:
            values = backed.obs[cluster]
            missing = values.isna().to_numpy()
            n_missing = int((missing & used & ~control_mask).sum())
            if n_missing:
                raise ValueError(f"{name}: obs[{cluster!r}] is missing for {n_missing} tested cells")
            cluster_codes, cluster_names = pd.factorize(label_strings(values))
            cluster_codes = cluster_codes.astype(np.int64)
            # The controls' clusters, -1 for a control without one, when they are theirs: guides, which carry no
            # effect in a control cell. A donor's cells of any perturbation, tested here or not, make the column one
            # that the controls share. A few stray cells do not, nor those without a label.
            kept = ~missing & (labels != UNLABELLED) & (True if cell_mask is None else cell_mask)
            n_clusters = int(cluster_codes.max()) + 1
            ours, others = (
                np.bincount(cluster_codes[kept & cells], minlength=n_clusters) for cells in (control_mask, ~control_mask)
            )
            ours, others = ours / max(ours.sum(), 1), others / max(others.sum(), 1)
            own = ours > others
            if own.any() and np.minimum(ours, others).sum() <= _MAX_SHARED_CLUSTERS:
                position, control_names = np.where(own, np.cumsum(own) - 1, -1), np.asarray(cluster_names)[own]
                control_clusters = np.where(missing[control_rows], -1, position[cluster_codes[control_rows]])
        design_all = None
        if covariates:
            # The controls' design, with the same columns for every cell. A
            # level of a categorical covariate that no control falls in is
            # not estimable: the cells in it carry no baseline, and the level
            # is replaced by one with controls before the one-hot encoding
            # (their rows are never fitted), so the reference level and
            # every column have controls and the design keeps full rank.
            frame, factors = backed.obs[covariates].copy(), []
            unsupported_cell = np.zeros(labels.size, dtype=bool)
            for column in covariates:
                _require_values(frame, column, used, name)
                series = frame[column]
                if series.dtype.kind in {"O", "U"} or isinstance(series.dtype, pd.CategoricalDtype):
                    values = label_strings(series)
                    missing = ~np.isin(values, np.unique(values[control_rows]))
                    if cell_mask is not None:
                        missing &= cell_mask
                        values = np.where(cell_mask, values, values[control_rows[0]])  # no level of their own
                    if missing.any():
                        unsupported_cell |= missing
                        values = values.copy()
                        values[missing] = values[control_rows[0]]
                    frame[column] = values
                    codes, names = pd.factorize(values)
                    factors.append((column, names, codes))
            design_all, columns = build_design_matrix(
                frame, covariate_columns=covariates, perturbation_indicator=np.zeros(labels.size), intercept=True,
            )
            keep_column = np.arange(design_all.shape[1]) != columns.index("perturbation")
            design_all = np.ascontiguousarray(design_all[:, keep_column])
            columns = [c for c, k in zip(columns, keep_column) if k]
            check_full_rank(design_all[control_rows], columns, f"{name}, the controls' design")
            # Each level's mean design row among its controls, for its prior (_design_baseline).
            level_rows = np.zeros((0, design_all.shape[1]))
            for _, names, codes in factors:
                sums = group_indicator(codes[control_rows], len(names)) @ design_all[control_rows]
                n_controls = np.bincount(codes[control_rows], minlength=len(names))
                level_rows = np.vstack([level_rows, sums[n_controls > 0] / n_controls[n_controls > 0, None]])
        # The dispersion comes from the controls' residuals, which a saturated
        # design (a column per control) or strata of single controls leave none of.
        if dispersion is None:
            if design_all is not None and control_rows.size <= design_all.shape[1]:
                saturated = (f"{control_rows.size} control units against {design_all.shape[1]} columns of "
                             f"~ {' + '.join(covariates)}")
            elif design_all is None and np.bincount(stratum_codes[control_rows]).max() < 2:
                saturated = "no stratum with two or more control cells"
            else:
                saturated = None
            if saturated:
                raise ValueError(
                    f"{name}: the controls leave no residual degrees of freedom ({saturated}), so their "
                    "dispersion cannot be estimated; pass dispersion=, or use nb_glm_test, which estimates it "
                    "from every unit."
                )
    finally:
        backed.file.close()
    n_strata = len(stratum_names)
    if size_factors is None:
        size_factors = _global_size_factors(
            path, size_factor_method, chunk_size, labels, control_label, cells=cell_mask, genes=gene_columns,
        )
    size_factors = np.asarray(size_factors, dtype=np.float64)

    budget = Budget(memory_limit_gb, name)
    # One pass over the controls: the baseline, the dispersion, the filters' counts.
    if design_all is None:
        backed = read_backed(path)
        try:
            def control_blocks():
                for start in _releasing(range(0, control_rows.size, 4096)):
                    rows = control_rows[start:start + 4096]
                    block = read_matrix_rows(backed.X, rows)
                    yield np.arange(start, start + rows.size), (
                        block if gene_columns is None else sp.csr_matrix(block)[:, gene_columns])

            strata_sums = "the strata's sums over the controls"
            budget.take((_N_DEPTHS * 4 + (16 if dispersion is None else 0)) * n_strata * n_genes, strata_sums)
            baseline = _offset_baseline(
                control_blocks(), size_factors[control_rows], stratum_codes[control_rows], n_strata, n_genes,
                dispersion=dispersion, shrink=shrink_dispersion,
            )
            budget.release(strata_sums)
        finally:
            backed.file.close()
        has_baseline_cell = baseline.has_controls[stratum_codes]
        no_baseline = f"{int((~baseline.has_controls).sum())} of {n_strata} strata have no control cell"
    else:
        # The controls' counts sparse in memory (as nb_glm_test's covariate
        # path holds them), fitted a block of genes at a time within half of
        # what they and the designs leave: _DENSE_ARRAYS_PER_FIT dense arrays
        # of controls x genes.
        information_bytes = 8 * n_genes * design_all.shape[1] ** 2  # held for the run (_design_baseline)
        if information_bytes > 0.9 * budget.total:
            raise MemoryError(
                f"{name}: the controls' coefficient information, held for the run, would take "
                f"{information_bytes / 1e9:.2f} GB ({n_genes} genes x {design_all.shape[1]}^2 design columns), "
                f"more than the memory budget leaves; raise memory_limit_gb, use fewer design columns, or, with "
                f"one categorical covariate, strata= (it needs none)."
            )
        control_counts = read_rows_csc(path, control_rows)
        if gene_columns is not None:
            control_counts = control_counts[:, gene_columns]
        control_design = design_all[control_rows]
        inputs = "the controls' counts and the designs"
        budget.take(
            sum(a.nbytes for a in (control_counts.data, control_counts.indices, control_counts.indptr))
            + design_all.nbytes + control_design.nbytes, inputs,
        )
        fit_bytes = budget.share(0.5, "the controls' fit, a block of genes at a time")
        block_genes = int(min(n_genes, max(
            _MIN_BLOCK_GENES, fit_bytes / (control_rows.size * 8 * _DENSE_ARRAYS_PER_FIT),
        )))
        _messages.vprint(verbose, name, f"fitting the {control_rows.size} controls on {design_all.shape[1]} columns, "
                                        f"{block_genes} genes at a time")
        # held while the information is formed: it, the controls' counts, the
        # designs, and the fit's per-gene arrays (coefficients, their errors
        # and converged copy, dispersions and the like); the step's waves take
        # what is left, and never less than a twentieth of the budget
        information = "the controls' coefficient information"
        budget.take(information_bytes, information)
        per_gene = "the controls' fit's per-gene arrays"
        budget.take(8 * n_genes * (3 * design_all.shape[1] + 16), per_gene)
        baseline = _design_baseline(
            control_counts, size_factors[control_rows], control_design, level_rows, dispersion=dispersion,
            shrink=shrink_dispersion, min_mu=min_mu, block_genes=block_genes, threads=max(1, _resolve_n_jobs(n_jobs)),
            spare_bytes=budget.share(1.0, "the information's waves", floor=0.05),
        )
        del control_design
        del control_counts
        budget.release(inputs)
        budget.release(per_gene)
        has_baseline_cell = ~unsupported_cell
        no_baseline = "some covariate levels have no control cell"
    drop_read_cache(path)
    orphan_cells = int((~has_baseline_cell & used & ~control_mask).sum())
    if orphan_cells:
        _messages.warn(
            name, f"{no_baseline}; their {orphan_cells} perturbed cells carry no baseline and are left out of the fits.",
        )
    n_control = baseline.n_cells
    expressed = (baseline.nnz >= max(1.0, min_pct_ctrl * n_control)) & (baseline.total >= min_mean_ctrl * n_control)
    sparse_levels = _sparse_levels(
        factors, control_rows, np.flatnonzero(used & ~control_mask & has_baseline_cell), size_factors,
        baseline.total[expressed] / size_factors[control_rows].sum(), baseline.dispersion[expressed],
    )
    if sparse_levels:
        _messages.warn(
            name, f"too few controls in {', '.join(sparse_levels[:3])}"
            f"{f' and {len(sparse_levels) - 3} more levels' if len(sparse_levels) > 3 else ''} to tell most genes' "
            "level there, so a strong batch difference can pass for a perturbation's effect. Leave those cells out "
            "(cell_mask=), or use nb_glm_test with covariates=, whose fit takes the perturbed cells into the batch "
            "effects.",
        )
    pts_rest = (baseline.nnz / max(n_control, 1)).astype(np.float32)

    group_rows = _group_rows(labels, candidates)
    # A fit holds a block of cells dense in about five cells x genes arrays
    # (baseline, mean, weight, their products), and every thread fits at
    # once: the threads' blocks together take a tenth of the budget left
    # beside the covariate baseline's information, held for the run, so
    # they fit beside the baseline; so do the final passes' arrays, a gene
    # block at a time within block_bytes.
    n_threads = max(1, _resolve_n_jobs(n_jobs))
    blocks_bytes = budget.share(0.1, "the fits' blocks of cells, one per thread")
    block_cells = int(max(16, min(65536, blocks_bytes / (n_threads * n_genes * 8 * 5))))
    block_bytes = blocks_bytes / n_threads
    budget.report(verbose)

    n_groups = len(candidates)
    shape = (n_groups, n_genes)
    matrices = _nb_offset_matrices(cluster is not None)
    _messages.print_disk_estimate(verbose, name, warn_if_disk_space_low(
        _result_disk_bytes(*shape, matrices, method="nb_offset", scanpy_format=scanpy_format),
        output_path, context=name,
    ))
    obs = _result_obs(candidates, perturbation_column)
    if cluster is not None:
        obs["n_clusters"] = [
            np.unique(cluster_codes[rows][has_baseline_cell[rows]]).size
            for rows in (group_rows[label] for label in candidates)
        ]
    var = pd.DataFrame({"pts_rest": pts_rest}, index=pd.Index(gene_symbols).astype(str))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The counts as this call opened them, for shrink_lfc(method="full"): written
    # on finishing, as a resumed run may read a sorted copy made again since.
    counts_uns = _counts_path_uns(path, output_path)
    run = _resumable_result(
        output_path, output_path.with_suffix(".progress.json"),
        fingerprint=_checkpoint_fingerprint(fingerprint), resume=resume, obs=obs, var=var,
        uns={
            "lfc_base": lfc_base,
            "method": "nb_offset",
            "control_label": control_label,
            "perturbation_column": perturbation_column,
            "strata": strata if strata is not None else "",
            "covariates": covariates,
            "cluster": cluster if cluster is not None else "",
            "n_strata": int(n_strata),
            "pvalue_correction": corr_method,
            "size_factors": size_factors,
            "size_factor_method": size_factor_method,
            "min_mu": float(min_mu),
            "dispersion_source": "given" if dispersion is not None else "controls",
            "dispersion_prior_var": baseline.prior_var,
            "de_filter": {
                "min_cells_expressed": int(min_cells_expressed),
                "min_pct_ctrl": float(min_pct_ctrl),
                "min_pct_pert": float(min_pct_pert),
                "min_mean_ctrl": float(min_mean_ctrl),
                "min_mean_pert": float(min_mean_pert),
            },
        },
        matrices=matrices,
    )
    out = {key: run.file[key] for key in matrices}
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0
    candidate_to_idx = {label: idx for idx, label in enumerate(candidates)}
    completed: list[str] = list(run.progress.get("completed", []))
    done = set(completed)
    to_run = [label for label in candidates if label not in done]
    if run.resumed:
        _messages.vprint(verbose, name, f"Resuming: {len(completed)}/{n_groups} perturbations already done")
    interval = _get_checkpoint_interval(n_groups, checkpoint_interval)
    # tau^2 from the control cells' clusters, which have no effect to carry unequally, where they tell it; else
    # from the perturbations'.
    control_moments = None
    if control_clusters is not None and design_all is None:
        control_design = _ControlClusters(
            control_clusters, stratum_codes[control_rows], size_factors[control_rows], n_strata)
        if control_design.effective >= _MIN_CONTROL_CLUSTERS:
            # Each pass over the controls keeps the counts of as many clusters as a third of the budget left holds,
            # twice while they are joined; a cluster of more than half of that has a pass of its own, which keeps
            # none. A cluster of one cell has no pair to add.
            backed = read_backed(path)
            control_s, control_strata = size_factors[control_rows], stratum_codes[control_rows]

            def counts_of(chosen: np.ndarray) -> Iterable[tuple[np.ndarray, sp.csr_matrix]]:
                """The positions and counts of the chosen clusters' cells, by blocks of the controls."""
                for start in _releasing(range(0, control_rows.size, 4096)):
                    at = control_clusters[start:start + 4096]
                    keep = np.flatnonzero((at >= 0) & chosen[at])
                    if keep.size:
                        block = _ensure_csr(read_matrix_rows(backed.X, control_rows[start:start + 4096]))[keep]
                        yield start + keep, block if gene_columns is None else block[:, gene_columns]

            def add(c: int, part: np.ndarray) -> None:
                weight = control_design.weight[c]
                moments[c] = weight * part[0].sum()
                sums[:] += part * np.array([weight, weight ** 2, weight ** 2, weight ** 2])[:, None]

            try:
                cells = np.bincount(control_clusters[control_clusters >= 0])
                cell_bytes = 2.0 * (max(np.dtype(backed.X.dtype).itemsize, 4) + 8) * baseline.nnz.sum() / n_control
                pass_bytes = 0.5 * budget.share(0.3, "the control clusters' counts, as many clusters at a time")
                large = cells * cell_bytes > pass_bytes
                small = ~large & (cells > 1)
                passes = np.where(small, np.cumsum(cells * small) * cell_bytes / pass_bytes, -1).astype(np.int64)
                sums, moments = np.zeros((4, n_genes)), np.zeros(cells.size)
                for c in np.flatnonzero(large):
                    blocks = ((y, control_s[at], control_strata[at]) for at, y in counts_of(np.arange(cells.size) == c))
                    add(c, _control_cluster_sums(blocks, baseline, block_cells=block_cells))
                for one_pass in np.unique(passes[small]):
                    rows, blocks = zip(*counts_of(passes == one_pass))
                    rows, counts = np.concatenate(rows), sp.vstack(blocks, format="csr")
                    del blocks
                    order = np.argsort(control_clusters[rows], kind="stable")
                    chosen = np.flatnonzero(passes == one_pass)
                    members = np.split(order, np.cumsum(cells[chosen])[:-1])
                    wave = 4 * n_threads  # the results that wait for an earlier cluster's
                    for start in range(0, chosen.size, wave):
                        parts = Parallel(n_jobs=n_threads, backend="threading")(
                            delayed(_control_cluster_sums)(
                                [(counts[of_one], control_s[rows[of_one]], control_strata[rows[of_one]])],
                                baseline, block_cells=block_cells,
                            ) for of_one in members[start:start + wave]
                        )
                        for c, part in zip(chosen[start:start + wave], parts):
                            add(c, part)
                    del counts
            finally:
                backed.file.close()
            offset, b, offset_of = _control_cluster_expectation(control_design, baseline)
            control_moments = (sums[0] - offset, b, *sums[1:])
            control_table = _control_cluster_table(
                moments - offset_of, b.sum() * control_design.part, control_design.distinct, cells, control_names)
    if control_clusters is not None and control_moments is None:
        reason = (f"the controls' clusters are worth {control_design.effective:.1f} of equal size, fewer than the "
                  f"{_MIN_CONTROL_CLUSTERS} it takes" if design_all is None else "covariates are given")
        _messages.warn(
            name, f"tau^2 is estimated from the perturbations' clusters of obs[{cluster!r}], not the controls': {reason}. "
                  "Clusters that carry unequal parts of an effect, or target different promoters, can make it too large "
                  "and the test conservative; layers['standard_error_model'] holds the standard errors without it.",
        )
    # Each gene's sums over its informative perturbations for tau^2 (see
    # _cluster_variance), saved with every checkpoint so a resumed run has
    # exactly those of the perturbations it lists as done.
    cluster_sums = None
    if cluster is not None and control_moments is None:
        shape = (_TAU2_LEVELS.size, n_genes)
        cluster_sums = {"excess": np.zeros(shape), "b": np.zeros(shape), "n": np.zeros(shape)}
        for key, packed in run.progress.get("cluster_sums", {}).items():
            cluster_sums[key] = _unpack_floats(packed, shape)

    def save_progress() -> None:
        extra = {} if cluster_sums is None else {"cluster_sums": {k: _pack_floats(v) for k, v in cluster_sums.items()}}
        run.save(total=n_groups, completed=completed, failed=failed, **extra)

    def fit(label: str, y: sp.csr_matrix, rows: np.ndarray) -> dict:
        # The cells without a baseline leave before the filters and ``pts``
        # are computed, so both describe the cells that are fitted.
        keep = has_baseline_cell[rows]
        if not keep.any():
            raise ValueError(f"every cell of '{label}' is in a stratum or level without controls")
        if not keep.all():
            y, rows = y[keep], rows[keep]
        n_pert = y.shape[0]
        expr_counts = y.getnnz(axis=0)
        total = np.asarray(y.sum(axis=0)).ravel()
        valid = _nb_glm_testable_genes(
            pert_expr_counts=expr_counts, pert_total=total, n_pert=n_pert,
            control_expr_counts=baseline.nnz, control_total=baseline.total, n_control=n_control,
            min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl, min_pct_pert=min_pct_pert,
            min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert, min_cells_ctrl=min_cells_ctrl,
            min_cells_pert=min_cells_pert, min_total_count=min_total_count,
        )
        s, codes = size_factors[rows], stratum_codes[rows]
        if design_all is None:
            means = {}  # the stratum means of the genes asked for, gathered once per gene set

            def base_of(sl: slice, cols: np.ndarray) -> np.ndarray:
                if means.get("cols") is not cols:
                    means.update(cols=cols, table=baseline.mean.take(cols, axis=1))
                return s[sl, None] * means["table"][codes[sl]]
        else:
            design_rows = design_all[rows]

            def base_of(sl: slice, cols: np.ndarray) -> np.ndarray:
                with np.errstate(over="ignore", invalid="ignore"):
                    eta = np.clip(design_rows[sl] @ baseline.coef[cols].T, ETA_MIN, ETA_MAX)
                return s[sl, None] * np.maximum(np.exp(eta), min_mu)
        variance = _StrataVariance(baseline, codes) if design_all is None else _DesignVariance(baseline, design_rows)
        clusters = None if cluster_codes is None else np.unique(cluster_codes[rows], return_inverse=True)[1]
        result = _fit_offset_group(
            y, base_of, baseline.dispersion, np.flatnonzero(valid), variance, min_mu=min_mu, max_iter=max_iter,
            tol=tol, block_cells=block_cells, block_bytes=block_bytes, clusters=clusters,
        )
        tested = np.isfinite(result["lfc"]) & np.isfinite(result["se"]) & (result["se"] > 0)
        lfc = np.where(tested, result["lfc"], np.nan)
        se = np.where(tested, result["se"], np.nan)
        with np.errstate(invalid="ignore"):
            statistic = lfc / se
        res = {
            "label": label, "n_tested": int(tested.sum()), "lfc": lfc, "se": se, "statistic": statistic,
            "pvalue": np.where(tested, 2.0 * norm.sf(np.abs(statistic)), np.nan),
            "intercept": np.where(tested, result["intercept"], np.nan),
            "converged": tested & result["converged"], "pts": (expr_counts / max(n_pert, 1)).astype(np.float32),
        }
        if clusters is not None:
            for key in ("cluster_excess", "cluster_b", "cluster_w2"):
                res[key] = np.where(tested, result[key], np.nan)
            res["informative"] = tested & result["informative"]
        return res

    def write(res: dict) -> None:
        idx = candidate_to_idx[res["label"]]
        out["X"][idx] = res["lfc"] / lfc_scale
        out["layers/z_score"][idx] = res["statistic"]
        out["layers/pvalue"][idx] = res["pvalue"]
        out["layers/intercept"][idx] = res["intercept"]
        out["layers/standard_error"][idx] = res["se"] / lfc_scale
        out["layers/dispersion"][idx] = baseline.dispersion
        out["layers/dispersion_raw"][idx] = baseline.dispersion_raw
        out["layers/dispersion_trend"][idx] = baseline.dispersion_trend
        out["layers/converged"][idx] = res["converged"]
        out["layers/pts"][idx] = res["pts"]
        if cluster is not None:
            out["layers/standard_error_model"][idx] = res["se"] / lfc_scale
            with np.errstate(divide="ignore"):
                out["layers/clusters_effective"][idx] = 1.0 / res["cluster_w2"]
        if cluster_sums is not None:
            genes = np.flatnonzero(res["informative"])
            at = _tau2_level(res["lfc"][genes], res["se"][genes], res["cluster_w2"][genes]), genes
            cluster_sums["excess"][at] += res["cluster_excess"][genes]
            cluster_sums["b"][at] += res["cluster_b"][genes]
            cluster_sums["n"][at] += 1

    def write_failed(label: str) -> None:
        idx = candidate_to_idx[label]
        for dataset in out.values():
            dataset[idx] = np.nan if dataset.dtype.kind == "f" else 0

    def fit_or_fail(label: str, y: sp.csr_matrix, rows: np.ndarray) -> tuple[str, "dict | Exception"]:
        try:
            return label, fit(label, y, rows)
        except Exception as exc:  # reported per perturbation; the run goes on
            raise_if_interrupt(exc)
            return label, exc

    failed: list[str] = []
    n_tested_list: list[int] = []
    backed = read_backed(path)
    try:
        def tasks():
            # The rows are read here, in the caller's thread, as each task is
            # dispatched (joblib pre-dispatches two per thread), and fitted in
            # the pool: numpy releases the GIL in the fits' array work.
            for label in to_run:
                rows = group_rows[label]
                y = sp.csr_matrix(read_matrix_rows(backed.X, rows), dtype=np.float64)
                if gene_columns is not None:
                    y = y[:, gene_columns]
                y.sum_duplicates()
                y.eliminate_zeros()
                if isinstance(rows, slice):
                    rows = np.arange(rows.start, rows.stop)
                yield delayed(fit_or_fail)(label, y, rows)

        with _create_progress_context(len(to_run), name, verbose) as pbar:
            results = Parallel(n_jobs=n_threads, backend="threading", return_as="generator_unordered")(tasks())
            for label, res in results:
                if isinstance(res, Exception):
                    logger.error(f"Failed perturbation {label}: {res}")
                    failed.append(label)
                    write_failed(label)
                else:
                    write(res)
                    completed.append(label)
                    n_tested_list.append(res["n_tested"])
                    _print_de_perturbation_verbose(verbose, label, res["n_tested"], n_genes)
                pbar.update(1)
                if (len(completed) + len(failed)) % interval == 0:
                    save_progress()
    finally:
        backed.file.close()
    _print_de_summary(verbose, name, len(completed), n_groups, n_tested_list, n_genes)
    if failed:
        _messages.warn(
            name,
            f"{len(failed)} perturbation(s) failed and are NaN in the result (each error is logged): "
            f"{failed[:5]}{'...' if len(failed) > 5 else ''}",
        )
    late_uns = counts_uns
    if cluster is not None:
        if control_moments is None:
            tau2_from, (tau2, pooled, _) = "perturbations", _cluster_variance(**cluster_sums)
        else:
            tau2_from, (tau2, pooled) = "controls", _control_cluster_variance(*control_moments)
        if np.isnan(pooled):
            _messages.warn(
                name, f"no perturbation has fitted cells in two clusters of obs[{cluster!r}], and the controls "
                      f"no {_MIN_CONTROL_CLUSTERS} clusters of their own that tell it, so tau^2 cannot be "
                      "estimated; the standard errors are the model's, sqrt(1/I + V_base).",
            )
        else:
            without = "" if control_moments is None or not control_design.distinct.any() else \
                f" ({control_table['pooled_without'].iloc[0]:.3g} without {control_table.index[0]!r})"
            _messages.vprint(
                verbose, name, f"cluster variance tau^2 (ln scale) from the {tau2_from}' clusters: median "
                               f"{np.median(tau2):.3g} over genes, pooled {pooled:.3g}{without}",
            )
        _apply_cluster_variance(run.file, tau2, lfc_scale=lfc_scale)
        _write_columns(run.file, run.file["var"], {"cluster_variance": tau2}, unit="genes")
        late_uns = {**counts_uns, "cluster_variance_pooled": pooled, "cluster_variance_from": tau2_from}
        if control_moments is not None:
            late_uns["cluster_variance_controls"] = control_table
            if not control_design.distinct.any():
                _messages.warn(
                    name, f"no control cluster of obs[{cluster!r}] can be told from the others: those of a stratum are worth "
                          f"fewer than {_MIN_STRATUM_CLUSTERS} of equal size, as when one holds most of the cells. One with an "
                          "effect would raise tau^2, and uns['cluster_variance_controls'] could not name it.",
                )
    _messages.print_saving(verbose, name, output_path)
    return _finish_result(
        run, output_path, obs=obs, method="nb_offset", corr_method=corr_method, scanpy_format=scanpy_format,
        fingerprint=fingerprint, uns=late_uns,
    )


def _pack_floats(values: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(values, dtype="<f8").tobytes(), 1)).decode("ascii")


def _unpack_floats(packed: str, shape: tuple[int, int]) -> np.ndarray:
    values = np.frombuffer(zlib.decompress(base64.b64decode(packed)), dtype="<f8").astype(np.float64)
    if values.size != shape[0] * shape[1]:
        raise ValueError(f"checkpoint holds {values.size} values where {shape[0]} x {shape[1]} were expected")
    return values.reshape(shape)


def _apply_cluster_variance(handle: h5py.File, tau2: np.ndarray, *, lfc_scale: float) -> None:
    """Rewrite the standard errors, z-scores and p-values of an
    ``nb_offset_test`` result with ``cluster`` from its model standard errors
    (``standard_error_model``, ``sqrt(1/I + V_base)``) and ``clusters_effective``: ``se^2 = se_model^2
    + tau^2 / clusters_effective``, on the natural-log scale. Reads only those
    layers and ``X``, so it can run again after an interruption."""
    se_model, effective = handle["layers/standard_error_model"], handle["layers/clusters_effective"]
    for sl in _row_blocks(*se_model.shape, _chunk_rows(se_model)):
        with np.errstate(divide="ignore", invalid="ignore"):
            se_ln = np.sqrt((se_model[sl] * lfc_scale) ** 2 + tau2[None, :] / effective[sl].astype(np.float64))
            z = handle["X"][sl] * lfc_scale / se_ln
        handle["layers/standard_error"][sl] = se_ln / lfc_scale
        handle["layers/z_score"][sl] = z
        handle["layers/pvalue"][sl] = np.where(np.isfinite(z), 2.0 * norm.sf(np.abs(z)), np.nan)


def _estimate_shape_for_nb_offset_test(
    path: Path,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
    cell_mask: "ArrayLike | Sequence[str] | None" = None,
    gene_mask: "ArrayLike | Sequence[str] | None" = None,
    cluster: str | None = None,
    scanpy_format: bool = False,
    **_ignored,
) -> dict[str, float]:
    """``estimate_disk_usage``'s resolver: the obs-only preamble the call runs
    before allocating, then the same counts as its own disk warning, so the
    two never disagree."""
    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column, groupby=groupby, control_label=control_label,
        reference=reference, fn_name="estimate_disk_usage",
    )
    cell_mask = _resolve_axis_mask(cell_mask, path, "obs", name="cell_mask")
    gene_mask = _resolve_axis_mask(gene_mask, path, "var", name="gene_mask")
    backed = read_backed(path)
    try:
        labels = label_strings(backed.obs[perturbation_column])
        n_genes = backed.n_vars if gene_mask is None else int(gene_mask.sum())
    finally:
        backed.file.close()
    kept_labels = labels if cell_mask is None else labels[cell_mask]
    control_label = resolve_control_label(list(kept_labels), control_label)
    return {"output": _result_disk_bytes(
        len(perturbation_candidates(kept_labels, control_label, perturbations)), n_genes,
        _nb_offset_matrices(cluster is not None), method="nb_offset", scanpy_format=scanpy_format,
    )}
