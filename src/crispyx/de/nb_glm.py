"""The negative binomial GLM test (DESeq2's model) of each perturbation, and the size factors,
gene filters and sorted input it shares with ``nb_offset_test``."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Iterable, Literal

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
    _worker_base_mb,
    drop_file_cache,
    warn_if_disk_space_low,
)
from .._core.checkpoint import _create_progress_context, _get_checkpoint_interval, raise_if_interrupt, read_stamp
from .._core.grouping import (
    contiguous_ranges,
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
)
from ..io.h5 import get_matrix_storage_format
from ..io.stream import _validate_counts_chunk, read_matrix_rows, read_rows_csc
from ..io.subset import needs_sorting_for_nbglm, perturbation_sort_order, sort_by_perturbation
from .driver import (
    _checkpoint_fingerprint,
    _finish_result,
    _group_row_indices,
    _print_de_perturbation_verbose,
    _print_de_summary,
    _result_disk_bytes,
    _result_obs,
    _resumable_result,
    _start,
)
from .glm import (
    _estimate_apeglm_prior_scale,
    build_design_matrix,
    check_full_rank,
    dense_columns,
    fit_glm_deseq2,
    fit_two_group_deseq2,
    shrink_lfc_apeglm,
    summarize_controls,
)
from .result import RankGenesGroupsResult, _counts_entries
from .size_factors import (
    _control_geomeans_size_factors,
    _control_reference_size_factors,
    _library_size_factors,
    _validate_size_factors,
)
from .statistics import _low_expr_in_both_mask, _nonestimable_glm_mask

logger = logging.getLogger(__name__)


_SIZE_FACTOR_METHODS = ("libsize", "geomeans", "deseq2")


def _global_size_factors(
    path: Path, method: str, chunk_size: int, labels: np.ndarray, control_label: str,
    *, cells: np.ndarray | None = None, genes: np.ndarray | None = None,
) -> np.ndarray:
    """Every cell's size factor by ``method`` (see ``nb_glm_test``), at geometric mean 1;
    with ``cells`` and ``genes``, as if the file held only those (NaN for the other cells)."""
    masks = dict(chunk_size=chunk_size, cells=cells, genes=genes)
    if method == "libsize":
        return _library_size_factors(path, **masks)
    if method == "geomeans":
        return _control_geomeans_size_factors(path, labels, control_label, **masks)
    if method == "deseq2":
        return _control_reference_size_factors(path, labels, control_label, **masks)
    raise ValueError(f"size_factor_method must be 'libsize', 'geomeans' or 'deseq2', not {method!r}")


def _nb_glm_testable_genes(
    *,
    pert_expr_counts: np.ndarray,
    pert_total: np.ndarray,
    n_pert: int,
    control_expr_counts: np.ndarray,
    control_total: np.ndarray,
    n_control: int,
    min_cells_expressed: int,
    min_pct_ctrl: float,
    min_pct_pert: float,
    min_mean_ctrl: float,
    min_mean_pert: float,
    min_cells_ctrl: int,
    min_cells_pert: int,
    min_total_count: float,
) -> np.ndarray:
    """The genes ``nb_glm_test`` tests for one perturbation against the
    controls, after its expression filters. A pair with no counts in one arm
    has no finite effect to estimate (see _nonestimable_glm_mask): it is
    excluded rather than fitted, so it is reported as untested instead of
    carrying a bound-determined effect and an artefactual p-value into the
    FDR correction."""
    valid = (control_expr_counts + pert_expr_counts) >= min_cells_expressed
    valid &= ~_low_expr_in_both_mask(
        pert_expr_counts=pert_expr_counts,
        control_expr_counts=control_expr_counts,
        pert_mean=pert_total / max(n_pert, 1),
        control_mean=control_total / max(n_control, 1),
        n_pert_cells=n_pert,
        n_control_cells=n_control,
        min_pct_ctrl=min_pct_ctrl,
        min_pct_pert=min_pct_pert,
        min_mean_ctrl=min_mean_ctrl,
        min_mean_pert=min_mean_pert,
    )
    valid &= ~_nonestimable_glm_mask(
        pert_expr_counts=pert_expr_counts,
        control_expr_counts=control_expr_counts,
        min_cells_ctrl=min_cells_ctrl,
        min_cells_pert=min_cells_pert,
    )
    valid &= (control_total + pert_total) >= min_total_count
    return valid


def _require_values(obs: pd.DataFrame, column: str, used: np.ndarray, name: str) -> None:
    """Raise when a cell the test uses (a control, or a tested perturbation's)
    has no value in ``obs[column]``: it would fall in no stratum or level."""
    n_missing = int((obs[column].isna().to_numpy() & used).sum())
    if n_missing:
        raise ValueError(f"{name}: obs[{column!r}] is missing for {n_missing} cells used as controls or tested")


def _group_rows(labels: np.ndarray, groups: Iterable[str]) -> "dict[str, slice | np.ndarray]":
    """Each of ``groups``' rows: a ``slice`` when its cells are one
    contiguous run (every group of a file sorted by perturbation; one read
    of the matrix's data and indices, and small to send to a worker), else
    their ascending indices."""
    groups = list(groups)
    ranges = contiguous_ranges(labels)
    scattered = [label for label in groups if label not in ranges]
    indices = _group_row_indices(labels, scattered) if scattered else {}
    return {label: ranges[label] if label in ranges else indices[label] for label in groups}


#: Dense ``cells x genes`` arrays a fit with covariates holds at once for a
#: gene block (counts, means, weights and work arrays; measured at 3-8 times
#: the block on synthetic designs), and the smallest block worth a worker.
_DENSE_ARRAYS_PER_FIT = 8
_MIN_BLOCK_GENES = 64


def _format_duration(seconds: float) -> str:
    """``12 s``, ``3.5 min`` or ``2.1 h``."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _nb_glm_matrices(shrunk: bool) -> dict[str, "np.typing.DTypeLike"]:
    """An NB-GLM result's matrices, by key. ``X`` holds the LFC (shrunk or
    not), in ``lfc_base``; a shrunk result keeps the MLE's LFC and SE, which
    ``shrink_lfc`` starts from. What a later step computes from stays
    float64 (``shrink_lfc`` reads the LFCs, SEs, intercept and dispersion);
    what is only read is float32."""
    return {
        "X": np.float64,
        "layers/z_score": np.float32,
        "layers/pvalue": np.float64,
        "layers/pvalue_adj": np.float64,
        **({"layers/logfoldchange_raw": np.float64, "layers/standard_error_raw": np.float64} if shrunk else {}),
        "layers/intercept": np.float64,  # the MLE intercept (ln scale), for shrink_lfc
        "layers/standard_error": np.float64,
        "layers/dispersion": np.float64,
        "layers/dispersion_raw": np.float32,
        "layers/dispersion_trend": np.float32,
        "layers/converged": np.bool_,
        "layers/pts": np.float32,
    }


def _counts_path_uns(path: Path, output_path: Path) -> dict[str, str | int]:
    """The ``uns`` entries of the result at ``output_path`` that name the
    counts :func:`~crispyx.tl.shrink_lfc`'s ``method="full"`` refits on,
    ``path`` (:func:`~crispyx.de.result._counts_entries`); none for a scratch
    copy, which is gone once the call returns (an in-memory AnnData's, which
    :func:`~crispyx.io.backed.accepts_in_memory` writes)."""
    if _messages.in_scratch(path):
        return {}
    return _counts_entries(path, output_path)


def _storage_format_warning_csc(path: Path, fn_name: str) -> str:
    """The on-disk format of ``path``'s matrix, with a warning when it is
    CSC: the cell-level tests read rows (size factors, the controls, each
    perturbation's cells), and a row slice of a CSC file reads the whole
    matrix."""
    storage_format = get_matrix_storage_format(path)
    if storage_format == "csc":
        _messages.emit(
            f"The input file '{path.name}' stores its matrix in CSC format. "
            f"{fn_name} reads rows (size factors, the controls, each "
            "perturbation's cells), which re-reads a CSC matrix in full every "
            "time. Convert it to CSR (cx.pp.convert_to_csr) for much better performance.",
            UserWarning,
        )
    return storage_format


def _sorted_input(
    path: Path,
    *,
    perturbation_column: str,
    control_label: str,
    size_factors: "np.ndarray | None",
    input_labels: "np.ndarray | None",
    fn_name: str,
    verbose: int | bool,
    memory_limit_gb: float | None,
    cell_mask: "np.ndarray | None" = None,
) -> "tuple[Path, np.ndarray | None, np.ndarray | None]":
    """``path``, or a perturbation-sorted copy of it when the file is large
    and its cells scattered (:func:`needs_sorting_for_nbglm`), with the
    given size factors and cell mask reordered to follow their cells:
    ``input_labels`` are the labels in the input's row order, needed only
    with them."""
    if not needs_sorting_for_nbglm(path, perturbation_column=perturbation_column):
        return path, size_factors, cell_mask
    # The copy's name is crispyx's choice, not the caller's: anything there
    # without crispyx's mark of a sorted copy, a dangling link included, is
    # the user's, and is not replaced.
    sorted_path = path.parent / f"{path.stem}_sorted.h5ad"
    if os.path.lexists(sorted_path) and (read_stamp(sorted_path) or {}).get("kind") != "sorted":
        raise FileExistsError(
            f"{fn_name}: {path.name} is first copied, sorted by perturbation, to {sorted_path}, but that path holds "
            "something without a crispyx sorted-copy stamp (uns['crispyx']), or that cannot be read; move or "
            "rename it and run again"
        )
    _messages.vprint(
        verbose, fn_name,
        f"the cells of each perturbation are scattered through {path.name}, which makes reading "
        "them slow; using a perturbation-sorted copy instead (written once, reused by later runs; "
        "pass it as the input to skip this check)",
    )
    # sort_by_perturbation reuses an existing sorted copy only when it was
    # made from this exact source.
    path = sort_by_perturbation(
        path, perturbation_column=perturbation_column, control_label=control_label,
        output_path=sorted_path, memory_limit_gb=memory_limit_gb, verbose=verbose,
    )
    if size_factors is not None or cell_mask is not None:
        order = perturbation_sort_order(input_labels, control_label)
        size_factors = None if size_factors is None else size_factors[order]
        cell_mask = None if cell_mask is None else cell_mask[order]
    return path, size_factors, cell_mask


@accepts_in_memory
def nb_glm_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    # ---- Data parameters ----
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    covariates: Iterable[str] | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    # ---- Size factor parameters ----
    size_factors: ArrayLike | None = None,
    size_factor_method: Literal["libsize", "geomeans", "deseq2"] = "libsize",
    # ---- Dispersion parameters ----
    dispersion: float | None = None,
    shrink_dispersion: bool = True,
    targets_per_fit: int = 1,
    # ---- Optimization parameters ----
    max_iter: int = 100,
    tol: float = 1e-8,
    min_mu: float | None = None,
    poisson_init_iter: int = 5,
    chunk_size: int = 2048,
    # ---- Filtering parameters ----
    min_cells_expressed: int = 0,
    min_pct_ctrl: float = 0.01,
    min_pct_pert: float = 0.002,
    min_cells_ctrl: int = 1,
    min_cells_pert: int = 1,
    min_mean_ctrl: float = 0.05,
    min_mean_pert: float = 0.005,
    min_total_count: float = 1.0,
    # ---- Output parameters ----
    lfc_shrinkage_type: Literal["apeglm", "none"] = "none",
    lfc_base: Literal["log2", "ln"] = "log2",
    corr_method: Literal["benjamini-hochberg", "bonferroni"] = "benjamini-hochberg",
    data_name: str | None = None,
    output_path: str | Path | None = None,
    scanpy_format: bool = False,
    verbose: int | bool = True,
    profiling: bool = False,
    # ---- Resume/Memory parameters ----
    resume: bool = True,
    checkpoint_interval: int | None = None,
    memory_limit_gb: float | None = None,
    n_jobs: int | None = None,
    force: bool = False,
) -> RankGenesGroupsResult:
    """Perform negative binomial GLM differential expression test.
    
    Returns a RankGenesGroupsResult containing differential expression statistics.
    Uses a negative binomial GLM framework that can incorporate covariates. 
    Results are stored in an h5ad file with layers containing the statistics.
    
    The RankGenesGroupsResult implements the Mapping interface, so it can be used 
    like a dict: `result[perturbation_label]` returns a DifferentialExpressionResult
    for that perturbation.
    
    Parameters
    ----------
    data
        Path to an h5ad file, or a crispyx AnnData / backed anndata.AnnData containing
        raw count data.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required, and the result names no file of counts, so
        :func:`~crispyx.tl.shrink_lfc` shrinks it with ``method="stats"`` only.
    perturbation_column
        Column in `adata.obs` indicating perturbation labels.
    groupby
        Alias for ``perturbation_column`` (Scanpy-compatible).
        Mutually exclusive with ``perturbation_column``.
    control_label
        Label for the control/reference group. If None, infers from common patterns.
    reference
        Alias for ``control_label`` (Scanpy-compatible).
        Mutually exclusive with ``control_label``.
    covariates
        Additional columns in `adata.obs` to include as covariates in the GLM.
        String or categorical columns are one-hot encoded (first level
        dropped); numeric columns enter as one continuous column, so give a
        batch as strings or a categorical, not as integer codes. A design in
        which a covariate is confounded with the perturbation (a batch with
        no control samples) raises ``ValueError``. The call raises
        ``ValueError`` when a control or a tested perturbation's cell has no
        value; the other cells are not fitted and may lack one.
    gene_name_column
        Column in `adata.var` with gene symbols. If None, uses `adata.var_names`.
    perturbations
        Specific perturbations to test. If None, tests all non-control groups.
    size_factors
        Per-cell size factors to use as given (rescaled to geometric mean 1),
        e.g. scran's or an external run's, in the input's row order. If None, ``size_factor_method``
        computes them, once for all cells; how the methods differ, and how
        they behaved on single-cell screens, is in the user guide
        (:ref:`size-factors`).
    size_factor_method
        How size factors are computed when ``size_factors`` is None.

        - ``"libsize"`` (default): each cell's total count. Tracks sequencing
          depth exactly; assumes a perturbation does not change a cell's
          total captured RNA.
        - ``"geomeans"``: causarray's median of ratios
          (``comp_size_factor(method="geomeans")``) against the controls: a
          cell's median ratio to the controls' geometric means of their
          non-zero counts, over the genes with a control mean of at least 2.
          Robust to a minority of strongly changed genes.
        - ``"deseq2"``: DESeq2's median of ratios against the controls'
          geometric means, on the genes counted in every control cell (the
          reference ``estimateSizeFactors(geoMeans=...)`` accepts, taken from
          the controls; DESeq2's default takes it from all samples). A
          perturbed cell uses the reference genes counted in every cell of its
          perturbation. Meant for pseudo-bulk and bulk counts; with fewer than
          five genes counted in every control (most single-cell data) it falls
          back to ``"geomeans"``.

        The reference, where there is one, is the controls, so a control's
        factor does not depend on the perturbations in the file or the one
        compared.
    dispersion
        Fixed NB dispersion used for every gene and comparison. If None (the
        default), each comparison estimates its own as DESeq2 does on the
        control and perturbed cells: gene-wise Cox-Reid dispersions, a
        mean-dispersion trend, and maximum a posteriori dispersions under a
        log-normal prior around it. Without covariates the controls enter
        through a one-pass summary, so a comparison costs its own cells.
    shrink_dispersion
        If True (default), test at the MAP dispersions (genes far above the
        trend keep their gene-wise one, as in DESeq2); if False, at the
        gene-wise ones.
    targets_per_fit
        Perturbations fitted together in one model with the controls (1, the
        default: each perturbation on its own, as DESeq2 run per comparison).
        With ``k > 1`` the perturbations are taken ``k`` at a time, in the
        order of ``perturbations`` (else as they appear in the file), and
        fitted together with every control on the design ``~ covariates +
        perturbation``, one indicator column per perturbation: the
        dispersions are estimated once for the ``k`` of them, mostly from the
        controls, and each perturbation is tested on its own column against
        the controls. This is how a pseudo-bulk analysis that fits many
        perturbations as levels of one factor runs (Zhu *et al.* 2026
        fitted 50 at a time), and it costs about ``1/k`` of the dispersion
        estimation. Always fitted on the cells (as with covariates); not with
        ``lfc_shrinkage_type="apeglm"`` (use :func:`~crispyx.tl.shrink_lfc` afterwards).
    max_iter, tol
        IRLS iterations and convergence tolerance for designs with covariates
        (PyDESeq2: 250 and 1e-8). Without covariates the two-group fit
        converges to 1e-10 in at most 250 steps.
    min_mu
        Floor on fitted means (DESeq2's ``minmu``): means are held at
        ``max(min_mu, mean)`` where DESeq2 holds them, that is while
        fitting, in the means the gene-wise dispersions are fitted at and in
        the weights behind the standard error. DESeq2 uses 0.5 for bulk
        counts and recommends 1e-6 for single cells, where many genes have
        means below one count and a floor of 0.5 binds unevenly between the
        groups compared: tests are miscalibrated (too few false positives
        under weak perturbations, about twice the nominal rate when the
        groups differ in depth), and low-count genes are biased (see
        :ref:`mean-floor`). None (the
        default) chooses from the input: 1e-6 when at least half of a sample
        of the counts are zero (single cells), 0.5 otherwise (pseudo-bulk,
        bulk). The value used is in ``uns["min_mu"]``.
    poisson_init_iter
        Initial Poisson iterations before switching to negative binomial.
    chunk_size
        Number of cells read per block when computing size factors (default
        2048). Smaller values stream more, reducing peak memory at the cost
        of additional I/O.
    min_cells_expressed
        Minimum total cells (control + perturbation) expressing a gene for
        testing. Genes below this threshold are untested: ``NaN`` in
        ``score`` / ``pvalue`` / ``logfoldchanges`` and the effect size, with
        ``pts`` / ``pts_rest`` still populated.
    min_total_count
        Minimum total count across all cells for a gene to be tested.
    min_pct_ctrl
        Minimum fraction of expressing cells for the *control* side. A gene is
        excluded only when *both* sides are jointly low. Default ``0.01``.
    min_pct_pert
        Minimum fraction of expressing cells for the *perturbed* side.
        Default ``0.002``. Combined with ``min_mean_pert`` this forms a dual
        condition that is more robust to doublet / ambient-RNA artefacts.
    min_mean_ctrl
        Minimum mean (size-factor-normalised) expression for the *control* side.
        Default ``0.05``. Excluded genes appear as NaN in ``pvalue`` /
        ``effect`` / ``logfc`` / ``se``; ``pts`` and ``mean`` remain populated.
    min_mean_pert
        Minimum mean expression for the *perturbed* side. Default ``0.005``.
    min_cells_ctrl, min_cells_pert
        Minimum number of expressing cells required in the control and
        perturbed arms for a (gene, perturbation) pair to be tested. Both
        default to ``1``: a pair with no counts at all in one arm has no
        finite effect to estimate, so it is reported as untested (``NaN``
        effect, statistic and p-value) and excluded from the multiple-testing
        correction rather than given a bound-determined estimate. See
        ``crispyx.de.statistics._nonestimable_glm_mask`` for why, and for
        why the two sides are set separately (CRISPRi and CRISPRa want
        opposite asymmetries). Set either to ``0`` to disable that side.

        The observation itself is not lost: ``pts`` and ``pts_rest`` are
        populated for every gene, so a pair expressed in 0% of perturbed and
        95% of control cells is plainly visible there. ``lfc_shrinkage_type``
        does not change this: an excluded pair is dropped before any fit, so
        it stays ``NaN`` under ``"apeglm"`` as well. With either set to
        ``0`` such a pair is fitted, and its fold change is the fitted-mean
        bound (about -7 to -16 on cells, with a standard error of 100 or more, or
        the upper bound when the controls have no count), not an estimate.
        ``pts`` and ``pts_rest`` mark it, with no extra layer:
        ``np.isfinite(X) & (pts > 0) & (pts_rest > 0)`` is the estimable
        pairs.
    lfc_shrinkage_type
        Type of log-fold change shrinkage to apply.

        - ``"none"``: No shrinkage (default).
        - ``"apeglm"``: Adaptive shrinkage using Cauchy prior (PyDESeq2-compatible).
          Preserves large effects while shrinking small/uncertain effects toward
          zero. Also updates standard errors to reflect posterior uncertainty.
    lfc_base
        Log base for fold change output.

        - ``"log2"`` (default): Output log2 fold change, matching PyDESeq2/edgeR.
        - ``"ln"``: Output natural log fold change (raw GLM coefficients).

        Standard error is also converted to match the selected log base.
        Wald statistics remain unchanged since both LFC and SE are scaled equally.
    corr_method
        Method for p-value correction: ``"benjamini-hochberg"`` or ``"bonferroni"``.
    data_name
        Custom name for output file. If None, uses "nb_glm" suffix.
    output_path
        Exact path for the output h5ad file. When provided, ``data_name``
        is ignored.
    scanpy_format
        If True, write Scanpy-compatible ``uns['rank_genes_groups']`` structure
        in addition to the layer-based storage. Adds ~2-6 seconds of I/O overhead
        for large datasets. Default False for performance.
    verbose
        If True, show a progress bar for perturbation fitting and log per-perturbation
        completion at DEBUG level. Requires tqdm to be installed for progress bar.
    profiling
        If True, enable timing and memory profiling. When enabled, stores
        profiling data in ``adata.uns["profiling"]`` with fields
        ``fit_seconds``, ``fit_peak_memory_mb``, and ``profiling_enabled``.
        When False (default), ``adata.uns["profiling"]`` is set to ``"NA"`` to
        avoid profiling overhead in production.
    resume
        If True (default), continue an interrupted run from its last
        checkpoint, skipping the perturbations it had finished. Only a
        checkpoint from this crispyx version and a call with the same input
        and result-affecting parameters is used (``n_jobs`` and
        ``memory_limit_gb`` may differ); any other is discarded with a
        warning. Partial results live in a hidden ``.<output name>.resume``
        directory until the output is written. False, or ``force=True``,
        starts over.
    checkpoint_interval
        Number of perturbations to process between checkpoint saves. If None,
        auto-determined based on dataset size (1 for <100 perturbations, 10 for
        <1000, 50 for larger).
    memory_limit_gb
        Memory limit in GB; the effective limit is
        min(available memory, memory_limit_gb). Default None (system memory).
        With covariates, apeGLM shrinkage or ``targets_per_fit > 1`` it sizes
        the parallel workers and the gene blocks each fit holds dense; the
        control cells are held sparse.
    n_jobs
        Number of cores. Without covariates the comparisons run in turn, each
        parallel over genes; with covariates, in parallel worker processes.
        If None or -1, uses all available cores; 1 runs sequentially.
    force
        If True, rerun the analysis even when the output h5ad file already
        exists. If False (default), an existing result is loaded instead of
        rerun when it was computed from the same input file (path, size,
        modification time) with the same result-shaping arguments, as
        recorded in its ``uns["crispyx"]``; otherwise it is recomputed.
    
    Returns
    -------
    RankGenesGroupsResult
        Differential expression results. Access results via dict-like interface:
        `result[label].logfoldchanges`, `result[label].pvalue`, etc. The h5ad
        file path is available at `result.result_path`.

        The h5ad file holds one row per perturbation. ``X`` is the fold
        change in ``lfc_base`` (shrunk under ``lfc_shrinkage_type="apeglm"``).
        Layers: ``z_score``, ``pvalue``, ``pvalue_adj``, ``standard_error``
        (in ``lfc_base``), ``intercept`` (ln scale), ``pts``, ``converged``
        (bool), and the dispersions each comparison tested at
        (``dispersion``), its gene-wise estimates (``dispersion_raw``) and
        trend (``dispersion_trend``). When ``X`` is shrunk,
        ``logfoldchange_raw`` and ``standard_error_raw`` keep the MLE's fold
        change and standard error, from which :func:`~crispyx.tl.shrink_lfc`
        can shrink again, and ``standard_error`` is the posterior's: NaN
        where its Hessian at the mode is not positive definite (``z_score``
        and the p-values are the MLE's either way). The p-values and the values a later step computes
        from are float64; ``z_score``, ``dispersion_raw``,
        ``dispersion_trend`` and ``pts`` are float32.
        ``var["pts_rest"]`` is the controls' fraction of expressing cells.
        ``obs["n_genes_tested"]`` counts the genes each perturbation was
        tested on, after the filters.

    Notes
    -----
    To reproduce PyDESeq2 (or DESeq2) run on one perturbation and the
    controls with ``~ condition`` (or ``~ covariates + condition``): give
    both the same size factors (``size_factors=`` here,
    ``dds.obs["size_factors"]`` / ``sizeFactors(dds)`` there; DESeq2's own
    are recomputed on each comparison's cells), the same mean floor
    (``min_mu``; PyDESeq2's default is 0.5), and set the expression filters
    to 0 (``min_pct_ctrl``, ``min_pct_pert``, ``min_mean_ctrl``,
    ``min_mean_pert``, ``min_cells_ctrl``, ``min_cells_pert``,
    ``min_total_count``) so the same genes are tested. Compare p-values
    rather than ``pvalue_adj``: crispyx applies Benjamini-Hochberg per
    perturbation without DESeq2's independent filtering, and it does not
    replace Cook's distance outliers (``refit_cooks=False``,
    ``cooks_filter=False`` there). Gene-wise dispersions can differ on
    sparse genes, most often in pseudo-bulk: where the likelihood has a
    second mode at the lower bound (1e-8), DESeq2's local search can stay
    there, while crispyx reports the higher-likelihood dispersion. The
    trends then differ, but the tests hardly do (Tian CRISPRa pseudo-bulk:
    median z difference 0.001-0.015; hits within a few genes, e.g. crispyx
    found 13 for SPAST, PyDESeq2 16).

    Examples
    --------
    >>> import crispyx as cx
    >>> result = cx.nb_glm_test("screen.h5ad", perturbation_column="perturbation", output_path="nb_glm.h5ad")
    >>> aars = result["AARS"]  # on the raw counts; fold changes are log2
    >>> aars.genes[aars.pvalue_adj < 0.05]
    """
    # A one-shot iterable would be fingerprinted by its repr and then used up.
    if perturbations is not None:
        perturbations = [str(p) for p in perturbations]
    covariates = list(covariates or [])
    call_args = dict(locals())  # for the resume fingerprint, before any other local
    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column,
        groupby=groupby,
        control_label=control_label,
        reference=reference,
        fn_name="nb_glm_test",
    )

    # Validate min_mu parameter
    if min_mu is not None and min_mu < 0:
        raise ValueError(f"min_mu must be >= 0, got {min_mu}")
    if size_factors is None and size_factor_method not in _SIZE_FACTOR_METHODS:
        # Checked before the file is read or sorted, which can take long.
        raise ValueError(f"size_factor_method must be 'libsize', 'geomeans' or 'deseq2', not {size_factor_method!r}")
    if lfc_shrinkage_type not in ("apeglm", "none"):
        raise ValueError(f"lfc_shrinkage_type must be 'apeglm' or 'none', got {lfc_shrinkage_type!r}")
    if lfc_base not in ("log2", "ln"):
        raise ValueError(f"lfc_base must be 'log2' or 'ln', got {lfc_base!r}")
    if int(targets_per_fit) != targets_per_fit or targets_per_fit < 1:
        raise ValueError(f"targets_per_fit must be a positive integer, got {targets_per_fit!r}")
    targets_per_fit = int(targets_per_fit)
    if targets_per_fit > 1 and lfc_shrinkage_type == "apeglm":
        raise ValueError(
            "lfc_shrinkage_type='apeglm' fits one perturbation at a time; with targets_per_fit > 1 "
            "shrink afterwards with shrink_lfc."
        )

    # Initialize profiler if enabled (timing + memory sampling)
    profiler = None
    if profiling:
        from ..profiling import Profiler
        profiler = Profiler(timing=True, memory=True, memory_method="rss", sampling=True)
        profiler.start("total")
        profiler.start("fit")  # Start fit timing (excludes shrinkage which is separate)

    # Named and identified by the caller's file: a sorted copy made below is
    # an implementation detail of this run.
    path, output_path, fingerprint, reused = _start(
        data, call_args, method="nb_glm", data_name=data_name, output_path=output_path,
        perturbation_column=perturbation_column, control_label=control_label, force=force, verbose=verbose,
    )
    if reused is not None:
        return reused
    resume = resume and not force

    _storage_fmt = _storage_format_warning_csc(path, "nb_glm_test")

    # A negative binomial fit to normalised or log-transformed values runs and
    # returns plausible-looking nonsense, so refuse it up front. Such data is
    # non-integer throughout; a slice along the fast axis is enough to tell.
    backed = read_backed(path)
    try:
        sample = backed.X[:, :256] if _storage_fmt == "csc" else backed.X[:1024]
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        input_labels = label_strings(backed.obs[perturbation_column])  # as sort_by_perturbation orders them
        if size_factors is not None:
            size_factors = _validate_size_factors(size_factors, backed.n_obs)
    finally:
        backed.file.close()
    _validate_counts_chunk(sample, context="nb_glm_test")
    if min_mu is None:
        min_mu = _default_min_mu(sample, verbose=verbose, name="nb_glm_test")
    del sample  # 1024 cells' (or 256 genes') counts, unbudgeted

    # Found once and checked before a sorted copy, shared with other calls, is ordered by it.
    control_label = resolve_control_label(input_labels, control_label)
    if not (input_labels == control_label).any():
        raise ValueError(
            f"Control group contains no cells: no cell in obs column {perturbation_column!r} "
            f"is labelled {control_label!r}"
        )
    path, size_factors, _ = _sorted_input(
        path, perturbation_column=perturbation_column, control_label=control_label, size_factors=size_factors,
        input_labels=input_labels if size_factors is not None else None, fn_name="nb_glm_test", verbose=verbose,
        memory_limit_gb=memory_limit_gb,
    )
    _refuse_overwriting_input([path], output_path)  # the sorted copy, now the input
    del input_labels

    backed = read_backed(path)
    try:
        gene_symbols = ensure_gene_symbol_column(backed, gene_name_column)
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        obs_df = backed.obs[[perturbation_column] + covariates].copy()
        labels = label_strings(obs_df[perturbation_column])
        n_genes = backed.n_vars
        candidates = perturbation_candidates(labels, control_label, perturbations)
        control_mask = labels == control_label
        control_n = int(control_mask.sum())
        if control_n == 0:
            raise ValueError("Control group contains no cells")
        # One pass over the labels, not one per perturbation (18k groups x
        # 3.4M cells of string compares on Huang-HCT116).
        observed = set(pd.unique(labels))
        for label in candidates:
            if label not in observed:
                raise ValueError(f"Perturbation '{label}' contains no cells")
        if covariates:
            # A cell without a covariate value would sit in the reference
            # level (a categorical) or put NaN in the design (a numeric). A
            # cell outside the controls and the tested perturbations is never
            # fitted, so it may lack one.
            used = control_mask | pd.Index(labels).isin(candidates)  # a hash lookup: np.isin on strings loops
            for column in covariates:
                _require_values(obs_df, column, used, "nb_glm_test")
    finally:
        backed.file.close()

    n_cells_total = obs_df.shape[0]
    if size_factors is None:
        size_factors = _global_size_factors(path, size_factor_method, chunk_size, labels, control_label)

    # -------------------------------------------------------------------------
    # Perturbations with covariates (or apeGLM shrinkage), fitted on their cells
    # -------------------------------------------------------------------------
    def _fit_perturbation_worker(*, threads: int, **kwargs) -> list[dict]:
        """:func:`_fit_on_cells` with numba's kernels limited to ``threads``,
        this worker's share of the cores (each kernel would otherwise start
        one thread per core in every worker process); the caller's thread
        count is restored, since a sequential run fits in the caller's process."""
        import numba

        previous = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            return _fit_on_cells(**kwargs)
        finally:
            numba.set_num_threads(previous)

    def _fit_on_cells(
        labels_in_fit: list[str],
        group_idxs: list[int],
        path: str | Path,
        rows_in_fit: list,
        control_mask: np.ndarray,
        control_matrix: sp.csc_matrix,
        control_expr_counts: np.ndarray,
        control_total: np.ndarray,
        control_n: int,
        obs_df: pd.DataFrame,
        covariates: list[str],
        size_factors: np.ndarray,
        n_genes: int,
        min_cells_expressed: int,
        min_pct_ctrl: float,
        min_pct_pert: float,
        min_mean_ctrl: float,
        min_mean_pert: float,
        min_cells_ctrl: int,
        min_cells_pert: int,
        min_total_count: float,
        max_iter: int,
        tol: float,
        min_mu: float,
        poisson_init_iter: int,
        dispersion: float | None,
        shrink_dispersion: bool,
        lfc_shrinkage_type: str,
        block_genes: int,
    ) -> list[dict]:
        """The perturbations ``labels_in_fit`` and the controls, fitted together
        on their cells with the design ``~ covariates + perturbation``, one
        indicator column per perturbation (glm.fit_glm_deseq2): the
        dispersions are estimated once for them all, and each perturbation is
        tested on its own column against the controls. One perturbation is the
        per-comparison fit. A result per perturbation, as the two-group
        worker's (natural-log LFC and SE)."""
        masks = []
        for rows in rows_in_fit:
            mask = np.zeros(control_mask.shape[0], dtype=bool)
            mask[rows] = True
            masks.append(mask)
        # A perturbation confounded with a covariate (e.g. all its cells in a
        # batch with no controls) has no estimable effect: it fails with the
        # reason, and the others are fitted without it. (One perturbation alone
        # is checked on the joint design below, which is then its own.)
        failed = []
        if covariates and len(labels_in_fit) > 1:
            kept = []
            for k, (label, mask) in enumerate(zip(labels_in_fit, masks)):
                alone = control_mask | mask
                design_k, columns_k = build_design_matrix(
                    obs_df.iloc[alone], covariate_columns=covariates,
                    perturbation_indicator=mask[alone].astype(np.float64), intercept=True,
                )
                try:
                    check_full_rank(design_k, columns_k, f"nb_glm_test, comparison {label!r} vs control")
                except ValueError as exc:
                    failed.append({"group_idx": group_idxs[k], "error": str(exc)})
                    continue
                kept.append(k)
            if not kept:
                return failed
            labels_in_fit = [labels_in_fit[k] for k in kept]
            group_idxs = [group_idxs[k] for k in kept]
            rows_in_fit = [rows_in_fit[k] for k in kept]
            masks = [masks[k] for k in kept]
        # The fit's rows: the controls, then each perturbation's cells (each
        # group in file order, as it is read below).
        fit_rows = np.concatenate([np.flatnonzero(control_mask), *map(np.flatnonzero, masks)])
        design, design_columns = build_design_matrix(
            obs_df.iloc[fit_rows],
            covariate_columns=covariates,
            perturbation_indicator=masks[0][fit_rows].astype(np.float64),
            intercept=True,
        )
        test_columns = [design_columns.index("perturbation")]
        design_columns[test_columns[0]] = f"perturbation {labels_in_fit[0]!r}"
        for label, mask in zip(labels_in_fit[1:], masks[1:]):
            design = np.column_stack([design, mask[fit_rows].astype(np.float64)])
            test_columns.append(design.shape[1] - 1)
            design_columns.append(f"perturbation {label!r}")
        if covariates:
            context = (
                f"nb_glm_test, comparison {labels_in_fit[0]!r} vs control" if len(labels_in_fit) == 1
                else f"nb_glm_test, perturbations {', '.join(map(repr, labels_in_fit))} vs control"
            )
            try:
                check_full_rank(design, design_columns, context)
            except ValueError as exc:
                return failed + [{"group_idx": i, "error": str(exc)} for i in group_idxs]
        subset_size_factors = np.asarray(size_factors)[fit_rows]

        # The fit's counts are its row blocks, left sparse (the controls are
        # not copied): fit_glm_deseq2 and apeGLM below densify block_genes
        # genes at a time.
        parts = [control_matrix]
        pts_list, valids = [], []
        backed = read_backed(path)
        try:
            for rows in rows_in_fit:
                # A slice on a file sorted by perturbation (one contiguous
                # read), else ascending row indices: file order either way.
                group = sp.csr_matrix(read_matrix_rows(backed.X, rows), dtype=np.float64)
                group.eliminate_zeros()
                group_n = group.shape[0]
                group_expr_counts = group.getnnz(axis=0)
                group_total = np.asarray(group.sum(axis=0)).ravel()
                parts.append(group.tocsc())
                del group
                pts_list.append((group_expr_counts / max(group_n, 1)).astype(np.float32))
                valids.append(_nb_glm_testable_genes(
                    pert_expr_counts=group_expr_counts, pert_total=group_total, n_pert=group_n,
                    control_expr_counts=control_expr_counts, control_total=control_total, n_control=control_n,
                    min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl,
                    min_pct_pert=min_pct_pert, min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert,
                    min_cells_ctrl=min_cells_ctrl, min_cells_pert=min_cells_pert,
                    min_total_count=min_total_count,
                ))
        finally:
            backed.file.close()
        # A gene is fitted when any perturbation tests it; each reports only its own.
        fit = fit_glm_deseq2(
            design, parts, subset_size_factors, test_columns[0], np.flatnonzero(np.logical_or.reduce(valids)),
            protected_columns=test_columns[1:], dispersion=dispersion, shrink=shrink_dispersion, min_mu=min_mu,
            max_iter=max_iter, beta_tol=tol, poisson_init_iter=poisson_init_iter, block_genes=block_genes,
        )
        results = []
        for group_idx, column, pts, valid in zip(group_idxs, test_columns, pts_list, valids):
            b, b_se = fit.coef[:, column], fit.coef_se[:, column]
            with np.errstate(divide="ignore", invalid="ignore"):
                statistic = b / b_se
            tested = valid & fit.coef_converged & np.isfinite(statistic) & (b_se > 0)
            lfc = np.where(tested, b, np.nan)
            se = np.where(tested, b_se, np.nan)
            result = {
                "group_idx": group_idx,
                "n_tested": int(valid.sum()),
                "statistic": np.where(tested, statistic, np.nan),
                "pvalue": np.where(tested, 2.0 * norm.sf(np.abs(statistic)), np.nan),
                "logfc": lfc,
                "logfc_raw": lfc.copy(),
                "intercept": np.where(tested, fit.intercept, np.nan),
                "se": se,
                # Fractions of expressing cells describe the data, not a fit,
                # so they are reported for every gene, the untested ones
                # included: a pair expressed in 0% of perturbed and 95% of
                # control cells is a complete knockdown whose effect is not
                # estimable.
                "pts": pts,
                "dispersion": fit.dispersion,
                "dispersion_raw": fit.genewise_dispersion,
                "dispersion_trend": fit.trend,
                "converged": valid & fit.coef_converged,
            }
            if lfc_shrinkage_type == "apeglm":
                # apeGLM refits every coefficient under a Cauchy prior on the
                # perturbation's, starting from the MLE; an untested gene has
                # no start and stays NaN. PyDESeq2's lfc_shrink applies no
                # mean floor. (One perturbation per fit: see nb_glm_test.)
                # The prior's scale comes from every gene's MLE fold change;
                # each gene's refit is its own, so they run a block at a time,
                # a gene per thread of this fit's share of the cores.
                import numba

                mle_coef = np.where(tested[None, :], fit.coef.T, np.nan)
                prior_scale = _estimate_apeglm_prior_scale(mle_coef[column], se)
                shrunk_lfc, shrunk_se = np.full(n_genes, np.nan), np.full(n_genes, np.nan)
                for start in range(0, n_genes, block_genes):
                    cols = slice(start, start + block_genes)
                    shrunk_coef, shrunk_se[cols], _ = shrink_lfc_apeglm(
                        counts=dense_columns(parts, cols),
                        design_matrix=design,
                        size_factors=subset_size_factors,
                        dispersion=fit.dispersion[cols],
                        mle_coef=mle_coef[:, cols],
                        mle_se=se[cols],
                        shrink_index=column,
                        prior_scale=prior_scale,
                        n_jobs=numba.get_num_threads(),
                        min_mu=0.0,
                    )
                    shrunk_lfc[cols] = shrunk_coef[column, :]
                result["logfc"] = shrunk_lfc
                result["se_raw"] = result["se"]
                result["se"] = shrunk_se
            results.append(result)
        return failed + results

    n_groups = len(candidates)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".progress.json")
    
    # Determine checkpoint interval
    eff_checkpoint_interval = _get_checkpoint_interval(len(candidates), checkpoint_interval)
    
    # Create index mappings
    candidate_to_idx = {label: idx for idx, label in enumerate(candidates)}

    # Each perturbation is tested against the controls with DESeq2's
    # dispersions estimated on that comparison's cells. Without covariates
    # every control term depends on the controls only, so they are summarised
    # in one pass and a comparison costs its own cells
    # (glm.fit_two_group_deseq2). With covariates, apeGLM shrinkage (which
    # refits on the cells) or several perturbations per fit, each fit runs on
    # its control and perturbed cells (glm.fit_glm_deseq2), with the controls
    # held in memory as a sparse matrix and the genes fitted in blocks.
    two_group = not covariates and lfc_shrinkage_type == "none" and targets_per_fit == 1
    # The memory this call may use: memory_limit_gb, capped by what the
    # process's cgroup will still grant (detected when None). Every size
    # chosen below is a share of it.
    budget = Budget(memory_limit_gb, "nb_glm_test")
    control_summary = None
    control_matrix = None
    if two_group:
        control_rows = np.flatnonzero(control_mask)
        control_sf = np.asarray(size_factors, dtype=np.float64)[control_rows]
        backed = read_backed(path)
        try:
            def _control_blocks():
                for start in _releasing(range(0, control_rows.size, 4096)):
                    rows = control_rows[start:start + 4096]
                    yield np.arange(start, start + rows.size), read_matrix_rows(backed.X, rows)

            control_summary = summarize_controls(_control_blocks(), control_sf, n_genes)
        finally:
            backed.file.close()
        drop_file_cache(path)
        control_expr_counts = control_summary.nnz
        control_total = control_summary.total
    else:
        # Each worker's own imports, measured by a probe process: only when
        # fits could run in parallel (as below, before a resume drops any),
        # and before the controls are loaded, so the probe does not add to
        # the job at its fullest.
        could_run_parallel = (
            _resolve_n_jobs(n_jobs) > 1 and len(candidates) > targets_per_fit
            and (len(candidates) >= 4 or targets_per_fit > 1)
        )
        worker_base_mb = _worker_base_mb() if could_run_parallel else 0.0
        # CSC, so that a fit takes a block of genes without copying the rest;
        # in the file's dtype (a fit densifies its gene blocks to float64).
        control_matrix = read_rows_csc(path, np.flatnonzero(control_mask))
        drop_file_cache(path)  # Free page cache from control matrix read
        control_expr_counts = np.asarray(control_matrix.getnnz(axis=0)).ravel()
        control_total = np.asarray(control_matrix.sum(axis=0), dtype=np.float64).ravel()

    # pts_rest describes the control arm: the same vector for every row.
    pts_rest = np.divide(
        control_expr_counts,
        control_n,
        out=np.zeros(n_genes, dtype=np.float32),
        where=control_n > 0,
    ).astype(np.float32)

    shape = (n_groups, n_genes)
    shrunk = lfc_shrinkage_type == "apeglm"
    matrices = _nb_glm_matrices(shrunk)
    _nb_glm_disk_estimate = warn_if_disk_space_low(
        _result_disk_bytes(*shape, matrices, method="nb_glm", scanpy_format=scanpy_format),
        output_path,
        context="nb_glm_test",
    )
    _messages.print_disk_estimate(verbose, "nb_glm_test", _nb_glm_disk_estimate)

    # =====================================================================
    # The result file: one row per perturbation, written as each is fitted
    # =====================================================================
    obs = _result_obs(candidates, perturbation_column)
    var = pd.DataFrame({"pts_rest": pts_rest}, index=pd.Index(gene_symbols).astype(str))
    # The counts as this call opened them, for shrink_lfc(method="full"): written
    # on finishing, as a resumed run may read a sorted copy made again since.
    counts_uns = _counts_path_uns(path, output_path)
    run = _resumable_result(
        output_path,
        checkpoint_path,
        fingerprint=_checkpoint_fingerprint(fingerprint),
        resume=resume,
        obs=obs,
        var=var,
        uns={
            "lfc_base": lfc_base,  # Store for downstream tools
            "method": "nb_glm",
            "fit_method": "independent",
            "control_label": control_label,
            "perturbation_column": perturbation_column,
            "pvalue_correction": corr_method,
            "covariates": covariates,
            "size_factors": size_factors,
            "size_factor_method": size_factor_method,
            "min_mu": float(min_mu),
            "targets_per_fit": targets_per_fit,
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
    # Earlier failures are retried, so only completions carry over.
    completed_labels: list[str] = run.progress.get("completed", [])
    candidates_to_run = [c for c in candidates if c not in set(completed_labels)]
    if run.resumed:
        _messages.vprint(verbose, "nb_glm_test", f"Resuming: {len(completed_labels)}/{n_groups} perturbations already done")

    # A worker gets only its own comparison's rows, not the per-cell labels.
    group_rows = _group_rows(labels, candidates)

    # =====================================================================
    # Workers: as many as the budget holds
    # =====================================================================
    # The two-group path runs the comparisons in turn, each parallel over
    # genes in threads that share the one control summary: it uses the cores
    # asked for. Otherwise each comparison is a loky worker process. Its
    # arguments are pickled per task, except numeric arrays over 1 MB (the
    # control matrix, the size factors), which joblib writes once to its
    # temp folder and every worker maps; it holds its comparison's counts and
    # means densely.
    effective_n_jobs = _resolve_n_jobs(n_jobs)
    requested_n_jobs = effective_n_jobs
    n_to_run = len(candidates_to_run)
    # The fits on the cells: the perturbations targets_per_fit at a time, in a
    # fixed order, so a resumed run refits the same groups.
    unfinished = set(candidates_to_run)
    fits = [candidates[i:i + targets_per_fit] for i in range(0, len(candidates), targets_per_fit)]
    fits = [labels_in_fit for labels_in_fit in fits if unfinished.intersection(labels_in_fit)]
    n_fits = len(fits)
    if not two_group:
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        with h5py.File(path, "r") as handle:
            x_node = handle["X"]
            nnz_per_cell = (
                x_node["data"].shape[0] / max(n_cells_total, 1) if isinstance(x_node, h5py.Group) else n_genes
            )
        group_sizes = dict(zip(unique_labels, label_counts))
        pert_group_sizes = [group_sizes.get(g, 0) for g in candidates]
        max_group_size = max(pert_group_sizes) if pert_group_sizes else 1
        avg_group_size = max(1, (n_cells_total - control_n) // max(1, n_groups))
        # The p95 group size, so a few outliers do not size every worker.
        use_group_size = (
            int(np.percentile(pert_group_sizes, 95)) if len(pert_group_sizes) >= 10 else max_group_size
        )
        # Sparse sizes are nnz x 12 bytes (float64 data, int32 indices). A
        # worker reads its perturbations' cells (CSR, then CSC); the
        # controls it shares with the parent.
        fit_sparse_mb = use_group_size * targets_per_fit * nnz_per_cell * 12 * 2 / 1e6
        # The parent holds the sparse controls plus its own arrays. The
        # largest perturbation is sized on its own rather than by the p95
        # group above: its worker holds its counts however many cells it has
        # -- a 165k-cell non-targeting group fitted as a perturbation is
        # ~20 GB of them.
        largest_group_mb = max_group_size * nnz_per_cell * 12 * 2 / 1e6
        budget.take(control_matrix.nnz * 12, "the controls' counts")
        budget.take(largest_group_mb * 1e6, "the largest perturbation's counts")
        # IRLS runs its gene batches (~100 MB of work arrays each) on the
        # workers' threads, which number the cores asked for in all.
        budget.take(requested_n_jobs * 200e6, f"IRLS work arrays on {requested_n_jobs} threads")
        # 1 GB for the parent's own growth while the workers fit (its result
        # arrays, memory the allocator keeps), and a fifth of the budget kept free.
        budget.take(1e9, "the parent's growth while the workers fit")
        base_memory_mb = (budget.total - budget.left) / 1e6
        budget.take(0.2 * budget.total, "headroom")
        usable_mb = budget.share(1.0, "the workers' fits") / 1e6
        # Dataset-size-aware caps
        full_matrix_gb = (control_n + avg_group_size * n_groups) * n_genes * 8 / 1e9
        if full_matrix_gb < 1.0:
            # Tiny dataset: cap workers to reduce parallelization overhead
            max_workers_by_size = max(4, n_groups // 2)
        else:
            max_workers_by_size = n_groups
        # The workers are the cores asked for, each with an equal share of
        # the budget left after the parent's arrays; a fit's dense gene
        # block (_DENSE_ARRAYS_PER_FIT arrays of cells x genes) takes half
        # the share. Fewer workers only when a share would not hold
        # _MIN_BLOCK_GENES genes: a block sized to a fixed fraction of the
        # budget would cap the pool at a handful of workers however many
        # cores and gigabytes there are.
        largest_fit_cells = control_n + max_group_size * targets_per_fit
        block_cell_bytes = largest_fit_cells * 8 * _DENSE_ARRAYS_PER_FIT
        min_block_mb = block_cell_bytes * _MIN_BLOCK_GENES / 1e6

        def block_genes_for(workers: int) -> int:
            # A fit in the parent has no worker of its own to pay for.
            share_mb = usable_mb / workers - fit_sparse_mb - (worker_base_mb if workers > 1 else 0.0)
            return int(min(n_genes, max(_MIN_BLOCK_GENES, share_mb * 1e6 * 0.5 / block_cell_bytes)))

        # The reason named is the cap that binds: the fits or the dataset
        # size before memory, memory when the loop lowers the count further.
        cap = max(1, min(effective_n_jobs, max_workers_by_size, n_fits))
        limit_reason = "perturbation_count" if n_fits <= max_workers_by_size else "small_dataset"
        workers = cap
        while workers > 1 and usable_mb / workers - fit_sparse_mb - worker_base_mb < 2 * min_block_mb:
            workers -= 1
        if workers < cap:
            limit_reason = "memory"
        if workers < effective_n_jobs:
            logger.info(
                f"Memory-aware limiting: {effective_n_jobs} -> {workers} workers "
                f"(reason: {limit_reason}, base: {base_memory_mb:.0f}MB, usable: {usable_mb:.0f}MB, "
                f"per fit: {fit_sparse_mb:.0f}MB sparse + {block_cell_bytes * block_genes_for(workers) / 1e6:.0f}MB dense block)"
            )
            effective_n_jobs = workers
    effective_n_jobs = max(1, effective_n_jobs)

    # For small number of perturbations to run, run sequentially to avoid overhead.
    use_parallel = n_fits >= 2 and (n_to_run >= 4 or targets_per_fit > 1) and effective_n_jobs > 1 and not two_group
    if not two_group:
        # A sequential run fits in the parent, with the whole budget.
        block_genes = block_genes_for(effective_n_jobs if use_parallel else 1)
        budget.report(verbose)

    def _fit_two_group_worker(group_idx: int, label: str, backed_x, rows) -> dict:
        """One perturbation against the control summary; same result as the
        other workers, natural-log LFC and SE."""
        # Sparse throughout: a large group (a non-targeting guide fitted as a
        # perturbation) would not fit in memory densely.
        y = sp.csr_matrix(read_matrix_rows(backed_x, rows), dtype=np.float64)
        y.sum_duplicates()
        y.eliminate_zeros()
        s_t = np.asarray(size_factors, dtype=np.float64)[rows]
        group_n = y.shape[0]
        group_expr_counts = y.getnnz(axis=0)
        group_total = np.asarray(y.sum(axis=0)).ravel()
        valid = _nb_glm_testable_genes(
            pert_expr_counts=group_expr_counts, pert_total=group_total, n_pert=group_n,
            control_expr_counts=control_expr_counts, control_total=control_total, n_control=control_n,
            min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl,
            min_pct_pert=min_pct_pert, min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert,
            min_cells_ctrl=min_cells_ctrl, min_cells_pert=min_cells_pert,
            min_total_count=min_total_count,
        )
        fit = fit_two_group_deseq2(
            control_summary, y, s_t, np.flatnonzero(valid),
            dispersion=dispersion, shrink=shrink_dispersion, min_mu=min_mu,
        )
        tested = fit.converged & np.isfinite(fit.statistic)
        lfc = np.where(tested, fit.lfc, np.nan)
        return {
            "group_idx": group_idx,
            "n_tested": int(valid.sum()),
            "statistic": np.where(tested, fit.statistic, np.nan),
            "pvalue": np.where(tested, fit.pvalue, np.nan),
            "logfc": lfc,
            "logfc_raw": lfc.copy(),
            "intercept": np.where(tested, fit.intercept, np.nan),
            "se": np.where(tested, fit.se, np.nan),
            "pts": (group_expr_counts / max(group_n, 1)).astype(np.float32),
            "dispersion": fit.dispersion,
            "dispersion_raw": fit.genewise_dispersion,
            "dispersion_trend": fit.trend,
            "converged": fit.converged,
        }

    # Log progress info
    if resume and completed_labels:
        logger.info(f"Fitting {n_to_run}/{n_groups} remaining perturbations with {effective_n_jobs} workers...")
    else:
        logger.info(f"Fitting {n_groups} perturbations with {effective_n_jobs} workers...")
    if not two_group:
        _messages.vprint(
            verbose, "nb_glm_test",
            f"{n_fits} fits of up to {targets_per_fit} perturbation(s) with the {control_n} controls, "
            f"{effective_n_jobs if use_parallel else 1} at a time, {block_genes} genes per dense block",
        )
    fits_started = time.monotonic()
    fits_done = 0
        
    # Track completed labels during this run
    newly_completed = list(completed_labels)  # Start with already completed
    newly_failed: list[str] = []
        
    # A fitted row goes straight into the result file, in its final units.
    out = {key: run.file[key] for key in matrices}
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0

    def _write_result_row(res: dict, label: str) -> None:
        idx = candidate_to_idx[label]
        out["X"][idx] = res["logfc"] / lfc_scale
        out["layers/z_score"][idx] = res["statistic"]
        out["layers/pvalue"][idx] = res["pvalue"]
        if shrunk:
            out["layers/logfoldchange_raw"][idx] = res["logfc_raw"] / lfc_scale
            out["layers/standard_error_raw"][idx] = res["se_raw"] / lfc_scale
        out["layers/intercept"][idx] = res["intercept"]
        out["layers/standard_error"][idx] = res["se"] / lfc_scale
        out["layers/dispersion"][idx] = res["dispersion"]
        out["layers/dispersion_raw"][idx] = res["dispersion_raw"]
        out["layers/dispersion_trend"][idx] = res["dispersion_trend"]
        out["layers/converged"][idx] = res["converged"]
        out["layers/pts"][idx] = res["pts"]

    def _write_failed_row(label: str) -> None:
        # NaN, not the file's zeros: a p-value of 0 would report every gene
        # as significant for it.
        idx = candidate_to_idx[label]
        for dataset in out.values():
            dataset[idx] = np.nan if dataset.dtype.kind == "f" else 0

    # Helper to save checkpoint
    def _save_checkpoint() -> None:
        checkpoint_data = {
            "total": n_groups,
            "completed": newly_completed,
            "failed": newly_failed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        run.save(**checkpoint_data)
        
    # Run fitting with progress tracking
    n_tested_list: list[int] = []
    with _create_progress_context(n_to_run, "NB-GLM DE", verbose) as pbar:

        def _record(label: str, compute) -> None:
            try:
                res = compute()
                _write_result_row(res, label)
                newly_completed.append(label)
                n_tested_list.append(res["n_tested"])
                _print_de_perturbation_verbose(verbose, label, res["n_tested"], n_genes)
                logger.debug(f"Completed perturbation: {label}")
            except Exception as e:
                raise_if_interrupt(e)
                logger.error(f"Failed perturbation {label}: {e}")
                newly_failed.append(label)
                _write_failed_row(label)
            pbar.update(1)
            if (len(newly_completed) - len(completed_labels) + len(newly_failed)) % eff_checkpoint_interval == 0:
                _save_checkpoint()

        def _record_fit(labels_in_fit: list[str], compute) -> None:
            # A fit that fails fails each of its perturbations; a resumed run
            # keeps the rows it already wrote.
            def fitted(label: str) -> dict:
                if error is not None:
                    raise error
                if "error" in by_label[label]:
                    raise ValueError(by_label[label]["error"])
                return by_label[label]

            nonlocal fits_done
            try:
                by_label, error = {candidates[r["group_idx"]]: r for r in compute()}, None
            except Exception as e:
                raise_if_interrupt(e)
                by_label, error = {}, e
            for label in labels_in_fit:
                if label in unfinished:
                    _record(label, lambda label=label: fitted(label))
            fits_done += 1
            if fits_done == 1 and n_fits > 1:
                # The first fit's wall time says what the run will cost, so
                # a multi-day run is visible before it is committed to.
                per_fit = time.monotonic() - fits_started
                workers = effective_n_jobs if use_parallel else 1
                remaining = (n_fits - 1) * per_fit / workers
                _messages.vprint(
                    verbose, "nb_glm_test",
                    f"first fit took {_format_duration(per_fit)}; {n_fits - 1} more with {workers} worker(s): "
                    f"about {_format_duration(remaining)} remaining",
                )

        def _fit_or_fail(**kwargs) -> list[dict]:
            try:
                return _fit_perturbation_worker(**kwargs)
            except Exception as exc:
                raise_if_interrupt(exc)
                return [{"group_idx": i, "error": f"{type(exc).__name__}: {exc}"} for i in kwargs["group_idxs"]]

        # A worker process keeps the working directory it started in, which a
        # reused one no longer shares once the caller's has changed: it gets
        # the path whole (not resolved, which would leave a symlink's folder).
        worker_path = Path(path).absolute()

        def _worker_args(labels_in_fit: list[str]) -> dict:
            return dict(
                labels_in_fit=labels_in_fit, group_idxs=[candidate_to_idx[label] for label in labels_in_fit],
                path=worker_path, rows_in_fit=[group_rows[label] for label in labels_in_fit],
                control_mask=control_mask, control_matrix=control_matrix,
                control_expr_counts=control_expr_counts, control_total=control_total, control_n=control_n,
                obs_df=obs_df, covariates=covariates, size_factors=size_factors, n_genes=n_genes,
                min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl, min_pct_pert=min_pct_pert,
                min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert, min_cells_ctrl=min_cells_ctrl,
                min_cells_pert=min_cells_pert, min_total_count=min_total_count, max_iter=max_iter, tol=tol,
                min_mu=min_mu, poisson_init_iter=poisson_init_iter, dispersion=dispersion,
                shrink_dispersion=shrink_dispersion, lfc_shrinkage_type=lfc_shrinkage_type,
                block_genes=block_genes, threads=max(1, requested_n_jobs // (effective_n_jobs if use_parallel else 1)),
            )

        if two_group:
            import numba

            threads = numba.get_num_threads()
            numba.set_num_threads(min(requested_n_jobs, numba.config.NUMBA_NUM_THREADS))
            backed = read_backed(path)
            try:
                for label in candidates_to_run:
                    _record(label, lambda label=label: _fit_two_group_worker(
                        candidate_to_idx[label], label, backed.X, group_rows[label]))
            finally:
                backed.file.close()
                numba.set_num_threads(threads)
        elif use_parallel:
            # Each fit's rows are written as soon as it is done, rather than
            # held until every earlier one is.
            results = Parallel(
                n_jobs=effective_n_jobs, backend="loky", prefer="processes", return_as="generator_unordered",
            )(delayed(_fit_or_fail)(**_worker_args(labels_in_fit)) for labels_in_fit in fits)
            for fit_results in results:
                labels_in_fit = [candidates[r["group_idx"]] for r in fit_results]
                _record_fit(labels_in_fit, lambda fit_results=fit_results: fit_results)
        else:
            for labels_in_fit in fits:
                _record_fit(labels_in_fit,
                            lambda labels_in_fit=labels_in_fit: _fit_or_fail(**_worker_args(labels_in_fit)))

    # Final checkpoint save
    _save_checkpoint()
    logger.info(f"Completed {len(newly_completed)}/{n_groups} perturbations")
    _print_de_summary(verbose, "NB-GLM DE", len(newly_completed), n_groups, n_tested_list, n_genes)
    if newly_failed:
        _messages.warn(
            "nb_glm_test",
            f"{len(newly_failed)} perturbation(s) failed and are NaN in the result (each "
            f"error is logged): {newly_failed[:5]}{'...' if len(newly_failed) > 5 else ''}",
        )

    # Store profiling results or "NA" for production
    if profiling and profiler is not None:
        profiler.stop("fit")
        profiler.snapshot("fit_end")
        profiler.stop("total")
        profiler.stop_sampling()
        stats = profiler.get_stats()
        profiling_uns = {
            "profiling_enabled": True,
            "fit_seconds": stats.get("timing", {}).get("sections", {}).get("fit", {}).get("seconds", 0.0),
            "fit_peak_memory_mb": stats.get("memory", {}).get("peak_mb", 0.0),
            "total_seconds": stats.get("timing", {}).get("total_seconds", 0.0),
        }
    else:
        profiling_uns = "NA"

    _messages.print_saving(verbose, "nb_glm_test", output_path)
    return _finish_result(
        run, output_path, obs=obs, method="nb_glm", corr_method=corr_method,
        scanpy_format=scanpy_format, fingerprint=fingerprint, uns={"profiling": profiling_uns, **counts_uns},
    )


def _default_min_mu(sample, *, verbose: int | bool, name: str) -> float:
    """DESeq2's floor on fitted means, chosen from the share of zeros in a
    sample of the counts: 1e-6 when at least half are zero (single cells),
    0.5 otherwise (pseudo-bulk, bulk). DESeq2's 0.5 is a bulk setting; in
    sparse single-cell counts it binds more often in the shallower group,
    which miscalibrates tests in both directions and biases low-count genes
    when the groups differ in depth (docs/notebooks/size_factor_comparison.ipynb)."""
    n_values = sample.shape[0] * sample.shape[1]
    nonzero = sample.nnz if sp.issparse(sample) else np.count_nonzero(sample)
    zero_share = 1.0 - nonzero / max(n_values, 1)
    min_mu = 1e-6 if zero_share >= 0.5 else 0.5
    _messages.vprint(verbose, name, f"min_mu={min_mu:g} ({zero_share:.0%} of a sample of the counts are zero)")
    return min_mu


def _estimate_shape_for_nb_glm_test(
    path: Path,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
    lfc_shrinkage_type: str = "none",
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
    backed = read_backed(path)
    try:
        labels = label_strings(backed.obs[perturbation_column])
        control_label = resolve_control_label(list(labels), control_label)
        candidates = perturbation_candidates(labels, control_label, perturbations)
        n_genes = backed.n_vars
    finally:
        backed.file.close()
    return {"output": _result_disk_bytes(
        len(candidates), n_genes, _nb_glm_matrices(lfc_shrinkage_type == "apeglm"), method="nb_glm",
        scanpy_format=scanpy_format,
    )}
