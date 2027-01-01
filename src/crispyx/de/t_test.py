"""The t-test of each perturbation against the control, or each group against the rest, from
per-group sums of one pass over the cells."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import t as t_dist

from .._core import messages as _messages
from .._core.budget import Budget, _resolve_n_jobs, warn_if_disk_space_low
from .._core.checkpoint import _create_progress_context, _get_checkpoint_interval, raise_if_interrupt
from .._core.grouping import (
    REST,
    UNLABELLED,
    _add_group_moments,
    label_strings,
    perturbation_candidates,
    resolve_group_reference_aliases,
)
from ..io.backed import (
    AnnData,
    accepts_in_memory,
    ensure_gene_symbol_column,
    read_backed,
    resolve_control_label,
)
from ..io.stream import calculate_optimal_chunk_size, iter_matrix_chunks
from .driver import (
    _check_rest_labels,
    _checkpoint_fingerprint,
    _finish_result,
    _print_de_perturbation_verbose,
    _print_de_summary,
    _result_disk_bytes,
    _result_obs,
    _resumable_result,
    _start,
)
from .result import RankGenesGroupsResult
from .statistics import _low_expr_in_both_mask

logger = logging.getLogger(__name__)


def _t_test_matrices(rest: bool) -> dict[str, "np.typing.DTypeLike"]:
    """A t-test result's matrices, by key: the difference of means in ``X``,
    then the layers, with the rest as reference ``pts_rest`` too."""
    return {
        "X": np.float32,
        "layers/z_score": np.float32,  # t-statistic (converges to z for large n)
        "layers/pvalue": np.float64,
        "layers/pvalue_adj": np.float64,
        "layers/logfoldchanges": np.float32,
        "layers/pts": np.float32,
        **({"layers/pts_rest": np.float32} if rest else {}),
    }


@accepts_in_memory
def t_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    min_cells_expressed: int = 0,
    min_pct_ctrl: float = 0.01,
    min_pct_pert: float = 0.002,
    min_mean_ctrl: float = 0.05,
    min_mean_pert: float = 0.005,
    cell_chunk_size: int | None = None,
    data_name: str | None = None,
    output_path: str | Path | None = None,
    n_jobs: int | None = None,
    verbose: int | bool = True,
    resume: bool = True,
    checkpoint_interval: int | None = None,
    corr_method: Literal["benjamini-hochberg", "bonferroni"] = "benjamini-hochberg",
    scanpy_format: bool = False,
    memory_limit_gb: float | None = None,
    force: bool = False,
) -> RankGenesGroupsResult:
    """Perform a t-test comparing log-expression means for each perturbation.
    
    Returns a RankGenesGroupsResult containing differential expression statistics.
    Results are stored in an h5ad file with layers containing the statistics.
    
    The RankGenesGroupsResult implements the Mapping interface, so it can be used
    like a dict: `result[perturbation_label]` returns a DifferentialExpressionResult
    for that perturbation.

    Input data **must already be normalised and log-transformed** (for example
    by :func:`crispyx.pp.normalize_total_log1p`), in a sparse matrix. The first
    chunk of cells is inspected, and a dense matrix or values that look like
    raw counts (integers, or floats that are all whole numbers) raise
    :class:`ValueError`.

    A perturbation (or control) with a single cell has no variance estimate,
    so its comparison is left untested (``NaN``), as in scanpy.

    Parameters
    ----------
    data
        Path to an h5ad file, or a crispyx AnnData / backed anndata.AnnData containing
        log-transformed expression data.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    perturbation_column
        Column in `adata.obs` indicating perturbation labels.
    groupby
        Alias for ``perturbation_column`` (Scanpy-compatible).
        Mutually exclusive with ``perturbation_column``.
    control_label
        Label for the control/reference group. If None, infers from common patterns.
        ``"rest"`` compares each group with every other labelled cell
        (Scanpy's one-vs-rest markers); the ``*_ctrl`` filters then apply to
        the rest, and ``pts_rest`` is a layer, since the rest differs by group.
    reference
        Alias for ``control_label`` (Scanpy-compatible).
        Mutually exclusive with ``control_label``.
    gene_name_column
        Column in `adata.var` with gene symbols. If None, uses `adata.var_names`.
    perturbations
        Specific perturbations to test. If None, tests all non-control groups.
        Stretches of rows holding none of these or the controls are not
        read: on a file sorted by perturbation (``sort_by_perturbation``)
        only their own row ranges are.
    min_cells_expressed
        Minimum total cells (control + perturbation) expressing a gene for
        testing. Genes below this threshold are untested: ``NaN`` in
        ``score`` / ``pvalue`` / ``logfoldchanges`` and the effect size, with
        ``pts`` / ``pts_rest`` still populated.
    min_pct_ctrl
        Minimum fraction of expressing cells for the *control* side. A gene is
        excluded only when *both* the control side *and* the perturbed side are
        jointly low. Default ``0.01``.
    min_pct_pert
        Minimum fraction of expressing cells for the *perturbed* side.
        Default ``0.002`` (lower than ctrl; induction from near-zero baseline is
        biologically valid). Set to ``0.0`` to disable the pct check on pert.
    min_mean_ctrl
        Minimum mean expression (log1p units) for the *control* side.
        Default ``0.05``. Excluded genes are written as NaN in
        ``score`` / ``pvalue`` / ``logfoldchanges`` / ``mean_difference``;
        ``pts`` and ``pts_rest`` remain populated.
    min_mean_pert
        Minimum mean expression for the *perturbed* side. Default ``0.005``.
        Together with ``min_pct_pert`` this forms a dual condition that is more
        robust to doublet / ambient-RNA artefacts than pct alone.
    cell_chunk_size
        Number of cells to process per chunk (memory vs. speed tradeoff). This
        controls streaming along the cell axis and is distinct from any future
        perturbation_chunk_size option that would batch perturbations. Data must
        already be normalized/log-transformed before chunking.
    data_name
        Custom name for output file. If None, uses "t_test" suffix.
    output_path
        Exact path for the output h5ad file. When provided, ``data_name``
        is ignored.
    n_jobs
        Number of parallel workers for computing statistics across perturbations.
        If None, uses all available cores. If 1, runs sequentially.
        If -1, uses all available cores.
    verbose
        If True, show a progress bar for perturbation processing. Requires tqdm.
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
        Number of perturbations between checkpoint saves. Auto-determined if None.
    corr_method
        Method for p-value correction: ``"benjamini-hochberg"`` or ``"bonferroni"``.
    scanpy_format
        If True, write Scanpy-compatible ``uns['rank_genes_groups']`` structure
        in addition to the layer-based storage. Adds ~2-6 seconds of I/O overhead
        for large datasets. Default False for performance.
    memory_limit_gb
        The memory the whole process may use, in GB, as a job's ``--mem``
        (:ref:`choose-memory-limit`). Each group's per-gene sums, held for
        the run (20 bytes per group and gene), are counted against it, and
        the automatic cell chunk is sized from what they leave; when they
        alone exceed it, :class:`MemoryError` is raised before the pass.
        ``None`` (default): the memory available, less a reserve.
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
        `result[label].logfoldchanges`, `result[label].mean_difference`,
        `result[label].pvalue`, etc. The h5ad file path is available at
        `result.result_path`.

        The h5ad file holds one row per perturbation: the difference of means
        (``mean_difference``) in ``X`` and the layers ``z_score``, ``pvalue``,
        ``pvalue_adj``, ``logfoldchanges`` and ``pts``. ``pts_rest`` describes the control
        arm, so it is the per-gene column ``var["pts_rest"]``; with
        ``control_label="rest"`` the rest differs by group, so it is the layer
        ``pts_rest``. ``obs["n_genes_tested"]`` counts the genes each
        perturbation was tested on, after the filters.

    Notes
    -----
    ``logfoldchanges`` follows scanpy's formula,
    ``log2((expm1(mean_group) + 1e-9) / (expm1(mean_rest) + 1e-9))``. When a
    gene has no expressing cells in one arm, that arm's term *is* the
    constant, so the magnitude reported is set by the constant -- its ceiling
    is ``log2(1 / 1e-9) = 29.9`` -- and not by the data. The p-values are
    unaffected, but ranking on ``logfoldchanges`` puts such genes above every
    real effect. ``pts`` / ``pts_rest`` tell them apart: a complete knockdown
    has ``pts = 0`` beside a high ``pts_rest``, an undetectable gene has both
    near zero.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> result = cx.t_test("normalized.h5ad", perturbation_column="perturbation", output_path="t_test.h5ad")
    >>> aars = result["AARS"]  # one perturbation's results, gene by gene
    >>> aars.genes[aars.pvalue_adj < 0.05]
    """
    # A one-shot iterable would be fingerprinted by its repr and then used up.
    if perturbations is not None:
        perturbations = [str(p) for p in perturbations]
    call_args = dict(locals())  # for the resume fingerprint, before any other local

    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column,
        groupby=groupby,
        control_label=control_label,
        reference=reference,
        fn_name="t_test",
    )
    if corr_method not in {"benjamini-hochberg", "bonferroni"}:
        raise ValueError("corr_method must be 'benjamini-hochberg' or 'bonferroni'")

    path, output_path, fingerprint, reused = _start(
        data, call_args, method="t_test", data_name=data_name, output_path=output_path,
        perturbation_column=perturbation_column, control_label=control_label, force=force, verbose=verbose,
    )
    if reused is not None:
        return reused
    resume = resume and not force

    backed = read_backed(path)
    try:
        gene_symbols = ensure_gene_symbol_column(backed, gene_name_column)
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        labels = label_strings(backed.obs[perturbation_column])
        rest = control_label == REST
        if not rest:
            control_label = resolve_control_label(list(labels), control_label)
        n_genes = backed.n_vars
        candidates = perturbation_candidates(labels, control_label, perturbations)
        if rest:
            _check_rest_labels(labels)
        # With the rest as reference, every other labelled cell goes in a last group.
        groups = candidates + [REST] if rest else [control_label] + candidates
        group_index = {label: idx for idx, label in enumerate(groups)}
        label_codes = pd.Index(groups).get_indexer(labels)  # -1: a cell in no group
        if rest:
            label_codes = np.where((label_codes < 0) & (labels != UNLABELLED), len(candidates), label_codes)

        # Only allow sparse matrices; raise error if dense
        for _, chunk in iter_matrix_chunks(backed, axis=0, chunk_size=100, convert_to_dense=False):
            if not sp.issparse(chunk):
                raise ValueError(
                    "t_test only supports sparse input matrices. Please provide a scipy sparse matrix (e.g., CSR/CSC)."
                )
            # Raise if data looks like raw counts (matches scanpy's check_nonnegative_integers)
            if np.issubdtype(chunk.dtype, np.integer):
                raise ValueError(
                    "Detected integer count data in t_test. "
                    "Please log-normalize your data first (e.g. cx.pp.normalize_total_log1p)."
                )
            elif np.issubdtype(chunk.dtype, np.floating):
                non_zero = chunk.data[chunk.data > 0]
                is_count_like = non_zero.size > 0 and np.all(np.isclose(non_zero, np.round(non_zero)))
                if is_count_like:
                    raise ValueError(
                        "Detected count-like (integer-valued) floating point data in t_test. "
                        "Please log-normalize your data first (e.g. cx.pp.normalize_total_log1p)."
                    )
            break  # Only check the first chunk

        n_groups_total = len(groups)
        # The per-group sums and squares (float64) and expressing cells
        # (int32) are held for the run; the cell chunk is sized from what
        # they leave of the budget.
        budget = Budget(memory_limit_gb, "t_test")
        accumulators = 20.0 * n_groups_total * n_genes
        if accumulators > budget.total:
            raise MemoryError(
                f"t_test: the sums of {n_groups_total:,} groups x {n_genes:,} genes, held for the run, need "
                f"{_messages.format_bytes(accumulators)}, more than the memory budget of "
                f"{_messages.format_bytes(budget.total)}: raise memory_limit_gb, or test fewer perturbations "
                "at a time (perturbations=)"
            )
        budget.take(accumulators, f"the sums of {n_groups_total} groups x {n_genes} genes, held for the run")
        if cell_chunk_size is None:
            cell_chunk_size = calculate_optimal_chunk_size(
                backed.n_obs, backed.n_vars, available_memory_gb=budget.left / 1e9,
            )
            _messages.vprint(verbose, "t_test", f"cell_chunk_size={cell_chunk_size} (auto)")
        budget.report(verbose)
        # Use float64 for accumulation to maintain numerical precision
        sums = np.zeros((n_groups_total, n_genes), dtype=np.float64)
        sumsq = np.zeros((n_groups_total, n_genes), dtype=np.float64)
        counts = np.zeros(n_groups_total, dtype=np.int64)
        expr_counts = np.zeros((n_groups_total, n_genes), dtype=np.int32)
        # With a subset of perturbations, the cells of the others (coded -1)
        # are not read where they fill whole stretches: all but the tested
        # groups' row ranges of a file sorted by perturbation.
        tested = label_codes >= 0
        for slc, block in iter_matrix_chunks(
            backed, axis=0, chunk_size=cell_chunk_size, convert_to_dense=False,
            selected=None if tested.all() else tested, read_ahead=True,
        ):
            _add_group_moments(sp.csr_matrix(block), label_codes[slc], sums, sumsq, expr_counts, counts)
    finally:
        backed.file.close()

    def reference_moments(total, total_sq, expr, n):
        """Mean, variance, cells, expressing cells and ``expm1(mean) + 1e-9``
        (the fold change's denominator) of the reference arm."""
        mean = total / n if n else np.zeros(n_genes)
        var = np.clip((total_sq - total ** 2 / n) / (n - 1), 0, None) if n > 1 else np.zeros(n_genes)
        return mean, var, n, expr, np.expm1(mean) + 1e-9

    if rest:
        totals = (sums.sum(axis=0), sumsq.sum(axis=0), expr_counts.sum(axis=0), counts.sum())

        def reference(idx):
            expr = totals[2] - expr_counts[idx]
            # Exactly 0 where no cell of the rest expresses the gene, not a rounding residue.
            return reference_moments(
                np.where(expr > 0, totals[0] - sums[idx], 0.0), np.where(expr > 0, totals[1] - sumsq[idx], 0.0),
                expr, totals[3] - counts[idx],
            )
    else:
        control_idx = group_index[control_label]
        if counts[control_idx] == 0:
            raise ValueError("Control group contains no cells")
        control = reference_moments(sums[control_idx], sumsq[control_idx], expr_counts[control_idx], counts[control_idx])

        def reference(idx):
            return control

    # Determine worker count for parallelization
    n_groups = len(candidates)
    worker_count = max(1, min(n_groups, _resolve_n_jobs(n_jobs)))

    shape = (n_groups, n_genes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".progress.json")

    # Determine checkpoint interval
    eff_checkpoint_interval = _get_checkpoint_interval(n_groups, checkpoint_interval)
    candidate_to_idx = {label: idx for idx, label in enumerate(candidates)}

    obs = _result_obs(candidates, perturbation_column)
    # pts_rest describes the control arm, so it is one per-gene vector, not a
    # per-comparison matrix; the rest differs by group, so it is then a layer.
    var = pd.DataFrame(
        {} if rest else {"pts_rest": (control[3] / control[2]).astype(np.float32)}, index=gene_symbols,
    )

    matrices = _t_test_matrices(rest)
    _t_test_disk_estimate = warn_if_disk_space_low(
        _result_disk_bytes(*shape, matrices, method="t_test", scanpy_format=scanpy_format),
        output_path,
        context="t_test",
    )
    _messages.print_disk_estimate(verbose, "t_test", _t_test_disk_estimate)
    # Each perturbation's row is written into the result file as it is
    # computed, so an interrupted run resumes from its last checkpoint and
    # no step holds the whole result.
    run = _resumable_result(
        output_path,
        checkpoint_path,
        fingerprint=_checkpoint_fingerprint(fingerprint),
        resume=resume,
        obs=obs,
        var=var,
        uns={
            "method": "t_test",
            "control_label": control_label,
            "perturbation_column": perturbation_column,
            "pvalue_correction": corr_method,
        },
        matrices=matrices,
    )
    # Earlier failures are retried, so only completions carry over.
    completed_labels: list[str] = run.progress.get("completed", [])
    candidates_to_run = [c for c in candidates if c not in set(completed_labels)]
    if run.resumed:
        _messages.vprint(verbose, "t_test", f"Resuming: {len(completed_labels)}/{n_groups} perturbations already done")
    out_x = run.file["X"]
    out_z, out_p, out_lfc, out_pts = (run.file[f"layers/{k}"] for k in ("z_score", "pvalue", "logfoldchanges", "pts"))

    batch_size = worker_count
    effect_buffer = np.zeros((batch_size, n_genes), dtype=np.float32)
    stat_buffer = np.zeros((batch_size, n_genes), dtype=np.float64)
    pval_buffer = np.ones((batch_size, n_genes), dtype=np.float64)
    lfc_buffer = np.zeros((batch_size, n_genes), dtype=np.float32)
    pts_buffer = np.zeros((batch_size, n_genes), dtype=np.float32)
    pts_rest_buffer = np.zeros((batch_size, n_genes), dtype=np.float32)
    mean_buffer = np.zeros(n_genes, dtype=np.float64)
    var_buffer = np.zeros(n_genes, dtype=np.float64)
    se_buffer = np.zeros(n_genes, dtype=np.float64)
    lfc_work_buffer = np.zeros(n_genes, dtype=np.float64)  # Work buffer for in-place LFC
    n_tested_per_slot = np.zeros(batch_size, dtype=np.int32)

    def compute_perturbation(label: str, slot: int) -> None:
        idx = group_index[label]
        n_cells = counts[idx]
        if n_cells == 0:
            raise ValueError(f"Perturbation '{label}' contains no cells")
        control_mean, control_var, control_n, control_expr, control_mean_expm1 = reference(idx)
        if control_n:
            pts_rest_buffer[slot] = control_expr / control_n

        np.divide(sums[idx], n_cells, out=mean_buffer)
        np.copyto(var_buffer, sumsq[idx])
        if n_cells > 1:
            np.subtract(var_buffer, np.square(sums[idx]) / n_cells, out=var_buffer)
            np.divide(var_buffer, n_cells - 1, out=var_buffer)
        else:
            var_buffer.fill(0)
        np.clip(var_buffer, a_min=0, a_max=None, out=var_buffer)

        np.subtract(mean_buffer, control_mean, out=effect_buffer[slot])
        effect_f32 = effect_buffer[slot].astype(np.float32, copy=False)

        # Compute variance terms for SE and Welch-Satterthwaite df
        var_term_pert = var_buffer / n_cells  # var_pert / n_pert
        var_term_ctrl = control_var / control_n  # var_ctrl / n_ctrl
            
        # SE = sqrt(var_pert/n_pert + var_ctrl/n_ctrl)
        np.add(var_term_pert, var_term_ctrl, out=se_buffer)
        np.sqrt(se_buffer, out=se_buffer)

        total_expr = expr_counts[idx] + control_expr
        valid = (se_buffer > 0) & (total_expr >= min_cells_expressed)
        # A one-cell side has no variance estimate; treating it as zero
        # leaves the other side's SE alone and makes every gene look
        # significant.  Leave such comparisons untested, as scanpy does.
        if n_cells < 2 or control_n < 2:
            valid[:] = False
        # Per-condition low-expression filter: drop genes that are
        # jointly low in BOTH the perturbation and control groups.
        low_both = _low_expr_in_both_mask(
            pert_expr_counts=expr_counts[idx],
            control_expr_counts=control_expr,
            pert_mean=mean_buffer,
            control_mean=control_mean,
            n_pert_cells=n_cells,
            n_control_cells=control_n,
            min_pct_ctrl=min_pct_ctrl,
            min_pct_pert=min_pct_pert,
            min_mean_ctrl=min_mean_ctrl,
            min_mean_pert=min_mean_pert,
        )
        valid &= ~low_both
        n_tested_per_slot[slot] = int(valid.sum())

        stat_buffer[slot].fill(np.nan)
        pval_buffer[slot].fill(np.nan)
        stat_buffer[slot][valid] = effect_f32[valid] / se_buffer[valid]
            
        # Welch-Satterthwaite degrees of freedom for Welch's t-test
        # df = (var1/n1 + var2/n2)^2 / ((var1/n1)^2/(n1-1) + (var2/n2)^2/(n2-1))
        numerator = (var_term_pert + var_term_ctrl) ** 2
        denominator = np.zeros_like(numerator)
        if n_cells > 1:
            denominator += (var_term_pert ** 2) / (n_cells - 1)
        if control_n > 1:
            denominator += (var_term_ctrl ** 2) / (control_n - 1)
        # Avoid division by zero; set df to a large value when denominator is 0
        # Use np.divide with where to prevent NaN from 0/0
        df_welch = np.divide(
            numerator, denominator,
            out=np.full_like(numerator, 1e6),
            where=denominator > 0
        )
        # Clip df to reasonable bounds (minimum 1, no upper limit needed)
        df_welch = np.clip(df_welch, 1.0, None)
            
        # Use t-distribution for p-value calculation (matches scanpy's Welch's t-test)
        pval_buffer[slot][valid] = 2 * t_dist.sf(np.abs(stat_buffer[slot][valid]), df_welch[valid])

        np.divide(
            expr_counts[idx],
            n_cells,
            out=pts_buffer[slot],
            where=n_cells > 0,
            casting="unsafe",
        )

        # Scanpy-compatible log2 fold change: log2((expm1(mean_group) + eps) / (expm1(mean_rest) + eps))
        # Use in-place operations to minimize temporary allocations
        np.expm1(mean_buffer, out=lfc_work_buffer)
        np.add(lfc_work_buffer, 1e-9, out=lfc_work_buffer)
        np.divide(lfc_work_buffer, control_mean_expm1, out=lfc_work_buffer)
        np.log2(lfc_work_buffer, out=lfc_work_buffer)
        lfc_buffer[slot] = lfc_work_buffer.astype(np.float32)

        # Untested genes carry NaN in every column derived from the
        # comparison; reporting 0 would assert "no change" about a gene
        # nobody tested.  pts / pts_rest describe the data and stay.
        if not valid.all():
            invalid = ~valid
            effect_buffer[slot][invalid] = np.nan
            lfc_buffer[slot][invalid] = np.nan

    # Track completed labels
    newly_completed = list(completed_labels)
    newly_failed: list[str] = []
    completed_set = set(completed_labels)
    n_processed = 0
    n_at_last_save = 0
        
    # Helper to save checkpoint
    def _save_t_test_checkpoint() -> None:
        checkpoint_data = {
            "total": n_groups,
            "completed": newly_completed,
            "failed": newly_failed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        run.save(**checkpoint_data)

    if n_groups > 0:
        n_tested_list: list[int] = []
        with _create_progress_context(len(candidates_to_run), "t-test DE", verbose) as pbar:
            for batch_start in range(0, n_groups, batch_size):
                batch_labels = candidates[batch_start : batch_start + batch_size]
                for local_idx, label in enumerate(batch_labels):
                    if label in completed_set:
                        continue
                    try:
                        compute_perturbation(label, local_idx)
                    except Exception as e:
                        raise_if_interrupt(e)
                        logger.error(f"Failed perturbation {label}: {e}")
                        newly_failed.append(label)
                        # NaN, not the file's zeros: a p-value of 0 would
                        # report every gene as significant for it.
                        row = candidate_to_idx[label]
                        for out in (out_x, out_z, out_p, out_lfc):
                            out[row] = np.nan
                        out_pts[row] = 0
                        if rest:  # not the file's zeros, which read as a rest that expresses nothing
                            run.file["layers/pts_rest"][row] = np.nan
                        continue

                for local_idx, label in enumerate(batch_labels):
                    if label in completed_set or label in newly_failed:
                        continue
                    global_idx = candidate_to_idx[label]
                    out_x[global_idx] = effect_buffer[local_idx]
                    out_z[global_idx] = stat_buffer[local_idx]
                    out_p[global_idx] = pval_buffer[local_idx]
                    out_lfc[global_idx] = lfc_buffer[local_idx]
                    out_pts[global_idx] = pts_buffer[local_idx]
                    if rest:
                        run.file["layers/pts_rest"][global_idx] = pts_rest_buffer[local_idx]

                    newly_completed.append(label)
                    n_tested_list.append(int(n_tested_per_slot[local_idx]))
                    _print_de_perturbation_verbose(verbose, label, int(n_tested_per_slot[local_idx]), n_genes)
                    n_processed += 1
                    pbar.update(1)
                    logger.debug(f"Completed perturbation: {label}")
                    
                # A batch completes several perturbations, so save once the
                # interval is crossed rather than on exact multiples.
                if n_processed - n_at_last_save >= eff_checkpoint_interval:
                    _save_t_test_checkpoint()
                    n_at_last_save = n_processed
            
        # Final checkpoint
        _save_t_test_checkpoint()
        logger.info(f"Completed {len(newly_completed)}/{n_groups} perturbations")
        _print_de_summary(verbose, "t-test DE", len(newly_completed), n_groups, n_tested_list, n_genes)

    _messages.print_saving(verbose, "t_test", output_path)
    return _finish_result(
        run, output_path, obs=obs, method="t_test", corr_method=corr_method,
        scanpy_format=scanpy_format, fingerprint=fingerprint,
    )


def _estimate_shape_for_t_test(
    path: Path,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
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
        if control_label != REST:
            control_label = resolve_control_label(list(labels), control_label)
        candidates = perturbation_candidates(labels, control_label, perturbations)
        n_genes = backed.n_vars
    finally:
        backed.file.close()
    n_groups = len(candidates)
    return {"output": _result_disk_bytes(
        n_groups, n_genes, _t_test_matrices(control_label == REST), method="t_test", scanpy_format=scanpy_format,
    )}
