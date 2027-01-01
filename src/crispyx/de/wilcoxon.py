"""The Wilcoxon rank-sum test by gene chunk: against the control, against the rest, or within
batches (van Elteren)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from .._core import messages as _messages
from .._core.budget import Budget, _given_limit_bytes, release_freed_memory, warn_if_disk_space_low
from .._core.checkpoint import (
    ResumableRun,
    _column_block_chunks,
    _create_progress_context,
    _get_checkpoint_interval,
)
from .._core.grouping import (
    REST,
    UNLABELLED,
    cell_labels,
    group_indicator,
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
from ..io.convert import read_on_fast_axis, scratch_copy_bytes, validate_format_mismatch_policy
from ..io.stream import calculate_wilcoxon_chunk_size, iter_matrix_chunks, wilcoxon_gene_bytes
from .driver import (
    _check_rest_labels,
    _checkpoint_fingerprint,
    _count_tested,
    _finish_result,
    _group_row_indices,
    _print_de_perturbation_verbose,
    _result_disk_bytes,
    _result_obs,
    _resumable_result,
    _start,
)
from .kernels import (
    _ZERO_PARTITION_THRESHOLD,
    _compute_ctrl_tie_sums,
    _presort_control_nonzeros,
    _rank_sums_by_group_csc,
    _wilcoxon_batch_perts_presorted_numba,
    _wilcoxon_stratified_batch_perts_numba,
)
from .result import RankGenesGroupsResult
from .statistics import _low_expr_in_both_mask

logger = logging.getLogger(__name__)


def _wilcoxon_matrices(rest: bool) -> dict[str, "np.typing.DTypeLike"]:
    """A Wilcoxon result's matrices, by key: the AUC in ``X``, then the
    layers, with the rest as reference ``pts_rest`` too. The statistics are
    computed in float64 and stored as float32."""
    return {
        "X": np.float32,
        "layers/z_score": np.float32, "layers/pvalue": np.float64, "layers/pvalue_adj": np.float64,
        "layers/logfoldchanges": np.float32, "layers/u_statistic": np.float32, "layers/pts": np.float32,
        **({"layers/pts_rest": np.float32} if rest else {}),
    }


class _PhaseTimer:
    """Wall time spent in each phase of a loop, for a one-line summary:
    ``lap(phase)`` charges the time since the previous lap to ``phase``."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, phase: str) -> None:
        now = time.perf_counter()
        self.totals[phase] = self.totals.get(phase, 0.0) + now - self._last
        self._last = now

    def summary(self) -> str:
        return ", ".join(f"{phase} {seconds:.1f} s" for phase, seconds in self.totals.items())


def _wilcoxon_uns(
    *,
    control_label: str,
    perturbation_column: str,
    tie_correct: bool,
    corr_method: str,
    distribution: str = "normal",
    batch_column: str | None = None,
    stratified_diagnostics: dict[str, object] | None = None,
) -> dict[str, object]:
    """``uns`` metadata shared by every Wilcoxon result path."""
    uns: dict[str, object] = {
        "method": "wilcoxon",
        "control_label": control_label,
        "perturbation_column": perturbation_column,
        "tie_correct": bool(tie_correct),
        "distribution": distribution,
        "pvalue_correction": corr_method,
        "stratified": batch_column is not None,
    }
    if batch_column is not None:
        uns["batch_column"] = batch_column
    uns.update(stratified_diagnostics or {})
    return uns


def _wilcoxon_resumable_result(
    output_path: Path,
    checkpoint_path: Path,
    *,
    candidates: list[str],
    gene_symbols,
    perturbation_column: str,
    control_label: str,
    tie_correct: bool,
    corr_method: str,
    resume: bool,
    fingerprint: dict,
    chunk_size: int,
    batch_column: str | None = None,
    distribution: str = "normal",
) -> ResumableRun:
    """The result file a Wilcoxon run fills one gene chunk at a time: the
    AUC in ``X``, the test's layers, and the control arm's detection rate as
    ``var["pts_rest"]`` (a layer with ``control_label="rest"``, whose rest
    differs by group), laid out in column blocks matching those writes
    (:func:`_column_block_chunks`)."""
    rest = control_label == REST
    var = pd.DataFrame(
        {} if rest else {"pts_rest": np.zeros(len(gene_symbols), dtype=np.float32)},
        index=pd.Index(gene_symbols).astype(str),
    )
    return _resumable_result(
        output_path, checkpoint_path, fingerprint=fingerprint, resume=resume,
        obs=_result_obs(candidates, perturbation_column), var=var,
        uns=_wilcoxon_uns(
            control_label=control_label, perturbation_column=perturbation_column,
            tie_correct=tie_correct, corr_method=corr_method, batch_column=batch_column, distribution=distribution,
        ),
        matrices=_wilcoxon_matrices(rest),
        chunks=_column_block_chunks(len(candidates), len(gene_symbols), chunk_size),
    )


def _write_wilcoxon_chunk(handle: h5py.File, slc: slice, *, auc, u, z, p, lfc, pts, pts_rest) -> None:
    """Write one gene chunk's columns of every group into a Wilcoxon result."""
    handle["X"][:, slc] = auc
    layers = handle["layers"]
    layers["u_statistic"][:, slc] = u
    layers["z_score"][:, slc] = z
    layers["pvalue"][:, slc] = p
    layers["logfoldchanges"][:, slc] = lfc
    layers["pts"][:, slc] = pts
    if "pts_rest" in layers:
        layers["pts_rest"][:, slc] = pts_rest
    else:
        handle["var/pts_rest"][slc] = pts_rest


def _check_wilcoxon_input(block) -> None:
    """Raise unless ``block`` (a matrix chunk) is sparse and log-normalised,
    not counts."""
    if not sp.issparse(block):
        raise ValueError(
            "wilcoxon_test only supports sparse input matrices. Please provide a scipy sparse matrix (e.g., CSR/CSC)."
        )
    if np.issubdtype(block.dtype, np.integer):
        raise ValueError(
            "Detected integer count data in wilcoxon_test. "
            "Please log-normalize your data first (e.g. cx.pp.normalize_total_log1p)."
        )
    non_zero = block.data[block.data > 0]
    if non_zero.size > 0 and np.all(np.isclose(non_zero, np.round(non_zero))):
        raise ValueError(
            "Detected count-like (integer-valued) floating point data in wilcoxon_test. "
            "Please log-normalize your data first (e.g. cx.pp.normalize_total_log1p)."
        )


def _expressed_rows(block) -> sp.csr_matrix:
    """A gene chunk as CSR without stored zeros, for the tests against a
    control: they rank a gene's stored values above its zeros, and count
    them as the cells expressing it. Raises on a negative value, which ranks
    below."""
    csr = sp.csr_matrix(block)  # keeps the dtype
    if csr.nnz and csr.data.min() < 0:
        raise ValueError(
            "wilcoxon_test against a control label takes log-normalised expression, and the matrix holds negative "
            "values. Pass a file whose X is log-normalised (cx.pp.normalize_total_log1p), or use reference='rest'."
        )
    csr.eliminate_zeros()
    return csr


def _wilcoxon_test_stratified(
    path: Path,
    *,
    gene_symbols,
    perturbation_column: str,
    labels: np.ndarray,
    control_label: str,
    batch_column: str,
    candidates: list[str],
    n_genes: int,
    chunk_size: int,
    min_cells_expressed: int,
    min_pct_ctrl: float,
    min_pct_pert: float,
    min_mean_ctrl: float,
    min_mean_pert: float,
    tie_correct: bool,
    distribution: str,
    corr_method: str,
    output_path: Path,
    checkpoint_path: Path,
    checkpoint_interval: int | None,
    scanpy_format: bool,
    verbose: int | bool,
    resume: bool,
    fingerprint: dict,
    matrix=None,
) -> RankGenesGroupsResult:
    """Batch-stratified (van Elteren) Wilcoxon rank-sum test.

    Cells are ranked against the control **within each batch** and the
    per-stratum rank statistics are combined with unit weights.  The
    low-expression filter, log-fold changes and ``pts`` are computed on the
    pooled populations (batch-agnostic); only the rank test is stratified.

    Mirrors the single-pass path but partitions the control and perturbation
    cells by ``batch_column`` and calls the stratified kernel.
    """
    n_groups = len(candidates)

    n_gene_chunks = (n_genes + chunk_size - 1) // chunk_size
    eff_checkpoint_interval = _get_checkpoint_interval(n_gene_chunks, checkpoint_interval)

    run = _wilcoxon_resumable_result(
        output_path, checkpoint_path, candidates=candidates, gene_symbols=gene_symbols,
        perturbation_column=perturbation_column, control_label=control_label,
        tie_correct=tie_correct, corr_method=corr_method, resume=resume, distribution=distribution,
        fingerprint=_checkpoint_fingerprint(fingerprint, path="stratified", chunk_size=int(chunk_size)),
        chunk_size=chunk_size,
        batch_column=batch_column,
    )
    last_completed_chunk = run.progress.get("last_gene_chunk", -1)
    if run.resumed:
        _messages.vprint(verbose, "wilcoxon_test", f"Resuming at gene chunk {last_completed_chunk + 1}/{n_gene_chunks}")

    backed = read_backed(path)
    try:
        control_mask = labels == control_label
        control_n = int(control_mask.sum())

        # ----- Batch codes (0..n_batches-1; NaN/unknown -> -1) -----
        batch_values = np.asarray(backed.obs[batch_column].to_numpy())
        batch_codes, _batch_uniques = pd.factorize(batch_values, sort=True)
        batch_codes = batch_codes.astype(np.int64)
        n_batches = len(_batch_uniques)
        # Among the cells the test uses: a cell without a label is left out anyway.
        used = control_mask | pd.Index(labels).isin(candidates)
        n_excluded = int(((batch_codes < 0) & used).sum())
        if n_excluded > 0:
            _messages.warn(
                "wilcoxon_test",
                f"{n_excluded} cells have a missing '{batch_column}' value and are "
                "excluded from the batch-stratified test.",
            )
        if n_batches < 1:
            raise ValueError(
                f"Batch column '{batch_column}' contains no usable batches."
            )

        # ----- Control cells ordered by batch (contiguous per-batch ranges) -----
        control_idx = np.where(control_mask)[0]
        control_batch = batch_codes[control_idx]
        _ckeep = control_batch >= 0
        control_idx = control_idx[_ckeep]
        control_batch = control_batch[_ckeep]
        _corder = np.argsort(control_batch, kind="stable")
        control_idx_sorted = control_idx[_corder]
        control_batch_sorted = control_batch[_corder]
        _b_arange = np.arange(n_batches)
        ctrl_batch_start = np.searchsorted(control_batch_sorted, _b_arange, side="left")
        ctrl_batch_end = np.searchsorted(control_batch_sorted, _b_arange, side="right")
        control_batch_counts = np.bincount(control_batch, minlength=n_batches)
        batches_with_control = control_batch_counts > 0

        # ----- Perturbation cells grouped into (pert, batch) segments -----
        pert_idx = _group_row_indices(labels, candidates)
        seg_offsets = [0]
        seg_batch: list[int] = []
        pert_ptr = [0]
        all_pert_flat_idx_list = []
        pert_total_batch_counts = np.zeros(n_groups, dtype=np.int64)
        pert_shared_batch_counts = np.zeros(n_groups, dtype=np.int64)
        pert_cells_without_control_batch = np.zeros(n_groups, dtype=np.int64)
        running = 0
        for p_i, label in enumerate(candidates):
            p_cells = pert_idx[label]
            p_b = batch_codes[p_cells]
            _pkeep = p_b >= 0
            p_cells = p_cells[_pkeep]
            p_b = p_b[_pkeep]
            if p_b.size:
                p_batch_counts = np.bincount(p_b, minlength=n_batches)
                p_batches = p_batch_counts > 0
                shared_batches = p_batches & batches_with_control
                pert_total_batch_counts[p_i] = int(p_batches.sum())
                pert_shared_batch_counts[p_i] = int(shared_batches.sum())
                pert_cells_without_control_batch[p_i] = int(
                    p_batch_counts[~batches_with_control].sum()
                )
            _porder = np.argsort(p_b, kind="stable")
            p_cells = p_cells[_porder]
            p_b = p_b[_porder]
            all_pert_flat_idx_list.append(p_cells)
            if p_b.size:
                change = np.where(np.diff(p_b) != 0)[0] + 1
                starts = np.concatenate(([0], change))
                ends = np.concatenate((change, [p_b.size]))
                for st, en in zip(starts, ends):
                    running += int(en - st)
                    seg_batch.append(int(p_b[st]))
                    seg_offsets.append(running)
            pert_ptr.append(len(seg_batch))

        all_pert_flat_idx = (
            np.concatenate(all_pert_flat_idx_list)
            if all_pert_flat_idx_list
            else np.empty(0, dtype=np.int64)
        )
        seg_offsets = np.asarray(seg_offsets, dtype=np.int64)
        seg_batch_arr = np.asarray(seg_batch, dtype=np.int64)
        pert_ptr = np.asarray(pert_ptr, dtype=np.int64)
        untestable_pert_mask = pert_shared_batch_counts == 0
        n_untestable_perts = int(untestable_pert_mask.sum())
        if n_untestable_perts:
            example_idx = np.where(untestable_pert_mask)[0][:5]
            examples = [str(candidates[i]) for i in example_idx]
            _messages.warn(
                "wilcoxon_test",
                f"{n_untestable_perts} perturbation(s) have no batches "
                "containing both perturbation and control cells; stratified "
                "rank statistics for these perturbations will be "
                f"set to NaN. Examples: {examples}",
            )

        # Pooled control cell count per candidate (for LFC/pts, batch-agnostic)

        dtype_checked = False

        # Resume at the first unfinished chunk; iter_matrix_chunks seeks
        # there rather than reading and discarding the completed ones.
        current_chunk = last_completed_chunk + 1
        n_chunks_processed = 0

        def _save_wilcoxon_checkpoint(chunk_idx: int) -> None:
            run.save(
                total_gene_chunks=n_gene_chunks,
                last_gene_chunk=chunk_idx,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            )

        with _create_progress_context(
            n_gene_chunks, "Wilcoxon DE stratified (gene chunks)", verbose,
            initial=current_chunk,
        ) as pbar:
            timer = _PhaseTimer()
            for slc, block in iter_matrix_chunks(
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False, matrix=matrix,
                start_chunk=current_chunk, warn_slow_axis=False,
            ):
                timer.lap("read")
                if not dtype_checked:
                    _check_wilcoxon_input(block)
                    dtype_checked = True

                csr_block = _expressed_rows(block)
                n_chunk_genes = csr_block.shape[1]

                # ----- Pooled control stats (LFC / pts) -----
                control_values = csr_block[control_mask, :]
                control_expr = np.asarray(control_values.getnnz(axis=0)).ravel()
                control_mean = (
                    np.asarray(control_values.mean(axis=0)).ravel()
                    if control_values.nnz
                    else np.zeros(n_chunk_genes, dtype=np.float64)
                )
                control_mean_expm1 = np.expm1(control_mean) + 1e-9
                control_pts = np.divide(
                    control_expr,
                    control_n,
                    out=np.zeros_like(control_expr, dtype=float),
                    where=control_n > 0,
                )

                # ----- Pooled perturbation stats -----
                pert_expr_counts = []
                pert_means = []
                pert_n_cells = []
                for label in candidates:
                    group_values = csr_block[pert_idx[label], :]
                    pert_n_cells.append(group_values.shape[0])
                    pert_expr_counts.append(np.asarray(group_values.getnnz(axis=0)).ravel())
                    group_mean = (
                        np.asarray(group_values.mean(axis=0)).ravel()
                        if group_values.nnz
                        else np.zeros(n_chunk_genes, dtype=np.float64)
                    )
                    pert_means.append(group_mean)

                # ----- Per-condition low-expression filter (pooled) -----
                valid_masks = []
                for idx in range(len(candidates)):
                    group_expr = pert_expr_counts[idx]
                    group_mean = pert_means[idx]
                    total_expr = control_expr + group_expr
                    valid = total_expr >= min_cells_expressed
                    low_both = _low_expr_in_both_mask(
                        pert_expr_counts=group_expr,
                        control_expr_counts=control_expr,
                        pert_mean=group_mean,
                        control_mean=control_mean,
                        n_pert_cells=pert_n_cells[idx],
                        n_control_cells=control_n,
                        min_pct_ctrl=min_pct_ctrl,
                        min_pct_pert=min_pct_pert,
                        min_mean_ctrl=min_mean_ctrl,
                        min_mean_pert=min_mean_pert,
                    )
                    valid_masks.append(valid & ~low_both)

                rank_valid_masks = [
                    np.zeros_like(valid, dtype=bool)
                    if untestable_pert_mask[idx]
                    else valid
                    for idx, valid in enumerate(valid_masks)
                ]


                any_valid = np.zeros(n_chunk_genes, dtype=bool)
                for valid in rank_valid_masks:
                    any_valid |= valid
                valid_gene_indices = np.where(any_valid)[0]
                n_valid_genes = len(valid_gene_indices)

                chunk_u = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_z = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_p = np.full((n_groups, n_chunk_genes), np.nan, dtype=np.float64)
                chunk_effect = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_lfc = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_pts = np.zeros((n_groups, n_chunk_genes), dtype=np.float32)

                if n_valid_genes > 0:
                    all_valid_dense = csr_block[:, valid_gene_indices].toarray()
                    control_dense = all_valid_dense[control_idx_sorted, :]

                    # Pre-sort control non-zeros per (batch, gene).
                    ctrl_flats = []
                    ctrl_starts = np.zeros((n_batches, n_valid_genes), dtype=np.int64)
                    ctrl_nnz = np.zeros((n_batches, n_valid_genes), dtype=np.int64)
                    ctrl_nz = np.zeros((n_batches, n_valid_genes), dtype=np.int64)
                    ctrl_tie = np.zeros((n_batches, n_valid_genes), dtype=np.float64)
                    base = 0
                    for b in range(n_batches):
                        rows = control_dense[ctrl_batch_start[b]:ctrl_batch_end[b], :]
                        if rows.shape[0] == 0:
                            # No control cells in this batch: leave zeros.
                            continue
                        flat_b, off_b, nnz_b, nz_b = _presort_control_nonzeros(rows)
                        tie_b = _compute_ctrl_tie_sums(flat_b, off_b, nnz_b)
                        ctrl_starts[b] = off_b[:-1] + base
                        ctrl_nnz[b] = nnz_b
                        ctrl_nz[b] = nz_b
                        ctrl_tie[b] = tie_b
                        ctrl_flats.append(flat_b)
                        base += flat_b.shape[0]
                    ctrl_flat = (
                        np.concatenate(ctrl_flats)
                        if ctrl_flats
                        else np.empty(0, dtype=np.float64)
                    )

                    all_pert_stacked = all_valid_dense[all_pert_flat_idx, :]
                    valid_masks_2d = np.array(
                        [vm[valid_gene_indices] for vm in rank_valid_masks]
                    )

                    valid_u = np.zeros((n_groups, n_valid_genes), dtype=np.float64)
                    valid_z = np.zeros((n_groups, n_valid_genes), dtype=np.float64)
                    valid_p = np.ones((n_groups, n_valid_genes), dtype=np.float64)
                    valid_effect = np.zeros((n_groups, n_valid_genes), dtype=np.float64)

                    _wilcoxon_stratified_batch_perts_numba(
                        ctrl_flat,
                        ctrl_starts,
                        ctrl_nnz,
                        ctrl_nz,
                        ctrl_tie,
                        all_pert_stacked,
                        seg_offsets,
                        seg_batch_arr,
                        pert_ptr,
                        valid_masks_2d,
                        tie_correct,
                        distribution == "hypergeometric",
                        valid_u,
                        valid_z,
                        valid_p,
                        valid_effect,
                    )

                    chunk_u[:, valid_gene_indices] = valid_u
                    chunk_z[:, valid_gene_indices] = valid_z
                    chunk_p[:, valid_gene_indices] = valid_p
                    chunk_effect[:, valid_gene_indices] = valid_effect

                # ----- LFC / pts (pooled, batch-agnostic) -----
                all_expr = np.array(pert_expr_counts)
                all_means = np.array(pert_means)
                all_n = np.array(pert_n_cells, dtype=np.float64)

                n_col = all_n[:, np.newaxis]
                # pts describes the data, not the comparison, so it is
                # reported for untested genes too -- the only way to see an
                # untested 0%-vs-95% knockdown.
                chunk_pts[:] = np.where(n_col > 0, all_expr / n_col, 0.0).astype(np.float32)

                raw_lfc = np.log2(
                    (np.expm1(all_means) + 1e-9) / control_mean_expm1[np.newaxis, :]
                )

                # Untested genes carry NaN in every column derived from the
                # comparison.  Two masks, because only the rank test is
                # stratified: the test columns follow rank_valid_masks,
                # which also zeroes perturbations sharing no batch with the
                # control, while the pooled logfoldchanges follows the
                # pooled filter alone.
                valid_arr = np.array(valid_masks)
                rank_valid_arr = np.array(rank_valid_masks)
                invalid_arr = ~rank_valid_arr
                chunk_lfc[:] = np.where(valid_arr, raw_lfc, np.nan)
                # A gene whose values are all tied gets a NaN rank test from
                # the kernel; it was not tested either.
                chunk_lfc[np.isnan(chunk_p) & rank_valid_arr] = np.nan
                if invalid_arr.any():
                    chunk_u[invalid_arr] = np.nan
                    chunk_z[invalid_arr] = np.nan
                    chunk_p[invalid_arr] = np.nan
                    chunk_effect[invalid_arr] = np.nan

                timer.lap("compute")
                _write_wilcoxon_chunk(
                    run.file, slc, auc=chunk_effect, u=chunk_u, z=chunk_z, p=chunk_p,
                    lfc=chunk_lfc, pts=chunk_pts, pts_rest=control_pts,
                )

                del csr_block, chunk_u, chunk_z, chunk_p, chunk_effect, chunk_lfc
                del chunk_pts, pert_expr_counts, pert_means
                del pert_n_cells, valid_masks, rank_valid_masks
                del valid_arr, rank_valid_arr, invalid_arr
                if n_valid_genes > 0:
                    del all_valid_dense, control_dense, ctrl_flats, ctrl_flat
                    del ctrl_starts, ctrl_nnz, ctrl_nz, ctrl_tie
                    del all_pert_stacked, valid_u, valid_z, valid_p, valid_effect
                    del valid_masks_2d
                release_freed_memory()

                n_chunks_processed += 1
                pbar.update(1)
                if n_chunks_processed % eff_checkpoint_interval == 0:
                    _save_wilcoxon_checkpoint(current_chunk)
                current_chunk += 1
                timer.lap("write")

            _save_wilcoxon_checkpoint(current_chunk - 1)
            timer.lap("write")
            _messages.vprint(
                verbose, "wilcoxon_test",
                f"{n_chunks_processed} gene chunks: {timer.summary()}",
            )
            logger.info(f"Completed {n_chunks_processed} gene chunks (stratified)")
            if int(verbose) >= 1:
                # Untested pairs are NaN in every test column; counting
                # them at the end (not per chunk) stays right across a
                # resume.
                _valid_gene_counts = _count_tested(run.file["layers/u_statistic"])
                if int(verbose) >= 2:
                    for _gi, _label in enumerate(candidates):
                        _print_de_perturbation_verbose(
                            verbose, _label, int(_valid_gene_counts[_gi]), n_genes
                        )
                _mean = int(_valid_gene_counts.mean()) if n_groups > 0 else 0
                _pct = 100.0 * _mean / n_genes if n_genes else 0
                print(
                    f"[cx] Wilcoxon DE (batch-stratified by '{batch_column}', "
                    f"{n_batches} batches): {n_groups} perturbations complete, "
                    f"mean {_mean}/{n_genes} genes tested ({_pct:.0f}%)"
                )
    finally:
        backed.file.close()

    if int(verbose) >= 1:
        print(f"[cx] wilcoxon_test: Saving \u2192 {output_path}")
    stratified_diagnostics = {
        "stratified_n_batches": int(n_batches),
        "stratified_n_control_batches": int(batches_with_control.sum()),
        "stratified_n_untestable_perturbations": int(n_untestable_perts),
        "stratified_min_shared_batches_per_perturbation": (
            int(pert_shared_batch_counts.min()) if n_groups else 0
        ),
        "stratified_median_shared_batches_per_perturbation": (
            float(np.median(pert_shared_batch_counts)) if n_groups else 0.0
        ),
        "stratified_perturbation_cells_without_control_batch": int(
            pert_cells_without_control_batch.sum()
        ),
    }
    return _finish_result(
        run, output_path, obs=_result_obs(candidates, perturbation_column), method="wilcoxon",
        corr_method=corr_method, scanpy_format=scanpy_format, fingerprint=fingerprint,
        uns=stratified_diagnostics,
    )



def _wilcoxon_budget(
    n_obs: int, n_vars: int, n_groups: int, *, chunk_size: int | None, memory_limit_gb: float | None, name: str,
    verbose: int | bool = False,
) -> tuple[Budget, int]:
    """The call's memory budget, holding its gene chunk, and the chunk:
    ``chunk_size``, or the widest whose cells (dense) and every group's
    results fit its share (:func:`calculate_wilcoxon_chunk_size`) of the
    limit as given (:func:`_given_limit_bytes`): the chunk is part of a
    checkpoint's identity, so it moves neither with crispyx's footprint nor
    with what the job holds when a run is resumed. Only when what the job
    holds leaves less free than that chunk is it chosen again, by the same
    share of what is free, down to the smallest chunk (a checkpoint written
    in the other chunk is then discarded). What X's layout adds is booked
    as it is read (:func:`read_on_fast_axis`)."""
    budget = Budget(memory_limit_gb, name)
    gene_bytes = wilcoxon_gene_bytes(n_obs, n_groups)
    if chunk_size is None:
        chunk_size = calculate_wilcoxon_chunk_size(
            n_obs, n_vars, n_groups=n_groups, available_memory_gb=_given_limit_bytes(memory_limit_gb) / 1e9,
        )
        if min(chunk_size, n_vars) * gene_bytes > budget.left:
            given = chunk_size
            chunk_size = calculate_wilcoxon_chunk_size(
                n_obs, n_vars, n_groups=n_groups, available_memory_gb=max(budget.left, 0.0) / 1e9,
            )
            _messages.vprint(
                verbose, name,
                f"chunk_size={chunk_size} rather than the {given} memory_limit_gb gives, as only "
                f"{_messages.format_bytes(budget.left)} of it is free (a checkpoint in chunks of {given} "
                "genes is not resumed)",
            )
        _messages.vprint(verbose, name, f"chunk_size={chunk_size} (auto)")
    chunk_genes = min(chunk_size, n_vars)
    budget.take(chunk_genes * gene_bytes, f"a chunk of {chunk_genes} genes, its cells dense and every group's results")
    return budget, chunk_size


@accepts_in_memory
def wilcoxon_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | pd.Series | None = None,
    groupby: str | pd.Series | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    batch_column: str | None = None,
    min_cells_expressed: int = 0,
    min_pct_ctrl: float = 0.01,
    min_pct_pert: float = 0.002,
    min_mean_ctrl: float = 0.05,
    min_mean_pert: float = 0.005,
    chunk_size: int | None = None,
    tie_correct: bool = True,
    distribution: Literal["normal", "hypergeometric"] = "normal",
    corr_method: Literal["benjamini-hochberg", "bonferroni"] = "benjamini-hochberg",
    data_name: str | None = None,
    output_path: str | Path | None = None,
    verbose: int | bool = True,
    resume: bool = True,
    checkpoint_interval: int | None = None,
    scanpy_format: bool = False,
    memory_limit_gb: float | None = None,
    force: bool = False,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
) -> RankGenesGroupsResult:
    """Perform a Wilcoxon rank-sum (Mann-Whitney U) test for each gene.

    Input data **must already be library-size normalised and log-transformed**
    (e.g. by :func:`crispyx.pp.normalize_total_log1p`), in a sparse matrix.
    The function operates directly on the provided matrix without additional
    preprocessing. As a safeguard, the first gene chunk read is inspected, and
    a dense matrix or values that look like raw counts (integers, or floats
    that are all whole numbers) raise :class:`ValueError`.

    Parameters
    ----------
    data
        Path to an h5ad file, or a crispyx AnnData / backed anndata.AnnData containing
        normalised, log-transformed data.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    perturbation_column
        Column in `adata.obs` indicating perturbation labels, or the labels
        themselves as a ``pd.Series`` indexed by cell (``obs_names``), e.g.
        shuffled labels for a permutation null, so no relabelled copy of the
        data has to be written. The Series is aligned to ``obs_names`` by
        index, so its order does not matter, but every cell needs a label;
        its ``name`` (default ``"perturbation"``) names the column in the
        result. A different Series is a different call: a result computed
        with one is not reused for another. On a CSR input each call makes a
        temporary CSC copy (see ``format_mismatch_policy``); for many
        shuffles, convert once with :func:`crispyx.pp.convert_to_csc` and pass
        the converted file.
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
    batch_column
        Column in ``adata.obs`` identifying the batch / stratum of each cell
        (e.g. 10x lane / gem-group). When provided, a **batch-stratified**
        (van Elteren) Wilcoxon test is performed: cells are ranked *within each
        batch* separately and the per-stratum rank statistics are combined with
        unit weights (equivalent to summing the Mann-Whitney ``U`` statistics
        across strata). This removes rank inflation caused by batch effects. The
        low-expression filter, log-fold changes and ``pts`` remain pooled across
        all cells; only the rank test is stratified. When ``None`` (default) the
        standard pooled Wilcoxon test is used.
    min_cells_expressed
        Minimum total cells (control + perturbation) expressing a gene for
        testing. Genes below this threshold are untested: ``NaN`` in
        ``score`` / ``pvalue`` / ``logfoldchanges`` and the effect size, with
        ``pts`` / ``pts_rest`` still populated. A gene whose values are all
        tied across both groups (e.g. zero in every cell, with the filters
        off) has no rank test and is untested in the same way; Scanpy
        reports ``score=0``, ``pvalue=1`` for it instead.
    min_pct_ctrl
        Minimum fraction of expressing cells for the *control* side. A gene is
        excluded only when *both* sides are jointly low. Default ``0.01``.
    min_pct_pert
        Minimum fraction of expressing cells for the *perturbed* side.
        Default ``0.002`` (lower than ctrl; induction from near-zero baseline is
        biologically valid). Combined with ``min_mean_pert`` this forms a dual
        condition more robust than pct alone.
    min_mean_ctrl
        Minimum mean log1p expression for the *control* side. Default ``0.05``.
        Excluded genes are written as NaN in ``score`` / ``pvalue`` /
        ``logfoldchanges`` / ``auc``; ``pts`` / ``pts_rest`` remain
        populated. Set to ``0.0`` together with pct thresholds to disable.
    min_mean_pert
        Minimum mean expression for the *perturbed* side. Default ``0.005``.
    chunk_size
        Number of genes to process per chunk (memory vs. speed tradeoff). Smaller
        values stream more, reducing peak memory at the cost of additional I/O.
    tie_correct
        Whether to apply tie correction to the U statistic. Default True for
        more accurate p-values when ties are present in the data. Scanpy's
        default is False: its markers' scores and order are crispyx's with
        ``tie_correct=False``, since correcting for the many tied zeros lifts
        genes that few cells express.
    distribution
        The rank-sum test's null distribution. ``"normal"`` (default) is the
        normal approximation, as in Scanpy. It fails where few cells
        express a gene: almost every value is tied at zero, the count of
        expressing cells that fall in the group is hypergeometric and very
        skewed, and the normal tail is too thin by orders of magnitude (one
        expressing cell of 232 against 3 of 30,000 controls: p 3e-8, against
        a permutation p near 0.01), which makes such genes significant in
        groups of control cells. ``"hypergeometric"`` keeps that count's
        exact distribution in each stratum, with the rank sum given the
        count normal, and comes within a small factor of the permutation
        p-value. It differs from ``"normal"`` only where the count's
        variance, summed over strata, is below 100; ``z_score`` and the AUC
        are the same under both. It needs ``tie_correct=True``.
    corr_method
        Method for p-value correction: "benjamini-hochberg" or "bonferroni".
    data_name
        Custom name for output file. If None, uses "wilcoxon" suffix.
    output_path
        Exact path for the output h5ad file. When provided, ``data_name``
        is ignored.
    verbose
        If True, show a progress bar for gene chunk processing. Requires tqdm.
    resume
        If True (default), continue an interrupted run from its last
        checkpoint, at the first unfinished gene chunk. Only a checkpoint
        from this crispyx version and a call with the same input and
        result-affecting parameters is used; any other is discarded with a
        warning. The resolved ``chunk_size`` is part of the call's identity,
        so pass the same value (or leave both on auto with the same
        ``memory_limit_gb``; without one, the automatic chunk follows the
        memory available). Partial results live in a hidden
        ``.<output name>.resume`` directory until the output is written.
        False, or ``force=True``, starts over.
    checkpoint_interval
        Number of gene chunks between checkpoint saves. If None, auto-determined
        based on dataset size.
    scanpy_format
        If True, write Scanpy-compatible ``uns['rank_genes_groups']`` structure
        in addition to the layer-based storage. Adds ~2-6 seconds of I/O overhead
        for large datasets. Default False for performance.
    memory_limit_gb
        The memory the whole process may use, in GB, as a job's ``--mem``
        (:ref:`choose-memory-limit`); the automatic gene chunk takes at most
        15% of it, the limit as given within the job's allocation, so that a
        resumed run gets the same chunk, unless what the job holds leaves
        less free than that chunk: it then takes 15% of what is free.
        ``None`` (default): the memory available, less a reserve.
    force
        If True, rerun the analysis even when the output h5ad file already
        exists. If False (default), an existing result is loaded instead of
        rerun when it was computed from the same input file (path, size,
        modification time) with the same result-shaping arguments, as
        recorded in its ``uns["crispyx"]``; otherwise it is recomputed.
    format_mismatch_policy
        How to handle a source stored as CSR. The test streams the matrix by
        gene (column) chunks, which on CSR re-reads the *whole* matrix once per
        chunk (a block of cells at a time, so memory holds the chunk and one
        block) -- typically ~100x more I/O than CSC:

        * ``"auto"`` (default): measure the source's read throughput and
          convert only when the re-reads would actually cost more than one
          conversion does -- roughly, a large file on a slow (networked)
          filesystem streamed in many chunks. A file that re-reads in
          milliseconds is streamed as-is, silently. See
          ``crispyx.io.convert.resolve_auto_format_mismatch_policy``.
        * ``"convert"``: always read the source by gene once: into memory as
          CSC when that copy fits half of what the budget leaves after a gene
          chunk (one read, no disk; the ledger lists it), else into a
          temporary CSC file beside ``output_path`` (bounded-memory streaming
          via :func:`crispyx.pp.convert_to_csc`, honouring
          ``memory_limit_gb``), streamed and removed before returning. The
          file needs ~2x the source file's size in free disk space there;
          when that is not available the call falls back to ``"warn"``
          behaviour with a warning naming the shortfall. Run
          ``cx.pp.convert_to_csc`` once instead if several steps will reuse
          the file.
        * ``"warn"``: proceed on the CSR source after one warning that
          quantifies the cost.
        * ``"off"``: proceed silently.

    Returns
    -------
    RankGenesGroupsResult
        Differential expression results. Access results via dict-like interface:
        `result[label].logfoldchanges`, `result[label].auc`,
        `result[label].pvalue`, etc. The h5ad file path is available at
        `result.result_path`.

        The h5ad file holds one row per perturbation: the AUC
        (``U / (n_pert * n_ctrl)``, 0.5 for no shift) in ``X`` and the layers
        ``z_score``, ``pvalue``, ``pvalue_adj``, ``logfoldchanges``,
        ``u_statistic`` and ``pts``. ``pts_rest``
        describes the control arm, so it is the per-gene column
        ``var["pts_rest"]``; with ``control_label="rest"`` the rest differs by
        group, so it is the layer ``pts_rest``. ``obs["n_genes_tested"]``
        counts the genes each perturbation was tested on, after the filters.

    Notes
    -----
    **Differences from** ``scanpy.tl.rank_genes_groups(method="wilcoxon")``.
    Scanpy tests every gene; crispyx applies four low-expression filters by
    default (``min_pct_ctrl=0.01``, ``min_pct_pert=0.002``,
    ``min_mean_ctrl=0.05``, ``min_mean_pert=0.005``) and reports the genes
    they exclude as untested (``NaN``), which also keeps them out of the
    multiple-testing correction. ``obs["n_genes_tested"]`` says how many
    genes each comparison kept. Setting all four to ``0`` tests Scanpy's gene
    set; a gene whose values are all tied is still untested here, where
    Scanpy reports ``score=0``, ``pvalue=1``.

    The rank test itself runs in a numba ``prange`` kernel over perturbations
    and uses every CPU the process is allowed to run on; there is no separate
    worker-count parameter.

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
    >>> result = cx.wilcoxon_test(
    ...     "normalized.h5ad", perturbation_column="perturbation", output_path="wilcoxon.h5ad",
    ... )
    >>> aars = result["AARS"]
    >>> aars.genes[(aars.pvalue_adj < 0.05) & (aars.auc > 0.5)]  # higher in AARS's cells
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
        fn_name="wilcoxon_test",
    )
    validate_format_mismatch_policy(format_mismatch_policy)
    if distribution not in ("normal", "hypergeometric"):
        raise ValueError(f"wilcoxon_test: distribution must be 'normal' or 'hypergeometric', got {distribution!r}")
    if distribution == "hypergeometric" and not tie_correct:
        raise ValueError("wilcoxon_test: distribution='hypergeometric' conditions on the ties; it needs tie_correct=True")
    if control_label == REST and (batch_column is not None or distribution != "normal"):
        raise ValueError("wilcoxon_test: reference='rest' takes neither batch_column nor distribution='hypergeometric'")

    path, output_path, fingerprint, reused = _start(
        data, call_args, method="wilcoxon",
        suffix="wilcoxon_stratified" if batch_column is not None else None, data_name=data_name, output_path=output_path,
        perturbation_column=perturbation_column, control_label=control_label, force=force, verbose=verbose,
    )
    if reused is not None:
        return reused
    resume = resume and not force
    given_labels = perturbation_column if isinstance(perturbation_column, pd.Series) else None
    if given_labels is not None:
        perturbation_column = "perturbation" if given_labels.name is None else str(given_labels.name)

    backed = read_backed(path)
    try:
        gene_symbols = ensure_gene_symbol_column(backed, gene_name_column)
        if given_labels is None and perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        if batch_column is not None and batch_column not in backed.obs.columns:
            raise KeyError(
                f"Batch column '{batch_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        labels = (
            label_strings(backed.obs[perturbation_column]) if given_labels is None
            else label_strings(cell_labels(backed.obs, given_labels)[0])
        )
        if control_label != REST:
            control_label = resolve_control_label(labels, control_label)
        n_genes = backed.n_vars
        candidates = perturbation_candidates(labels, control_label, perturbations)
        if control_label == REST:
            _check_rest_labels(labels)
        elif not (labels == control_label).any():
            raise ValueError("Control group contains no cells")
        # Memory-efficient validation: avoid creating per-group bool masks (n_groups × n_cells
        # memory, e.g. 18K groups × 3.4M cells = 62 GB for Huang-HCT116). Instead use
        # np.unique to get the set of observed labels in a single O(n_cells) pass.
        _observed_labels = set(np.unique(labels).tolist())
        _missing_perts = [lbl for lbl in candidates if lbl not in _observed_labels]
        if _missing_perts:
            raise ValueError(
                f"Perturbation(s) {_missing_perts[:3]}"
                f"{'...' if len(_missing_perts) > 3 else ''} contain no cells"
            )
        
        budget, chunk_size = _wilcoxon_budget(
            backed.n_obs, backed.n_vars, len(candidates), chunk_size=chunk_size, memory_limit_gb=memory_limit_gb,
            name="wilcoxon_test", verbose=verbose,
        )
    finally:
        backed.file.close()

    n_groups = len(candidates)

    # Determine output path and checkpoint path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_suffix(".progress.json")

    if n_groups == 0:
        # An explicit empty selection: the empty result, with no pass over X
        # (``var["pts_rest"]`` is NaN, since the controls were not read).
        run = _wilcoxon_resumable_result(
            output_path, checkpoint_path, candidates=[], gene_symbols=gene_symbols,
            perturbation_column=perturbation_column, control_label=control_label, tie_correct=tie_correct,
            corr_method=corr_method, resume=False, fingerprint=_checkpoint_fingerprint(fingerprint),
            chunk_size=chunk_size or 1, batch_column=batch_column, distribution=distribution,
        )
        if control_label != REST:  # the rest's pts_rest is an (empty) layer
            run.file["var/pts_rest"][...] = np.nan
        return _finish_result(
            run, output_path, obs=_result_obs([], perturbation_column), method="wilcoxon",
            corr_method=corr_method, scanpy_format=scanpy_format, fingerprint=fingerprint,
        )

    # =========================================================================
    # Dispatch. Every path streams gene chunks (axis=1), which on a CSR source
    # re-reads the whole matrix once per chunk; read_on_fast_axis resolves
    # that per format_mismatch_policy (by default a CSC copy, in memory when
    # it fits the budget, else a temporary file beside the output) before any
    # X access, and books what it holds.
    # =========================================================================
    with read_on_fast_axis(
        path, axis=1, policy=format_mismatch_policy, fn_name="wilcoxon_test",
        scratch_dir=output_path.parent, chunk_size=chunk_size, budget=budget,
        memory_limit_gb=memory_limit_gb, verbose=verbose, resumable=resume and checkpoint_path.exists(),
    ) as (stream_path, by_gene):
        budget.report(verbose)
        _messages.print_disk_estimate(verbose, "wilcoxon_test", warn_if_disk_space_low(
            _result_disk_bytes(
                n_groups, n_genes, _wilcoxon_matrices(control_label == REST), method="wilcoxon",
                scanpy_format=scanpy_format, chunks=_column_block_chunks(n_groups, n_genes, chunk_size),
            ),
            output_path, context="wilcoxon_test",
        ))
        common = dict(
            gene_symbols=gene_symbols, perturbation_column=perturbation_column, labels=labels,
            candidates=candidates, n_genes=n_genes, chunk_size=chunk_size,
            min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl, min_pct_pert=min_pct_pert,
            min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert, tie_correct=tie_correct,
            corr_method=corr_method, output_path=output_path, checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval, scanpy_format=scanpy_format, verbose=verbose,
            resume=resume, fingerprint=fingerprint, matrix=by_gene,
        )
        if control_label == REST:
            return _wilcoxon_test_rest(stream_path, **common)
        # Batch-stratified (van Elteren): rank statistics are computed
        # within-batch and combined.
        if batch_column is not None:
            return _wilcoxon_test_stratified(
                stream_path, control_label=control_label, batch_column=batch_column,
                distribution=distribution, **common,
            )
        return _wilcoxon_test_standard(
            stream_path, control_label=control_label, distribution=distribution, **common,
        )


def _wilcoxon_test_rest(
    path: Path,
    *,
    gene_symbols,
    perturbation_column: str,
    labels: np.ndarray,
    candidates: list[str],
    n_genes: int,
    chunk_size: int,
    min_cells_expressed: int,
    min_pct_ctrl: float,
    min_pct_pert: float,
    min_mean_ctrl: float,
    min_mean_pert: float,
    tie_correct: bool,
    corr_method: str,
    output_path: Path,
    checkpoint_path: Path,
    checkpoint_interval: int | None,
    scanpy_format: bool,
    verbose: int | bool,
    resume: bool,
    fingerprint: dict,
    matrix=None,
) -> RankGenesGroupsResult:
    """Each group against every other labelled cell (``reference="rest"``).

    One ranking of the labelled cells per gene gives every group's rank sum
    at once (``U = R - n(n+1)/2``), so a gene chunk costs one sort of its
    non-zeros whatever the number of groups. Written and resumed per gene
    chunk as :func:`_wilcoxon_test_standard` is; the rest's detection rate
    differs by group, so ``pts_rest`` is a layer.
    """
    n_groups = len(candidates)
    labelled = labels != UNLABELLED
    codes = pd.Index(candidates).get_indexer(labels[labelled]).astype(np.int64, copy=False)  # -1: in no tested group
    n_cells = codes.size
    group_n = np.bincount(codes[codes >= 0], minlength=n_groups).astype(np.float64)[:, None]
    rest_n = n_cells - group_n
    groups = group_indicator(codes, n_groups)
    n_gene_chunks = -(-n_genes // chunk_size)
    interval = _get_checkpoint_interval(n_gene_chunks, checkpoint_interval)
    run = _wilcoxon_resumable_result(
        output_path, checkpoint_path, candidates=candidates, gene_symbols=gene_symbols,
        perturbation_column=perturbation_column, control_label=REST, tie_correct=tie_correct,
        corr_method=corr_method, resume=resume,
        fingerprint=_checkpoint_fingerprint(fingerprint, path="rest", chunk_size=int(chunk_size)),
        chunk_size=chunk_size,
    )
    current = run.progress.get("last_gene_chunk", -1) + 1

    def save(chunk: int) -> None:
        run.save(total_gene_chunks=n_gene_chunks, last_gene_chunk=chunk,
                 timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))

    backed = read_backed(path)
    try:
        dtype_checked = False  # the first chunk this call reads, resumed or not
        with _create_progress_context(n_gene_chunks, "Wilcoxon DE vs rest (gene chunks)", verbose,
                                      initial=current) as bar:
            for slc, block in iter_matrix_chunks(
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False, matrix=matrix,
                start_chunk=current, warn_slow_axis=False,
            ):
                if not dtype_checked:
                    _check_wilcoxon_input(block)
                    dtype_checked = True
                block = sp.csc_matrix(block)
                if not labelled.all():
                    block = block[labelled]
                expressed = block.copy()
                expressed.data = (expressed.data != 0).astype(np.float64)
                group_sum = np.asarray((groups @ block).todense())
                group_expr = np.asarray((groups @ expressed).todense())
                rest_expr = np.asarray(expressed.sum(axis=0)) - group_expr
                # Exactly 0 where no cell of the rest expresses the gene, not a rounding residue.
                rest_sum = np.where(rest_expr > 0, np.ones(n_cells) @ block - group_sum, 0.0)

                rank_sums = np.zeros((n_groups, block.shape[1]))
                ties = np.zeros(block.shape[1])
                _rank_sums_by_group_csc(block.indptr, block.indices, block.data, codes,
                                        group_n.ravel(), rank_sums, ties)
                with np.errstate(divide="ignore", invalid="ignore"):
                    group_mean, rest_mean = group_sum / group_n, rest_sum / rest_n
                    u = rank_sums - group_n * (group_n + 1) / 2
                    correction = 1 - ties / (float(n_cells) ** 3 - n_cells) if tie_correct else 1.0
                    std = np.sqrt(correction * group_n * rest_n * (n_cells + 1) / 12)
                    z = (u - group_n * rest_n / 2) / std
                    auc = u / (group_n * rest_n)
                    lfc = np.log2((np.expm1(group_mean) + 1e-9) / (np.expm1(rest_mean) + 1e-9))
                # A gene whose values all tie has no rank test, as in the control path.
                all_tied = ties >= float(n_cells) ** 3 - n_cells
                tested = ~all_tied & (std > 0) & (group_expr + rest_expr >= min_cells_expressed)
                for g in range(n_groups):
                    tested[g] &= ~_low_expr_in_both_mask(
                        pert_expr_counts=group_expr[g], control_expr_counts=rest_expr[g],
                        pert_mean=group_mean[g], control_mean=rest_mean[g],
                        n_pert_cells=int(group_n[g, 0]), n_control_cells=int(rest_n[g, 0]),
                        min_pct_ctrl=min_pct_ctrl, min_pct_pert=min_pct_pert,
                        min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert,
                    )
                auc, u, z, p, lfc = (
                    np.where(tested, values, np.nan) for values in (auc, u, z, 2 * norm.sf(np.abs(z)), lfc)
                )
                _write_wilcoxon_chunk(
                    run.file, slc, auc=auc, u=u, z=z, p=p, lfc=lfc,
                    pts=group_expr / group_n, pts_rest=rest_expr / np.maximum(rest_n, 1),
                )
                bar.update(1)
                if (current + 1) % interval == 0:
                    save(current)
                current += 1
            save(current - 1)
    finally:
        backed.file.close()

    _messages.print_saving(verbose, "wilcoxon_test", output_path)
    return _finish_result(
        run, output_path, obs=_result_obs(candidates, perturbation_column), method="wilcoxon",
        corr_method=corr_method, scanpy_format=scanpy_format, fingerprint=fingerprint,
    )


def _wilcoxon_test_standard(
    path: Path,
    *,
    gene_symbols,
    perturbation_column: str,
    labels: np.ndarray,
    control_label: str,
    candidates: list[str],
    n_genes: int,
    chunk_size: int,
    min_cells_expressed: int,
    min_pct_ctrl: float,
    min_pct_pert: float,
    min_mean_ctrl: float,
    min_mean_pert: float,
    tie_correct: bool,
    distribution: str,
    corr_method: str,
    output_path: Path,
    checkpoint_path: Path,
    checkpoint_interval: int | None,
    scanpy_format: bool,
    verbose: int | bool,
    resume: bool,
    fingerprint: dict,
    matrix=None,
) -> RankGenesGroupsResult:
    """Single-pass pooled Wilcoxon test over gene chunks.

    Each gene chunk's results for every group are written into the result
    file beside the output as the chunk finishes (a :class:`ResumableRun`, so
    an interrupted run resumes at its first unfinished gene chunk); memory
    holds one chunk, never the whole result.
    """
    n_groups = len(candidates)

    # Determine checkpoint interval (number of gene chunks between saves)
    n_gene_chunks = (n_genes + chunk_size - 1) // chunk_size
    eff_checkpoint_interval = _get_checkpoint_interval(n_gene_chunks, checkpoint_interval)

    run = _wilcoxon_resumable_result(
        output_path, checkpoint_path, candidates=candidates, gene_symbols=gene_symbols,
        perturbation_column=perturbation_column, control_label=control_label,
        tie_correct=tie_correct, corr_method=corr_method, resume=resume, distribution=distribution,
        fingerprint=_checkpoint_fingerprint(fingerprint, path="standard", chunk_size=int(chunk_size)),
        chunk_size=chunk_size,
    )
    last_completed_chunk = run.progress.get("last_gene_chunk", -1)
    if run.resumed:
        _messages.vprint(verbose, "wilcoxon_test", f"Resuming at gene chunk {last_completed_chunk + 1}/{n_gene_chunks}")

    backed = read_backed(path)
    try:
        control_mask = labels == control_label
        control_n = int(control_mask.sum())
        # Precompute integer row indices (faster than boolean indexing
        # on the dense block: O(n_pert) vs O(n_cells) per group)
        control_idx = np.where(control_mask)[0]
        pert_idx = _group_row_indices(labels, candidates)

        # Pre-build flat perturbation indices and row offsets once
        # (avoids rebuilding inside the per-chunk stacking loop).
        all_pert_flat_idx = np.concatenate([pert_idx[label] for label in candidates] or [np.empty(0, dtype=np.intp)])
        pert_row_offsets = np.zeros(n_groups + 1, dtype=np.int64)
        for idx, label in enumerate(candidates):
            pert_row_offsets[idx + 1] = pert_row_offsets[idx] + len(pert_idx[label])

        dtype_checked = False

        # Resume at the first unfinished chunk; iter_matrix_chunks seeks
        # there rather than reading and discarding the completed ones.
        current_chunk = last_completed_chunk + 1
        n_chunks_processed = 0

        def _save_wilcoxon_checkpoint(chunk_idx: int) -> None:
            run.save(
                total_gene_chunks=n_gene_chunks,
                last_gene_chunk=chunk_idx,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            )

        with _create_progress_context(
            n_gene_chunks, "Wilcoxon DE (gene chunks)", verbose,
            initial=current_chunk,
        ) as pbar:
            timer = _PhaseTimer()
            for slc, block in iter_matrix_chunks(
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False, matrix=matrix,
                start_chunk=current_chunk, warn_slow_axis=False,
            ):
                timer.lap("read")
                if not dtype_checked:
                    _check_wilcoxon_input(block)
                    dtype_checked = True

                csr_block = _expressed_rows(block)
                n_chunk_genes = csr_block.shape[1]

                # ===== OPTIMIZED BATCH PROCESSING =====
                # 1. Extract control and perturbation data once
                control_values = csr_block[control_mask, :]
                control_expr = np.asarray(control_values.getnnz(axis=0)).ravel()
                control_mean = (
                    np.asarray(control_values.mean(axis=0)).ravel()
                    if control_values.nnz
                    else np.zeros(n_chunk_genes, dtype=np.float64)
                )
                control_mean_expm1 = np.expm1(control_mean) + 1e-9
                control_pts = np.divide(
                    control_expr,
                    control_n,
                    out=np.zeros_like(control_expr, dtype=float),
                    where=control_n > 0,
                )

                # 2. Pre-compute perturbation expression counts
                pert_expr_counts = []
                pert_means = []
                pert_n_cells = []
                for label in candidates:
                    group_values = csr_block[pert_idx[label], :]
                    n_pert_cells = group_values.shape[0]
                    pert_n_cells.append(n_pert_cells)
                    group_expr = np.asarray(group_values.getnnz(axis=0)).ravel()
                    pert_expr_counts.append(group_expr)
                    group_mean = (
                        np.asarray(group_values.mean(axis=0)).ravel()
                        if group_values.nnz
                        else np.zeros(n_chunk_genes, dtype=np.float64)
                    )
                    pert_means.append(group_mean)

                # 3. Determine valid genes per perturbation using the
                # shared per-condition low-expression filter (drop genes
                # that are jointly low in BOTH groups by both pct and mean).
                valid_masks = []
                for idx in range(len(candidates)):
                    group_expr = pert_expr_counts[idx]
                    group_mean = pert_means[idx]
                    total_expr = control_expr + group_expr
                    valid = total_expr >= min_cells_expressed
                    low_both = _low_expr_in_both_mask(
                        pert_expr_counts=group_expr,
                        control_expr_counts=control_expr,
                        pert_mean=group_mean,
                        control_mean=control_mean,
                        n_pert_cells=pert_n_cells[idx],
                        n_control_cells=control_n,
                        min_pct_ctrl=min_pct_ctrl,
                        min_pct_pert=min_pct_pert,
                        min_mean_ctrl=min_mean_ctrl,
                        min_mean_pert=min_mean_pert,
                    )
                    valid_masks.append(valid & ~low_both)

                # Accumulate per-perturbation valid gene counts for verbose output

                # 4. Find union of all valid genes (to minimize dense conversion)
                any_valid = np.zeros(n_chunk_genes, dtype=bool)
                for valid in valid_masks:
                    any_valid |= valid
                valid_gene_indices = np.where(any_valid)[0]
                n_valid_genes = len(valid_gene_indices)

                # 5. Initialize output arrays for this chunk
                chunk_u = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_z = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_p = np.full((n_groups, n_chunk_genes), np.nan, dtype=np.float64)
                chunk_effect = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_lfc = np.zeros((n_groups, n_chunk_genes), dtype=np.float64)
                chunk_pts = np.zeros((n_groups, n_chunk_genes), dtype=np.float32)

                if n_valid_genes > 0:
                    # 6. Convert valid-gene block to dense ONCE for all cells,
                    # then use integer indexing per group (O(n_pert) vs
                    # O(n_cells) for boolean masks on large arrays).
                    # Keep native dtype (float32 for typical h5ad) to halve
                    # working-set memory, consistent with Scanpy's wilcoxon.
                    # ctrl_sorted_flat is always float64 inside _presort_control_nonzeros.
                    all_valid_dense = csr_block[:, valid_gene_indices].toarray()
                    control_dense = all_valid_dense[control_idx, :]

                    # Pre-sort control non-zeros once per chunk (~14x
                    # speedup: avoids redundant sort across all groups)
                    ctrl_sorted_flat, ctrl_offsets, ctrl_n_nz, ctrl_n_z = \
                        _presort_control_nonzeros(control_dense)
                    ctrl_tie_sums = _compute_ctrl_tie_sums(
                        ctrl_sorted_flat, ctrl_offsets, ctrl_n_nz
                    )
                        
                    # 7. Pre-allocate output arrays for valid genes
                    valid_u = np.zeros((n_groups, n_valid_genes), dtype=np.float64)
                    valid_z = np.zeros((n_groups, n_valid_genes), dtype=np.float64)
                    valid_p = np.ones((n_groups, n_valid_genes), dtype=np.float64)
                    valid_effect = np.zeros((n_groups, n_valid_genes), dtype=np.float64)

                    # 8. Stack all pert dense matrices and call batched kernel.
                    # Single prange(n_perts) replaces n_perts serial kernel
                    # launches, eliminating the ~25ms prange thread-pool startup
                    # overhead per call (~50x speedup on kernel time).
                    # Vectorised: single fancy-index replaces n_groups-iteration loop.
                    all_pert_stacked = all_valid_dense[all_pert_flat_idx, :]
                    valid_masks_2d = np.array([vm[valid_gene_indices] for vm in valid_masks])

                    _wilcoxon_batch_perts_presorted_numba(
                        control_dense,
                        ctrl_sorted_flat,
                        ctrl_offsets,
                        ctrl_n_nz,
                        ctrl_n_z,
                        ctrl_tie_sums,
                        all_pert_stacked,
                        pert_row_offsets,
                        valid_masks_2d,
                        tie_correct,
                        distribution == "hypergeometric",
                        _ZERO_PARTITION_THRESHOLD,
                        valid_u,
                        valid_z,
                        valid_p,
                        valid_effect,
                    )
                        
                    # 9. Map results back to full chunk gene indices
                    # Vectorised: single 2-D fancy-index write per array
                    # replaces n_groups Python-loop iterations.
                    chunk_u[:, valid_gene_indices] = valid_u
                    chunk_z[:, valid_gene_indices] = valid_z
                    chunk_p[:, valid_gene_indices] = valid_p
                    chunk_effect[:, valid_gene_indices] = valid_effect

                # 10. Compute LFC and pts — batch vectorised
                # (replaces n_groups Python-loop iterations)
                all_expr = np.array(pert_expr_counts)         # (n_groups, n_chunk_genes)
                all_means = np.array(pert_means)              # (n_groups, n_chunk_genes)
                all_n = np.array(pert_n_cells, dtype=np.float64)  # (n_groups,)
                valid_arr = np.array(valid_masks)             # (n_groups, n_chunk_genes)

                n_col = all_n[:, np.newaxis]                  # (n_groups, 1)
                # pts describes the data, not the comparison, so it is
                # reported for untested genes too -- the only way to see an
                # untested 0%-vs-95% knockdown.
                chunk_pts[:] = np.where(n_col > 0, all_expr / n_col, 0.0).astype(np.float32)

                raw_lfc = np.log2(
                    (np.expm1(all_means) + 1e-9) / control_mean_expm1[np.newaxis, :]
                )

                # Untested genes carry NaN in every column derived from the
                # comparison.  Masked after the block write: the kernel
                # leaves its defaults in the columns it skips, and a gene
                # excluded here may be tested for another perturbation.
                invalid_arr = ~valid_arr
                # A gene whose values are all tied gets a NaN rank test from
                # the kernel; it was not tested either.
                chunk_lfc[:] = np.where(valid_arr & ~np.isnan(chunk_p), raw_lfc, np.nan)
                if invalid_arr.any():
                    chunk_u[invalid_arr] = np.nan
                    chunk_z[invalid_arr] = np.nan
                    chunk_p[invalid_arr] = np.nan
                    chunk_effect[invalid_arr] = np.nan

                # 13. Write the chunk's columns into the result file
                timer.lap("compute")
                _write_wilcoxon_chunk(
                    run.file, slc, auc=chunk_effect, u=chunk_u, z=chunk_z, p=chunk_p,
                    lfc=chunk_lfc, pts=chunk_pts, pts_rest=control_pts,
                )
                    
                # Release transient chunk arrays and return freed pages to OS
                # (prevents glibc arena fragmentation across many gene chunks)
                del csr_block, chunk_u, chunk_z, chunk_p, chunk_effect, chunk_lfc
                del chunk_pts, pert_expr_counts, pert_means
                del pert_n_cells, valid_masks, valid_arr, invalid_arr
                if n_valid_genes > 0:
                    del all_valid_dense, control_dense
                    del ctrl_sorted_flat, ctrl_offsets, ctrl_n_nz, ctrl_n_z, ctrl_tie_sums
                    del all_pert_stacked, valid_u, valid_z, valid_p, valid_effect
                    del valid_masks_2d
                release_freed_memory()

                # Update progress and checkpoint
                n_chunks_processed += 1
                pbar.update(1)
                if n_chunks_processed % eff_checkpoint_interval == 0:
                    _save_wilcoxon_checkpoint(current_chunk)
                current_chunk += 1
                timer.lap("write")
                
            # Final checkpoint
            _save_wilcoxon_checkpoint(current_chunk - 1)
            timer.lap("write")
            _messages.vprint(
                verbose, "wilcoxon_test",
                f"{n_chunks_processed} gene chunks: {timer.summary()}",
            )
            logger.info(f"Completed {n_chunks_processed} gene chunks")
            if int(verbose) >= 1:
                # Untested pairs are NaN in every test column; counting them
                # at the end (not per chunk) stays right across a resume.
                _valid_gene_counts = _count_tested(run.file["layers/u_statistic"])
                if int(verbose) >= 2:
                    for _gi, _label in enumerate(candidates):
                        _print_de_perturbation_verbose(verbose, _label, int(_valid_gene_counts[_gi]), n_genes)
                _mean = int(_valid_gene_counts.mean()) if n_groups > 0 else 0
                _pct = 100.0 * _mean / n_genes if n_genes else 0
                print(f"[cx] Wilcoxon DE: {n_groups} perturbations complete, mean {_mean}/{n_genes} genes tested ({_pct:.0f}%)")
    finally:
        backed.file.close()

    if int(verbose) >= 1:
        print(f"[cx] wilcoxon_test: Saving \u2192 {output_path}")
    return _finish_result(
        run, output_path, obs=_result_obs(candidates, perturbation_column), method="wilcoxon",
        corr_method=corr_method, scanpy_format=scanpy_format, fingerprint=fingerprint,
    )


def _estimate_shape_for_wilcoxon_test(
    path: Path,
    *,
    perturbation_column: str | pd.Series | None = None,
    groupby: str | pd.Series | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
    batch_column: str | None = None,
    format_mismatch_policy: str = "auto",
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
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
    validate_format_mismatch_policy(format_mismatch_policy)
    backed = read_backed(path)
    try:
        labels = (
            label_strings(cell_labels(backed.obs, perturbation_column)[0])
            if isinstance(perturbation_column, pd.Series)
            else label_strings(backed.obs[perturbation_column])
        )
        if control_label != REST:
            control_label = resolve_control_label(labels, control_label)
        candidates = perturbation_candidates(labels, control_label, perturbations)
        n_genes = backed.n_vars
        # The budget and chunk the real call sizes, so the scratch decision
        # below sees the chunk count it streams and the memory it has left.
        budget, chunk_size = _wilcoxon_budget(
            backed.n_obs, backed.n_vars, len(candidates), chunk_size=chunk_size, memory_limit_gb=memory_limit_gb,
            name="estimate_disk_usage",
        )
    finally:
        backed.file.close()
    estimate = {"output": _result_disk_bytes(
        len(candidates), n_genes, _wilcoxon_matrices(control_label == REST), method="wilcoxon",
        scanpy_format=scanpy_format, chunks=_column_block_chunks(len(candidates), n_genes, chunk_size),
    )}
    # A CSR source may first be converted to a CSC copy, beside the output
    # unless it fits the budget; scratch_copy_bytes decides as the run does.
    scratch = scratch_copy_bytes(
        path, axis=1, policy=format_mismatch_policy, chunk_size=chunk_size, budget=budget
    )
    if scratch is not None:
        estimate["scratch"] = scratch
    return estimate
