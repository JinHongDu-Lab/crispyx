"""LFC shrinkage with apeGLM's Cauchy prior, on a result file or on arrays."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
from anndata.io import read_elem, write_elem
from numpy.typing import ArrayLike

from .._core import messages as _messages
from .._core.budget import (
    _resolve_memory_limit_bytes,
    drop_file_cache,
    drop_read_cache,
    estimate_bytes,
    warn_if_disk_space_low,
)
from .._core.checkpoint import KEY as _PROVENANCE_KEY
from .._core.checkpoint import _create_unfilled_array, _row_blocks
from .._core.grouping import label_strings
from ..io.backed import AnnData, _refuse_overwriting_input, read_backed, resolve_data_path
from ..io.convert import _replace_on_success
from ..io.stream import read_matrix_rows
from .driver import _group_row_indices
from .glm import (
    _MIN_PRIOR_VAR,
    _apeglm_prior_scale_from_blocks,
    _estimate_apeglm_prior_scale,
    cauchy_map,
    shrink_lfc_apeglm,
)
from .result import (
    RankGenesGroupsResult,
    _counts_path_entries,
    _counts_path_entry,
    _h5_index,
    _input_paths,
    _recorded_counts_identity,
    _recorded_counts_path,
    _size_and_mtime,
    _uns_value,
)
from .size_factors import _library_size_factors

logger = logging.getLogger(__name__)


def _write_var_column(handle: h5py.File, name: str, values: np.ndarray | None) -> None:
    """Write, replace or (``values`` None) remove column ``name`` of an open
    h5ad file's ``var``."""
    var = handle["var"]
    if name in var:
        del var[name]
    order = [c.decode() if isinstance(c, bytes) else str(c) for c in var.attrs.get("column-order", [])]
    order = [c for c in order if c != name]
    if values is not None:
        write_elem(var, name, np.asarray(values))
        order.append(name)
    var.attrs["column-order"] = np.array(order, dtype=h5py.string_dtype())


def shrink_lfc(
    data: str | Path | AnnData | ad.AnnData,
    *,
    data_name: str | None = None,
    output_path: str | Path | None = None,
    method: Literal["stats", "full"] = "stats",
    prior_scale_mode: Literal["global", "per_comparison"] = "global",
    min_mu: float = 0.0,
    n_jobs: int = -1,
    profiling: bool = False,
    memory_limit_gb: float | None = None,
    exclude: "ArrayLike | sp.spmatrix | None" = None,
    floor: ArrayLike | None = None,
    centre: Literal["zero", "pooled"] = "zero",
    n_cells: ArrayLike | None = None,
    verbose: int | bool = True,
) -> RankGenesGroupsResult:
    """Apply apeGLM log-fold change shrinkage to existing NB-GLM results.
    
    This function applies apeGLM shrinkage using a Cauchy prior on the LFC
    coefficient. Two methods are available:
    
    - **stats** (default, recommended): Uses pre-computed MLE LFC and SE from
      the h5ad file, with each posterior mode in closed form. Reads no
      counts, and maintains consistency with stored MLE coefficients.
    - **full**: Re-loads the original counts and refits each gene's NB-GLM
      under the prior: a Newton fit from the MLE, in one numba kernel, a
      gene per thread (``crispyx.de.kernels._apeglm_map``). May produce
      different results from stored MLE for lowly expressed genes due to
      min_mu clamping differences in the likelihood.
    
    .. note::
        The "stats" method is recommended because the NB-GLM fit floors its
        means at ``min_mu`` (``uns["min_mu"]``: 0.5 for pseudo-bulk and bulk,
        1e-6 for single cells by default), which affects the stored MLE
        coefficients. The "full" method re-evaluates the likelihood without
        this constraint, potentially finding different optima for lowly expressed
        genes. The "stats" method preserves shrinkage direction (always toward
        zero) by working directly with the stored statistics.
    
    This enables separating the base NB-GLM fitting from shrinkage for:
    - Benchmarking: measure base fitting and shrinkage times separately
    - Flexibility: apply shrinkage to existing results
    - Speed: use stats method for production
    
    Parameters
    ----------
    data
        Path to an h5ad file, or a crispyx AnnData / backed anndata.AnnData containing
        NB-GLM results from `nb_glm_test`. Must have required layers and
        metadata in `uns`.
    data_name
        Name of the output file, beside the input. If None, appends "_shrunk"
        to the input's name.
    output_path
        Exact path for the output h5ad file. When provided, ``data_name`` is
        ignored.
    method
        Shrinkage method to use:
        
        - ``"stats"`` (default): Fast vectorized shrinkage using pre-computed
          MLE statistics: each entry's posterior mode in closed form, as
          :func:`~crispyx.tl.shrink_lfc_arrays`. Reads no counts, and
          maintains consistency with stored MLE coefficients.
        - ``"full"``: Re-loads the original counts (the controls once, then
          each perturbation's cells) and refits every gene's NB-GLM under the
          prior: a Newton fit from the MLE, in one numba kernel, a gene per
          thread (``crispyx.de.kernels._apeglm_map``). Note: May produce
          different results for lowly expressed genes due to min_mu clamping
          differences. Use "stats" for consistent shrinkage behavior. The
          refit's design is ``~ perturbation``, so a result fitted with
          ``covariates`` is refused
          (``nb_glm_test(..., lfc_shrinkage_type="apeglm")`` shrinks on the
          design with them), as is one computed from an in-memory AnnData,
          which names no file of counts. The counts are found by the path
          the result records relative to its folder, or else by their
          absolute path, and must have the size and modification time it
          records: counts moved, copied or written again since raise a
          :class:`FileNotFoundError`, and a result written before crispyx
          0.3.0, which records neither, a :class:`ValueError`.
    prior_scale_mode
        How to estimate the Cauchy prior scale parameter:
        
        - ``"global"`` (default): Estimate prior scale once from all 
          perturbations' MLE LFCs. Faster and often more stable.
        - ``"per_comparison"``: Estimate prior scale separately for each
          perturbation vs control comparison. Matches PyDESeq2's behavior
          exactly. Use for benchmarking to demonstrate parity.
    min_mu
        Minimum mean threshold for shrinkage likelihood evaluation. Default: 0.0
        (no clamping), matching PyDESeq2's lfc_shrink which omits min_mu entirely.
        PyDESeq2 uses min_mu=0.5 for NB-GLM fitting but does NOT pass min_mu to
        the shrinkage optimizer. This is intentional: the MLE coefficients represent
        the best fit, and shrinkage should evaluate the same likelihood surface.
    n_jobs
        Threads for the per-gene refits (only used when method="full"), one
        gene per thread. Default -1 uses all available cores.
    profiling
        If True, enable timing and memory profiling. When enabled, stores
        profiling data in `adata.uns["profiling"]` with fields:
        - `shrinkage_seconds`: Time for lfcShrink operation
        - `shrinkage_peak_memory_mb`: Peak memory during shrinkage
        - `profiling_enabled`: True
        When False (default), `adata.uns["profiling"]` is set to "NA".
    memory_limit_gb
        Optional memory budget in gigabytes (``None``, the default, uses the
        memory currently available). The file's fold changes are read once,
        rather than a block at a time per pass, when they fit a quarter of
        it.
    exclude, floor, centre, n_cells
        As in :func:`~crispyx.tl.shrink_lfc_arrays`, over the file's perturbations x
        genes (``method="stats"`` only; with ``"per_comparison"`` each
        perturbation's prior scale comes from its own deviations).
        ``exclude`` is a boolean array or scipy sparse matrix of that shape,
        such as each perturbation's own target gene; ``floor`` broadcasts to
        it on the natural-log scale (a column of one bound per perturbation);
        ``n_cells`` gives one weight per perturbation for
        ``centre="pooled"``, whose per-gene centre is written to
        ``var["shrinkage_centre"]`` in the file's ``lfc_base``.
    verbose
        Print basic progress/completion messages. Defaults to ``True``.

    Returns
    -------
    RankGenesGroupsResult
        Updated differential expression results with shrunken LFCs.
        The result h5ad has:

        - `X`: the shrunken LFC
        - `logfoldchange_raw`: the MLE LFC (preserved)
        - `standard_error`: posterior SE reflecting shrinkage uncertainty;
          with ``method="full"``, NaN where the posterior's Hessian at the
          mode is not positive definite (the fold change is still the mode)
        - `standard_error_raw`: the MLE SE (preserved), so the result can be
          shrunk again

    Examples
    --------
    >>> import crispyx as cx
    >>> result = cx.nb_glm_test("screen.h5ad", perturbation_column="perturbation", output_path="nb_glm.h5ad")
    >>> shrunk = cx.tl.shrink_lfc(result.result_path, output_path="shrunk.h5ad")  # the fast default
    >>> exact = cx.tl.shrink_lfc(  # PyDESeq2's values
    ...     result.result_path, method="full", prior_scale_mode="per_comparison",
    ...     output_path="shrunk_full.h5ad",
    ... )
    """
    path = resolve_data_path(data)
    
    # Validate min_mu parameter
    if min_mu < 0:
        raise ValueError(f"min_mu must be >= 0, got {min_mu}")
    if method not in ("stats", "full"):
        raise ValueError(f"shrink_lfc: method must be 'stats' or 'full', got {method!r}")
    if prior_scale_mode not in ("global", "per_comparison"):
        raise ValueError(f"shrink_lfc: prior_scale_mode must be 'global' or 'per_comparison', got {prior_scale_mode!r}")
    if centre not in ("zero", "pooled"):
        raise ValueError(f"shrink_lfc: centre must be 'zero' or 'pooled', got {centre!r}")
    # The stats method shrinks with shrink_lfc_arrays' closed form, a block
    # of rows at a time, and takes its options.
    if method != "stats" and (exclude is not None or floor is not None or centre != "zero" or n_cells is not None):
        raise ValueError("shrink_lfc: exclude, floor, centre and n_cells need method='stats'")
    
    # Initialize profiler if enabled (timing + memory sampling)
    profiler = None
    if profiling:
        from ..profiling import Profiler
        profiler = Profiler(timing=True, memory=True, memory_method="rss", sampling=True)
        profiler.start("total")

    # The NB-GLM result is read a block of rows at a time, never whole.
    with h5py.File(path, "r") as handle:
        uns = handle["uns"]
        layer_names = set(handle["layers"])
        # Validate that this is an NB-GLM result
        result_method = _uns_value(uns, "method")
        required = {"standard_error", "dispersion"} | ({"intercept"} if method == "full" else set())
        if result_method not in ("nb_glm", "nb_offset") or not required <= layer_names:
            raise ValueError(
                f"Input file '{path}' is not an nb_glm_test or nb_offset_test result (expected uns['method'] of "
                f"'nb_glm' or 'nb_offset' and the layers {sorted(required)})."
            )
        if "logfoldchange_raw" in layer_names and "standard_error_raw" not in layer_names:
            # Its standard_error is the posterior's, which would shrink the MLE's fold changes twice.
            raise ValueError(
                f"shrink_lfc: '{path}' was shrunk by crispyx before 0.3.0, which kept the unshrunk standard errors "
                "under another name. Run nb_glm_test or nb_offset_test again, then shrink_lfc."
            )
        if result_method == "nb_offset" and method == "full":
            raise ValueError(
                "method='full' refits the NB-GLM on its design; an nb_offset_test result has none. "
                "Use method='stats'."
            )
        covariates = [str(c) for c in np.ravel(read_elem(uns["covariates"]))] if "covariates" in uns else []
        if covariates and method == "full":
            # Its refit is ~ perturbation: the fold changes and p-values it
            # sits beside are adjusted for the covariates, so a confounded
            # covariate would turn the shrunk fold change the other way.
            raise ValueError(
                f"method='full' refits ~ perturbation, but the result was fitted with covariates {covariates}; "
                "use method='stats', or nb_glm_test(..., lfc_shrinkage_type='apeglm'), which refits on its design."
            )
        original_dataset_path = _uns_value(uns, "original_dataset_path")
        if original_dataset_path is None and method == "full":
            # nb_glm_test names none for an in-memory AnnData: its scratch copy is gone.
            raise ValueError(
                f"shrink_lfc: method='full' refits on the counts, so it needs a result computed from a file; "
                f"'{path}' names none (it was computed from an in-memory AnnData). Use method='stats', or write "
                "the AnnData to an h5ad file and run nb_glm_test on that."
            )
        inputs = _input_paths(uns, path)
        counts_path = _recorded_counts_path(uns, path)
        counts_identity = _recorded_counts_identity(uns)
        if counts_path is None and method == "full":  # refused before the prior is fitted, as above
            if counts_identity is None:
                raise ValueError(
                    f"shrink_lfc: method='full' refits on the counts {path} was computed from, which it names "
                    "only by their path, without the size and modification time that tell them from other "
                    "files: it was written before crispyx 0.3.0. Run nb_glm_test again, or use method='stats', "
                    "which needs only the stored statistics."
                )
            raise FileNotFoundError(
                f"shrink_lfc: method='full' refits on the counts {path} was computed from, but neither "
                f"{original_dataset_path} (relative to its folder) nor "
                f"{_uns_value(uns, 'original_dataset_absolute_path')} is a file of their size and modification "
                "time: they were moved, copied or written again since, as a perturbation-sorted copy is by a test "
                "that sorts the same input by another column. Put them back, compute the result again with "
                "nb_glm_test(..., force=True), or use method='stats', which needs only the stored statistics."
            )
        control_label = _uns_value(uns, "control_label", "control")
        perturbation_column = _uns_value(uns, "perturbation_column", "perturbation")
        lfc_base = _uns_value(uns, "lfc_base", "log2")
        size_factors_global = read_elem(uns["size_factors"]) if "size_factors" in uns else None
        candidates = [str(g) for g in _h5_index(handle["obs"])]
        n_groups, n_genes = handle["X"].shape

    # The MLE's LFC and SE in the file's base: X and standard_error, unless
    # the result is already shrunk, in which case nb_glm_test / shrink_lfc
    # kept them as logfoldchange_raw and standard_error_raw. apeGLM works on
    # the ln scale.
    mle_key = "layers/logfoldchange_raw" if "logfoldchange_raw" in layer_names else "X"
    se_key = "layers/standard_error_raw" if "standard_error_raw" in layer_names else "layers/standard_error"
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0

    if profiling and profiler is not None:
        profiler.snapshot("after_load")
        profiler.reset_peak()
        profiler.start("shrinkage")

    budget = _resolve_memory_limit_bytes(memory_limit_gb, "shrink_lfc")

    def read_rows(handle: h5py.File, sl: slice) -> dict[str, np.ndarray]:
        rows = {"mle": handle[mle_key][sl], "se_mle": handle[se_key][sl]}
        rows["raw"], rows["se"] = rows["mle"] * lfc_scale, rows["se_mle"] * lfc_scale  # ln scale
        if method == "full":
            rows["intercept"] = handle["layers/intercept"][sl]
            rows["dispersion"] = handle["layers/dispersion"][sl]
        return rows

    shape = (n_groups, n_genes)
    if exclude is not None:  # a CSR matrix, row-sliceable, or a dense mask
        exclude = exclude.tocsr() if sp.issparse(exclude) else np.broadcast_to(np.asarray(exclude, dtype=bool), shape)
    if exclude is not None and exclude.shape != shape:
        raise ValueError(f"shrink_lfc: exclude has shape {exclude.shape}, the result {shape}")
    if floor is not None:
        floor = np.broadcast_to(np.asarray(floor, dtype=np.float64), shape)
    weights = np.ones(n_groups) if n_cells is None else np.asarray(n_cells, dtype=np.float64).reshape(-1)
    if weights.shape != (n_groups,):
        raise ValueError(f"shrink_lfc: n_cells has {weights.size} entries, the result {n_groups} perturbations")

    def prepared(raw: np.ndarray, se: np.ndarray, sl: slice):
        """A block's ln fold changes and SEs with ``floor`` and ``exclude``
        applied: (lfc, se, valid, excluded, pick)."""
        excluded = None
        if exclude is not None:
            excluded = exclude[sl].toarray().astype(bool) if sp.issparse(exclude) else np.asarray(exclude[sl])
        lfc, valid, excluded, pick = _shrink_prepare(raw, se, excluded, None if floor is None else floor[sl])
        return lfc, se, valid, excluded, pick

    # The ln fold changes and SEs, prepared: read once when they fit a
    # quarter of the budget, else re-read in blocks for each pass (the
    # centre's mean shift, each evaluation of the prior's objective).
    def read_blocks():
        with h5py.File(path, "r") as handle:
            for sl in _row_blocks(n_groups, n_genes):
                yield (sl, *prepared(handle[mle_key][sl] * lfc_scale, handle[se_key][sl] * lfc_scale, sl))
    if n_groups * n_genes * 16 <= 0.25 * budget:
        cached = list(read_blocks())
        blocks = lambda: cached  # noqa: E731
    else:
        blocks = read_blocks
    mu = None
    if method == "stats" and centre == "pooled":
        mu = _pooled_centre(
            lambda: ((lfc, se, pick, weights[sl]) for sl, lfc, se, _, _, pick in blocks()), n_genes,
        )

    def prior_blocks():
        for _, lfc, se, _, _, pick in blocks():
            deviation = lfc if mu is None else lfc - mu
            yield deviation[pick], se[pick]
    global_prior_scale = _apeglm_prior_scale_from_blocks(prior_blocks)
    del prior_blocks
    logger.info(f"Global prior scale for apeGLM: {global_prior_scale:.4f}")
    if prior_scale_mode == "global":
        _warn_if_at_bound("shrink_lfc", global_prior_scale)

    if method == "stats":
        def shrink_rows(rows: dict[str, np.ndarray], sl: slice) -> tuple[np.ndarray, np.ndarray]:
            lfc, se, valid, excluded, pick = prepared(rows["raw"], rows["se"], sl)
            if prior_scale_mode == "global":
                return _shrink_entries(lfc, se, valid, excluded, global_prior_scale, mu)
            deviation = lfc if mu is None else lfc - mu
            shrunk_lfc, shrunk_se = zip(*(
                _shrink_entries(lfc[i], se[i], valid[i], excluded[i], _prior_scale(deviation[i], se[i], pick[i]), mu)
                for i in range(lfc.shape[0])
            ))
            return np.vstack(shrunk_lfc), np.vstack(shrunk_se)
        backed = None
    else:  # method == "full"
        # Each gene refitted on the counts under the prior (shrink_lfc_apeglm)
        logger.info("Using full model re-fitting (method='full')")
        backed = read_backed(counts_path)
        if _size_and_mtime(counts_path) != counts_identity:  # the file opened may not be the one checked
            backed.file.close()
            raise FileNotFoundError(
                f"shrink_lfc: the counts {counts_path} were written again while shrink_lfc ran, after it checked "
                "them, so they are no longer those the result records: once nothing writes them, compute the "
                "result again with nb_glm_test(..., force=True), or use method='stats'."
            )
        labels = label_strings(backed.obs[perturbation_column])
        if size_factors_global is not None:
            size_factors_all = np.asarray(size_factors_global, dtype=np.float64)
        else:
            size_factors_all = _library_size_factors(counts_path)
        control_idx = np.where(labels == control_label)[0]
        if len(control_idx) == 0:
            backed.file.close()
            raise ValueError(f"No control cells found with label '{control_label}'")
        pert_rows = _group_row_indices(labels, candidates)
        # Load control cells once (they're reused for all perturbations)
        control_counts = read_matrix_rows(backed.X, control_idx)
        control_counts = control_counts.toarray() if sp.issparse(control_counts) else np.asarray(control_counts)
        control_size_factors = size_factors_all[control_idx]
        n_control = len(control_idx)

        def shrink_rows(rows: dict[str, np.ndarray], first: int) -> tuple[np.ndarray, np.ndarray]:
            shrunk_lfc = np.zeros_like(rows["raw"])
            shrunk_se = np.zeros_like(rows["se"])
            for i in range(rows["raw"].shape[0]):
                pert_label = candidates[first + i]
                pert_idx = pert_rows[pert_label]
                if len(pert_idx) == 0:
                    shrunk_lfc[i], shrunk_se[i] = rows["raw"][i], rows["se"][i]
                    continue
                pert_counts = read_matrix_rows(backed.X, pert_idx)
                pert_counts = pert_counts.toarray() if sp.issparse(pert_counts) else np.asarray(pert_counts)
                combined_counts = np.vstack([control_counts, pert_counts])
                combined_size_factors = np.concatenate([control_size_factors, size_factors_all[pert_idx]])
                design_matrix = np.zeros((n_control + len(pert_idx), 2), dtype=np.float64)
                design_matrix[:, 0] = 1.0
                design_matrix[n_control:, 1] = 1.0
                # MLE coefficients from NB-GLM
                mle_coef = np.vstack([rows["intercept"][i], rows["raw"][i]])
                if prior_scale_mode == "per_comparison":
                    pert_prior_scale = _estimate_apeglm_prior_scale(rows["raw"][i], rows["se"][i])
                else:
                    pert_prior_scale = global_prior_scale
                # NOTE: By default (min_mu=0.0), no min_mu clamping is applied,
                # matching PyDESeq2's lfc_shrink which omits min_mu entirely.
                shrunk_coef, shrunk_se[i], converged = shrink_lfc_apeglm(
                    counts=combined_counts,
                    design_matrix=design_matrix,
                    size_factors=combined_size_factors,
                    dispersion=rows["dispersion"][i],
                    mle_coef=mle_coef,
                    mle_se=rows["se"][i],
                    shrink_index=1,
                    prior_scale=pert_prior_scale,
                    n_jobs=n_jobs,
                    min_mu=min_mu,
                )
                shrunk_lfc[i] = shrunk_coef[1, :]
            return shrunk_lfc, shrunk_se

    if output_path is None:
        if data_name is None:
            data_name = path.stem if path.stem.endswith("_shrunk") else f"{path.stem}_shrunk"
        output_path = path.parent / f"{data_name}.h5ad"
    else:
        # An explicit path may not be the input; the default may (an input
        # already named *_shrunk is shrunk again in place).
        _refuse_overwriting_input([path], output_path)
    # Nor the counts, sorted for the test or written again since.
    _refuse_overwriting_input(inputs, output_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _shrink_lfc_disk_estimate = warn_if_disk_space_low(
        _shrink_lfc_disk_bytes(path, n_groups, n_genes),
        output_path,
        context="shrink_lfc",
    )
    _messages.print_disk_estimate(verbose, "shrink_lfc", _shrink_lfc_disk_estimate)
    _messages.print_saving(verbose, "shrink_lfc", output_path)

    # The output is the input with X shrunk: copied, then rewritten a block
    # of rows at a time. X becomes the shrunk LFC (the effect size), and the
    # MLE's LFC and SE, which the posterior values replace, are kept.
    try:
        with _replace_on_success(output_path) as partial:
            shutil.copyfile(path, partial)
            drop_read_cache(path)
            with h5py.File(partial, "r+") as out:
                layers = out["layers"]
                for name in ("logfoldchange_raw", "standard_error_raw"):
                    if name not in layers:
                        _create_unfilled_array(layers, name, (n_groups, n_genes), np.float64)
                scanpy_copy = out.get("uns/rank_genes_groups/full")  # of an input written with scanpy_format
                for sl in _row_blocks(n_groups, n_genes):
                    rows = read_rows(out, sl)
                    shrunk_lfc, shrunk_se = shrink_rows(rows, sl if method == "stats" else sl.start)
                    layers["logfoldchange_raw"][sl] = rows["mle"]
                    layers["standard_error_raw"][sl] = rows["se_mle"]
                    layers["standard_error"][sl] = shrunk_se / lfc_scale  # Posterior SE
                    out["X"][sl] = shrunk_lfc / lfc_scale
                    if scanpy_copy is not None:
                        scanpy_copy["logfoldchanges"][sl] = out["X"][sl]
                    out.flush()
                    drop_file_cache(partial)
                uns_out = out["uns"]
                # The provenance copied from the NB-GLM input describes that
                # unshrunk result; left in place it would let nb_glm_test
                # return this file as its own.
                if _PROVENANCE_KEY in uns_out:
                    del uns_out[_PROVENANCE_KEY]
                if profiling and profiler is not None:
                    profiler.stop("shrinkage")
                    profiler.snapshot("shrinkage_end")
                    profiler.stop("total")
                    profiler.stop_sampling()
                    stats = profiler.get_stats()
                    profiling_uns = {
                        "profiling_enabled": True,
                        "shrinkage_seconds": stats.get("timing", {}).get("sections", {}).get("shrinkage", {}).get("seconds", 0.0),
                        "shrinkage_peak_memory_mb": stats.get("memory", {}).get("peak_mb", 0.0),
                        "total_seconds": stats.get("timing", {}).get("total_seconds", 0.0),
                    }
                else:
                    profiling_uns = "NA"
                _write_var_column(out, "shrinkage_centre", None if mu is None else mu / lfc_scale)
                entries = {
                    "lfc_shrinkage_type": "apeglm",
                    "apeglm_prior_scale": global_prior_scale,
                    "shrinkage_method": method,
                    "prior_scale_mode": prior_scale_mode,
                    "shrinkage_centre": centre,
                    "profiling": profiling_uns,
                }
                if counts_path is not None:  # named again from this output's folder; size and time as checked
                    entries.update(_counts_path_entries(counts_path, output_path))
                elif original_dataset_path is not None:  # not found: where the input's record put them
                    entries["original_dataset_path"] = _counts_path_entry(
                        Path(os.path.realpath(path)).parent / original_dataset_path, output_path
                    )
                for key, value in entries.items():
                    if key in uns_out:
                        del uns_out[key]
                    write_elem(uns_out, key, value)
            drop_file_cache(partial)
    finally:
        if backed is not None:
            backed.file.close()

    _messages.print_done(verbose, "shrink_lfc", f"{n_groups} perturbations × {n_genes} genes (method={method!r})")
    logger.info(
        f"Applied apeGLM LFC shrinkage (method={method}, prior_scale_mode={prior_scale_mode}) "
        f"to {n_groups} perturbations, {n_genes} genes (prior_scale={global_prior_scale:.4f}). "
        f"Output: {output_path}"
    )
    return RankGenesGroupsResult(output_path)


# shrink_lfc_arrays(centre="pooled") pools entries within this many standard
# errors of the centre, and leaves out upward fold changes with a standard
# error above the second.
_CENTRE_MAX_Z = 3.0
_CENTRE_MAX_UPWARD_SE = 5.0


def _shrink_prepare(lfc: np.ndarray, se: np.ndarray, exclude: np.ndarray | None, floor: np.ndarray | None):
    """One block of entries made ready to shrink: ``lfc`` raised to
    ``floor`` (NaN: no bound), and the masks of valid, excluded and
    prior-forming (valid, not excluded, ``se > 0``) entries."""
    if floor is not None:
        lfc = np.where(np.isfinite(floor), np.maximum(lfc, floor), lfc)
    excluded = np.zeros(lfc.shape, dtype=bool) if exclude is None else exclude
    valid = np.isfinite(lfc) & np.isfinite(se) & (se >= 0)
    return lfc, valid, excluded, valid & ~excluded & (se > 0)


def _pooled_centre(blocks, n_genes: int, *, max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """Per gene, ``ln(sum w exp(lfc) / sum w)`` over the entries within
    ``_CENTRE_MAX_Z`` standard errors of the result, leaving out upward fold
    changes with a standard error above ``_CENTRE_MAX_UPWARD_SE``: a mean
    shift from the pool of every such entry. ``blocks()`` yields ``(lfc,
    se, pick, weights)`` row blocks afresh for each pass (``weights`` per
    row). A gene with no entry left in its window keeps the previous value;
    one with no entry at all is 0."""

    def pool(centre):
        num, den = np.zeros(n_genes), np.zeros(n_genes)
        for lfc, se, pick, weights in blocks():
            with np.errstate(invalid="ignore"):
                use = pick & ~((se > _CENTRE_MAX_UPWARD_SE) & (lfc > 0))
                if centre is not None:
                    use &= np.abs(lfc - centre) < _CENTRE_MAX_Z * se
            w = np.where(use, weights[:, None], 0.0)
            num += (w * np.exp(np.minimum(np.where(use, lfc, 0.0), 20.0))).sum(axis=0)
            den += w.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.maximum(num, 1e-300) / den), den > 0

    centre, has = pool(None)
    centre = np.where(has, centre, 0.0)
    for _ in range(max_iter):
        new, has = pool(centre)
        new = np.where(has, new, centre)
        done = np.abs(new - centre).max(initial=0.0) < tol
        centre = new
        if done:
            break
    return centre


def _prior_scale(deviation: np.ndarray, se: np.ndarray, pick: np.ndarray) -> float:
    """PyDESeq2's Cauchy prior scale from the ``pick`` entries' deviations
    from the centre (1 when there are none)."""
    return _estimate_apeglm_prior_scale(deviation[pick], se[pick]) if pick.any() else 1.0


def _warn_if_at_bound(name: str, prior_scale: float) -> None:
    """Warn when the prior scale estimated from a whole result is the lowest
    the estimate returns. (One comparison's may well be: a perturbation
    without an effect.)"""
    if prior_scale <= np.sqrt(_MIN_PRIOR_VAR):
        _messages.warn(
            name, f"the estimated prior scale is at its lower bound ({prior_scale:.3g}): the fold changes vary no more "
                  "than their standard errors, so nearly every one is shrunk to the centre. A slightly smaller "
                  "standard error can lift the estimate well above the bound; cx.tl.shrink_lfc_arrays takes a fixed "
                  "prior_scale.",
        )


def _shrink_entries(lfc, se, valid, excluded, prior_scale: float, mu: np.ndarray | None):
    """The posterior mode and standard error of each entry under a Cauchy
    prior of scale ``prior_scale`` centred on ``mu`` (zero when None);
    excluded entries keep their fold change and standard error, invalid ones
    are NaN, and ``se == 0`` keeps its standard error."""
    deviation = lfc if mu is None else lfc - mu
    mode = cauchy_map(deviation, se, prior_scale)
    out_dev = np.where(valid, np.where(excluded, deviation, mode), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = prior_scale ** 2 + out_dev ** 2
        curvature = 1.0 / se ** 2 + 2 * (prior_scale ** 2 - out_dev ** 2) / denominator ** 2
        post_se = 1.0 / np.sqrt(np.maximum(np.abs(curvature), 1e-12))
    out_lfc = out_dev if mu is None else out_dev + mu
    out_lfc = np.where(excluded & valid, lfc, out_lfc)
    out_se = np.where(valid, np.where(excluded | (se == 0), se, post_se), np.nan)
    return out_lfc, out_se


@dataclass(frozen=True)
class ShrunkLFC:
    """:func:`~crispyx.tl.shrink_lfc_arrays`'s result.

    Attributes
    ----------
    lfc
        The shrunk fold changes.
    se
        Their posterior standard errors (the MLE's where an entry was
        excluded).
    prior_scale
        The Cauchy prior's scale.
    centre
        With ``centre="pooled"``, each gene's centre; ``None`` when shrinking
        toward zero.
    """

    lfc: np.ndarray
    se: np.ndarray
    prior_scale: float
    centre: np.ndarray | None = None


def shrink_lfc_arrays(
    lfc: ArrayLike,
    se: ArrayLike,
    *,
    prior_scale: float | None = None,
    exclude: ArrayLike | None = None,
    floor: ArrayLike | None = None,
    centre: Literal["zero", "pooled"] = "zero",
    n_cells: ArrayLike | None = None,
) -> ShrunkLFC:
    """apeGLM shrinkage of fold changes given as arrays, exactly.

    The array-level form of :func:`~crispyx.tl.shrink_lfc`, for effects that did not
    come from one ``nb_glm_test`` file: several results combined, a subset,
    or another estimator's output with a standard error. Each entry's
    posterior mode under a Cauchy prior of scale ``prior_scale`` on the
    natural-log fold change is ``crispyx.de.glm.cauchy_map``, in closed
    form; the prior scale, when not given, is PyDESeq2's estimate from every
    finite entry that is not excluded (``apeglm_prior_scale`` in a
    ``shrink_lfc`` result). The posterior standard error is one over the
    root of the curvature at the mode, as in ``shrink_lfc``.

    Parameters
    ----------
    lfc, se
        Natural-log fold changes and their standard errors, arrays of one
        shape (``nb_glm_test`` with ``lfc_base="ln"``, or a log2 result's
        ``X`` and ``standard_error`` times ln 2). An entry with a non-finite value in
        either is NaN in the result; ``se == 0`` is returned unshrunk.
    prior_scale
        The Cauchy prior's scale; None estimates it from the data, and warns
        when the estimate is at its lower bound, 0.001. Where few fold
        changes stand out from their standard errors the estimate moves
        strongly with them: pass one scale to compare two versions of the
        same data.
    exclude
        Boolean mask of entries kept as given (after ``floor``) and left out
        of the prior-scale estimate, such as each perturbation's own target
        gene, where a knockdown is expected and a prior centred on zero is
        wrong.
    floor
        A lower bound applied to ``lfc`` before anything else, broadcast to
        its shape (NaN where none). A fold change at the fitted-mean floor
        (every count zero in the perturbed cells: -7 on pseudo-bulk with
        ``min_mu=0.01``, -12 to -16 on cells with 1e-6) is a bound, not a
        measurement; ``ln(0.5 / expected count)``, the strongest knockdown
        zero counts can show, is a sensible floor for an excluded target.
    centre
        What each fold change is shrunk toward. ``"zero"`` is apeGLM's
        prior, as in :func:`~crispyx.tl.shrink_lfc`. ``"pooled"`` takes ``lfc`` as
        perturbations x genes and shrinks each entry toward its gene's pooled
        fold change across the perturbations,
        ``ln(sum_p n_p exp(lfc_p) / sum_p n_p)``: noise goes to the response
        the perturbations share instead of removing it. The prior scale is
        then estimated from the deviations from the centre. The weights
        ``n_p`` do not depend on the estimates, so the centre is unbiased
        where counts are low; a precision-weighted (1 / SE^2) mean is not,
        since a perturbation that by chance has more reads of a lowly
        expressed gene has both a higher fold change and a smaller SE, and a
        median of the fold changes is biased downward. A fold change at the
        fitted-mean floor counts as about zero in the sum. The centre leaves
        out upward fold changes with ``se > 5``: where the dispersion is
        large, zero counts hardly constrain a fit, so a single count lifts it
        far above the mean count it reflects (a few such entries moved one
        genome-wide screen's centre to +0.45). It then pools only the entries
        within three standard errors of itself, found by iterating from the
        pool of every entry (a mean shift), so the few perturbations that
        move a gene on their own do not make the centre the log of an average
        fold change, well above the typical one, while a response every
        perturbation shares stays in. A screen against zero would drop such a
        shared response wherever it is significant, and one against the
        median would drop every count of a gene whose median sits at the
        floor. Entries that are excluded, invalid or have ``se == 0`` are
        left out of the centre too. The pool needs the perturbations with no
        count of a gene as well, at the fitted-mean floor: the DE tests'
        default ``min_cells_pert=1`` leaves them NaN, which keeps only the
        perturbations that happened to have a count of a rare gene and biases
        its centre upward, so fit with ``min_cells_pert=0``.
    n_cells
        With ``centre="pooled"``, the cells behind each row (the weights
        ``n_p``); None weighs the rows equally.

    Returns
    -------
    ShrunkLFC
        ``lfc``, ``se``, ``prior_scale`` and ``centre``.
    """
    lfc = np.array(lfc, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    if se.shape != lfc.shape:
        raise ValueError(f"shrink_lfc_arrays: se has shape {se.shape}, lfc {lfc.shape}")
    if centre not in ("zero", "pooled"):
        raise ValueError(f"shrink_lfc_arrays: centre must be 'zero' or 'pooled', got {centre!r}")
    bound = None if floor is None else np.broadcast_to(np.asarray(floor, dtype=np.float64), lfc.shape)
    excluded = None if exclude is None else np.broadcast_to(np.asarray(exclude, dtype=bool), lfc.shape)
    lfc, valid, excluded, pick = _shrink_prepare(lfc, se, excluded, bound)
    mu = None
    if centre == "pooled":
        if lfc.ndim != 2:
            raise ValueError(f"shrink_lfc_arrays: centre='pooled' needs perturbations x genes, got shape {lfc.shape}")
        weights = (np.ones(lfc.shape[0]) if n_cells is None
                   else np.asarray(n_cells, dtype=np.float64).reshape(-1))
        if weights.shape != (lfc.shape[0],):
            raise ValueError(f"shrink_lfc_arrays: n_cells has {weights.size} entries, lfc {lfc.shape[0]} rows")
        mu = _pooled_centre(lambda: [(lfc, se, pick, weights)], lfc.shape[1])
    if prior_scale is None:
        prior_scale = _prior_scale(lfc if mu is None else lfc - mu, se, pick)
        _warn_if_at_bound("shrink_lfc_arrays", prior_scale)
    prior_scale = float(prior_scale)
    out_lfc, out_se = _shrink_entries(lfc, se, valid, excluded, prior_scale, mu)
    return ShrunkLFC(lfc=out_lfc, se=out_se, prior_scale=prior_scale, centre=mu)


def _shrink_lfc_disk_bytes(path: Path, n_groups: int, n_genes: int) -> float:
    """Disk :func:`shrink_lfc` needs: its output is a copy of the result at
    ``path`` (``n_groups`` x ``n_genes``) plus the MLE's fold changes and
    standard errors, two float64 layers (a shrunk result has them already,
    so for one this is an upper bound). Its disk warning and
    ``estimate_disk_usage`` both count this."""
    return path.stat().st_size + estimate_bytes(n_groups, n_genes, 2)


def _estimate_shape_for_shrink_lfc(path: Path, **_ignored) -> dict[str, float]:
    """``estimate_disk_usage``'s resolver: the result's shape, then the same
    count as the call's own disk warning (:func:`_shrink_lfc_disk_bytes`)."""
    backed = read_backed(path)
    try:
        n_obs, n_vars = backed.n_obs, backed.n_vars
    finally:
        backed.file.close()
    return {"output": _shrink_lfc_disk_bytes(path, n_obs, n_vars)}
