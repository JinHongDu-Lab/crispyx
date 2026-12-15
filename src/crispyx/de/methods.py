"""The differential-expression tests -- t-test, Wilcoxon, NB-GLM, the fixed-offset NB test, logistic
markers -- their resumable result files, LFC shrinkage, and the result classes."""

from __future__ import annotations

import base64
import dataclasses
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, write_elem
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from scipy.stats import norm
from scipy.stats import t as t_dist

from .._core import messages as _messages
from .._core.budget import (
    _estimate_max_workers,
    _releasing,
    _resolve_memory_limit_bytes,
    _resolve_n_jobs,
    _worker_base_mb,
    drop_file_cache,
    estimate_bytes,
    release_freed_memory,
    warn_if_disk_space_low,
)
from .._core.checkpoint import KEY as _PROVENANCE_KEY
from .._core.checkpoint import (
    SCHEMAS,
    ResumableRun,
    _chunk_rows,
    _column_block_chunks,
    _create_progress_context,
    _create_unfilled_array,
    _get_checkpoint_interval,
    _row_blocks,
    call_fingerprint,
    reusable,
    stamp,
    write_stamp,
)
from .._core.grouping import (
    REST,
    UNLABELLED,
    _add_group_moments,
    canonical_call_args,
    cell_labels,
    contiguous_ranges,
    label_strings,
    group_indicator,
    perturbation_candidates,
    resolve_group_reference_aliases,
)
from .._version import __version__
from ..io.backed import (
    AnnData,
    _refuse_overwriting_input,
    _rows_as_slice,
    accepts_in_memory,
    ensure_gene_symbol_column,
    read_backed,
    resolve_control_label,
    resolve_data_path,
    resolve_output_path,
)
from ..io.convert import (
    _replace_on_success,
    scratch_copy_bytes,
    stream_on_fast_axis,
    validate_format_mismatch_policy,
)
from ..io.h5 import _read_h5_1d, _write_columns, get_matrix_storage_format, write_obs
from ..io.stream import (
    _validate_counts_chunk,
    calculate_optimal_chunk_size,
    calculate_wilcoxon_chunk_size,
    iter_matrix_chunks,
    read_rows_csc,
)
from ..io.subset import (
    _resolve_axis_mask,
    needs_sorting_for_nbglm,
    perturbation_sort_order,
    sort_by_perturbation,
)
from .glm import (
    _apeglm_prior_scale_from_blocks,
    _estimate_apeglm_prior_scale,
    build_design_matrix,
    cauchy_map,
    check_full_rank,
    dense_columns,
    fit_dispersion_trend,
    fit_glm_deseq2,
    fit_two_group_deseq2,
    map_moment_dispersion,
    median_scaled_trend,
    shrink_lfc_apeglm,
    summarize_controls,
)
from .kernels import (
    _ZERO_PARTITION_THRESHOLD,
    ETA_MAX,
    ETA_MIN,
    _compute_ctrl_tie_sums,
    gram_batched,
    _presort_control_nonzeros,
    _rank_sums_by_group_csc,
    _wilcoxon_batch_perts_presorted_numba,
    _wilcoxon_stratified_batch_perts_numba,
)
from .size_factors import _OUTSIDE as _OUTSIDE_MASK
from .size_factors import (
    _control_geomeans_size_factors,
    _control_reference_size_factors,
    _library_size_factors,
    _validate_size_factors,
)
from .statistics import (
    _adjust_pvalue_matrix,
    _low_expr_in_both_mask,
    _nonestimable_glm_mask,
    _rank_order,
)

logger = logging.getLogger(__name__)


#: Where each field of a DE result lives in its h5ad, by method. ``X`` holds
#: each method's own effect size; ``None`` marks a field the method does not
#: have.
_RESULT_KEYS: dict[str, dict[str, str | None]] = {
    method: {
        "statistics": "layers/z_score",
        "pvalues": "layers/pvalue",
        "pvalues_adj": "layers/pvalue_adj",
        "logfoldchanges": "X" if method in ("nb_glm", "nb_offset") else "layers/logfoldchanges",
        "pts": "layers/pts",
        "u_statistics": "layers/u_statistic" if method == "wilcoxon" else None,
        "auc": "X" if method == "wilcoxon" else None,
        "mean_difference": "X" if method == "t_test" else None,
    }
    for method in ("t_test", "nb_glm", "nb_offset", "wilcoxon")
}
# logreg_test: the coefficients are the scores (X); no p-values (NaN layers)
_RESULT_KEYS["logreg"] = {**_RESULT_KEYS["t_test"], "statistics": "X", "mean_difference": None}


def _is_row_key(key) -> bool:
    """Whether ``key`` is an index h5py reads directly: integers and slices
    (with a step of 1), alone or as a tuple."""
    parts = key if isinstance(key, tuple) else (key,)
    return all(
        isinstance(part, (int, np.integer))
        or (isinstance(part, slice) and part.step in (None, 1))
        for part in parts
    )


#: A result matrix this small a share of the memory budget is read into
#: memory on first use and indexed there (as fast as the arrays results used
#: to hold); a larger one is read from the file a block of rows at a time.
_IN_MEMORY_LAYER_FRACTION = 0.01


class _ResultLayer(np.lib.mixins.NDArrayOperatorsMixin):
    """One ``(n_groups, n_genes)`` matrix of a DE result file.

    A matrix within :data:`_IN_MEMORY_LAYER_FRACTION` of the memory budget
    -- any result on a personal machine, short of a genome-wide screen --
    is read whole on first use and kept, re-read if the file is replaced.
    A larger one is read on access: indexing by rows or slices reads only
    what it selects, so ``result.pvalues[i]`` costs one row however large
    the result is; any other use (``np.asarray``, arithmetic, fancy
    indexing) reads the whole matrix, as an explicit request for all of it.
    """

    def __init__(self, path: Path, key: str) -> None:
        self.path = Path(path)
        self.key = key
        with h5py.File(self.path, "r") as handle:
            self.shape = tuple(handle[key].shape)
            self.dtype = handle[key].dtype
        nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self._in_memory = nbytes <= _IN_MEMORY_LAYER_FRACTION * _resolve_memory_limit_bytes(None)
        self._values: np.ndarray | None = None
        self._identity: tuple | None = None

    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(np.prod(self.shape)))

    def __len__(self) -> int:
        return self.shape[0]

    def _loaded(self) -> np.ndarray | None:
        """The whole matrix, when it is small enough to keep: read once and
        again only if the file has been replaced or rewritten since."""
        if not self._in_memory:
            return None
        stat = os.stat(self.path)
        identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self._values is None or identity != self._identity:
            with h5py.File(self.path, "r") as handle:
                self._values = handle[self.key][()]
            self._identity = identity
        return self._values

    def __getitem__(self, key) -> np.ndarray:
        values = self._loaded()
        if values is not None:
            return values[key].copy() if isinstance(values[key], np.ndarray) else values[key]
        with h5py.File(self.path, "r") as handle:
            dataset = handle[self.key]
            if _is_row_key(key):
                return dataset[key]
            return dataset[()][key]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        values = self._loaded()
        if values is not None:
            values = values.copy()
        else:
            with h5py.File(self.path, "r") as handle:
                values = handle[self.key][()]
        return values if dtype is None else values.astype(dtype, copy=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = tuple(np.asarray(x) if isinstance(x, _ResultLayer) else x for x in inputs)
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getattr__(self, name: str):
        # Any other ndarray attribute (``.ravel()``, ``.mean()``, ``.T``)
        # works on the whole matrix, read for it.
        if name.startswith("_") or name in ("path", "key", "shape", "dtype"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.key} {self.shape} {self.dtype} of {self.path}>"


class _RankOrder(_ResultLayer):
    """Each group's genes in ranked order (:func:`_rank_order` of the
    statistics: by score against the rest, as Scanpy ranks, by magnitude
    against a control, where Scanpy still ranks by score), computed for the
    rows asked for rather than stored."""

    def __init__(self, statistics: _ResultLayer, reference: str | None) -> None:
        self.path, self.key = statistics.path, statistics.key
        self.shape, self.dtype = statistics.shape, np.dtype(np.intp)
        self._statistics = statistics
        self._reference = reference

    def __getitem__(self, key) -> np.ndarray:
        rows, columns = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if not _is_row_key(rows):
            return np.asarray(self)[key]
        order = _rank_order(self._statistics[rows], reference=self._reference)
        return order[(Ellipsis, *columns)] if columns else order

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        n_rows, n_genes = self.shape
        out = np.empty(self.shape, dtype=np.intp)
        with h5py.File(self.path, "r") as handle:
            chunk_rows = _chunk_rows(handle[self.key])
        for sl in _row_blocks(n_rows, n_genes, chunk_rows):
            out[sl] = self[sl]
        return out if dtype is None else out.astype(dtype, copy=False)


@dataclass
class DifferentialExpressionResult:
    """One perturbation's per-gene results; see :class:`~crispyx.RankGenesGroupsResult`
    for what each field holds."""

    genes: pd.Index
    logfoldchanges: np.ndarray
    statistic: np.ndarray
    pvalue: np.ndarray
    method: str
    perturbation: str
    pvalue_adj: np.ndarray | None = None
    auc: np.ndarray | None = None
    mean_difference: np.ndarray | None = None
    result: AnnData | None = field(default=None, repr=False)

    @property
    def result_path(self) -> Path:
        """Path to the on-disk result file.

        Returns
        -------
        Path
            Absolute path to the ``.h5ad`` file backing the result.

        Raises
        ------
        AttributeError
            If the result AnnData has not been initialised.
        """
        if self.result is None:
            raise AttributeError("Result AnnData has not been initialised.")
        return self.result.path

    def __getstate__(self) -> dict:
        """Exclude the AnnData file handle from the pickle payload."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name != "result"
        }

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle; ``result`` is set to ``None`` (no open file handle)."""
        for key, value in state.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "result", None)


class RankGenesGroupsResult(Mapping[str, DifferentialExpressionResult]):
    """Per-perturbation x per-gene DE results, backed by the result file.

    Rows follow ``groups``. The matrices are read from the file on access
    (see ``_ResultLayer``): ``result.pvalues[i]`` and ``result[label]``
    read one perturbation's row, and ``np.asarray(result.pvalues)`` reads
    the whole matrix. ``order`` ranks each row's genes by ``|statistics|``,
    or by ``statistics`` (up-regulated first, as Scanpy's markers) when the
    reference is ``"rest"``, computed for the rows read.

    ``logfoldchanges`` is the log2 fold change of mean expression for every
    method: for ``wilcoxon_test`` and ``t_test``,
    ``log2((expm1(mean_pert) + 1e-9) / (expm1(mean_ctrl) + 1e-9))`` on the
    log1p input (Scanpy's convention); for ``nb_glm_test``, the fitted
    perturbation coefficient on the log2 scale (``lfc_base="ln"``: natural
    log). The method-specific effect sizes are ``auc`` (``wilcoxon_test``:
    ``U / (n_pert * n_ctrl)``, the probability that a perturbed cell
    exceeds a control cell, 0.5 for no shift), ``u_statistics``
    (``wilcoxon_test``: the Mann-Whitney U) and ``mean_difference``
    (``t_test``: the difference of means on the input's own scale); each is
    ``None`` for the other methods.

    Parameters
    ----------
    path
        A result file a test wrote; the tests return this object for it.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with h5py.File(self.path, "r") as handle:
            self.groups = [str(g) for g in _h5_index(handle["obs"])]
            self.genes = pd.Index([str(g) for g in _h5_index(handle["var"])])
            uns = handle["uns"]
            self.method = _uns_value(uns, "method", "wilcoxon")
            self.control_label = _uns_value(uns, "control_label")
            self.groupby = _uns_value(uns, "perturbation_column")
            self.pvalue_correction = _uns_value(uns, "pvalue_correction", "benjamini-hochberg")
            self.tie_correct = bool(_uns_value(uns, "tie_correct", self.method == "wilcoxon"))
            per_group = "pts_rest" in handle["layers"]
            if not per_group:
                pts_rest = np.asarray(handle["var/pts_rest"][()], dtype=np.float32)
        for name, key in _RESULT_KEYS[self.method].items():
            setattr(self, name, None if key is None else _ResultLayer(self.path, key))
        self.pts_rest = (
            _ResultLayer(self.path, "layers/pts_rest") if per_group
            else np.broadcast_to(pts_rest, (len(self.groups), len(self.genes)))
        )
        self.order = _RankOrder(self.statistics, self.control_label)
        self.result: AnnData | None = AnnData(self.path)

    @property
    def result_path(self) -> Path:
        return self.path

    def __getstate__(self) -> dict:
        """Exclude the AnnData file handle from the pickle payload."""
        return {k: v for k, v in self.__dict__.items() if k != "result"}

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle; ``result`` is ``None`` (no open file handle)."""
        self.__dict__.update(state)
        self.result = None

    def __getitem__(self, key: str) -> DifferentialExpressionResult:
        """Return per-gene DE results for a single perturbation group, read
        from the file.

        Parameters
        ----------
        key : str
            Perturbation group name.

        Returns
        -------
        DifferentialExpressionResult
            Results for the requested group.
        """
        try:
            row = self.groups.index(str(key))
        except ValueError:
            raise KeyError(key) from None
        return DifferentialExpressionResult(
            genes=self.genes,
            logfoldchanges=self.logfoldchanges[row],
            statistic=self.statistics[row],
            pvalue=self.pvalues[row],
            method=self.method,
            perturbation=self.groups[row],
            pvalue_adj=self.pvalues_adj[row],
            auc=None if self.auc is None else self.auc[row],
            mean_difference=None if self.mean_difference is None else self.mean_difference[row],
            result=self.result,
        )

    def __iter__(self):  # type: ignore[override]
        """Iterate over perturbation group names."""
        return iter(self.groups)

    def __len__(self) -> int:
        """Return the number of perturbation groups."""
        return len(self.groups)

    def to_rank_genes_groups_dict(self) -> dict:
        """Convert results to Scanpy-compatible ``rank_genes_groups`` dict.

        Reads every matrix into memory.

        Returns
        -------
        dict
            Dictionary with keys ``'params'``, ``'names'``, ``'scores'``,
            ``'logfoldchanges'``, ``'pvals'``, ``'pvals_adj'``, ``'pts'``,
            ``'pts_rest'``, ``'full'``, and ``'u_stat'`` and ``'auc'`` when
            the method has them (``wilcoxon_test``).
            Each value (except ``'params'`` and ``'full'``) is a NumPy
            record array sorted by descending absolute score, or by
            descending score when the reference is ``"rest"``.
        """
        full = self.to_full_order_dict()
        order = np.asarray(self.order)

        def to_recarray(matrix: np.ndarray) -> np.recarray:
            arrays = [matrix[idx] for idx in range(matrix.shape[0])]
            return np.rec.fromarrays(arrays, names=self.groups)

        rank_genes_groups = {
            "params": {
                "groupby": self.groupby,
                "method": self.method,
                "reference": self.control_label,
                "tie_correct": self.tie_correct,
                "corr_method": self.pvalue_correction,
            },
            "names": to_recarray(self.genes.to_numpy()[order].astype(object)),
        }
        for name, values in full.items():
            rank_genes_groups[name] = to_recarray(np.take_along_axis(values, order, axis=1))
        rank_genes_groups["full"] = full
        return rank_genes_groups

    def to_full_order_dict(self) -> dict:
        """Return unsorted matrices keyed by statistic name.

        Unlike :meth:`to_rank_genes_groups_dict`, values are in the
        original gene order (not sorted by score). Reads every matrix into
        memory.

        Returns
        -------
        dict
            Keys: ``'scores'``, ``'pvals'``, ``'pvals_adj'``,
            ``'logfoldchanges'``, ``'pts'``, ``'pts_rest'``, and ``'u_stat'``
            and ``'auc'`` when the method has them.  Each value is a 2-D
            ``(n_groups, n_genes)`` NumPy array.
        """
        full = {
            "scores": np.asarray(self.statistics),
            "pvals": np.asarray(self.pvalues),
            "pvals_adj": np.asarray(self.pvalues_adj),
            "logfoldchanges": np.asarray(self.logfoldchanges),
            "pts": np.asarray(self.pts),
            "pts_rest": np.array(self.pts_rest),
        }
        if self.u_statistics is not None:
            full["u_stat"] = np.asarray(self.u_statistics)
        if self.auc is not None:
            full["auc"] = np.asarray(self.auc)
        return full


def _h5_index(group: h5py.Group) -> np.ndarray:
    """The index of an anndata dataframe group (``obs`` / ``var``)."""
    key = group.attrs.get("_index", "_index")
    if isinstance(key, (bytes, np.bytes_)):
        key = key.decode()
    return np.array([v.decode() if isinstance(v, bytes) else v for v in _read_h5_1d(group[key])])


def _uns_value(uns: h5py.Group, key: str, default=None):
    """A scalar ``uns`` entry, as anndata writes it (a scalar dataset) or as
    an attribute."""
    if key in uns.attrs:
        value = uns.attrs[key]
    elif key in uns:
        value = uns[key][()]
    else:
        return default
    if hasattr(value, "item"):
        value = value.item()
    return value.decode() if isinstance(value, bytes) else value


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


def _group_row_indices(labels: np.ndarray, groups: Iterable[str]) -> dict[str, np.ndarray]:
    """Ascending row indices of every label in ``groups``, in one pass.

    Equivalent to ``{g: np.where(labels == g)[0] for g in groups}`` but
    ``O(n_cells log n_cells)`` instead of ``O(n_cells * n_groups)`` string
    comparisons -- minutes versus seconds for ~18k groups over ~2M cells.
    """
    codes, uniques = pd.factorize(labels)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    bounds = np.arange(len(uniques) + 1)
    starts = np.searchsorted(sorted_codes, bounds[:-1], side="left")
    ends = np.searchsorted(sorted_codes, bounds[1:], side="left")
    position = {str(label): i for i, label in enumerate(uniques)}
    empty = np.empty(0, dtype=np.intp)
    out: dict[str, np.ndarray] = {}
    for group in groups:
        i = position.get(str(group))
        out[group] = order[starts[i]:ends[i]] if i is not None else empty
    return out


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


#: Arguments that change how a DE call runs but not what it writes; a
#: finished result or a checkpoint from a call differing only in these is
#: still reused. The memory and chunking knobs belong here because rerunning
#: with a lower ``memory_limit_gb`` is the natural response to an OOM kill.
#: ``data`` is identified by the fingerprint's source path, size and mtime.
_OPERATIONAL_ARGS = frozenset({
    "data", "verbose", "resume", "checkpoint_interval", "n_jobs",
    "profiling", "force", "output_path", "data_name",
    "format_mismatch_policy", "memory_limit_gb",
    "cell_chunk_size", "chunk_size",
})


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


def _de_fingerprint(
    path: Path, call_args: dict, method: str, *, perturbation_column: str, control_label: str | None,
) -> dict:
    """Identity of a DE call, stamped into its result: see
    :func:`~crispyx._core.checkpoint.call_fingerprint`. The grouping column and
    control are recorded as resolved from their aliases."""
    call_args = canonical_call_args(
        call_args, perturbation_column=perturbation_column, control_label=control_label,
    )
    return call_fingerprint(path, call_args, _OPERATIONAL_ARGS, method=method)


def _checkpoint_fingerprint(fingerprint: dict, **extra) -> dict:
    """A checkpoint's identity: the result ``fingerprint`` without
    ``scanpy_format``, which only changes the final write, plus the result
    schema the saved values are in and the crispyx version that computed
    them (a run interrupted under an older layout or release is restarted,
    not finished by this one), and ``extra``, what the saved progress also
    depends on (e.g. the gene chunk width it is counted in)."""
    params = {k: v for k, v in fingerprint["params"].items() if k != "scanpy_format"}
    return {**fingerprint, "params": params, "schema": SCHEMAS["de_result"], "crispyx": __version__, **extra}


# Disk a DE run needs beside its output: the resumable partial arrays plus
# the final h5ad, which coexist until the run finishes. One function per
# method, shared by the run's own low-disk warning and estimate_disk_usage.

def _t_test_disk_bytes(n_groups: int, n_genes: int, rest: bool = False) -> float:
    # partial: statistics/pvalues/pvalues_adj/order (8 B) + lfc/effect/pts (4 B)
    # output: z/pvalue/pvalue_adj (8 B) + X/logfoldchanges/pts (4 B)
    # + with the rest as reference, the pts_rest layer in each (4 B)
    return estimate_bytes(n_groups, n_genes, itemsize=8) * 7 + estimate_bytes(n_groups, n_genes, itemsize=4) * (6 + 2 * rest)


def _nb_glm_disk_bytes(n_groups: int, n_genes: int) -> float:
    # partial and output alike (upper bound): X, z, p, padj, intercept, se,
    # 2 ln-scale, a raw LFC and 3 dispersion layers (8 B) + pts (4 B) +
    # converged (1 B)
    return (
        estimate_bytes(n_groups, n_genes, itemsize=8) * 24
        + estimate_bytes(n_groups, n_genes, itemsize=4) * 2
        + estimate_bytes(n_groups, n_genes, itemsize=1) * 2
    )


def _wilcoxon_disk_bytes(n_groups: int, n_genes: int, rest: bool = False) -> float:
    # partial: effect/u/pvalue/pvalue_adj/z/lfc (8 B) + pts (4 B); the output
    # holds the same seven matrices, + with the rest as reference the pts_rest
    # layer in each (4 B). The streaming path writes only the output-sized
    # file, so this bounds every path.
    return estimate_bytes(n_groups, n_genes, itemsize=8) * 12 + estimate_bytes(n_groups, n_genes, itemsize=4) * (2 + 2 * rest)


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


def _resumable_result(
    output_path: Path,
    checkpoint_path: Path,
    *,
    fingerprint: dict,
    resume: bool,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    uns: dict,
    x_dtype,
    layers: dict[str, "np.typing.DTypeLike"],
    chunks: tuple[int, int] | None = None,
) -> ResumableRun:
    """The :class:`ResumableRun` of a DE result: an h5ad with ``obs``,
    ``var`` and ``uns`` and an unfilled ``X`` plus ``layers``, one row per
    ``obs`` row and one column per ``var`` row, filled in place as the run
    computes them; contiguous, or in HDF5 ``chunks``."""
    shape = (len(obs), len(var))
    datasets = {"X": (shape, x_dtype), **{f"layers/{name}": (shape, dtype) for name, dtype in layers.items()}}

    def scaffold(path: Path) -> None:
        ad.AnnData(obs=obs, var=var, uns=uns).write(path)
        with h5py.File(path, "r+") as handle:
            for key, (shape_, dtype) in datasets.items():
                _create_unfilled_array(handle, key, shape_, dtype, chunks)

    return ResumableRun(
        output_path, checkpoint_path, fingerprint=fingerprint, resume=resume,
        scaffold=scaffold, datasets=datasets,
    )


def _adjust_pvalues_in_file(handle: h5py.File, corr_method: str) -> None:
    """Fill ``layers/pvalue_adj`` from ``layers/pvalue``, a block of rows at
    a time (the correction is per row)."""
    pvalues, adjusted = handle["layers/pvalue"], handle["layers/pvalue_adj"]
    for sl in _row_blocks(*pvalues.shape, _chunk_rows(pvalues)):
        adjusted[sl] = _adjust_pvalue_matrix(pvalues[sl], corr_method)


def _finish_result(
    run: ResumableRun,
    output_path: Path,
    *,
    obs: pd.DataFrame,
    method: str,
    corr_method: str,
    scanpy_format: bool,
    fingerprint: dict,
    uns: dict | None = None,
) -> RankGenesGroupsResult:
    """Complete the run's result file and move it to ``output_path``: the
    adjusted p-values, ``obs["n_genes_tested"]``, any late ``uns`` entries,
    Scanpy's ``rank_genes_groups`` when asked for, and the provenance stamp,
    which goes last so the file only reads as reusable once it is whole."""
    _adjust_pvalues_in_file(run.file, corr_method)
    run.close()
    work = run.work_path
    with h5py.File(work, "r") as handle:
        obs = obs.assign(n_genes_tested=_count_tested(handle["layers/pvalue"]))
    write_obs(work, obs)
    if uns:
        with h5py.File(work, "r+") as handle:
            for key, value in uns.items():
                if key in handle["uns"]:
                    del handle["uns"][key]
                write_elem(handle["uns"], key, value)
    if scanpy_format:
        _write_scanpy_rank_genes_groups(work, method=method)
    write_stamp(work, stamp("de_result", fingerprint))
    run.finish(output_path)
    return RankGenesGroupsResult(output_path)


def _count_tested(pvalues) -> np.ndarray:
    """Genes tested per perturbation: the finite p-values of each row of
    ``pvalues`` (an array or h5py dataset), read a block of rows at a time so
    a large result is never held whole."""
    n_rows, n_genes = pvalues.shape
    counts = np.empty(n_rows, dtype=np.int64)
    for sl in _row_blocks(n_rows, n_genes, _chunk_rows(pvalues)):
        counts[sl] = np.isfinite(np.asarray(pvalues[sl])).sum(axis=1)
    return counts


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


def _write_scanpy_rank_genes_groups(path: Path, *, method: str) -> None:
    """Write Scanpy's ``uns/rank_genes_groups`` into the DE result at
    ``path`` from its own layers, a block of groups at a time, so it is
    written however large the result is.

    Arrays are in full matrix order (groups x genes) under
    ``uns/rank_genes_groups/full``, with their :func:`_rank_order` beside them. This
    avoids the recarray format, which hits HDF5 header size limits at ~2000+
    groups.
    """
    keys = _RESULT_KEYS[method]
    fields = {
        "scores": keys["statistics"], "pvals": keys["pvalues"], "pvals_adj": keys["pvalues_adj"],
        "logfoldchanges": keys["logfoldchanges"], "pts": keys["pts"],
        "u_stat": keys["u_statistics"], "auc": keys["auc"],
    }
    with h5py.File(path, "r+") as handle:
        groups = [str(g) for g in _h5_index(handle["obs"])]
        uns = handle["uns"]
        params = {
            "groupby": _uns_value(uns, "perturbation_column"),
            "method": method,
            "reference": _uns_value(uns, "control_label"),
            "tie_correct": bool(_uns_value(uns, "tie_correct", method == "wilcoxon")),
            "corr_method": _uns_value(uns, "pvalue_correction", "benjamini-hochberg"),
        }
        if "pts_rest" in handle["layers"]:
            fields["pts_rest"] = "layers/pts_rest"
        else:
            pts_rest = np.asarray(handle["var/pts_rest"][()], dtype=np.float32)
        n_groups, n_genes = handle["X"].shape
        if "rank_genes_groups" in uns:
            del uns["rank_genes_groups"]
        rgg = uns.create_group("rank_genes_groups")
        full = rgg.create_group("full")
        for sl in _row_blocks(n_groups, n_genes, _chunk_rows(handle["X"])):
            block = {name: handle[key][sl] for name, key in fields.items() if key is not None}
            if "pts_rest" not in block:
                block["pts_rest"] = np.broadcast_to(pts_rest, block["pts"].shape)
            block["order"] = _rank_order(block["scores"], reference=params["reference"])
            for name, values in block.items():
                target = rgg if name == "order" else full
                if name not in target:
                    target.create_dataset(name, shape=(n_groups, n_genes), dtype=values.dtype)
                target[name][sl] = values
        rgg.create_dataset("names", data=np.array(groups, dtype="S"))
        params_group = rgg.create_group("params")
        for key, value in params.items():
            params_group.attrs[key] = value


# ---------------------------------------------------------------------------
# Shared helpers for public DE functions
# ---------------------------------------------------------------------------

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
    control_label: "str | None",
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
        output_path=path.parent / f"{path.stem}_sorted.h5ad", memory_limit_gb=memory_limit_gb, verbose=verbose,
    )
    if size_factors is not None or cell_mask is not None:
        order = perturbation_sort_order(input_labels, control_label or resolve_control_label(input_labels, None))
        size_factors = None if size_factors is None else size_factors[order]
        cell_mask = None if cell_mask is None else cell_mask[order]
    return path, size_factors, cell_mask


def _try_load_existing_de_result(
    output_path: "Path",
    *,
    force: bool,
    verbose: int | bool,
    fingerprint: dict,
) -> "RankGenesGroupsResult | None":
    """Return the existing result at ``output_path`` when ``force=False``
    and it was computed by a call with this ``fingerprint``, else ``None``."""
    if force or not reusable(output_path, "de_result", fingerprint, verbose):
        return None
    return RankGenesGroupsResult(output_path)


def _print_de_summary(
    verbose: int | bool,
    method_name: str,
    n_completed: int,
    n_groups: int,
    n_tested_list: "list[int]",
    n_genes: int,
) -> None:
    """Print verbose ≥ 1 summary for a DE run (t-test / NB-GLM)."""
    if int(verbose) >= 1 and n_tested_list:
        _mean = int(sum(n_tested_list) / len(n_tested_list))
        _pct = 100.0 * _mean / n_genes if n_genes else 0
        print(
            f"[cx] {method_name}: {n_completed}/{n_groups} perturbations "
            f"complete, mean {_mean}/{n_genes} genes tested ({_pct:.0f}%)"
        )


def _print_de_perturbation_verbose(
    verbose: int | bool,
    label: str,
    n_tested: int,
    n_genes: int,
) -> None:
    """Print verbose ≥ 2 per-perturbation gene-count line."""
    if int(verbose) >= 2:
        _pct = 100.0 * n_tested / n_genes if n_genes else 0
        print(
            f"[cx] {label}: {n_tested}/{n_genes} genes tested "
            f"({_pct:.0f}%), {n_genes - n_tested} filtered"
        )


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

    Input data **should already be normalized and log-transformed** (for example
    using `scanpy.pp.normalize_total` followed by `scanpy.pp.log1p`). To maintain
    backward compatibility with Scanpy-style workflows, count-like inputs are
    automatically normalized and log-transformed in streaming fashion, with a
    warning to encourage explicit preprocessing upstream.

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
        Maximum memory budget in GB. Used for automatic chunk size calculation.
        When ``None`` (default), detects available system memory via ``psutil``.
        For HPC environments, set this to your SLURM ``--mem`` value
        (e.g., ``memory_limit_gb=128``).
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

    path = resolve_data_path(data)
    output_path = resolve_output_path(
        path, suffix="t_test", data_name=data_name,
        output_path=output_path,
    )

    fingerprint = _de_fingerprint(
        path, call_args, method="t_test",
        perturbation_column=perturbation_column, control_label=control_label,
    )
    if (r := _try_load_existing_de_result(
        output_path, force=force, verbose=verbose,
        fingerprint=fingerprint,
    )):
        return r
    resume = resume and not force

    backed = read_backed(path)
    try:
        # Calculate adaptive chunk_size if not provided
        if cell_chunk_size is None:
            cell_chunk_size = calculate_optimal_chunk_size(
                backed.n_obs, backed.n_vars,
                available_memory_gb=memory_limit_gb,
            )
            _messages.vprint(verbose, "t_test", f"cell_chunk_size={cell_chunk_size} (auto)")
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
        label_codes = pd.Categorical(labels, categories=groups).codes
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

    _t_test_disk_estimate = warn_if_disk_space_low(
        _t_test_disk_bytes(*shape, rest=rest),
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
        x_dtype=np.float32,  # the difference of means
        layers={
            "z_score": np.float64,  # t-statistic (converges to z for large n)
            "pvalue": np.float64,
            "pvalue_adj": np.float64,
            "logfoldchanges": np.float32,
            "pts": np.float32,
            **({"pts_rest": np.float32} if rest else {}),
        },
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
        is then required.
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
        no control samples) raises ``ValueError``.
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
        Layers: ``z_score``, ``pvalue``, ``pvalue_adj``, ``standard_error``,
        ``intercept`` (ln scale), ``pts``, ``converged`` (bool), and the
        dispersions each comparison tested at (``dispersion``), its gene-wise
        estimates (``dispersion_raw``) and trend (``dispersion_trend``);
        ``logfoldchange_raw`` holds the MLE fold change only when ``X`` is
        shrunk, and with a log2 base ``logfoldchange_raw_ln`` /
        ``standard_error_ln`` keep the ln-scale values :func:`~crispyx.tl.shrink_lfc`
        needs. ``var["pts_rest"]`` is the controls' fraction of expressing
        cells. ``obs["n_genes_tested"]`` counts the genes each perturbation
        was tested on, after the filters.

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

    # Check if dataset needs sorting for efficient I/O
    # Large datasets with many perturbations benefit from having cells sorted
    # by perturbation label, enabling contiguous reads instead of random access
    path = resolve_data_path(data)

    # Early-exit: if output already exists and force=False, reload without rerunning.
    # Use the original (pre-sort) path for output_path resolution so the location
    # is predictable for the caller regardless of internal sorting.
    _candidate_output_path = resolve_output_path(
        path, suffix="nb_glm", data_name=data_name,
        output_path=output_path,
    )
    # Identified by the caller's file: a sorted copy made below is an
    # implementation detail of this run.
    fingerprint = _de_fingerprint(
        path, call_args, method="nb_glm",
        perturbation_column=perturbation_column, control_label=control_label,
    )
    if (r := _try_load_existing_de_result(
        _candidate_output_path, force=force, verbose=verbose,
        fingerprint=fingerprint,
    )):
        return r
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
        if size_factors is not None:
            size_factors = _validate_size_factors(size_factors, backed.n_obs)
            input_labels = backed.obs[perturbation_column].astype(str).to_numpy()
    finally:
        backed.file.close()
    _validate_counts_chunk(sample, context="nb_glm_test")
    if min_mu is None:
        min_mu = _default_min_mu(sample, verbose=verbose, name="nb_glm_test")
    del sample  # 1024 cells' (or 256 genes') counts, unbudgeted

    path, size_factors, _ = _sorted_input(
        path, perturbation_column=perturbation_column, control_label=control_label, size_factors=size_factors,
        input_labels=input_labels if size_factors is not None else None, fn_name="nb_glm_test", verbose=verbose,
        memory_limit_gb=memory_limit_gb,
    )

    backed = read_backed(path)
    try:
        gene_symbols = ensure_gene_symbol_column(backed, gene_name_column)
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' was not found in adata.obs. Available columns: {list(backed.obs.columns)}"
            )
        obs_df = backed.obs[[perturbation_column] + covariates].copy()
        labels = label_strings(obs_df[perturbation_column])
        control_label = resolve_control_label(list(labels), control_label)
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
    finally:
        backed.file.close()

    n_cells_total = obs_df.shape[0]
    if size_factors is None:
        size_factors = _global_size_factors(path, size_factor_method, chunk_size, labels, control_label)

    offset = np.log(np.clip(size_factors, 1e-8, None))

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
            for rows, mask in zip(rows_in_fit, masks):
                # A slice on a file sorted by perturbation (one contiguous
                # read), else ascending row indices: file order either way.
                group = sp.csr_matrix(backed.X[rows, :], dtype=np.float64)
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
                # each gene's refit is its own, so they run a block at a time.
                # With many cells, a gene per task on the fit's threads (which
                # share the block): 4.75x at 536k cells. With few, a refit's
                # NumPy calls are too short to leave the GIL free, and threads
                # cost 25% at 8.6k.
                import numba

                ape_threads = numba.get_num_threads() if design.shape[0] >= 100_000 else 1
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
                        n_jobs=ape_threads,
                        batch_size=1,
                        backend="threading",
                        min_mu=0.0,
                    )
                    shrunk_lfc[cols] = shrunk_coef[column, :]
                result["logfc"] = shrunk_lfc
                result["se"] = shrunk_se
            results.append(result)
        return failed + results

    n_groups = len(candidates)
    
    # Determine output path first (needed for checkpoint)
    output_path = resolve_output_path(
        path,
        suffix="nb_glm",
        data_name=data_name,
        output_path=output_path,
    )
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
    budget_gb = _resolve_memory_limit_bytes(memory_limit_gb, "nb_glm_test") / 1e9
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
                    yield np.arange(start, start + rows.size), backed.X[_rows_as_slice(rows), :]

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
    _nb_glm_disk_estimate = warn_if_disk_space_low(
        _nb_glm_disk_bytes(*shape),
        output_path,
        context="nb_glm_test",
    )
    _messages.print_disk_estimate(verbose, "nb_glm_test", _nb_glm_disk_estimate)

    # =====================================================================
    # The result file: one row per perturbation, written as each is fitted
    # =====================================================================
    shrunk = lfc_shrinkage_type == "apeglm"
    obs = _result_obs(candidates, perturbation_column)
    var = pd.DataFrame({"pts_rest": pts_rest}, index=pd.Index(gene_symbols).astype(str))
    # X holds the LFC (shrunk or not), in lfc_base. shrink_lfc needs the
    # ln-scale MLE values; with a log2 base they are kept as separate *_ln
    # layers, with an ln base the main layers already are.
    layers = {"z_score": np.float64, "pvalue": np.float64, "pvalue_adj": np.float64}
    if shrunk:
        layers["logfoldchange_raw"] = np.float64  # the MLE LFC
    layers["intercept"] = np.float64  # MLE intercept (ln-scale) for shrink_lfc
    layers["standard_error"] = np.float64
    if lfc_base == "log2":
        layers["logfoldchange_raw_ln"] = np.float64
        layers["standard_error_ln"] = np.float64
    layers.update(dispersion=np.float64, dispersion_raw=np.float64, dispersion_trend=np.float64)
    layers["converged"] = np.bool_
    layers["pts"] = np.float32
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
            "original_dataset_path": str(path),  # For shrink_lfc to reload data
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
        x_dtype=np.float64,
        layers=layers,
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
        # IRLS runs its gene batches (~100 MB of work arrays each) on the
        # workers' threads, which number the cores asked for in all.
        irls_threads_mb = requested_n_jobs * 200
        # 1 GB for the parent's own growth while the workers fit (its result
        # arrays, memory the allocator keeps).
        base_memory_mb = control_matrix.nnz * 12 / 1e6 + largest_group_mb + irls_threads_mb + 1000
        usable_mb = budget_gb * 1000 * 0.8 - base_memory_mb  # 20% headroom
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

    def _fit_two_group_worker(group_idx: int, label: str, backed_x, rows) -> dict:
        """One perturbation against the control summary; same result as the
        other workers, natural-log LFC and SE."""
        # Sparse throughout: a large group (a non-targeting guide fitted as a
        # perturbation) would not fit in memory densely.
        y = sp.csr_matrix(backed_x[rows, :], dtype=np.float64)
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
    out = {key: run.file[key] for key in ["X", *(f"layers/{name}" for name in layers)]}
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0

    def _write_result_row(res: dict, label: str) -> None:
        idx = candidate_to_idx[label]
        out["X"][idx] = res["logfc"] / lfc_scale
        out["layers/z_score"][idx] = res["statistic"]
        out["layers/pvalue"][idx] = res["pvalue"]
        if shrunk:
            out["layers/logfoldchange_raw"][idx] = res["logfc_raw"] / lfc_scale
        out["layers/intercept"][idx] = res["intercept"]
        out["layers/standard_error"][idx] = res["se"] / lfc_scale
        if lfc_base == "log2":
            out["layers/logfoldchange_raw_ln"][idx] = res["logfc_raw"]
            out["layers/standard_error_ln"][idx] = res["se"]
        out["layers/dispersion"][idx] = res["dispersion"]
        out["layers/dispersion_raw"][idx] = res["dispersion_raw"]
        out["layers/dispersion_trend"][idx] = res["dispersion_trend"]
        out["layers/converged"][idx] = res["converged"]
        out["layers/pts"][idx] = res["pts"]

    def _write_failed_row(label: str) -> None:
        # NaN, not the file's zeros: a p-value of 0 would report every gene
        # as significant for it.
        idx = candidate_to_idx[label]
        for key, dataset in out.items():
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
                return [{"group_idx": i, "error": f"{type(exc).__name__}: {exc}"} for i in kwargs["group_idxs"]]

        def _worker_args(labels_in_fit: list[str]) -> dict:
            return dict(
                labels_in_fit=labels_in_fit, group_idxs=[candidate_to_idx[label] for label in labels_in_fit],
                path=path, rows_in_fit=[group_rows[label] for label in labels_in_fit],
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
        scanpy_format=scanpy_format, fingerprint=fingerprint, uns={"profiling": profiling_uns},
    )


# =============================================================================
# Fixed-offset NB test: each perturbation on its own cells, the controls as
# a per-stratum baseline
# =============================================================================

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
    weigh far more than its expectation does. ``Var Y_b = v[b] = S1_b mu_b +
    alpha S2_b mu_b^2``. All of them follow from ``mean``, the strata's
    ``S1`` and ``S2``, the dispersion and two per-gene sums, so these are
    what is held (no further strata x genes array); :class:`_StrataVariance`
    forms the rest for the genes it needs."""

    mean: np.ndarray            # (strata, genes)
    has_controls: np.ndarray    # (strata,)
    s1: np.ndarray              # (strata,): sum s over the stratum's controls
    s2: np.ndarray              # (strata,): sum s^2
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


def _offset_baseline(
    blocks, size_factors: np.ndarray, strata: np.ndarray, n_strata: int, n_genes: int,
    *, dispersion: "float | np.ndarray | None", shrink: bool, min_mean_for_dispersion: float = 0.5,
) -> _OffsetBaseline:
    """One pass over the control cells.

    ``blocks`` yields ``(rows, csr)``: positions into ``size_factors`` /
    ``strata`` and those cells' counts. The baseline of stratum ``b`` is
    ``m_g (sum y + 1) / (m_g sum s + 1)`` over its controls: the stratum's
    mean with a prior worth one count at the pooled control mean ``m_g``
    (one stratum: exactly ``m_g``). A stratum whose controls have no count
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
    residuals are about the stratum's own mean ``mu_b = sum y / S`` (``S =
    sum s``), which takes a degree of freedom from each stratum: with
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
    sy = np.zeros((n_strata, n_genes))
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
        sy += (onehot @ csr).toarray()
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
    pooled = sy.sum(axis=0) / s1.sum()
    mean = np.full((n_strata, n_genes), np.nan)
    mean[has_controls] = pooled * (sy[has_controls] + 1.0) / (pooled * s1[has_controls][:, None] + 1.0)
    if dispersion is not None:
        final = np.broadcast_to(np.asarray(dispersion, dtype=np.float64), (n_genes,)).astype(np.float64)
        raw = trend = np.full(n_genes, np.nan)
        prior_var = float("nan")
    else:
        # A stratum of one control has no residual about its own mean (both
        # its terms are zero in exact arithmetic) and is left out.
        usable = has_controls & (n_per_stratum >= 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            S, S2, S3 = (x[usable][:, None] for x in (s1, s2, s3))
            mu = sy[usable] / S
            residual_ss = syy[usable] - 2 * mu * ssy[usable] + mu ** 2 * S2
            numerator = (residual_ss - mu * (S - S2 / S)).sum(axis=0)
            estimate = numerator / (mu ** 2 * (S2 - 2 * S3 / S + S2 ** 2 / S ** 2)).sum(axis=0)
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
    # The two per-gene sums behind the delta method (see _StrataVariance):
    # over the strata with controls, at the dispersion tested at.
    held_mean = mean[has_controls]
    s1_held, s2_held = s1[has_controls], s2[has_controls]
    return _OffsetBaseline(
        mean=mean, has_controls=has_controls, s1=s1, s2=s2, pooled_fit=s1_held @ held_mean / s1.sum(),
        var_sum=s1_held @ held_mean + final * (s2_held @ held_mean ** 2), pooled_mean=pooled, dispersion=final,
        dispersion_raw=raw, dispersion_trend=trend, prior_var=prior_var, nnz=nnz, total=total, n_cells=n_cells,
    )


@dataclass(frozen=True)
class _DesignBaseline:
    """The controls fitted once on a covariate design: per gene the
    coefficients (NaN where the fit did not converge), their Fisher
    information ``X0' W0 X0`` (the inverse of their covariance), the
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
    control_counts: sp.csc_matrix, size_factors: np.ndarray, design: np.ndarray,
    *, dispersion: "float | np.ndarray | None", shrink: bool, min_mu: float, block_genes: int, threads: int,
    spare_bytes: float,
) -> _DesignBaseline:
    """The controls' GLM on ``design`` (intercept first), with DESeq2's
    dispersion steps on the controls alone unless ``dispersion`` is given
    (the MAP step only with ``shrink``):
    :func:`~crispyx.de.glm.fit_glm_deseq2` with no coefficient under test. Its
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
    n_genes, k = coef.shape
    information = np.empty((n_genes, k, k))
    share = min(256e6, spare_bytes / 4)
    step = max(1, min(block_genes, int(share // (8 * design.shape[0])), int(share // (16 * k * k))))
    buffer_mb = min(64.0, spare_bytes / 4e6)
    workers = max(1, min(threads, 8))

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
    return _DesignBaseline(
        coef=coef, information=information, dispersion=fit.dispersion, dispersion_raw=fit.genewise_dispersion,
        dispersion_trend=fit.trend,
        prior_var=float(fit.prior_var), nnz=np.asarray(control_counts.getnnz(axis=0)).ravel(),
        total=np.asarray(control_counts.sum(axis=0), dtype=np.float64).ravel(), n_cells=control_counts.shape[0],
    )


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
    them all. :meth:`form` is the bilinear form ``a' C b`` of two sums by
    unit (units x genes); :meth:`grouped_form` is ``sum_c A_c' C A_c`` over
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
        """``inv_y^2 v``, ``inv_y v`` and ``shrink`` for the perturbation's
        strata and the genes ``cols`` (every stratum here has controls), and
        ``v`` summed over all strata."""
        if self._cols is not cols:
            base = self._baseline
            s1, s2 = base.s1[self._strata, None], base.s2[self._strata, None]
            mu = self._mean[:, cols]
            fitted = s1 * mu
            inv_y = 1.0 / (fitted + 1.0)
            var_cross = inv_y * (fitted + base.dispersion[cols] * s2 * mu * mu)
            pooled = base.pooled_fit[cols]
            with np.errstate(divide="ignore"):
                shrink = np.where(pooled > 0, 1.0 / ((pooled * s1 + 1.0) * (base.s1.sum() * pooled)), 0.0)
            self._cols = cols
            self._cache = (inv_y * var_cross, var_cross, shrink, base.var_sum[cols])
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
        self._cols = None

    def floats_per_gene(self, n_pairs: int, n_groups: int) -> int:
        """The dense floats the final pass holds at its peak per gene: the
        pair sums with their block's product and B's, the unit sums, the
        information gathered for the genes and the solve's LU copy of it,
        the clusters' sums by column and their solve, and the clusters'
        scores and information."""
        k = self.n_units
        return 3 * n_pairs + 4 * k + 2 * k * k + 2 * k * n_groups + 8 * n_groups

    def unit_rows(self, cells: "slice | np.ndarray") -> sp.csr_matrix:
        return sp.csr_matrix(self._design[cells])

    def _solve(self, rhs: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """``(X0' W0 X0)^-1 rhs`` per gene of ``cols``, ``rhs`` (genes x columns x m)."""
        if self._cols is not cols:
            self._cols, self._information = cols, self._baseline.information[cols]
        return np.linalg.solve(self._information, rhs)

    def form(self, a: np.ndarray, b: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return np.einsum("kg,gk->g", a, self._solve(b.T[:, :, None], cols)[:, :, 0])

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
    held above ``ln(min_mu) - ln(mean baseline)`` (the fitted-mean floor) and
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
            lo = np.log(min_mu) - np.log(bsum / n_cells)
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


def _cluster_variance(excess: np.ndarray, b: np.ndarray, n_informative: np.ndarray, *, min_perturbations: int):
    """The between-cluster variance ``tau^2`` of each gene's fold change, by
    the method of moments pooled over perturbations.

    In cluster ``c`` of a perturbation the fold change is ``beta + b_c``,
    ``Var b_c = tau^2``. With ``U_c`` and ``I_c`` the cluster's score and
    information at the fitted ``beta`` (``I = sum I_c``), ``E sum U_c^2 =
    sum I_c (1 - I_c / I) + tau^2 (sum I_c^2 - 2 sum I_c^3 / I + (sum
    I_c^2)^2 / I^2)``: the first term is the expectation without a cluster
    effect, less the degree of freedom ``beta`` takes, as for the controls'
    dispersion. ``excess`` and ``b`` are each gene's sums over its
    informative perturbations of ``sum U_c^2`` less the first term, and of
    the coefficient of ``tau^2``. A gene with at least ``min_perturbations``
    informative perturbations gets its own estimate, the others the one
    pooled over every gene; estimates are clipped at 0. Returns
    ``(tau2, pooled)``; ``pooled`` is NaN when no perturbation is
    informative (and ``tau2`` 0)."""
    total_b = float(b.sum())
    if total_b <= 0:
        return np.zeros_like(excess), float("nan")
    pooled = max(float(excess.sum()) / total_b, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.clip(excess / b, 0.0, None)
    return np.where(n_informative >= min_perturbations, own, pooled), pooled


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
    column, it is the closed form: the stratum's control mean
    ``m_g (sum y + 1) / (m_g sum s + 1)``, with a prior worth one count at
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
    baseline is its fitted control mean, floored at ``min_mu``. This is the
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
    perturbation's cells.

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
        scores, pooled over the perturbations with cells in at least two
        clusters (a sandwich estimate from a perturbation's 2-4 guides
        alone is too variable to test with, and undefined for one guide);
        a gene with fewer than 10 such perturbations gets the estimate
        pooled over all genes; the clusters' scores' share of the
        baseline's error is taken out first. ``beta`` is unchanged. Also
        stored: ``standard_error_model`` (``sqrt(1/I + V_base)``), ``clusters_effective``
        (``1 / sum_c (I_c/I)^2``),
        ``var["cluster_variance"]`` (``tau^2``, natural-log scale),
        ``obs["n_clusters"]`` and ``uns["cluster_variance_pooled"]``.
        ``tau^2`` pooled over perturbations is right for the genes a
        perturbation leaves alone, which decide the false-discovery rate;
        unequal knockdown also spreads a strong effect in proportion to its
        size, which it understates. With ``strata`` on the same column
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
        ``strata x genes`` floats, or with ``covariates`` the controls'
        sparse counts plus ``genes x columns`` coefficients.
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
    if dispersion is not None:
        dispersion = np.asarray(dispersion, dtype=np.float64)
        if not np.isfinite(dispersion).all() or (dispersion <= 0).any():
            raise ValueError(f"{name}: dispersion must be positive and finite")

    path = resolve_data_path(data)
    output_path = resolve_output_path(path, suffix="nb_offset", data_name=data_name, output_path=output_path)
    cell_mask = _resolve_axis_mask(cell_mask, path, "obs", name="cell_mask")
    gene_mask = _resolve_axis_mask(gene_mask, path, "var", name="gene_mask")
    call_args.update(cell_mask=cell_mask, gene_mask=gene_mask)  # names and booleans that agree, one result
    fingerprint = _de_fingerprint(
        path, call_args, method="nb_offset", perturbation_column=perturbation_column, control_label=control_label,
    )
    if (existing := _try_load_existing_de_result(output_path, force=force, verbose=verbose, fingerprint=fingerprint)):
        return existing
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
        if size_factors is not None or cell_mask is not None:
            input_labels = backed.obs[perturbation_column].astype(str).to_numpy()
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

    path, size_factors, cell_mask = _sorted_input(
        path, perturbation_column=perturbation_column, control_label=control_label, size_factors=size_factors,
        input_labels=input_labels if size_factors is not None or cell_mask is not None else None, fn_name=name,
        verbose=verbose, memory_limit_gb=memory_limit_gb, cell_mask=cell_mask,
    )

    backed = read_backed(path)
    try:
        gene_symbols = np.asarray(ensure_gene_symbol_column(backed, gene_name_column))[kept_genes]
        labels = label_strings(backed.obs[perturbation_column])
        if cell_mask is not None:
            # Cells outside the mask carry a label no candidate or control has.
            labels = np.where(cell_mask, labels.astype(object), _OUTSIDE_MASK)
        kept_labels = labels if cell_mask is None else labels[cell_mask]
        control_label = resolve_control_label(list(kept_labels), control_label)
        candidates = perturbation_candidates(kept_labels, control_label, perturbations)
        control_mask = labels == control_label
        control_rows = np.flatnonzero(control_mask)
        if control_rows.size == 0:
            raise ValueError("Control group contains no cells")
        observed = set(pd.unique(labels))
        for label in candidates:
            if label not in observed:
                raise ValueError(f"Perturbation '{label}' contains no cells")
        if strata is None:
            stratum_codes, stratum_names = np.zeros(labels.size, dtype=np.int64), np.array(["all"])
        else:
            values = backed.obs[strata].astype(str).to_numpy()
            if cell_mask is None:
                stratum_codes, stratum_names = pd.factorize(values)
            else:  # the strata of the kept cells; the others' code is never read
                stratum_codes = np.zeros(labels.size, dtype=np.int64)
                stratum_codes[cell_mask], stratum_names = pd.factorize(values[cell_mask])
            stratum_codes = stratum_codes.astype(np.int64)
        cluster_codes = None
        if cluster is not None:
            values = backed.obs[cluster]
            unlabelled = int((values.isna().to_numpy() & ~control_mask & (labels != _OUTSIDE_MASK)).sum())
            if unlabelled:
                raise ValueError(f"{name}: obs[{cluster!r}] is missing for {unlabelled} perturbed cells")
            cluster_codes = pd.factorize(values.astype(str).to_numpy())[0].astype(np.int64)
        design_all = None
        if covariates:
            # The controls' design, with the same columns for every cell. A
            # level of a categorical covariate that no control falls in is
            # not estimable: the cells in it carry no baseline, and the level
            # is replaced by one with controls before the one-hot encoding
            # (their rows are never fitted), so the reference level and
            # every column have controls and the design keeps full rank.
            frame = backed.obs[covariates].copy()
            unsupported_cell = np.zeros(labels.size, dtype=bool)
            for column in covariates:
                series = frame[column]
                if series.dtype.kind in {"O", "U"} or isinstance(series.dtype, pd.CategoricalDtype):
                    values = series.astype(str).to_numpy()
                    missing = ~np.isin(values, np.unique(values[control_rows]))
                    if cell_mask is not None:
                        missing &= cell_mask
                        values = np.where(cell_mask, values, values[control_rows[0]])  # no level of their own
                    if missing.any():
                        unsupported_cell |= missing
                        values = values.copy()
                        values[missing] = values[control_rows[0]]
                    frame[column] = values
            design_all, columns = build_design_matrix(
                frame, covariate_columns=covariates, perturbation_indicator=np.zeros(labels.size), intercept=True,
            )
            keep_column = np.arange(design_all.shape[1]) != columns.index("perturbation")
            design_all = np.ascontiguousarray(design_all[:, keep_column])
            columns = [c for c, k in zip(columns, keep_column) if k]
            check_full_rank(design_all[control_rows], columns, f"{name}, the controls' design")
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

    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    # One pass over the controls: the baseline, the dispersion, the filters' counts.
    if design_all is None:
        backed = read_backed(path)
        try:
            def control_blocks():
                for start in _releasing(range(0, control_rows.size, 4096)):
                    rows = control_rows[start:start + 4096]
                    block = backed.X[_rows_as_slice(rows), :]
                    yield rows, (block if gene_columns is None else sp.csr_matrix(block)[:, gene_columns])

            baseline = _offset_baseline(
                control_blocks(), size_factors, stratum_codes, n_strata, n_genes, dispersion=dispersion,
                shrink=shrink_dispersion,
            )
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
        if information_bytes > 0.9 * budget:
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
        inputs_bytes = (
            sum(a.nbytes for a in (control_counts.data, control_counts.indices, control_counts.indptr))
            + design_all.nbytes + control_design.nbytes
        )
        block_genes = int(min(n_genes, max(
            _MIN_BLOCK_GENES, (budget - inputs_bytes) * 0.5 / (control_rows.size * 8 * _DENSE_ARRAYS_PER_FIT),
        )))
        _messages.vprint(verbose, name, f"fitting the {control_rows.size} controls on {design_all.shape[1]} columns, "
                                        f"{block_genes} genes at a time")
        # held while the information is formed: it, the controls' counts, the
        # designs, and the fit's per-gene arrays (coefficients, their errors
        # and converged copy, dispersions and the like); the step's waves take
        # what is left, and never less than a twentieth of the budget
        held = information_bytes + inputs_bytes + 8 * n_genes * (3 * design_all.shape[1] + 16)
        baseline = _design_baseline(
            control_counts, size_factors[control_rows], control_design, dispersion=dispersion,
            shrink=shrink_dispersion, min_mu=min_mu, block_genes=block_genes, threads=max(1, _resolve_n_jobs(n_jobs)),
            spare_bytes=max(budget - held, 0.05 * budget),
        )
        del control_design
        del control_counts
        has_baseline_cell = ~unsupported_cell
        no_baseline = "some covariate levels have no control cell"
    drop_file_cache(path)
    orphan_cells = int((~has_baseline_cell & ~control_mask & (labels != _OUTSIDE_MASK)).sum())
    if orphan_cells:
        _messages.warn(
            name, f"{no_baseline}; their {orphan_cells} perturbed cells carry no baseline and are left out of the fits.",
        )
    n_control = baseline.n_cells
    pts_rest = (baseline.nnz / max(n_control, 1)).astype(np.float32)

    group_rows = _group_rows(labels, candidates)
    # A fit holds a block of cells dense in about five cells x genes arrays
    # (baseline, mean, weight, their products), and every thread fits at
    # once: the threads' blocks together take a tenth of the budget left
    # beside the covariate baseline's information, held for the run, so
    # they fit beside the baseline; so do the final passes' arrays, a gene
    # block at a time within block_bytes.
    n_threads = max(1, _resolve_n_jobs(n_jobs))
    held = 0 if design_all is None else baseline.information.nbytes
    free = budget - held
    block_cells = int(max(16, min(65536, free * 0.1 / (n_threads * n_genes * 8 * 5))))
    block_bytes = free * 0.1 / n_threads

    n_groups = len(candidates)
    shape = (n_groups, n_genes)
    _messages.print_disk_estimate(
        verbose, name, warn_if_disk_space_low(_nb_glm_disk_bytes(*shape), output_path, context=name),
    )
    obs = _result_obs(candidates, perturbation_column)
    if cluster is not None:
        obs["n_clusters"] = [
            np.unique(cluster_codes[rows][has_baseline_cell[rows]]).size
            for rows in (group_rows[label] for label in candidates)
        ]
    var = pd.DataFrame({"pts_rest": pts_rest}, index=pd.Index(gene_symbols).astype(str))
    layers = {"z_score": np.float64, "pvalue": np.float64, "pvalue_adj": np.float64, "intercept": np.float64,
              "standard_error": np.float64}
    if lfc_base == "log2":
        layers["logfoldchange_raw_ln"] = np.float64
        layers["standard_error_ln"] = np.float64
    layers.update(dispersion=np.float64, dispersion_raw=np.float64, dispersion_trend=np.float64)
    layers["converged"] = np.bool_
    layers["pts"] = np.float32
    if cluster is not None:
        layers.update(standard_error_model=np.float64, clusters_effective=np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
            "original_dataset_path": str(path),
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
        x_dtype=np.float64, layers=layers,
    )
    out = {key: run.file[key] for key in ["X", *(f"layers/{layer}" for layer in layers)]}
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0
    candidate_to_idx = {label: idx for idx, label in enumerate(candidates)}
    completed: list[str] = list(run.progress.get("completed", []))
    done = set(completed)
    to_run = [label for label in candidates if label not in done]
    if run.resumed:
        _messages.vprint(verbose, name, f"Resuming: {len(completed)}/{n_groups} perturbations already done")
    interval = _get_checkpoint_interval(n_groups, checkpoint_interval)
    # Each gene's sums over its informative perturbations for tau^2 (see
    # _cluster_variance), saved with every checkpoint so a resumed run has
    # exactly those of the perturbations it lists as done.
    cluster_sums = None
    if cluster is not None:
        cluster_sums = {"excess": np.zeros(n_genes), "b": np.zeros(n_genes), "n": np.zeros(n_genes)}
        for key, packed in run.progress.get("cluster_sums", {}).items():
            cluster_sums[key] = _unpack_floats(packed, n_genes)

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
        s, codes = size_factors[rows], stratum_codes[rows]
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
            res["informative"] = tested & result["informative"]
            for key in ("cluster_excess", "cluster_b", "cluster_w2"):
                res[key] = np.where(tested, result[key], np.nan)
        return res

    def write(res: dict) -> None:
        idx = candidate_to_idx[res["label"]]
        out["X"][idx] = res["lfc"] / lfc_scale
        out["layers/z_score"][idx] = res["statistic"]
        out["layers/pvalue"][idx] = res["pvalue"]
        out["layers/intercept"][idx] = res["intercept"]
        out["layers/standard_error"][idx] = res["se"] / lfc_scale
        if lfc_base == "log2":
            out["layers/logfoldchange_raw_ln"][idx] = res["lfc"]
            out["layers/standard_error_ln"][idx] = res["se"]
        out["layers/dispersion"][idx] = baseline.dispersion
        out["layers/dispersion_raw"][idx] = baseline.dispersion_raw
        out["layers/dispersion_trend"][idx] = baseline.dispersion_trend
        out["layers/converged"][idx] = res["converged"]
        out["layers/pts"][idx] = res["pts"]
        if cluster_sums is not None:
            out["layers/standard_error_model"][idx] = res["se"] / lfc_scale
            with np.errstate(divide="ignore"):
                out["layers/clusters_effective"][idx] = 1.0 / res["cluster_w2"]
            informative = res["informative"]
            cluster_sums["excess"][informative] += res["cluster_excess"][informative]
            cluster_sums["b"][informative] += res["cluster_b"][informative]
            cluster_sums["n"][informative] += 1

    def write_failed(label: str) -> None:
        idx = candidate_to_idx[label]
        for dataset in out.values():
            dataset[idx] = np.nan if dataset.dtype.kind == "f" else 0

    def fit_or_fail(label: str, y: sp.csr_matrix, rows: np.ndarray) -> tuple[str, "dict | Exception"]:
        try:
            return label, fit(label, y, rows)
        except Exception as exc:  # reported per perturbation; the run goes on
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
                y = sp.csr_matrix(backed.X[rows, :], dtype=np.float64)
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
    late_uns = None
    if cluster_sums is not None:
        tau2, pooled = _cluster_variance(
            cluster_sums["excess"], cluster_sums["b"], cluster_sums["n"], min_perturbations=_MIN_CLUSTER_PERTURBATIONS,
        )
        if np.isnan(pooled):
            _messages.warn(
                name, f"no perturbation has fitted cells in two clusters of obs[{cluster!r}], so tau^2 cannot be "
                      "estimated; the standard errors are the model's, sqrt(1/I + V_base).",
            )
        else:
            own = int((cluster_sums["n"] >= _MIN_CLUSTER_PERTURBATIONS).sum())
            _messages.vprint(
                verbose, name, f"cluster variance tau^2 (ln scale): median {np.median(tau2):.3g} over genes, "
                               f"pooled {pooled:.3g}; {own} of {n_genes} genes with their own estimate",
            )
        _apply_cluster_variance(run.file, tau2, lfc_scale=lfc_scale, log2=lfc_base == "log2")
        _write_columns(run.file, run.file["var"], {"cluster_variance": tau2}, unit="genes")
        late_uns = {"cluster_variance_pooled": pooled}
    _messages.print_saving(verbose, name, output_path)
    return _finish_result(
        run, output_path, obs=obs, method="nb_offset", corr_method=corr_method, scanpy_format=scanpy_format,
        fingerprint=fingerprint, uns=late_uns,
    )


# Informative perturbations (cells in two clusters) a gene needs for its own tau^2.
_MIN_CLUSTER_PERTURBATIONS = 10


def _pack_floats(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f8").tobytes()).decode("ascii")


def _unpack_floats(packed: str, n: int) -> np.ndarray:
    values = np.frombuffer(base64.b64decode(packed), dtype="<f8").astype(np.float64)
    if values.shape != (n,):
        raise ValueError(f"checkpoint holds {values.size} values where {n} were expected")
    return values


def _apply_cluster_variance(handle: h5py.File, tau2: np.ndarray, *, lfc_scale: float, log2: bool) -> None:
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
        if log2:
            handle["layers/standard_error_ln"][sl] = se_ln
        handle["layers/z_score"][sl] = z
        handle["layers/pvalue"][sl] = np.where(np.isfinite(z), 2.0 * norm.sf(np.abs(z)), np.nan)


def _result_obs(candidates: list[str], perturbation_column: str) -> pd.DataFrame:
    """The ``obs`` of a DE result: one row per perturbation, the label as the
    index and as the ``perturbation_column`` column. The column is the index
    itself, so the two agree in values and dtype even when empty (anndata
    refuses the shared name otherwise; a list or array would type an empty
    column differently)."""
    obs_index = pd.Index(candidates, name="perturbation").astype(str)
    obs = pd.DataFrame(index=obs_index)
    obs[perturbation_column] = obs_index.copy()
    return obs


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
        x_dtype=np.float64,
        layers={
            "z_score": np.float64, "pvalue": np.float64, "pvalue_adj": np.float64,
            "logfoldchanges": np.float64, "u_statistic": np.float64, "pts": np.float32,
            **({"pts_rest": np.float32} if rest else {}),
        },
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


def _check_rest_labels(labels: np.ndarray) -> None:
    """Raise unless ``reference="rest"`` is unambiguous and leaves every group
    a rest: no group is named "rest", and at least two are labelled."""
    if (labels == REST).any():
        raise ValueError(
            "reference='rest' compares each group with all other cells, but a group is named 'rest': "
            "rename it to compare each group with all others, or to use it as the control"
        )
    if pd.unique(labels[labels != UNLABELLED]).size < 2:
        raise ValueError("reference='rest' needs at least two labelled groups: with one, the rest is empty")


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

    _wilcoxon_disk_estimate = warn_if_disk_space_low(
        _wilcoxon_disk_bytes(n_groups, n_genes),
        output_path,
        context="wilcoxon_test",
    )
    _messages.print_disk_estimate(verbose, "wilcoxon_test", _wilcoxon_disk_estimate)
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
        n_excluded = int((batch_codes < 0).sum())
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
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False,
                start_chunk=current_chunk, warn_slow_axis=False,
            ):
                timer.lap("read")
                if not dtype_checked:
                    _check_wilcoxon_input(block)
                    dtype_checked = True

                csr_block = sp.csr_matrix(block)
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
                for idx, label in enumerate(candidates):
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

    Input data **must already be library-size normalised and log-transformed**.
    The function operates directly on the provided matrix without additional
    preprocessing. As a safeguard, the first sparse chunk is inspected and a
    warning is emitted if the data appear to be raw counts (integer or
    count-like floats), encouraging explicit preprocessing upstream.
    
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
        checkpoint, at the first unfinished gene chunk (or perturbation
        batch, on the streaming path). Only a checkpoint from this crispyx
        version and a call with the same input and result-affecting
        parameters is used; any other is discarded with a warning. The
        resolved ``chunk_size`` is part of the call's identity, so pass the
        same value (or leave both on auto with the same memory). Partial
        results live in a hidden ``.<output name>.resume`` directory until
        the output is written. False, or ``force=True``, starts over.
    checkpoint_interval
        Number of gene chunks between checkpoint saves. If None, auto-determined
        based on dataset size.
    scanpy_format
        If True, write Scanpy-compatible ``uns['rank_genes_groups']`` structure
        in addition to the layer-based storage. Adds ~2-6 seconds of I/O overhead
        for large datasets. Default False for performance.
    memory_limit_gb
        Maximum memory budget in GB. Controls whether the streaming path is
        used for very large datasets. When ``None`` (default), detects
        available system memory via ``psutil``. For HPC environments with
        fixed allocations, set this to your SLURM ``--mem`` value
        (e.g., ``memory_limit_gb=128``).
    force
        If True, rerun the analysis even when the output h5ad file already
        exists. If False (default), an existing result is loaded instead of
        rerun when it was computed from the same input file (path, size,
        modification time) with the same result-shaping arguments, as
        recorded in its ``uns["crispyx"]``; otherwise it is recomputed.
    format_mismatch_policy
        How to handle a source stored as CSR. The test streams the matrix by
        gene (column) chunks, which on CSR re-reads the *whole* matrix once per
        chunk and holds it in memory -- typically ~100x more I/O than CSC:

        * ``"auto"`` (default): measure the source's read throughput and
          convert only when the re-reads would actually cost more than one
          conversion does -- roughly, a large file on a slow (networked)
          filesystem streamed in many chunks. A file that re-reads in
          milliseconds is streamed as-is, silently. See
          ``crispyx.io.convert.resolve_auto_format_mismatch_policy``.
        * ``"convert"``: always convert the source to CSC in a temporary file
          beside ``output_path`` (bounded-memory streaming via
          :func:`crispyx.pp.convert_to_csc`, honouring ``memory_limit_gb``)
          and stream from that; the temporary file is removed before
          returning. Needs ~2x the source file's size in free disk space
          there; when that is not available the call falls back to ``"warn"``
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

    path = resolve_data_path(data)
    output_suffix = "wilcoxon_stratified" if batch_column is not None else "wilcoxon"
    output_path = resolve_output_path(
        path, suffix=output_suffix, data_name=data_name,
        output_path=output_path,
    )

    fingerprint = _de_fingerprint(
        path, call_args, method="wilcoxon",
        perturbation_column=perturbation_column, control_label=control_label,
    )
    if (r := _try_load_existing_de_result(
        output_path, force=force, verbose=verbose,
        fingerprint=fingerprint,
    )):
        return r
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
        
        # Calculate adaptive gene chunk_size if not provided.
        if chunk_size is None:
            chunk_size = calculate_wilcoxon_chunk_size(
                backed.n_obs, backed.n_vars, n_groups=len(candidates),
                available_memory_gb=memory_limit_gb,
            )
            _messages.vprint(verbose, "wilcoxon_test", f"chunk_size={chunk_size} (auto)")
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
    # re-reads the whole matrix once per chunk; stream_on_fast_axis resolves
    # that per format_mismatch_policy (temporary CSC copy beside the output
    # by default) before any X access.
    # =========================================================================
    with stream_on_fast_axis(
        path, axis=1, policy=format_mismatch_policy, fn_name="wilcoxon_test",
        scratch_dir=output_path.parent, chunk_size=chunk_size,
        memory_limit_gb=memory_limit_gb, verbose=verbose, resumable=resume and checkpoint_path.exists(),
    ) as stream_path:
        common = dict(
            gene_symbols=gene_symbols, perturbation_column=perturbation_column, labels=labels,
            candidates=candidates, n_genes=n_genes, chunk_size=chunk_size,
            min_cells_expressed=min_cells_expressed, min_pct_ctrl=min_pct_ctrl, min_pct_pert=min_pct_pert,
            min_mean_ctrl=min_mean_ctrl, min_mean_pert=min_mean_pert, tie_correct=tie_correct,
            corr_method=corr_method, output_path=output_path, checkpoint_path=checkpoint_path,
            checkpoint_interval=checkpoint_interval, scanpy_format=scanpy_format, verbose=verbose,
            resume=resume, fingerprint=fingerprint,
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
    codes = pd.Categorical(labels[labelled], categories=candidates).codes.astype(np.int64)
    n_cells = codes.size
    group_n = np.bincount(codes[codes >= 0], minlength=n_groups).astype(np.float64)[:, None]
    rest_n = n_cells - group_n
    groups = group_indicator(codes, n_groups)
    n_gene_chunks = -(-n_genes // chunk_size)
    interval = _get_checkpoint_interval(n_gene_chunks, checkpoint_interval)
    _messages.print_disk_estimate(verbose, "wilcoxon_test", warn_if_disk_space_low(
        _wilcoxon_disk_bytes(n_groups, n_genes, rest=True),
        output_path, context="wilcoxon_test",
    ))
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
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False,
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
                rest_sum = np.where(rest_expr > 0, np.asarray(block.sum(axis=0)) - group_sum, 0.0)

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
                def untested(values):
                    return np.where(tested, values, np.nan)

                _write_wilcoxon_chunk(
                    run.file, slc, auc=untested(auc), u=untested(u), z=untested(z),
                    p=untested(2 * norm.sf(np.abs(z))), lfc=untested(lfc),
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

    _wilcoxon_disk_estimate = warn_if_disk_space_low(
        _wilcoxon_disk_bytes(n_groups, n_genes),
        output_path,
        context="wilcoxon_test",
    )
    _messages.print_disk_estimate(verbose, "wilcoxon_test", _wilcoxon_disk_estimate)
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
                backed, axis=1, chunk_size=chunk_size, convert_to_dense=False,
                start_chunk=current_chunk, warn_slow_axis=False,
            ):
                timer.lap("read")
                if not dtype_checked:
                    _check_wilcoxon_input(block)
                    dtype_checked = True

                csr_block = sp.csr_matrix(block)  # Keep native dtype (float32)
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
                for idx, label in enumerate(candidates):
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


def _apeglm_worker_count(
    n_jobs: int, n_cells: int, batch_size: int, memory_limit_gb: float | None, control_bytes: float = 0.0
) -> int:
    """Workers for apeGLM shrinkage: ``n_jobs``, capped so the workers fit in
    ``memory_limit_gb`` (or the memory available, when ``None``) beside the
    dense controls the parent loads next (``control_bytes``): counted before
    they load, so the probe of a worker's size (:func:`_worker_base_mb`, a
    process of its own) runs while the job has the room.

    Each task carries one gene's counts, the two-column design and the log
    size factors (4 float64 vectors of ``n_cells``); a worker holds a batch
    of ``batch_size`` tasks and works on one gene at a time (about 8 more
    vectors). joblib also keeps up to two more batches per worker queued in
    the parent (its default ``pre_dispatch="2*n_jobs"``), so each worker
    accounts for three batches in all.
    """
    requested = _resolve_n_jobs(n_jobs)
    if requested <= 1:
        return 1  # no workers, so no probe of their size (_worker_base_mb)
    per_worker_mb = _worker_base_mb() + (3 * 4 * batch_size + 8) * n_cells * 8 / 1e6
    return min(
        requested,
        _estimate_max_workers(
            n_cells,
            1,
            memory_per_worker_mb=per_worker_mb,
            memory_limit_gb=memory_limit_gb,
            reserved_mb=control_bytes / 1e6,
        ),
    )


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
    batch_size: int = 128,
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
      the h5ad file, with each posterior mode in closed form. ~35× faster
      than full and maintains consistency with stored MLE coefficients.
    - **full**: Re-loads original count data and runs per-gene L-BFGS-B
      optimization. May produce different results from stored MLE for lowly
      expressed genes due to min_mu clamping differences in the likelihood.
    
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
          :func:`~crispyx.tl.shrink_lfc_arrays`. ~35× faster than "full" and maintains
          consistency with stored MLE coefficients.
        - ``"full"``: Full model re-fitting with L-BFGS-B per gene. Re-loads
          original count data. Note: May produce different results for lowly
          expressed genes due to min_mu clamping differences. Use "stats" for
          consistent shrinkage behavior. The refit's design is
          ``~ perturbation``, so a result fitted with ``covariates`` is
          refused (``nb_glm_test(..., lfc_shrinkage_type="apeglm")`` shrinks
          on the design with them).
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
        Number of parallel jobs for per-gene optimization (only used when
        method="full"). Default -1 uses all available cores.
    batch_size
        Number of genes per joblib batch (only used when method="full").
        Default: 128, matching PyDESeq2.
    profiling
        If True, enable timing and memory profiling. When enabled, stores
        profiling data in `adata.uns["profiling"]` with fields:
        - `shrinkage_seconds`: Time for lfcShrink operation
        - `shrinkage_peak_memory_mb`: Peak memory during shrinkage
        - `profiling_enabled`: True
        When False (default), `adata.uns["profiling"]` is set to "NA".
    memory_limit_gb
        Optional memory budget in gigabytes. With ``method="full"``, the
        number of parallel workers is capped so that they fit in the budget
        (``None``, the default, uses the memory currently available).
        ``method="stats"`` holds no per-worker data and ignores it, except
        that the file's fold changes are read once, rather than a block at a
        time per pass, when they fit a quarter of it.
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
        - `logfoldchange`: shrunken LFC values
        - `logfoldchange_raw`: original MLE LFC values (preserved)
        - `standard_error`: posterior SE reflecting shrinkage uncertainty
        - `X`: updated to the shrunken LFC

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
        control_label = _uns_value(uns, "control_label", "control")
        perturbation_column = _uns_value(uns, "perturbation_column", "perturbation")
        lfc_base = _uns_value(uns, "lfc_base", "log2")
        size_factors_global = read_elem(uns["size_factors"]) if "size_factors" in uns else None
        original_dataset_path = _uns_value(uns, "original_dataset_path")
        candidates = [str(g) for g in _h5_index(handle["obs"])]
        n_groups, n_genes = handle["X"].shape

    # MLE LFC in the file's base: X, unless X was already shrunk, in which
    # case nb_glm_test / shrink_lfc kept the MLE as logfoldchange_raw.
    mle_key = "layers/logfoldchange_raw" if "logfoldchange_raw" in layer_names else "X"
    # ln-scale MLE LFC and SE (apeGLM works on the ln scale). With a log2
    # base they are stored as *_ln layers; with an ln base the main layers
    # already hold them.
    if lfc_base == "ln":
        raw_key = mle_key
        se_key = "layers/standard_error_ln" if "standard_error_ln" in layer_names else "layers/standard_error"
    else:
        raw_key, se_key = "layers/logfoldchange_raw_ln", "layers/standard_error_ln"

    if profiling and profiler is not None:
        profiler.snapshot("after_load")
        profiler.reset_peak()
        profiler.start("shrinkage")

    budget = _resolve_memory_limit_bytes(memory_limit_gb, "shrink_lfc")

    def read_rows(handle: h5py.File, sl: slice) -> dict[str, np.ndarray]:
        rows = {"mle": handle[mle_key][sl], "raw": handle[raw_key][sl], "se": handle[se_key][sl]}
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
                yield (sl, *prepared(handle[raw_key][sl], handle[se_key][sl], sl))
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
        # Full model re-fitting with L-BFGS-B per gene
        logger.info("Using full model re-fitting (method='full')")
        if original_dataset_path is None:
            raise ValueError(
                f"Input file '{path}' does not have 'original_dataset_path' in uns. "
                "method='full' requires a result written by nb_glm_test. "
                "Use method='stats' or re-run nb_glm_test."
            )
        original_path = Path(original_dataset_path)
        if not original_path.exists():
            raise FileNotFoundError(
                f"Original dataset not found: {original_dataset_path} (recorded "
                f"in {path} by nb_glm_test). method='full' refits on the original "
                "counts; move the file back or use method='stats', which needs "
                "only the stored statistics."
            )
        backed = read_backed(original_path)
        labels = label_strings(backed.obs[perturbation_column])
        if size_factors_global is not None:
            size_factors_all = np.asarray(size_factors_global, dtype=np.float64)
        else:
            size_factors_all = _library_size_factors(original_path)
        control_idx = np.where(labels == control_label)[0]
        if len(control_idx) == 0:
            backed.file.close()
            raise ValueError(f"No control cells found with label '{control_label}'")
        pert_rows = _group_row_indices(labels, candidates)
        # Workers sized once, for the largest comparison: probing free
        # memory per perturbation would cost thousands of probes. Sized
        # before the controls load, with their dense float64 (at most) size
        # reserved.
        largest_pert = max((len(rows) for rows in pert_rows.values()), default=0)
        apeglm_jobs = _apeglm_worker_count(
            n_jobs, len(control_idx) + largest_pert, batch_size, memory_limit_gb,
            control_bytes=8.0 * len(control_idx) * backed.n_vars,
        )
        # Load control cells once (they're reused for all perturbations)
        control_counts = backed.X[control_idx, :]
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
                pert_counts = backed.X[pert_idx, :]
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
                    n_jobs=apeglm_jobs,
                    batch_size=batch_size,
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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _shrink_lfc_disk_estimate = warn_if_disk_space_low(
        path.stat().st_size + estimate_bytes(n_groups, n_genes, 2),
        output_path,
        context="shrink_lfc",
    )
    _messages.print_disk_estimate(verbose, "shrink_lfc", _shrink_lfc_disk_estimate)
    _messages.print_saving(verbose, "shrink_lfc", output_path)

    # The output is the input with X shrunk: copied, then rewritten a block
    # of rows at a time. X becomes the shrunk LFC (the effect size); the MLE
    # LFC and, with an ln base, the MLE SE, which the posterior values
    # replace, are kept.
    lfc_scale = np.log(2) if lfc_base == "log2" else 1.0
    try:
        with _replace_on_success(output_path) as partial:
            shutil.copyfile(path, partial)
            drop_file_cache(path)
            with h5py.File(partial, "r+") as out:
                layers = out["layers"]
                for name in ("logfoldchange_raw", *(("standard_error_ln",) if lfc_base == "ln" else ())):
                    if name not in layers:
                        _create_unfilled_array(layers, name, (n_groups, n_genes), np.float64)
                for sl in _row_blocks(n_groups, n_genes):
                    rows = read_rows(out, sl)
                    shrunk_lfc, shrunk_se = shrink_rows(rows, sl if method == "stats" else sl.start)
                    layers["logfoldchange_raw"][sl] = rows["mle"]
                    if lfc_base == "ln":
                        layers["standard_error_ln"][sl] = rows["se"]
                    layers["standard_error"][sl] = shrunk_se / lfc_scale  # Posterior SE
                    out["X"][sl] = shrunk_lfc / lfc_scale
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
                for key, value in {
                    "lfc_shrinkage_type": "apeglm",
                    "apeglm_prior_scale": global_prior_scale,
                    "shrinkage_method": method,
                    "prior_scale_mode": prior_scale_mode,
                    "shrinkage_centre": centre,
                    "profiling": profiling_uns,
                }.items():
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
        shape (``nb_glm_test`` with ``lfc_base="ln"``, or the ``*_ln``
        layers of a log2 result). An entry with a non-finite value in
        either is NaN in the result; ``se == 0`` is returned unshrunk.
    prior_scale
        The Cauchy prior's scale; None estimates it from the data.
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
    prior_scale = float(prior_scale)
    out_lfc, out_se = _shrink_entries(lfc, se, valid, excluded, prior_scale, mu)
    return ShrunkLFC(lfc=out_lfc, se=out_se, prior_scale=prior_scale, centre=mu)


# ---------------------------------------------------------------------------
# Disk-usage resolvers for crispyx.estimate_disk_usage() (see _preflight.py).
#
# Each resolver reproduces the cheap, obs-only preamble the real function
# already runs before allocating its intermediate arrays, then applies the
# exact same per-array dtype counts used at the real warn_if_disk_space_low
# call sites above, so the estimate and the automatic in-call warning can
# never disagree.
# ---------------------------------------------------------------------------


def _estimate_shape_for_t_test(
    path: Path,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
    **_ignored,
) -> dict[str, float]:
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
    return {"output": _t_test_disk_bytes(n_groups, n_genes, rest=control_label == REST)}


def _estimate_shape_for_nb_glm_test(
    path: Path,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    perturbations: Iterable[str] | None = None,
    **_ignored,
) -> dict[str, float]:
    """Also ``nb_offset_test``'s: the same result layers, one row per perturbation."""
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
    n_groups = len(candidates)
    return {"output": _nb_glm_disk_bytes(n_groups, n_genes)}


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
    **_ignored,
) -> dict[str, float]:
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
        if chunk_size is None:
            # Same resolution the real call makes, so the scratch decision
            # below sees the chunk count the run will actually stream.
            chunk_size = calculate_wilcoxon_chunk_size(
                backed.n_obs, backed.n_vars, n_groups=len(candidates),
                available_memory_gb=memory_limit_gb,
            )
    finally:
        backed.file.close()
    n_groups = len(candidates)
    estimate = {"output": _wilcoxon_disk_bytes(n_groups, n_genes, rest=control_label == REST)}
    # A CSR source may first be converted to a temporary CSC copy beside the
    # output; scratch_copy_bytes makes that call the same way the run does.
    scratch = scratch_copy_bytes(
        path, axis=1, policy=format_mismatch_policy, chunk_size=chunk_size
    )
    if scratch is not None:
        estimate["scratch"] = scratch
    return estimate


def _estimate_shape_for_shrink_lfc(path: Path, **_ignored) -> dict[str, float]:
    backed = read_backed(path)
    try:
        n_obs, n_vars = backed.n_obs, backed.n_vars
        # AnnData 0.13 exposes X as layers[None]; count it once, via the + 1.
        n_layers = sum(key is not None for key in backed.layers.keys()) + 1
    finally:
        backed.file.close()
    return {"output": estimate_bytes(n_obs, n_vars, n_layers, overhead=1.10)}


@accepts_in_memory
def logreg_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    C: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
    chunk_size: int | None = None,
    data_name: str | None = None,
    output_path: str | Path | None = None,
    n_jobs: int | None = None,
    verbose: int | bool = True,
    scanpy_format: bool = False,
    memory_limit_gb: float | None = None,
    force: bool = False,
) -> RankGenesGroupsResult:
    """Marker genes by logistic regression, as Scanpy's
    ``rank_genes_groups(method="logreg")`` (Ntranos et al., 2019): one
    multinomial model of the groups on the expression as it is (no scaling),
    each group's coefficients its genes' scores. Fitted by crispyx's
    CellTypist trainer on the sparse matrix in parallel (out of core when
    large): scikit-learn's L-BFGS objective, ``C`` and ``tol`` (Scanpy passes
    scikit-learn's defaults, ``max_iter=100``).

    ``reference="rest"`` (the default, Scanpy's) fits the groups against one
    another; a control label adds the control as one more class, and the
    groups are scored against it. There are no p-values (``pvalues`` and
    ``pvalues_adj`` are NaN, as Scanpy gives none); ``logfoldchanges`` and
    ``pts`` are those of :func:`~crispyx.t_test`, from one more pass of the groups'
    sums. The other arguments are as for :func:`~crispyx.t_test`.

    Returns
    -------
    RankGenesGroupsResult
        ``statistics`` (and ``X``) the coefficients; genes without counts in
        the fitted cells score 0.
    """
    call_args = dict(locals())  # for the result fingerprint, before any other local
    from .._core.grouping import _group_moments_csr
    from ..io.h5 import load_obs
    from .logistic import _expression, _row_chunks, _train

    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column, groupby=groupby, control_label=control_label,
        reference=reference, fn_name="logreg_test",
    )
    if perturbation_column is None:
        raise ValueError("logreg_test: give the grouping column (perturbation_column or groupby)")
    control_label = REST if control_label is None else control_label
    rest = control_label == REST
    path = resolve_data_path(data)
    output_path = resolve_output_path(path, suffix="logreg", data_name=data_name,
                                      output_path=output_path)
    fingerprint = _de_fingerprint(
        path, call_args, method="logreg", perturbation_column=perturbation_column, control_label=control_label,
    )
    if (r := _try_load_existing_de_result(output_path, force=force, verbose=verbose, fingerprint=fingerprint)):
        return r

    obs = load_obs(path)
    if perturbation_column not in obs:
        raise ValueError(f"logreg_test: obs has no column {perturbation_column!r}")
    values = obs[perturbation_column]
    cells = np.where(values.isna().to_numpy(), None, values.astype(str).to_numpy()).astype(object)
    present = sorted({str(v) for v in cells if v is not None})
    if not rest and control_label not in present:
        raise ValueError(f"logreg_test: no cell of the control {control_label!r} in {perturbation_column!r}")
    groups = [str(g) for g in perturbations] if perturbations is not None else \
        [g for g in present if g != control_label]
    missing = sorted(set(groups) - set(present))
    if missing:
        raise ValueError(f"logreg_test: no cell of {missing[:5]} in {perturbation_column!r}")
    classes = groups + ([] if rest else [control_label])
    if len(classes) < 2:
        raise ValueError("logreg_test: a logistic regression needs two or more classes (groups and control)")
    fitted = np.where(np.isin(cells.astype(str), classes) & (cells != None), cells, None)  # noqa: E711
    model = _train(
        path, fitted, C=C, max_iter=max_iter, check_expression=False, multi_class="multinomial",
        sample_weight=None, mask_var=None, scale_cells="labelled", tol=tol, use_raw=False, layer=None,
        chunk_size=chunk_size, n_jobs=n_jobs, memory_limit_gb=memory_limit_gb, verbose=verbose,
        name="logreg_test", standardize=False,
    )

    # Each class's sums and stored values (and the total, for the rest), in one pass.
    code_of = {c: i for i, c in enumerate(classes)}
    codes = np.array([code_of.get(c, -1) if c is not None else -1 for c in fitted], dtype=np.int64)
    with _expression(path, use_raw=False, layer=None, name="logreg_test") as (matrix, _, var, _):
        n_vars = matrix.shape[1]
        sums, squares = np.zeros((len(classes), n_vars)), np.zeros((len(classes), n_vars))
        stored, counts = np.zeros((len(classes), n_vars), dtype=np.int64), np.zeros(len(classes), dtype=np.int64)
        for slc, block in _row_chunks(matrix, chunk_size, "group sums", verbose):
            _group_moments_csr(block.indptr, block.indices, block.data, codes[slc], sums, squares, stored, counts)
        gene_symbols = (var[gene_name_column] if gene_name_column else var.index).astype(str)
        var_index = pd.Index(var.index.astype(str))
    n = counts[:, None].astype(np.float64)
    mean, pts = sums / n, stored / n
    if rest:
        others = counts.sum() - counts[:, None]
        mean_ref = (sums.sum(axis=0) - sums) / np.maximum(others, 1)
        pts_ref = (stored.sum(axis=0) - stored) / np.maximum(others, 1)
    else:
        mean_ref, pts_ref = mean[-1:], pts[-1:]
    lfc = np.log2((np.expm1(mean) + 1e-9) / (np.expm1(mean_ref) + 1e-9))

    scores = np.zeros((len(classes), n_vars))
    scores[:, var_index.get_indexer(model.genes.astype(str))] = model.coef_  # genes without counts: 0
    rows = np.array([code_of[g] for g in groups])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_obs = _result_obs(groups, perturbation_column)
    result_var = pd.DataFrame({} if rest else {"pts_rest": pts_ref[0].astype(np.float32)},
                              index=pd.Index(gene_symbols))
    run = _resumable_result(
        output_path, output_path.with_suffix(".progress.json"), fingerprint=_checkpoint_fingerprint(fingerprint),
        resume=False, obs=result_obs, var=result_var,
        uns={"method": "logreg", "control_label": control_label, "perturbation_column": perturbation_column,
             "pvalue_correction": "benjamini-hochberg"},
        x_dtype=np.float64,
        layers={"pvalue": np.float64, "pvalue_adj": np.float64, "logfoldchanges": np.float32, "pts": np.float32,
                **({"pts_rest": np.float32} if rest else {})},
    )
    run.file["X"][...] = scores[rows]
    run.file["layers/pvalue"][...] = np.full((len(groups), n_vars), np.nan)
    run.file["layers/logfoldchanges"][...] = lfc[rows].astype(np.float32)
    run.file["layers/pts"][...] = pts[rows].astype(np.float32)
    if rest:
        run.file["layers/pts_rest"][...] = pts_ref[rows].astype(np.float32)
    _messages.print_saving(verbose, "logreg_test", output_path)
    return _finish_result(
        run, output_path, obs=result_obs, method="logreg", corr_method="benjamini-hochberg",
        scanpy_format=scanpy_format, fingerprint=fingerprint,
    )


def rank_genes_groups(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    method: str = "wilcoxon",
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    output_path: str | Path | None = None,
    data_name: str | None = None,
    corr_method: str = "benjamini-hochberg",
    verbose: int | bool = True,
    memory_limit_gb: float | None = None,
    force: bool = False,
    **kwargs,
) -> AnnData:
    """Test each perturbation against the control by ``method``, under
    Scanpy's name (``cx.tl.rank_genes_groups``).

    Parameters
    ----------
    data
        Path to an h5ad file, or an AnnData.
    perturbation_column, groupby
        The ``obs`` column of perturbation labels; ``groupby`` is Scanpy's
        name for it. Give one.
    method
        ``"wilcoxon"`` (:func:`~crispyx.wilcoxon_test`), ``"t-test"`` (:func:`~crispyx.t_test`),
        ``"nb_glm"`` (:func:`~crispyx.nb_glm_test`) or ``"logreg"``
        (``logreg_test``). Case, ``_`` and ``-`` do not matter; ``wilcox``
        and ``ttest`` are accepted too.
    control_label, reference
        The control's label; ``reference`` is Scanpy's name for it. Inferred
        when neither is given. ``"rest"`` tests each perturbation against all
        other cells (``wilcoxon`` and ``t-test`` only).
    gene_name_column, perturbations, output_path, data_name, corr_method, verbose, memory_limit_gb, force
        As in the method's function (``logreg`` takes no ``corr_method``).
    **kwargs
        The method's own options, passed through: for ``wilcoxon``
        ``min_cells_expressed``, ``min_pct_ctrl``, ``min_pct_pert``,
        ``min_mean_ctrl``, ``min_mean_pert``, ``chunk_size``,
        ``tie_correct``, ``distribution``, ``checkpoint_interval``,
        ``resume``, ``batch_column`` and ``format_mismatch_policy``; see each
        function for its own. Another raises :class:`TypeError`.

    Returns
    -------
    AnnData
        The result file, backed (:class:`crispyx.AnnData`). The method's
        function returns the same file as a :class:`~crispyx.RankGenesGroupsResult`.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.tl.rank_genes_groups(
    ...     "normalized.h5ad", groupby="perturbation", reference="control", method="wilcoxon",
    ...     output_path="wilcoxon.h5ad",
    ... )
    >>> cx.pl.rank_genes_groups_df("wilcoxon.h5ad", group="AARS").head()
    """
    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column,
        groupby=groupby,
        control_label=control_label,
        reference=reference,
        fn_name="rank_genes_groups",
    )

    method_key = method.lower().replace("_", "-")
    method_map = {
        "wilcoxon": "wilcoxon",
        "wilcox": "wilcoxon",
        "wilcoxon-test": "wilcoxon",
        "wilcox-test": "wilcoxon",
        "t-test": "t_test",
        "ttest": "t_test",
        "nb-glm": "nb_glm",
        "nb-glm-test": "nb_glm",
        "logreg": "logreg",
    }
    normalised = method_map.get(method_key, method_key)
    if normalised == "nb_glm" and control_label == REST:
        raise ValueError("reference='rest' is for method='wilcoxon' and 't-test'; NB-GLM needs a control label")
    # The control, when not given, is inferred by the DE function itself,
    # so this call records the same arguments as a direct one and reuses
    # (and is reused by) its result.
    base_kwargs = dict(
        perturbation_column=perturbation_column,
        control_label=control_label,
        gene_name_column=gene_name_column,
        perturbations=perturbations,
        output_path=output_path,
        data_name=data_name,
        verbose=verbose,
        memory_limit_gb=memory_limit_gb,
        force=force,
    )

    if normalised == "wilcoxon":
        allowed = {
            "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl", "min_mean_pert", "chunk_size", "tie_correct", "distribution",
            "checkpoint_interval", "resume",
            "batch_column",
            "format_mismatch_policy",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for wilcoxon method: %s"
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = wilcoxon_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("Wilcoxon test did not produce an AnnData result.")
        return result.result

    if normalised == "nb_glm":
        allowed = {
            "covariates",
            "size_factor_method",
            "dispersion",
            "shrink_dispersion",
            "targets_per_fit",
            "max_iter",
            "min_mu",
            "tol",
            "poisson_init_iter",
            "min_cells_expressed",
            "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl",
            "min_mean_pert",
            "min_total_count",
            "chunk_size",
            "n_jobs",
            "checkpoint_interval", "resume",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for nb_glm method: %s"
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = nb_glm_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("NB-GLM test did not produce an AnnData result.")
        return result.result

    if normalised == "t_test":
        allowed = {
            "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl", "min_mean_pert", "cell_chunk_size",
            "n_jobs",
            "checkpoint_interval", "resume",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                (
                    "Unexpected keyword arguments for t_test method: %s. "
                    "Supported options include cell_chunk_size (cells per chunk), "
                    "min_cells_expressed, and n_jobs; perturbation_chunk_size is not yet supported."
                )
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = t_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("t-test did not produce an AnnData result.")
        return result.result

    if normalised == "logreg":
        allowed = {"C", "max_iter", "tol", "chunk_size", "n_jobs"}
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for logreg method: %s" % ", ".join(sorted(unexpected))
            )
        result = logreg_test(data, **base_kwargs, **{key: kwargs[key] for key in allowed if key in kwargs})
        if result.result is None:
            raise RuntimeError("logreg did not produce an AnnData result.")
        return result.result

    raise ValueError(
        f"Unsupported differential expression method: {method}. "
        "Choose from 'wilcoxon', 't-test', 'nb_glm' or 'logreg'."
    )
