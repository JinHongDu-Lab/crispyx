"""Cell-type annotation by CellTypist's method, fitted on the sparse matrix in
parallel.

CellTypist (Domínguez Conde et al., Science 2022; github.com/Teichlab/celltypist,
MIT licence) trains a regularised logistic regression on a labelled reference
and annotates query cells with it. This module reimplements its training and
annotation as CellTypist 1.7.1 does them -- the scaling, the one-vs-rest model,
``C``, the size-based ``max_iter``, the query's genes, ``best match`` and
``prob match``, majority voting -- from a reading of that version's source;
no CellTypist code is copied. It differs in how the fit is computed: the
matrix is never centred or densified, every L-BFGS evaluation is one pass of
a numba kernel over it on all cores, and the model is saved without pickle.
crispyx is independent of the CellTypist authors and reads none of their
model files.
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize
from scipy.special import expit, softmax

from . import _messages
from ._checkpoint import _create_progress_context
from ._kernels import (
    _count_kept_rows,
    _fill_kept_rows,
    _group_moments_csr,
    _logistic_decision,
    _logistic_loss_grad,
)
from ._memory import _numba_threads, _page_cache_is_charged, _resolve_memory_limit_bytes
from ._version import __version__
from .data import (
    _check_results_writable,
    _close_wrappers_on,
    _detect_backed_sparse_format,
    _expression_source,
    _open_matrix,
    _scratch_root,
    _selected_columns,
    _swap_dataframe,
    calculate_optimal_chunk_size,
    iter_matrix_chunks,
    load_obs,
    resolve_data_path,
    resolve_path_to_update,
    write_obsm_to_h5ad,
    write_uns_dict_to_h5ad,
)

#: CellTypist's cap on the scaled values (``x > 10 -> 10``; none below).
_CLIP = 10.0
#: CellTypist's expected total of ``expm1`` of a cell's values, and tolerance.
_TARGET_SUM, _TARGET_TOLERANCE = 1e4, 1.0
#: Share of the memory budget the in-memory fit may plan to use; its sizes are exact.
_BUDGET_FRACTION = 0.8
#: Share of the memory budget the per-thread gradient buffers may take.
_BUFFER_FRACTION = 0.25
#: Bytes of the training matrix read per block when it is on disk.
_SCRATCH_BLOCK_BYTES = 1 << 30
#: L-BFGS-B as scikit-learn's ``LogisticRegression(solver="lbfgs")`` calls it.
_LBFGS_OPTIONS = {"maxls": 50, "ftol": 64 * np.finfo(float).eps}
_MODES = ("best match", "prob match")
_MULTI_CLASS = ("ovr", "multinomial")


@dataclass(frozen=True, eq=False)
class LogisticClassifier:
    """A cell-type classifier, as :func:`celltypist` returns it.

    ``coef_`` and ``intercept_`` are scikit-learn's: one row per class, on
    the genes' z-scores ``(x - mean) / sd`` capped at 10, as CellTypist's
    ``Model.classifier`` holds them. A class without labelled cells has
    coefficients 0 and intercept ``-inf``: probability 0.

    Attributes
    ----------
    classes
        Class names, in the order of ``coef_``'s rows and of probabilities.
    genes
        The model's genes, in the order of ``coef_``'s columns.
    coef_, intercept_
        Coefficients (classes x genes) and intercepts (classes).
    mean, sd
        Each gene's mean and standard deviation over the scaling cells
        (``sd`` 1 for a constant gene, as scikit-learn's ``StandardScaler``).
    multi_class
        ``"ovr"`` (one-vs-rest, CellTypist's) or ``"multinomial"``.
    C
        Inverse regularisation strength, as scikit-learn's.
    n_iter, converged
        L-BFGS iterations, and whether they met ``tol``.
    version
        The crispyx version that trained the model.
    """

    classes: np.ndarray
    genes: np.ndarray
    coef_: np.ndarray
    intercept_: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    multi_class: str
    C: float
    n_iter: int
    converged: bool
    version: str

    def save(self, path: str | Path) -> None:
        """Write the model to ``path`` (``.npz``, no pickle)."""
        np.savez(
            path, classes=self.classes.astype(str), genes=self.genes.astype(str), coef_=self.coef_,
            intercept_=self.intercept_, mean=self.mean, sd=self.sd, multi_class=np.str_(self.multi_class),
            C=np.float64(self.C), n_iter=np.int64(self.n_iter), converged=np.bool_(self.converged),
            version=np.str_(self.version),
        )

    @classmethod
    def load(cls, path: str | Path) -> "LogisticClassifier":
        """Read a model written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            return cls(
                classes=z["classes"], genes=z["genes"], coef_=z["coef_"], intercept_=z["intercept_"], mean=z["mean"],
                sd=z["sd"], multi_class=str(z["multi_class"]), C=float(z["C"]), n_iter=int(z["n_iter"]),
                converged=bool(z["converged"]), version=str(z["version"]),
            )

    def decision_function(self, X, var_names: Sequence[str] | None = None) -> np.ndarray:
        """Decision values (cells x classes) of an in-memory matrix.

        ``X``'s columns are ``var_names``, matched to the model's genes by
        name (a model gene the matrix lacks counts as at its mean, as in
        CellTypist); with ``var_names=None`` they must be the model's genes
        in order."""
        if var_names is None:
            if X.shape[1] != self.genes.size:
                raise ValueError(f"X has {X.shape[1]} columns for the model's {self.genes.size} genes; pass var_names")
            var_names = self.genes
        query = _QueryPlan(self, pd.Index(var_names), "LogisticClassifier")
        out = np.empty((X.shape[0], self.classes.size))
        query.decision(sp.csr_matrix(X), out)
        return out

    def predict_proba(self, X, var_names: Sequence[str] | None = None) -> np.ndarray:
        """Class probabilities (cells x classes): the sigmoid of each
        decision value for one-vs-rest (rows need not sum to 1, as in
        CellTypist), the softmax for multinomial."""
        return self._probabilities(self.decision_function(X, var_names))

    def predict(self, X, var_names: Sequence[str] | None = None) -> np.ndarray:
        """The class of the largest decision value of each cell."""
        return self.classes[self.decision_function(X, var_names).argmax(axis=1)]

    def _probabilities(self, decision: np.ndarray) -> np.ndarray:
        return expit(decision) if self.multi_class == "ovr" else softmax(decision, axis=1)


class _QueryPlan:
    """A model applied to a matrix whose columns are ``var_names``: each
    column's model gene, the model's caps, ``V = coef / sd`` and the
    intercepts with the missing genes' means folded in, so the decision
    values are ``b + Σ min(x, cap) V`` over the stored entries."""

    def __init__(self, model: LogisticClassifier, var_names: pd.Index, name: str):
        var_names = var_names.astype(str)
        if var_names.has_duplicates:
            raise ValueError(f"{name}: var_names repeat; genes are matched to the model's by name")
        position = var_names.get_indexer(model.genes.astype(str))
        found = position >= 0
        if not found.any():
            raise ValueError(f"{name}: none of the model's {model.genes.size} genes is in var_names")
        self.n_missing = int((~found).sum())
        self.col_map = np.full(var_names.size, -1, dtype=np.int64)
        self.col_map[position[found]] = np.flatnonzero(found)
        self.cap = model.mean + _CLIP * model.sd
        self.V = np.ascontiguousarray(model.coef_.T / model.sd[:, None])
        # A gene the query lacks is left out of the centred model (CellTypist drops
        # its coefficient): z = 0, the gene at its mean.
        shift = model.coef_[:, found] @ (model.mean / model.sd)[found]
        with np.errstate(invalid="ignore"):
            self.b = np.where(np.isneginf(model.intercept_), -np.inf, model.intercept_ - shift)

    def decision(self, block: sp.csr_matrix, out: np.ndarray) -> None:
        _logistic_decision(block.indptr, block.indices, block.data, self.col_map, self.cap, self.V, self.b, out)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


@contextmanager
def _expression(data, *, use_raw: bool, layer: str | None, name: str) -> Iterator[tuple]:
    """The matrix ``use_raw``/``layer`` select, with ``obs``, ``var`` and the
    file's path (``None`` for an in-memory AnnData). A file's matrix stays
    backed and is read in row chunks; a CSC one (and an in-memory CSC) is read
    once into CSR, since every pass reads rows."""
    if isinstance(data, ad.AnnData) and not data.isbacked:
        if layer is not None and use_raw:
            raise ValueError(f"{name}: pass use_raw=True or layer, not both")
        if use_raw:
            if data.raw is None:
                raise ValueError(f"{name}: use_raw=True, but the AnnData has no raw")
            matrix, var = data.raw.X, data.raw.var
        else:
            matrix, var = (data.X if layer is None else data.layers[layer]), data.var
        if sp.issparse(matrix) and matrix.format != "csr":
            matrix = sp.csr_matrix(matrix)
        yield matrix, data.obs, var, None
        return
    path = resolve_data_path(data)
    key, var = _expression_source(path, use_raw=use_raw, layer=layer, name=name)
    obs = load_obs(path)
    with _open_matrix(path, key) as matrix:
        if _detect_backed_sparse_format(matrix) == "csc":
            matrix = _selected_columns(matrix, np.arange(matrix.shape[1]))
        yield matrix, obs, var, path


def _row_chunks(matrix, chunk_size: int | None, label: str, verbose) -> Iterator[tuple[slice, sp.csr_matrix]]:
    """Row chunks of ``matrix`` as CSR, with a progress bar."""
    n_obs, n_vars = matrix.shape
    chunk_size = chunk_size or calculate_optimal_chunk_size(n_obs, n_vars)
    with _create_progress_context(math.ceil(n_obs / chunk_size), label, verbose, unit="chunk") as bar:
        for slc, block in iter_matrix_chunks(None, axis=0, matrix=matrix, chunk_size=chunk_size, convert_to_dense=False):
            bar.update(1)
            yield slc, block if sp.issparse(block) and block.format == "csr" else sp.csr_matrix(block)


def _column(values, frame: pd.DataFrame, what: str, name: str) -> pd.Series:
    """``frame[values]`` when ``values`` names a column, else ``values`` as a
    Series aligned with ``frame``'s rows."""
    if isinstance(values, str):
        if values not in frame.columns:
            raise KeyError(f"{name}: {what} {values!r} is not a column")
        return frame[values]
    values = pd.Series(np.asarray(values), index=frame.index) if not isinstance(values, pd.Series) else values
    if len(values) != len(frame):
        raise ValueError(f"{name}: {what} has {len(values)} entries for {len(frame)} rows")
    return pd.Series(values.to_numpy(), index=frame.index)


def _label_codes(labels, obs: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's class (``-1`` unlabelled: NaN) and the classes: a
    categorical's categories, else the labels' sorted values."""
    values = _column(labels, obs, "labels", name)
    if isinstance(values.dtype, pd.CategoricalDtype):
        classes = values.cat.categories.astype(str)
        codes = values.cat.codes.to_numpy(dtype=np.int64)
    else:
        missing = values.isna().to_numpy()
        text = values.astype(str).to_numpy()
        classes = pd.Index(np.unique(text[~missing]))
        codes = np.where(missing, -1, classes.get_indexer(text)).astype(np.int64)
    if classes.has_duplicates:
        raise ValueError(f"{name}: two classes have the same name once written as text")
    return codes, np.asarray(classes, dtype=str)


def _sample_weights(sample_weight, obs: pd.DataFrame, train: np.ndarray, name: str) -> np.ndarray:
    """Weights of the labelled cells, scaled to mean 1."""
    if sample_weight is None:
        return np.ones(int(train.sum()))
    w = _column(sample_weight, obs, "sample_weight", name).to_numpy(dtype=np.float64)[train]
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"{name}: sample_weight must be finite, non-negative and not all 0 over the labelled cells")
    return w / w.mean()


def _gene_mask(mask_var, var: pd.DataFrame, name: str) -> np.ndarray:
    """Scanpy's ``mask_var``: all genes, a boolean ``var`` column or array."""
    if mask_var is None:
        return np.ones(len(var), dtype=bool)
    mask = _column(mask_var, var, "mask_var", name).to_numpy()
    if mask.dtype != bool:
        raise ValueError(f"{name}: mask_var must be boolean")
    if not mask.any():
        raise ValueError(f"{name}: mask_var selects no gene")
    return mask


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class _Rows:
    """The training matrix (labelled cells x kept genes, capped, float32
    values and int32 indices), in memory or in a scratch file read back a
    block at a time. The scratch file is unlinked as soon as it is open
    (removed when closed where an open file cannot be unlinked), so a
    killed job leaves nothing behind."""

    def __init__(self, indptr: np.ndarray, on_disk: bool, scratch_dir: Path):
        self.indptr = indptr
        self.nnz = int(indptr[-1])
        self.file = None
        self._path: Path | None = None
        if not on_disk:
            self.data = np.empty(self.nnz, dtype=np.float32)
            self.indices = np.empty(self.nnz, dtype=np.int32)
            return
        fd, name = tempfile.mkstemp(prefix=".cx_celltypist_", suffix=".bin", dir=scratch_dir)
        self.file = os.fdopen(fd, "w+b")
        try:
            os.unlink(name)
        except OSError:
            self._path = Path(name)
        self.file.truncate(8 * self.nnz)

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            if self._path is not None:
                self._path.unlink(missing_ok=True)

    def write(self, lo: int, data: np.ndarray, indices: np.ndarray) -> None:
        """Entries ``lo`` on: into memory, or the file's two regions."""
        if self.file is None:
            return  # filled in place
        for offset, values in ((4 * lo, data), (4 * (self.nnz + lo), indices)):
            self.file.seek(offset)
            self.file.write(values.tobytes())
        self._evict()

    def blocks(self, n_rows: int) -> list[tuple[int, int]]:
        """Row ranges read together: all rows in memory, about
        :data:`_SCRATCH_BLOCK_BYTES` of entries each on disk."""
        if self.file is None:
            return [(0, n_rows)]
        per_block = max(_SCRATCH_BLOCK_BYTES // 8, 1)
        edges = np.searchsorted(self.indptr, np.arange(per_block, self.nnz, per_block), side="right") - 1
        edges = np.unique(np.concatenate([[0], np.clip(edges, 1, n_rows), [n_rows]]))
        return list(zip(edges[:-1].tolist(), edges[1:].tolist()))

    def read(self, lo: int, hi: int, data: np.ndarray, indices: np.ndarray):
        """Rows ``lo`` to ``hi``: their (rebased) ``indptr``, values and
        indices -- views of the matrix in memory, else read into ``data``
        and ``indices`` (buffers of the largest block)."""
        start, stop = int(self.indptr[lo]), int(self.indptr[hi])
        indptr = self.indptr[lo:hi + 1] - start
        if self.file is None:
            return indptr, self.data[start:stop], self.indices[start:stop]
        n = stop - start
        for offset, out in ((4 * start, data[:n]), (4 * (self.nnz + start), indices[:n])):
            self.file.seek(offset)
            self.file.readinto(memoryview(out).cast("B"))
        self._evict()
        return indptr, data[:n], indices[:n]

    def _evict(self) -> None:
        """Drop the file's pages from the page cache where it counts against
        the job's memory (:func:`~crispyx._memory._page_cache_is_charged`)."""
        if hasattr(os, "posix_fadvise") and _page_cache_is_charged():
            self.file.flush()
            os.posix_fadvise(self.file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _thread_bounds(indptr: np.ndarray, n_blocks: int) -> np.ndarray:
    """Row bounds of ``n_blocks`` blocks with about equal entries."""
    n_rows = indptr.size - 1
    bounds = np.searchsorted(indptr, np.linspace(0, indptr[-1], n_blocks + 1), side="left").astype(np.int64)
    bounds = np.clip(bounds, 0, n_rows)
    bounds[0], bounds[-1] = 0, n_rows
    return np.maximum.accumulate(bounds)


def _default_max_iter(n_cells: int) -> int:
    """CellTypist's ``max_iter`` for ``n_cells`` training cells."""
    return 1000 if n_cells < 50_000 else 500 if n_cells < 500_000 else 200


def _scale(sums: np.ndarray, squares: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Each gene's mean and standard deviation (ddof 0) as scikit-learn's
    ``StandardScaler``, a constant gene scaled by 1."""
    mean = sums / n
    var = np.maximum(squares / n - mean * mean, 0.0)
    eps = np.finfo(np.float64).eps
    constant = var <= n * eps * var + (n * mean * eps) ** 2  # scikit-learn's _is_constant_feature
    sd = np.sqrt(var)
    sd[constant] = 1.0
    return mean, sd


def _train(
    data, labels, *, C: float, max_iter: int | None, check_expression: bool, multi_class: str, sample_weight,
    mask_var, scale_cells: str, tol: float, use_raw: bool, layer: str | None, chunk_size: int | None,
    n_jobs: int | None, memory_limit_gb: float | None, verbose, name: str,
) -> LogisticClassifier:
    """The training half of :func:`celltypist`: two passes over ``data``
    (the scaling cells' moments and each labelled cell's stored values, then
    the labelled cells' kept genes into the compact copy), then the fit."""
    with _expression(data, use_raw=use_raw, layer=layer, name=name) as (matrix, obs, var, path):
        if path is not None:
            _messages.print_reading(verbose, name, path)
        n_obs, n_vars = matrix.shape
        codes, classes = _label_codes(labels, obs, name)
        train = codes >= 0
        n_train = int(train.sum())
        present = np.unique(codes[train])
        if present.size < 2:
            raise ValueError(f"{name}: the labelled cells hold {present.size} class(es); a classifier needs two")
        weights = _sample_weights(sample_weight, obs, train, name)
        genes = _gene_mask(mask_var, var, name)

        # Pass 1: the scaling cells' sums and squares, and each labelled cell's stored values.
        row_dest = np.full(n_obs, -1, dtype=np.int64)
        row_dest[train] = np.arange(n_train)
        scale_codes = np.where(train if scale_cells == "labelled" else np.ones(n_obs, bool), 0, -1).astype(np.int64)
        gene_any = np.where(genes, 0, -1).astype(np.int64)
        sums, squares, stored = np.zeros((1, n_vars)), np.zeros((1, n_vars)), np.zeros((1, n_vars), dtype=np.int64)
        n_scale = np.zeros(1, dtype=np.int64)
        row_nnz = np.zeros(n_train, dtype=np.int64)
        first = int(np.argmax(train))
        for slc, block in _row_chunks(matrix, chunk_size, "gene moments", verbose):
            _group_moments_csr(block.indptr, block.indices, block.data, scale_codes[slc], sums, squares, stored, n_scale)
            _count_kept_rows(block.indptr, block.indices, block.data, row_dest[slc], gene_any, row_nnz)
            if check_expression and slc.start <= first < slc.stop:
                total = float(np.expm1(block[first - slc.start].data.astype(np.float64)).sum())
                if abs(total - _TARGET_SUM) > _TARGET_TOLERANCE:
                    raise ValueError(
                        f"{name}: the first labelled cell's expm1 values sum to {total:,.1f}, not 10,000: CellTypist "
                        "expects log1p of counts normalised to 10,000 per cell (cx.pp.normalize_total_log1p). "
                        "check_expression=False skips the check."
                    )
        if not (np.isfinite(sums).all() and np.isfinite(squares).all()):
            raise ValueError(f"{name}: the expression holds NaN or infinite values")
        kept = genes & (squares[0] > 0)  # CellTypist drops genes without counts
        n_genes, n_classes = int(kept.sum()), int(present.size)
        mean_all, sd_all = _scale(sums[0], squares[0], int(n_scale[0]))
        mean, sd = mean_all[kept], sd_all[kept]
        col_map = np.full(n_vars, -1, dtype=np.int64)
        col_map[kept] = np.arange(n_genes)
        cap = mean + _CLIP * sd
        indptr = np.zeros(n_train + 1, dtype=np.int64)
        np.cumsum(row_nnz, out=indptr[1:])
        nnz = int(indptr[-1])

        budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
        gradient_bytes = 8.0 * n_genes * n_classes
        with _numba_threads(n_jobs) as threads:
            threads = int(max(1, min(threads, _BUFFER_FRACTION * budget // max(gradient_bytes, 1))))
            fixed = 24.0 * n_train + threads * gradient_bytes + 28 * gradient_bytes
            on_disk = 8.0 * nnz + fixed > _BUDGET_FRACTION * budget
            where = _scratch_root(8.0 * nnz, path.parent if path is not None else Path.cwd()) if on_disk else None
            rows = _Rows(indptr, on_disk, where)
            try:
                # Pass 2: the labelled cells' kept genes, capped, into the compact copy.
                for slc, block in _row_chunks(matrix, chunk_size, "labelled cells", verbose):
                    dest = row_dest[slc][row_dest[slc] >= 0]
                    if dest.size == 0:
                        continue
                    lo, hi = int(indptr[dest[0]]), int(indptr[dest[-1] + 1])
                    if on_disk:
                        data_out, indices_out = np.empty(hi - lo, np.float32), np.empty(hi - lo, np.int32)
                    else:
                        data_out, indices_out = rows.data[lo:hi], rows.indices[lo:hi]
                    _fill_kept_rows(block.indptr, block.indices, block.data, row_dest[slc], col_map, cap, indptr,
                                    indices_out, data_out, lo)
                    rows.write(lo, data_out, indices_out)
                _messages.vprint(
                    verbose, name,
                    f"fitting {n_classes} classes ({multi_class}) on {n_train:,} cells x {n_genes:,} genes, "
                    f"{nnz:,} values {'in a scratch file in ' + str(where) if on_disk else 'in memory'}, "
                    f"{threads} threads",
                )
                coef, intercept, n_iter, failed = _fit(
                    rows, codes[train], present, weights, mean, sd, C, multi_class == "multinomial",
                    _default_max_iter(n_train) if max_iter is None else int(max_iter), tol, threads,
                )
            finally:
                rows.close()

    converged = not failed
    if failed:
        status, message, gradient = max(failed, key=lambda f: f[2])
        why = "; raise max_iter" if all(f[0] == 1 for f in failed) else f": {message}"
        _messages.warn(
            name,
            f"L-BFGS stopped after {n_iter} iterations without reaching tol={tol:g} in {len(failed)} of "
            f"{n_classes} fit(s) (largest gradient entry {gradient:.3g}){why}",
        )
    n_all = classes.size
    coef_all = np.zeros((n_all, n_genes))
    coef_all[present] = coef.T
    intercept_all = np.full(n_all, -np.inf)
    intercept_all[present] = intercept
    _messages.print_done(
        verbose, name,
        f"{n_classes} classes, {n_genes:,} genes, {n_iter} iterations{'' if converged else ' (not converged)'}",
    )
    return LogisticClassifier(
        classes=classes, genes=np.asarray(var.index[kept], dtype=str), coef_=coef_all, intercept_=intercept_all,
        mean=mean, sd=sd, multi_class=multi_class, C=float(C), n_iter=n_iter, converged=converged,
        version=__version__,
    )


class _Lockstep:
    """Independent L-BFGS runs, one per thread, whose evaluations are made
    together: each round, every unfinished run submits its next point and
    waits; the last to arrive calls ``evaluate`` on all of them (one pass
    over the matrix) and hands each its result. A run that finishes leaves,
    so the rest no longer wait for it. Only one thread evaluates at a time,
    so numba runs one parallel region at a time."""

    def __init__(self, evaluate, n_runs: int):
        self._evaluate = evaluate
        self._ready = threading.Condition()
        self._active = set(range(n_runs))
        self._pending: dict[int, np.ndarray] = {}
        self._results: dict[int, tuple[float, np.ndarray]] = {}
        self._round = 0
        self._error: BaseException | None = None

    def __call__(self, run: int, theta: np.ndarray) -> tuple[float, np.ndarray]:
        with self._ready:
            self._pending[run] = np.array(theta, dtype=np.float64)
            round_ = self._round
            self._evaluate_if_ready()
            while self._round == round_:
                self._ready.wait()
            if self._error is not None:
                raise self._error
            return self._results.pop(run)

    def leave(self, run: int) -> None:
        with self._ready:
            self._active.discard(run)
            self._evaluate_if_ready()

    def _evaluate_if_ready(self) -> None:
        if not self._pending or self._pending.keys() != self._active:
            return
        try:
            self._results.update(self._evaluate(self._pending))
        except BaseException as error:  # every waiting run raises it
            self._error = error
        self._pending = {}
        self._round += 1
        self._ready.notify_all()


def _objective(rows: _Rows, y, w, mean, sd, C, multinomial, threads):
    """The training objective on CellTypist's features in scikit-learn's
    coordinates: coefficients ``W`` (genes x classes) on the z-scores
    ``(x - mean) / sd`` and the intercepts ``c`` of that centred model.

    Returns ``evaluate(W, c) -> (terms, grad_W, grad_c)``: per class (for
    multinomial the data loss is all in class 0's term) the weighted mean
    loss plus ``‖W_k‖² / (2 C Σ w)``, so the objective is ``terms.sum()``
    and, for one-vs-rest, class ``k``'s binary objective is ``terms[k]``.
    Each call is one pass of :func:`_logistic_loss_grad` over the stored,
    uncentred values: logits ``x V + c - m W`` with ``V = W / sd`` and
    ``m = mean / sd``; the gradient in ``W`` is ``Xᵀ R / sd - m ⊗ Σ R``."""
    n_genes = sd.size
    total = float(w.sum())
    blocks = rows.blocks(rows.indptr.size - 1)
    largest = max(int(rows.indptr[hi] - rows.indptr[lo]) for lo, hi in blocks)
    data_buffer = np.empty(largest if rows.file is not None else 0, np.float32)
    indices_buffer = np.empty(largest if rows.file is not None else 0, np.int32)
    bounds = [_thread_bounds(rows.indptr[lo:hi + 1] - rows.indptr[lo], threads) for lo, hi in blocks]
    centre = mean / sd
    buffers = {}

    def evaluate(W: np.ndarray, c: np.ndarray):
        n_classes = W.shape[1]
        if n_classes not in buffers:
            buffers.clear()
            buffers[n_classes] = (np.zeros((threads, n_genes, n_classes)), np.zeros((threads, n_classes)),
                                  np.zeros((threads, n_classes)))
        G, gb, losses = buffers[n_classes]
        V = np.ascontiguousarray(W / sd[:, None])
        b = c - centre @ W
        G.fill(0.0)
        gb.fill(0.0)
        losses.fill(0.0)
        for (lo, hi), block_bounds in zip(blocks, bounds):
            indptr, data, indices = rows.read(lo, hi, data_buffer, indices_buffer)
            _logistic_loss_grad(indptr, indices, data, y[lo:hi], w[lo:hi], V, b, block_bounds, multinomial, G, gb,
                                losses)
        residual = gb.sum(axis=0)
        terms = losses.sum(axis=0) / total + (W * W).sum(axis=0) / (2.0 * C * total)
        grad_W = (G.sum(axis=0) / sd[:, None] - np.outer(centre, residual)) / total + W / (C * total)
        return terms, grad_W, residual / total

    return evaluate


def _fit(rows: _Rows, labels, present, weights, mean, sd, C, multinomial, max_iter, tol, threads):
    """scikit-learn's L-BFGS fit of :func:`_objective`.

    Multinomial is one problem. One-vs-rest is one binary problem per class,
    each its own L-BFGS run from zero with scikit-learn's options, so each
    follows the path of scikit-learn's own binary fit (and stops where it
    stops); the runs are evaluated together, one pass for all of them
    (:class:`_Lockstep`).

    Returns the coefficients, intercepts, iterations (the most of any run),
    and the runs that did not converge as ``(status, message, largest
    gradient entry)``."""
    n_genes, n_classes = sd.size, present.size
    y = np.searchsorted(present, labels).astype(np.int64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    evaluate = _objective(rows, y, w, mean, sd, C, multinomial, threads)
    options = {"maxiter": max_iter, "gtol": tol, **_LBFGS_OPTIONS}

    if multinomial:
        size = n_genes * n_classes

        def objective(theta):
            terms, grad_W, grad_c = evaluate(theta[:size].reshape(n_genes, n_classes), theta[size:])
            return float(terms.sum()), np.concatenate([grad_W.ravel(), grad_c])

        result = optimize.minimize(objective, np.zeros(size + n_classes), method="L-BFGS-B", jac=True, options=options)
        failed = [] if result.status == 0 else [(result.status, result.message, float(np.abs(result.jac).max()))]
        return result.x[:size].reshape(n_genes, n_classes), result.x[size:], int(min(result.nit, max_iter)), failed

    W, c = np.zeros((n_genes, n_classes)), np.zeros(n_classes)

    def evaluate_runs(points: dict[int, np.ndarray]) -> dict[int, tuple[float, np.ndarray]]:
        for k, theta in points.items():
            W[:, k], c[k] = theta[:n_genes], theta[n_genes]
        terms, grad_W, grad_c = evaluate(W, c)
        return {k: (float(terms[k]), np.append(grad_W[:, k], grad_c[k])) for k in points}

    lockstep = _Lockstep(evaluate_runs, n_classes)
    results: list = [None] * n_classes
    errors: list[BaseException] = []

    def run(k: int) -> None:
        try:
            results[k] = optimize.minimize(lambda theta: lockstep(k, theta), np.zeros(n_genes + 1), method="L-BFGS-B",
                                           jac=True, options=options)
        except BaseException as error:
            errors.append(error)
        finally:
            lockstep.leave(k)

    workers = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(n_classes)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if errors:
        raise errors[0]
    coef = np.column_stack([r.x[:n_genes] for r in results])
    failed = [(r.status, r.message, float(np.abs(r.jac).max())) for r in results if r.status != 0]
    return coef, np.array([r.x[n_genes] for r in results]), int(max(min(r.nit, max_iter) for r in results)), failed


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


def _over_clustering_resolution(n_cells: int) -> int:
    """CellTypist's Leiden resolution for over-clustering ``n_cells`` cells."""
    for limit, resolution in ((5_000, 5), (20_000, 10), (40_000, 15), (100_000, 20), (200_000, 25)):
        if n_cells < limit:
            return resolution
    return 30


def _neighbour_graph(data, path: Path | None, name: str):
    """The connectivities and ``uns["neighbors"]`` of the query."""
    if path is None:
        if "neighbors" not in data.uns:
            raise ValueError(f"{name}: majority voting needs over_clustering or a neighbour graph (cx.pp.neighbors)")
        neighbors = dict(data.uns["neighbors"])
        return data.obsp[neighbors.get("connectivities_key", "connectivities")], neighbors
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        if "neighbors" not in f.get("uns", {}):
            raise ValueError(
                f"{name}: majority voting needs over_clustering or a neighbour graph in uns['neighbors'] "
                "(cx.pp.neighbors); CellTypist builds one itself, crispyx does not"
            )
        neighbors = read_elem(f["uns"]["neighbors"])
        return read_elem(f["obsp"][neighbors.get("connectivities_key", "connectivities")]), neighbors


def _majority_vote(predicted: np.ndarray, clusters: np.ndarray, min_prop: float) -> np.ndarray:
    """CellTypist's majority voting: each cluster's most frequent label
    (ties to the first in sorted order), ``Heterogeneous`` where its share is
    below ``min_prop``."""
    votes = pd.crosstab(predicted, clusters)
    majority = votes.idxmax(axis=0).astype(str)
    share = (votes / votes.sum(axis=0).to_numpy()).max(axis=0)
    majority[share < min_prop] = "Heterogeneous"
    return majority.loc[clusters].to_numpy()


def _annotate(
    data, model: LogisticClassifier, *, mode: str, p_thres: float, majority_voting: bool, over_clustering,
    min_prop: float, prefix: str, use_raw: bool, layer: str | None, chunk_size: int | None, n_jobs: int | None,
    verbose, name: str,
) -> None:
    """The annotation half of :func:`celltypist`: decision values streamed in
    row chunks, labels, majority voting, and the results written to ``data``."""
    in_memory = isinstance(data, ad.AnnData) and not data.isbacked
    if not in_memory:
        target = resolve_path_to_update(data, "obs", has_inplace=False)
        _close_wrappers_on(target)
        _check_results_writable(target, None, name, "pass an in-memory AnnData to get them in memory")
    with _expression(data, use_raw=use_raw, layer=layer, name=name) as (matrix, obs, var, path):
        if path is not None:
            _messages.print_reading(verbose, name, path)
        query = _QueryPlan(model, pd.Index(var.index), name)
        if query.n_missing:
            _messages.warn(name, f"{query.n_missing} of the model's {model.genes.size} genes are not in the query; "
                                 "they are taken at their training mean")
        decision = np.empty((matrix.shape[0], model.classes.size))
        with _numba_threads(n_jobs):
            for slc, block in _row_chunks(matrix, chunk_size, "annotating", verbose):
                query.decision(block, decision[slc])
    probability = model._probabilities(decision)
    if mode == "best match":
        labels = model.classes[decision.argmax(axis=1)]
    else:
        flags = probability > p_thres
        labels = np.array(["|".join(model.classes[row]) for row in flags], dtype=object)
        labels[labels == ""] = "Unassigned"
    table = pd.DataFrame({"predicted_labels": np.asarray(labels, dtype=object)}, index=obs.index)
    if majority_voting:
        if len(obs) <= 50:
            _messages.warn(name, "majority voting is skipped for 50 cells or fewer, as in CellTypist")
        else:
            if over_clustering is None:
                from .dimred import _leiden_on_graph

                graph, neighbors = _neighbour_graph(data, path, name)
                clusters, _ = _leiden_on_graph(graph, neighbors, _over_clustering_resolution(len(obs)),
                                               key_added="over_clustering")
                clusters = np.asarray(clusters)
            else:
                clusters = _column(over_clustering, obs, "over_clustering", name).to_numpy()
            table["over_clustering"] = clusters
            table["majority_voting"] = _majority_vote(table["predicted_labels"].to_numpy(), clusters, min_prop)
    table["conf_score"] = probability.max(axis=1)
    for column in ("predicted_labels", "over_clustering", "majority_voting"):
        if column in table:
            table[column] = table[column].astype(str).astype("category")
    table.columns = [f"{prefix}{column}" for column in table.columns]
    probability = probability.astype(np.float32)
    _messages.print_done(verbose, name, f"{len(table):,} cells, {table[f'{prefix}predicted_labels'].nunique()} labels")
    params = {"classes": model.classes.astype(str), "multi_class": model.multi_class, "mode": mode,
              "p_thres": float(p_thres), "majority_voting": bool(majority_voting), "min_prop": float(min_prop),
              "crispyx_version": __version__}
    if in_memory:
        for column in table.columns:
            data.obs[column] = table[column].to_numpy()
        data.obsm[f"{prefix}celltypist_probability"] = probability
        data.uns[f"{prefix}celltypist"] = params
        return
    full = load_obs(path)
    for column in table.columns:
        full[column] = table[column].to_numpy()
    _close_wrappers_on(path)
    with h5py.File(path, "r+") as dst:  # one session: the results land together
        write_obsm_to_h5ad(dst, f"{prefix}celltypist_probability", probability)
        write_uns_dict_to_h5ad(dst, f"{prefix}celltypist", params)
        _swap_dataframe(dst, "obs", full, unit="cells")


def celltypist(
    data: "str | Path | ad.AnnData | None",
    model: "LogisticClassifier | str | Path | None" = None,
    *,
    reference: "str | Path | ad.AnnData | None" = None,
    labels: str | Sequence | None = None,
    C: float = 1.0,
    max_iter: int | None = None,
    check_expression: bool = True,
    multi_class: str = "ovr",
    sample_weight: str | Sequence[float] | None = None,
    mask_var: str | Sequence[bool] | None = None,
    scale_cells: str = "labelled",
    tol: float = 1e-4,
    mode: str = "best match",
    p_thres: float = 0.5,
    majority_voting: bool = False,
    over_clustering: str | Sequence | None = None,
    min_prop: float = 0.0,
    prefix: str = "",
    use_raw: bool = False,
    layer: str | None = None,
    chunk_size: int | None = None,
    n_jobs: int | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
) -> LogisticClassifier:
    """Cell-type annotation by CellTypist's method (Domínguez Conde et al.,
    2022), fitted on the sparse matrix in parallel.

    Train on a labelled ``reference`` (CellTypist's ``celltypist.train``),
    annotate ``data`` (its ``celltypist.annotate``), or both; the model is
    returned either way, so one trained here labels other files later::

        model = cx.tl.celltypist(query, reference="ref.h5ad", labels="cell_type")
        model.save("ref.npz")
        cx.tl.celltypist(other_query, "ref.npz")
        model = cx.tl.celltypist(None, reference="ref.h5ad", labels="cell_type")  # train only

    **Training**, with CellTypist's arguments and defaults: genes without
    counts dropped; each gene scaled by its mean and standard deviation
    (ddof 0), the z-scores capped at 10 above; an L2-regularised logistic
    regression with scikit-learn's objective (inverse strength ``C``),
    one-vs-rest. The values are CellTypist's, computed without centring or
    densifying the matrix: the cap is applied to the stored values as
    ``mean + 10 sd``, the scaling is folded into the coefficients and the
    centring into the intercepts. Every evaluation of the loss and gradient
    is one pass of a numba kernel over the labelled cells, in parallel; the
    optimiser is SciPy's L-BFGS-B with scikit-learn's options, in
    scikit-learn's coordinates, whatever the number of cells (CellTypist
    switches to SAG above 50,000 cells; both minimise the same objective and
    agree once converged). One-vs-rest is one L-BFGS run per class, as in
    scikit-learn, each stopping where scikit-learn's would; the runs share
    every pass over the matrix. The reference is read twice, then never
    again.

    **Annotation**: the query's genes are matched to the model's by name;
    extra genes are ignored and a model gene the query lacks is left out of
    the centred model, as at its mean (CellTypist's rule). Values are scaled
    with the model's means and standard deviations and capped at 10 above.
    Streamed in row chunks, in parallel. Written to ``data`` (names after
    ``prefix``): ``obs["predicted_labels"]``, ``obs["conf_score"]`` (the
    largest probability), with majority voting ``obs["over_clustering"]``
    and ``obs["majority_voting"]``; ``obsm["celltypist_probability"]``
    (cells x classes, float32, columns in ``model.classes`` order) and
    ``uns["celltypist"]`` (the classes and the arguments).

    crispyx additions: ``multi_class="multinomial"``, ``sample_weight``,
    ``mask_var``, ``scale_cells``, reference cells without a label (NaN, left
    out of the fit), and the arguments that say how it runs. Not reproduced:
    CellTypist's SGD, mini-batch, GPU, ``feature_selection`` and
    ``with_mean=False`` (which exists to avoid densifying); majority voting
    without ``over_clustering`` clusters the query's existing graph
    (:func:`crispyx.pp.neighbors`) rather than building one; the
    probabilities go to ``obsm`` rather than one ``obs`` column per class;
    the query's expression is not checked. crispyx is independent of the
    CellTypist authors and reads none of their model files.

    Parameters
    ----------
    data
        The query: a path to an h5ad file of log1p-normalised expression (or
        a crispyx AnnData on one), whose file the results are written to; an
        in-memory AnnData, changed in place; or ``None`` to train only.
    model
        A trained model, or the ``.npz`` its :meth:`~LogisticClassifier.save`
        wrote. Give ``model`` or ``reference``, not both.
    reference
        Labelled cells to train on: a path to an h5ad file of log1p-normalised
        expression (counts per 10,000), a crispyx or backed AnnData on one,
        or an in-memory AnnData.
    labels
        With ``reference``: its ``obs`` column of cell types, or one label
        per cell; NaN marks a cell without a label. The classes are a
        categorical's categories (one without cells gets probability 0),
        else the sorted labels.
    C
        Inverse regularisation strength, as scikit-learn's: the objective is
        ``Σ wᵢ lossᵢ / Σ wᵢ + ‖coef‖² / (2 C Σ wᵢ)``, intercepts unpenalised.
        With weights of mean 1, a penalty ``l2 ‖coef‖²`` on the mean loss is
        ``C = 1 / (2 l2 n)``.
    max_iter
        L-BFGS iterations; ``None`` takes CellTypist's: 1,000 below 50,000
        labelled cells, 500 below 500,000, else 200.
    check_expression
        Check, as CellTypist does, that the reference's first labelled cell's
        ``expm1`` values sum to 10,000 (within 1).
    multi_class
        ``"ovr"`` (CellTypist's: a sigmoid per class; rows need not sum to 1)
        or ``"multinomial"`` (a softmax over the classes).
    sample_weight
        Weight per reference cell, or an ``obs`` column of them; scaled to
        mean 1 over the labelled cells. ``None``: all 1.
    mask_var
        Genes to train on: a boolean ``var`` column of the reference (e.g.
        ``"highly_variable"``) or array; ``None`` takes all genes, as
        CellTypist.
    scale_cells
        Reference cells the means and standard deviations come from:
        ``"labelled"`` (CellTypist's: the training cells) or ``"all"`` (also
        the unlabelled ones, e.g. a query pooled with the reference).
    tol
        Stop when the largest gradient entry is below ``tol``, as
        scikit-learn's ``tol`` for L-BFGS.
    mode
        ``"best match"``: the class of the largest decision value.
        ``"prob match"``: every class with probability above ``p_thres``,
        joined by ``|``; ``Unassigned`` when none is.
    p_thres
        Probability threshold of ``"prob match"``.
    majority_voting
        Relabel each over-cluster of the query by its most frequent label;
        skipped for 50 cells or fewer, as in CellTypist.
    over_clustering
        ``obs`` column or one label per query cell for majority voting;
        ``None`` runs Leiden (``flavor="igraph"``, 2 iterations, as
        CellTypist) on the query's neighbour graph at CellTypist's
        resolution: 5 below 5,000 cells, 10 below 20,000, 15 below 40,000,
        20 below 100,000, 25 below 200,000, else 30. Needs
        ``pip install 'crispyx[leiden]'``.
    min_prop
        An over-cluster whose top label holds a smaller share is called
        ``Heterogeneous``.
    prefix
        Prefix of every name written to the query.
    use_raw, layer
        Use ``raw`` or ``layers[layer]`` instead of ``X`` (CellTypist uses
        ``X``), in the reference and the query alike.
    chunk_size
        Cells per chunk read; from the file's shape when ``None``.
    n_jobs
        Threads; ``None`` uses every CPU the process may use. A given
        ``n_jobs`` gives the same coefficients every time; another one
        differs by rounding. Run several trainings in separate processes,
        not threads: numba's default threading layer runs one parallel
        region at a time.
    memory_limit_gb
        Memory limit of the process in GB; ``None`` detects the memory
        available. The training copy (8 bytes per stored value) is held in
        memory when it fits in 80% of the budget, else in a scratch file in
        the temporary directory (or beside the reference), read a GB at a
        time each evaluation.
    verbose
        Print progress.

    Returns
    -------
    LogisticClassifier
        The model trained on ``reference``, or the ``model`` given (loaded
        when a path); :meth:`~LogisticClassifier.save` writes it.

    References
    ----------
    Domínguez Conde C et al. Cross-tissue immune cell analysis reveals
    tissue-specific features in humans. Science 376, eabl5197 (2022).
    https://doi.org/10.1126/science.abl5197; https://github.com/Teichlab/celltypist
    """
    name = "tl.celltypist"
    if (model is None) == (reference is None):
        raise ValueError(f"{name}: give model (a trained one, or its .npz) or reference (with labels), not both")
    if (reference is None) != (labels is None):
        raise ValueError(f"{name}: labels, the obs column of the cell types, go with reference and only with it")
    if data is None and reference is None:
        raise ValueError(f"{name}: nothing to do without data or reference")
    if mode not in _MODES:
        raise ValueError(f"{name}: mode must be one of {_MODES}; received {mode!r}")
    if multi_class not in _MULTI_CLASS:
        raise ValueError(f"{name}: multi_class must be one of {_MULTI_CLASS}; received {multi_class!r}")
    if scale_cells not in ("labelled", "all"):
        raise ValueError(f"{name}: scale_cells must be 'labelled' or 'all'; received {scale_cells!r}")
    if not C > 0 or not tol > 0:
        raise ValueError(f"{name}: C and tol must be positive")
    if reference is not None:
        model = _train(
            reference, labels, C=C, max_iter=max_iter, check_expression=check_expression, multi_class=multi_class,
            sample_weight=sample_weight, mask_var=mask_var, scale_cells=scale_cells, tol=tol, use_raw=use_raw,
            layer=layer, chunk_size=chunk_size, n_jobs=n_jobs, memory_limit_gb=memory_limit_gb, verbose=verbose,
            name=name,
        )
    elif not isinstance(model, LogisticClassifier):
        model = LogisticClassifier.load(model)
    if data is not None:
        _annotate(
            data, model, mode=mode, p_thres=p_thres, majority_voting=majority_voting, over_clustering=over_clustering,
            min_prop=min_prop, prefix=prefix, use_raw=use_raw, layer=layer, chunk_size=chunk_size, n_jobs=n_jobs,
            verbose=verbose, name=name,
        )
    return model
