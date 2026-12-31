"""Logistic regression on a sparse matrix, fitted in parallel and out of core: CellTypist's trainer
(:class:`LogisticClassifier`), its scaling folded into the coefficients, and CellTypist's model files
read without running a pickle. Used by :mod:`crispyx.singlecell.classify` and by logistic markers."""

from __future__ import annotations

import math
import os
import pickle
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import anndata as ad
import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize
from scipy.special import expit, softmax

from .._core import messages as _messages
from .._core.budget import _exceeds_job_headroom, _numba_threads, _resolve_memory_limit_bytes
from .._core.checkpoint import SCHEMAS, _create_progress_context
from .._core.grouping import _group_moments_csr
from .._version import __version__
from ..io.backed import resolve_data_path
from ..io.files import scratch
from ..io.h5 import load_obs
from ..io.stream import (
    _detect_backed_sparse_format,
    _expression_source,
    _open_matrix,
    _selected_columns,
    calculate_optimal_chunk_size,
    iter_matrix_chunks,
)

# =============================================================================
# Logistic regression (cell-type annotation)
# =============================================================================


@nb.njit(cache=True, nogil=True)
def _count_kept_rows(indptr, indices, data, row_dest, col_map, counts):
    """Add to ``counts[row_dest[i]]`` the non-zero entries of CSR row ``i``
    in a column with ``col_map[column] >= 0``; rows with ``row_dest < 0``
    are skipped. Sizes the compact copy :func:`_fill_kept_rows` writes."""
    for row in range(row_dest.shape[0]):
        dest = row_dest[row]
        if dest < 0:
            continue
        for entry in range(indptr[row], indptr[row + 1]):
            if col_map[indices[entry]] >= 0 and data[entry] != 0:
                counts[dest] += 1


@nb.njit(cache=True, nogil=True)
def _fill_kept_rows(indptr, indices, data, row_dest, col_map, cap, out_indptr, out_indices, out_data, base):
    """Write CSR row ``i``'s entries counted by :func:`_count_kept_rows` to
    row ``row_dest[i]`` of the compact CSR (``out_indptr``; ``out_indices``
    and ``out_data`` start at entry ``base`` of it): the column renumbered by
    ``col_map``, the value capped at ``cap`` of its new column, as float32."""
    for row in range(row_dest.shape[0]):
        dest = row_dest[row]
        if dest < 0:
            continue
        position = out_indptr[dest] - base
        for entry in range(indptr[row], indptr[row + 1]):
            column = col_map[indices[entry]]
            value = data[entry]
            if column >= 0 and value != 0:
                out_indices[position] = column
                out_data[position] = min(np.float64(value), cap[column])
                position += 1


@nb.njit(parallel=True, cache=True, nogil=True)
def _logistic_loss_grad(indptr, indices, data, y, w, V, b, bounds, multinomial, G, gb, losses):
    """Add each row block's weighted loss, gradient ``Xᵀ R`` and intercept
    gradient ``Σ R`` into ``losses[t]`` (per class for one-vs-rest, all in
    column 0 for multinomial), ``G[t]`` (genes x classes) and ``gb[t]``,
    block ``t`` being rows ``bounds[t]`` to ``bounds[t + 1]`` of
    the CSR (one block per thread, summed by the caller in block order, so
    a fixed split gives the same bits every time).

    A row's logits are ``x V + b``. ``multinomial``: the cross-entropy of a
    softmax over the classes (log-sum-exp from the row maximum); otherwise
    one-vs-rest, the sum over classes of the binary log-loss of a sigmoid
    (``log1p(exp(-|z|))`` form). ``R`` is ``w (p - onehot(y))`` either way.
    Accumulated in float64 whatever the dtype of ``data``; the matrix is
    read once per call."""
    n_classes = V.shape[1]
    for t in nb.prange(bounds.shape[0] - 1):
        z = np.empty(n_classes)
        g_t = G[t]
        gb_t = gb[t]
        loss_t = losses[t]
        for row in range(bounds[t], bounds[t + 1]):
            for k in range(n_classes):
                z[k] = b[k]
            for entry in range(indptr[row], indptr[row + 1]):
                value = np.float64(data[entry])
                column = indices[entry]
                for k in range(n_classes):
                    z[k] += value * V[column, k]
            weight = w[row]
            label = y[row]
            if multinomial:
                top = z[0]
                for k in range(1, n_classes):
                    if z[k] > top:
                        top = z[k]
                own = z[label] - top
                total = 0.0
                for k in range(n_classes):
                    z[k] = math.exp(z[k] - top)
                    total += z[k]
                loss_t[0] += weight * (math.log(total) - own)
                for k in range(n_classes):
                    z[k] = weight * (z[k] / total - (1.0 if k == label else 0.0))
            else:
                for k in range(n_classes):
                    value = z[k]
                    softplus = max(value, 0.0) + math.log1p(math.exp(-abs(value)))
                    if value >= 0.0:
                        p = 1.0 / (1.0 + math.exp(-value))
                    else:
                        e = math.exp(value)
                        p = e / (1.0 + e)
                    if k == label:
                        loss_t[k] += weight * (softplus - value)
                        z[k] = weight * (p - 1.0)
                    else:
                        loss_t[k] += weight * softplus
                        z[k] = weight * p
            for k in range(n_classes):
                gb_t[k] += z[k]
            for entry in range(indptr[row], indptr[row + 1]):
                value = np.float64(data[entry])
                column = indices[entry]
                for k in range(n_classes):
                    g_t[column, k] += value * z[k]


@nb.njit(parallel=True, cache=True, nogil=True)
def _logistic_decision(indptr, indices, data, col_map, cap, V, b, out):
    """``out[i] = b + Σ min(x, cap) V`` over CSR row ``i``'s entries in a
    column with ``col_map[column] >= 0`` (the model's gene it maps to):
    the decision values of a query's rows, in parallel over rows."""
    n_classes = V.shape[1]
    for row in nb.prange(out.shape[0]):
        for k in range(n_classes):
            out[row, k] = b[k]
        for entry in range(indptr[row], indptr[row + 1]):
            gene = col_map[indices[entry]]
            if gene < 0:
                continue
            value = min(np.float64(data[entry]), cap[gene])
            for k in range(n_classes):
                out[row, k] += value * V[gene, k]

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


def _save_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    """``np.savez`` to ``path`` as named (given a name, NumPy would append ``.npz``), with the model format."""
    with open(path, "wb") as handle:
        np.savez(handle, format=np.str_(SCHEMAS["classifier"]), **arrays)


def _check_format(z, path: str | Path) -> None:
    """Refuse a saved model of another format than this version writes."""
    saved = str(z["format"]) if "format" in z.files else None
    if saved != SCHEMAS["classifier"]:
        raise ValueError(
            f"{path} holds a model saved in the format of crispyx {saved or '0.2 or earlier'}, which crispyx "
            f"{__version__} does not read; train it again"
        )


@dataclass(frozen=True, eq=False)
class LogisticClassifier:
    """A cell-type classifier, as :func:`~crispyx.tl.celltypist` returns it.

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
    l1_ratio
        The L1 share of the elastic-net penalty (0: CellTypist's L2).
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
    l1_ratio: float = 0.0

    def save(self, path: str | Path) -> None:
        """Write the model to ``path``, under that exact name (``.npz``
        format, no pickle)."""
        _save_npz(path, self._arrays())

    @classmethod
    def load(cls, path: str | Path) -> "LogisticClassifier":
        """Read a model written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            if "refines" in z.files:
                raise ValueError(f"{path} holds a HierarchicalClassifier; read it with HierarchicalClassifier.load")
            _check_format(z, path)
            return cls._from_arrays(z)

    def _arrays(self, prefix: str = "") -> dict[str, np.ndarray]:
        fields = {
            "classes": self.classes.astype(str), "genes": self.genes.astype(str), "coef_": self.coef_,
            "intercept_": self.intercept_, "mean": self.mean, "sd": self.sd, "multi_class": np.str_(self.multi_class),
            "C": np.float64(self.C), "n_iter": np.int64(self.n_iter), "converged": np.bool_(self.converged),
            "version": np.str_(self.version), "l1_ratio": np.float64(self.l1_ratio),
        }
        return {f"{prefix}{key}": value for key, value in fields.items()}

    @classmethod
    def from_celltypist(cls, path: str | Path) -> "LogisticClassifier":
        """A model of CellTypist's (its ``.pkl``, as ``models.download_models``
        fetches them, or one ``celltypist.train`` wrote): its classes, genes,
        coefficients, intercepts and scaling, so :func:`~crispyx.tl.celltypist` annotates as
        CellTypist with it. Read without running the pickle: scikit-learn's
        objects are taken as their attributes, NumPy's arrays rebuilt, and
        anything else refused, so a ``.pkl`` from anywhere is safe to read.
        ``celltypist(model="x.pkl")`` reads it the same way."""
        return _read_celltypist(path)

    @classmethod
    def _from_arrays(cls, z, prefix: str = "") -> "LogisticClassifier":
        return cls(
            classes=z[f"{prefix}classes"], genes=z[f"{prefix}genes"], coef_=z[f"{prefix}coef_"],
            intercept_=z[f"{prefix}intercept_"], mean=z[f"{prefix}mean"], sd=z[f"{prefix}sd"],
            multi_class=str(z[f"{prefix}multi_class"]), C=float(z[f"{prefix}C"]), n_iter=int(z[f"{prefix}n_iter"]),
            converged=bool(z[f"{prefix}converged"]), version=str(z[f"{prefix}version"]),
            l1_ratio=float(z[f"{prefix}l1_ratio"]),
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
        var_names, genes = var_names.astype(str), pd.Index(model.genes.astype(str))
        if genes.has_duplicates:
            raise ValueError(f"{name}: the model's genes repeat ({sorted(set(genes[genes.duplicated()]))[:5]}); "
                             "each must have one coefficient per class")
        repeated = var_names.duplicated(keep=False)
        ambiguous = sorted(set(var_names[repeated & var_names.isin(genes)]))
        if ambiguous:  # repeats of other genes are never read
            raise ValueError(f"{name}: var_names repeat for model genes ({ambiguous[:5]}); genes are matched to the "
                             "model's by name")
        unique_columns = np.flatnonzero(~repeated)
        position = pd.Index(var_names[~repeated]).get_indexer(genes)
        found = position >= 0
        if not found.any():
            raise ValueError(f"{name}: none of the model's {model.genes.size} genes is in var_names")
        position = np.where(found, unique_columns[np.maximum(position, 0)], -1)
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
        if block.shape[1] != self.col_map.size:  # the kernel indexes col_map by column, unchecked
            raise ValueError(f"the matrix has {block.shape[1]} columns for {self.col_map.size} var_names")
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
    """``frame[values]`` when ``values`` names a column; a Series matched to
    ``frame``'s rows by its index; else one value per row, in order. A
    categorical keeps its categories."""
    if isinstance(values, str):
        if values not in frame.columns:
            raise KeyError(f"{name}: {what} {values!r} is not a column")
        return frame[values]
    if isinstance(values, pd.Series):
        if values.index.has_duplicates or not frame.index.isin(values.index).all():
            raise ValueError(f"{name}: {what} is a Series whose index does not name every row once; a Series is "
                             "matched to the rows by its index (pass .to_numpy() to match them in order)")
        return values.reindex(frame.index)
    values = values if isinstance(values, pd.Categorical) else np.asarray(values)
    if len(values) != len(frame):
        raise ValueError(f"{name}: {what} has {len(values)} entries for {len(frame)} rows")
    return pd.Series(values, index=frame.index)


def _label_codes(labels, obs: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's class (``-1`` unlabelled: NaN) and the classes: a
    categorical's categories, else the labels' sorted values (numbers as
    numbers, as scikit-learn and CellTypist; mixed types as text)."""
    values = _column(labels, obs, "labels", name)
    if isinstance(values.dtype, pd.CategoricalDtype):
        classes = values.cat.categories.astype(str)
        codes = values.cat.codes.to_numpy(dtype=np.int64)
    else:
        missing = values.isna().to_numpy()
        raw = values.to_numpy()
        try:
            kinds = pd.Index(np.unique(raw[~missing]))
        except TypeError:  # unorderable mixed types: sorted as text
            raw = values.astype(str).to_numpy()
            kinds = pd.Index(np.unique(raw[~missing]))
        codes = np.where(missing, -1, kinds.get_indexer(raw)).astype(np.int64)
        classes = kinds.astype(str)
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
    """Scanpy's ``mask_var``: all genes, a boolean ``var`` column or array;
    or a list of gene names."""
    if mask_var is None:
        return np.ones(len(var), dtype=bool)
    if not isinstance(mask_var, str) and len(mask_var) and all(isinstance(g, str) for g in mask_var):  # names
        mask = var.index.astype(str).isin([str(g) for g in mask_var])
        if not mask.any():
            raise ValueError(f"{name}: mask_var names no gene of var_names")
        return mask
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

    def __init__(self, indptr: np.ndarray, scratch_near: Path | None):
        """In memory when ``scratch_near`` is ``None``, else in a scratch
        file there or in the temporary directory (:func:`scratch`)."""
        self.indptr = indptr
        self.nnz = int(indptr[-1])
        self.file = None
        self.where: Path | None = None
        self._cleanup = ExitStack()
        # Zeroed: rows are sized before the kept genes are known (pass 1), so a slot
        # left unwritten (a gene dropped, every square underflowing) must stay a
        # harmless explicit zero in column 0, not a stray column index.
        if scratch_near is None:
            self.data = np.zeros(self.nnz, dtype=np.float32)
            self.indices = np.zeros(self.nnz, dtype=np.int32)
            return
        path = self._cleanup.enter_context(scratch("celltypist", scratch_near, nbytes=8.0 * self.nnz, suffix=".bin"))
        self.where = path.parent
        self.file = open(path, "w+b")
        try:
            os.unlink(path)
        except OSError:
            pass  # removed on close instead
        self.file.truncate(8 * self.nnz)

    def shown(self) -> str:
        """Where the matrix is, as a message has it."""
        if self.where is None:
            return "in memory"
        return f"in a scratch file in {_messages.shown_path(self.where)}"

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
        self._cleanup.close()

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
        """Drop the file's pages from the page cache when it does not fit in
        what the job's memory limit leaves
        (:func:`~crispyx._core.budget._exceeds_job_headroom`)."""
        if hasattr(os, "posix_fadvise") and _exceeds_job_headroom(8 * self.nnz):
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


def _train(data, labels, *, feature_selection: bool = False, top_genes: int = 300, **train) -> LogisticClassifier:
    """The training half of :func:`~crispyx.tl.celltypist`; with ``feature_selection``,
    CellTypist's two rounds: a fit, then a fit on the union of each class's
    ``top_genes`` genes of largest absolute coefficient."""
    model = _train_once(data, labels, **train)
    if not feature_selection:
        return model
    if model.genes.size <= top_genes:
        raise ValueError(f"{train['name']}: feature_selection keeps {top_genes} genes a class (top_genes), but the "
                         f"model has only {model.genes.size}")
    fitted = np.isfinite(model.intercept_)  # classes with cells
    top = np.argsort(-np.abs(model.coef_[fitted]), axis=1, kind="stable")[:, :top_genes]
    return _train_once(data, labels, **{**train, "mask_var": list(model.genes[np.unique(top)])})


def _train_once(
    data, labels, *, C: float, max_iter: int | None, check_expression: bool, multi_class: str, sample_weight,
    mask_var, scale_cells: str, tol: float, use_raw: bool, layer: str | None, chunk_size: int | None,
    n_jobs: int | None, memory_limit_gb: float | None, verbose, name: str, l1_ratio: float = 0.0,
    fixed: "LogisticClassifier | None" = None, anchored: bool = True, standardize: bool = True,
) -> LogisticClassifier:
    """One fit: two passes over ``data`` (the scaling cells' moments and
    each labelled cell's stored values, then the labelled cells' kept genes
    into the compact copy), then the fit. ``fixed``: :func:`refit`'s model,
    whose genes, scaling and coefficients (the start, and with ``anchored``
    the penalty's centre) are kept. ``standardize=False``: the values as they
    are (no scaling, no cap), as scikit-learn's ``LogisticRegression`` on X."""
    with _expression(data, use_raw=use_raw, layer=layer, name=name) as (matrix, obs, var, path):
        if path is not None:
            _messages.print_reading(verbose, name, path)
        n_obs, n_vars = matrix.shape
        codes, classes = _label_codes(labels, obs, name)
        if fixed is not None:  # the model's classes, then the new ones
            known = fixed.classes.astype(str)
            union = np.concatenate([known, np.array([c for c in classes if c not in set(known)], dtype=str)])
            codes = np.where(codes >= 0, pd.Index(union).get_indexer(classes[np.maximum(codes, 0)]), -1)
            classes = union
        train = codes >= 0
        n_train = int(train.sum())
        present = np.unique(codes[train])
        if fixed is not None and anchored:  # the model's trained classes too, without cells: held by the anchor
            present = np.union1d(present, np.flatnonzero(np.isfinite(fixed.intercept_)))
        if present.size < 2:
            raise ValueError(f"{name}: the labelled cells hold {present.size} class(es); a classifier needs two")
        weights = _sample_weights(sample_weight, obs, train, name)
        genes = _gene_mask(mask_var, var, name)
        if fixed is not None:  # the model's genes, however many of them the cells hold
            genes = var.index.astype(str).isin(fixed.genes.astype(str))
            if not genes.any():
                raise ValueError(f"{name}: none of the model's {fixed.genes.size} genes is in var_names")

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
        if not (np.isfinite(sums[0, genes]).all() and np.isfinite(squares[0, genes]).all()):  # mask_var's genes
            raise ValueError(f"{name}: the expression holds NaN or infinite values")
        kept = genes if fixed is not None else genes & (squares[0] > 0)  # CellTypist drops genes without counts
        repeated = var.index[kept].astype(str)
        repeated = sorted(set(repeated[repeated.duplicated()]))
        if repeated:  # a query gene would match one copy and not the other
            raise ValueError(f"{name}: var_names repeat among the genes kept ({repeated[:5]}); genes are matched to a "
                             "query's by name, so make them unique (adata.var_names_make_unique()) or leave the "
                             "copies out with mask_var")
        n_genes, n_classes = int(kept.sum()), int(present.size)
        col_map = np.full(n_vars, -1, dtype=np.int64)
        if fixed is not None:
            n_genes = fixed.genes.size
            col_map[kept] = pd.Index(fixed.genes.astype(str)).get_indexer(var.index[kept].astype(str))
            mean, sd = fixed.mean, fixed.sd
            found = np.zeros(n_genes, dtype=bool)
            found[col_map[kept]] = True
            centre = np.where(found, mean, 0.0)  # a model gene the cells lack: at its mean, z = 0
        else:
            mean_all, sd_all = _scale(sums[0], squares[0], int(n_scale[0]))
            mean, sd = mean_all[kept], sd_all[kept]
            if not standardize:
                mean, sd = np.zeros(n_genes), np.ones(n_genes)
            col_map[kept] = np.arange(n_genes)
            centre = mean
        cap = mean + _CLIP * sd if standardize else np.full(n_genes, np.inf)
        if standardize and (cap < 0).any():  # only signed data: the zeros not stored would escape the cap
            _messages.warn(name, f"{int((cap < 0).sum())} gene(s) lie mostly below 0 (mean under -10 sd): the "
                                 "expression looks signed (scaled?), and its zeros escape the cap of 10 sd that "
                                 "CellTypist applies; train on log1p of normalised counts")
        indptr = np.zeros(n_train + 1, dtype=np.int64)
        np.cumsum(row_nnz, out=indptr[1:])
        nnz = int(indptr[-1])

        budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
        gradient_bytes = 8.0 * n_genes * n_classes
        with _numba_threads(n_jobs) as requested:
            threads = int(max(1, min(requested, _BUFFER_FRACTION * budget // max(gradient_bytes, 1))))
            if threads < requested:  # the block split, and so the rounding, follows the thread count
                _messages.warn(name, f"training on {threads} of {requested} threads: their gradients "
                                     f"({gradient_bytes / 1e6:,.0f} MB each) would take over a quarter of the "
                                     "memory budget; the coefficients differ by rounding from a run on more threads")
            fixed_bytes = 24.0 * n_train + threads * gradient_bytes + 28 * gradient_bytes
            on_disk = 8.0 * nnz + fixed_bytes > _BUDGET_FRACTION * budget
            rows = _Rows(indptr, (path.parent if path is not None else Path(".")) if on_disk else None)
            try:
                # Pass 2: the labelled cells' kept genes, capped, into the compact copy.
                for slc, block in _row_chunks(matrix, chunk_size, "labelled cells", verbose):
                    dest = row_dest[slc][row_dest[slc] >= 0]
                    if dest.size == 0:
                        continue
                    lo, hi = int(indptr[dest[0]]), int(indptr[dest[-1] + 1])
                    if on_disk:
                        data_out, indices_out = np.zeros(hi - lo, np.float32), np.zeros(hi - lo, np.int32)
                    else:
                        data_out, indices_out = rows.data[lo:hi], rows.indices[lo:hi]
                    _fill_kept_rows(block.indptr, block.indices, block.data, row_dest[slc], col_map, cap, indptr,
                                    indices_out, data_out, lo)
                    rows.write(lo, data_out, indices_out)
                _messages.vprint(
                    verbose, name,
                    f"fitting {n_classes} classes ({multi_class}) on {n_train:,} cells x {n_genes:,} genes, "
                    f"{nnz:,} values {rows.shown()}, {threads} threads",
                )
                warm = {}
                if fixed is not None:  # from the model; a new class from 0
                    old = pd.Index(fixed.classes.astype(str)).get_indexer(classes[present])
                    W_old = np.where(old >= 0, fixed.coef_.T[:, np.maximum(old, 0)], 0.0)
                    c_old = np.where(old >= 0, fixed.intercept_[np.maximum(old, 0)], 0.0)
                    warm = {"start": (W_old, np.where(np.isfinite(c_old), c_old, 0.0)),
                            "anchor": W_old if anchored else None}
                coef, intercept, n_iter, failed = _fit(
                    rows, codes[train], present, weights, centre, sd, C, multi_class == "multinomial",
                    _default_max_iter(n_train) if max_iter is None else int(max_iter), tol, threads,
                    l1_ratio=l1_ratio, **warm,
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
    intercept_all = np.full(n_all, -np.inf)
    if fixed is not None:  # a class not fitted here (without cells, not anchored) keeps the model's coefficients
        coef_all[:fixed.classes.size], intercept_all[:fixed.classes.size] = fixed.coef_, fixed.intercept_
    coef_all[present] = coef.T
    intercept_all[present] = intercept
    _messages.print_done(
        verbose, name,
        f"{n_classes} classes, {n_genes:,} genes, {n_iter} iterations{'' if converged else ' (not converged)'}",
    )
    return LogisticClassifier(
        classes=classes, genes=fixed.genes if fixed is not None else np.asarray(var.index[kept], dtype=str),
        coef_=coef_all, intercept_=intercept_all, mean=mean, sd=sd, multi_class=multi_class, C=float(C),
        n_iter=n_iter, converged=converged, version=__version__, l1_ratio=float(l1_ratio),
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


def _objective(rows: _Rows, y, w, mean, sd, C, multinomial, threads, l2: float = 1.0, anchor=None):
    """The training objective on CellTypist's features in scikit-learn's
    coordinates: coefficients ``W`` (genes x classes) on the z-scores
    ``(x - mean) / sd`` and the intercepts ``c`` of that centred model.

    Returns ``evaluate(W, c) -> (terms, grad_W, grad_c)``: per class (for
    multinomial the data loss is all in class 0's term) the weighted mean
    loss plus ``l2 ‖W_k - anchor_k‖² / (2 C Σ w)`` (``anchor`` 0 unless
    given), so the objective is ``terms.sum()``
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
        # numba's thread count belongs to the calling thread; a one-vs-rest
        # round is evaluated on whichever run's thread completes it.
        nb.set_num_threads(threads)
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
        D = W if anchor is None else W - anchor
        terms = losses.sum(axis=0) / total + l2 * (D * D).sum(axis=0) / (2.0 * C * total)
        grad_W = (G.sum(axis=0) / sd[:, None] - np.outer(centre, residual)) / total + l2 * D / (C * total)
        return terms, grad_W, residual / total

    return evaluate


def _fit(rows: _Rows, labels, present, weights, mean, sd, C, multinomial, max_iter, tol, threads, *,
         l1_ratio: float = 0.0, anchor: np.ndarray | None = None, start: tuple | None = None):
    """scikit-learn's L-BFGS fit of :func:`_objective`.

    Multinomial is one problem. One-vs-rest is one binary problem per class,
    each its own L-BFGS run with scikit-learn's options, so each follows the
    path of scikit-learn's own binary fit (and stops where it stops); the
    runs are evaluated together, one pass for all of them
    (:class:`_Lockstep`).

    The penalty is scikit-learn's elastic net on ``D = W - anchor`` (``anchor``
    0 unless given: :func:`refit`'s prior), ``(l1_ratio ‖D‖₁ + (1 - l1_ratio)
    ‖D‖² / 2) / (C Σ w)``. With an L1 part, ``D = P - N`` with ``P, N >= 0``
    (L-BFGS-B's bounds): the same optimum, exact zeros where the bound holds.
    ``start`` is ``(W, c)`` (default 0).

    Returns the coefficients, intercepts, iterations (the most of any run),
    and the runs that did not converge as ``(status, message, largest
    gradient entry)``."""
    n_genes, n_classes = sd.size, present.size
    y = np.searchsorted(present, labels).astype(np.int64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    A = np.zeros((n_genes, n_classes)) if anchor is None else np.asarray(anchor, dtype=np.float64)
    W0, c0 = (np.zeros((n_genes, n_classes)), np.zeros(n_classes)) if start is None else start
    D0 = np.asarray(W0, dtype=np.float64) - A
    evaluate = _objective(rows, y, w, mean, sd, C, multinomial, threads, l2=1.0 - l1_ratio,
                          anchor=None if anchor is None else A)
    l1 = l1_ratio / (C * float(w.sum()))
    options = {"maxiter": max_iter, "gtol": tol, **_LBFGS_OPTIONS}

    def packed(D: np.ndarray, c) -> np.ndarray:  # D (and c) as the optimiser's vector
        if not l1:
            return np.concatenate([D.ravel(), np.atleast_1d(c)])
        return np.concatenate([np.maximum(D, 0).ravel(), np.maximum(-D, 0).ravel(), np.atleast_1d(c)])

    def bounds(size: int, n_c: int):
        if not l1:
            return None
        return optimize.Bounds(np.r_[np.zeros(2 * size), np.full(n_c, -np.inf)], np.full(2 * size + n_c, np.inf))

    def unpacked(theta: np.ndarray, size: int):  # -> D (flat), c, and the L1 norm
        if not l1:
            return theta[:size], theta[size:], 0.0
        P, N = theta[:size], theta[size:2 * size]
        return P - N, theta[2 * size:], float(P.sum() + N.sum())

    def gradient(grad_D: np.ndarray, grad_c) -> np.ndarray:
        if not l1:
            return np.concatenate([grad_D, np.atleast_1d(grad_c)])
        return np.concatenate([grad_D + l1, l1 - grad_D, np.atleast_1d(grad_c)])

    if multinomial:
        size = n_genes * n_classes

        def objective(theta):
            D, c, norm = unpacked(theta, size)
            terms, grad_W, grad_c = evaluate(A + D.reshape(n_genes, n_classes), c)
            return float(terms.sum()) + l1 * norm, gradient(grad_W.ravel(), grad_c)

        result = optimize.minimize(objective, packed(D0, c0), method="L-BFGS-B", jac=True, options=options,
                                   bounds=bounds(size, n_classes))
        D, c, _ = unpacked(result.x, size)
        failed = [] if result.status == 0 else [(result.status, result.message, float(np.abs(result.jac).max()))]
        return A + D.reshape(n_genes, n_classes), c, int(min(result.nit, max_iter)), failed

    W, c = A + D0, np.array(c0, dtype=np.float64)

    def evaluate_runs(points: dict[int, np.ndarray]) -> dict[int, tuple[float, np.ndarray]]:
        norms = {}
        for k, theta in points.items():
            D, c_k, norms[k] = unpacked(theta, n_genes)
            W[:, k], c[k] = A[:, k] + D, c_k[0]
        terms, grad_W, grad_c = evaluate(W, c)
        return {k: (float(terms[k]) + l1 * norms[k], gradient(grad_W[:, k], grad_c[k])) for k in points}

    lockstep = _Lockstep(evaluate_runs, n_classes)
    results: list = [None] * n_classes
    errors: list[BaseException] = []

    def run(k: int) -> None:
        try:
            results[k] = optimize.minimize(lambda theta: lockstep(k, theta), packed(D0[:, k], c[k]), method="L-BFGS-B",
                                           jac=True, options=options, bounds=bounds(n_genes, 1))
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
    fits = [unpacked(r.x, n_genes) for r in results]
    coef = A + np.column_stack([D for D, _, _ in fits])
    failed = [(r.status, r.message, float(np.abs(r.jac).max())) for r in results if r.status != 0]
    return coef, np.array([c_k[0] for _, c_k, _ in fits]), int(max(min(r.nit, max_iter) for r in results)), failed


class _Inert:
    """A scikit-learn object of a CellTypist model, read as its attributes:
    nothing of scikit-learn is imported or run."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, tuple):  # (state, slots)
            state = {**(state[0] or {}), **(state[1] or {})}
        self.__dict__.update(state or {})


class _CellTypistUnpickler(pickle.Unpickler):
    """Reads a CellTypist ``.pkl`` without executing it: scikit-learn's
    classes become :class:`_Inert` holders of their attributes, NumPy's array
    and scalar rebuilders are allowed, anything else is refused (a pickle can
    otherwise call any function)."""

    _NUMPY = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if module.split(".")[0] == "sklearn":
            return type(name, (_Inert,), {})
        if (module, name) in self._NUMPY:
            return super().find_class(module, name)
        if (module, name) in {("copyreg", "_reconstructor"), ("builtins", "object")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"a CellTypist model does not hold {module}.{name}; refused")


def _read_celltypist(path) -> "LogisticClassifier":
    """A CellTypist ``.pkl`` (``{"Model", "Scaler_", "description"}``) as a
    :class:`LogisticClassifier`."""
    with open(path, "rb") as fh:
        obj = _CellTypistUnpickler(fh).load()
    if not isinstance(obj, dict) or not {"Model", "Scaler_"} <= set(obj):
        raise ValueError(f"{path} is not a CellTypist model (a dict with 'Model' and 'Scaler_')")
    clf, scaler = obj["Model"], obj["Scaler_"]
    if hasattr(clf, "estimators_") and not hasattr(clf, "coef_"):  # OneVsRestClassifier
        coef = np.vstack([np.atleast_2d(e.coef_) for e in clf.estimators_])
        intercept = np.concatenate([np.atleast_1d(e.intercept_) for e in clf.estimators_])
    else:
        coef, intercept = np.atleast_2d(np.asarray(clf.coef_, dtype=np.float64)), np.atleast_1d(clf.intercept_)
    classes = np.asarray(clf.classes_).astype(str)
    if coef.shape[0] == 1 and classes.size == 2:  # one score s: CellTypist's columns are -s and s
        coef, intercept = np.vstack([-coef, coef]), np.r_[-intercept, intercept]
    genes = np.asarray(clf.features).astype(str)
    mean = np.asarray(scaler.mean_, dtype=np.float64) if getattr(scaler, "with_mean", True) else np.zeros(genes.size)
    sd = np.asarray(scaler.scale_, dtype=np.float64) if getattr(scaler, "scale_", None) is not None \
        else np.ones(genes.size)
    multi = str(getattr(clf, "multi_class", "ovr"))
    C = getattr(clf, "C", 1.0)
    if C == "deprecated":  # scikit-learn 1.10's own default, its strength given by alpha = 1 / C
        C = 1.0 / clf.alpha if clf.alpha else np.inf
    return LogisticClassifier(
        classes=classes, genes=genes, coef_=np.asarray(coef, dtype=np.float64),
        intercept_=np.asarray(intercept, dtype=np.float64), mean=mean, sd=sd,
        multi_class="multinomial" if multi == "multinomial" else "ovr", C=float(C),
        n_iter=int(np.max(getattr(clf, "n_iter_", 0))), converged=True, version=f"CellTypist model ({path})",
    )
