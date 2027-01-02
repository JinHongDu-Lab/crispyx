"""Expression programmes: NMF per sample and meta-programmes shared by samples.

:func:`nmf_programs` factorises each sample's centred expression at several
ranks (crispyx's own sparse NMF, :mod:`crispyx.singlecell.programs`, on data read from the
file a group of samples at a time); :func:`meta_programs` keeps the robust
programmes and clusters them into meta-programmes, as Gavish et al. (Nature,
2023) did across a thousand tumours, following their published code
(github.com/tiroshlab/3ca, MIT licence) and Kinker et al.'s (Nature
Genetics, 2020) for the transformation.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from .._core import messages as _messages
from .._core.budget import _releasing, _resolve_memory_limit_bytes, _resolve_n_jobs, release_freed_memory
from .._core.checkpoint import _create_progress_context
from .._core.grouping import _add_group_moments
from ..io.backed import AnnData, read_backed, resolve_data_path
from ..io.convert import scratch_copy_bytes, stream_on_fast_axis, validate_format_mismatch_policy
from ..io.h5 import load_obs, load_var
from ..io.stream import (
    _ensure_csr,
    _matrix_shape_and_nbytes,
    calculate_optimal_chunk_size,
    chunk_starts,
    iter_matrix_chunks,
)

#: Iterations over which the loss's decrease is measured for the stopping rule.
_WINDOW = 10

#: Bytes per stored value of X as the solver holds it (CSR: float32 value, int32 index).
BYTES_PER_NONZERO = 8

#: Values summed at a time for X's squared norm in float64.
_NORM_BLOCK = 1 << 20


@dataclass
class NMFResult:
    """``W`` (rows x k), ``H`` (k x columns), the iterations run, the final
    loss ``0.5 * ||X - W H||_F^2`` and whether it converged."""

    W: np.ndarray
    H: np.ndarray
    n_iter: int
    loss: float
    converged: bool


def nndsvda(X: sp.spmatrix, k: int, random_state: int | None = 0) -> tuple[np.ndarray, np.ndarray]:
    """NNDSVD start of ``X`` at rank ``k``, zeros filled with the mean of X
    (scikit-learn's ``init="nndsvda"``), from a randomised truncated SVD."""
    from sklearn.utils.extmath import randomized_svd

    U, S, V = randomized_svd(X, k, random_state=random_state)
    W, H = np.zeros((X.shape[0], k)), np.zeros((k, X.shape[1]))
    W[:, 0], H[0, :] = np.sqrt(S[0]) * np.abs(U[:, 0]), np.sqrt(S[0]) * np.abs(V[0, :])
    for j in range(1, k):
        x, y = U[:, j], V[j, :]
        xp, yp, xn, yn = np.maximum(x, 0), np.maximum(y, 0), np.abs(np.minimum(x, 0)), np.abs(np.minimum(y, 0))
        xp_norm, yp_norm, xn_norm, yn_norm = (np.linalg.norm(a) for a in (xp, yp, xn, yn))
        positive, negative = xp_norm * yp_norm, xn_norm * yn_norm
        if positive > negative:
            u, v, sigma = xp / xp_norm, yp / yp_norm, positive
        else:
            u, v, sigma = xn / max(xn_norm, 1e-300), yn / max(yn_norm, 1e-300), negative
        scale = np.sqrt(S[j] * sigma)
        W[:, j], H[j, :] = scale * u, scale * v
    eps = 1e-6
    W[W < eps], H[H < eps] = 0, 0
    mean = X.sum() / (X.shape[0] * X.shape[1])
    W[W == 0], H[H == 0] = mean, mean
    return W, H


class SparseOperand:
    """X held for the solver: CSR, float32 values and int32 indices (a CSR
    of those types is used as it is, not copied)."""

    def __init__(self, X: sp.spmatrix):
        rows = sp.csr_matrix(X, dtype=np.float32)
        rows.sum_duplicates()
        if rows.indices.dtype != np.int32:
            rows.indices = rows.indices.astype(np.int32)
        self.shape = rows.shape
        self.nnz = rows.nnz
        self._rows = (rows.indptr.astype(np.int64), rows.indices, rows.data)
        self.squared_norm = sum(
            float(np.dot(block, block)) for block in
            (rows.data[i:i + _NORM_BLOCK].astype(np.float64) for i in range(0, rows.nnz, _NORM_BLOCK))
        )
        self.matrix = rows


def nmf(
    X: sp.spmatrix | SparseOperand,
    k: int,
    *,
    max_iter: int = 1000,
    tol: float = 1e-7,
    random_state: int | None = 0,
) -> NMFResult:
    """Factorise ``X`` (non-negative, sparse) as ``W H`` at rank ``k``.

    Iterates HALS updates of W then H until the loss falls by less than
    ``tol`` of itself over 10 iterations, or ``max_iter`` iterations, from
    the NNDSVDa start of the float32 X it holds. Pass a
    :class:`SparseOperand` to fit several ranks without converting X each
    time.
    """
    X = X if isinstance(X, SparseOperand) else SparseOperand(X)
    if not 1 <= k <= min(X.shape):
        raise ValueError(f"NMF rank {k} must be between 1 and the smaller of X's {X.shape[0]} rows and "
                         f"{X.shape[1]} columns")
    W, H = nndsvda(X.matrix, k, random_state)
    # Both factors as rows x k, C-ordered: Ht is Hᵀ, so one kernel updates either.
    W, Ht = np.array(W, dtype=np.float64, order="C"), np.array(np.transpose(H), dtype=np.float64, order="C")
    losses = np.empty(max_iter + 1)
    n_iter, converged = _nmf_hals(*X._rows, X.squared_norm, W, Ht, max_iter, tol, _WINDOW, losses)
    return NMFResult(W, np.ascontiguousarray(Ht.T), int(n_iter), float(losses[n_iter]), bool(converged))


@nb.njit(nogil=True, cache=True)
def _csr_times_dense(indptr, indices, data, dense, out):
    """``out = X @ dense`` for X in CSR (``indptr``, ``indices``, ``data``)
    and a C-ordered ``dense`` of X's columns x k, accumulated in float64
    whatever X's dtype (NMF's X Hᵀ and Xᵀ W). Serial, without the GIL: NMF
    runs its fits in parallel threads (a parallel region costs ~0.2 ms to
    start, more than a sweep of a few hundred cells takes)."""
    k = out.shape[1]
    for row in range(out.shape[0]):
        for t in range(k):
            out[row, t] = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            value = np.float64(data[entry])
            column = indices[entry]
            for t in range(k):
                out[row, t] += value * dense[column, t]


@nb.njit(nogil=True, cache=True)
def _hals_rows(factor, numerator, gram):
    """One HALS sweep of NMF's ``factor`` (rows x k, in place): each entry
    the non-negative least-squares minimiser with the others fixed, given
    ``numerator`` (X Hᵀ for W) and ``gram`` (H Hᵀ). A row's update uses that
    row alone, so sweeping row by row equals sweeping column by column.
    Serial, without the GIL (see :func:`_csr_times_dense`)."""
    k = factor.shape[1]
    for row in range(factor.shape[0]):
        for j in range(k):
            if gram[j, j] <= 0.0:
                continue
            fitted = 0.0
            for t in range(k):
                fitted += factor[row, t] * gram[t, j]
            value = factor[row, j] + (numerator[row, j] - fitted) / gram[j, j]
            factor[row, j] = value if value > 0.0 else 0.0


@nb.njit(nogil=True, cache=True)
def _csr_transpose_times_dense(indptr, indices, data, dense, out):
    """``out = Xᵀ @ dense`` for X in CSR and a C-ordered ``dense`` of X's
    rows x k, by scattering each row into ``out`` (X's columns x k), in
    float64: no column-ordered copy of X (NMF's Xᵀ W). Serial, without the
    GIL (see :func:`_csr_times_dense`)."""
    k = out.shape[1]
    out[:] = 0.0
    for row in range(dense.shape[0]):
        for entry in range(indptr[row], indptr[row + 1]):
            value = np.float64(data[entry])
            column = indices[entry]
            for t in range(k):
                out[column, t] += value * dense[row, t]


@nb.njit(nogil=True, cache=True)
def _gram(factor, out):
    """``out = factorᵀ factor`` (k x k) for a rows x k ``factor``."""
    k = factor.shape[1]
    out[:] = 0.0
    for row in range(factor.shape[0]):
        for a in range(k):
            value = factor[row, a]
            for b in range(a, k):
                out[a, b] += value * factor[row, b]
    for a in range(k):
        for b in range(a):
            out[a, b] = out[b, a]


@nb.njit(nogil=True, cache=True)
def _nmf_hals(indptr, indices, data, squared_norm, W, Ht, max_iter, tol, window, losses):
    """NMF of X (CSR) as W Htᵀ by HALS, in place on ``W`` (rows x k) and ``Ht``
    (columns x k), entirely without the GIL: per iteration, W from X Ht and
    Htᵀ Ht, then Ht from Xᵀ W and Wᵀ W, then the loss ``0.5 ||X - W Htᵀ||²``
    from those products. Stops when the loss falls by less than ``tol`` of
    itself over ``window`` iterations, or after ``max_iter``. ``losses`` (at
    least ``max_iter + 1`` long) receives the losses; returns the iterations
    run and whether the rule stopped them."""
    n, k = W.shape
    g = Ht.shape[0]
    XHt, XtW = np.empty((n, k)), np.empty((g, k))
    HtH, WtW = np.empty((k, k)), np.empty((k, k))
    _gram(Ht, HtH)
    _gram(W, WtW)
    _csr_transpose_times_dense(indptr, indices, data, W, XtW)
    cross = 0.0
    for c in range(g):
        for t in range(k):
            cross += Ht[c, t] * XtW[c, t]
    fit = 0.0
    for a in range(k):
        for b in range(k):
            fit += WtW[a, b] * HtH[a, b]
    losses[0] = 0.5 * max(squared_norm - 2.0 * cross + fit, 0.0)
    for iteration in range(1, max_iter + 1):
        _csr_times_dense(indptr, indices, data, Ht, XHt)
        _hals_rows(W, XHt, HtH)
        _csr_transpose_times_dense(indptr, indices, data, W, XtW)
        _gram(W, WtW)
        _hals_rows(Ht, XtW, WtW)
        _gram(Ht, HtH)
        cross = 0.0
        for c in range(g):
            for t in range(k):
                cross += Ht[c, t] * XtW[c, t]
        fit = 0.0
        for a in range(k):
            for b in range(k):
                fit += WtW[a, b] * HtH[a, b]
        losses[iteration] = 0.5 * max(squared_norm - 2.0 * cross + fit, 0.0)
        if iteration >= window and losses[iteration - window] - losses[iteration] <= tol * losses[iteration]:
            return iteration, True
    return max_iter, False

#: Bytes per stored value of a sample's pieces while read (CSR, float32 and int32), until joined.
_READ_BYTES_PER_NONZERO = 8

#: Bytes per stored value of a chunk while it is read and split into samples (the decoded
#: block, its rows of a sample, their centred values and the piece built from them).
_CHUNK_BYTES_PER_VALUE = 40


def _stored_per_row(backed, n_vars: int) -> float:
    """Stored values per row of ``backed.X`` (all of them for a dense one)."""
    group = getattr(backed.X, "group", None)
    if group is None or "data" not in group:
        return float(n_vars)
    return group["data"].shape[0] / max(1, backed.n_obs)


def _sample_codes(obs: pd.DataFrame, batch_key: str | None, cell_mask: np.ndarray | None, name: str):
    """Each cell's sample code (``-1``: left out) and the samples' names."""
    used = np.ones(len(obs), dtype=bool) if cell_mask is None else np.asarray(cell_mask, dtype=bool)
    if used.shape != (len(obs),):
        raise ValueError(f"{name}: cell_mask has {used.size:,} entries for {len(obs):,} cells")
    codes = np.full(len(obs), -1, dtype=np.int64)
    if batch_key is None:
        codes[used] = 0
        return codes, ["all cells"]
    if batch_key not in obs.columns:
        raise KeyError(f"{name}: obs has no column {batch_key!r}")
    labels = obs[batch_key][used]
    if labels.isna().any():
        raise ValueError(f"{name}: obs[{batch_key!r}] has missing values among the cells used")
    codes[used], names = pd.factorize(labels, sort=True)
    return codes, [str(n) for n in names]


def nmf_programs(
    data: str | Path | AnnData,
    batch_key: str | None = None,
    *,
    ranks: Iterable[int] = range(4, 10),
    n_genes: int = 7000,
    n_top: int = 50,
    cell_mask: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-7,
    random_state: int | None = 0,
    n_jobs: int | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    verbose: int | bool = True,
) -> pd.DataFrame:
    """NMF programmes of each sample, at several ranks.

    Per sample (``batch_key``; all cells as one without), as Gavish et al.
    (Nature, 2023) and Kinker et al. (Nature Genetics, 2020):

    1. its ``n_genes`` genes of highest mean expression in the sample;
    2. each gene centred on its mean over the sample's cells, negative
       values set to 0 (relative expression above the gene's mean);
    3. non-negative matrix factorisation at each rank in ``ranks``; each
       component is a programme, its genes scored by its row of ``H``;
    4. each programme summarised by its ``n_top`` genes of highest score.

    The factorisation minimises the Frobenius loss by hierarchical
    alternating least squares from a deterministic NNDSVDa start, until the
    loss falls by less than ``tol`` of itself over 10 iterations
    (crispyx's solver: the same solution as scikit-learn's ``solver="cd"``
    from the same start, many times faster; on 1,716 cells x 7,000 genes,
    at ranks 4-9, programmes share 49-50 of 50 top genes with it). Gavish et
    al. used the R NMF package's ``snmf/r`` with 10 random starts: the
    programmes agree in kind, not gene for gene.

    The matrix is read twice: the samples' gene means (all samples in one
    pass), then each sample's ``n_genes`` genes, kept sparse (step 2 sets
    every value at or below the gene's mean, zeros included, to 0), for as
    many samples at a time as fit in ``memory_limit_gb`` (8 bytes per stored
    value, 8 more for one sample's pieces as they are joined); chunks
    without their cells are not read. The samples' fits (one per rank) run in ``n_jobs`` threads. Reads
    rows of a CSC file through a CSR copy, as ``format_mismatch_policy``
    decides.

    Parameters
    ----------
    data
        Path to an h5ad file of log-normalised expression (``X``; non-negative
        values), or a crispyx AnnData on it.
    batch_key
        ``obs`` column of the samples, each factorised alone.
    ranks
        NMF ranks (Gavish et al.: 4-9).
    n_genes
        Genes per sample, by mean expression (Gavish et al.: 7,000).
    n_top
        Genes per programme (Gavish et al.: 50).
    cell_mask
        Cells to use (e.g. the malignant cells); ``None`` uses all.
    max_iter, tol
        The solver's iteration cap and stopping rule.
    random_state
        Seed of the randomised SVD of the NNDSVDa start.
    n_jobs
        Threads fitting samples and ranks at once; ``None`` uses every
        available CPU, negative values count back from it, and fewer run
        when ``memory_limit_gb`` holds fewer fits (each takes about 16
        (cells + genes)(rank + 10) bytes). The result does not depend on it.
    chunk_size
        Cells per chunk read; from the matrix's shape when ``None``.
    memory_limit_gb
        Memory limit of the process in GB; ``None`` uses the memory
        detected as available.
    format_mismatch_policy
        What to do with a CSC file (see ``crispyx.io.convert.stream_on_fast_axis``).
    verbose
        Print progress.

    Returns
    -------
    pd.DataFrame
        A row per programme and top gene: ``batch``, ``rank``, ``program``
        (``"<batch>.<rank>.<component>"``), ``order`` (1 to ``n_top``, by
        score), ``gene`` (``var_names``) and ``score``. The input of
        :func:`meta_programs`.
    """
    name = "tl.nmf_programs"
    validate_format_mismatch_policy(format_mismatch_policy)
    ranks = sorted({int(k) for k in ranks})
    if not ranks or ranks[0] < 1:
        raise ValueError(f"{name}: ranks must be positive integers")
    if not 1 <= n_top <= n_genes:
        raise ValueError(f"{name}: n_top must be between 1 and n_genes")
    if max_iter < 1 or not tol >= 0:
        raise ValueError(f"{name}: max_iter must be at least 1 and tol non-negative")
    path = resolve_data_path(data)
    _messages.print_reading(verbose, name, path)
    obs, var_names = load_obs(path), load_var(path).index
    codes, samples = _sample_codes(obs, batch_key, cell_mask, name)
    n_samples, n_vars = len(samples), len(var_names)
    cells = np.bincount(codes[codes >= 0], minlength=n_samples)
    if not cells.any():
        raise ValueError(f"{name}: no cell is used")
    small = cells < max(ranks)
    if small.any():
        found = ", ".join(f"{samples[s]} ({cells[s]})" for s in np.flatnonzero(small))
        raise ValueError(f"{name}: fewer cells than the largest rank ({max(ranks)}) in {found}")
    limit = _resolve_memory_limit_bytes(memory_limit_gb, name)
    accumulators = 3 * 8.0 * n_samples * n_vars
    if accumulators > limit:
        raise MemoryError(f"{name}: the gene sums of {n_samples:,} samples need {accumulators / 1e9:.2f} GB, more than "
                          f"the {limit / 1e9:.2f} GB available: raise memory_limit_gb, or run on fewer samples at a time")
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(len(obs), n_vars)

    rows, unsettled = [], []
    with stream_on_fast_axis(
        path, axis=0, policy=format_mismatch_policy, fn_name=name, scratch_dir=path.parent,
        chunk_size=chunk_size, memory_limit_gb=memory_limit_gb, verbose=verbose,
    ) as stream_path:
        backed = read_backed(stream_path)
        try:
            used = codes >= 0

            # A chunk read takes about _CHUNK_BYTES_PER_VALUE per stored value (the block, its
            # rows of a sample, their centred values): at most an eighth of what the sums leave.
            per_row = _stored_per_row(backed, n_vars)
            rows_read = int(max(1, min(chunk_size, (limit - accumulators) / 8 / (_CHUNK_BYTES_PER_VALUE * max(per_row, 1.0)))))
            chunk_bytes = _CHUNK_BYTES_PER_VALUE * per_row * rows_read

            def blocks(selected):
                for slc, block in iter_matrix_chunks(
                    backed, axis=0, chunk_size=rows_read, convert_to_dense=False, warn_slow_axis=False,
                    selected=selected,
                ):
                    yield slc, _ensure_csr(block)

            # Pass 1: each sample's gene sums and stored values per gene.
            sums, squares = np.zeros((n_samples, n_vars)), np.zeros((n_samples, n_vars))
            stored, counted = np.zeros((n_samples, n_vars), dtype=np.int64), np.zeros(n_samples, dtype=np.int64)
            n_chunks = len(chunk_starts(len(obs), rows_read, selected=used))
            with _create_progress_context(n_chunks, "gene means", verbose, unit="chunk") as bar:
                for slc, block in blocks(used):
                    mine = block if used[slc].all() else block[used[slc]]  # a chunk spans unused cells too
                    if mine.nnz and mine.data.min() < 0:
                        raise ValueError(f"{name}: X holds negative values; pass log-normalised expression")
                    _add_group_moments(block, codes[slc], sums, squares, stored, counted)
                    bar.update(1)
            del squares
            means = sums / cells[:, None]
            del sums
            genes = [np.sort(np.argsort(-means[s], kind="stable")[:n_genes]) for s in range(n_samples)]
            genes = [g[means[s, g] > 0] for s, g in enumerate(genes)]
            fewest = max(n_top, max(ranks))
            short = [s for s in range(n_samples) if len(genes[s]) < fewest]
            if short:
                raise ValueError(f"{name}: fewer than {fewest} expressed genes (n_top, and the largest rank) in "
                                 f"{', '.join(samples[s] for s in short)}")
            # A sample's stored values over its genes bound those left after centring.
            bound = np.array([float(stored[s, genes[s]].sum()) for s in range(n_samples)])
            del stored

            # Pass 2, a group of samples at a time: read and centre them, then factorise them
            # together, their ranks in parallel threads. A sample is held as CSR (8 bytes per
            # stored value) from its pieces (8 more, until they are joined, one sample at a time).
            room = limit - accumulators / 3 - chunk_bytes  # the means stay
            # A fit's own working memory: its factors, products and the randomised SVD of its
            # start, about 16 (cells + genes)(rank + 10) bytes; as many threads as half the rest holds.
            per_fit = 16.0 * (cells.max() + max(len(g) for g in genes)) * (max(ranks) + 10)
            if per_fit > room:
                raise MemoryError(
                    f"{name}: one fit of the largest sample at rank {max(ranks)} needs about {per_fit / 1e9:.2f} GB "
                    f"of working memory, more than the {max(room, 0) / 1e9:.2f} GB left: raise memory_limit_gb, or "
                    "lower n_genes"
                )
            workers = int(max(1, min(_resolve_n_jobs(n_jobs), n_samples * len(ranks), room / 2 // per_fit)))
            room -= workers * per_fit
            groups, current, held = [], [], 0.0
            for s in range(n_samples):
                need = BYTES_PER_NONZERO * bound[s]
                if need + _READ_BYTES_PER_NONZERO * bound[s] > room:
                    raise MemoryError(
                        f"{name}: sample {samples[s]} ({cells[s]:,} cells, up to {bound[s]:,.0f} stored values over "
                        f"{len(genes[s]):,} genes) needs up to {(need + _READ_BYTES_PER_NONZERO * bound[s]) / 1e9:.2f} "
                        f"GB, more than the {room / 1e9:.2f} GB available: raise memory_limit_gb, or lower n_genes"
                    )
                joining = _READ_BYTES_PER_NONZERO * max(bound[current + [s]])
                if current and held + need + joining > room:
                    groups.append(current)
                    current, held = [], 0.0
                current.append(s)
                held += need
            groups.append(current)

            def fit(task):
                """A fit reduced at once to its programmes' top genes and scores (H is k x genes)."""
                s, k = task
                result = nmf(operands[s], k, max_iter=max_iter, tol=tol, random_state=random_state)
                top = np.argsort(-result.H, axis=1, kind="stable")[:, :n_top]
                return task, (top, np.take_along_axis(result.H, top, axis=1), result.converged)

            total = n_samples * len(ranks)
            # One BLAS thread per fit: the fits are the parallelism (their matrices are small).
            with _create_progress_context(total, "NMF", verbose, unit="fit") as bar, \
                    ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(1, user_api="blas"):
                for group in groups:
                    pieces = {s: [] for s in group}
                    selected = np.isin(codes, group)
                    for slc, block in blocks(selected):
                        block_codes = codes[slc]
                        for s in group:
                            mine = np.flatnonzero(block_codes == s)
                            if mine.size == 0:
                                continue
                            sub = block[mine][:, genes[s]].tocoo()
                            values = sub.data - means[s, genes[s]][sub.col]
                            keep = values > 0
                            pieces[s].append(sp.csr_matrix(
                                (values[keep].astype(np.float32), (sub.row[keep], sub.col[keep])),
                                shape=(mine.size, len(genes[s])),
                            ))
                    operands = {s: SparseOperand(sp.vstack(pieces.pop(s), format="csr")) for s in group}
                    fits = {}
                    for task, result in _releasing(pool.map(fit, [(s, k) for s in group for k in ranks])):
                        fits[task] = result
                        bar.update(1)
                    operands.clear()
                    for s in group:  # in sample and rank order, whatever order the threads finished in
                        for k in ranks:
                            top, score, converged = fits.pop((s, k))
                            if not converged:
                                unsettled.append(f"{samples[s]} rank {k}")
                            rows.append(pd.DataFrame({
                                "batch": samples[s], "rank": k,
                                "program": np.repeat([f"{samples[s]}.{k}.{c + 1}" for c in range(k)], n_top),
                                "order": np.tile(np.arange(1, n_top + 1), k), "gene": var_names[genes[s][top.ravel()]],
                                "score": score.ravel(),
                            }))
                    release_freed_memory()
        finally:
            backed.file.close()
    if unsettled:
        _messages.warn(name, (
            f"{len(unsettled)} of {n_samples * len(ranks)} fits reached max_iter={max_iter} before the stopping rule "
            f"({', '.join(unsettled[:5])}{', ...' if len(unsettled) > 5 else ''}): typically ranks above the "
            "sample's structure, whose extra components fit noise and do not recur across ranks; raise max_iter to "
            "settle them"
        ))
    table = pd.concat(rows, ignore_index=True)
    table["batch"] = pd.Categorical(table["batch"], categories=samples)
    _messages.print_done(verbose, name, f"{table['program'].nunique():,} programmes of {n_samples:,} sample(s), "
                                        f"ranks {', '.join(map(str, ranks))}")
    return table


def _estimate_shape_for_nmf_programs(
    path: Path, *, chunk_size: int | None = None, format_mismatch_policy: str = "auto", **_ignored,
) -> dict[str, float]:
    """No file but the temporary CSR copy of a CSC file that
    :func:`nmf_programs` reads through, when ``format_mismatch_policy``
    makes one (``"scratch"``, beside the input)."""
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(*_matrix_shape_and_nbytes(path)[0])  # as nmf_programs sizes it
    copy = scratch_copy_bytes(path, axis=0, policy=format_mismatch_policy, chunk_size=chunk_size)
    return {} if copy is None else {"scratch": copy}


def _overlaps(sets: list[frozenset], others: list[frozenset] | None = None) -> np.ndarray:
    """Shared genes between each set of ``sets`` (rows) and of ``others``
    (columns; ``sets`` themselves when ``None``)."""
    others = sets if others is None else others
    genes = {g: i for i, g in enumerate(sorted(set().union(*sets, *others)))}

    def indicator(group):
        rows = np.repeat(np.arange(len(group)), [len(s) for s in group])
        columns = np.fromiter((genes[g] for s in group for g in s), dtype=np.int64, count=len(rows))
        return sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, columns)), shape=(len(group), len(genes)))

    return (indicator(sets) @ indicator(others).T).toarray()


def meta_programs(
    programs: pd.DataFrame,
    *,
    intra_min: int = 35,
    intra_max: int = 10,
    inter_min: int = 10,
    min_intersect_initial: int = 10,
    min_intersect_cluster: int = 10,
    min_group_size: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Meta-programmes: the programmes recurring across samples, clustered.

    Gavish et al.'s (Nature, 2023) method, following their code
    (``robust_nmf_programs.R``, ``Generate_Meta_Programs.R``; thresholds in
    shared genes, for programmes of 50 genes):

    1. Robust: a programme sharing at least ``intra_min`` genes with another
       programme of its sample (another rank).
    2. Not specific to its sample: its most shared genes with a robust
       programme of another sample are at least ``inter_min``.
    3. Not redundant: per sample, programmes taken by that number, highest
       first, each kept unless it shares more than ``intra_max`` genes with
       one kept before it.
    4. Clusters, one at a time: the founder is the programme sharing at
       least ``min_intersect_initial`` genes with the most others (more than
       ``min_group_size``); the meta-programme's genes are first the
       founder's; the programme sharing most genes with them (at least
       ``min_intersect_cluster``) joins, and the genes become the ``n``
       (programme size) found in most of the cluster's programmes, ties at
       the ``n``-th broken by the gene's highest score among them; repeat
       until none joins; then the next founder among the programmes left.

    Ties elsewhere are broken by the programmes' order in ``programs`` (the
    published code orders founders by a dendrogram), and a gene's score is
    taken from the programmes listing it (the published code also reads it
    from programmes where it is outside the top genes).

    Parameters
    ----------
    programs
        :func:`nmf_programs`' table (``batch``, ``program``, ``gene``,
        ``score``), every programme with the same number of genes.
    intra_min, intra_max, inter_min
        Steps 1-3 (Gavish et al.: 35, 10, 10).
    min_intersect_initial, min_intersect_cluster, min_group_size
        Step 4 (Gavish et al.: 10, 10, 5).

    Returns
    -------
    genes, members : pd.DataFrame
        ``genes``: a row per meta-programme and gene (``meta_program``,
        ``"MP1"``, ...; ``order``; ``gene``). ``members``: a row per programme
        kept by steps 1-3 (``batch``, ``program``, ``meta_program``, missing
        for one left out of every cluster). Score cells on a meta-programme's
        genes with :func:`crispyx.tl.score_genes`.
    """
    name = "tl.meta_programs"
    missing = {"batch", "program", "gene", "score"} - set(programs.columns)
    if missing:
        raise KeyError(f"{name}: programs has no column {sorted(missing)} (pass tl.nmf_programs' table)")
    order = pd.unique(programs["program"])
    by_program = programs.groupby("program", sort=False, observed=True)
    sizes = by_program.size()
    if sizes.nunique() != 1:
        raise ValueError(f"{name}: every programme needs the same number of genes ({sizes.min()}-{sizes.max()} here)")
    size = int(sizes.iloc[0])
    gene_sets = {p: frozenset(g) for p, g in by_program["gene"]}
    batch_of = by_program["batch"].first().astype(str)
    scores = {(p, g): s for p, g, s in programs[["program", "gene", "score"]].itertuples(index=False)}

    # 1. Robust within the sample: second-highest overlap (the highest is itself) of at least intra_min.
    robust = []
    for _, members in pd.Series(order).groupby(batch_of[order].to_numpy(), sort=False):
        members = list(members)
        overlap = _overlaps([gene_sets[p] for p in members])
        second = np.sort(overlap, axis=0)[-2] if len(members) > 1 else np.zeros(len(members))
        robust += [p for p, value in zip(members, second) if value >= intra_min]

    # 2-3. Shared with another sample, and not redundant within the sample.
    kept = []
    if robust:
        overlap = pd.DataFrame(_overlaps([gene_sets[p] for p in robust]), index=robust, columns=robust)
        robust_batch = batch_of[robust].to_numpy()
        for sample in pd.unique(robust_batch):
            own, other = robust_batch == sample, robust_batch != sample
            best = overlap.loc[other, own].max(axis=0) if other.any() else pd.Series(0, index=overlap.columns[own])
            best = best.sort_values(ascending=False, kind="stable")
            best = best[best >= inter_min]
            chosen = []
            for p in best.index:
                if not chosen or overlap.loc[chosen, p].max() <= intra_max:
                    chosen.append(p)
            kept += chosen
    kept = [p for p in order if p in set(kept)]  # in the table's order

    # 4. Clusters.
    clusters, mp_genes = [], []
    pool = list(kept)
    if pool:
        overlap = pd.DataFrame(_overlaps([gene_sets[p] for p in pool]), index=pool, columns=pool)
        while pool:
            neighbours = (overlap.loc[pool, pool] >= min_intersect_initial).sum(axis=0) - 1
            neighbours = neighbours.sort_values(ascending=False, kind="stable")
            if neighbours.iloc[0] <= min_group_size:
                break
            founder = neighbours.index[0]
            founder_genes = programs.loc[programs["program"] == founder]
            cluster, current = [founder], list(founder_genes.sort_values("score", ascending=False, kind="stable")["gene"])
            history = list(current)
            pool.remove(founder)
            while pool:
                shared = pd.Series([len(gene_sets[p].intersection(current)) for p in pool], index=pool)
                shared = shared.sort_values(ascending=False, kind="stable")
                if shared.iloc[0] < min_intersect_cluster:
                    break
                joining = shared.index[0]
                cluster.append(joining)
                history += list(gene_sets[joining])
                counts = pd.Series(Counter(history)).sort_index().sort_values(ascending=False, kind="stable")
                at_border = counts.iloc[size - 1]
                border = counts.index[counts == at_border]
                if len(border) > 1:
                    best = {g: max(scores[(p, g)] for p in cluster if (p, g) in scores) for g in border}
                    ranked = sorted(border, key=lambda g: -best[g])
                    current = (list(counts.index[counts > at_border]) + ranked)[:size]
                else:
                    current = list(counts.index[:size])
                pool.remove(joining)
            clusters.append(cluster)
            mp_genes.append(current)

    genes = pd.DataFrame([
        {"meta_program": f"MP{i + 1}", "order": j + 1, "gene": g}
        for i, mp in enumerate(mp_genes) for j, g in enumerate(mp)
    ], columns=["meta_program", "order", "gene"])
    membership = {p: f"MP{i + 1}" for i, cluster in enumerate(clusters) for p in cluster}
    members = pd.DataFrame({"batch": batch_of[kept].to_numpy(), "program": kept,
                            "meta_program": [membership.get(p) for p in kept]})
    return genes, members
