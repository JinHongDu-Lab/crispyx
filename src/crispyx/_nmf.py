"""Non-negative matrix factorisation of a sparse matrix, X ~ W H.

Frobenius loss, solved by hierarchical alternating least squares (HALS,
the coordinate descent of scikit-learn's ``solver="cd"``, which reaches the
same solution from the same start) from an NNDSVDa start (Boutsidis &
Gallopoulos, 2008; zeros filled with the mean of X). X is never densified:
it is held once, by rows (float32 values, int32 indices: 8 bytes per stored
value), and an iteration costs two sparse products, X Hᵀ and Xᵀ W (the
second by scattering rows, as fast as from a column-ordered copy), of
O(nnz · k) each, plus O((n + g) k²) for the updates. A fit's iterations
run in one numba kernel without the GIL, so fits run in parallel threads
with no Python between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp





import numba as nb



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
