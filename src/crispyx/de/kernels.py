"""Numerics of the DE models: the numba kernels of the NB fits, apeGLM's shrinkage, Wilcoxon rank sums
and structured GLM, and the IRLS pieces every GLM fitter shares (the weighted Gram matrix, deviance,
weights, the working response, the arrowhead Schur solve)."""

from __future__ import annotations

import ctypes
import math
from typing import Literal

import numba as nb
import numpy as np
from numba.extending import get_cython_function_address

__all__ = [
    "EPS",
    "ETA_MIN",
    "ETA_MAX",
    "Deviance",
    "OneHotGroups",
    "eta_floor",
    "gram_batched",
    "irls_weights",
    "PIVOT_FLOOR",
    "precondition_columns",
    "schur_complement",
    "schur_solve",
    "schur_variances",
    "solve_spd_2x2",
    "working_response",
]

#: Division guard.  Not a modelling floor -- see the module docstring.
EPS = 1e-10

#: Linear-predictor clip.  ``exp(20)`` is far above any count a UMI matrix can
#: hold and ``exp(-30)`` is far below one count per cell, so the clip only fires
#: on genes that are diverging.  The upper bound is the one the fitters have
#: always used; the lower bound replaces ``log(min_mu)``, which is ``-inf`` for
#: an unfloored fit.
ETA_MIN = -30.0
ETA_MAX = 20.0

Family = Literal["nb", "poisson"]


def eta_floor(min_mu: float | None) -> float:
    """Lower clip for the linear predictor implied by a fitted-mean floor.

    Clipping ``eta`` at ``log(min_mu)`` rather than flooring ``mu`` afterwards
    keeps ``eta == log(mu)``, which the working response relies on.  When
    ``min_mu`` is zero -- an unfloored fit -- ``log(min_mu)`` is ``-inf``, so
    the generic :data:`ETA_MIN` is used instead.
    """
    if not min_mu or min_mu <= 0.0:
        return ETA_MIN
    return max(ETA_MIN, float(np.log(min_mu)))


def precondition_columns(design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale design columns to unit root-mean-square.

    ``X' W X`` is formed from the design as given, so columns on very different
    scales (an intercept of ones beside a covariate with standard deviation
    0.01) make it ill-conditioned and inflate the coefficients the solve
    returns.  Fitting in the scaled space and dividing the result by the scale
    recovers the original-space coefficients exactly.

    An intercept column of ones has root-mean-square 1 and is left untouched.

    Returns
    -------
    scaled
        The design with each column divided by its scale.
    scale
        Per-column scale, shape ``(n_features,)``.  Columns that are all zero
        (or otherwise degenerate) get a scale of 1.
    """
    design = np.asarray(design, dtype=np.float64)
    scale = np.sqrt(np.mean(design * design, axis=0))
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return design / scale, scale


def gram_batched(
    design: np.ndarray,
    weights: np.ndarray,
    *,
    ridge: float | np.ndarray = 0.0,
    target_mb: float = 64.0,
) -> np.ndarray:
    """Per-gene weighted Gram matrices ``X' W_g X``.

    Parameters
    ----------
    design
        Design matrix, shape ``(n_samples, n_features)``.
    weights
        Per-cell, per-gene IRLS weights, shape ``(n_samples, n_genes)``.
    ridge
        Added to the diagonal of every gene's matrix.  A scalar penalises
        every column equally; an array of length ``n_features`` gives a
        per-column penalty, which is what a preconditioned design needs to
        penalise the caller's parameterisation rather than the scaled one.
    target_mb
        Memory budget for the cell-chunked outer-product buffer.  The buffer is
        ``(chunk, n_features**2)``, so the budget bounds peak memory
        independently of ``n_samples``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_genes, n_features, n_features)``.

    Notes
    -----
    The outer products ``X[k] X[k]'`` are flattened to a ``(n_samples,
    n_features**2)`` matrix so the sum over cells is a single BLAS ``gemm``
    against the weights.  The obvious ``numpy.einsum('ki,kg,kj->gij', X, W, X)``
    is a three-operand contraction that numpy stops routing through BLAS once
    the intermediate exceeds its optimisation budget, at which point it falls
    back to a nested loop -- orders of magnitude slower here once
    ``n_features`` passes ~40, for the same values.  Chunking over cells keeps
    the ``gemm`` form's peak memory bounded without giving up the BLAS call.
    """
    design = np.asarray(design, dtype=np.float64)
    n_samples, n_features = design.shape
    n_genes = weights.shape[1]

    bytes_per_row = 8 * n_features * n_features
    chunk = max(1, int(target_mb * 1e6 // max(bytes_per_row, 1)))

    out = np.zeros((n_genes, n_features * n_features), dtype=np.float64)
    for start in range(0, n_samples, chunk):
        stop = min(start + chunk, n_samples)
        block = design[start:stop]
        outer = (block[:, :, None] * block[:, None, :]).reshape(stop - start, -1)
        out += weights[start:stop].T @ outer

    out = out.reshape(n_genes, n_features, n_features)
    if np.any(ridge):
        idx = np.arange(n_features)
        out[:, idx, idx] += ridge
    return out


#: Pivot floor of the 2x2 factorisation: a singular system gives large but
#: finite values rather than inf or nan.
PIVOT_FLOOR = 1e-12


def solve_spd_2x2(a, b, c, r0, r1):
    """Solve ``[[a, b], [b, c]] x = [r0, r1]`` elementwise -- one system per
    gene when the arguments are arrays -- through its ``LDL'``
    factorisation, whose pivots ``a`` and ``c - b**2 / a`` are floored at
    :data:`PIVOT_FLOOR`. Returns ``(x0, x1)``.

    Only arithmetic and ufuncs, so a Numba kernel can compile it too.
    """
    d0 = np.maximum(a, PIVOT_FLOOR)
    lower = b / d0
    d1 = np.maximum(c - lower * b, PIVOT_FLOOR)
    x1 = (r1 - lower * r0) / d1
    return (r0 - b * x1) / d0, x1


def irls_weights(mu: np.ndarray, alpha: np.ndarray | float | None) -> np.ndarray:
    """Log-link IRLS weights ``mu**2 / V(mu)``.

    For the negative binomial ``V = mu + alpha mu**2`` this is
    ``mu / (1 + alpha mu)``; ``alpha=0`` (or ``None``) gives the Poisson weight
    ``mu``.  The weights are those of the ``mu`` given, which is the caller's
    to floor: the NB-GLM fits, and the covariance they report, pass the
    fitted mean held at ``min_mu``, as DESeq2 does (see
    ``NBGLMBatchFitter._wald_weights``).
    """
    if alpha is None:
        return mu
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    if alpha_arr.ndim == 1:
        alpha_arr = alpha_arr[None, :]
    if np.all(alpha_arr == 0.0):
        return mu
    return mu / (1.0 + alpha_arr * mu)


def working_response(
    eta: np.ndarray,
    counts: np.ndarray,
    mu: np.ndarray,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Log-link working response ``eta - offset + (y - mu) / mu``."""
    z = (counts - mu) / np.maximum(mu, EPS)
    z += eta
    if offset is not None:
        z -= offset if offset.ndim == 2 else offset[:, None]
    return z


class Deviance:
    """Per-gene deviance with the data-only terms precomputed.

    With ``eta = log mu`` the unit deviances are

    * Poisson: ``2 (y log y - y eta - y + mu)``
    * negative binomial, size ``r = 1 / alpha``:
      ``2 (y log y - y eta + (y + r) log((mu + r) / (y + r)))``

    ``sum(y log y)`` does not involve ``mu`` and is taken once at
    construction, so each subsequent evaluation costs one logarithm over the
    matrix rather than three.

    The NB term is evaluated as ``(y + r) log1p((mu - y) / (y + r))`` rather
    than as the difference of ``(y + r) log(y + r)`` and ``(y + r) log(mu +
    r)``.  Those two are each of order ``r n log r`` -- at the ``alpha`` clip
    floor ``r`` is ``1e8`` -- while the deviance they differ by is of order
    the sample size, so subtracting them loses the answer to cancellation: at
    ``n = 1e5`` the error swamps the ``1e-6`` relative-deviance convergence
    test, and a near-Poisson gene can never converge.

    Parameters
    ----------
    counts
        Count matrix, shape ``(n_samples, n_genes)``.
    family
        ``"poisson"`` or ``"nb"``.
    alpha
        NB dispersion per gene, shape ``(n_genes,)``.  Required for ``"nb"``.
    """

    __slots__ = ("family", "counts", "size", "const")

    def __init__(
        self,
        counts: np.ndarray,
        family: Family,
        alpha: np.ndarray | None = None,
        *,
        _const: np.ndarray | None = None,
        _size: np.ndarray | None = None,
    ) -> None:
        if family not in ("nb", "poisson"):
            raise ValueError(f"family must be 'nb' or 'poisson', got {family!r}")
        self.family = family
        self.counts = counts
        if family == "nb":
            if _size is not None:
                self.size = _size
            else:
                if alpha is None:
                    raise ValueError("family='nb' requires alpha")
                alpha_arr = np.asarray(alpha, dtype=np.float64).ravel()
                self.size = (1.0 / np.clip(alpha_arr, EPS, 1e10))[None, :]
        else:
            self.size = None

        if _const is not None:
            self.const = _const
            return

        with np.errstate(divide="ignore", invalid="ignore"):
            ylogy = np.where(counts > 0, counts * np.log(np.where(counts > 0, counts, 1.0)), 0.0)
        if family == "poisson":
            self.const = (ylogy - counts).sum(axis=0)
        else:
            self.const = ylogy.sum(axis=0)

    def subset(self, idx: np.ndarray, counts: np.ndarray | None = None) -> "Deviance":
        """This deviance restricted to genes ``idx``, without recomputing.

        ``counts`` may be passed when the caller already holds
        ``self.counts[:, idx]``, to avoid making that copy twice.
        """
        return Deviance(
            self.counts[:, idx] if counts is None else counts,
            self.family,
            _const=self.const[idx],
            _size=None if self.size is None else self.size[:, idx],
        )

    def total(self, eta: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Deviance per gene, shape ``(n_genes,)``."""
        cross = (self.counts * eta).sum(axis=0)
        if self.family == "poisson":
            return 2.0 * (self.const - cross + mu.sum(axis=0))
        yr = self.counts + self.size
        return 2.0 * (self.const - cross + (yr * np.log1p((mu - self.counts) / yr)).sum(axis=0))

    def residuals(self, eta: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Signed deviance residuals, shape ``(n_samples, n_genes)``."""
        counts = self.counts
        with np.errstate(divide="ignore", invalid="ignore"):
            ylogy = np.where(counts > 0, counts * np.log(np.where(counts > 0, counts, 1.0)), 0.0)
            if self.family == "poisson":
                unit = 2.0 * (ylogy - counts * eta - (counts - mu))
            else:
                yr = counts + self.size
                unit = 2.0 * (
                    ylogy - counts * eta + yr * np.log1p((mu - counts) / yr)
                )
        return np.sign(counts - mu) * np.sqrt(np.maximum(unit, 0.0))


class OneHotGroups:
    """A block of disjoint one-hot design columns, held as per-cell labels.

    When a design is ``[X | G]`` and the columns of ``G`` are one-hot with
    disjoint supports, no cell belongs to two groups, so ``G' W G`` is
    *diagonal* and the per-gene Hessian is an arrowhead matrix::

            d_X            a
        +---------+-------------------+
        |  X'WX   |      X'WG         | d_X
        +---------+-------------------+
        |  G'WX   |   D  (diagonal)   | a
        +---------+-------------------+

    That structure is what :func:`schur_solve` exploits.  This class holds the
    group layout and forms the three blocks, keeping every aggregation on a
    BLAS or sparse path.

    Cells belonging to no group (the reference level of a categorical
    covariate, or unperturbed controls) carry a label of ``-1`` and simply do
    not appear in any group sum.
    """

    __slots__ = ("n_groups", "n_samples", "labels", "_order", "_starts", "_ends", "_matrix")

    def __init__(self, groups):
        import scipy.sparse as sp

        if sp.issparse(groups):
            matrix = groups.tocsc()
            n, a = matrix.shape
            # Stored zeros are not membership, so they are dropped before the
            # supports are compared -- without this an explicit zero would put
            # a cell in a group it does not belong to.
            stored = matrix.data != 0
            rows = matrix.indices[stored]
            cols = np.repeat(np.arange(a), np.diff(matrix.indptr))[stored]
            if np.any(np.bincount(rows, minlength=n) > 1):
                raise ValueError("group columns must have disjoint supports")
            labels = np.full(n, -1, dtype=np.int64)
            labels[rows] = cols
        else:
            dense = np.asarray(groups)
            if dense.ndim != 2:
                raise ValueError("groups must be a 2D array or sparse matrix")
            n, a = dense.shape
            nonzero = dense != 0
            if np.any(nonzero.sum(axis=1) > 1):
                raise ValueError("group columns must have disjoint supports")
            labels = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), -1).astype(np.int64)

        self.n_groups = int(a)
        self.n_samples = int(n)
        self.labels = labels
        # Cells sorted by group, so each group's cells are a contiguous slice
        # and its aggregation is one BLAS call on a contiguous block.
        self._order = np.argsort(labels, kind="stable")
        sorted_labels = labels[self._order]
        self._starts = np.searchsorted(sorted_labels, np.arange(a), side="left")
        self._ends = np.searchsorted(sorted_labels, np.arange(a), side="right")
        self._matrix = None

    @property
    def matrix(self):
        """The groups as a sparse ``(n_samples, n_groups)`` CSR matrix."""
        if self._matrix is None:
            import scipy.sparse as sp

            rows = np.flatnonzero(self.labels >= 0)
            self._matrix = sp.csr_matrix(
                (np.ones(rows.size), (rows, self.labels[rows])),
                shape=(self.n_samples, self.n_groups),
            )
        return self._matrix

    def sort(self, array: np.ndarray) -> np.ndarray:
        """Reorder an ``(n_samples, ...)`` array into group-contiguous order."""
        return np.ascontiguousarray(array[self._order])

    def sums(self, values: np.ndarray) -> np.ndarray:
        """``G' M`` -- per-group sums of an ``(n_samples, n_genes)`` array.

        Returns shape ``(n_groups, n_genes)``.  This is the diagonal of
        ``G' W G`` when ``values`` are the IRLS weights.
        """
        return self.sums_sorted(self.sort(values))

    def sums_sorted(self, values_sorted: np.ndarray) -> np.ndarray:
        """:meth:`sums` of values already in :meth:`sort` order: a NumPy sum
        per group's contiguous slice, which releases the GIL (a sparse
        product does not, and serialised the IRLS's threads)."""
        out = np.zeros((self.n_groups, values_sorted.shape[1]), dtype=np.float64)
        for k in range(self.n_groups):
            start, stop = self._starts[k], self._ends[k]
            if stop > start:
                values_sorted[start:stop].sum(axis=0, out=out[k])
        return out

    def cross(self, design_sorted: np.ndarray, weights_sorted: np.ndarray) -> np.ndarray:
        """``X' W G`` per gene, shape ``(n_groups, n_features, n_genes)``.

        Both inputs must already be in :meth:`sort` order.  Each group is one
        ``(n_features, n_k) @ (n_k, n_genes)`` matrix product, so the weight
        matrix is read once in total.  Forming this as ``d_X`` separate sparse
        products instead re-reads the weights ``d_X`` times, which is where
        the memory traffic (and the runtime) of this step goes.
        """
        n_features = design_sorted.shape[1]
        n_genes = weights_sorted.shape[1]
        out = np.empty((self.n_groups, n_features, n_genes), dtype=np.float64)
        for k in range(self.n_groups):
            start, stop = self._starts[k], self._ends[k]
            if stop > start:
                out[k] = design_sorted[start:stop].T @ weights_sorted[start:stop]
            else:
                out[k] = 0.0
        return out

    def expand(self, per_group: np.ndarray) -> np.ndarray:
        """Scatter ``(n_genes, n_groups)`` values back to ``(n_samples, n_genes)``.

        One ``take`` from the values with a zero row appended, which a cell
        in no group (label ``-1``) picks."""
        padded = np.zeros((self.n_groups + 1, per_group.shape[0]), dtype=np.float64)
        padded[:-1] = per_group.T
        return padded.take(self.labels, axis=0)


def _arrowhead_blocks(
    cross: np.ndarray, diagonal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``B`` and ``B D^-1`` in the ``(n_genes, n_features, n_groups)`` layout
    that the batched matrix products below want."""
    blocks = np.ascontiguousarray(cross.transpose(2, 1, 0))
    return blocks, blocks * (1.0 / diagonal).T[:, None, :]


def schur_complement(
    gram: np.ndarray, cross: np.ndarray, diagonal: np.ndarray
) -> np.ndarray:
    """``S = C - B D^-1 B'`` per gene, shape ``(n_genes, n_features, n_features)``.

    Computed as a batched ``gemm`` on a ``(n_genes, n_features, n_groups)``
    layout.  The obvious ``numpy.einsum('kip,kjp,kp->pij', B, B, 1/D)``
    produces bit-identical values several times slower, because it does not
    reach BLAS.
    """
    blocks, scaled = _arrowhead_blocks(cross, diagonal)
    return gram - np.matmul(scaled, blocks.transpose(0, 2, 1))


def schur_solve(
    gram: np.ndarray,
    cross: np.ndarray,
    diagonal: np.ndarray,
    rhs_features: np.ndarray,
    rhs_groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the arrowhead Newton system by the Schur complement of ``D``.

    With ``H = [[C, B], [B', D]]`` and ``D`` diagonal, the solution of
    ``H [bx; ba] = [rx; ra]`` is::

        S  = C - B D^-1 B'
        bx = S^-1 (rx - B D^-1 ra)
        ba = D^-1 (ra - B' bx)

    which replaces a ``(d_X + a)`` dense factorisation per gene with a
    ``d_X`` one plus a division, and is exact to rounding -- the tests check
    it against a per-gene dense solve.

    Parameters
    ----------
    gram
        ``X' W X`` per gene, shape ``(n_genes, n_features, n_features)``.
    cross
        ``X' W G`` per gene, shape ``(n_groups, n_features, n_genes)``.
    diagonal
        ``diag(G' W G)`` per gene, shape ``(n_groups, n_genes)``.
    rhs_features, rhs_groups
        ``X' W z`` shape ``(n_genes, n_features)`` and ``G' W z`` shape
        ``(n_groups, n_genes)``.

    Returns
    -------
    beta_features, beta_groups, schur
        Shapes ``(n_genes, n_features)``, ``(n_genes, n_groups)`` and the
        Schur complement ``(n_genes, n_features, n_features)``, the last so
        that standard errors can reuse the factorisation.
    """
    inverse_diagonal = 1.0 / diagonal                        # (a, p)
    blocks, scaled = _arrowhead_blocks(cross, diagonal)
    # Inlined rather than calling schur_complement, which would re-form both
    # (n_genes, d_X, a) arrays a second time.
    schur = gram - np.matmul(scaled, blocks.transpose(0, 2, 1))
    rhs = rhs_features - np.matmul(scaled, rhs_groups.T[:, :, None])[:, :, 0]
    beta_features = np.linalg.solve(schur, rhs[:, :, None])[:, :, 0]
    beta_groups = (
        rhs_groups.T - np.matmul(blocks.transpose(0, 2, 1), beta_features[:, :, None])[:, :, 0]
    ) * inverse_diagonal.T
    return beta_features, beta_groups, schur


def schur_variances(
    schur: np.ndarray, cross: np.ndarray, diagonal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal of the inverse arrowhead Hessian, for standard errors.

    For ``H = [[C, B], [B', D]]`` with Schur complement ``S``::

        (H^-1)_XX = S^-1
        (H^-1)_GG = D^-1 + D^-1 B' S^-1 B D^-1

    so one solve of each ``S`` against ``[I | B]`` gives the covariate
    variances and the quadratic forms ``B_k' S^-1 B_k`` the group variances
    need.
    """
    inverse_diagonal = 1.0 / diagonal                        # (a, p)
    n_genes, dx = schur.shape[:2]
    blocks = np.ascontiguousarray(cross.transpose(2, 1, 0))  # (p, dx, a)
    # One factorisation of each S, solved for [I | B] together.
    rhs = np.concatenate([np.broadcast_to(np.eye(dx), (n_genes, dx, dx)), blocks], axis=2)
    solved = np.linalg.solve(schur, rhs)
    feature_variance = np.diagonal(solved[:, :, :dx], axis1=1, axis2=2)
    quadratic = (blocks * solved[:, :, dx:]).sum(axis=1)     # (p, a)
    group_variance = inverse_diagonal.T + quadratic * inverse_diagonal.T**2
    return feature_variance, group_variance

_solve_spd_2x2 = nb.njit(cache=True)(solve_spd_2x2)

# =============================================================================
# Numba-accelerated gammaln using scipy's cython implementation
# =============================================================================

_dble = ctypes.c_double
_addr = get_cython_function_address("scipy.special.cython_special", "gammaln")
_functype = ctypes.CFUNCTYPE(_dble, _dble)
_gammaln_float64 = _functype(_addr)


@nb.vectorize([nb.float64(nb.float64)], nopython=True)
def gammaln_nb(x):
    """Numba-accelerated gammaln using scipy's cython implementation."""
    return _gammaln_float64(x)


# =============================================================================
# Grid search kernels for dispersion estimation
# =============================================================================

@nb.njit(parallel=True)
def _nb_loglik_grid_numba(
    Y: np.ndarray,
    mu: np.ndarray,
    alpha_grid: np.ndarray,
    gammaln_Y_plus_1: np.ndarray,
) -> np.ndarray:
    """Compute NB log-likelihood for all alpha values in grid (parallelized).
    
    Parameters
    ----------
    Y : (n_samples, n_genes)
    mu : (n_samples, n_genes)
    alpha_grid : (n_alpha,)
    gammaln_Y_plus_1 : (n_samples, n_genes) precomputed
    
    Returns
    -------
    ll_grid : (n_alpha, n_genes) log-likelihood for each alpha and gene
    """
    n_samples, n_genes = Y.shape
    n_alpha = alpha_grid.shape[0]
    ll_grid = np.zeros((n_alpha, n_genes), dtype=np.float64)
    
    for a_idx in nb.prange(n_alpha):
        alpha = alpha_grid[a_idx]
        r = 1.0 / alpha
        log_r = np.log(r)
        gammaln_r = math.lgamma(r)
        
        for g in range(n_genes):
            ll = 0.0
            for i in range(n_samples):
                y_ig = Y[i, g]
                mu_ig = mu[i, g]
                ll += (
                    math.lgamma(y_ig + r)
                    - gammaln_r
                    - gammaln_Y_plus_1[i, g]
                    + r * (log_r - np.log(r + mu_ig + 1e-12))
                    + y_ig * np.log(mu_ig / (r + mu_ig + 1e-12) + 1e-12)
                )
            ll_grid[a_idx, g] = ll
    
    return ll_grid


# =============================================================================
# Dispersion estimation kernels
# =============================================================================


@nb.njit(cache=True)
def _neg_half_log_det_numba(xtwx: np.ndarray) -> float:
    """``-0.5 * log det(xtwx)`` from a Cholesky factorisation in place.

    Zero for an empty matrix (no Cox-Reid adjustment); NaN for one that is
    not positive definite.
    """
    log_det = 0.0
    for j in range(xtwx.shape[0]):
        d = xtwx[j, j]
        for k in range(j):
            d -= xtwx[j, k] * xtwx[j, k]
        if d <= 0.0:
            return np.nan
        ljj = math.sqrt(d)
        xtwx[j, j] = ljj
        log_det += math.log(ljj)
        for i in range(j + 1, xtwx.shape[0]):
            v = xtwx[i, j]
            for k in range(j):
                v -= xtwx[i, k] * xtwx[j, k]
            xtwx[i, j] = v / ljj
    return -log_det  # -0.5 * (2 * sum(log diag(L)))


#: Counts below this are tallied per gene for the NB likelihood's lgamma
#: terms (_nb_posterior_with_cache_numba); _lgamma_ratio_term sums them exactly.
_SMALL_COUNTS = 32


@nb.njit(cache=True)
def _brent_minimize_numba(
    Y_g: np.ndarray,
    mu_g: np.ndarray,
    log_trend_g: float,
    prior_var: float,
    gammaln_y_plus_1_sum: float,
    small_counts: np.ndarray,
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_data: np.ndarray,
    xtwx: np.ndarray,
    x_group: np.ndarray,
    gdiag: np.ndarray,
    gcross: np.ndarray,
    a: float,
    b: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> float:
    """Brent's method for minimizing -posterior in [a, b].
    
    This is a Numba-compatible implementation of scipy's minimize_scalar (bounded).
    Returns the log_alpha that maximizes the posterior.
    """
    # Golden ratio
    golden = 0.3819660112501051  # (3 - sqrt(5)) / 2
    
    # Initial setup
    x = w = v = a + golden * (b - a)
    fx = fw = fv = -_nb_posterior_with_cache_numba(
        Y_g, mu_g, x, log_trend_g, prior_var, gammaln_y_plus_1_sum, small_counts, x_indptr, x_indices, x_data,
        xtwx, x_group, gdiag, gcross,
    )
    
    d = 0.0  # Distance to next point
    e = 0.0  # Distance moved on the step before last
    
    for _ in range(max_iter):
        midpoint = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-10
        tol2 = 2.0 * tol1
        
        # Check for convergence
        if abs(x - midpoint) <= (tol2 - 0.5 * (b - a)):
            return x
        
        # Try parabolic interpolation
        if abs(e) > tol1:
            # Fit parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            
            if q > 0:
                p = -p
            else:
                q = -q
            
            r = e
            e = d
            
            # Check if parabolic step is acceptable
            if abs(p) < abs(0.5 * q * r) and p > q * (a - x) and p < q * (b - x):
                # Take parabolic step
                d = p / q
                u = x + d
                
                # f must not be evaluated too close to a or b
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if x < midpoint else -tol1
            else:
                # Take golden section step
                e = (b if x < midpoint else a) - x
                d = golden * e
        else:
            # Take golden section step
            e = (b if x < midpoint else a) - x
            d = golden * e
        
        # f must not be evaluated too close to x
        if abs(d) >= tol1:
            u = x + d
        else:
            u = x + (tol1 if d > 0 else -tol1)
        
        fu = -_nb_posterior_with_cache_numba(
            Y_g, mu_g, u, log_trend_g, prior_var, gammaln_y_plus_1_sum, small_counts, x_indptr, x_indices, x_data,
            xtwx, x_group, gdiag, gcross,
        )
        
        # Update a, b, v, w, x
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            
            v = w
            fv = fw
            w = x
            fw = fx
            x = u
            fx = fu
        else:
            if u < x:
                a = u
            else:
                b = u
            
            if fu <= fw or w == x:
                v = w
                fv = fw
                w = u
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    
    return x


@nb.njit(cache=True)
def _nb_posterior_with_cache_numba(
    Y_g: np.ndarray,
    mu_g: np.ndarray,
    log_alpha: float,
    log_trend_g: float,
    prior_var: float,
    gammaln_y_plus_1_sum: float,
    small_counts: np.ndarray,
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_data: np.ndarray,
    xtwx: np.ndarray,
    x_group: np.ndarray,
    gdiag: np.ndarray,
    gcross: np.ndarray,
) -> float:
    """Cox-Reid adjusted NB log-likelihood plus log-prior for one gene.

    Uses the precomputed ``gammaln(Y+1)`` sum. The design is ``[F | G]``:
    ``F`` in CSR form (``x_indptr``, ``x_indices``, ``x_data``), and ``G``
    one-hot, cell ``i`` in column ``x_group[i]`` (-1 for none). With ``W =
    mu / (1 + alpha mu)``, ``FᵀWF`` is accumulated into the work buffer
    ``xtwx`` (``(0, 0)`` for no adjustment), the diagonal ``GᵀWG`` into
    ``gdiag`` and ``GᵀWF`` into ``gcross``, in the same pass over the cells
    as the likelihood; then ``log det(XᵀWX) = sum log gdiag + log det(FᵀWF -
    GᵀWFᵀ diag(gdiag)⁻¹ GᵀWF)``, the Schur complement of the one-hot block,
    so hundreds of stratum columns cost ``n_groups x n_F**2`` rather than a
    factorisation of the whole ``XᵀWX``. The adjustment is zero when
    ``XᵀWX`` is not positive definite. ``small_counts[k]``
    is the number of cells with count ``k`` (below its length): their
    ``lgamma(y + r) - lgamma(r)`` terms depend on the count only, so each
    value's is formed once, by recurrence, rather than once per cell.
    """
    n_cells = Y_g.shape[0]
    alpha = math.exp(log_alpha)
    r = 1.0 / alpha
    log_r = math.log(r)
    cox_reid = xtwx.shape[0] > 0
    xtwx[:, :] = 0.0
    n_groups = gdiag.shape[0]
    if n_groups:
        gdiag[:] = 0.0
        gcross[:, :] = 0.0

    # lgamma(y + r) - lgamma(r) - y log r, without libm's lgamma (see
    # _lgamma_ratio_term): sum(log1p(i / r), i < y) for the small counts.
    ll = 0.0
    term = 0.0
    for k in range(1, small_counts.shape[0]):
        term += math.log1p((k - 1) / r)
        ll += small_counts[k] * term
    n_small = small_counts.shape[0]
    for i in range(n_cells):
        y = Y_g[i]
        mu_i = mu_g[i]
        r_plus_mu = r + mu_i + 1e-12
        ll += (
            (_lgamma_ratio_term(y, r) if y >= n_small else 0.0) + y * log_r
            + r * (log_r - math.log(r_plus_mu))
            + y * math.log(mu_i / r_plus_mu + 1e-12)
        )
        if cox_reid:
            w = mu_i / (1.0 + alpha * mu_i)
            for a in range(x_indptr[i], x_indptr[i + 1]):
                wa = w * x_data[a]
                ja = x_indices[a]
                for b in range(x_indptr[i], x_indptr[i + 1]):
                    xtwx[ja, x_indices[b]] += wa * x_data[b]
            if n_groups and x_group[i] >= 0:
                j = x_group[i]
                gdiag[j] += w
                for a in range(x_indptr[i], x_indptr[i + 1]):
                    gcross[j, x_indices[a]] += w * x_data[a]
    ll -= gammaln_y_plus_1_sum

    log_prior = -0.5 * (log_alpha - log_trend_g) ** 2 / prior_var
    if not cox_reid:
        return ll + log_prior
    adjustment = 0.0
    for j in range(n_groups):
        dj = gdiag[j]
        if dj <= 0.0:
            return ll + log_prior  # XᵀWX is not positive definite
        adjustment -= 0.5 * math.log(dj)
        for a in range(xtwx.shape[0]):
            ca = gcross[j, a] / dj
            if ca != 0.0:
                for b in range(xtwx.shape[0]):
                    xtwx[a, b] -= ca * gcross[j, b]
    schur = _neg_half_log_det_numba(xtwx)
    if math.isnan(schur):
        return ll + log_prior
    return ll + log_prior + adjustment + schur


@nb.njit(parallel=True, cache=True)
def _nb_map_grid_search_with_refinement_numba(
    Y: np.ndarray,
    mu: np.ndarray,
    log_trend: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_grid: int,
    prior_var: float,
    x_indptr: np.ndarray,
    x_indices: np.ndarray,
    x_data: np.ndarray,
    n_features: int,
    x_group: np.ndarray,
    n_groups: int,
    tol: float = 1e-5,
    max_refine_iter: int = 50,
) -> np.ndarray:
    """Each gene's maximum of the Cox-Reid adjusted NB log-likelihood plus the
    log-normal prior, over log dispersion in ``[lo, hi]``: a grid of
    ``n_grid`` points, then Brent's method between the best point's
    neighbours (not at a bound).

    Parameters
    ----------
    Y : (n_cells, n_genes)
        Count matrix.
    mu : (n_cells, n_genes)
        Fitted mean matrix.
    log_trend : (n_genes,)
        Log of the prior's mean (the dispersion trend).
    lo, hi : (n_genes,)
        Each gene's search range on log dispersion.
    n_grid : int
        Grid points over each range.
    prior_var : float
        Variance of the log-normal prior (``inf`` for none: the gene-wise
        estimate).
    x_indptr, x_indices, x_data, n_features
        The design's columns outside its one-hot block in CSR form, for the
        Cox-Reid adjustment (``n_features=0`` for none).
    x_group, n_groups
        Each cell's column of the one-hot block (-1 for none), and the
        block's width (0 for no block): see
        :func:`_nb_posterior_with_cache_numba`.
    tol : float
        Tolerance for Brent convergence.
    max_refine_iter : int
        Maximum refinement iterations.

    Returns
    -------
    best_log_alpha : (n_genes,)
        Refined log-alpha value for each gene.
    """
    n_genes = Y.shape[1]
    best_log_alpha = np.zeros(n_genes, dtype=np.float64)
    for g in nb.prange(n_genes):
        log_trend_g = log_trend[g]
        Y_g = Y[:, g]
        mu_g = mu[:, g]
        xtwx = np.empty((n_features, n_features))
        gdiag = np.empty(n_groups)
        gcross = np.empty((n_groups, n_features))
        small_counts = np.zeros(_SMALL_COUNTS)
        for i in range(Y_g.shape[0]):
            if Y_g[i] < _SMALL_COUNTS:
                small_counts[int(Y_g[i])] += 1.0
        step = (hi[g] - lo[g]) / (n_grid - 1)
        # sum(lgamma(y + 1)) is constant in alpha, so it is left out (0.0).
        best_posterior = -np.inf
        best_k = 0
        for k in range(n_grid):
            posterior = _nb_posterior_with_cache_numba(
                Y_g, mu_g, lo[g] + k * step, log_trend_g, prior_var, 0.0, small_counts,
                x_indptr, x_indices, x_data, xtwx, x_group, gdiag, gcross,
            )
            if posterior > best_posterior:
                best_posterior = posterior
                best_k = k
        best = lo[g] + best_k * step
        if 0 < best_k < n_grid - 1 and 2 * step > tol:
            refined = _brent_minimize_numba(
                Y_g, mu_g, log_trend_g, prior_var, 0.0, small_counts, x_indptr, x_indices, x_data, xtwx,
                x_group, gdiag, gcross, best - step, best + step, tol=tol, max_iter=max_refine_iter,
            )
            refined_posterior = _nb_posterior_with_cache_numba(
                Y_g, mu_g, refined, log_trend_g, prior_var, 0.0, small_counts, x_indptr, x_indices, x_data,
                xtwx, x_group, gdiag, gcross,
            )
            if refined_posterior >= best_posterior:
                best = refined
        best_log_alpha[g] = best
    return best_log_alpha


# =============================================================================
# Wilcoxon rank-sum test kernels (zero-separated ranking of sparse data)
# =============================================================================

# Threshold for zero-separation optimization: if >= this fraction of values are zero,
# use the optimized zero-separated ranking. Otherwise use standard full ranking.
_ZERO_PARTITION_THRESHOLD = 0.5


@nb.njit(parallel=True, cache=True)
def _presort_control_nonzeros(control_dense: np.ndarray):
    """Pre-sort non-zero control values per gene for reuse across groups.

    Returns a flat array of sorted non-zeros with per-gene offsets and counts.
    Sorting control non-zeros once per gene chunk instead of once per group
    gives ~n_groups× speedup for the dominant zero-separation path.
    """
    n_control, n_genes = control_dense.shape

    # Pass 1: count non-zeros per gene (parallel)
    n_nonzero = np.empty(n_genes, dtype=np.int64)
    n_zeros = np.empty(n_genes, dtype=np.int64)
    for g in nb.prange(n_genes):
        nz = 0
        for i in range(n_control):
            if control_dense[i, g] != 0.0:
                nz += 1
        n_nonzero[g] = nz
        n_zeros[g] = n_control - nz

    # Prefix sum for offsets (sequential, only n_genes iterations)
    offsets = np.empty(n_genes + 1, dtype=np.int64)
    offsets[0] = 0
    for g in range(n_genes):
        offsets[g + 1] = offsets[g] + n_nonzero[g]

    total = offsets[n_genes]
    flat = np.empty(total, dtype=np.float64)

    # Pass 2: extract and sort non-zeros (parallel)
    for g in nb.prange(n_genes):
        start = offsets[g]
        nz = n_nonzero[g]
        idx = 0
        for i in range(n_control):
            if control_dense[i, g] != 0.0:
                flat[start + idx] = control_dense[i, g]
                idx += 1
        # Sort this gene's non-zeros
        if nz > 1:
            tmp = flat[start:start + nz].copy()
            tmp.sort()
            flat[start:start + nz] = tmp

    return flat, offsets, n_nonzero, n_zeros


@nb.njit(parallel=True, cache=True)
def _compute_ctrl_tie_sums(
    ctrl_sorted_flat: np.ndarray,
    ctrl_offsets: np.ndarray,
    ctrl_n_nonzero: np.ndarray,
) -> np.ndarray:
    """Compute per-gene tie-correction sums for pre-sorted control non-zeros.

    For each gene g, computes ``sum(t^3 - t)`` over all non-zero tie groups
    in the control distribution.  Called once per gene chunk, the result is
    passed to ``_wilcoxon_single_pert_presorted`` so that the per-pert binary
    search path can adjust the tie correction without re-walking the full
    control array.

    Parameters
    ----------
    ctrl_sorted_flat : (sum_ctrl_nnz,)
        Sorted control non-zeros from ``_presort_control_nonzeros``.
    ctrl_offsets : (n_genes + 1,)
        Per-gene start offsets into ``ctrl_sorted_flat``.
    ctrl_n_nonzero : (n_genes,)
        Number of non-zero control values per gene.

    Returns
    -------
    ctrl_tie_sums : (n_genes,)
        Per-gene ``sum(t^3 - t)`` for the control non-zero tie groups.
    """
    n_genes = ctrl_n_nonzero.shape[0]
    ctrl_tie_sums = np.zeros(n_genes, dtype=np.float64)

    for g in nb.prange(n_genes):
        n_nz = ctrl_n_nonzero[g]
        if n_nz < 2:
            continue
        start = ctrl_offsets[g]
        i = 0
        while i < n_nz:
            v = ctrl_sorted_flat[start + i]
            tie_start = i
            while i < n_nz - 1 and ctrl_sorted_flat[start + i + 1] == v:
                i += 1
            tie_count = i - tie_start + 1
            if tie_count > 1:
                t = float(tie_count)
                ctrl_tie_sums[g] += t ** 3 - t
            i += 1

    return ctrl_tie_sums


# The NB IRLS fits measure a deviance change relative to |deviance| plus
# this, DESeq2's ratio: a saturated fit's deviance near zero still converges.
_DEVIANCE_OFFSET = 0.1


# The rank-sum p-value treats the number of expressing cells that fall in the
# perturbation group as hypergeometric whenever its variance, summed over
# strata, is below this; above it the normal approximation is used.
_RANK_SUM_MIXTURE_MAX_VAR = 100.0
# The most components the strata's combined mixture keeps; beyond it,
# components with nearby means are merged.
_RANK_SUM_MIXTURE_MAX_COMPONENTS = 1 << 15


@nb.njit(cache=True)
def _merge_mixture(w: np.ndarray, m: np.ndarray, v: np.ndarray, n_bins: int) -> tuple:
    """Merge a normal mixture's components into at most ``n_bins`` by their
    mean (equal-width bins over its range), each bin a normal with the
    bin's weight, mean and variance."""
    lo = m.min()
    span = m.max() - lo
    bins = np.zeros(m.shape[0], dtype=np.int64)
    if span > 0.0:
        for i in range(m.shape[0]):
            bins[i] = min(int((m[i] - lo) / span * n_bins), n_bins - 1)
    bw = np.zeros(n_bins)
    bm = np.zeros(n_bins)
    for i in range(m.shape[0]):
        bw[bins[i]] += w[i]
        bm[bins[i]] += w[i] * m[i]
    for b in range(n_bins):
        if bw[b] > 0.0:
            bm[b] /= bw[b]
    bv = np.zeros(n_bins)
    for i in range(m.shape[0]):
        d = m[i] - bm[bins[i]]
        bv[bins[i]] += w[i] * (v[i] + d * d)
    keep = np.flatnonzero(bw > 0.0)
    return bw[keep], bm[keep], bv[keep] / bw[keep]


@nb.njit(cache=True)
def _rank_sum_mixture_pvalue(
    n1s: np.ndarray, ns: np.ndarray, ks: np.ndarray, nz_tie_sums: np.ndarray, deviation: float,
    max_components: int = _RANK_SUM_MIXTURE_MAX_COMPONENTS,
) -> float:
    """Two-sided p-value of a (stratified) rank sum when most values are tied
    at zero.

    Stratum ``b`` has ``ns[b]`` cells, ``n1s[b]`` of them in the group and
    ``ks[b]`` non-zero, whose ties give ``nz_tie_sums[b] = sum(t^3 - t)``;
    ``deviation`` is ``sum_b (R_b - E_b)``. Under the permutation null the
    group's count of non-zero cells ``J_b`` is hypergeometric: with few
    non-zeros it is very skewed, which the normal approximation misses by
    orders of magnitude (one expressing cell of 232 against 3 of 30,000
    controls: p 3e-8 against a permutation p of 0.03). Here ``J_b`` keeps
    its exact distribution, and given ``J_b = j`` the rank sum is normal
    with the exact mean and variance of ``j`` draws without replacement from
    the non-zero ranks. The strata's
    mixtures are combined exactly up to ``max_components`` components;
    past it, :func:`_merge_mixture` merges those with nearby means, keeping
    each merged component's weight, mean and variance.
    """
    w = np.ones(1)
    m = np.zeros(1)
    v = np.zeros(1)
    for b in range(n1s.shape[0]):
        n1 = n1s[b]
        n = ns[b]
        k = ks[b]
        z = n - k
        if n1 == 0 or n1 == n:
            continue
        r0 = (z + 1.0) / 2.0
        mean_nz = z + (k + 1.0) / 2.0
        var_nz = ((k * k - 1.0) / 12.0 - nz_tie_sums[b] / (12.0 * k)) if k > 1 else 0.0
        expected = n1 * (n + 1.0) / 2.0
        lo = max(0, n1 - z)
        hi = min(k, n1)
        # Start at the mode and walk out by the ratio of successive terms.
        mode = min(max(int((n1 + 1.0) * (k + 1.0) / (n + 2.0)), lo), hi)
        log_mode = (math.lgamma(k + 1.0) - math.lgamma(mode + 1.0) - math.lgamma(k - mode + 1.0)
                    + math.lgamma(z + 1.0) - math.lgamma(n1 - mode + 1.0) - math.lgamma(z - n1 + mode + 1.0)
                    - math.lgamma(n + 1.0) + math.lgamma(n1 + 1.0) + math.lgamma(n - n1 + 1.0))
        width = hi - lo + 1
        pmf = np.zeros(width)
        pmf[mode - lo] = math.exp(log_mode)
        for j in range(mode, hi):
            pmf[j + 1 - lo] = pmf[j - lo] * (k - j) * (n1 - j) / ((j + 1.0) * (z - n1 + j + 1.0))
            if pmf[j + 1 - lo] < 1e-300:
                break
        for j in range(mode, lo, -1):
            pmf[j - 1 - lo] = pmf[j - lo] * j * (z - n1 + j) / ((k - j + 1.0) * (n1 - j + 1.0))
            if pmf[j - 1 - lo] < 1e-300:
                break
        c = 0
        for i in range(width):
            if pmf[i] >= 1e-300:
                c += 1
        if c == 1:
            j = mode
            m += (n1 - j) * r0 + j * mean_nz - expected
            v += j * (k - j) / (k - 1.0) * var_nz if k > 1 else 0.0
            continue
        if w.shape[0] * c > max_components:
            w, m, v = _merge_mixture(w, m, v, max(max_components // c, 1))
        nw = np.empty(w.shape[0] * c)
        nm = np.empty(w.shape[0] * c)
        nv = np.empty(w.shape[0] * c)
        out = 0
        for i in range(width):
            if pmf[i] < 1e-300:
                continue
            j = lo + i
            cm = (n1 - j) * r0 + j * mean_nz - expected
            cv = j * (k - j) / (k - 1.0) * var_nz if k > 1 else 0.0
            for a in range(w.shape[0]):
                nw[out] = w[a] * pmf[i]
                nm[out] = m[a] + cm
                nv[out] = v[a] + cv
                out += 1
        w, m, v = nw, nm, nv
    d = abs(deviation)
    tol = 1e-9 * (1.0 + d)
    total = 0.0
    for i in range(w.shape[0]):
        if v[i] > 0.0:
            sd = math.sqrt(2.0 * v[i])
            total += w[i] * 0.5 * (math.erfc((d - m[i]) / sd) + math.erfc((d + m[i]) / sd))
        elif m[i] >= d - tol or m[i] <= -d + tol:
            total += w[i]
    return min(total, 1.0)


@nb.njit(cache=True)
def _hypergeometric_variance(n1: float, n: float, k: float) -> float:
    """Variance of the group's count of non-zero cells under the permutation null."""
    if n <= 1.0:
        return 0.0
    return n1 * (k / n) * ((n - k) / n) * ((n - n1) / (n - 1.0))


@nb.njit(cache=True)
def _all_tied(n_zeros: int, ctrl_sorted: np.ndarray, pert_sorted: np.ndarray) -> bool:
    """Whether every value of a gene -- ``n_zeros`` zeros plus the sorted
    control and perturbation non-zeros -- is the same, so that the rank-sum
    test is undefined (its tie-corrected variance is zero)."""
    n_nonzero = ctrl_sorted.shape[0] + pert_sorted.shape[0]
    if n_nonzero == 0:
        return True
    if n_zeros > 0:
        return False
    if ctrl_sorted.shape[0] == 0:
        return pert_sorted[0] == pert_sorted[-1]
    if pert_sorted.shape[0] == 0:
        return ctrl_sorted[0] == ctrl_sorted[-1]
    return min(ctrl_sorted[0], pert_sorted[0]) == max(ctrl_sorted[-1], pert_sorted[-1])


@nb.njit(cache=True)
def _rank_sum_pert_bsearch_numba(
    ctrl_sorted: np.ndarray,
    pert_sorted: np.ndarray,
    n_zeros: int,
    ctrl_tie_sum: float,
) -> tuple:
    """Binary-search Wilcoxon rank sum for pert non-zeros vs pre-sorted ctrl.

    An O(n_pert_nz * log(n_ctrl_nz)) binary-search pass rather than an
    O(n_ctrl_nz + n_pert_nz) merge walk.  For CRISPR datasets where
    n_ctrl_nz >> n_pert_nz (e.g. 140 K ctrl vs 11 pert non-zeros), this is
    ~750x faster per gene per perturbation.

    Parameters
    ----------
    ctrl_sorted : (n_ctrl_nz,)
        Sorted control non-zero values for one gene (slice of ctrl_sorted_flat).
    pert_sorted : (n_pert_nz,)
        Sorted pert non-zero values for one gene.
    n_zeros : int
        Total number of zeros (ctrl + pert) for this gene.  Zeros occupy ranks
        1..n_zeros; non-zero ranks start at n_zeros + 1.
    ctrl_tie_sum : float
        Pre-computed ``sum(t^3 - t)`` for ctrl non-zero tie groups (from
        ``_compute_ctrl_tie_sums``).  Used as the starting point for the tie
        correction adjustment so ctrl values not present in pert are never
        re-visited.

    Returns
    -------
    rank_sum : float
        Sum of ranks of the pert non-zero values (the zero contribution
        ``n_pert_zeros * zero_avg_rank`` is added by the caller).
    tie_corr : float
        Tie correction factor: 1 - sum(t^3 - t) / (n_total^3 - n_total).
    tie_sum : float
        ``sum(t^3 - t)`` over every tie group, the zeros included.
    """
    n_ctrl_nz = ctrl_sorted.shape[0]
    n_pert_nz = pert_sorted.shape[0]
    n_total = n_ctrl_nz + n_pert_nz + n_zeros
    n_total_f = float(n_total)

    # Start tie_sum with ctrl non-zero groups and zero group
    tie_sum = ctrl_tie_sum
    if n_zeros > 1:
        tz = float(n_zeros)
        tie_sum += tz ** 3 - tz

    rank_sum = 0.0

    # Walk through sorted pert values; group consecutive ties together
    j = 0
    while j < n_pert_nz:
        v = pert_sorted[j]

        # Count consecutive pert values equal to v
        n_pert_eq = 1
        while j + n_pert_eq < n_pert_nz and pert_sorted[j + n_pert_eq] == v:
            n_pert_eq += 1

        # Binary search: count ctrl values < v (lo_c) and == v (n_ctrl_eq)
        lo_c = np.searchsorted(ctrl_sorted, v, side='left')
        hi_c = np.searchsorted(ctrl_sorted, v, side='right')
        n_ctrl_eq = hi_c - lo_c

        # Values below v in the combined non-zero sorted sequence:
        #   lo_c ctrl values + j pert values all have value < v
        n_below = lo_c + j
        n_eq = n_ctrl_eq + n_pert_eq

        # Average rank for this tied group (1-indexed; zeros occupy 1..n_zeros)
        avg_rank = float(n_zeros) + float(n_below) + float(n_eq + 1) * 0.5
        rank_sum += float(n_pert_eq) * avg_rank

        # Adjust tie correction.  ctrl_tie_sum already accounts for ctrl-only
        # tie groups (those with count >= 2).  We only need to patch in the
        # new combined contribution for any value that appears in pert.
        if n_ctrl_eq > 1:
            # Replace ctrl-only contribution with combined contribution
            old_ctrl = float(n_ctrl_eq) ** 3 - float(n_ctrl_eq)
            new_comb = float(n_eq) ** 3 - float(n_eq)
            tie_sum += new_comb - old_ctrl
        elif n_ctrl_eq == 1:
            # Was a singleton in ctrl (not in ctrl_tie_sum); add combined
            t = float(n_eq)  # n_eq >= 2 since n_ctrl_eq=1 and n_pert_eq>=1
            tie_sum += t ** 3 - t
        elif n_pert_eq > 1:
            # Pure pert tie with no ctrl match
            t = float(n_pert_eq)
            tie_sum += t ** 3 - t

        j += n_pert_eq

    denom = n_total_f ** 3 - n_total_f
    if denom > 0.0:
        tie_corr = 1.0 - tie_sum / denom
    else:
        tie_corr = 1.0

    return rank_sum, tie_corr, tie_sum


@nb.njit(parallel=False, cache=True)
def _wilcoxon_single_pert_presorted(
    control_dense: np.ndarray,
    ctrl_sorted_flat: np.ndarray,
    ctrl_offsets: np.ndarray,
    ctrl_n_nonzero: np.ndarray,
    ctrl_n_zeros: np.ndarray,
    ctrl_tie_sums: np.ndarray,
    pert_dense: np.ndarray,
    valid_genes: np.ndarray,
    tie_correct: bool,
    hypergeometric: bool,
    zero_threshold: float,
    u_stat_out: np.ndarray,
    z_score_out: np.ndarray,
    pvalue_out: np.ndarray,
    effect_out: np.ndarray,
) -> None:
    """Single-perturbation Wilcoxon kernel, called from the prange in
    :func:`_wilcoxon_batch_perts_presorted_numba` (so not itself parallel:
    Numba does not support nested parallel launches).

    Ranks the perturbation's non-zeros against the pre-sorted control
    non-zeros with :func:`_rank_sum_pert_bsearch_numba`. A gene whose values
    are all tied has no rank test, whatever ``tie_correct``: its U, z, p and
    effect are NaN.
    """
    n_control = control_dense.shape[0]
    n_pert = pert_dense.shape[0]
    n_genes = pert_dense.shape[1]
    n_total = n_control + n_pert

    n_control_f = float(n_control)
    n_pert_f = float(n_pert)
    n_total_f = float(n_total)

    for g in range(n_genes):
        if not valid_genes[g]:
            u_stat_out[g] = 0.0
            z_score_out[g] = 0.0
            pvalue_out[g] = 1.0
            effect_out[g] = 0.5  # the AUC of no shift
            continue

        pert_col = pert_dense[:, g]

        # Count pert zeros
        n_pert_zeros = 0
        for i in range(n_pert):
            if pert_col[i] == 0.0:
                n_pert_zeros += 1

        n_zeros = ctrl_n_zeros[g] + n_pert_zeros

        tied = n_zeros == n_total
        rank_sum = 0.0
        tie_corr = 1.0
        tie_sum = 0.0
        if not tied:
            # --- Binary-search ranking (always) ---
            # O(n_pert_nz * log(n_ctrl_nz)) — works for any zero fraction.
            # O(n_pert_nz * log(n_ctrl_nz)) — binary search is always
            # faster than O(n_total * log(n_total)) argsort for dense genes.
            n_ctrl_nz = ctrl_n_nonzero[g]
            n_pert_nonzero = n_pert - n_pert_zeros

            pert_nonzero = np.empty(n_pert_nonzero, dtype=np.float64)
            idx = 0
            for i in range(n_pert):
                if pert_col[i] != 0.0:
                    pert_nonzero[idx] = pert_col[i]
                    idx += 1
            pert_sorted = np.sort(pert_nonzero)

            start = ctrl_offsets[g]
            ctrl_sorted = ctrl_sorted_flat[start : start + n_ctrl_nz]

            tied = _all_tied(n_zeros, ctrl_sorted, pert_sorted)
            rank_sum_nz, tie_corr, tie_sum = _rank_sum_pert_bsearch_numba(
                ctrl_sorted, pert_sorted, n_zeros, ctrl_tie_sums[g]
            )

            if not tie_correct:
                tie_corr = 1.0

            zero_avg_rank = (float(n_zeros) + 1.0) / 2.0
            rank_sum = float(n_pert_zeros) * zero_avg_rank + rank_sum_nz

        if tied:
            # Every value tied: the rank test is undefined, not "no change",
            # with or without the tie correction.
            u_stat_out[g] = np.nan
            z_score_out[g] = np.nan
            pvalue_out[g] = np.nan
            effect_out[g] = np.nan
            continue

        # Statistics
        expected = n_pert_f * (n_total_f + 1.0) / 2.0
        u_stat = rank_sum - n_pert_f * (n_pert_f + 1.0) / 2.0

        std = math.sqrt(tie_corr * n_pert_f * n_control_f * (n_total_f + 1.0) / 12.0)

        if std > 0.0:
            z = (rank_sum - expected) / std
            abs_z = abs(z)
            pval = math.erfc(abs_z / math.sqrt(2.0))
            n_nonzero = n_total - n_zeros
            if hypergeometric and _hypergeometric_variance(n_pert_f, n_total_f, float(n_nonzero)) < _RANK_SUM_MIXTURE_MAX_VAR:
                zf = float(n_zeros)
                pval = _rank_sum_mixture_pvalue(
                    np.array([n_pert]), np.array([n_total]), np.array([n_nonzero]),
                    np.array([tie_sum - (zf ** 3 - zf)]), rank_sum - expected,
                )
        else:
            # An empty group: no comparison was made.
            z = np.nan
            pval = np.nan

        if n_pert_f > 0 and n_control_f > 0:
            effect = u_stat / (n_pert_f * n_control_f)  # AUC
        else:
            effect = 0.5

        if math.isnan(z):
            u_stat = np.nan
            effect = np.nan
        u_stat_out[g] = u_stat
        z_score_out[g] = z
        pvalue_out[g] = pval
        effect_out[g] = effect


@nb.njit(parallel=True, cache=True)
def _rank_sums_by_group_csc(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    codes: np.ndarray,
    group_sizes: np.ndarray,
    rank_sums: np.ndarray,
    tie_sums: np.ndarray,
) -> None:
    """Rank every cell within each column of a CSC block (ties averaged) and
    add each group's rank sum to ``rank_sums[group, column]``; the column's
    tie term ``sum(t^3 - t)`` goes to ``tie_sums[column]``.

    ``codes`` gives each cell's group (``-1``: ranked, in no group), and
    ``group_sizes`` each group's number of cells. The
    cells a column does not store, and stored zeros, are one tie at value
    0, placed between the negative and positive values, so a column costs a
    sort of its non-zeros, not of every cell.
    """
    n_cells = codes.shape[0]
    for j in nb.prange(indptr.shape[0] - 1):
        lo = indptr[j]
        values = data[lo:indptr[j + 1]].astype(np.float64)
        rows = indices[lo:indptr[j + 1]]
        order = np.argsort(values, kind="mergesort")
        n_nonzero = 0
        for k in range(values.shape[0]):
            if values[k] != 0.0:
                n_nonzero += 1
        n_zero = n_cells - n_nonzero
        group_nonzero = np.zeros(group_sizes.shape[0])
        ranked = 0.0
        zero_rank = 0.0
        zeros_placed = False
        tie = 0.0
        k = 0
        while k < values.shape[0]:
            value = values[order[k]]
            if value == 0.0:
                k += 1
                continue
            if value > 0.0 and not zeros_placed:
                zero_rank = ranked + (n_zero + 1) / 2.0
                tie += float(n_zero) ** 3 - n_zero
                ranked += n_zero
                zeros_placed = True
            end = k
            while end < values.shape[0] and values[order[end]] == value:
                end += 1
            t = end - k
            rank = ranked + (t + 1) / 2.0
            tie += float(t) ** 3 - t
            for q in range(k, end):
                group = codes[rows[order[q]]]
                if group >= 0:
                    rank_sums[group, j] += rank
                    group_nonzero[group] += 1.0
            ranked += t
            k = end
        if not zeros_placed:
            zero_rank = ranked + (n_zero + 1) / 2.0
            tie += float(n_zero) ** 3 - n_zero
        tie_sums[j] = tie
        for group in range(group_sizes.shape[0]):
            rank_sums[group, j] += zero_rank * (group_sizes[group] - group_nonzero[group])


@nb.njit(parallel=True, cache=True)
def _wilcoxon_batch_perts_presorted_numba(
    control_dense: np.ndarray,
    ctrl_sorted_flat: np.ndarray,
    ctrl_offsets: np.ndarray,
    ctrl_n_nonzero: np.ndarray,
    ctrl_n_zeros: np.ndarray,
    ctrl_tie_sums: np.ndarray,
    all_pert_stacked: np.ndarray,
    pert_row_offsets: np.ndarray,
    valid_masks: np.ndarray,
    tie_correct: bool,
    hypergeometric: bool,
    zero_threshold: float,
    u_stat_out: np.ndarray,
    z_score_out: np.ndarray,
    pvalue_out: np.ndarray,
    effect_out: np.ndarray,
) -> None:
    """Batch Wilcoxon test: single prange over perturbations.

    A single ``prange`` over all perturbation groups of a gene chunk, rather
    than one parallel launch per perturbation.  Each parallel thread handles
    one perturbation and iterates over genes sequentially.

    Parameters
    ----------
    control_dense : (n_control, n_valid_genes)
        Dense control expression for this gene chunk.
    ctrl_sorted_flat : (sum_ctrl_nnz,)
        Pre-sorted control non-zeros (from ``_presort_control_nonzeros``).
    ctrl_offsets : (n_valid_genes + 1,)
        Offsets into ``ctrl_sorted_flat`` per gene.
    ctrl_n_nonzero : (n_valid_genes,)
        Number of non-zero control values per gene.
    ctrl_n_zeros : (n_valid_genes,)
        Number of zero control values per gene.
    ctrl_tie_sums : (n_valid_genes,)
        Per-gene ``sum(t^3 - t)`` for ctrl non-zero tie groups (from
        ``_compute_ctrl_tie_sums``).  Passed through to
        ``_wilcoxon_single_pert_presorted`` for the binary-search path.
    all_pert_stacked : (total_pert_cells, n_valid_genes)
        Pre-stacked dense pert matrix (all groups concatenated row-wise).
    pert_row_offsets : (n_perts + 1,)
        Row offsets into ``all_pert_stacked`` for each perturbation.
    valid_masks : (n_perts, n_valid_genes)
        Boolean validity mask per (pert, gene).
    tie_correct : bool
    hypergeometric : bool
        Whether p-values come from :func:`_rank_sum_mixture_pvalue` where the
        group's count of non-zero cells is skewed.
    zero_threshold : float
    u_stat_out : (n_perts, n_valid_genes)
    z_score_out : (n_perts, n_valid_genes)
    pvalue_out : (n_perts, n_valid_genes)
    effect_out : (n_perts, n_valid_genes)
    """
    n_perts = pert_row_offsets.shape[0] - 1

    for p_idx in nb.prange(n_perts):
        p_start = pert_row_offsets[p_idx]
        p_end = pert_row_offsets[p_idx + 1]
        pert_dense = all_pert_stacked[p_start:p_end, :]

        _wilcoxon_single_pert_presorted(
            control_dense,
            ctrl_sorted_flat,
            ctrl_offsets,
            ctrl_n_nonzero,
            ctrl_n_zeros,
            ctrl_tie_sums,
            pert_dense,
            valid_masks[p_idx],
            tie_correct,
            hypergeometric,
            zero_threshold,
            u_stat_out[p_idx],
            z_score_out[p_idx],
            pvalue_out[p_idx],
            effect_out[p_idx],
        )


@nb.njit(parallel=False, cache=True)
def _wilcoxon_stratified_single_pert(
    ctrl_flat: np.ndarray,
    ctrl_starts: np.ndarray,
    ctrl_n_nonzero: np.ndarray,
    ctrl_n_zeros: np.ndarray,
    ctrl_tie_sums: np.ndarray,
    all_pert_stacked: np.ndarray,
    seg_offsets: np.ndarray,
    seg_batch: np.ndarray,
    seg_lo: int,
    seg_hi: int,
    valid_genes: np.ndarray,
    tie_correct: bool,
    hypergeometric: bool,
    u_stat_out: np.ndarray,
    z_score_out: np.ndarray,
    pvalue_out: np.ndarray,
    effect_out: np.ndarray,
) -> None:
    """Batch-stratified (van Elteren) Wilcoxon rank-sum for a single perturbation.

    Ranks perturbation vs control **within each batch (stratum)** separately,
    then combines the per-stratum rank statistics.  For each stratum ``b`` with
    ``n1`` perturbation and ``n0`` control cells (``N = n1 + n0``):

    * ``R_b`` : rank sum of the perturbation cells (ranked within the stratum)
    * ``E_b = n1 * (N + 1) / 2`` : expected rank sum under H0
    * ``Var_b = c_b * n1 * n0 * (N + 1) / 12`` : variance with tie correction
      factor ``c_b``

    The strata are combined with unit weights (equivalent to summing the
    Mann-Whitney ``U`` statistics across strata)::

        Z = sum_b (R_b - E_b) / sqrt(sum_b Var_b)

    which is the stratified Wilcoxon / van Elteren test.  Strata where either
    ``n1`` or ``n0`` is zero contribute nothing (they carry no information about
    the comparison).  The combined common-language effect size is
    ``sum_b U_b / sum_b (n1_b * n0_b)``, the stratified AUC.

    Notes
    -----
    Reuses :func:`_rank_sum_pert_bsearch_numba` for the per-stratum rank sum,
    so the pre-sorted control non-zeros are looked up per ``(batch, gene)`` via
    ``ctrl_starts`` / ``ctrl_n_nonzero`` instead of the single pooled control.
    """
    n_genes = all_pert_stacked.shape[1]
    sqrt2 = math.sqrt(2.0)
    n_seg = seg_hi - seg_lo
    strata_n1 = np.empty(n_seg, dtype=np.int64)
    strata_n = np.empty(n_seg, dtype=np.int64)
    strata_k = np.empty(n_seg, dtype=np.int64)
    strata_ties = np.empty(n_seg, dtype=np.float64)

    for g in range(n_genes):
        if not valid_genes[g]:
            u_stat_out[g] = 0.0
            z_score_out[g] = 0.0
            pvalue_out[g] = 1.0
            effect_out[g] = 0.5  # the AUC of no shift
            continue

        num = 0.0        # sum_b (R_b - E_b)
        var = 0.0        # sum_b Var_b
        u_sum = 0.0      # sum_b U_b
        n1n0_sum = 0.0   # sum_b n1_b * n0_b
        tied = True      # every contributing stratum has a single value
        var_j = 0.0      # sum_b Var(J_b): the group's count of non-zero cells
        n_used = 0

        for s in range(seg_lo, seg_hi):
            b = seg_batch[s]
            r0 = seg_offsets[s]
            r1 = seg_offsets[s + 1]
            n1 = r1 - r0
            if n1 == 0:
                continue

            n_ctrl_nz_b = ctrl_n_nonzero[b, g]
            n_ctrl_z_b = ctrl_n_zeros[b, g]
            n0 = n_ctrl_nz_b + n_ctrl_z_b
            if n0 == 0:
                continue

            N = n1 + n0

            # Count pert zeros and gather pert non-zeros for this gene/stratum.
            n_pert_zeros = 0
            for i in range(r0, r1):
                if all_pert_stacked[i, g] == 0.0:
                    n_pert_zeros += 1
            n_pert_nz = n1 - n_pert_zeros
            pert_nonzero = np.empty(n_pert_nz, dtype=np.float64)
            idx = 0
            for i in range(r0, r1):
                v = all_pert_stacked[i, g]
                if v != 0.0:
                    pert_nonzero[idx] = v
                    idx += 1
            pert_sorted = np.sort(pert_nonzero)

            n_zeros = n_ctrl_z_b + n_pert_zeros
            start = ctrl_starts[b, g]
            ctrl_sorted = ctrl_flat[start : start + n_ctrl_nz_b]

            if not _all_tied(n_zeros, ctrl_sorted, pert_sorted):
                tied = False
            rank_sum_nz, tie_corr, tie_sum = _rank_sum_pert_bsearch_numba(
                ctrl_sorted, pert_sorted, n_zeros, ctrl_tie_sums[b, g]
            )
            zf = float(n_zeros)
            strata_n1[n_used] = n1
            strata_n[n_used] = N
            strata_k[n_used] = N - n_zeros
            strata_ties[n_used] = tie_sum - (zf ** 3 - zf)
            n_used += 1
            var_j += _hypergeometric_variance(float(n1), float(N), float(N - n_zeros))
            if not tie_correct:
                tie_corr = 1.0

            n1f = float(n1)
            n0f = float(n0)
            nf = float(N)
            zero_avg_rank = (float(n_zeros) + 1.0) / 2.0
            rank_sum = float(n_pert_zeros) * zero_avg_rank + rank_sum_nz

            expected_b = n1f * (nf + 1.0) / 2.0
            var_b = tie_corr * n1f * n0f * (nf + 1.0) / 12.0
            u_b = rank_sum - n1f * (n1f + 1.0) / 2.0

            num += rank_sum - expected_b
            var += var_b
            u_sum += u_b
            n1n0_sum += n1f * n0f

        if var > 0.0 and not tied:
            z = num / math.sqrt(var)
            pval = math.erfc(abs(z) / sqrt2)
            if hypergeometric and var_j < _RANK_SUM_MIXTURE_MAX_VAR:
                pval = _rank_sum_mixture_pvalue(
                    strata_n1[:n_used], strata_n[:n_used], strata_k[:n_used], strata_ties[:n_used], num,
                )
        else:
            # No stratum to compare in, or every value tied within each:
            # the rank test is undefined (with or without the tie
            # correction), not "no change".
            z = np.nan
            pval = np.nan

        if n1n0_sum > 0.0:
            effect = u_sum / n1n0_sum  # AUC
        else:
            effect = 0.5

        if math.isnan(z):
            u_sum = np.nan
            effect = np.nan
        u_stat_out[g] = u_sum
        z_score_out[g] = z
        pvalue_out[g] = pval
        effect_out[g] = effect


@nb.njit(parallel=True, cache=True)
def _wilcoxon_stratified_batch_perts_numba(
    ctrl_flat: np.ndarray,
    ctrl_starts: np.ndarray,
    ctrl_n_nonzero: np.ndarray,
    ctrl_n_zeros: np.ndarray,
    ctrl_tie_sums: np.ndarray,
    all_pert_stacked: np.ndarray,
    seg_offsets: np.ndarray,
    seg_batch: np.ndarray,
    pert_ptr: np.ndarray,
    valid_masks: np.ndarray,
    tie_correct: bool,
    hypergeometric: bool,
    u_stat_out: np.ndarray,
    z_score_out: np.ndarray,
    pvalue_out: np.ndarray,
    effect_out: np.ndarray,
) -> None:
    """Batch-stratified Wilcoxon test: single ``prange`` over perturbations.

    Parameters
    ----------
    ctrl_flat : (sum_ctrl_nnz,)
        Sorted control non-zeros for every ``(batch, gene)`` cell, concatenated
        in ``(batch, gene)`` order.
    ctrl_starts, ctrl_n_nonzero, ctrl_n_zeros, ctrl_tie_sums : (n_batches, n_valid_genes)
        Per ``(batch, gene)`` global start offset into ``ctrl_flat``, number of
        non-zero / zero control values, and the ``sum(t^3 - t)`` tie sum of the
        control non-zeros.
    all_pert_stacked : (total_pert_cells, n_valid_genes)
        Dense perturbation expression, rows concatenated in
        ``(perturbation, batch)`` order.
    seg_offsets : (n_segments + 1,)
        Row offsets into ``all_pert_stacked`` delimiting each
        ``(perturbation, batch)`` segment.
    seg_batch : (n_segments,)
        Batch index for each segment.
    pert_ptr : (n_perts + 1,)
        Segment range ``[pert_ptr[p], pert_ptr[p + 1])`` belonging to
        perturbation ``p``.
    valid_masks : (n_perts, n_valid_genes)
    tie_correct : bool
    hypergeometric : bool
        As in :func:`_wilcoxon_batch_perts_presorted_numba`.
    u_stat_out, z_score_out, pvalue_out, effect_out : (n_perts, n_valid_genes)
    """
    n_perts = pert_ptr.shape[0] - 1

    for p_idx in nb.prange(n_perts):
        _wilcoxon_stratified_single_pert(
            ctrl_flat,
            ctrl_starts,
            ctrl_n_nonzero,
            ctrl_n_zeros,
            ctrl_tie_sums,
            all_pert_stacked,
            seg_offsets,
            seg_batch,
            pert_ptr[p_idx],
            pert_ptr[p_idx + 1],
            valid_masks[p_idx],
            tie_correct,
            hypergeometric,
            u_stat_out[p_idx],
            z_score_out[p_idx],
            pvalue_out[p_idx],
            effect_out[p_idx],
        )


@nb.njit(parallel=True, cache=True)
def _irls_batch_numba(
    Y: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    alpha: np.ndarray,
    beta_init: np.ndarray,
    max_iter: int,
    tol: float,
    min_mu: float,
    ridge: float,
) -> tuple:
    """Numba-accelerated IRLS for batch of genes.
    
    Memory-optimized: processes each gene independently without large work arrays.
    Uses parallel loop over genes for speed.
    
    Parameters
    ----------
    Y : (n_samples, n_genes)
        Count matrix.
    X : (n_samples, n_features)
        Design matrix.
    offset : (n_samples,)
        Log size factors.
    alpha : (n_genes,)
        Dispersion estimates.
    beta_init : (n_features, n_genes)
        Initial coefficients.
    max_iter : int
        Maximum IRLS iterations.
    tol : float
        Convergence tolerance.
    min_mu : float
        Minimum mu value.
    ridge : float
        Ridge penalty.
        
    Returns
    -------
    beta : (n_features, n_genes)
        Fitted coefficients.
    converged : (n_genes,)
        Convergence flags.
    n_iter : (n_genes,)
        Number of iterations.
    """
    n_samples, n_genes = Y.shape
    n_features = X.shape[1]
    
    beta = np.copy(beta_init)
    converged = np.zeros(n_genes, dtype=nb.boolean)
    n_iter = np.zeros(n_genes, dtype=np.int32)
    
    # ``min_mu`` floors the fitted mean; clipping eta at log(min_mu) keeps
    # eta == log(mu), which the working response below relies on.  An unfloored
    # fit (min_mu == 0) has no such bound, so fall back to the generic clip.
    if min_mu > 0.0:
        log_min_mu = max(np.log(min_mu), ETA_MIN)
    else:
        log_min_mu = ETA_MIN
    
    # Parallel loop over genes
    for g in nb.prange(n_genes):
        alpha_g = alpha[g]
        beta_g = beta[:, g].copy()
        gene_converged = False
        
        # Per-gene work arrays (small, stack-allocated)
        mu_g = np.zeros(n_samples, dtype=np.float64)
        W_g = np.zeros(n_samples, dtype=np.float64)
        z_g = np.zeros(n_samples, dtype=np.float64)
        
        for iteration in range(max_iter):
            # Compute eta and mu
            for i in range(n_samples):
                eta_i = offset[i]
                for f in range(n_features):
                    eta_i += X[i, f] * beta_g[f]
                eta_i = min(max(eta_i, log_min_mu), ETA_MAX)
                mu_i = np.exp(eta_i)
                mu_i = max(mu_i, min_mu)
                mu_g[i] = mu_i
                
                # Weight: W = mu^2 / (mu + alpha * mu^2).  The guards are
                # division guards only -- flooring these at ``min_mu`` would
                # overstate the leverage of every low-count cell.
                var_i = mu_i + alpha_g * mu_i * mu_i
                W_g[i] = (mu_i * mu_i) / max(var_i, EPS)
                
                # Working response: z = eta + (y - mu) / mu
                z_g[i] = eta_i + (Y[i, g] - mu_i) / max(mu_i, EPS) - offset[i]
            
            # Solve WLS: (X'WX + ridge*I) beta_new = X'Wz
            # For 2-feature case, accumulate the 2x2 system directly
            if n_features == 2:
                xtwx_00 = ridge
                xtwx_01 = 0.0
                xtwx_11 = ridge
                xtwz_0 = 0.0
                xtwz_1 = 0.0
                
                for i in range(n_samples):
                    w_i = W_g[i]
                    z_i = z_g[i]
                    x1_i = X[i, 1]
                    
                    xtwx_00 += w_i
                    xtwx_01 += w_i * x1_i
                    xtwx_11 += w_i * x1_i * x1_i
                    xtwz_0 += w_i * z_i
                    xtwz_1 += w_i * z_i * x1_i
                
                beta_new_0, beta_new_1 = _solve_spd_2x2(xtwx_00, xtwx_01, xtwx_11, xtwz_0, xtwz_1)
                
                # Check convergence
                diff = max(abs(beta_new_0 - beta_g[0]), abs(beta_new_1 - beta_g[1]))
                beta_g[0] = beta_new_0
                beta_g[1] = beta_new_1
                
                if diff < tol:
                    gene_converged = True
                    n_iter[g] = iteration + 1
                    break
            else:
                # General case: would need matrix operations
                # For now, fallback to simpler convergence check
                gene_converged = True
                n_iter[g] = iteration + 1
                break
        
        if not gene_converged:
            n_iter[g] = max_iter
        
        beta[:, g] = beta_g
        converged[g] = gene_converged
    
    return beta, converged, n_iter


# =============================================================================
# Two-group DESeq2 against a control summary
# =============================================================================
#
# A comparison of one perturbation with the controls under the design
# [intercept, perturbation] fits the two groups' means separately, so every
# control term of DESeq2's objectives -- the NB log-likelihood, the Cox-Reid
# term (log det X'WX = log W_control + log W_perturbed) and the intercept's
# equation -- depends on the controls and the dispersion only. The controls
# are summarised once (glm.ControlSummary): a per-gene histogram of their
# non-zero counts, and per size-factor bin the first three moments of the
# size factors and of the counts weighted by them. Terms smooth in the size
# factor are evaluated per bin to second order around the bin centre; the
# perturbed cells, a few hundred, are summed exactly.
#
# Per cell, PyDESeq2's NB negative log-likelihood less the terms free of the
# dispersion alpha is
#     log1p(alpha*mu)/alpha + y*log1p(alpha*mu) - G(y, 1/alpha),
#     G(y, r) = lgamma(y + r) - lgamma(r) - y*log(r),
# written so that no term of order r*log(r) cancels when alpha is tiny.


@nb.njit(cache=True)
def _stirling_ratio_term(y, r):
    """lgamma(y + r) - lgamma(r) - y log r for r >= 10, from Stirling's series
    at y + r and r, differenced so that no O(r log r) terms cancel."""
    x = y + r
    out = (x - 0.5) * math.log1p(y / r) - y
    out += 1.0 / (12.0 * x) - 1.0 / (12.0 * r)
    out -= 1.0 / (360.0 * x * x * x) - 1.0 / (360.0 * r * r * r)
    out += 1.0 / (1260.0 * x ** 5) - 1.0 / (1260.0 * r ** 5)
    return out


@nb.njit(cache=True)
def _lgamma_ratio_term(y, r):
    """G(y, r) = lgamma(y + r) - lgamma(r) - y log r for an integer count y.

    Without libm's lgamma, which writes the global ``signgam`` on every call
    and so stalls every thread that calls it at once: a count below 32 sums
    log1p(i/r) for i < y, exactly; a larger one takes the first steps exactly
    until r + k >= 10 and the rest from Stirling's series.
    """
    if y < 32.0:
        out = 0.0
        for i in range(int(y)):
            out += math.log1p(i / r)
        return out
    k = 0
    out = 0.0
    while r + k < 10.0:
        out += math.log1p(k / r)
        k += 1
    # lgamma(y + r) - lgamma(r + k) - (y - k) log(r + k), plus the change of base
    return out + _stirling_ratio_term(y - k, r + k) + (y - k) * math.log1p(k / r)


@nb.njit(cache=True)
def _dense_lin_terms(alpha, m, min_mu, centre, s_mom):
    """Over binned cells with mu = max(s m, min_mu): sum of log1p(alpha mu)/alpha
    and of the weights mu/(1 + alpha mu), to third order in s about each centre."""
    nll = 0.0
    weight = 0.0
    floor_log = math.log1p(alpha * min_mu)
    floor_w = min_mu / (1.0 + alpha * min_mu)
    a = alpha * m
    for b in range(centre.shape[0]):
        n_b = s_mom[0, b]
        c = centre[b]
        if c * m < min_mu:
            nll += n_b * floor_log / alpha
            weight += n_b * floor_w
            continue
        v = 1.0 + a * c
        u = a / v
        # log1p(a s): derivatives a/v, -a^2/v^2, 2a^3/v^3
        nll += (n_b * math.log1p(a * c) + s_mom[1, b] * u - 0.5 * s_mom[2, b] * u * u
                + s_mom[3, b] * u * u * u / 3.0) / alpha
        # m s/(1 + a s): derivatives m/v^2, -2am/v^3, 6a^2 m/v^4
        mv = m / v
        weight += n_b * c * mv + s_mom[1, b] * mv / v - s_mom[2, b] * u * mv / v + s_mom[3, b] * u * u * mv / v
    return nll, weight


@nb.njit(cache=True)
def _control_count_terms(g, alpha, m, min_mu, centre, y_mom, hist_ptr, hist_val, hist_cnt):
    """Controls' count-weighted part of the NB negative log-likelihood for
    gene ``g``: sum of y log1p(alpha mu) - G(y, 1/alpha)."""
    out = 0.0
    floor_log = math.log1p(alpha * min_mu)
    a = alpha * m
    for b in range(centre.shape[0]):
        y0 = y_mom[0, g, b]
        if y0 == 0.0:
            continue
        c = centre[b]
        if c * m < min_mu:
            out += y0 * floor_log
            continue
        u = a / (1.0 + a * c)
        out += y0 * math.log1p(a * c) + y_mom[1, g, b] * u - 0.5 * y_mom[2, g, b] * u * u \
            + y_mom[3, g, b] * u * u * u / 3.0
    r = 1.0 / alpha
    for k in range(hist_ptr[g], hist_ptr[g + 1]):
        out -= hist_cnt[k] * _lgamma_ratio_term(hist_val[k], r)
    return out


@nb.njit(cache=True)
def _cells_count_terms(y, s, m, alpha, min_mu):
    """The same, summed exactly over a gene's non-zero counts ``y`` in cells
    with size factors ``s``."""
    out = 0.0
    r = 1.0 / alpha
    for i in range(y.shape[0]):
        mu = s[i] * m
        if mu < min_mu:
            mu = min_mu
        out += y[i] * math.log1p(alpha * mu) - _lgamma_ratio_term(y[i], r)
    return out


@nb.njit(cache=True)
def _two_group_objective(log_alpha, g, m_c, m_t, t_y, t_s, min_mu, centre, s_mom, y_mom, hist_ptr, hist_val,
                         hist_cnt, t_centre, t_mom, log_prior_mean, prior_var):
    """DESeq2's dispersion objective (to minimise): NB negative log-likelihood
    with the Cox-Reid term, plus the log-normal prior when ``prior_var`` > 0.
    Controls from their summary; the perturbed cells' size factors binned
    (``t_centre``, ``t_mom``) and their non-zero counts ``t_y`` summed exactly."""
    alpha = math.exp(log_alpha)
    dense_c, w_c = _dense_lin_terms(alpha, m_c, min_mu, centre, s_mom)
    dense_t, w_t = _dense_lin_terms(alpha, m_t, min_mu, t_centre, t_mom)
    out = dense_c + dense_t
    out += _control_count_terms(g, alpha, m_c, min_mu, centre, y_mom, hist_ptr, hist_val, hist_cnt)
    out += _cells_count_terms(t_y, t_s, m_t, alpha, min_mu)
    out += 0.5 * (math.log(w_c) + math.log(w_t))
    if prior_var > 0.0:
        d = log_alpha - log_prior_mean
        out += d * d / (2.0 * prior_var)
    return out


@nb.njit(parallel=True, cache=True)
def _two_group_dispersions(genes, m_c, m_t, t_ptr, t_y, t_s, min_mu, centre, s_mom, y_mom, hist_ptr, hist_val,
                           hist_cnt, t_centre, t_mom, lo_bound, hi_bound, log_prior_mean, prior_var, n_grid, tol):
    """Minimise the dispersion objective over log alpha in [lo_bound[i],
    hi_bound[i]] for each gene in ``genes``: a grid of ``n_grid`` points, then
    golden-section search in the bracket around the grid's best point. The
    perturbed cells' non-zero counts of gene g are t_y[t_ptr[g]:t_ptr[g+1]]."""
    out = np.empty(genes.shape[0])
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    for i in nb.prange(genes.shape[0]):
        g = genes[i]
        yg = t_y[t_ptr[g]:t_ptr[g + 1]]
        sg = t_s[t_ptr[g]:t_ptr[g + 1]]
        prior_mean = log_prior_mean[i] if prior_var > 0.0 else 0.0
        lo_i = lo_bound[i]
        step = (hi_bound[i] - lo_i) / (n_grid - 1)
        best = 0
        best_val = np.inf
        for k in range(n_grid):
            val = _two_group_objective(lo_i + k * step, g, m_c[g], m_t[g], yg, sg, min_mu, centre, s_mom, y_mom,
                                       hist_ptr, hist_val, hist_cnt, t_centre, t_mom, prior_mean, prior_var)
            if val < best_val:
                best_val = val
                best = k
        lo = lo_i + max(best - 1, 0) * step
        hi = lo_i + min(best + 1, n_grid - 1) * step
        x1 = hi - invphi * (hi - lo)
        x2 = lo + invphi * (hi - lo)
        f1 = _two_group_objective(x1, g, m_c[g], m_t[g], yg, sg, min_mu, centre, s_mom, y_mom, hist_ptr,
                                  hist_val, hist_cnt, t_centre, t_mom, prior_mean, prior_var)
        f2 = _two_group_objective(x2, g, m_c[g], m_t[g], yg, sg, min_mu, centre, s_mom, y_mom, hist_ptr,
                                  hist_val, hist_cnt, t_centre, t_mom, prior_mean, prior_var)
        while hi - lo > tol:
            if f1 < f2:
                hi = x2
                x2 = x1
                f2 = f1
                x1 = hi - invphi * (hi - lo)
                f1 = _two_group_objective(x1, g, m_c[g], m_t[g], yg, sg, min_mu, centre, s_mom, y_mom, hist_ptr,
                                          hist_val, hist_cnt, t_centre, t_mom, prior_mean, prior_var)
            else:
                lo = x1
                x1 = x2
                f1 = f2
                x2 = lo + invphi * (hi - lo)
                f2 = _two_group_objective(x2, g, m_c[g], m_t[g], yg, sg, min_mu, centre, s_mom, y_mom, hist_ptr,
                                          hist_val, hist_cnt, t_centre, t_mom, prior_mean, prior_var)
        x = 0.5 * (lo + hi)
        if best_val < min(f1, f2):  # the optimum at a bound of the range
            x = lo_i + best * step
        out[i] = math.exp(x)
    return out


@nb.njit(cache=True)
def _control_score(g, a, alpha, min_mu, centre, s_mom, s_log, y_mom):
    """Controls' part of PyDESeq2's IRLS fixed-point equation for the
    intercept ``a``, and its derivative. A cell with s*exp(a) >= min_mu adds
    (y - mu)/(1 + alpha mu); a cell whose mean IRLS holds at min_mu adds
    W (log(min_mu/s) - a + (y - min_mu)/min_mu), W = min_mu/(1 + alpha min_mu)."""
    k = math.exp(a)
    score = 0.0
    slope = 0.0
    w_floor = min_mu / (1.0 + alpha * min_mu)
    ak = alpha * k
    for b in range(centre.shape[0]):
        n_b = s_mom[0, b]
        if n_b == 0.0:
            continue
        c = centre[b]
        y0 = y_mom[0, g, b]
        if c * k < min_mu:
            score += w_floor * (n_b * (math.log(min_mu) - a - 1.0) - s_log[b] + y0 / min_mu)
            slope -= n_b * w_floor
            continue
        y1 = y_mom[1, g, b]
        y2 = y_mom[2, g, b]
        v = 1.0 + ak * c
        # sum y/(1 + alpha mu): f(s) = 1/(1 + alpha k s), to third order
        score += y0 / v - y1 * ak / (v * v) + y2 * ak * ak / (v * v * v) - y_mom[3, g, b] * ak ** 3 / v ** 4
        # sum mu/(1 + alpha mu): g(s) = k s/(1 + alpha k s), to third order
        score -= (n_b * k * c / v + s_mom[1, b] * k / (v * v) - s_mom[2, b] * alpha * k * k / (v * v * v)
                  + s_mom[3, b] * alpha * alpha * k ** 3 / v ** 4)
        # d/da per cell: -mu (1 + alpha y)/(1 + alpha mu)^2; h(s) = k s/(1 + alpha k s)^2
        h0 = k * c / (v * v)
        h1 = k * (1.0 - ak * c) / (v * v * v)
        h2 = -alpha * k * k * (4.0 - 2.0 * ak * c) / (v * v * v * v)
        slope -= n_b * h0 + s_mom[1, b] * h1 + 0.5 * s_mom[2, b] * h2
        slope -= alpha * (y0 * h0 + y1 * h1 + 0.5 * y2 * h2)
    return score, slope


@nb.njit(cache=True)
def _cells_score(y_nz, s_nz, s, b, alpha, min_mu):
    """The perturbed cells' part of the same equation, summed exactly: every
    cell (size factors ``s``) as if its count were zero, then the terms in
    the count for the cells with one (``y_nz`` at size factors ``s_nz``)."""
    k = math.exp(b)
    score = 0.0
    slope = 0.0
    w_floor = min_mu / (1.0 + alpha * min_mu)
    for i in range(s.shape[0]):
        mu = s[i] * k
        if mu < min_mu:
            score += w_floor * (math.log(min_mu / s[i]) - b - 1.0)
            slope -= w_floor
        else:
            v = 1.0 + alpha * mu
            score -= mu / v
            slope -= mu / (v * v)
    for j in range(y_nz.shape[0]):
        mu = s_nz[j] * k
        if mu < min_mu:
            score += w_floor * y_nz[j] / min_mu
        else:
            v = 1.0 + alpha * mu
            score += y_nz[j] / v
            slope -= mu * alpha * y_nz[j] / (v * v)
    return score, slope


@nb.njit(cache=True)
def _control_weight(a, alpha, min_mu, centre, s_mom):
    """Sum over controls of mu/(1 + alpha mu), mu = s exp(a) held at min_mu
    as :func:`_control_score` holds it: a bin whose centre is under the floor
    is floored whole."""
    k = math.exp(a)
    out = 0.0
    w_floor = min_mu / (1.0 + alpha * min_mu)
    for b in range(centre.shape[0]):
        n_b = s_mom[0, b]
        if n_b == 0.0:
            continue
        c = centre[b]
        if c * k < min_mu:
            out += n_b * w_floor
            continue
        v = 1.0 + alpha * k * c
        out += (n_b * k * c / v + s_mom[1, b] * k / (v * v) - s_mom[2, b] * alpha * k * k / (v * v * v)
                + s_mom[3, b] * alpha * alpha * k ** 3 / v ** 4)
    return out


@nb.njit(parallel=True, cache=True)
def _two_group_lfc(genes, dispersion, a0, b0, t_ptr, t_y, t_s, s_t, min_mu, centre, s_mom, s_log, y_mom, ridge,
                   max_iter, tol):
    """PyDESeq2's IRLS solution for the control intercept a and the perturbed
    group's log mean b (LFC = b - a) at the given dispersions -- damped Newton
    on the fixed-point equations X'(W (z - X beta)) = ridge beta -- and the
    Wald standard error of b - a from the means held at min_mu. The perturbed
    cells have size factors s_t; gene g's non-zero counts are
    t_y[t_ptr[g]:t_ptr[g+1]], at size factors t_s (as _two_group_dispersions)."""
    n = genes.shape[0]
    a_out = np.full(n, np.nan)
    b_out = np.full(n, np.nan)
    se_out = np.full(n, np.nan)
    converged = np.zeros(n, dtype=np.bool_)
    for i in nb.prange(n):
        g = genes[i]
        alpha = dispersion[i]
        yg = t_y[t_ptr[g]:t_ptr[g + 1]]
        sg = t_s[t_ptr[g]:t_ptr[g + 1]]
        a = a0[i]
        b = b0[i]
        for _ in range(max_iter):
            sc, dc = _control_score(g, a, alpha, min_mu, centre, s_mom, s_log, y_mom)
            st, dt = _cells_score(yg, sg, s_t, b, alpha, min_mu)
            f1 = sc - ridge * (2.0 * a - b)
            f2 = st - ridge * (b - a)
            j11 = dc - 2.0 * ridge
            j22 = dt - ridge
            det = j11 * j22 - ridge * ridge
            if det == 0.0:
                break
            da = -(j22 * f1 - ridge * f2) / det
            db = -(j11 * f2 - ridge * f1) / det
            norm0 = abs(f1) + abs(f2)
            step = 1.0
            na = a
            nb_ = b
            for _h in range(30):
                na = min(max(a + step * da, -30.0), 30.0)
                nb_ = min(max(b + step * db, -30.0), 30.0)
                sc2, _dc = _control_score(g, na, alpha, min_mu, centre, s_mom, s_log, y_mom)
                st2, _dt = _cells_score(yg, sg, s_t, nb_, alpha, min_mu)
                if abs(sc2 - ridge * (2.0 * na - nb_)) + abs(st2 - ridge * (nb_ - na)) <= norm0:
                    break
                step *= 0.5
            moved = max(abs(na - a), abs(nb_ - b))
            a = na
            b = nb_
            # Converged on the full Newton step: the step actually taken also
            # shrinks when the line search gives up or a bound clips it.
            if max(abs(da), abs(db)) < tol:
                converged[i] = True
                break
            if moved < tol:
                break
        k_t = math.exp(b)
        w_t = 0.0
        for j in range(s_t.shape[0]):
            mu = max(s_t[j] * k_t, min_mu)
            w_t += mu / (1.0 + alpha * mu)
        w_c = _control_weight(a, alpha, min_mu, centre, s_mom)
        # M = [[w_c + w_t, w_t], [w_t, w_t]]; H = (M + ridge I)^-1;
        # se^2 = (H M H)[1, 1], PyDESeq2's wald_test
        m11 = w_c + w_t + ridge
        m22 = w_t + ridge
        dm = m11 * m22 - w_t * w_t
        c1 = -w_t / dm
        c2 = m11 / dm
        var = c1 * c1 * (w_c + w_t) + 2.0 * c1 * c2 * w_t + c2 * c2 * w_t
        a_out[i] = a
        b_out[i] = b
        se_out[i] = math.sqrt(var) if var > 0.0 else np.nan
    return a_out, b_out, se_out, converged


@nb.njit(cache=True)
def _accumulate_control_summary(data, indices, indptr, bin_of_row, s_rows, centre, y_mom, small_hist,
                                big_genes, big_values, n_big):
    """Add a CSR block of control rows to the summary: count-weighted
    size-factor moments per (gene, bin), counts 1..small_hist.shape[1]-1 into
    the dense histogram, larger counts into the overflow buffers (returns
    their new length)."""
    vmax = small_hist.shape[1] - 1
    for r in range(indptr.shape[0] - 1):
        b = bin_of_row[r]
        d = s_rows[r] - centre[b]
        for j in range(indptr[r], indptr[r + 1]):
            y = data[j]
            if y == 0.0:
                continue
            g = indices[j]
            y_mom[0, g, b] += y
            y_mom[1, g, b] += y * d
            y_mom[2, g, b] += y * d * d
            y_mom[3, g, b] += y * d * d * d
            v = int(y)
            if v <= vmax:
                small_hist[g, v] += 1.0
            else:
                big_genes[n_big] = g
                big_values[n_big] = y
                n_big += 1
    return n_big


# =============================================================================
# Structured NB IRLS at a fixed dispersion, one gene per thread
# =============================================================================
#
# StructuredGLMBatchFitter._irls, gene by gene: the same start, Newton step
# (arrowhead Hessian solved through the Schur complement of the group block),
# step halving, convergence rules and standard errors, in one pass over a
# gene's cells per quantity and no temporary (cells x genes) arrays. The NumPy
# fitter's batches allocate such arrays at every step, and on many threads
# they wait on the allocator and the GIL; this runs on all of them.


@nb.njit(cache=True)
def _structured_predictor(X, labels, offset, bf, bg, eta_lo, eta_hi, eta, mu):
    """eta = clip(offset + X bf + bg[label], eta_lo, eta_hi) and mu = exp(eta)."""
    n, dx = X.shape
    for i in range(n):
        v = offset[i]
        for j in range(dx):
            v += X[i, j] * bf[j]
        if labels[i] >= 0:
            v += bg[labels[i]]
        v = min(max(v, eta_lo), eta_hi)
        eta[i] = v
        mu[i] = math.exp(v)


@nb.njit(cache=True)
def _structured_deviance(y, eta, mu, size, ylogy):
    """2 (sum y log y - sum y eta + sum (y + r) log1p((mu - y) / (y + r))), as Deviance.total."""
    cross = 0.0
    tail = 0.0
    for i in range(y.shape[0]):
        cross += y[i] * eta[i]
        yr = y[i] + size
        tail += yr * math.log1p((mu[i] - y[i]) / yr)
    return 2.0 * (ylogy - cross + tail)


@nb.njit(cache=True)
def _structured_blocks(X, labels, w, wz, with_rhs, gram, cross, diag, rx, rg, ridge, ridge_group):
    """X'WX (+ ridge, one value per column), X'WG and diag(G'WG)
    (+ ridge_group) for the weights w, and with_rhs, X'Wz and G'Wz for
    wz = w z."""
    n, dx = X.shape
    gram[:, :] = 0.0
    cross[:, :] = 0.0
    diag[:] = 0.0
    rx[:] = 0.0
    rg[:] = 0.0
    for i in range(n):
        wi = w[i]
        k = labels[i]
        for j in range(dx):
            xw = X[i, j] * wi
            for l in range(j + 1):
                gram[j, l] += xw * X[i, l]
            if k >= 0:
                cross[j, k] += xw
            if with_rhs:
                rx[j] += X[i, j] * wz[i]
        if k >= 0:
            diag[k] += wi
            if with_rhs:
                rg[k] += wz[i]
    for j in range(dx):
        for l in range(j):
            gram[l, j] = gram[j, l]
        gram[j, j] += ridge[j]
    for k in range(diag.shape[0]):
        diag[k] += ridge_group


@nb.njit(cache=True)
def _solve_small(A, B):
    """A^-1 B for a small square A, by Gaussian elimination with partial
    pivoting (as LAPACK's gesv); NaN when A is singular."""
    m = A.shape[0]
    a = A.copy()
    x = B.copy()
    for c in range(m):
        p = c
        for r in range(c + 1, m):
            if abs(a[r, c]) > abs(a[p, c]):
                p = r
        if a[p, c] == 0.0:
            x[:, :] = np.nan
            return x
        if p != c:
            for j in range(m):
                t = a[c, j]
                a[c, j] = a[p, j]
                a[p, j] = t
            for j in range(x.shape[1]):
                t = x[c, j]
                x[c, j] = x[p, j]
                x[p, j] = t
        for r in range(c + 1, m):
            f = a[r, c] / a[c, c]
            if f != 0.0:
                for j in range(c, m):
                    a[r, j] -= f * a[c, j]
                for j in range(x.shape[1]):
                    x[r, j] -= f * x[c, j]
    for c in range(m - 1, -1, -1):
        for j in range(x.shape[1]):
            v = x[c, j]
            for k in range(c + 1, m):
                v -= a[c, k] * x[k, j]
            x[c, j] = v / a[c, c]
    return x


@nb.njit(cache=True)
def _schur(gram, cross, diag):
    """S = C - B D^-1 B'."""
    dx, a = cross.shape
    S = gram.copy()
    for j in range(dx):
        for l in range(dx):
            v = 0.0
            for k in range(a):
                v += cross[j, k] * cross[l, k] / diag[k]
            S[j, l] -= v
    return S


@nb.njit(parallel=True, cache=True)
def _structured_nb_irls(X, labels, offset, Y, alpha, n_groups, const_col, const_val, mean_exp_offset,
                        eta_lo, eta_hi, floored, max_iter, tol, ridge, ridge_group, clip_group,
                        max_halvings, eps):
    """StructuredGLMBatchFitter._irls and its standard errors at the fixed NB
    dispersions alpha, for each column of Y (Fortran order), one gene per
    thread; ridge is per covariate column, and n_groups may be 0 (a dense
    design). Returns coef (genes, dx + a: covariates, then groups), se,
    deviance, converged and n_iter."""
    n, dx = X.shape
    n_genes = Y.shape[1]
    a = n_groups
    coef = np.zeros((n_genes, dx + a))
    se = np.full((n_genes, dx + a), np.inf)
    dev_out = np.full(n_genes, np.nan)
    converged = np.zeros(n_genes, dtype=np.bool_)
    n_iter = np.zeros(n_genes, dtype=np.int32)
    for g in nb.prange(n_genes):
        y = Y[:, g]
        ag = alpha[g]
        size = 1.0 / min(max(ag, eps), 1e10)
        ylogy = 0.0
        total = 0.0
        for i in range(n):
            total += y[i]
            if y[i] > 0.0:
                ylogy += y[i] * math.log(y[i])
        bf = np.zeros(dx)
        bg = np.zeros(a)
        if const_col >= 0:
            bf[const_col] = math.log(max(total / n, 1e-3) / mean_exp_offset) / const_val
        eta = np.empty(n)
        mu = np.empty(n)
        _structured_predictor(X, labels, offset, bf, bg, eta_lo, eta_hi, eta, mu)
        dev = _structured_deviance(y, eta, mu, size, ylogy)
        w = np.empty(n)
        wz = np.empty(n)
        new_eta = np.empty(n)
        new_mu = np.empty(n)
        half_eta = np.empty(n)
        half_mu = np.empty(n)
        gram = np.empty((dx, dx))
        cross = np.empty((dx, a))
        diag = np.empty(a)
        rx = np.empty(dx)
        rg = np.empty(a)
        conv = False
        it = 0
        for iteration in range(1, max_iter + 1):
            # The Newton step at (eta, mu): weights, working response, normal equations.
            for i in range(n):
                wi = mu[i] / (1.0 + ag * mu[i])
                w[i] = wi
                wz[i] = wi * (eta[i] - offset[i] + (y[i] - mu[i]) / max(mu[i], eps))
            _structured_blocks(X, labels, w, wz, True, gram, cross, diag, rx, rg, ridge, ridge_group)
            S = _schur(gram, cross, diag)
            rhs = np.empty((dx, 1))
            for j in range(dx):
                v = rx[j]
                for k in range(a):
                    v -= cross[j, k] / diag[k] * rg[k]
                rhs[j, 0] = v
            full_f = _solve_small(S, rhs)[:, 0].copy()
            full_g = np.empty(a)
            for k in range(a):
                v = rg[k]
                for j in range(dx):
                    v -= cross[j, k] * full_f[j]
                full_g[k] = min(max(v / diag[k], -clip_group), clip_group)
            _structured_predictor(X, labels, offset, full_f, full_g, eta_lo, eta_hi, new_eta, new_mu)
            new_dev = _structured_deviance(y, new_eta, new_mu, size, ylogy)
            new_f = full_f.copy()
            new_g = full_g.copy()

            # A gene resting on the mean floor takes the full step and is
            # judged by the deviance ratio (as the NumPy fitter).
            on_floor = False
            if floored:
                for i in range(n):
                    if eta[i] <= eta_lo:
                        on_floor = True
                        break
            ceiling = dev + 1e-9 * abs(dev)
            rose = new_dev > ceiling
            worse = rose and not on_floor
            scale = abs(dev) + _DEVIANCE_OFFSET
            excess = (new_dev - dev) / scale
            step = 1.0
            for _h in range(max_halvings):
                if not worse:
                    break
                step *= 0.5
                half_f = bf + step * (full_f - bf)
                half_g = bg + step * (full_g - bg)
                _structured_predictor(X, labels, offset, half_f, half_g, eta_lo, eta_hi, half_eta, half_mu)
                half_dev = _structured_deviance(y, half_eta, half_mu, size, ylogy)
                excess = min(excess, (half_dev - dev) / scale)
                if half_dev <= ceiling:
                    new_f = half_f
                    new_g = half_g
                    new_eta[:] = half_eta
                    new_mu[:] = half_mu
                    new_dev = half_dev
                    worse = False
            fixed_point = rose and on_floor
            if worse:
                new_f = bf.copy()
                new_g = bg.copy()
                new_eta[:] = eta
                new_mu[:] = mu
                new_dev = dev
            relative_change = abs(new_dev - dev) / scale
            deviance_ratio = abs(new_dev - dev) / (abs(new_dev) + _DEVIANCE_OFFSET)
            coef_change = 0.0
            for j in range(dx):
                coef_change = max(coef_change, abs(new_f[j] - bf[j]))
            for k in range(a):
                coef_change = max(coef_change, abs(new_g[k] - bg[k]))
            bf = new_f
            bg = new_g
            eta[:] = new_eta
            mu[:] = new_mu
            dev = new_dev
            it = iteration
            if fixed_point:
                conv = deviance_ratio < tol and coef_change < tol
            elif worse:
                conv = excess < tol
            else:
                conv = relative_change < tol and coef_change < tol
            if conv or worse:
                break

        # Standard errors from the blocks at the fit: the mean as the
        # iteration holds it, floor included, as DESeq2's fitBeta does.
        for i in range(n):
            w[i] = mu[i] / (1.0 + ag * mu[i])
        _structured_blocks(X, labels, w, wz, False, gram, cross, diag, rx, rg, ridge, ridge_group)
        S = _schur(gram, cross, diag)
        rhs = np.zeros((dx, dx + a))
        for j in range(dx):
            rhs[j, j] = 1.0
            for k in range(a):
                rhs[j, dx + k] = cross[j, k]
        solved = _solve_small(S, rhs)
        for j in range(dx):
            coef[g, j] = bf[j]
            se[g, j] = math.sqrt(max(solved[j, j], 0.0))
        for k in range(a):
            quad = 0.0
            for j in range(dx):
                quad += cross[j, k] * solved[j, dx + k]
            coef[g, dx + k] = bg[k]
            se[g, dx + k] = math.sqrt(max(1.0 / diag[k] + quad / (diag[k] * diag[k]), 0.0))
        dev_out[g] = dev
        converged[g] = conv
        n_iter[g] = it
    return coef, se, dev_out, converged, n_iter


#: The bounds of every apeGLM coefficient (the box of PyDESeq2's L-BFGS-B fit).
APEGLM_BOUND = 30.0
#: The most kinks (where a cell reaches the mean floor) a floored apeGLM refit
#: scans its shrunk coefficient over (:func:`_apeglm_scan_points`).
APEGLM_SCAN_KINKS = 200


@nb.njit(cache=True)
def _apeglm_evaluate(y, X, offset, beta, size, log_size, scale, floored, log_min_mu, tau, shrink_index,
                     prior_scale, no_shrink_var, grad, hess):
    """apeGLM's negative log posterior for one gene at ``beta``, returned,
    with its gradient and Hessian, into ``grad`` and ``hess``: the NB negative
    log likelihood over ``scale``, a normal prior of variance
    ``no_shrink_var`` on every coefficient but ``shrink_index``, and a Cauchy
    prior of scale ``prior_scale`` on that one. With ``floored``, the linear
    predictor is floored at ``log_min_mu``, and a cell at the floor adds
    nothing to the derivatives. A ``tau`` above 0 softens the floor to
    ``log_min_mu + tau * log(1 + exp((eta - log_min_mu) / tau))``, smooth
    through each cell's kink; its Hessian leaves out the negative curvature
    the softening adds for a cell whose count is above its mean, so it stays
    positive semi-definite."""
    n, p = X.shape
    grad[:] = 0.0
    hess[:, :] = 0.0
    nll = 0.0
    soft = floored and tau > 0.0
    for i in range(n):
        eta = offset[i]
        for k in range(p):
            eta += X[i, k] * beta[k]
        held = floored and not soft and eta < log_min_mu
        if held:
            eta = log_min_mu
        slope = bend = 0.0
        if soft:  # the softened mean's log, and its first two derivatives in eta
            z = (eta - log_min_mu) / tau
            e = math.exp(-abs(z))
            slope = 1.0 / (1.0 + e) if z > 0.0 else e / (1.0 + e)
            bend = slope * (1.0 - slope) / tau
            eta = log_min_mu + tau * (max(z, 0.0) + math.log1p(e))
        mu = math.exp(eta)
        # log(mu + size), mu / (mu + size) and size / (mu + size), finite
        # when mu underflows or overflows.
        if eta > log_size:
            ratio = size / mu
            log_mu_size = eta + math.log1p(ratio)
            frac = 1.0 / (1.0 + ratio)
            rest = ratio * frac
        else:
            ratio = mu / size
            log_mu_size = log_size + math.log1p(ratio)
            rest = 1.0 / (1.0 + ratio)
            frac = ratio * rest
        nll += (y[i] + size) * log_mu_size - y[i] * eta
        if not held:
            w = (y[i] + size) * frac - y[i]
            h = (y[i] + size) * frac * rest
            if soft:
                h = h * slope * slope + max(w * bend, 0.0)
                w *= slope
            for k in range(p):
                grad[k] += X[i, k] * w
                for m in range(k + 1):
                    hess[k, m] += X[i, k] * X[i, m] * h
    value = nll / scale
    for k in range(p):
        grad[k] /= scale
        for m in range(k + 1):
            hess[k, m] /= scale
            hess[m, k] = hess[k, m]
        if k != shrink_index:
            value += beta[k] * beta[k] / (2.0 * no_shrink_var)
            grad[k] += beta[k] / no_shrink_var
            hess[k, k] += 1.0 / no_shrink_var
    b = beta[shrink_index]
    s2 = prior_scale * prior_scale
    value += math.log1p(b * b / s2)
    grad[shrink_index] += 2.0 * b / (s2 + b * b)
    hess[shrink_index, shrink_index] += 2.0 * (s2 - b * b) / ((s2 + b * b) * (s2 + b * b))
    return value


@nb.njit(cache=True)
def _cholesky_solve_small(A, b, L, x):
    """``x = A^-1 b`` by a Cholesky factor (into ``L``) of a small symmetric
    ``A``; ``False``, with ``x`` unset, when ``A`` is not positive definite."""
    m = A.shape[0]
    for j in range(m):
        s = A[j, j]
        for k in range(j):
            s -= L[j, k] * L[j, k]
        if not s > 0.0:
            return False
        L[j, j] = math.sqrt(s)
        for i in range(j + 1, m):
            t = A[i, j]
            for k in range(j):
                t -= L[i, k] * L[j, k]
            L[i, j] = t / L[j, j]
    for i in range(m):
        t = b[i]
        for k in range(i):
            t -= L[i, k] * x[k]
        x[i] = t / L[i, i]
    for i in range(m - 1, -1, -1):
        t = x[i]
        for k in range(i + 1, m):
            t -= L[k, i] * x[k]
        x[i] = t / L[i, i]
    return True


@nb.njit(nogil=True, cache=True)
def _cholesky_solve_stack(matrices, which, rhs):
    """``matrices[which[g]]^-1 rhs[g]`` for each ``g`` (``rhs`` is genes x k x
    m), by a Cholesky factor of each symmetric positive definite matrix; NaN
    where one is not. Called from several threads at once, where OpenBLAS
    starts threads of its own in each :func:`numpy.linalg.solve` from 100
    columns on and takes hundreds of times as long."""
    n, k, m = rhs.shape
    out = rhs.copy()
    upper = np.empty((k, k))
    for g in range(n):
        upper[:] = matrices[which[g]]
        x = out[g]
        definite = True
        for j in range(k):  # A = U'U, a row of U at a time
            if not upper[j, j] > 0.0:
                definite = False
                break
            pivot = math.sqrt(upper[j, j])
            for c in range(j, k):
                upper[j, c] /= pivot
            for i in range(j + 1, k):
                factor = upper[j, i]
                for c in range(i, k):
                    upper[i, c] -= factor * upper[j, c]
        if not definite:
            x[:] = np.nan
            continue
        for i in range(k):  # U'z = rhs
            for c in range(m):
                x[i, c] /= upper[i, i]
            for t in range(i + 1, k):
                factor = upper[i, t]
                for c in range(m):
                    x[t, c] -= factor * x[i, c]
        for i in range(k - 1, -1, -1):  # Ux = z
            for t in range(i + 1, k):
                factor = upper[i, t]
                for c in range(m):
                    x[i, c] -= factor * x[t, c]
            for c in range(m):
                x[i, c] /= upper[i, i]
    return out


@nb.njit(cache=True)
def _apeglm_scan_points(X_moved, offset_moved, beta, shrink_index, log_min_mu):
    """The values of the shrunk coefficient that :func:`_apeglm_map` scans,
    the others held at ``beta``'s, sorted and distinct: PyDESeq2's grid over
    the bounds, and the kinks, where the cells of ``X_moved`` (those the
    coefficient moves) reach the floor. Beyond ``APEGLM_SCAN_KINKS`` kinks it
    takes that many, evenly spaced in rank from the lowest to the highest,
    so that the scan's cost grows with the cells and not with their
    square."""
    n_moved, p = X_moved.shape
    bound = APEGLM_BOUND
    kinks = np.empty(n_moved)
    n_kinks = 0
    for i in range(n_moved):
        value = log_min_mu - offset_moved[i]
        for k in range(p):
            if k != shrink_index:
                value -= X_moved[i, k] * beta[k]
        value /= X_moved[i, shrink_index]
        if abs(value) < bound:
            kinks[n_kinks] = value
            n_kinks += 1
    kinks = np.unique(kinks[:n_kinks])
    n_taken = min(kinks.size, APEGLM_SCAN_KINKS)
    values = np.empty(60 + n_taken)
    for v in range(60):
        values[v] = bound if v == 59 else -bound + v * (2.0 * bound / 59.0)  # np.linspace
    for v in range(n_taken):
        values[60 + v] = kinks[v * (kinks.size - 1) // max(n_taken - 1, 1)]
    return np.unique(values)


@nb.njit(cache=True)
def _apeglm_newton(y, X, offset, beta, size, log_size, scale, floored, log_min_mu, tau, shrink_index, prior_scale,
                   no_shrink_var, max_iter, ftol):
    """Minimise :func:`_apeglm_evaluate` by Newton's method from ``beta`` (in
    the bounds), which is updated in place; returns the objective there and
    whether it converged.

    A backtracking line search keeps each step in the bounds, and where the
    Cauchy prior leaves the Hessian indefinite, the step takes the curvature
    of the prior's quadratic majorizer instead, of at most 0.5 in the shrunk
    coefficient without a floor (a floored gene's scan finds the modes a
    longer one passes). It converges when the projected
    gradient is below 1e-8, when a step lowers the objective by less than
    ``ftol`` of it, or when no step lowers it and even the full step's
    predicted decrease is below that."""
    p = X.shape[1]
    bound = APEGLM_BOUND
    grad, hess = np.empty(p), np.empty((p, p))
    trial_grad, trial_hess = np.empty(p), np.empty((p, p))
    factor = np.zeros((p, p))
    s2 = prior_scale * prior_scale
    descent, step, trial = np.empty(p), np.empty(p), np.empty(p)
    f = _apeglm_evaluate(y, X, offset, beta, size, log_size, scale, floored, log_min_mu, tau, shrink_index,
                         prior_scale, no_shrink_var, grad, hess)
    for _iteration in range(max_iter):
        largest = 0.0  # the projected gradient: none where a bound holds the coefficient
        for k in range(p):
            gk = grad[k]
            if (beta[k] <= -bound and gk > 0.0) or (beta[k] >= bound and gk < 0.0):
                gk = 0.0
            largest = max(largest, abs(gk))
        if largest <= 1e-8:
            return f, True
        for k in range(p):
            descent[k] = -grad[k]
        slope = 0.0
        found = False
        for attempt in range(2):
            if attempt == 1:
                # Beyond its scale the Cauchy prior's curvature is negative.
                # Its quadratic majorizer's, 2 / (S^2 + b^2), is not; adding
                # 4 b^2 / (S^2 + b^2)^2 swaps it in, and the Hessian is then
                # positive definite (the likelihood's is semi-definite).
                b = beta[shrink_index]
                hess[shrink_index, shrink_index] += 4.0 * b * b / ((s2 + b * b) * (s2 + b * b))
            if _cholesky_solve_small(hess, descent, factor, step):
                if attempt == 1 and not floored and abs(step[shrink_index]) > 0.5:
                    # Where the likelihood is flat (a knockout without a count)
                    # the majorizer's step is the whole way to no effect, over
                    # any mode between.
                    shorten = 0.5 / abs(step[shrink_index])
                    for k in range(p):
                        step[k] *= shorten
                slope = 0.0
                for k in range(p):
                    slope += grad[k] * step[k]
                if slope < 0.0:
                    found = True
                    break
        if not found:
            return f, False
        t = 1.0
        accepted = False
        f_trial = f
        for _halving in range(60):
            decrease = 0.0
            for k in range(p):
                trial[k] = min(max(beta[k] + t * step[k], -bound), bound)
                decrease += grad[k] * (trial[k] - beta[k])
            f_trial = _apeglm_evaluate(y, X, offset, trial, size, log_size, scale, floored, log_min_mu, tau,
                                       shrink_index, prior_scale, no_shrink_var, trial_grad, trial_hess)
            if f_trial <= f + 1e-4 * decrease:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            return f, -slope <= ftol * max(abs(f), 1.0)
        change = (f - f_trial) / max(abs(f), abs(f_trial), 1.0)
        beta[:] = trial
        f = f_trial
        grad, trial_grad = trial_grad, grad
        hess, trial_hess = trial_hess, hess
        if change <= ftol:
            return f, True
    return f, False


@nb.njit(cache=True)
def _apeglm_near_floor(X, offset, beta, log_min_mu):
    """Whether a cell's log mean at ``beta`` is within 3 of the floor's, ten
    times the widest softening: where none is, a softened floor changes
    nothing."""
    for i in range(X.shape[0]):
        eta = offset[i]
        for k in range(X.shape[1]):
            eta += X[i, k] * beta[k]
        if abs(eta - log_min_mu) < 3.0:
            return True
    return False


@nb.njit(cache=True)
def _apeglm_top(X, offset, beta, rows):
    """The largest log mean at ``beta`` of the cells ``rows``."""
    top = -np.inf
    for i in rows:
        eta = offset[i]
        for k in range(X.shape[1]):
            eta += X[i, k] * beta[k]
        top = max(top, eta)
    return top


@nb.njit(cache=True)
def _apeglm_soften(y, X, offset, beta, size, log_size, scale, log_min_mu, taus, shrink_index, prior_scale,
                   no_shrink_var, max_iter, grad, hess):
    """Newton's method from ``beta`` (updated in place) on the floor softened
    over each of ``taus`` of the log mean in turn (:func:`_apeglm_evaluate`);
    returns the objective at its end with the floor hard."""
    for tau in taus:
        _apeglm_newton(y, X, offset, beta, size, log_size, scale, True, log_min_mu, tau, shrink_index, prior_scale,
                       no_shrink_var, max_iter, 1e-12)
    return _apeglm_evaluate(y, X, offset, beta, size, log_size, scale, True, log_min_mu, 0.0, shrink_index,
                            prior_scale, no_shrink_var, grad, hess)


@nb.njit(cache=True)
def _apeglm_line(y, X, offset, rows, held, index, compensate, size, log_size, scale, log_min_mu, shrink_index,
                 prior_scale, no_shrink_var, max_iter, ftol, taus, best, f_best, converged):
    """A floored gene's objective along coefficient ``index`` through
    ``held`` -- with ``compensate``, the shrunk coefficient moving the other
    way, so that a cell whose two coefficients are equal stays -- scanned
    over the values :func:`_apeglm_scan_points` gives for the cells
    ``rows``, those the line moves (only they change the objective along
    it); then Newton's method from the lowest point of each of the scan's
    two lowest basins, and where that run ends near the floor, again from
    that point on the floor softened over ``taus`` (cells that share a size
    factor reach the floor at one kink, which a plain step cannot follow:
    they leave the floor at once). Returns the lowest of ``best`` (objective
    ``f_best``, convergence ``converged``) and these ends, with its
    objective and convergence; a softened end keeps ``converged``."""
    p = X.shape[1]
    grad, hess = np.empty(p), np.empty((p, p))
    X_rows, offset_rows, y_rows = X[rows], offset[rows], y[rows]
    values = _apeglm_scan_points(X_rows, offset_rows, held, index, log_min_mu)
    n_values = values.size
    scan = np.empty(n_values)
    bound = APEGLM_BOUND
    trial = held.copy()
    for v in range(n_values):
        trial[index] = values[v]
        if compensate:
            trial[shrink_index] = min(max(held[shrink_index] - (values[v] - held[index]), -bound), bound)
        scan[v] = _apeglm_evaluate(y_rows, X_rows, offset_rows, trial, size, log_size, scale, True, log_min_mu, 0.0,
                                   shrink_index, prior_scale, no_shrink_var, grad, hess)
    first = second = -1
    for v in range(n_values):
        if (v == 0 or scan[v] <= scan[v - 1]) and (v == n_values - 1 or scan[v] <= scan[v + 1]):
            if first < 0 or scan[v] < scan[first]:
                first, second = v, first
            elif second < 0 or scan[v] < scan[second]:
                second = v
    for v in (first, second):
        if v < 0:
            continue
        point = held.copy()
        point[index] = values[v]
        if compensate:
            point[shrink_index] = min(max(held[shrink_index] - (values[v] - held[index]), -bound), bound)
        trial = point.copy()
        f_trial, trial_converged = _apeglm_newton(y, X, offset, trial, size, log_size, scale, True, log_min_mu, 0.0,
                                                  shrink_index, prior_scale, no_shrink_var, max_iter, ftol)
        if f_trial < f_best:
            best, f_best, converged = trial, f_trial, trial_converged
        if _apeglm_near_floor(X, offset, trial, log_min_mu):
            softened = point.copy()
            f_trial = _apeglm_soften(y, X, offset, softened, size, log_size, scale, log_min_mu, taus, shrink_index,
                                     prior_scale, no_shrink_var, max_iter, grad, hess)
            if f_trial < f_best:
                best, f_best = softened, f_trial
    return best, f_best, converged


@nb.njit(cache=True)
def _apeglm_plateau(y, X, offset, size, log_size, scale, log_min_mu, shrink_index, prior_scale, no_shrink_var,
                    max_iter, ftol, cells, moved, unmoved, by_intercept, by_intercept_alone, best, f_best,
                    converged):
    """A floored gene's runs with min_mu above every size factor, where the
    floor holds every cell at no effect, inside a plateau where the
    likelihood is flat: a run that ends on it stays, and no effect, the
    priors' minimum there, is a mode of its own. No effect is compared with
    ``best`` (objective ``f_best``, convergence ``converged``), and where the
    result then holds every cell at the floor, a lower mode has cells off
    it: one group's at their own optimum and the other's held, or both
    moving as one. So Newton's method runs on the floor softened over 1e-5
    and then 1e-7 from the plateau's edge along the intercept (raised until
    the first of ``cells``, all of them, reaches the floor), and
    :func:`_apeglm_line` scans three lines: the intercept through the
    result, over the cells ``by_intercept``; and through the plateau's
    corner (the intercept raised until the first of the cells ``unmoved``,
    those the shrunk coefficient does not move, reaches the floor, then the
    shrunk coefficient until the first of the cells ``moved`` does) the
    shrunk coefficient, over ``moved``, and the intercept with the shrunk
    coefficient moving the other way, over ``by_intercept_alone``. Their
    softened runs start at 1e-5, as a mode within 1e-3 of the edge or
    corner shows only on a narrow softening. Returns the lowest of these,
    with its objective and convergence."""
    p = X.shape[1]
    grad, hess = np.empty(p), np.empty((p, p))
    bound = APEGLM_BOUND
    zero = np.zeros(p)
    f_zero = _apeglm_evaluate(y, X, offset, zero, size, log_size, scale, True, log_min_mu, 0.0, shrink_index,
                              prior_scale, no_shrink_var, grad, hess)
    if f_zero < f_best:
        best, f_best, converged = zero, f_zero, True  # its gradient is 0
    if _apeglm_top(X, offset, best, cells) < log_min_mu and moved.size > 0 and unmoved.size > 0:
        plateau, edge, corner = best.copy(), best.copy(), best.copy()
        edge[0] = min(max(edge[0] + log_min_mu - _apeglm_top(X, offset, edge, cells), -bound), bound)
        f_edge = _apeglm_soften(y, X, offset, edge, size, log_size, scale, log_min_mu, (1e-5, 1e-7), shrink_index,
                                prior_scale, no_shrink_var, max_iter, grad, hess)
        if f_edge < f_best:
            best, f_best = edge, f_edge
        corner[0] = min(max(corner[0] + log_min_mu - _apeglm_top(X, offset, corner, unmoved), -bound), bound)
        corner[shrink_index] = min(max(corner[shrink_index] + log_min_mu - _apeglm_top(X, offset, corner, moved),
                                       -bound), bound)
        for line in range(3):
            held = plateau if line == 0 else corner
            rows = by_intercept if line == 0 else moved if line == 1 else by_intercept_alone
            index = shrink_index if line == 1 else 0
            best, f_best, converged = _apeglm_line(y, X, offset, rows, held, index, line == 2, size, log_size,
                                                   scale, log_min_mu, shrink_index, prior_scale, no_shrink_var,
                                                   max_iter, ftol, (1e-5, 1e-7), best, f_best, converged)
    return best, f_best, converged


@nb.njit(cache=True)
def _apeglm_from_mle(y, X, offset, start, size, log_size, scale, shrink_index, prior_scale, no_shrink_var, max_iter,
                     ftol, best, f_best):
    """The lower of ``best`` (objective ``f_best``), a mode within the prior's
    scale, and the mode an unfloored gene's run reaches from the likelihood's
    maximum, with its objective. A mode beyond the scale lies between that
    maximum and no effect, so a run from the maximum meets it, but one from a
    ``start`` short of it, an MLE fitted with a mean floor, can miss it. Where
    ``start`` is the maximum (a Newton step would lower the objective by less
    than 1e-4), ``best`` came from there and is returned."""
    p = X.shape[1]
    grad, hess, factor, step = np.empty(p), np.empty((p, p)), np.zeros((p, p)), np.empty(p)
    flat = 1e75  # a Cauchy prior this wide adds nothing, and its square's square is finite
    _apeglm_evaluate(y, X, offset, start, size, log_size, scale, False, -np.inf, 0.0, shrink_index, flat,
                     no_shrink_var, grad, hess)
    if _cholesky_solve_small(hess, grad, factor, step):
        decrease = 0.0
        for k in range(p):
            decrease += 0.5 * grad[k] * step[k]
        if decrease < 1e-4:
            return best, f_best
    other = start.copy()
    for width in (flat, prior_scale):
        f_other, converged = _apeglm_newton(y, X, offset, other, size, log_size, scale, False, -np.inf, 0.0,
                                            shrink_index, width, no_shrink_var, max_iter, ftol)
    if converged and f_other < f_best:
        return other, f_other
    return best, f_best


@nb.njit(parallel=True, cache=True)
def _apeglm_map(counts, X, offset, dispersion, beta_init, mle_se, prior_scale, no_shrink_scale, shrink_index,
                max_iter, min_mu):
    """apeGLM's MAP coefficients (params x genes), the shrunk coefficient's
    standard error and convergence, for each column of ``counts`` (cells x
    genes), one gene per thread.

    The objective, bounds, skips and grid fallback are those of PyDESeq2's
    ``nbinomGLM``. :func:`_apeglm_newton` runs from the MLE ``beta_init``.
    The Cauchy prior can leave a second mode near no effect: where the shrunk
    coefficient is within the prior's scale, the objective is convex and has
    one minimum, so when the run ends outside it or does not converge, a
    second run starts from no effect, and the lower end is the MAP. When it
    ends within the scale and ``beta_init`` is not the unfloored
    likelihood's maximum, as an MLE fitted with a mean floor is not, the
    second run starts from that maximum (:func:`_apeglm_from_mle`).

    A mean floor (``min_mu``) puts a kink in the likelihood wherever a cell's
    mean reaches it, and the posterior can then have modes on kinks, and
    between them away from both starts. A floored gene runs from both
    starts; then the objective is scanned along the shrunk coefficient, the
    others held, over PyDESeq2's grid and the kinks of the cells that
    coefficient moves, at most 200 of them (:func:`_apeglm_scan_points`), so
    that the scan's cost grows with the cells, and Newton's method runs
    again from the lowest point of each of the scan's two lowest basins.
    Newton's method then runs on the floor softened (:func:`_apeglm_evaluate`)
    over 1e-3, 1e-5 and then 1e-7 of the log mean, where it converges along
    a kink instead of zigzagging across it; each such run is made only
    where the run it repeats or continues ended with a cell's log mean
    within 3 of the floor's (ten times the widest softening). It runs so
    first from each basin's lowest point again, as cells that share a size
    factor reach the floor at one kink, which a plain step cannot follow.
    Then from the lowest end so far, to polish it; from there it also runs
    over 0.3 of the log mean, which smooths away the shallow modes between
    nearby kinks, following the minimum as the softening narrows to 1e-7.
    Last from where the start run that ended higher stopped, as it can stop
    on a kink that leads down to the mode while the other ends lower: it
    comes after both runs from the lowest end, so that it replaces their
    result only where it ends lower still, and never moves where they
    start.

    With min_mu above every size factor, the floor holds every cell at no
    effect, inside a plateau where the likelihood is flat: a run that ends
    on it stays, and no effect, the priors' minimum there, is a mode of its
    own, which the runs can miss. So no effect is compared too, and where
    the result then holds every cell at the floor, Newton's method runs on
    the floor softened over 1e-5 and then 1e-7 from the plateau's edge
    along the intercept (raised until the first cell reaches the floor),
    and the objective is scanned as along the shrunk coefficient above,
    along three lines: the intercept through the result, and through the
    plateau's corner (the intercept raised until the first cell the shrunk
    coefficient does not move reaches the floor, then the shrunk
    coefficient until the first cell it moves does) the shrunk coefficient,
    and the intercept with the shrunk coefficient moving the other way,
    their softened runs also starting at 1e-5. These come last too, and the
    lowest objective of all is the MAP.

    Outside the plateau's runs, nothing searches the other coefficients
    beyond the minimum nearby, so a lower mode that only moving them reaches
    can still be missed, a few kinks away along the intercept, or, for a
    gene of few counts, from the edge of the plateau where the floor holds
    every cell. In simulated refits of two groups at min_mu 0.5, that was 19
    of 3,600 genes whose log size factors have a standard deviation of 0.1
    to 0.3 (20 to 56 control and 16 to 40 perturbed cells, prior scale 0.1),
    a third or more of their cells at the floor at the mode, by up to 0.4 in
    the objective and 0.03 in the fold change; and 2 of 23,200 with one size
    factor (min_mu 0.1 to 1), by under 0.002 in the objective. With min_mu
    below the largest size factor, a result that holds every cell at the
    floor is at the plateau's edge, with a fold change near 0, and it stays
    there when a lower mode lies off the plateau: at least 115 of 36,000
    random refits of genes of few counts (base means 0.1 to 3, 2 to 100
    control and 5 to 100 perturbed cells, min_mu 0.1 to 1), by up to 0.5 in
    the objective and 0.6 in the fold change, and 5 of 10,400 refits of
    simulated screens' genes of median mean 0.3 or 1 (min_mu 0.5), by up to
    0.16 in the fold change. The plateau's runs reach these, but a quarter
    or more of such genes end at the edge, where the runs would more than
    double their cost. With min_mu above every size factor (2 to 10, the log
    size factors' standard deviation 0 to 0.5), 31 of 23,095 simulated
    refits missed, and 1 of 3,592 more with one size factor: 27 a mode a few
    kinks away, by up to 11 in the objective (5 control cells at the floor,
    the runs at a fold change near 0 under a narrow prior), and 5 a mode
    beside the plateau that none of its runs reach, by under 0.05, one of
    them left at no effect.

    A gene whose MAP did not converge keeps the better of it and its start,
    then takes the best shrunk coefficient on a grid over the bounds. The
    standard error is the shrunk coefficient's in the inverse of the Hessian
    at the MAP without the floor -- the observed information plus the
    priors' curvature, as PyDESeq2's -- and NaN where that Hessian is not
    positive definite, as it can be at a grid result or a mode the floor
    holds. A gene skipped (a dispersion or start that is not finite, or a
    near-Poisson dispersion with a small fold change) keeps ``beta_init``
    and ``mle_se``."""
    n, p = X.shape
    n_genes = counts.shape[1]
    beta_out = beta_init.copy()
    se_out = mle_se.copy()
    converged_out = np.zeros(n_genes, dtype=np.bool_)
    no_shrink_var = no_shrink_scale * no_shrink_scale
    floored = min_mu > 0.0
    log_min_mu = math.log(min_mu) if floored else -np.inf
    bound = APEGLM_BOUND
    # Newton's method converges quadratically on the smooth objective, so a
    # tight tolerance costs an iteration; the floor leaves kinks, where it
    # converges linearly, and stops at L-BFGS-B's.
    ftol = 1e-8 if floored else 1e-12
    # The cells the shrunk coefficient moves and those it does not, those the
    # intercept moves, and those it moves where the shrunk coefficient moves
    # the other way: along a line, only the cells it moves change the objective.
    cells = np.arange(n)
    zero_held = floored and _apeglm_top(X, offset, np.zeros(p), cells) < log_min_mu  # every cell at the floor at 0
    moved = np.flatnonzero(X[:, shrink_index] != 0.0)
    unmoved = np.flatnonzero(X[:, shrink_index] == 0.0)
    by_intercept = np.flatnonzero(X[:, 0] != 0.0)
    by_intercept_alone = np.flatnonzero(X[:, 0] != X[:, shrink_index])
    for g in nb.prange(n_genes):
        disp = dispersion[g]
        start = beta_init[:, g].copy()
        usable = np.isfinite(disp) and disp > 0.0
        for k in range(p):
            usable = usable and np.isfinite(start[k])
        if not usable:
            continue
        if disp < 0.01 and abs(start[shrink_index]) < 1.0:
            # Near-Poisson with a small fold change: the likelihood is too
            # flat to refit, and the MLE stands.
            converged_out[g] = True
            continue
        y = np.empty(n)
        total = 0.0
        for i in range(n):
            y[i] = counts[i, g]
            total += y[i]
        size = 1.0 / disp
        log_size = math.log(size)
        scale = max(1.0, total / 1e6)
        best = np.empty(p)
        for k in range(p):
            best[k] = min(max(start[k], -bound), bound)
        f_best, converged = _apeglm_newton(y, X, offset, best, size, log_size, scale, floored, log_min_mu, 0.0,
                                           shrink_index, prior_scale, no_shrink_var, max_iter, ftol)
        higher = best  # where the start run that ended higher stopped
        if floored or not converged or abs(best[shrink_index]) > prior_scale:
            other = np.empty(p)
            for k in range(p):
                other[k] = min(max(start[k], -bound), bound)
            other[shrink_index] = 0.0
            f_other, other_converged = _apeglm_newton(y, X, offset, other, size, log_size, scale, floored,
                                                      log_min_mu, 0.0, shrink_index, prior_scale, no_shrink_var,
                                                      max_iter, ftol)
            if f_other < f_best:
                best, f_best, converged = other, f_other, other_converged
            else:
                higher = other
        else:
            best, f_best = _apeglm_from_mle(y, X, offset, start, size, log_size, scale, shrink_index, prior_scale,
                                            no_shrink_var, max_iter, ftol, best, f_best)
        if floored:
            grad, hess = np.empty(p), np.empty((p, p))
            # The objective along the shrunk coefficient, the others held.
            best, f_best, converged = _apeglm_line(y, X, offset, moved, best.copy(), shrink_index, False, size,
                                                   log_size, scale, log_min_mu, shrink_index, prior_scale,
                                                   no_shrink_var, max_iter, ftol, (1e-3, 1e-5, 1e-7), best, f_best,
                                                   converged)
            # The lowest end, polished on the floor softened a little, and
            # followed down from the floor softened over many kinks.
            if _apeglm_near_floor(X, offset, best, log_min_mu):
                polished, followed = best.copy(), best.copy()
                f_polished = _apeglm_soften(y, X, offset, polished, size, log_size, scale, log_min_mu,
                                            (1e-3, 1e-5, 1e-7), shrink_index, prior_scale, no_shrink_var, max_iter,
                                            grad, hess)
                f_followed = _apeglm_soften(y, X, offset, followed, size, log_size, scale, log_min_mu,
                                            (0.3, 0.1, 0.03, 0.01, 0.003, 1e-3, 1e-5, 1e-7), shrink_index,
                                            prior_scale, no_shrink_var, max_iter, grad, hess)
                if f_polished < f_best:
                    best, f_best = polished, f_polished
                if f_followed < f_best:
                    best, f_best = followed, f_followed
            # The start run that ended higher, softened over 1e-3, 1e-5 and
            # 1e-7 from where it stopped: it can stop on a kink that leads
            # down to the mode while the other run ends lower, away from it.
            # It runs last, so that it replaces the result only where it ends
            # lower still: run before the polish and follow, it could end a
            # little below the lowest end and move their start away from the
            # mode they reach.
            if _apeglm_near_floor(X, offset, higher, log_min_mu):
                softened = higher.copy()
                f_trial = _apeglm_soften(y, X, offset, softened, size, log_size, scale, log_min_mu, (1e-3, 1e-5, 1e-7),
                                         shrink_index, prior_scale, no_shrink_var, max_iter, grad, hess)
                if f_trial < f_best:
                    best, f_best = softened, f_trial
            # With min_mu above every size factor, the plateau's runs, last
            # too, so that they replace the result only where they end lower.
            # Below the largest size factor, a result on the plateau is at its
            # edge, common for a gene of few counts, where these runs would
            # more than double its cost and seldom end lower. (In a function
            # of their own: inline, they made unfloored refits slower.)
            if zero_held:
                best, f_best, converged = _apeglm_plateau(y, X, offset, size, log_size, scale, log_min_mu,
                                                          shrink_index, prior_scale, no_shrink_var, max_iter, ftol,
                                                          cells, moved, unmoved, by_intercept, by_intercept_alone,
                                                          best, f_best, converged)
        if not converged:
            grad, hess = np.empty(p), np.empty((p, p))
            f_start = _apeglm_evaluate(y, X, offset, start, size, log_size, scale, floored, log_min_mu, 0.0,
                                       shrink_index, prior_scale, no_shrink_var, grad, hess)
            if not f_best < f_start:
                best, f_best = start.copy(), f_start
            # Grid fallback over the shrunk coefficient, the others held.
            trial = best.copy()
            for v in range(60):
                trial[shrink_index] = bound if v == 59 else -bound + v * (2.0 * bound / 59.0)  # np.linspace
                f_trial = _apeglm_evaluate(y, X, offset, trial, size, log_size, scale, floored, log_min_mu, 0.0,
                                           shrink_index, prior_scale, no_shrink_var, grad, hess)
                if f_trial < f_best:
                    f_best = f_trial
                    best[:] = trial
            converged = True
        # The standard error: from the Hessian without the floor, the observed
        # information plus the priors' curvature, as PyDESeq2's. It is positive
        # semi-definite at a minimum of the unfloored objective; where it is
        # not positive definite, the posterior has no normal approximation.
        hess = np.zeros((p, p))
        for i in range(n):
            eta = offset[i]
            for k in range(p):
                eta += X[i, k] * best[k]
            # (y + size) mu size / (mu + size)^2, finite when mu underflows or overflows
            ratio = math.exp(log_size - eta) if eta > log_size else math.exp(eta - log_size)
            w = (y[i] + size) * ratio / ((1.0 + ratio) * (1.0 + ratio))
            for k in range(p):
                for m in range(k + 1):
                    hess[k, m] += X[i, k] * X[i, m] * w
        for k in range(p):
            for m in range(k + 1):
                hess[k, m] /= scale
                hess[m, k] = hess[k, m]
            if k != shrink_index:
                hess[k, k] += 1.0 / no_shrink_var
        b = best[shrink_index]
        s2 = prior_scale * prior_scale
        hess[shrink_index, shrink_index] += 2.0 * (s2 - b * b) / ((s2 + b * b) * (s2 + b * b))
        unit, column, factor = np.zeros(p), np.empty(p), np.zeros((p, p))
        unit[shrink_index] = 1.0
        if _cholesky_solve_small(hess, unit, factor, column) and column[shrink_index] > 0.0:
            se_out[g] = math.sqrt(column[shrink_index])
        else:
            se_out[g] = np.nan
        for k in range(p):
            beta_out[k, g] = best[k]
        converged_out[g] = converged
    return beta_out, se_out, converged_out
