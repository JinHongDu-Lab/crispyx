"""Dimension reduction module for crispyx.

Streaming PCA, and neighbor and UMAP computation on the PCA embedding,
following Scanpy-style API patterns.

PCA's peak memory is :func:`_pca_peak_bytes`; every step's is in the docs'
memory model (docs/large_data.rst, ``memory-model``).
"""

from __future__ import annotations

import functools
import logging
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset
from scipy import sparse
from scipy.linalg import eigh
from scipy.linalg.blas import dsymv, dsyrk
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh

from .._core import budget as _memory
from .._core import messages as _messages
from .._core.budget import _given_limit_bytes, _resolve_memory_limit_bytes
from .._core.checkpoint import _create_progress_context
from ..io.backed import AnnData as CrispyxAnnData
from ..io.backed import (
    _check_results_writable,
    _results_open_elsewhere,
    read_backed,
    resolve_path_to_update,
)
from ..io.files import _kept_fresh, _sweep_stale_scratch_copies, partial_name
from ..io.h5 import (
    _close_wrappers_on,
    _h5_index_length,
    _swap_dataframe,
    load_obs,
    load_var,
    write_obs_columns,
    write_obsm_to_h5ad,
    write_obsp_to_h5ad,
    write_uns_dict_to_h5ad,
    write_varm_to_h5ad,
)
from ..io.stream import iter_matrix_chunks

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import anndata as AnnData

PCA_METHODS = ("covariance", "incremental")

#: Share of the memory budget PCA plans to use: the process holds other
#: things, and the formulas below are fitted, not exact.
_PCA_BUDGET_FRACTION = 0.5
#: Fixed peak above the pre-call size, measured: HDF5 buffers and read blocks.
_PCA_OVERHEAD_BYTES = 64e6


def _pca_peak_bytes(
    method: str, n_vars: int, n_comps: int, chunk_size: int, n_obs_in_memory: int = 0,
    read_row_bytes: float = 0.0,
) -> float:
    """Peak bytes PCA holds above the process's size before the call: the
    method's fixed state, one chunk's working set, a fixed overhead (HDF5
    buffers, read blocks) and, when they are returned rather than written to
    the file, the scores.

    Fitted to peak resident memory measured on a Linux server, 50,000 and
    200,000 cells x 2,000-10,000 genes, chunks of 512 and 2,048: the formula
    is at most 6% below a measurement and up to 45% above (most at 2,000
    genes, 512-cell chunks, where the fixed overhead dominates);
    docs/large_data.rst, ``memory-model``.
    The covariance working set is the read block and its float64 dense copy;
    the incremental one adds IncrementalPCA's stacked matrix and SVD.
    ``read_row_bytes`` is one input row at full width, read before the genes
    are subset (pass it when PCA uses a subset of the genes): the read block
    and scipy's column selection hold about three copies of it, fitted to a
    2-million-cell genome-wide screen (0.69 GB predicted, 0.71 GB measured).
    """
    scores = 4.0 * n_obs_in_memory * n_comps + 3.0 * read_row_bytes * chunk_size
    if method == "covariance":
        return 8.0 * n_vars * n_vars + 16.0 * chunk_size * n_vars + _PCA_OVERHEAD_BYTES + scores
    rows = chunk_size + n_comps
    return 50.0 * rows * n_vars + 32.0 * rows * rows + _PCA_OVERHEAD_BYTES + scores


def _pca_chunk_size(
    n_vars: int,
    n_comps: int = 50,
    *,
    n_obs_in_memory: int = 0,
    read_row_bytes: float = 0.0,
    method: str = "auto",
    memory_limit_gb: float | None = None,
    min_chunk: int = 256,
    max_chunk: int = 4096,
) -> tuple[int, str]:
    """Chunk size and method for :func:`~crispyx.pp.pca` within ``memory_limit_gb``.

    ``auto`` takes the exact covariance method whenever its peak at
    ``min_chunk`` fits in half the budget, and IncrementalPCA (approximate
    and slower) only when it does not. The chunk is
    ``max_chunk`` unless its peak (:func:`_pca_peak_bytes`) exceeds half the
    budget, then the largest that fits: on any machine with the memory, the
    same file gets the same chunk, and so the same IncrementalPCA result.
    crispyx's own footprint changes neither. When an explicit limit leaves
    less free now (:func:`_resolve_memory_limit_bytes`: less the footprint,
    and the job's headroom) because the job holds more (this session's
    data, or other processes in it), the choice is
    made again in half the budget less what is held: a lower chunk, and
    ``auto`` turns to IncrementalPCA when the covariance matrix no longer
    fits -- with a warning, as IncrementalPCA's result changes with its
    chunk. A method whose peak at ``min_chunk`` (for covariance, chiefly the
    matrix) exceeds all that is free raises :class:`MemoryError` rather than
    being killed partway.
    """
    if method not in ("auto", *PCA_METHODS):
        raise ValueError(f"method must be 'auto', 'covariance' or 'incremental', got {method!r}")
    # The limit as given, not less crispyx's footprint: the method and chunk
    # identify the result (the same wherever the job has the limit free).
    budget = _given_limit_bytes(memory_limit_gb)
    usable = _PCA_BUDGET_FRACTION * budget
    covariance_bytes = 8.0 * n_vars * n_vars

    def peak(chunk: int, method: str, scores: int = n_obs_in_memory) -> float:
        return _pca_peak_bytes(method, n_vars, n_comps, chunk, scores, read_row_bytes)

    def largest_chunk(room: float, method: str) -> int:
        # The peak grows monotonically with the chunk: bisect for the largest that fits.
        lo, hi = min_chunk, max_chunk
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if peak(mid, method) <= room else (lo, mid - 1)
        return lo

    def choose(room: float) -> tuple[int, str]:
        # Returned scores cost both methods the same, so they choose neither.
        chosen = method
        if method == "auto":
            chosen = "covariance" if peak(min_chunk, "covariance", 0) <= room else "incremental"
        return largest_chunk(room, chosen), chosen

    # Chosen from the limit as given, so the same file gets the same PCA.
    # When what the job holds (this session's data, or other processes in
    # the job) leaves less free now, the choice is made
    # again with the same headroom (the room less what is held): a smaller
    # chunk (the same covariance PCA, another IncrementalPCA result) and,
    # for auto, IncrementalPCA when the covariance matrix no longer fits.
    # Refused, rather than killed partway, when even the smallest chunk
    # exceeds all that is free.
    free = budget if memory_limit_gb is None else _resolve_memory_limit_bytes(memory_limit_gb, "pp.pca")
    held = 0.0 if memory_limit_gb is None else max(0.0, budget - _memory._baseline_bytes() - free)
    given = choose(usable)
    chunk, method = choose(usable - held)
    if peak(min_chunk, method) > free:
        of = "" if memory_limit_gb is None else f" of memory_limit_gb={memory_limit_gb:g}"
        # Held by this session, or by other processes in the job.
        elsewhere = ", or free memory the job holds" if held > 0 else ""
        scores = 4.0 * n_obs_in_memory * n_comps
        if scores > free:  # neither method nor the genes shrink them
            raise MemoryError(
                f"PCA's scores ({n_obs_in_memory:,} cells x {n_comps} components, {scores / 1e9:.1f} GB) "
                f"exceed the {free / 1e9:.1f} GB the process has free{of}. Run PCA on the file without "
                f"copy=True, which writes them there, ask for fewer n_comps{elsewhere}, or raise the limit."
            )
        matrix = f" (a {covariance_bytes / 1e9:.1f} GB gene x gene matrix)" if method == "covariance" else ""
        raise MemoryError(
            f"PCA with method={method!r} on {n_vars} genes needs {peak(min_chunk, method) / 1e9:.1f} GB even in "
            f"chunks of {min_chunk} cells{matrix}, over the {free / 1e9:.1f} GB the process has free{of}. "
            + ("Use method='incremental', or restrict" if method == "covariance" else "Restrict")
            + f" PCA to highly variable genes (cx.pp.highly_variable_genes, use_highly_variable=True){elsewhere}."
        )
    if (chunk, method) != given:
        message = (f"method={method!r} in chunks of {chunk} cells rather than method={given[1]!r} in chunks of "
                   f"{given[0]} that memory_limit_gb={memory_limit_gb:g} gives, as the job has only "
                   f"{free / 1e9:.1f} GB free")
        if method == "incremental":
            _messages.warn("pp.pca", message + ": IncrementalPCA's result differs from a run with the room")
        else:
            logger.info(f"PCA: {message}")
    if chunk < max_chunk:
        logger.info(f"PCA: chunk lowered to {chunk} to fit the memory budget")
    logger.info(
        f"PCA: method={method}, chunk={chunk}, peak ~{peak(chunk, method) / 1e9:.2f} GB "
        f"of a {budget / 1e9:.1f} GB budget ({n_vars} genes, {n_comps} components)"
    )
    return chunk, method


def _pca_gene_indices(var, use_highly_variable: bool) -> np.ndarray | None:
    """Columns entering PCA: the highly variable genes when asked and marked,
    else all (``None``)."""
    if use_highly_variable and "highly_variable" in var.columns:
        gene_indices = np.flatnonzero(np.asarray(var["highly_variable"], dtype=bool))
        if gene_indices.size == 0:
            raise ValueError(
                "var['highly_variable'] marks no genes: rerun cx.pp.highly_variable_genes, "
                "or pass use_highly_variable=False to use every gene."
            )
        logger.info(f"Using {gene_indices.size} highly variable genes for PCA")
        return gene_indices
    logger.info(f"Using all {len(var)} genes for PCA")
    return None


def _row_blocks(
    matrix, chunk_size: int, gene_indices: np.ndarray | None, desc: str, show_progress: bool,
) -> Iterator[tuple[slice, np.ndarray | sparse.spmatrix]]:
    """Row chunks of ``matrix`` restricted to ``gene_indices``, as read:
    sparse stays sparse, and a dense chunk may be a view of the input."""
    with _create_progress_context(matrix.shape[0], desc, bool(show_progress), unit="cells") as bar:
        for slc, block in iter_matrix_chunks(None, matrix=matrix, chunk_size=chunk_size, convert_to_dense=False):
            if gene_indices is not None:
                block = block[:, gene_indices]
            bar.update(slc.stop - slc.start)
            yield slc, block


def _dense_blocks(
    matrix, chunk_size: int, gene_indices: np.ndarray | None, *, min_rows: int = 1,
    desc: str = "", show_progress: bool = True,
) -> Iterator[tuple[slice, np.ndarray]]:
    """:func:`_row_blocks` as fresh Fortran-ordered float64 arrays, which BLAS
    ``dsyrk`` and LAPACK take without a copy and the caller may change in
    place. A final chunk shorter than ``min_rows`` is merged into the one
    before it, so IncrementalPCA sees every cell."""
    n_obs = matrix.shape[0]
    tail = n_obs % chunk_size
    # Only a short tail is held back for: the chunk before it waits to be joined.
    hold_start = n_obs - tail - chunk_size if 0 < tail < min_rows and n_obs > chunk_size else -1
    held: tuple[slice, np.ndarray] | None = None
    for slc, block in _row_blocks(matrix, chunk_size, gene_indices, desc, show_progress):
        if sparse.issparse(block):
            block = block.astype(np.float64).toarray(order="F")  # casts the non-zeros only
        else:
            block = np.array(block, dtype=np.float64, order="F", copy=True)
        if slc.start == hold_start:
            held = (slc, block)
        elif held is not None:
            yield slice(held[0].start, slc.stop), np.asfortranarray(np.vstack([held[1], block]))
            held = None
        else:
            yield slc, block


#: Lanczos finds the leading eigenpairs once there are more than this many
#: genes per component; below, both solvers take milliseconds.
_LANCZOS_MIN_GENES_PER_COMPONENT = 4


def _leading_eigenpairs(upper: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` largest eigenvalues, largest first, and their eigenvectors
    of the symmetric matrix whose upper triangle is ``upper`` (its lower
    triangle is not read; ``upper`` may be overwritten).

    LAPACK's ``eigh`` reduces the whole matrix to tridiagonal form, O(g³)
    however few pairs are wanted. Lanczos (ARPACK's ``eigsh``) needs only
    products with the matrix, here BLAS ``dsymv`` on the upper triangle,
    O(g²) each: the top 50 of 19,568 genes in 1.6 s rather than 95.

    From one start vector, Lanczos finds a repeated eigenvalue only as many
    times as rounding seeds its copies, and returns a smaller eigenvalue in
    place of a copy it misses, without an error. So its result is checked:
    the largest eigenvalue of the matrix deflated by the vectors found,
    ``(I - VVᵀ) A (I - VVᵀ)`` (Lanczos for one eigenvalue), must not exceed
    the smallest found beyond rounding. The check adds 40-60% to the solve
    (2,000 to 19,568 genes of Adamson's screen); with it, Lanczos is 3.3x
    as fast as ``eigh`` on that screen's 2,000 most variable genes and 5.4x
    on 5,000, and on pure noise, whose eigenvalues crowd the cut-off, 0.7x
    at 2,000 genes, 1.5x at 5,000 and 3.5x at 10,000. ``eigh`` gives the
    result when the check fails, for small matrices, and when ARPACK fails:
    it does not converge, or the matrix is zero (every gene constant) and
    its start vector is lost. Either way the eigenvalues are exact to
    rounding. The start vectors are fixed, but threaded BLAS can round a
    product differently from run to run, so two runs agree to rounding, not
    to the bit (a repeated eigenvalue's vectors only in the space they span).
    """
    n = upper.shape[0]
    if n > _LANCZOS_MIN_GENES_PER_COMPONENT * k:

        def product(x):
            return dsymv(1.0, upper, x.ravel(), lower=0)

        def deflated(x):
            x = x.ravel() - vectors @ (vectors.T @ x.ravel())
            y = product(x)
            return y - vectors @ (vectors.T @ y)

        try:
            values, vectors = eigsh(LinearOperator((n, n), matvec=product, dtype=np.float64), k=k, which="LA",
                                    tol=0, v0=np.random.default_rng(0).standard_normal(n))
            # A start vector of its own: the first one's part in a repeated
            # eigenvalue's space is among the vectors found, so it would have
            # none in the copies missed.
            rest = eigsh(LinearOperator((n, n), matvec=deflated, dtype=np.float64), k=1, which="LA", tol=0,
                         v0=np.random.default_rng(1).standard_normal(n), return_eigenvectors=False)[0]
        except ArpackError:  # ArpackNoConvergence included
            pass
        else:
            if rest <= values.min() + n * np.finfo(np.float64).eps * np.abs(values).max():
                order = np.argsort(values)[::-1]
                return values[order], vectors[:, order]
    values, vectors = eigh(upper, lower=False, overwrite_a=True, check_finite=False, subset_by_index=[n - k, n - 1])
    return values[::-1], vectors[:, ::-1]


def _fit_covariance(blocks, n_obs: int, n_vars: int, n_comps: int) -> dict:
    """Exact PCA from the gene x gene covariance, accumulated in place.

    Each chunk is shifted by the first chunk's column means, so ``E[x²] -
    E[x]²`` does not cancel for genes whose mean dwarfs their spread, and
    ``dsyrk`` adds its ``Xᵀ X`` into the upper triangle of one Fortran-ordered
    float64 matrix. That is centred on the remaining mean shift in column
    blocks, and its leading eigenpairs found in place
    (:func:`_leading_eigenpairs`): one g x g array in all.
    """
    xtx = np.zeros((n_vars, n_vars), dtype=np.float64, order="F")
    sums = np.zeros(n_vars, dtype=np.float64)
    shift = None
    for _, block in blocks:
        if shift is None:
            shift = block.mean(axis=0)
        block -= shift
        sums += block.sum(axis=0)
        xtx = dsyrk(1.0, block, beta=1.0, c=xtx, trans=1, lower=0, overwrite_c=1)
    offset = sums / n_obs
    xtx /= n_obs
    step = max(1, (1 << 21) // max(n_vars, 1))  # 16 MB of outer product at a time
    for j in range(0, n_vars, step):
        xtx[:, j:j + step] -= np.outer(offset, offset[j:j + step])
    total_variance = float(np.trace(xtx))
    eigenvalues, eigenvectors = _leading_eigenpairs(xtx, n_comps)
    del xtx
    return {
        "mean": shift + offset,
        "components": np.ascontiguousarray(eigenvectors.T),
        # Sample variance (n - 1), as IncrementalPCA, scikit-learn and Scanpy report.
        "variance": eigenvalues * (n_obs / max(n_obs - 1, 1)),
        "variance_ratio": eigenvalues / total_variance,
    }


def _fit_incremental(blocks, n_comps: int) -> dict:
    """Approximate PCA with scikit-learn's IncrementalPCA, a chunk at a time."""
    from sklearn.decomposition import IncrementalPCA

    ipca = IncrementalPCA(n_components=n_comps, copy=False)  # each block is a fresh copy
    for _, block in blocks:
        ipca.partial_fit(block)
    return {
        "mean": ipca.mean_,
        "components": ipca.components_,
        "variance": ipca.explained_variance_,
        "variance_ratio": ipca.explained_variance_ratio_,
        "noise_variance": ipca.noise_variance_,
    }


def _fit_pca(
    matrix, method: str, n_comps: int, chunk_size: int, gene_indices: np.ndarray | None,
    show_progress: bool,
) -> dict:
    n_obs = matrix.shape[0]
    n_vars = matrix.shape[1] if gene_indices is None else gene_indices.size
    if method == "covariance":
        blocks = _dense_blocks(matrix, chunk_size, gene_indices, desc="Computing covariance", show_progress=show_progress)
        fit = _fit_covariance(blocks, n_obs, n_vars, n_comps)
    else:
        blocks = _dense_blocks(
            matrix, max(chunk_size, n_comps), gene_indices, min_rows=n_comps,
            desc="Learning PCA", show_progress=show_progress,
        )
        fit = _fit_incremental(blocks, n_comps)
    # scikit-learn's sign convention: each component's largest loading is
    # positive, whatever sign LAPACK returned. An empty u, as u=None needs
    # scikit-learn 1.5 and crispyx supports 1.0.
    from sklearn.utils.extmath import svd_flip

    components = np.array(fit["components"], dtype=np.float64)
    _, fit["components"] = svd_flip(np.empty((0, components.shape[0])), components, u_based_decision=False)
    return fit


def _project(matrix, fit: dict, chunk_size: int, gene_indices: np.ndarray | None, out, show_progress: bool) -> None:
    """Write each chunk's scores ``(x - mean) @ componentsᵀ`` into ``out``, an
    array or an HDF5 dataset of shape (n_obs, n_comps), as
    ``x @ componentsᵀ - mean @ componentsᵀ``: a sparse chunk is multiplied as
    it is read, and the input is never changed."""
    components_t = np.ascontiguousarray(fit["components"].T)
    centre = fit["mean"] @ components_t
    for slc, block in _row_blocks(matrix, chunk_size, gene_indices, "Transforming data", show_progress):
        scores = np.asarray(block @ components_t, dtype=np.float64)
        scores -= centre
        out[slc] = scores.astype(np.float32)


def _full_pcs(fit: dict, gene_indices: np.ndarray | None, n_vars_total: int) -> np.ndarray:
    """``varm['PCs']``: the components over every gene, zero outside those used."""
    pcs = np.zeros((n_vars_total, fit["components"].shape[0]), dtype=np.float32)
    pcs[slice(None) if gene_indices is None else gene_indices, :] = fit["components"].T
    return pcs


def _pca_mean(fit: dict, gene_indices: np.ndarray | None, n_vars_total: int) -> np.ndarray:
    """``var['pca_mean']``: each gene's mean, zero outside those used, as
    ``varm['PCs']``. On the gene axis, so a subset of genes keeps it aligned."""
    mean = np.zeros(n_vars_total, dtype=np.float64)
    mean[slice(None) if gene_indices is None else gene_indices] = fit["mean"]
    return mean


def _pca_uns(fit: dict, use_highly_variable: bool, method: str, chunk: int) -> dict:
    return {
        "variance": fit["variance"],
        "variance_ratio": fit["variance_ratio"],
        "use_highly_variable": use_highly_variable,
        "method": method,
        "n_comps": int(fit["components"].shape[0]),
        "chunk_size": int(chunk),
    }


def _pca_scratch_path(path) -> Path:
    """Where the scores are written before they are copied into ``path``."""
    return partial_name(Path(path), "X_pca")


def _estimate_shape_for_pca(
    path: Path, *, n_comps: int = 50, use_highly_variable: bool = True, copy: bool = False, **_ignored,
) -> dict[str, float]:
    """What :func:`pca` adds to a file: its scores, cells x components in
    float32 (gzip makes them smaller), written to a scratch file beside it
    (``"scratch"``) and then copied in with the loadings, genes x components
    in float32, and ``var['pca_mean']`` (``"output"``). Nothing with
    ``copy``, which keeps them in memory."""
    if copy:
        return {}
    var = load_var(path)
    gene_indices = _pca_gene_indices(var, use_highly_variable)
    with h5py.File(path, "r") as f:
        n_obs = _h5_index_length(f["obs"])
    n_genes = len(var)
    k = min(n_comps, n_genes if gene_indices is None else gene_indices.size, n_obs)
    scores = 4.0 * n_obs * k
    return {"scratch": scores, "output": scores + n_genes * (4.0 * k + 8.0)}


def _check_writable(path) -> None:
    _check_results_writable(path, _pca_scratch_path(path), "PCA", "pass copy=True to get them in memory")


def _open_elsewhere(path, err: OSError) -> OSError:
    return _results_open_elsewhere(path, err, "PCA", "pass copy=True to get them in memory")


def _open_x(f: h5py.File):
    elem = f["X"]
    return sparse_dataset(elem) if isinstance(elem, h5py.Group) else elem


def _input_row_bytes(matrix) -> float:
    """Bytes of one stored row at full width: non-zeros x (value + index) for
    sparse, the row itself for dense."""
    n_obs, n_cols = matrix.shape
    if sparse.issparse(matrix):
        return matrix.nnz / max(n_obs, 1) * (matrix.data.itemsize + matrix.indices.itemsize)
    group = getattr(matrix, "group", None)
    if group is not None:  # anndata's backed sparse dataset
        data, indices = group["data"], group["indices"]
        return data.shape[0] / max(n_obs, 1) * (data.dtype.itemsize + indices.dtype.itemsize)
    return float(n_cols * np.dtype(matrix.dtype).itemsize)


def _opens_a_path(func):
    """Let ``func`` take a path as well as an AnnData: the file is opened as a
    crispyx AnnData, which ``func`` writes its results through, and closed
    when the call ends, so a call that fails does not leave it held open,
    refusing the next write to it."""

    @functools.wraps(func)
    def call(data, *args, **kwargs):
        if not isinstance(data, (str, Path)):
            return func(data, *args, **kwargs)
        opened = CrispyxAnnData(data)
        try:
            return func(opened, *args, **kwargs)
        finally:
            opened.close()

    return call


@_opens_a_path
def pca(
    data: "str | Path | AnnData",
    n_comps: int = 50,
    method: str = "auto",
    use_highly_variable: bool = True,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    random_state: int = 0,
    copy: bool = False,
    show_progress: bool = True,
) -> "AnnData" | None:
    """Compute Principal Component Analysis (PCA), streaming the cells from disk.

    On a file (a path, or a :class:`crispyx.AnnData` from
    ``cx.read_h5ad_ondisk``) the scores are
    written to ``obsm['X_pca']`` a chunk at a time, so memory grows with the
    number of cells only by the 8-byte row index of a CSR file. Each method's
    peak is in the docs' memory model (Working with large data).

    Parameters
    ----------
    data
        A path to an h5ad file or a crispyx :class:`~crispyx.AnnData`, whose
        file the results are written to, or an in-memory AnnData.
    n_comps
        Number of principal components to compute. Default 50.
    method
        - ``'auto'``: ``'covariance'`` whenever it fits in half the memory
          budget, ``'incremental'`` only when it does not. The choice depends
          on the budget; pass the method to fix it across machines.
        - ``'covariance'``: exact PCA from the gene x gene covariance (one
          ``8 g²``-byte matrix, g = genes entering PCA). Raises
          :class:`MemoryError` before the passes when its peak at the
          smallest chunk exceeds the budget.
        - ``'incremental'``: scikit-learn's IncrementalPCA, approximate,
          memory linear in the genes.
    use_highly_variable
        If True and 'highly_variable' exists in var, restrict to HVGs.
        Default True. Without HVGs, PCA runs on every gene.
    chunk_size
        Number of cells to process per chunk. If None, 4096, or the largest
        chunk whose peak fits in half the memory budget when that is smaller
        (logged; the chunk the fit used, at least ``n_comps`` for
        IncrementalPCA, is stored in ``uns['pca']['chunk_size']``). The covariance
        result does not depend on it; IncrementalPCA's does, slightly.
    memory_limit_gb
        Memory budget in GB. ``None`` detects the memory available, capped
        by the job's allocation when known (pass the job's ``--mem`` on a
        cluster that does not expose it).
    random_state
        Not used: neither method is randomized. Kept for Scanpy's signature.
    copy
        If True, load the data into memory and return a copy with the PCA
        results; otherwise modify ``data`` (or its file) in place.
    show_progress
        Show progress bars during computation. Default True.

    Returns
    -------
    AnnData | None
        If copy=True, returns modified AnnData. Otherwise modifies in place.

    Modifies data
    -------------
    obsm['X_pca']
        PCA-transformed data (n_obs × n_comps).
    varm['PCs']
        Principal components (n_vars × n_comps); zero outside the genes used.
    var['pca_mean']
        Each gene's mean, zero outside the genes used: with ``varm['PCs']``,
        what :func:`~crispyx.tl.ingest` projects other cells with.
    uns['pca']
        Dict with 'variance' (sample variance of each component),
        'variance_ratio', 'use_highly_variable', 'method', 'n_comps' and
        'chunk_size'. Components follow scikit-learn's sign convention: each
        one's largest loading is positive.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.pp.pca("normalized.h5ad", n_comps=50)  # writes obsm["X_pca"] and varm["PCs"] to the file
    """
    stream = isinstance(data, CrispyxAnnData) and not copy
    if copy:
        is_backed = isinstance(data, CrispyxAnnData) or getattr(data, "isbacked", False)
        data = data.to_memory() if is_backed else data.copy()

    var = data.var
    gene_indices = _pca_gene_indices(var, use_highly_variable)
    n_vars_total = len(var)
    n_vars = n_vars_total if gene_indices is None else gene_indices.size

    if stream:
        # Read-only for the passes (other readers may share the file, and a
        # standardized file's X is an external link to its source); opened
        # for writing only to store the results.
        path = data.path
        data.close()
        _check_writable(path)
        f = h5py.File(path, "r")
        matrix = _open_x(f)
    else:
        f = None
        matrix = data.X
    try:
        n_obs = matrix.shape[0]
        n_comps = min(n_comps, n_vars, n_obs)
        planned_chunk, selected_method = _pca_chunk_size(
            n_vars, n_comps, n_obs_in_memory=0 if stream else n_obs,
            read_row_bytes=0.0 if gene_indices is None else _input_row_bytes(matrix),
            method=method, memory_limit_gb=memory_limit_gb,
        )
        if chunk_size is None:
            chunk_size = planned_chunk
        else:
            logger.info(f"PCA: chunk_size={chunk_size} as given")
        fit = _fit_pca(matrix, selected_method, n_comps, chunk_size, gene_indices, show_progress)
        fit_chunk = min(max(chunk_size, n_comps) if selected_method == "incremental" else chunk_size, n_obs)

        if stream:
            # Scores go to a scratch file beside the output (n x k, small) and
            # are copied in, compressed chunks as they are, once complete: a
            # run killed partway leaves the output as it was.
            _sweep_stale_scratch_copies(Path(path).parent, fn_name="PCA")
            scratch = _pca_scratch_path(path)
            try:
                with _kept_fresh(scratch):
                    with h5py.File(scratch, "w") as tmp:
                        out = tmp.create_dataset(
                            "X_pca", shape=(n_obs, n_comps), dtype=np.float32,
                            chunks=(min(chunk_size, n_obs), n_comps), compression="gzip", compression_opts=4,
                        )
                        _project(matrix, fit, chunk_size, gene_indices, out, show_progress)
                        out.attrs["encoding-type"] = "array"
                        out.attrs["encoding-version"] = "0.2.0"
                    f.close()
                    var_table = load_var(path)
                    var_table["pca_mean"] = _pca_mean(fit, gene_indices, n_vars_total)
                    # One write session, after every pass: X_pca, PCs, the means and uns together.
                    try:
                        dst = h5py.File(path, "r+")
                    except OSError as err:
                        raise _open_elsewhere(path, err) from err
                    with dst, h5py.File(scratch, "r") as tmp:
                        obsm = dst.require_group("obsm")
                        if "X_pca" in obsm:
                            del obsm["X_pca"]
                        obsm.copy(tmp["X_pca"], "X_pca")
                        write_varm_to_h5ad(dst, "PCs", _full_pcs(fit, gene_indices, n_vars_total))
                        _swap_dataframe(dst, "var", var_table, unit="genes")
                        write_uns_dict_to_h5ad(
                            dst, "pca", _pca_uns(fit, use_highly_variable, selected_method, fit_chunk),
                        )
            finally:
                scratch.unlink(missing_ok=True)
        else:
            X_pca = np.empty((n_obs, n_comps), dtype=np.float32)
            _project(matrix, fit, chunk_size, gene_indices, X_pca, show_progress)
    finally:
        if f is not None and f.id.valid:
            f.close()

    explained = f"{fit['variance_ratio'].sum():.2%}"
    if stream:
        logger.info(f"PCA complete: {n_comps} components, variance explained: {explained} (written to {path})")
        return None
    data.obsm["X_pca"] = X_pca
    data.varm["PCs"] = _full_pcs(fit, gene_indices, n_vars_total)
    data.var["pca_mean"] = _pca_mean(fit, gene_indices, n_vars_total)
    data.uns["pca"] = _pca_uns(fit, use_highly_variable, selected_method, fit_chunk)
    logger.info(f"PCA complete: {n_comps} components, variance explained: {explained}")
    return data if copy else None


def _compute_connectivities_umap(knn_indices: np.ndarray, knn_distances: np.ndarray) -> sparse.csr_matrix:
    """UMAP's fuzzy simplicial set on the neighbours found, as Scanpy builds
    it (``sc.pp.neighbors(method="umap")``): each cell's distances scaled by
    its own bandwidth above its nearest neighbour's, its own entry left out,
    and the two directions joined by the fuzzy union ``A + Aᵀ − A∘Aᵀ``."""
    from umap.umap_ import fuzzy_simplicial_set

    n_obs, n_neighbors = knn_indices.shape
    connectivities, _, _ = fuzzy_simplicial_set(
        sparse.coo_matrix((n_obs, 1)), n_neighbors, None, None, knn_indices=knn_indices, knn_dists=knn_distances,
    )
    return connectivities.tocsr()


def _compute_distances_sparse(
    knn_indices: np.ndarray,
    knn_distances: np.ndarray,
    n_obs: int,
    n_neighbors: int,
) -> sparse.csr_matrix:
    """Convert KNN indices/distances to sparse distance matrix."""
    from scipy.sparse import coo_matrix
    
    rows = np.repeat(np.arange(n_obs), n_neighbors)
    cols = knn_indices.ravel()
    data = knn_distances.ravel()
    
    distances = coo_matrix((data, (rows, cols)), shape=(n_obs, n_obs))
    return distances.tocsr()


@_opens_a_path
def neighbors(
    data: "str | Path | AnnData",
    n_neighbors: int = 15,
    n_pcs: int | None = None,
    use_rep: str = "X_pca",
    metric: str = "euclidean",
    method: str = "umap",
    random_state: int = 0,
    copy: bool = False,
    show_progress: bool = True,
    key_added: str | None = None,
) -> "AnnData" | None:
    """Compute k-nearest neighbors graph from embeddings.
    
    Uses pre-computed embeddings (typically PCA) to build a KNN graph.
    The embeddings are loaded into memory for efficient distance computation.
    
    For backed data (crispyx.AnnData wrapper), results are written directly to
    the h5ad file using a close-write-reopen pattern, keeping .X on disk.
    
    Parameters
    ----------
    data
        A path, a crispyx :class:`~crispyx.AnnData` or an in-memory AnnData,
        with the embedding in ``obsm``.
    n_neighbors
        Number of neighbors in the KNN graph. Default 15.
    n_pcs
        Number of PCs to use from the embedding. If None, uses all.
    use_rep
        Key in .obsm to use for distance computation. Default 'X_pca'.
    metric
        Distance metric. Default 'euclidean'. Supports 'euclidean',
        'cosine', 'manhattan', etc.
    method
        KNN algorithm: 'umap' (uses pynndescent, fast approximate) or
        'sklearn' (exact but slower). Default 'umap'.
    random_state
        Random seed for reproducibility.
    copy
        If True, return a copy with results. Otherwise modify in place.
    show_progress
        Show progress information. Default True.
    key_added
        Store the graph under this key, as Scanpy does:
        ``uns[key_added]``, ``obsp["<key_added>_distances"]`` and
        ``obsp["<key_added>_connectivities"]``, beside any other graph in
        the file (e.g. one on batch-corrected components, see
        :func:`harmony_integrate`). ``None`` stores ``uns["neighbors"]``,
        ``obsp["distances"]`` and ``obsp["connectivities"]``.
    
    Returns
    -------
    AnnData | None
        If copy=True, returns modified AnnData. Otherwise modifies in place.
    
    Modifies data
    -------------
    obsp['distances']
        Sparse distance matrix (n_obs × n_obs).
    obsp['connectivities']
        UMAP's fuzzy simplicial set on the neighbours (n_obs × n_obs), as
        Scanpy builds it: the same connectivities for the same neighbours.
    uns['neighbors']
        Dict with parameters: n_neighbors, method, metric, use_rep.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.pp.pca("normalized.h5ad")
    >>> cx.pp.neighbors("normalized.h5ad", n_neighbors=15)  # writes obsp["connectivities"], obsp["distances"]
    """
    # Detect if this is a crispyx.AnnData wrapper (backed, with .path)
    is_crispyx_wrapper = isinstance(data, CrispyxAnnData)
    
    if copy:
        if is_crispyx_wrapper:
            data = data.to_memory()
        elif hasattr(data, 'file') and data.file is not None:
            data = data.to_memory()
        else:
            data = data.copy()
    
    # Get embeddings
    if use_rep not in data.obsm:
        raise ValueError(
            f"'{use_rep}' not found in adata.obsm. "
            f"Run cx.pp.pca() first or specify a valid use_rep. "
            f"Available keys: {list(data.obsm.keys())}"
        )
    
    if key_added == "neighbors":  # the default key, whose obsp entries have no prefix (as Scanpy reads them)
        key_added = None
    if key_added is not None and key_added in data.uns and not _is_graph(data.uns[key_added]):
        raise ValueError(
            f"key_added={key_added!r} is taken in uns by something that is not a neighbour graph, which the "
            "graph's record would replace. Give the graph its own key."
        )
    X = data.obsm[use_rep]
    
    # Load to memory if needed (backed obsm)
    if hasattr(X, 'to_memory'):
        X = X.to_memory()
    X = _in_memory(X)
    if is_crispyx_wrapper and not copy:
        # Before the search, not after it: every crispyx AnnData on the file
        # closed (each reopens on its next access), and the file writable.
        _close_wrappers_on(data.path)
        _check_results_writable(data.path, None, "pp.neighbors", "pass copy=True to get them in memory")
    
    # Subset PCs if requested
    if n_pcs is not None and n_pcs < X.shape[1]:
        X = X[:, :n_pcs]
        logger.info(f"Using first {n_pcs} components from {use_rep}")
    
    n_obs, n_dims = X.shape
    logger.info(
        f"Computing {n_neighbors}-NN graph on {n_obs} cells × {n_dims} dims "
        f"using method='{method}'"
    )
    
    # Compute KNN
    if method == "umap":
        try:
            from pynndescent import NNDescent
        except ImportError:
            raise ImportError(
                "pynndescent is required for method='umap'. "
                "Install with: pip install pynndescent"
            ) from None
        
        # Build index and query
        index = NNDescent(
            X,
            n_neighbors=n_neighbors,
            metric=metric,
            random_state=random_state,
            verbose=show_progress,
        )
        knn_indices, knn_distances = index.neighbor_graph
        
    elif method == "sklearn":
        from sklearn.neighbors import NearestNeighbors
        
        nn = NearestNeighbors(
            n_neighbors=n_neighbors,
            metric=metric,
            algorithm="auto",
        )
        nn.fit(X)
        knn_distances, knn_indices = nn.kneighbors(X)
        
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'umap' or 'sklearn'.")
    
    # Build sparse matrices
    distances = _compute_distances_sparse(knn_indices, knn_distances, n_obs, n_neighbors)
    connectivities = _compute_connectivities_umap(knn_indices, knn_distances)
    
    # Prepare uns dict
    uns_key = "neighbors" if key_added is None else key_added
    distances_key = "distances" if key_added is None else f"{key_added}_distances"
    connectivities_key = "connectivities" if key_added is None else f"{key_added}_connectivities"
    neighbors_uns = {
        "connectivities_key": connectivities_key,
        "distances_key": distances_key,
        "params": {
            "n_neighbors": n_neighbors,
            "method": method,
            "metric": metric,
            "use_rep": use_rep,
            "n_pcs": X.shape[1],  # those used: a larger n_pcs takes them all
        },
    }
    
    # Store results: use close-write-reopen for crispyx wrapper, direct for in-memory
    if is_crispyx_wrapper and not copy:
        path = data.path
        _close_wrappers_on(path)
        
        # Write results to h5ad file
        write_obsp_to_h5ad(path, distances_key, distances)
        write_obsp_to_h5ad(path, connectivities_key, connectivities)
        write_uns_dict_to_h5ad(path, uns_key, neighbors_uns)
        
        # File will be reopened lazily on next access
        logger.info(
            f"Neighbors complete: {n_neighbors} neighbors, "
            f"{connectivities.nnz} connections (written to {path})"
        )
    else:
        # In-memory AnnData: store directly
        data.obsp[distances_key] = distances
        data.obsp[connectivities_key] = connectivities
        data.uns[uns_key] = neighbors_uns
        
        logger.info(
            f"Neighbors complete: {n_neighbors} neighbors, "
            f"{connectivities.nnz} connections"
        )
    
    if copy:
        return data
    return None


@_opens_a_path
def umap(
    data: "str | Path | AnnData",
    min_dist: float = 0.5,
    spread: float = 1.0,
    n_components: int = 2,
    neighbors_key: str = "neighbors",
    random_state: int = 0,
    copy: bool = False,
    key_added: str | None = None,
    n_jobs: int | None = None,
) -> "AnnData" | None:
    """Compute UMAP embedding from pre-computed neighbor graph.
    
    Uses the neighbor graph stored in adata.obsp (computed by cx.pp.neighbors)
    to create a 2D UMAP embedding. This is memory-efficient because only the
    neighbor graph and embedding need to be in memory, not the full expression
    matrix.
    
    For backed data (crispyx.AnnData wrapper), results are written directly to
    the h5ad file using a close-write-reopen pattern, keeping .X on disk.
    
    Parameters
    ----------
    data
        A path, a crispyx :class:`~crispyx.AnnData` or an in-memory AnnData,
        with a neighbour graph from :func:`~crispyx.pp.neighbors`.
    min_dist
        The effective minimum distance between embedded points. Smaller values
        result in a more clustered embedding. Default 0.5.
    spread
        The effective scale of embedded points. In combination with min_dist
        this determines how clustered/clumped the embedding is. Default 1.0.
    n_components
        Number of UMAP dimensions. Default 2.
    neighbors_key
        Key in .uns where neighbor information is stored. Default 'neighbors'.
    random_state
        Random seed: the spectral start's noise and the layout's draws. It
        fixes the embedding only with ``n_jobs=1``; on several threads (the
        default) the layout's updates race, and two seeded runs differ.
    copy
        If True, return a copy with results. Otherwise modify in place.
    key_added
        Store the embedding in ``obsm[key_added]`` and its parameters in
        ``uns[key_added]``, as Scanpy does, beside any other embedding in
        the file; ``None`` stores ``obsm["X_umap"]`` and ``uns["umap"]``.
    n_jobs
        Threads for the layout. ``None`` (default) uses every CPU the
        process may use (its affinity mask and cgroup quota, at most
        ``NUMBA_NUM_THREADS``); ``1`` runs Scanpy's single-threaded layout.
        Threads update the layout concurrently, so a seeded run gives the
        same embedding twice only with ``n_jobs=1``; a run on more threads
        records their number in ``uns['umap']['params']['n_jobs']``.

    Returns
    -------
    AnnData | None
        If copy=True, returns modified AnnData. Otherwise modifies in place.
    
    Modifies data
    -------------
    obsm['X_umap']
        UMAP embedding (n_obs × n_components).
    uns['umap']
        Dict with UMAP parameters.
    
    Notes
    -----
    The layout is umap-learn's, called as :func:`scanpy.tl.umap` calls it
    (same ``a``, ``b`` and epochs), from umap-learn's spectral start on the
    representation the graph was built on, which crispyx solves itself:
    the same eigenvectors to solver tolerance, in a fraction of the time
    and memory (49 s and 1.3 GB against 8 min and 10 GB at 1.15M cells).
    The start draws from ``random_state`` what umap-learn's draws, so the
    layout's random stream is Scanpy's; but the layout amplifies the start's
    last digits, so ``n_jobs=1`` gives an embedding as faithful to the
    graph as Scanpy's, not Scanpy's to the bit
    (a graph in several pieces, which keeps umap-learn's start, does). When the representation is no longer in ``obsm`` (or is ``X``
    of a file) the start is random, where Scanpy reads ``X`` or computes a
    PCA. The neighbor graph must be computed first using cx.pp.neighbors().
    Peak memory grows with the cells: 2.0 GB above the start at 1.15M
    cells (50 components, 15 neighbors), about 1.8 KB per cell.
    
    See Also
    --------
    crispyx.pp.neighbors : Compute k-nearest neighbors graph.
    crispyx.pl.umap : Plot UMAP embedding.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.pp.pca("normalized.h5ad")
    >>> cx.pp.neighbors("normalized.h5ad")
    >>> cx.tl.umap("normalized.h5ad")  # writes obsm["X_umap"]
    """
    # Detect if this is a crispyx.AnnData wrapper (backed, with .path)
    is_crispyx_wrapper = isinstance(data, CrispyxAnnData)
    
    parameters_key = "umap" if key_added is None else key_added
    if parameters_key == neighbors_key or (parameters_key in data.uns and _is_graph(data.uns[parameters_key])):
        raise ValueError(
            f"{parameters_key!r} is the key of a neighbour graph: the embedding's parameters, stored under "
            f"key_added ('umap' by default), would replace the graph's in uns. Give the embedding its own key "
            f"(e.g. key_added='X_umap_{parameters_key}')."
        )
    # Check for neighbor graph
    if neighbors_key not in data.uns:
        raise ValueError(
            f"'{neighbors_key}' not found in adata.uns. "
            f"Run cx.pp.neighbors() first."
        )
    graph = dict(data.uns[neighbors_key])
    params = dict(graph.get("params", {}))
    if key_added is not None and key_added == params.get("use_rep"):
        raise ValueError(
            f"key_added={key_added!r} is the representation the graph was built on: the embedding would replace "
            "it in obsm. Give the embedding its own key."
        )
    
    stream = is_crispyx_wrapper and not copy
    if copy:
        if is_crispyx_wrapper:
            data = data.to_memory()
        elif hasattr(data, 'file') and data.file is not None:
            data = data.to_memory()
        else:
            data = data.copy()
    
    # The graph and the representation it was built on, for the spectral start
    connectivities = data.obsp[graph.get("connectivities_key", "connectivities")]
    connectivities = connectivities.tocsr() if sparse.issparse(connectivities) else sparse.csr_matrix(connectivities)
    representation = _graph_representation(data, params, read_x=not stream)
    if stream:
        path = data.path
        # Before the embedding, not after it: every crispyx AnnData on the
        # file closed (each reopens on its next access), and the file writable.
        _close_wrappers_on(path)
        _check_results_writable(path, None, "tl.umap", "pass copy=True to get them in memory")
    
    logger.info(
        f"Computing UMAP embedding on {connectivities.shape[0]} cells "
        f"(min_dist={min_dist}, spread={spread})"
    )
    embedding, record = _embed(
        connectivities, representation, params, min_dist=min_dist, spread=spread,
        n_components=n_components, random_state=random_state, n_jobs=n_jobs,
    )
    obsm_key, uns_key = ("X_umap", "umap") if key_added is None else (key_added, key_added)
    
    if stream:
        _close_wrappers_on(path)
        write_obsm_to_h5ad(path, obsm_key, embedding)
        write_uns_dict_to_h5ad(path, uns_key, record)
        logger.info(f"UMAP complete: {n_components} components (written to {path})")
        return None
    
    data.obsm[obsm_key] = embedding
    data.uns[uns_key] = record
    logger.info(f"UMAP complete: {n_components} components")
    return data if copy else None


def _graph_representation(adata, params: dict, read_x: bool):
    """The representation a graph was built on, as Scanpy picks it for UMAP's
    spectral start: ``obsm[use_rep]`` (its first ``n_pcs`` columns), ``X``
    when ``use_rep`` is ``"X"``, or, for a graph Scanpy built without
    ``use_rep``, ``X`` when ``n_pcs`` is 0 or it has at most 50 genes and
    ``X_pca`` otherwise. ``None`` when that is not at hand (removed from
    ``obsm``, or ``X`` with ``read_x`` false: a file's matrix is not read),
    and the start is random: Scanpy would read ``X``, or compute a PCA for a
    missing ``X_pca``. Raises, as Scanpy does, when the representation now
    has fewer columns than the graph used."""
    rep, n_pcs = params.get("use_rep"), params.get("n_pcs")
    if rep is None:
        rep = "X" if n_pcs == 0 or adata.n_vars <= 50 else "X_pca"
    if rep in adata.obsm:
        width = adata.obsm[rep].shape[1]
        if n_pcs is not None and n_pcs > width:
            raise ValueError(
                f"The graph was built on {n_pcs} columns of obsm[{rep!r}], which now has {width}: "
                "rerun cx.pp.neighbors on it."
            )
        return _in_memory(adata.obsm[rep])[:, :n_pcs]
    if rep == "X" and read_x:
        return _in_memory(adata.X)
    logger.info(f"{rep} not read, using random initialization for UMAP")
    return None


def _embed(
    connectivities: sparse.csr_matrix,
    representation,
    params: dict,
    *,
    min_dist: float,
    spread: float,
    n_components: int,
    random_state: int,
    n_jobs: int | None,
) -> tuple[np.ndarray, dict]:
    """UMAP's layout of a graph, with the arguments :func:`scanpy.tl.umap`
    gives umap-learn (``method="umap"``), on ``n_jobs`` threads, from
    :func:`_spectral_start`; and the record Scanpy stores in ``uns``."""
    from sklearn.utils import check_random_state
    from umap.umap_ import find_ab_params, simplicial_set_embedding

    if connectivities.nnz == 0:  # one cell, say: umap-learn's layout reads the strongest edge
        raise ValueError(f"tl.umap: the neighbour graph of {connectivities.shape[0]} cell(s) has no edges; UMAP "
                         "lays out a graph's edges, so it needs two or more connected cells")
    a, b = find_ab_params(spread, min_dist)
    n_epochs = 500 if connectivities.shape[0] <= 10000 else 200
    rng = check_random_state(random_state)
    init = "random"
    if representation is not None:
        init = _spectral_start(connectivities, representation, n_components, n_epochs, rng, params)
    with _memory._numba_threads(n_jobs) as threads:
        embedding, _ = simplicial_set_embedding(
            data=representation,
            graph=connectivities.tocoo(copy=True),  # umap-learn zeroes weak edges in place
            n_components=n_components,
            initial_alpha=1.0,
            a=a,
            b=b,
            gamma=1.0,
            negative_sample_rate=5,
            n_epochs=n_epochs,
            init=init,
            random_state=rng,
            metric=params.get("metric", "euclidean"),
            metric_kwds=params.get("metric_kwds", {}),
            densmap=False,
            densmap_kwds={},
            output_dens=False,
            parallel=threads > 1,
        )
    record = {"a": a, "b": b, **({"random_state": random_state} if random_state != 0 else {})}
    if threads > 1:  # a run a seed does not reproduce says so
        record["n_jobs"] = threads
    return embedding, {"params": record}


def _spectral_start(connectivities, representation, n_components: int, n_epochs: int, rng, params: dict):
    """umap-learn's spectral start (``init="spectral"``), solved in far less
    time and memory. umap-learn takes the eigenvectors of the smallest
    eigenvalues of the normalised Laplacian ``I - D^-1/2 A D^-1/2`` with
    ``sqrt(n_obs)`` Lanczos vectors (8 min and 10 GB at 1.15M cells); the
    same vectors are those of the largest eigenvalues of ``D^-1/2 A D^-1/2``,
    which ARPACK finds with its default 20 (49 s and 1.3 GB there, within
    0.0001 degrees of umap-learn's). Those eigenvalues sit near 1, so the
    solve is in float64 (the graph is float32) to an absolute tolerance of
    1e-8, where umap-learn's 1e-4 is relative to eigenvalues near 0: looser
    would mix the vectors of close eigenvalues. On the graph the layout uses
    (edges below ``1/n_epochs`` of the strongest dropped), scaled and
    jittered as umap-learn does. A graph in several pieces takes umap-learn's
    own start (a layout of each piece); a solve that fails, or a graph of
    ``n_components + 1`` cells or fewer, starts at random."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import ArpackError, eigsh
    from umap.spectral import spectral_layout
    from umap.umap_ import noisy_scale_coords

    graph = connectivities.tocoo(copy=True)  # not to zero the caller's weak edges
    graph.sum_duplicates()
    graph.data[graph.data < graph.data.max() / n_epochs] = 0.0
    graph.eliminate_zeros()
    n_obs = graph.shape[0]
    if connected_components(graph)[0] > 1:
        start = spectral_layout(representation, graph, n_components, rng, metric=params.get("metric", "euclidean"),
                                metric_kwds=params.get("metric_kwds", {}))
    else:
        graph = graph.tocsr().astype(np.float64)
        scale = sparse.diags(1.0 / np.sqrt(np.asarray(graph.sum(axis=0)).ravel()))
        # umap-learn draws its eigensolver's starting block (unused by its eigsh) before
        # solving: drawn here too, so the layout's seeded stream stays umap-learn's.
        rng.normal(size=(n_obs, n_components + 1))
        if n_obs <= n_components + 1:  # ARPACK needs more cells than vectors (umap-learn's raises)
            warnings.warn(f"tl.umap: {n_obs} cells are too few for the spectral start; starting at random.",
                          stacklevel=4)
            return noisy_scale_coords(rng.uniform(low=-10.0, high=10.0, size=(n_obs, n_components)), rng,
                                      max_coord=10, noise=0.0001)
        try:
            values, vectors = eigsh(scale @ graph @ scale, n_components + 1, which="LA",
                                    tol=1e-8, v0=np.ones(n_obs), maxiter=5 * n_obs)
            start = vectors[:, np.argsort(values)[::-1][1:]]
        except ArpackError:
            warnings.warn("tl.umap: the spectral start failed (too small an eigengap); starting at random.",
                          stacklevel=4)
            start = rng.uniform(low=-10.0, high=10.0, size=(n_obs, n_components))
    return noisy_scale_coords(start, rng, max_coord=10, noise=0.0001)


def _in_memory(representation):
    """An ``obsm`` entry as the neighbour search and Scanpy take it: CSR when
    sparse (the profiles of :func:`crispyx.tl.infercnv`, say), else a dense
    array. ``np.asarray`` of a sparse matrix is a 0-d object array."""
    return sparse.csr_matrix(representation) if sparse.issparse(representation) else np.asarray(representation)


def _is_graph(entry) -> bool:
    """Whether a ``uns`` entry is a neighbour graph's record (a mapping with
    ``connectivities_key``; a string or an array is not)."""
    return hasattr(entry, "keys") and "connectivities_key" in entry.keys()


def _graph_without_self(distances, n_neighbors: int) -> sparse.csr_matrix:
    """The reference's graph as Scanpy stores it, each cell's
    ``n_neighbors - 1`` nearest other cells, from crispyx's, which lists the
    cell itself among its ``n_neighbors``. Scanpy's :class:`~scanpy.tl.Ingest`
    seeds its neighbour index with it."""
    distances = sparse.csr_matrix(distances)
    n = distances.shape[0]
    width = n_neighbors - 1
    counts = np.diff(distances.indptr)
    if n and (counts.min() < width or (counts != counts[0]).any()):
        raise ValueError(
            "the reference's neighbour graph does not list the same number of neighbours for every cell; "
            "rerun cx.pp.neighbors on it"
        )
    m = int(counts[0]) if n else width
    cols, vals = distances.indices.reshape(n, m), distances.data.reshape(n, m)
    order = np.argsort(np.where(cols == np.arange(n)[:, None], np.inf, vals), axis=1, kind="stable")[:, :width]
    # Only which cells are neighbours is read: a distance of 0 (a duplicate cell) is kept as an entry.
    vals = np.maximum(np.take_along_axis(vals, order, axis=1), np.finfo(np.float32).tiny)
    return sparse.csr_matrix(
        (vals.ravel(), (np.repeat(np.arange(n), width), np.take_along_axis(cols, order, axis=1).ravel())),
        shape=(n, n),
    )


def _ingest_class():
    """Scanpy's :class:`~scanpy.tl.Ingest`, adapted where it lags its
    dependencies.

    - Its UMAP model gets the reference's graph (``graph_``, as umap-learn's
      own fit keeps it), which ``transform`` reads from umap-learn 0.6.1 on
      and Scanpy (to 1.13.1) does not set. Drop once Scanpy sets it.
    - On Scanpy 1.11 (the newest for Python 3.11) its neighbour index is
      built as Scanpy 1.12 builds it: 1.11 rebuilds pynndescent's search
      forest with a call pynndescent 0.7 changed, and fails; the index needs
      no such rebuild. Scanpy 1.13, whose method takes an ``rng``, builds it
      so itself. Drop with Python 3.11."""
    import inspect

    import scanpy as sc

    class Ingest(sc.tl.Ingest):
        def __init__(self, adata, neighbors_key=None, **kwargs):
            super().__init__(adata, neighbors_key, **kwargs)
            umap = getattr(self, "_umap", None)
            if umap is not None and not hasattr(umap, "graph_"):
                umap.graph_ = adata.obsp[adata.uns[neighbors_key or "neighbors"]["connectivities_key"]]

        if "rng" not in inspect.signature(sc.tl.Ingest._init_pynndescent).parameters:

            def _init_pynndescent(self, distances):
                from pynndescent import NNDescent

                init_indices = np.hstack((np.arange(distances.shape[0])[:, None], np.stack(distances.tolil().rows)))
                self._nnd_idx = NNDescent(
                    data=self._rep, metric=self._metric, metric_kwds=self._metric_kwds,
                    n_neighbors=self._n_neighbors, init_graph=init_indices, random_state=self._neigh_random_state,
                )

    return Ingest


def ingest(
    data: "str | Path | AnnData",
    reference: "str | Path | AnnData",
    *,
    obs: str | Sequence[str] | None = None,
    embedding_method: str | Sequence[str] = ("umap", "pca"),
    neighbors_key: str | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    show_progress: bool = True,
) -> None:
    """Place the cells of ``data`` on the embedding of ``reference`` without
    recomputing it, as Scanpy's ``sc.tl.ingest``, reading ``data``'s matrix
    from disk.

    For a query that should not move the reference's axes: cells mapped onto
    an atlas or a published embedding, generated cells beside measured ones,
    a new screen beside an earlier one. The reference needs :func:`~crispyx.pp.pca`
    (which stores each gene's mean); for
    ``"umap"`` or ``obs`` also :func:`~crispyx.pp.neighbors` on ``X_pca``, and for
    ``"umap"`` :func:`umap`. It is not changed. ``data`` must be normalised as the reference was.

    1. ``X_pca``: ``(x - mean) @ PCs`` over the reference's PCA genes, a
       chunk of cells at a time. The query's genes are matched by name, in
       any order; a PCA gene the query lacks is an error, since a gene
       filled with zeros would move its cells.
    2. Each query cell's nearest reference cells, on the reference's
       neighbour graph's components and metric.
    3. ``X_umap``: umap-learn's ``transform`` of the reference's embedding,
       and ``obs`` columns of the reference: the label most of those
       neighbours carry. Both by Scanpy's :class:`~scanpy.tl.Ingest`, given
       the reference's ``X_pca``, ``X_umap`` and graph rather than its
       ``X``.

    Parameters
    ----------
    data
        The query: a path or a crispyx :class:`~crispyx.AnnData`, whose file
        the results are written to, or an in-memory AnnData, changed in
        place.
    reference
        The reference: a path or an AnnData, read but never changed.
    obs
        ``obs`` column(s) of the reference to transfer to the query.
    embedding_method
        ``"pca"`` writes ``obsm["X_pca"]``, ``"umap"`` ``obsm["X_umap"]``.
    neighbors_key
        The reference's graph in ``uns``; ``None`` takes ``"neighbors"``.
    chunk_size
        Query cells per chunk; ``None`` sizes it within ``memory_limit_gb``.
    memory_limit_gb
        Memory budget in GB for the query's chunks. ``None`` detects the
        memory available.
    show_progress
        Show a progress bar over the query's cells.

    Notes
    -----
    Memory: one chunk of the query, the query's components, and the
    reference's components, ``X_umap``, graph and neighbour index (built
    from its components, as in :func:`~crispyx.pp.neighbors`); never either ``X``.
    """
    import anndata

    methods = [embedding_method] if isinstance(embedding_method, str) else list(embedding_method)
    if set(methods) - {"pca", "umap"}:
        raise ValueError(f"embedding_method takes 'pca' and 'umap'; received {methods}")
    labels = [obs] if isinstance(obs, str) else list(obs or [])
    neighbors_key = neighbors_key or "neighbors"

    ref_path = reference.path if isinstance(reference, CrispyxAnnData) else reference
    ref = read_backed(ref_path) if isinstance(ref_path, (str, Path)) else ref_path
    try:
        if "pca_mean" not in ref.var.columns or "PCs" not in ref.varm:
            raise ValueError(
                "the reference has no PCA with its genes' means (var['pca_mean']): run cx.pp.pca on it"
            )
        needs_graph = "umap" in methods or bool(labels)  # placing on UMAP and carrying labels use the graph
        if needs_graph and neighbors_key not in ref.uns:
            raise ValueError(f"the reference has no neighbour graph uns[{neighbors_key!r}]: run cx.pp.neighbors on it")
        graph = dict(ref.uns[neighbors_key]) if needs_graph else {}
        params = dict(graph.get("params", {}))
        if needs_graph and params.get("use_rep", "X_pca") != "X_pca":
            raise ValueError(
                f"the reference's graph is built on {params['use_rep']!r}, which the query cannot be projected "
                "onto; ingest needs a graph on X_pca"
            )
        if "umap" in methods and ("X_umap" not in ref.obsm or "umap" not in ref.uns):
            missing = " and ".join(key for key, present in (("obsm['X_umap']", "X_umap" in ref.obsm),
                                                           ("uns['umap']", "umap" in ref.uns)) if not present)
            raise ValueError(f"the reference has no {missing}: run cx.tl.umap on it, or leave out 'umap'")
        missing_labels = [label for label in labels if label not in ref.obs.columns]
        if missing_labels:
            raise ValueError(f"the reference's obs has no column {missing_labels}")
        pcs = np.asarray(ref.varm["PCs"], dtype=np.float64)
        used = np.flatnonzero((pcs != 0).any(axis=1))  # a gene with no loading adds nothing
        genes = ref.var_names[used]
        fit = {"mean": ref.var["pca_mean"].to_numpy(dtype=np.float64)[used], "components": pcs[used].T}
        n_pcs = int(params.get("n_pcs") or pcs.shape[1])
        if needs_graph:
            distances = ref.obsp[graph.get("distances_key", "distances")]
            ref_light = anndata.AnnData(
                obs=ref.obs[labels].copy(),
                obsm={"X_pca": np.asarray(ref.obsm["X_pca"])[:, :n_pcs],
                      **({"X_umap": np.asarray(ref.obsm["X_umap"])} if "umap" in methods else {})},
                obsp={"distances": _graph_without_self(distances, int(params["n_neighbors"])),
                      **({"connectivities": ref.obsp[graph.get("connectivities_key", "connectivities")]}
                         if "umap" in methods else {})},
                uns={neighbors_key: {"distances_key": "distances", "connectivities_key": "connectivities",
                                     "params": {"n_neighbors": int(params["n_neighbors"]), "metric": params["metric"],
                                                "use_rep": "X_pca", "random_state": params.get("random_state", 0)}},
                     **({"umap": dict(ref.uns["umap"])} if "umap" in methods else {})},
            )
    finally:
        if ref is not ref_path and ref.isbacked:
            ref.file.close()

    query_path = data.path if isinstance(data, CrispyxAnnData) else data
    stream = isinstance(query_path, (str, Path))
    if stream:
        if isinstance(data, CrispyxAnnData):
            data.close()
        _close_wrappers_on(query_path)
        _check_results_writable(query_path, None, "tl.ingest", "pass an in-memory AnnData to get them in memory")
        query_genes, query_cells = load_var(query_path).index, load_obs(query_path).index
    else:
        query_genes, query_cells = data.var_names, data.obs_names
    if not query_genes.is_unique:
        raise ValueError("the query's var_names repeat: genes are matched by name")
    columns = query_genes.get_indexer(genes)
    if (columns < 0).any():
        lacking = genes[columns < 0]
        raise ValueError(
            f"the query lacks {lacking.size} of the reference's {genes.size} PCA genes ({list(lacking[:5])}"
            f"{', ...' if lacking.size > 5 else ''}); cells would be placed as if they had none of them"
        )

    f = h5py.File(query_path, "r") if stream else None
    try:
        matrix = _open_x(f) if stream else data.X
        if chunk_size is None:
            # Held: the scores of every cell, and per cell of a chunk its row as read, its PCA
            # genes (dense at worst) and its scores in float64.
            room = 0.5 * _resolve_memory_limit_bytes(memory_limit_gb, "tl.ingest") - 4.0 * matrix.shape[0] * pcs.shape[1]
            per_cell = _input_row_bytes(matrix) + 8.0 * (genes.size + pcs.shape[1])
            chunk_size = int(np.clip(room // per_cell, 256, 4096))
        x_pca = np.empty((matrix.shape[0], pcs.shape[1]), dtype=np.float32)
        _project(matrix, fit, chunk_size, columns, x_pca, show_progress)
    finally:
        if f is not None:
            f.close()

    mapped = None
    if "umap" in methods or labels:
        with warnings.catch_warnings():  # the reference's seed fixes one thread: umap-learn says so each call
            warnings.filterwarnings("ignore", message="n_jobs value", category=UserWarning)
            ingest_ = _ingest_class()(ref_light, neighbors_key=neighbors_key)
            ingest_.fit(anndata.AnnData(obs=pd.DataFrame(index=query_cells), obsm={"X_pca": x_pca[:, :n_pcs]}))
            ingest_.neighbors()
            if "umap" in methods:
                ingest_.map_embedding("umap")
            for label in labels:
                ingest_.map_labels(label, "knn")
            mapped = ingest_.to_adata()

    results = {**({"X_pca": x_pca} if "pca" in methods else {}),
               **({"X_umap": np.asarray(mapped.obsm["X_umap"])} if "umap" in methods else {})}
    if stream:
        table = load_obs(query_path) if labels else None
        for label in labels:
            table[label] = mapped.obs[label].values
        _close_wrappers_on(query_path)
        with h5py.File(query_path, "r+") as dst:  # one session: the results land together
            for key, value in results.items():
                write_obsm_to_h5ad(dst, key, value)
            if labels:
                _swap_dataframe(dst, "obs", table, unit="cells")
    else:
        for key, value in results.items():
            data.obsm[key] = value
        for label in labels:
            data.obs[label] = mapped.obs[label].values
    logger.info(f"Ingest complete: {len(query_cells)} cells placed on the reference ({', '.join(results) or 'labels'})")


def harmony_integrate(
    data: "str | Path | CrispyxAnnData",
    key: str | Sequence[str],
    *,
    basis: str = "X_pca",
    adjusted_basis: str = "X_pca_harmony",
    max_iter_harmony: int = 10,
    random_state: int = 0,
    verbose: int | bool = True,
    **kwargs,
) -> None:
    """Batch-corrected components by Harmony, from the stored PCA: what
    :func:`scanpy.external.pp.harmony_integrate` computes, with its
    arguments.

    Harmony (Korsunsky et al., 2019; the ``harmonypy`` package:
    ``pip install 'crispyx[harmony]'``) moves the cells of each batch
    towards shared clusters in the space of the components. Only
    ``obsm[basis]`` and ``obs`` are read into memory, never ``X``, and the
    corrected components are written to ``obsm[adjusted_basis]`` at the
    precision of ``obsm[basis]``. Build the graph on them with
    ``cx.pp.neighbors(use_rep=adjusted_basis, key_added=...)``, which keeps
    the uncorrected graph and its clusters in the file.

    Parameters
    ----------
    data
        Path to an h5ad file with the components (:func:`~crispyx.pp.pca`), or a
        crispyx AnnData on it.
    key
        ``obs`` column(s) of the batches to remove (e.g. ``"sample_id"``).
    basis
        ``obsm`` key of the components to correct.
    adjusted_basis
        ``obsm`` key the corrected components are written to.
    max_iter_harmony
        Most rounds of Harmony (each a clustering and a correction).
    random_state
        Random seed.
    verbose
        Let harmonypy log its rounds.
    **kwargs
        Passed to :func:`harmonypy.run_harmony` (``theta``, ``sigma``,
        ``nclust`` ...).
    """
    try:
        import harmonypy
    except ImportError as err:
        raise ImportError("cx.pp.harmony_integrate needs harmonypy: pip install 'crispyx[harmony]'") from err
    from anndata.io import read_elem

    name = "pp.harmony_integrate"
    path = resolve_path_to_update(data, "obsm", has_inplace=False)
    keys = [key] if isinstance(key, str) else list(key)
    # Before the run, not after it: a file that could not take the result.
    _close_wrappers_on(path)
    _check_results_writable(path, None, name, "work on a copy of the file")
    obs = load_obs(path)
    absent = [k for k in keys if k not in obs.columns]
    if absent:
        raise KeyError(f"{name}: obs has no column {', '.join(map(repr, absent))}")
    if obs[keys].isna().any(axis=None):
        raise ValueError(f"{name}: obs[{keys}] has missing values")
    with h5py.File(path, "r") as f:
        if basis not in f.get("obsm", {}):
            raise KeyError(f"{name}: obsm has no {basis!r}; run cx.pp.pca first")
        components = read_elem(f["obsm"][basis])
        components = components.toarray() if sparse.issparse(components) else np.asarray(components)
    result = harmonypy.run_harmony(
        components.astype(np.float64), obs[keys], keys, max_iter_harmony=max_iter_harmony,
        random_state=random_state, verbose=bool(verbose), **kwargs,
    )
    # Cells x components since harmonypy 0.1; components x cells before it.
    corrected = np.asarray(result.Z_corr)
    if corrected.shape != components.shape:
        corrected = corrected.T
    if corrected.shape != components.shape:
        raise RuntimeError(f"{name}: harmonypy returned {result.Z_corr.shape} components for {components.shape}")
    _close_wrappers_on(path)
    write_obsm_to_h5ad(path, adjusted_basis, corrected.astype(components.dtype, copy=False))


def leiden(
    data: "str | Path | CrispyxAnnData",
    resolution: float = 1.0,
    *,
    key_added: str = "leiden",
    neighbors_key: str = "neighbors",
    n_iterations: int = 2,
    random_state: int = 0,
) -> None:
    """Leiden clusters of the neighbour graph stored by :func:`crispyx.pp.neighbors`.

    Only the graph is read into memory, never ``X``; the clustering is
    :func:`scanpy.tl.leiden` with ``flavor="igraph"`` (which needs the
    ``igraph`` package: ``pip install 'crispyx[leiden]'``), so the same
    arguments give Scanpy's clusters.

    Parameters
    ----------
    data
        Path to an h5ad file with a neighbour graph, or a crispyx AnnData on it.
    resolution
        Higher values give more, smaller clusters.
    key_added
        ``obs`` column the clusters are written to (categorical: ``"0"``,
        ``"1"``, ...), and ``uns`` key of the parameters.
    neighbors_key
        ``uns`` key of the graph, as written by :func:`crispyx.pp.neighbors`.
    n_iterations
        Iterations of the algorithm; negative runs until no improvement.
    random_state
        Random seed.
    """
    _require_igraph("cx.tl.leiden")
    from anndata.io import read_elem

    path = resolve_path_to_update(data, "obs", has_inplace=False)
    with h5py.File(path, "r") as f:
        if neighbors_key not in f.get("uns", {}):
            raise ValueError(f"uns[{neighbors_key!r}] not found; run cx.pp.neighbors first")
        taken = f["uns"].get(key_added)
        if key_added == neighbors_key or (isinstance(taken, h5py.Group) and "connectivities_key" in taken):
            raise ValueError(
                f"key_added={key_added!r} is the key of a neighbour graph: the clusters' parameters would replace "
                "the graph's in uns. Give the clusters their own key."
            )
        neighbors = read_elem(f["uns"][neighbors_key])
        graph_key = neighbors.get("connectivities_key", "connectivities")
        graph = read_elem(f["obsp"][graph_key])
    labels, params = _leiden_on_graph(graph, resolution, n_iterations=n_iterations, random_state=random_state)
    write_obs_columns(path, {key_added: labels})
    write_uns_dict_to_h5ad(path, key_added, params)


def _require_igraph(what: str) -> None:
    """Raise crispyx's install hint when ``igraph`` (Leiden's) is missing."""
    try:
        import igraph  # noqa: F401
    except ImportError as err:
        raise ImportError(f"{what} needs igraph: pip install 'crispyx[leiden]'") from err


def _leiden_on_graph(
    graph, resolution: float, *, n_iterations: int = 2, random_state: int = 0,
) -> tuple[pd.Categorical, dict]:
    """:func:`scanpy.tl.leiden` (``flavor="igraph"``, undirected) of the
    connectivities ``graph``, without a file: the clusters and their ``uns``
    parameters."""
    import anndata as ad
    import scanpy as sc

    # The graph and the clusters at Scanpy's default places, so that no
    # version needs neighbors_key or key_added: Scanpy 1.13 deprecates both
    # for use and out, which 1.11 and 1.12 do not have.
    holder = ad.AnnData(
        obs=pd.DataFrame(index=np.arange(graph.shape[0]).astype(str)),
        obsp={"connectivities": graph}, uns={"neighbors": {"connectivities_key": "connectivities"}},
    )
    sc.tl.leiden(
        holder, resolution, flavor="igraph", directed=False, n_iterations=n_iterations, random_state=random_state,
    )
    return holder.obs["leiden"].values, holder.uns["leiden"]
