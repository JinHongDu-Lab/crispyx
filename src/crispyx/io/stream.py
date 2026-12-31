"""Streaming a matrix in chunks of rows or columns, and the chunk sizes that fit a memory budget."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset
from numba import njit, prange

from .._core.budget import (
    _default_budget_bytes,
    _EvictEvery,
    _releasing,
    estimate_sparse_output_bytes,
)
from .backed import _rows_as_slice, read_backed
from .codec import read_rows, supports_parallel_read
from .h5 import _element_format, load_var

logger = logging.getLogger(__name__)

# Numba-accelerated helpers for dense→CSR conversion (60x faster than scipy)
@njit(parallel=True)
def _numba_count_row_nnz(dense: np.ndarray) -> np.ndarray:
    """Count non-zeros per row using parallel numba."""
    n_rows = dense.shape[0]
    row_nnz = np.zeros(n_rows, dtype=np.int64)
    for i in prange(n_rows):
        count = 0
        for j in range(dense.shape[1]):
            if dense[i, j] != 0:
                count += 1
        row_nnz[i] = count
    return row_nnz

@njit(parallel=True)
def _numba_extract_csr_data(
    dense: np.ndarray,
    indptr: np.ndarray,
    data: np.ndarray,
    indices: np.ndarray,
) -> None:
    """Extract CSR data/indices in parallel from dense array."""
    n_rows = dense.shape[0]
    for i in prange(n_rows):
        pos = indptr[i]
        for j in range(dense.shape[1]):
            val = dense[i, j]
            if val != 0:
                data[pos] = val
                indices[pos] = j
                pos += 1


def read_rows_csc(path: str | Path, rows: np.ndarray, chunk_rows: int = 4096) -> sp.csc_matrix:
    """The rows ``rows`` (ascending) of ``path``'s ``X`` as an in-memory CSC
    matrix, in the file's dtype, without stored zeros.

    A CSR or dense file's are built in two passes over the rows,
    ``chunk_rows`` at a time -- the column counts, then the non-zeros
    scattered into place (as :func:`convert_to_csc` transposes) -- so memory
    peaks at the result plus one chunk, where reading CSR and converting
    holds both and more. A CSC file's are gathered in one pass over its
    columns (:func:`read_matrix_rows`), already by column.
    """
    rows = np.asarray(rows)
    starts = range(0, rows.size, chunk_rows)
    backed = read_backed(path)
    try:
        if _detect_backed_sparse_format(backed.X) == "csc":
            matrix = sp.csc_matrix(read_matrix_rows(backed.X, rows))
            matrix.eliminate_zeros()
            return matrix
        n_cols = backed.n_vars

        def chunks():
            for start in _releasing(starts):
                chunk = sp.csr_matrix(read_matrix_rows(backed.X, rows[start:start + chunk_rows]))
                chunk.eliminate_zeros()
                yield start, chunk

        counts = np.zeros(n_cols, dtype=np.int64)
        for _, chunk in chunks():
            counts += np.bincount(chunk.indices, minlength=n_cols)
        nnz = int(counts.sum())
        # indices and indptr in one dtype, which scipy keeps without a copy
        index = _index_dtype(nnz, (rows.size, n_cols))
        indptr = np.zeros(n_cols + 1, dtype=index)
        np.cumsum(counts, out=indptr[1:])
        data, indices = np.empty(nnz, dtype=backed.X.dtype), np.empty(nnz, dtype=index)
        offset = indptr[:-1].astype(np.int64)
        for start, chunk in chunks():
            _scatter_band(chunk.indptr, chunk.indices, chunk.data, start, 0, n_cols, offset, data, indices)
    finally:
        backed.file.close()
    return sp.csc_matrix((data, indices, indptr), shape=(rows.size, n_cols))


_SLOW_AXIS_WARNED: set[tuple[str, int]] = set()


def _detect_backed_sparse_format(X: Any) -> str | None:
    """Return 'csr'/'csc' for a backed sparse matrix, else None.

    Works across anndata versions where backed sparse datasets expose either
    a ``format`` or ``format_str`` attribute.
    """
    for attr in ("format", "format_str"):
        fmt = getattr(X, attr, None)
        if isinstance(fmt, str) and fmt in ("csr", "csc"):
            return fmt
    return None


def _warn_slow_axis(fmt: str, axis: int) -> None:
    """Emit a one-time warning when a backed matrix is accessed off its fast axis."""
    key = (fmt, axis)
    if key in _SLOW_AXIS_WARNED:
        return
    _SLOW_AXIS_WARNED.add(key)
    access = "row (axis=0)" if axis == 0 else "column (axis=1)"
    remedy = "convert_to_csr" if fmt == "csc" else "convert_to_csc"
    logger.warning(
        "Backed X is stored as %s but is being streamed by %s slices, which is "
        "O(total_nnz) per chunk and can be ~100x slower. Consider running "
        "cx.pp.%s(path) once to store the matrix on its fast axis.",
        fmt.upper(), access, remedy,
    )


def _matrix_shape_and_nbytes(path: Path, key: str = "X") -> tuple[tuple[int, int], int]:
    """Shape of the matrix at ``key`` and the bytes a slow-axis chunk re-reads (``data`` + ``indices``)."""
    with h5py.File(path, "r") as f:
        x = f[key]
        if isinstance(x, h5py.Group):
            shape = tuple(int(v) for v in x.attrs["shape"])
            return shape, int(x["data"].nbytes + x["indices"].nbytes)
        return tuple(int(v) for v in x.shape), int(x.nbytes)


def _stored_values(path: str | Path, key: str = "X") -> int:
    """Values the matrix at ``key`` stores, from its metadata: the non-zeros
    of a sparse one, every element of a dense one."""
    with h5py.File(path, "r") as f:
        x = f[key]
        return int(x["data"].shape[0]) if isinstance(x, h5py.Group) else int(np.prod(x.shape))


def _stored_dtype(path: str | Path, key: str = "X") -> np.dtype:
    """The dtype of the values the matrix at ``key`` stores."""
    with h5py.File(path, "r") as f:
        x = f[key]
        return (x["data"] if isinstance(x, h5py.Group) else x).dtype


def _x_output_bytes(path: str | Path, *, float32_values: bool = False, wide_indices: bool = False) -> float:
    """Disk for an ``X`` that keeps at most the input's values, as a sparse
    matrix: an upper bound for the writers whose kept values are known only
    once they have read them, at the widths the writer stores -- the
    input's values or float32, and int32 indices or, with ``wide_indices``,
    int64 from 2**31 non-zeros (:func:`_index_dtype`) -- as its own disk
    warning counts them."""
    nnz = _stored_values(path)
    shape, _ = _matrix_shape_and_nbytes(Path(path))
    return estimate_sparse_output_bytes(
        nnz, value_itemsize=4 if float32_values else _stored_dtype(path).itemsize,
        index_itemsize=np.dtype(_index_dtype(nnz, shape)).itemsize if wide_indices else 4,
    )


def _layer_keys(path: str | Path) -> list[str]:
    """``layers/<name>`` of each layer of ``path``."""
    with h5py.File(path, "r") as f:
        return [f"layers/{name}" for name in f.get("layers", {})]


def _subset_output_bytes(path: str | Path) -> float:
    """Disk ``write_filtered_subset`` needs at most: ``X`` and every layer,
    each rewritten as CSR with int32 indices."""
    return sum(
        estimate_sparse_output_bytes(_stored_values(path, key), value_itemsize=_stored_dtype(path, key).itemsize)
        for key in ("X", *_layer_keys(path))
    )


def _copied_layers_bytes(path: str | Path) -> float:
    """Disk the layers of ``path`` take copied unchanged, uncompressed."""
    return float(sum(_matrix_shape_and_nbytes(Path(path), key)[1] for key in _layer_keys(path)))


def _x_copy_bytes(path: Path) -> float:
    """Disk a temporary copy of ``X`` in the other layout needs: two copies of
    its data, read through a standardized file's external link."""
    return 2.0 * float(_matrix_shape_and_nbytes(path)[1])


def _index_dtype(nnz: int, shape: tuple[int, int]) -> type:
    """The index dtype of an in-memory sparse matrix of ``nnz`` entries and
    ``shape``: int32 when it holds every index and offset, as scipy chooses
    (it would copy wider indices down to it)."""
    return np.int32 if max(nnz, *shape) <= np.iinfo(np.int32).max else np.int64


def other_layout_bytes(path: str | Path, key: str = "X") -> int:
    """Memory :func:`read_in_other_layout` takes for the sparse matrix at
    ``key`` of ``path``: each entry's value and index, and an offset per
    vector of the copy."""
    with h5py.File(path, "r") as f:
        x = f[key]
        shape = tuple(int(v) for v in x.attrs["shape"])
        nnz = int(x["data"].shape[0])
        index = np.dtype(_index_dtype(nnz, shape)).itemsize
        vectors = shape[1] if _element_format(x) == "csr" else shape[0]
        return nnz * (x["data"].dtype.itemsize + index) + (vectors + 1) * index


def iter_matrix_chunks(
    adata: ad.AnnData | ad._core.anndata.AnnDataMixin,
    *,
    axis: int = 0,
    chunk_size: int = 1024,
    convert_to_dense: bool = True,
    matrix: np.ndarray | sp.spmatrix | None = None,
    start_chunk: int = 0,
    warn_slow_axis: bool = True,
    selected: np.ndarray | None = None,
    read_ahead: bool = False,
) -> Iterator[tuple[slice, np.ndarray | sp.spmatrix]]:
    """Yield chunks of ``matrix`` (defaults to ``adata.X``).

    Pass e.g. ``matrix=adata.layers[key]`` to stream a layer with the same
    chunking and slow-axis-format dispatch used for ``X``. ``start_chunk``
    skips directly to that 0-indexed chunk (e.g. for resuming a previously
    interrupted run) without reading the skipped chunks from disk.
    ``warn_slow_axis=False`` suppresses the one-time logger warning about
    streaming a compressed matrix off its fast axis; callers that already
    resolved that decision through :func:`stream_on_fast_axis` pass it.
    ``selected``, a boolean mask along ``axis``, leaves unselected stretches
    unread: each chunk starts at the first selected entry the previous one
    left uncovered (:func:`chunk_starts`), so chunks are off the fixed grid
    unless every entry is selected, and ``start_chunk`` cannot be combined
    with it.
    ``read_ahead=True`` reads the next chunk on a background thread while the
    caller works on the current one -- worth it when that work releases the
    GIL (a numba kernel), so reading and computing overlap.

    A backed sparse matrix streamed across its slow axis (columns of a CSR
    matrix, rows of a CSC one) is read whole for each chunk, as it must be,
    but a block at a time (:class:`_SlowAxisGather`): the stream holds its
    chunk and :data:`_SLOW_AXIS_BLOCK_BYTES`, not the whole matrix that
    anndata's slicing reads into memory for every chunk.

    The pages of a backed file that does not fit in what the job's memory
    limit leaves are evicted from the page cache every GB read
    (:func:`~crispyx._core.budget.drop_read_cache`), so a pass over it does
    not fill the job's cgroup with cache. The memory
    the caller frees from one chunk to the next is returned to the system as
    the pass starts, every few seconds of it and as it ends
    (:func:`~crispyx._core.budget._releasing`), so the resident size follows
    what the pass holds rather than what it has allocated, and what an
    earlier call freed is not carried into this one.
    """

    if axis not in (0, 1):
        raise ValueError("axis must be 0 (rows) or 1 (columns)")
    if matrix is None:
        matrix = adata.X
    fmt = _detect_backed_sparse_format(matrix)
    if warn_slow_axis and ((fmt == "csc" and axis == 0) or (fmt == "csr" and axis == 1)):
        _warn_slow_axis(fmt, axis)
    n_obs, n_vars = matrix.shape
    length = n_obs if axis == 0 else n_vars
    # The file the matrix's bytes are in -- through an external link, the
    # source of a standardized file -- not the file the AnnData was opened as.
    node = getattr(matrix, "group", matrix)
    source = getattr(getattr(node, "file", None), "filename", None)
    evict = _EvictEvery(read=[source]) if source is not None else None
    read_block = _decoded_block_reader(matrix, fmt, axis, n_obs, n_vars)
    # Counts what it reads itself: the whole matrix, for each chunk.
    gather_block = None if read_block is not None else _slow_axis_block_reader(matrix, fmt, axis, evict)

    def read(start: int) -> tuple[slice, np.ndarray | sp.spmatrix]:
        end = min(start + chunk_size, length)
        if read_block is not None:
            block = read_block(start, end)
        elif gather_block is not None:
            block = gather_block(start, end)
        elif axis == 0:
            block = matrix[start:end]
        else:
            block = matrix[:, start:end]
        if evict is not None and gather_block is None:
            evict(block.data.nbytes + block.indices.nbytes if sp.issparse(block) else np.asarray(block).nbytes)
        if convert_to_dense:
            block = _to_dense(block)
        return slice(start, end), block

    starts = chunk_starts(length, chunk_size, start_chunk=start_chunk, selected=selected)
    if not read_ahead:
        for start in _releasing(starts):
            yield read(start)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cx_read_ahead") as pool:
        pending = pool.submit(read, starts[0]) if starts else None
        for i in _releasing(range(len(starts))):
            chunk = pending.result()
            pending = pool.submit(read, starts[i + 1]) if i + 1 < len(starts) else None
            yield chunk


def chunk_starts(
    length: int, chunk_size: int, *, start_chunk: int = 0, selected: np.ndarray | None = None,
) -> list[int]:
    """First index of each chunk :func:`iter_matrix_chunks` reads: every
    ``chunk_size``-th from chunk ``start_chunk`` on; with ``selected``, each
    chunk starts at the first selected entry the previous one left uncovered.

    Unselected stretches are never read, and chunks align with selected runs
    -- a few perturbations of a file sorted by perturbation are read as
    their own row ranges, not as the whole fixed-grid chunks they touch.
    Covering the selected entries greedily this way takes the fewest chunks
    of ``chunk_size`` possible, so never more than the fixed grid; when every
    entry is selected it is the grid."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive; received {chunk_size}")
    offset = start_chunk * chunk_size
    if selected is None:
        return list(range(offset, length, chunk_size))
    if start_chunk:
        # Chunk k of a selection is not rows k * chunk_size on: no grid to resume on.
        raise ValueError("start_chunk counts fixed-grid chunks and cannot be combined with selected")
    if len(selected) != length:
        raise ValueError(f"selected has {len(selected)} entries for an axis of {length}")
    rows = np.flatnonzero(np.asarray(selected, dtype=bool))
    starts: list[int] = []
    position = 0
    while position < rows.size:
        start = int(rows[position])
        starts.append(start)
        position = int(np.searchsorted(rows, start + chunk_size, side="left"))
    return starts


def _decoded_block_reader(matrix, fmt: str | None, axis: int, n_obs: int, n_vars: int):
    """``read_block`` for a backed matrix streamed along its fast axis, else
    ``None``.

    ``read_block(start, end)`` returns exactly what ``matrix[start:end]``
    (rows) or ``matrix[:, start:end]`` (columns) would. For a sparse matrix it
    slices ``data``/``indices`` itself against an ``indptr`` read once, which
    is about twice as fast as anndata's backed slicing even uncompressed
    (a 7.4 M-cell CSR file: 150 vs 65 million non-zeros per second), and
    inflates compressed HDF5 chunks on a thread pool instead of on the calling
    thread. A dense matrix gets a reader only when it is compressed; every
    other access pattern keeps the plain slicing path.
    """
    if isinstance(matrix, h5py.Dataset):
        if axis != 0 or matrix.ndim != 2 or not supports_parallel_read(matrix):
            return None
        return lambda start, end: read_rows(matrix, start, end)

    fast = (fmt == "csr" and axis == 0) or (fmt == "csc" and axis == 1)
    group = getattr(matrix, "group", None)
    if not fast or not isinstance(group, h5py.Group):
        return None
    data_ds, indices_ds = group["data"], group["indices"]
    indptr = group["indptr"][:]
    # Build blocks with the same class anndata's own slicing returns.
    probe = matrix[0:1] if axis == 0 else matrix[:, 0:1]
    cls = type(probe)

    def read_block(start: int, end: int):
        lo, hi = int(indptr[start]), int(indptr[end])
        shape = (end - start, n_vars) if axis == 0 else (n_obs, end - start)
        return cls(
            (_read_range(data_ds, lo, hi), _read_range(indices_ds, lo, hi), indptr[start : end + 1] - lo),
            shape=shape,
        )

    return read_block


def _read_range(ds: h5py.Dataset, lo: int, hi: int) -> np.ndarray:
    """``ds[lo:hi]``, its compressed chunks inflated on threads when the
    codec can (:func:`~crispyx.io.codec.read_rows`)."""
    return read_rows(ds, lo, hi) if supports_parallel_read(ds) else ds[lo:hi]


#: Bytes of a sparse matrix's ``data`` and ``indices`` read at a time when
#: its entries are gathered across its slow axis (:class:`_SlowAxisGather`):
#: what such a read holds beyond its result.
_SLOW_AXIS_BLOCK_BYTES = 64 << 20


@njit(cache=True, nogil=True)
def _count_kept(indptr, indices, position, counts) -> int:
    """Into ``counts``, each major vector's entries (``indptr`` local to a
    block) whose minor index ``i`` has ``position[i] >= 0``; their total."""
    total = 0
    for m in range(indptr.shape[0] - 1):
        kept = 0
        for j in range(indptr[m], indptr[m + 1]):
            if position[indices[j]] >= 0:
                kept += 1
        counts[m] = kept
        total += kept
    return total


@njit(cache=True, nogil=True)
def _copy_kept(indptr, indices, data, position, out_minor, out_data) -> None:
    """The entries :func:`_count_kept` counts, in order, each at minor index
    ``position[i]``."""
    k = 0
    for m in range(indptr.shape[0] - 1):
        for j in range(indptr[m], indptr[m + 1]):
            new = position[indices[j]]
            if new >= 0:
                out_minor[k] = new
                out_data[k] = data[j]
                k += 1


class _SlowAxisGather:
    """Entries of a backed sparse matrix at chosen minor indices -- columns
    of a CSR matrix, rows of a CSC one -- read along its major axis
    :data:`_SLOW_AXIS_BLOCK_BYTES` of ``data`` and ``indices`` at a time.

    Any read across the slow axis has to read the whole matrix. anndata's
    slicing reads all of it into memory at once, for every read; this holds
    one block and the result, and returns what that slicing returns: the
    same sparse class, the entries in the same order. ``evict`` is told the
    bytes of each block read (:class:`~crispyx._core.budget._EvictEvery`).
    The kernels are single-threaded (a gather may run on a read-ahead thread
    beside the caller's own numba kernels) and release the GIL.
    """

    def __init__(self, matrix, evict: Callable[[int], None] | None = None) -> None:
        group = matrix.group
        self.fmt = _detect_backed_sparse_format(matrix)
        self.n_major, self.n_minor = matrix.shape if self.fmt == "csr" else matrix.shape[::-1]
        self.data, self.indices = group["data"], group["indices"]
        self.indptr = group["indptr"][:]
        self.bands = _contiguous_bands(
            np.diff(self.indptr), per_item_bytes=self.data.dtype.itemsize + self.indices.dtype.itemsize,
            budget_bytes=_SLOW_AXIS_BLOCK_BYTES,
        )
        self.evict = evict
        # The class anndata's own slicing returns (a scipy matrix or array).
        self.cls = type(matrix[0:1] if self.fmt == "csr" else matrix[:, 0:1])

    def position(self, kept: np.ndarray | slice) -> tuple[np.ndarray, int]:
        """The ``position`` array that keeps minor indices ``kept`` (a slice,
        or ascending indices) at ``0, 1, ...``, and their number."""
        dtype = np.int32 if self.n_minor <= np.iinfo(np.int32).max else np.int64
        position = np.full(self.n_minor, -1, dtype=dtype)
        n_kept = position[kept].size
        position[kept] = np.arange(n_kept, dtype=dtype)
        return position, n_kept

    def __call__(self, position: np.ndarray, n_kept: int):
        """The entries whose minor index ``i`` has ``position[i] >= 0``, at
        minor index ``position[i]``: rows x ``n_kept`` columns of a CSR
        matrix, ``n_kept`` rows x columns of a CSC one."""
        counts = np.empty(self.n_major, dtype=np.int64)
        minors, values = [], []
        for b0, b1 in (self.bands if n_kept else ()):
            lo, hi = int(self.indptr[b0]), int(self.indptr[b1])
            indices, data = _read_range(self.indices, lo, hi), _read_range(self.data, lo, hi)
            if self.evict is not None:
                self.evict(indices.nbytes + data.nbytes)
            local = self.indptr[b0 : b1 + 1] - lo
            n = _count_kept(local, indices, position, counts[b0:b1])
            minor, value = np.empty(n, dtype=position.dtype), np.empty(n, dtype=data.dtype)
            _copy_kept(local, indices, data, position, minor, value)
            minors.append(minor)
            values.append(value)
            del indices, data
        if not n_kept:
            counts[:] = 0
        nnz = int(counts.sum())
        index = np.int32 if max(nnz, n_kept) <= np.iinfo(np.int32).max else np.int64
        indptr = np.zeros(self.n_major + 1, dtype=index)
        np.cumsum(counts, out=indptr[1:])
        minor = np.concatenate(minors).astype(index, copy=False) if minors else np.empty(0, dtype=index)
        value = np.concatenate(values) if values else np.empty(0, dtype=self.data.dtype)
        shape = (self.n_major, n_kept) if self.fmt == "csr" else (n_kept, self.n_major)
        return self.cls((value, minor, indptr), shape=shape)


def _slow_axis_block_reader(matrix, fmt: str | None, axis: int, evict: Callable[[int], None] | None):
    """``read_block(start, end)`` for a backed sparse matrix streamed across
    its slow axis -- what ``matrix[:, start:end]`` of a CSR matrix or
    ``matrix[start:end]`` of a CSC one returns, gathered by
    :class:`_SlowAxisGather` -- else ``None``."""
    slow = (fmt == "csr" and axis == 1) or (fmt == "csc" and axis == 0)
    if not slow or not isinstance(getattr(matrix, "group", None), h5py.Group):
        return None
    gather = _SlowAxisGather(matrix, evict)

    def read_block(start: int, end: int):
        return gather(*gather.position(slice(start, end)))

    return read_block


def read_in_other_layout(matrix):
    """A backed CSR matrix read into memory as CSC, or a CSC one as CSR: the
    same matrix, stored so that slices across the file's slow axis are cheap.

    Two passes along the file's fast axis, :data:`_SLOW_AXIS_BLOCK_BYTES` of
    ``data`` and ``indices`` at a time -- each vector's entries counted, then
    every entry scattered into place (:func:`_scatter_band`, a stable counting
    sort) -- so memory holds the copy (:func:`other_layout_bytes`) and a
    block. Entries are copied as stored, explicit zeros included, in order
    within each vector; the class is the other layout's of what anndata's
    slicing returns (a scipy matrix or array).
    """
    group = matrix.group
    fmt = _detect_backed_sparse_format(matrix)
    n_minor = matrix.shape[1] if fmt == "csr" else matrix.shape[0]
    data_ds, indices_ds = group["data"], group["indices"]
    indptr = group["indptr"][:]
    nnz = int(indptr[-1])
    index = _index_dtype(nnz, matrix.shape)
    bands = _contiguous_bands(
        np.diff(indptr), per_item_bytes=data_ds.dtype.itemsize + indices_ds.dtype.itemsize,
        budget_bytes=_SLOW_AXIS_BLOCK_BYTES,
    )
    evict = _EvictEvery(read=[group.file.filename])
    counts = np.zeros(n_minor, dtype=np.int64)
    for b0, b1 in bands:
        indices = _read_range(indices_ds, int(indptr[b0]), int(indptr[b1]))
        evict(indices.nbytes)
        counts += np.bincount(indices, minlength=n_minor)
    out_indptr = np.zeros(n_minor + 1, dtype=index)
    np.cumsum(counts, out=out_indptr[1:])
    del counts
    out_data, out_indices = np.empty(nnz, dtype=data_ds.dtype), np.empty(nnz, dtype=index)
    offset = out_indptr[:-1].astype(np.int64)
    for b0, b1 in bands:
        lo, hi = int(indptr[b0]), int(indptr[b1])
        indices, data = _read_range(indices_ds, lo, hi), _read_range(data_ds, lo, hi)
        evict(indices.nbytes + data.nbytes)
        _scatter_band(indptr[b0 : b1 + 1] - lo, indices, data, b0, 0, n_minor, offset, out_data, out_indices)
        del indices, data
    probe = matrix[0:1] if fmt == "csr" else matrix[:, 0:1]
    cls = type(probe.asformat("csc" if fmt == "csr" else "csr"))  # a scipy array or matrix, as anndata gives
    return cls((out_data, out_indices, out_indptr), shape=matrix.shape)


def read_matrix_rows(matrix, rows: "slice | np.ndarray"):
    """``matrix[rows]`` -- the rows ``rows`` (a slice, indices or a mask) of
    a matrix in memory or backed -- in bounded memory whatever its layout.

    The rows of a backed CSC matrix are gathered from blocks of its columns
    (:class:`_SlowAxisGather`), where indexing it would read it whole into
    memory: one pass over the file, holding the rows and a block, its pages
    evicted as a stream's are (:class:`~crispyx._core.budget._EvictEvery`). Any other
    matrix is indexed, consecutive indices as one slice (one read of a
    backed CSR matrix instead of one per row).
    """
    if not isinstance(rows, slice):
        rows = np.asarray(rows)
        if not rows.size and rows.dtype != bool:
            rows = rows.astype(np.intp)  # [] became float64, which indexes nothing
        rows = _rows_as_slice(rows, matrix.shape[0])
    slow = _detect_backed_sparse_format(matrix) == "csc" and isinstance(getattr(matrix, "group", None), h5py.Group)
    if not slow:
        return matrix[rows]
    if isinstance(rows, np.ndarray) and rows.dtype.kind in "iu" and not (np.diff(rows) > 0).all():
        # Gathered rows come in the file's order: read each once, then order them.
        unique, inverse = np.unique(rows, return_inverse=True)
        return read_matrix_rows(matrix, unique)[inverse]
    gather = _SlowAxisGather(matrix, evict=_EvictEvery(read=[matrix.group.file.filename]))
    return gather(*gather.position(rows))


def _to_dense(matrix: np.ndarray) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix)


def _ensure_csr(matrix: np.ndarray | sp.spmatrix, *, dtype: np.dtype | None = None) -> sp.csr_matrix:
    """Convert the provided matrix to CSR format."""

    if sp.isspmatrix_csr(matrix):
        csr = matrix
    elif sp.issparse(matrix):
        csr = matrix.tocsr()
    else:
        dense = np.asarray(matrix)
        csr = sp.csr_matrix(dense.astype(np.float32) if dense.dtype == np.float16 else dense)  # no float16 in scipy.sparse
    if dtype is not None and csr.dtype != dtype:
        csr = csr.astype(dtype)
    return csr


def _extract_csr_components_dense(
    block: np.ndarray,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract CSR data, indices, and row_nnz from dense block efficiently.
    
    Uses numba-accelerated parallel extraction when available (60x faster),
    falling back to numpy vectorized operations otherwise.
    
    Parameters
    ----------
    block
        Dense 2D array of shape (n_rows, n_cols).
    dtype
        Target dtype for data array.
        
    Returns
    -------
    tuple
        (data, indices, row_nnz, total_nnz) where data and indices are flattened
        CSR components and row_nnz is counts per row.
    """
    if block.size == 0:
        empty_data = np.array([], dtype=dtype)
        empty_indices = np.array([], dtype=np.int32)
        empty_nnz = np.zeros(block.shape[0], dtype=np.int64)
        return empty_data, empty_indices, empty_nnz, 0
    
    # Ensure C-contiguous for numba
    if not block.flags['C_CONTIGUOUS']:
        block = np.ascontiguousarray(block)

    # Use numba-accelerated parallel extraction (60x faster than scipy)
    row_nnz = _numba_count_row_nnz(block)
    indptr = np.zeros(block.shape[0] + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(row_nnz)
    total_nnz = int(indptr[-1])

    if total_nnz == 0:
        return np.array([], dtype=dtype), np.array([], dtype=np.int32), row_nnz, 0

    data = np.empty(total_nnz, dtype=dtype)
    indices = np.empty(total_nnz, dtype=np.int32)
    _numba_extract_csr_data(block.astype(dtype, copy=False), indptr, data, indices)

    return data, indices, row_nnz, total_nnz


@dataclass(frozen=True)
class _RowSegment:
    """Rows of one source matrix to stream into an output matrix:
    ``cell_mask`` picks the rows (kept in source order) and ``gene_indices``
    the columns, in output order (``-1``: a gene the source lacks, written as
    zeros). ``key`` is the matrix's place in the file, ``"X"`` or
    ``"layers/<name>"``."""

    source_path: Path
    key: str
    cell_mask: np.ndarray
    gene_indices: np.ndarray
    #: When set, the rows are read from the path this context yields (a
    #: temporary CSR copy of a CSC source), entered only while this segment
    #: streams, so one source's copy exists at a time.
    rows_from: Callable[[], AbstractContextManager[Path]] | None = None


@contextmanager
def _open_matrix(path: Path, key: str) -> Iterator[Any]:
    """The matrix at ``key`` of the h5ad at ``path``, backed (a sparse
    dataset, or an HDF5 dataset when dense). Nothing else in the file is
    read: an AnnData opened with ``backed="r"`` loads every layer, ``obsm``
    and ``obsp`` into memory."""
    with h5py.File(path, "r") as handle:
        elem = handle[key]
        yield sparse_dataset(elem) if isinstance(elem, h5py.Group) else elem


def _expression_source(path: Path, *, use_raw: bool | None, layer: str | None, name: str) -> tuple[str, pd.DataFrame]:
    """The matrix Scanpy's ``use_raw`` and ``layer`` select, as Scanpy
    selects it, and its ``var``: ``layers[layer]``; else ``raw`` when the
    file has one and ``use_raw`` is not ``False``; else ``X``."""
    with h5py.File(path, "r") as handle:
        has_raw = "raw" in handle and "X" in handle["raw"]
        if layer is not None and use_raw:
            raise ValueError(f"{name}: pass use_raw=True or layer, not both")
        if use_raw and not has_raw:
            raise ValueError(f"{name}: use_raw=True, but {path} has no raw")
        if layer is None and has_raw and use_raw is not False:
            return "raw/X", read_elem(handle["raw/var"])
    return ("X" if layer is None else f"layers/{layer}"), load_var(path)


def _selected_columns(matrix, columns: np.ndarray) -> sp.csr_matrix:
    """Every row of the backed ``matrix`` at ``columns`` (in that order), as
    CSR, read on its fast axis: a CSR or dense matrix a row chunk at a time
    keeping those columns, a CSC one only in the column blocks that hold
    one. Memory: about twice the result for a CSR or dense matrix (its
    sliced chunks, then their stack); for a CSC one, the column blocks and
    their stacked copy, then that copy and the CSR result."""
    columns = np.asarray(columns, dtype=np.int64)
    n_obs, n_vars = matrix.shape
    if n_obs == 0 or columns.size == 0:  # nothing to stack
        return sp.csr_matrix((n_obs, columns.size), dtype=matrix.dtype)
    if _detect_backed_sparse_format(matrix) != "csc":
        chunks = iter_matrix_chunks(
            None, axis=0, matrix=matrix, chunk_size=calculate_optimal_chunk_size(n_obs, n_vars), convert_to_dense=False,
        )
        return sp.vstack([sp.csr_matrix(block)[:, columns] for _, block in chunks], format="csr")
    held = np.unique(columns)
    selected = np.zeros(n_vars, dtype=bool)
    selected[held] = True
    parts = [
        sp.csc_matrix(block)[:, selected[slc]]
        for slc, block in iter_matrix_chunks(
            None, axis=1, matrix=matrix, chunk_size=calculate_optimal_gene_chunk_size(n_obs, n_vars),
            convert_to_dense=False, selected=selected,
        )
    ]
    held_columns = sp.hstack(parts, format="csc")
    del parts
    if not np.array_equal(held, columns):
        held_columns = held_columns[:, np.searchsorted(held, columns)]
    return held_columns.tocsr()


def _segment_blocks(segment: _RowSegment, chunk_size: int) -> Iterator[Any]:
    """The selected rows and columns of ``segment``, a row chunk at a time.
    Chunks without a selected row are not read, and the columns are not
    re-indexed when the segment keeps all of them in order."""
    rows_from = segment.rows_from() if segment.rows_from is not None else nullcontext(segment.source_path)
    with rows_from as path, _open_matrix(path, segment.key) as matrix:
        all_columns = _keeps_all_columns(segment.gene_indices, matrix.shape[1])
        zero_filled = bool(segment.gene_indices.size) and segment.gene_indices.min() < 0
        for slc, block in iter_matrix_chunks(
            None, axis=0, chunk_size=chunk_size, convert_to_dense=False, matrix=matrix,
            selected=segment.cell_mask,
        ):
            local_mask = segment.cell_mask[slc]
            if not local_mask.all():
                block = block[local_mask]
            if all_columns:
                yield block
            elif not segment.gene_indices.size:
                yield block[:, []]
            else:
                if zero_filled:  # index -1 takes an appended column of zeros
                    if sp.issparse(block):
                        block = sp.hstack([block, sp.csr_matrix((block.shape[0], 1), dtype=block.dtype)], format="csr")
                    else:
                        block = np.hstack([block, np.zeros((block.shape[0], 1), dtype=block.dtype)])
                yield block[:, segment.gene_indices]


def _keeps_all_columns(gene_indices: np.ndarray, n_vars: int) -> bool:
    return gene_indices.size == n_vars and np.array_equal(gene_indices, np.arange(n_vars))


def _segment_row_nnz(segment: _RowSegment) -> tuple[np.ndarray, np.dtype] | None:
    """Non-zeros of each selected row and the data dtype, read from
    ``indptr`` alone, when ``segment`` keeps every column of a CSR matrix in
    order; ``None`` otherwise (the rows must then be read to count them)."""
    with h5py.File(segment.source_path, "r") as handle:
        elem = handle[segment.key]
        if (
            not isinstance(elem, h5py.Group)
            or _element_format(elem) != "csr"
            or not _keeps_all_columns(segment.gene_indices, int(elem.attrs["shape"][1]))
        ):
            return None
        return np.diff(elem["indptr"][:])[segment.cell_mask], elem["data"].dtype


def _looks_like_counts(values: np.ndarray) -> bool:
    """Whether ``values`` are all finite, non-negative integers, up to the
    rounding noise a float pipeline leaves (``2.0000001``); callers round.

    The noise allowed is absolute -- ``1e-6``, or two units in the last place
    of the value in its own dtype where that is larger -- so a large value
    with a real fractional part (``612345.4``) is not taken for a count."""
    if values.dtype.kind in "biu":
        return values.size == 0 or values.min() >= 0
    if not (np.isfinite(values).all() and (values >= 0).all()):
        return False
    tolerance = np.maximum(1e-6, 2 * np.spacing(values))
    return bool((np.abs(values - np.rint(values)) <= tolerance).all())


def _validate_counts_chunk(chunk: np.ndarray | sp.spmatrix, *, context: str) -> None:
    """Raise unless a chunk's values are non-negative integer counts.

    For functions that transform raw counts themselves (thinning them,
    normalising them): given already normalised or log-transformed data they
    would otherwise not fail but silently return something meaningless.
    """
    values = chunk.data if sp.issparse(chunk) else np.asarray(chunk)
    if not _looks_like_counts(values):
        raise ValueError(
            f"{context} needs raw counts, but X holds non-integer, negative or "
            "non-finite values (already normalised or log-transformed?). Pass a "
            "file, or point X at a layer, of raw integer counts."
        )


def _contiguous_bands(
    counts: np.ndarray, *, per_item_bytes: int, budget_bytes: float,
) -> list[tuple[int, int]]:
    """Split ``range(len(counts))`` into contiguous ``(start, stop)`` bands.

    Each band's ``sum(counts) * per_item_bytes`` stays within ``budget_bytes``
    where possible; a single index whose count alone exceeds the budget gets
    a band of its own (it cannot be split). One band covering everything is
    returned when the total fits.
    """
    n = len(counts)
    max_items = max(1, int(budget_bytes // per_item_bytes))
    cumulative = np.cumsum(counts, dtype=np.int64)
    if n == 0 or cumulative[-1] <= max_items:
        return [(0, n)]
    bands: list[tuple[int, int]] = []
    start = 0
    while start < n:
        before = int(cumulative[start - 1]) if start else 0
        stop = int(np.searchsorted(cumulative, before + max_items, side="right"))
        stop = max(stop, start + 1)
        bands.append((start, stop))
        start = stop
    return bands


@njit(cache=True)
def _scatter_band(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    major0: int,
    lo: int,
    hi: int,
    offset: np.ndarray,
    out_vals: np.ndarray,
    out_minor: np.ndarray,
) -> None:
    """Scatter one compressed chunk's non-zeros that fall in band ``[lo, hi)``
    of the other axis into that band's transposed output buffers.

    The chunk is CSR (rows ``major0 + r``, column ``indices``) for CSC output,
    or CSC (columns ``major0 + c``, row ``indices``) for CSR output.
    ``offset[k]`` is the next free position for band key ``lo + k`` and is
    advanced in place. One linear pass in source order: each key's values
    keep source order within and across chunks, a stable counting sort.
    """
    for m in range(indptr.shape[0] - 1):
        minor = major0 + m
        for j in range(indptr[m], indptr[m + 1]):
            k = indices[j]
            if lo <= k < hi:
                pos = offset[k - lo]
                out_vals[pos] = data[j]
                out_minor[pos] = minor
                offset[k - lo] = pos + 1


def calculate_optimal_chunk_size(
    n_obs: int,
    n_vars: int,
    available_memory_gb: float | None = None,
    safety_factor: float = 8.0,
    min_chunk: int = 512,
    max_chunk: int = 4096,
) -> int:
    """Calculate optimal chunk size based on dataset dimensions and available memory.
    
    Parameters
    ----------
    n_obs
        Number of observations (cells) in the dataset.
    n_vars
        Number of variables (genes) in the dataset.
    available_memory_gb
        Available memory in gigabytes. If None, auto-detects using psutil.
    safety_factor
        Safety multiplier to account for overhead (default 8.0 for backed operations).
    min_chunk
        Minimum chunk size to return (default 512).
    max_chunk
        Maximum chunk size to return (default 4096).
    
    Returns
    -------
    int
        Recommended chunk size, clamped to [min_chunk, max_chunk].
    
    Examples
    --------
    >>> calculate_optimal_chunk_size(100000, 20000, available_memory_gb=32)
    2000
    """
    if available_memory_gb is None:
        available_memory_gb = _default_budget_bytes() / 1e9
    
    # Calculate chunk size based on memory
    # Each chunk uses approximately: chunk_size * n_vars * 8 bytes (float64)
    # Multiply by safety_factor for overhead
    bytes_per_chunk = max(n_vars, 1) * 8 * safety_factor  # a matrix of no genes: any chunk
    max_chunk_from_memory = int((available_memory_gb * 1e9) / bytes_per_chunk)
    
    # Clamp to reasonable range
    chunk_size = max(min_chunk, min(max_chunk, max_chunk_from_memory))
    
    logger.info(
        f"Calculated chunk size: {chunk_size} "
        f"(dataset: {n_obs} cells × {n_vars} genes, "
        f"available memory: {available_memory_gb:.1f}GB)"
    )
    
    return chunk_size


def calculate_optimal_gene_chunk_size(
    n_obs: int,
    n_vars: int,
    n_groups: int | None = None,
    available_memory_gb: float | None = None,
    safety_factor: float = 8.0,
    memory_fraction: float = 0.5,
    min_chunk: int = 32,
    max_chunk: int = 512,
) -> int:
    """Calculate optimal gene chunk size for column-wise operations.
    
    For operations that iterate over genes (columns), such as Wilcoxon tests,
    each chunk loads all cells for a subset of genes. Memory usage is dominated
    by n_obs × chunk_size rather than chunk_size × n_vars.
    
    Enhanced to account for the number of perturbation groups, which significantly
    impacts memory usage due to output array allocation.
    
    Parameters
    ----------
    n_obs
        Number of observations (cells) in the dataset.
    n_vars
        Number of variables (genes) in the dataset.
    n_groups
        Number of perturbation groups. If provided, used to estimate memory
        for output arrays. Large group counts require smaller chunks.
    available_memory_gb
        Available memory in gigabytes. If None, auto-detects using psutil.
    safety_factor
        Safety multiplier to account for overhead (default 8.0).
    memory_fraction
        Fraction of available memory to use (default 0.5). Leave headroom
        for memory-mapped arrays and system overhead.
    min_chunk
        Minimum chunk size to return (default 32).
    max_chunk
        Maximum chunk size to return (default 512).
    
    Returns
    -------
    int
        Recommended gene chunk size, clamped to [min_chunk, max_chunk].
    
    Examples
    --------
    >>> calculate_optimal_gene_chunk_size(100000, 20000, available_memory_gb=32)
    512
    >>> calculate_optimal_gene_chunk_size(4000000, 38000, n_groups=18000, available_memory_gb=128)
    64
    """
    if available_memory_gb is None:
        available_memory_gb = _default_budget_bytes() / 1e9
    
    # Usable memory = fraction of available (default 50%)
    usable_memory_bytes = available_memory_gb * memory_fraction * 1e9
    
    # Base memory: dense conversion of n_obs × chunk_size (float64)
    base_memory_per_gene = n_obs * 8
    
    # Group memory: output arrays of n_groups × chunk_size (float64) × ~8 arrays
    # (effect, u_stat, pvalue, z_score, lfc, pts, pts_rest, order)
    group_memory_per_gene = (n_groups * 8 * 8) if n_groups else 0
    
    # Total memory per gene with safety factor
    total_memory_per_gene = (base_memory_per_gene + group_memory_per_gene) * safety_factor
    
    # Calculate max chunk from memory
    max_chunk_from_memory = int(usable_memory_bytes / total_memory_per_gene) if total_memory_per_gene > 0 else max_chunk
    
    # Dynamic max_chunk based on n_groups (datasets with many groups need smaller chunks)
    effective_max_chunk = max_chunk
    if n_groups is not None:
        if n_groups > 10000:
            effective_max_chunk = min(effective_max_chunk, 128)
        elif n_groups > 5000:
            effective_max_chunk = min(effective_max_chunk, 256)
        elif n_groups > 2000:
            effective_max_chunk = min(effective_max_chunk, 384)
    
    # Cell-count-based caps for very large datasets (Wilcoxon ranking is memory-intensive)
    # On memory-constrained machines (< 32 GB available) these caps act as hard safety guards
    # to avoid OOM. On large-memory machines the memory-formula above (max_chunk_from_memory)
    # already accounts for available RAM, so over-riding it with small fixed values would be
    # unnecessarily conservative — e.g. Feng-gwsf on 128 GB can safely use 384-gene chunks.
    _CELL_COUNT_CAP_MEMORY_THRESHOLD_GB = 32.0
    if available_memory_gb < _CELL_COUNT_CAP_MEMORY_THRESHOLD_GB:
        if n_obs > 1_000_000:
            effective_max_chunk = min(effective_max_chunk, 32)   # Very conservative for >1M cells
        elif n_obs > 500_000:
            effective_max_chunk = min(effective_max_chunk, 64)   # Conservative for >500K cells
        elif n_obs > 300_000:
            effective_max_chunk = min(effective_max_chunk, 128)  # Moderate for >300K cells
    # else: trust max_chunk_from_memory (computed from available_memory_gb above)

    # Additional cell-count cap for ALL memory tiers: the per-chunk transient memory
    # for Wilcoxon (dense block + control presort + pert stacking) scales as
    # ~n_obs × chunk × 12 bytes. On high-cell datasets this can exceed 5% of available
    # memory per chunk, causing glibc arena fragmentation across many chunks.
    _PER_CHUNK_BUDGET_FRACTION = 0.05
    per_chunk_bytes_per_gene = n_obs * 12  # dense(f32) + ctrl(f64) + pert(f32)
    per_chunk_budget = available_memory_gb * _PER_CHUNK_BUDGET_FRACTION * 1e9
    if per_chunk_bytes_per_gene > 0 and per_chunk_bytes_per_gene * effective_max_chunk > per_chunk_budget:
        cell_cap = max(min_chunk, int(per_chunk_budget / per_chunk_bytes_per_gene))
        effective_max_chunk = min(effective_max_chunk, cell_cap)
    
    # Clamp to reasonable range
    chunk_size = max(min_chunk, min(effective_max_chunk, max_chunk_from_memory))
    
    logger.info(
        f"Calculated gene chunk size: {chunk_size} "
        f"(dataset: {n_obs} cells × {n_vars} genes, "
        f"groups: {n_groups or 'unknown'}, "
        f"available memory: {available_memory_gb:.1f}GB)"
    )
    
    return chunk_size


def wilcoxon_gene_bytes(n_obs: int, n_groups: int) -> int:
    """What one gene of a Wilcoxon chunk holds: its cells dense (float32),
    the control's presorted (float64) and the perturbations' stacked
    (float32), and every group's results and work arrays for it (about
    sixteen float64)."""
    return n_obs * 12 + n_groups * 128


def calculate_wilcoxon_chunk_size(
    n_obs: int,
    n_vars: int,
    *,
    n_groups: int = 0,
    available_memory_gb: float | None = None,
    min_chunk: int = 32,
    max_chunk: int = 4096,
) -> int:
    """Calculate optimal gene chunk size for Wilcoxon rank-sum tests.

    One gene chunk is held in memory at a time: the chunk's cells, densified,
    and every group's results for its genes, which are written to the result
    file before the next chunk is read. Per gene of the chunk that is

        transient ≈ n_obs × 12  +  n_groups × 128 bytes

    (dense float32 block + ctrl float64 presort + pert float32 stack; about
    sixteen per-group float64 result and work arrays). The budget is 15 % of
    ``available_memory_gb``, so a single chunk never exceeds ~1/7th of it.

    Unlike :func:`calculate_optimal_gene_chunk_size`, there is no separate
    ``n_groups`` cap: the group term above is what the groups cost.

    Parameters
    ----------
    n_obs
        Number of cells in the dataset.
    n_vars
        Number of genes in the dataset (used only for logging).
    n_groups
        Number of perturbations tested (0 when the caller holds no per-group
        results per chunk).
    available_memory_gb
        Available memory in GB.  When *None*, detected via :mod:`psutil`.
        On HPC nodes, pass the SLURM ``--mem`` value so the cap reflects the
        actual job allocation rather than system-wide free memory.
    min_chunk
        Floor for the returned chunk size (default 32).
    max_chunk
        Ceiling for the returned chunk size (default 4096).  The memory cap
        is applied *before* this ceiling, so ``max_chunk`` is only active for
        small/sparse datasets where the memory cap would be very large.

    Returns
    -------
    int
        Recommended gene chunk size, clamped to ``[min_chunk, max_chunk]``.

    Examples
    --------
    >>> # Feng-gwsnf: 396K cells, 128 GB → 4067
    >>> calculate_wilcoxon_chunk_size(396458, 32373, available_memory_gb=128)
    4067
    >>> # Feng-ts: 1.16M cells, 128 GB → 1378
    >>> calculate_wilcoxon_chunk_size(1161864, 33165, available_memory_gb=128)
    1378
    """
    if available_memory_gb is None:
        available_memory_gb = _default_budget_bytes() / 1e9

    _PER_CHUNK_BUDGET_FRACTION = 0.15
    per_chunk_budget = available_memory_gb * _PER_CHUNK_BUDGET_FRACTION * 1e9
    cell_cap = max(min_chunk, int(per_chunk_budget / wilcoxon_gene_bytes(n_obs, n_groups)))

    chunk_size = max(min_chunk, min(cell_cap, max_chunk))

    logger.info(
        f"Calculated Wilcoxon chunk size: {chunk_size} "
        f"(dataset: {n_obs} cells × {n_vars} genes, "
        f"available memory: {available_memory_gb:.1f}GB)"
    )

    return chunk_size


def h5ad_data_bytes(path: str | Path, *, uncompressed: bool = False) -> int:
    """Bytes the data of the h5ad at ``path`` occupies on disk (or would,
    ``uncompressed``), counting
    datasets reached through external links -- for a file written by
    :func:`standardize_dataset`, its source's matrices. The file's own size
    is only its metadata then, and sizing work from it underestimates by
    the whole matrix."""
    total = 0

    def add(_name: str, obj) -> None:
        nonlocal total
        if isinstance(obj, h5py.Dataset):
            total += (obj.nbytes if obj.shape is not None else 0) if uncompressed else obj.id.get_storage_size()

    with h5py.File(path, "r") as handle:
        for key in handle:
            node = handle[key]  # follows an external link
            if isinstance(node, h5py.Dataset):
                add(key, node)
            else:
                node.visititems(add)
                for name in node:  # links one level down (layers/<name>, raw/X)
                    if isinstance(node.get(name, getlink=True), h5py.ExternalLink):
                        target = node[name]
                        if isinstance(target, h5py.Dataset):
                            add(name, target)
                        else:
                            target.visititems(add)
    return total
