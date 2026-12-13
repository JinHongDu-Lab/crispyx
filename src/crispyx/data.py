"""Helpers for working with AnnData ``.h5ad`` files in a streaming friendly way."""

from __future__ import annotations

import logging
import os as _os
import re as _re
import socket as _socket
import tempfile
import threading
import time as _time
import weakref
import functools
import inspect
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, NamedTuple, Sequence

import h5py
import anndata as ad
from anndata.io import read_elem, sparse_dataset, write_elem
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._core import messages as _messages
from ._core.budget import (
    _EvictEvery,
    _detected_available_bytes,
    _is_ram_backed,
    _page_cache_is_charged,
    _releasing,
    _resolve_memory_limit_bytes,
    _resolve_n_jobs,
    release_freed_memory,
)
from ._core.checkpoint import _create_progress_context, run_fingerprint
from ._core.grouping import contiguous_ranges, label_strings
from ._core.checkpoint import KEY as _PROVENANCE_KEY, reusable, reuse_mismatch, stamp, write_stamp
from ._core.budget import (
    _free_bytes_at,
    assess_bytes,
    estimate_sparse_output_bytes,
    warn_if_disk_space_low,
)
from ._core.messages import format_bytes

logger = logging.getLogger(__name__)


from numba import njit, prange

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

ENSEMBL_PREFIXES = ("ENS", "FBgn", "YAL", "YBL", "YCL", "YDL", "YEL", "YFL", "YGL", "YHL", "YIL", "YJL", "YKL", "YLL", "YML", "YNL", "YOL", "YPL", "YQL", "YRL", "YSL", "YTL", "YUL", "YVL", "YWL", "YXL")


def is_dense_storage(path: str | Path) -> bool:
    """Check if h5ad file stores X matrix as dense array.
    
    Parameters
    ----------
    path
        Path to h5ad file.
        
    Returns
    -------
    bool
        True if X is stored as dense array, False if sparse (CSR/CSC).
    """
    with h5py.File(path, 'r') as f:
        if 'X' not in f:
            return False
        x_obj = f['X']
        if isinstance(x_obj, h5py.Dataset):
            # Dense array stored directly as dataset
            return True
        elif isinstance(x_obj, h5py.Group):
            # Check encoding-type attribute
            encoding = x_obj.attrs.get('encoding-type', b'')
            if isinstance(encoding, bytes):
                encoding = encoding.decode('utf-8')
            return encoding == 'array'
        return False


def get_matrix_storage_format(path: str | Path) -> str:
    """Detect matrix storage format in h5ad file.
    
    Parameters
    ----------
    path
        Path to h5ad file.
        
    Returns
    -------
    str
        One of: 'csr', 'csc', 'dense'
    """
    with h5py.File(path, 'r') as f:
        return _element_format(f['X']) if 'X' in f else 'dense'


def _element_format(elem: h5py.Group | h5py.Dataset) -> str:
    """'csr', 'csc' or 'dense' for a matrix element of an h5ad file."""
    if isinstance(elem, h5py.Group):
        encoding = elem.attrs.get('encoding-type', b'')
        if isinstance(encoding, bytes):
            encoding = encoding.decode('utf-8')
        if encoding == 'csc_matrix':
            return 'csc'
        if encoding == 'csr_matrix':
            return 'csr'
    return 'dense'


_MISSING = object()


def _read_h5ad_element(path: Path, key: str):
    """One element (``obs``, ``var``, ``uns/<key>``) of the h5ad at ``path``,
    decoded by anndata, without reading anything else."""
    _finish_interrupted_swaps(path)
    with h5py.File(path, "r") as handle:
        return read_elem(handle[key])


class _LazyFrameAccessor:
    """Provide a read-friendly view over ``obs``/``var`` tables with ``.load``."""

    def __init__(self, parent: "AnnData", attr: str) -> None:
        self._parent = parent
        self._attr = attr
        self._cache: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        if self._cache is None:
            # Only this table: materialising the AnnData would read X too
            # (a 151 GB QC output, to look up one obs column).
            loaded = _read_h5ad_element(self._parent._reading(), self._attr)
            if isinstance(loaded, pd.DataFrame):
                loaded = loaded.copy()
            else:
                loaded = pd.DataFrame(loaded)
            self._cache = loaded
        return self._cache

    def head(self, n: int = 5) -> pd.DataFrame:
        return self.load().head(n)

    def __len__(self) -> int:
        return len(self.load())

    def __iter__(self):  # pragma: no cover - passthrough for convenience
        return iter(self.load())

    def __getitem__(self, item):  # pragma: no cover - passthrough for convenience
        return self.load().__getitem__(item)

    def __getattr__(self, name: str):  # pragma: no cover - passthrough for convenience
        return getattr(self.load(), name)

    def __repr__(self) -> str:  # pragma: no cover - display preview
        frame = self.head()
        if frame.empty:
            return f"<{self._attr}: empty DataFrame>"
        return f"<{self._attr} preview>\n{frame}"


def _preview_uns_value(value: Any, n: int = 5) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.head(n)
    if isinstance(value, np.ndarray):
        return value[:n]
    if isinstance(value, Mapping):
        preview: dict[Any, Any] = {}
        for idx, (key, item) in enumerate(value.items()):
            if idx >= n:
                preview["…"] = "…"
                break
            preview[key] = _preview_uns_value(item, n)
        return preview
    if isinstance(value, (list, tuple)):
        return type(value)(value[:n])
    return value


class _LazyUnsEntry:
    """Deferred loader for a single ``uns`` key."""

    def __init__(self, parent: "AnnData", key: str) -> None:
        self._parent = parent
        self._key = key
        self._cache: Any = _MISSING

    def load(self) -> Any:
        if self._cache is _MISSING:
            self._cache = _read_h5ad_element(self._parent._reading(), f"uns/{self._key}")
        return self._cache

    def preview(self, n: int = 5) -> Any:
        return _preview_uns_value(self.load(), n)

    def __getattr__(self, name: str):  # pragma: no cover - passthrough for convenience
        return getattr(self.load(), name)

    def __getitem__(self, item):  # pragma: no cover - passthrough for convenience
        return self.load()[item]

    def __repr__(self) -> str:  # pragma: no cover - display preview
        return repr(self.preview())


class _LazyUnsMapping(Mapping[str, _LazyUnsEntry]):
    """Mapping-style accessor exposing ``uns`` keys with lazy loading."""

    def __init__(self, parent: "AnnData") -> None:
        self._parent = parent
        self._cache: dict[str, _LazyUnsEntry] = {}

    def _keys(self) -> list[str]:
        try:
            return list(self._parent.backed.uns.keys())
        except AttributeError:
            return []

    def __getitem__(self, key: str) -> _LazyUnsEntry:
        keys = self._keys()
        if key not in keys:
            raise KeyError(key)
        if key not in self._cache:
            self._cache[key] = _LazyUnsEntry(self._parent, key)
        return self._cache[key]

    def __iter__(self):  # pragma: no cover - passthrough for convenience
        return iter(self._keys())

    def __len__(self) -> int:
        return len(self._keys())

    def keys(self):  # pragma: no cover - convenience mirror
        return self._keys()

    def items(self):  # pragma: no cover - convenience mirror
        return [(key, self[key]) for key in self._keys()]

    def __repr__(self) -> str:  # pragma: no cover - display preview
        keys = self._keys()
        if not keys:
            return "<uns: empty>"
        previews = {key: self[key].preview() for key in keys}
        return repr(previews)


#: Every live wrapper, so a function that rewrites a file in place can close
#: this process's own read handles on it and drop the tables they cached
#: (:func:`_close_wrappers_on`).
_WRAPPERS: "weakref.WeakSet[AnnData]" = weakref.WeakSet()
#: Held to add a wrapper and to list them: a set cannot be listed while
#: another thread adds to it.
_WRAPPERS_LOCK = threading.Lock()


class AnnData:
    """Thin wrapper around a backed :class:`anndata.AnnData` handle."""

    def __init__(self, path: str | Path, *, mode: str = "r") -> None:
        """Open a backed AnnData wrapper.

        Parameters
        ----------
        path : str or Path
            Path to an ``.h5ad`` file.
        mode : str, optional
            HDF5 file access mode (default ``'r'``).
        """
        self.path = Path(path)
        self._mode = mode
        self._backed: ad.AnnData | None = None
        # The absolute path of the file this wrapper holds an open handle or
        # a table of, None while it holds nothing: a relative path names
        # another file once the working directory changes.
        self._held: str | None = None
        self._obs_view: _LazyFrameAccessor | None = None
        self._var_view: _LazyFrameAccessor | None = None
        self._uns_view: _LazyUnsMapping | None = None
        with _WRAPPERS_LOCK:
            _WRAPPERS.add(self)

    @property
    def filename(self) -> str:
        """Return the underlying filename for compatibility with Scanpy."""

        return str(self.path)

    def __fspath__(self) -> str:  # pragma: no cover - filesystem protocol
        return str(self.path)

    def __str__(self) -> str:  # pragma: no cover - helpful when printing paths
        return str(self.path)

    @property
    def backed(self) -> ad.AnnData:
        """Return the lazily opened backed AnnData handle."""

        if self._backed is None:
            self._backed = read_backed(self._reading(), mode=self._mode)
        return self._backed

    def _reading(self) -> Path:
        """``path``, recording the file it names now as one this wrapper holds
        something of (see :func:`_close_wrappers_on`). Reads go through the
        caller's path so that what crispyx echoes keeps its shape."""
        if self._held is None:
            self._held = _os.path.abspath(self.path)
        return self.path

    def close(self) -> None:
        """Close the underlying file handle if it is open."""

        if self._backed is not None:
            try:
                self._backed.file.close()
            finally:
                self._backed = None
        self._held = None
        self._obs_view = None
        self._var_view = None
        self._uns_view = None

    def to_memory(self) -> ad.AnnData:
        """Materialise the backed AnnData into memory."""

        _finish_interrupted_swaps(self.path)
        return ad.read_h5ad(str(self.path))

    @property
    def obs(self) -> _LazyFrameAccessor:
        """Lazy accessor for observation (cell) metadata."""
        if self._obs_view is None:
            self._obs_view = _LazyFrameAccessor(self, "obs")
        return self._obs_view

    @property
    def var(self) -> _LazyFrameAccessor:
        """Lazy accessor for variable (gene) metadata."""
        if self._var_view is None:
            self._var_view = _LazyFrameAccessor(self, "var")
        return self._var_view

    @property
    def uns(self) -> _LazyUnsMapping:
        """Lazy accessor for unstructured annotations."""
        if self._uns_view is None:
            self._uns_view = _LazyUnsMapping(self)
        return self._uns_view

    def __enter__(self) -> "AnnData":
        self.backed  # ensure handle is opened
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __getattr__(self, name: str):
        # Guard: during unpickling __init__ has not run yet so _backed doesn't
        # exist.  Without this guard, accessing self.backed calls self._backed
        # which triggers __getattr__("_backed") → infinite recursion.
        if "_backed" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.backed, name)

    def __getstate__(self) -> dict:
        """Return picklable state (path + mode only; file handle is not serialised)."""
        return {"path": self.path, "_mode": self._mode}

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle; file handle will be reopened lazily on next access."""
        self.path = state["path"]
        self._mode = state["_mode"]
        self._backed = None
        self._held = None
        self._obs_view = None
        self._var_view = None
        self._uns_view = None
        with _WRAPPERS_LOCK:
            _WRAPPERS.add(self)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"AnnData(path={self.path!s}, mode='{self._mode}')"

    def __del__(self) -> None:  # pragma: no cover - defensive cleanup
        try:
            self.close()
        except Exception:
            pass


def read_backed(path: str | Path, mode: Literal["r", "r+"] = "r") -> ad.AnnData:
    """Open an ``.h5ad`` file in backed mode, its matrices left on disk.

    ``X`` and every layer stay on disk and are read only as they are
    sliced; ``obs``, ``var``, ``uns``, ``obsm``, ``varm``, ``obsp``,
    ``varp`` and ``.raw``'s ``var`` are read into memory. This is
    ``anndata.read_h5ad(path, backed=mode)`` except for the layers, which
    anndata reads into memory in full -- each as large as ``X``.

    Close the file with ``adata.file.close()``; the layers, like ``X``,
    cannot be read after that. ``adata.to_memory()`` loads everything.
    """
    path = str(path)
    _finish_interrupted_swaps(path)
    with h5py.File(path, "r") as handle:
        if "encoding-type" not in handle.attrs:  # written by anndata < 0.7
            return ad.read_h5ad(path, backed=mode)
        slots = {key: read_elem(handle[_table_name(handle, key)]) for key in _IN_MEMORY_SLOTS
                 if _table_name(handle, key) in handle}
        raw = handle["raw"] if "raw" in handle else {}
        slots["raw"] = {key: read_elem(raw[key]) for key in ("var", "varm") if key in raw}
    adata = ad.AnnData(**slots, filename=path, filemode=mode)
    layers = adata.file["layers"] if "layers" in adata.file._file else {}
    for key in layers:
        adata.layers[key] = _lazy_matrix(layers[key])
    return adata


def _rows_as_slice(rows: np.ndarray) -> "slice | np.ndarray":
    """``rows`` as a slice when they are consecutive ascending indices, else
    as given. A slice of a backed CSR matrix is one read of its ``data`` and
    ``indices``; an index array (anndata's ``get_compressed_vectors``) is
    two or three reads per row, minutes of overhead over a million cells."""
    rows = np.asarray(rows)
    if rows.ndim == 1 and rows.size and rows.dtype.kind in "iu" and bool((np.diff(rows) == 1).all()):
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


def read_rows_csc(path: str | Path, rows: np.ndarray, chunk_rows: int = 4096) -> sp.csc_matrix:
    """The rows ``rows`` (ascending) of ``path``'s ``X`` as an in-memory CSC
    matrix, in the file's dtype, without stored zeros.

    Built in two passes over the rows, ``chunk_rows`` at a time -- the
    column counts, then the non-zeros scattered into place (as
    :func:`convert_to_csc` transposes) -- so memory peaks at the result plus
    one chunk, where reading CSR and converting holds both and more.
    """
    rows = np.asarray(rows)
    starts = range(0, rows.size, chunk_rows)
    backed = read_backed(path)
    try:
        n_cols = backed.n_vars

        def chunks():
            for start in _releasing(starts):
                chunk = sp.csr_matrix(backed.X[_rows_as_slice(rows[start:start + chunk_rows]), :])
                chunk.eliminate_zeros()
                yield start, chunk

        counts = np.zeros(n_cols, dtype=np.int64)
        dtype = None
        for _, chunk in chunks():
            counts += np.bincount(chunk.indices, minlength=n_cols)
            dtype = chunk.dtype
        indptr = np.concatenate([[0], np.cumsum(counts)])
        data = np.empty(int(indptr[-1]), dtype=dtype or np.float64)
        indices = np.empty(int(indptr[-1]), dtype=np.int32 if rows.size <= np.iinfo(np.int32).max else np.int64)
        offset = indptr[:-1].copy()
        for start, chunk in chunks():
            _scatter_band(chunk.indptr, chunk.indices, chunk.data, start, 0, n_cols, offset, data, indices)
    finally:
        backed.file.close()
    return sp.csc_matrix((data, indices, indptr), shape=(rows.size, n_cols))


# Read into memory by read_backed, as anndata's backed mode does.
_IN_MEMORY_SLOTS = ("obs", "var", "uns", "obsm", "varm", "obsp", "varp")


def _lazy_matrix(elem: h5py.Group | h5py.Dataset) -> Any:
    """An h5ad matrix element left on disk: a sparse dataset for CSR/CSC, the
    HDF5 dataset when dense; any other encoding is read into memory."""
    if isinstance(elem, h5py.Dataset):
        return elem
    if _element_format(elem) in ("csr", "csc"):
        return sparse_dataset(elem)
    return read_elem(elem)


# -----------------------------------------------------------------------------
# H5AD Write Helpers (for close-write-reopen pattern)
# -----------------------------------------------------------------------------


@contextmanager
def _h5ad_write_handle(path_or_file: "str | Path | h5py.File") -> Iterator[h5py.File]:
    """Yield an open-for-write h5py.File, accepting either a path or an
    already-open handle.

    Lets a caller writing many obsm/varm/obsp/varp keys in a loop open the
    destination once and pass the handle through, instead of every
    ``write_*_to_h5ad`` call reopening the same file.
    """
    if isinstance(path_or_file, h5py.File):
        yield path_or_file
    else:
        with h5py.File(path_or_file, "r+") as f:
            yield f


def write_obsm_to_h5ad(path: "str | Path | h5py.File", key: str, data: np.ndarray) -> None:
    """Write a dense array to obsm/{key} in an h5ad file.

    Parameters
    ----------
    path
        Path to the h5ad file, or an already-open ``h5py.File`` handle.
    key
        Key under obsm (e.g., 'X_pca').
    data
        Dense numpy array of shape (n_obs, n_dims).
    """
    with _h5ad_write_handle(path) as f:
        if "obsm" not in f:
            f.create_group("obsm")
        obsm = f["obsm"]
        if key in obsm:
            del obsm[key]
        ds = obsm.create_dataset(key, data=data, compression="gzip", compression_opts=4)
        ds.attrs["encoding-type"] = "array"
        ds.attrs["encoding-version"] = "0.2.0"


def write_varm_to_h5ad(path: "str | Path | h5py.File", key: str, data: np.ndarray) -> None:
    """Write a dense array to varm/{key} in an h5ad file.

    Parameters
    ----------
    path
        Path to the h5ad file, or an already-open ``h5py.File`` handle.
    key
        Key under varm (e.g., 'PCs').
    data
        Dense numpy array of shape (n_vars, n_dims).
    """
    with _h5ad_write_handle(path) as f:
        if "varm" not in f:
            f.create_group("varm")
        varm = f["varm"]
        if key in varm:
            del varm[key]
        ds = varm.create_dataset(key, data=data, compression="gzip", compression_opts=4)
        ds.attrs["encoding-type"] = "array"
        ds.attrs["encoding-version"] = "0.2.0"


def write_uns_dict_to_h5ad(path: "str | Path | h5py.File", key: str, data: dict) -> None:
    """Write a dict to uns/{key} in an h5ad file, encoded by anndata
    (:func:`anndata.io.write_elem`), so anndata reads it back without an
    ``OldFormatWarning``.

    Values may be scalars, strings, arrays, lists or tuples (written as
    arrays) and nested dicts; any other object is written as its ``str``.

    Parameters
    ----------
    path
        Path to the h5ad file, or an already-open ``h5py.File`` handle.
    key
        Key under uns (e.g., 'pca').
    data
        Dictionary with string keys and scalar/array values.
    """

    def _encodable(k: str, v):
        if isinstance(v, dict):
            return {sub_k: _encodable(sub_k, sub_v) for sub_k, sub_v in v.items()}
        if isinstance(v, (np.ndarray, list, tuple)):
            if isinstance(v, (list, tuple)) and any(isinstance(x, str) for x in v) and not all(
                    isinstance(x, str) for x in v):  # NumPy would make it text: the numbers would come back as strings
                raise TypeError(f"uns[{k!r}]: a list mixing text and other values is not written")
            arr = np.asarray(v)
            if arr.dtype.kind == "O":
                if not all(isinstance(x, str) for x in arr.ravel()):
                    # Text only: numbers or None would come back as the strings "1" or "None".
                    raise TypeError(f"uns[{k!r}]: an object array is written only when it holds strings")
                arr = arr.astype(str)
            return arr
        if isinstance(v, (str, bool, int, float, np.generic)):
            return v
        return str(v)

    encoded = {k: _encodable(k, v) for k, v in data.items()}
    with _h5ad_write_handle(path) as f:
        uns = f.require_group("uns")
        if "encoding-type" not in uns.attrs:
            uns.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
        if key in uns:
            del uns[key]
        write_elem(uns, key, encoded)


def write_obsp_to_h5ad(path: "str | Path | h5py.File", key: str, data: sp.spmatrix) -> None:
    """Write a sparse matrix to obsp/{key} in an h5ad file.

    Stores in CSR format following AnnData conventions.

    Parameters
    ----------
    path
        Path to the h5ad file, or an already-open ``h5py.File`` handle.
    key
        Key under obsp (e.g., 'distances', 'connectivities').
    data
        Sparse matrix of shape (n_obs, n_obs).
    """
    _write_pairwise_matrix_to_h5ad(path, "obsp", key, data)


def write_varp_to_h5ad(path: "str | Path | h5py.File", key: str, data: sp.spmatrix) -> None:
    """Write a sparse matrix to varp/{key} in an h5ad file.

    Stores in CSR format following AnnData conventions.

    Parameters
    ----------
    path
        Path to the h5ad file, or an already-open ``h5py.File`` handle.
    key
        Key under varp (e.g., a gene-gene network/correlation matrix).
    data
        Sparse matrix of shape (n_vars, n_vars).
    """
    _write_pairwise_matrix_to_h5ad(path, "varp", key, data)


def _write_pairwise_matrix_to_h5ad(
    path: "str | Path | h5py.File", group_name: str, key: str, data: sp.spmatrix
) -> None:
    csr = sp.csr_matrix(data)

    with _h5ad_write_handle(path) as f:
        if group_name not in f:
            f.create_group(group_name)
        parent = f[group_name]
        if key in parent:
            del parent[key]

        grp = parent.create_group(key)
        grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
        grp.attrs["encoding-version"] = np.bytes_("0.1.0")
        grp.attrs["shape"] = np.array(csr.shape, dtype=np.int64)
        grp.create_dataset("data", data=csr.data, compression="gzip", compression_opts=4)
        grp.create_dataset("indices", data=csr.indices)
        grp.create_dataset("indptr", data=csr.indptr)


def _copy_h5_object(obj: h5py.Group | h5py.Dataset, dest: h5py.Group, name: str, evict: _EvictEvery,
                    *, block_bytes: int = 64 << 20) -> None:
    """Copy the HDF5 group or dataset ``obj`` to ``dest[name]`` with its
    attributes and storage settings, links followed (a standardized file's
    ``raw/X`` is copied as the data it points to). A dataset larger than
    ``block_bytes`` is copied a block of rows at a time through ``evict``,
    so a copy of tens of GB keeps its pages out of a job's charged page
    cache, as the streaming writers do."""
    if isinstance(obj, h5py.Group):
        group = dest.create_group(name)
        group.attrs.update(obj.attrs)
        for key in obj:
            _copy_h5_object(obj[key], group, key, evict, block_bytes=block_bytes)
        return
    if obj.shape is None or obj.ndim == 0 or obj.nbytes <= block_bytes:
        obj.file.copy(obj, dest, name=name)
        evict(obj.nbytes if obj.shape is not None else 0)
        return
    parent, _, leaf = name.rpartition("/")
    group = dest.require_group(parent) if parent else dest
    # the source's creation properties: chunks, filters (plugins included) and fill value
    out = h5py.Dataset(h5py.h5d.create(group.id, leaf.encode(), obj.id.get_type(), obj.id.get_space(),
                                       dcpl=obj.id.get_create_plist()))
    out.attrs.update(obj.attrs)
    step = max(1, block_bytes * obj.shape[0] // obj.nbytes)
    if obj.chunks:  # whole chunks: each compressed chunk read and written once
        step = max(obj.chunks[0], step // obj.chunks[0] * obj.chunks[0])
    linked = _EvictEvery(obj.file.filename)  # the file read, when a link leads out of the source
    for start in range(0, obj.shape[0], step):
        block = obj[start:start + step]
        out[start:start + step] = block
        evict(block.nbytes)
        linked(block.nbytes)


def _copy_extra_slots(
    output_path: "str | Path",
    *,
    source: Any,
    obsm_keys: Sequence[str],
    varm_keys: Sequence[str],
    obsp_keys: Sequence[str],
    varp_keys: Sequence[str],
    cell_mask: np.ndarray | None,
    gene_mask: np.ndarray | None,
    row_order: np.ndarray | None = None,
) -> None:
    """Copy obsm/varm/obsp/varp from ``source`` (a backed AnnData, or
    :class:`_H5Slots` of an open h5ad) into ``output_path``, subsetting by ``cell_mask``/``gene_mask`` when given
    (``None`` means "copy unchanged", i.e. cell/gene identity doesn't
    change -- the case for :func:`downsample_counts`).

    Shared by :func:`write_filtered_subset` and :func:`_copy_slots_unchanged`
    so they don't independently re-implement (and risk drifting out of sync
    on) the same slot-preservation logic. All keys are written through one
    shared file handle rather than one open/close per key.
    """
    if not (obsm_keys or varm_keys or obsp_keys or varp_keys):
        return
    with h5py.File(output_path, "r+") as f:
        for key in obsm_keys:
            arr = np.asarray(source.obsm[key])
            if cell_mask is not None:
                arr = arr[cell_mask]
            if row_order is not None:
                arr = arr[row_order]
            write_obsm_to_h5ad(f, key, arr)
        for key in varm_keys:
            arr = np.asarray(source.varm[key])
            if gene_mask is not None:
                arr = arr[gene_mask]
            write_varm_to_h5ad(f, key, arr)
        for key in obsp_keys:
            mat = source.obsp[key]
            mat = mat.tocsr() if sp.issparse(mat) else np.asarray(mat)
            if cell_mask is not None:
                mat = mat[cell_mask][:, cell_mask]
            if row_order is not None:
                mat = mat[row_order][:, row_order]
            write_obsp_to_h5ad(f, key, mat)
        for key in varp_keys:
            mat = source.varp[key]
            mat = mat.tocsr() if sp.issparse(mat) else np.asarray(mat)
            if gene_mask is not None:
                mat = mat[gene_mask][:, gene_mask]
            write_varp_to_h5ad(f, key, mat)


def _copy_slots_unchanged(
    source_path: "str | Path",
    dest: "str | Path",
    *,
    layer_keys: Sequence[str],
    obsm_keys: Sequence[str],
    varm_keys: Sequence[str],
    obsp_keys: Sequence[str],
    varp_keys: Sequence[str],
) -> None:
    """Carry the named layers/obsm/varm/obsp/varp of ``source_path`` into
    ``dest`` unchanged: the transforms that rewrite ``X`` alone, keeping
    every cell and gene (:func:`normalize_total_log1p`,
    :func:`downsample_counts`, :func:`recover_counts`), copy their slots
    through here. Layers are copied as HDF5 objects, so no value is
    re-serialised."""
    if layer_keys:
        evict = _EvictEvery(dest, source_path)
        with h5py.File(source_path, "r") as src, h5py.File(dest, "r+") as dst:
            dst_layers = dst.require_group("layers")
            for key in layer_keys:
                if key in dst_layers:
                    del dst_layers[key]
                _copy_h5_object(src[f"layers/{key}"], dst_layers, key, evict)
    if obsm_keys or varm_keys or obsp_keys or varp_keys:
        backed = read_backed(source_path)
        try:
            _copy_extra_slots(
                dest, source=backed, obsm_keys=obsm_keys, varm_keys=varm_keys,
                obsp_keys=obsp_keys, varp_keys=varp_keys, cell_mask=None, gene_mask=None,
            )
        finally:
            backed.file.close()


class _ElemMapping(Mapping):
    """The elements of an h5ad group, each read only when looked up."""

    def __init__(self, handle: h5py.File, slot: str) -> None:
        self._group = handle[slot] if slot in handle else {}

    def __getitem__(self, key: str) -> Any:
        return read_elem(self._group[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._group)

    def __len__(self) -> int:
        return len(self._group)


class _H5Slots:
    """``obsm``/``varm``/``obsp``/``varp``/``layers`` of an open h5ad, read
    lazily: unlike ``read_h5ad(backed="r")``, which loads every one of them
    (layers included) into memory on opening."""

    def __init__(self, handle: h5py.File) -> None:
        for slot in ("obsm", "varm", "obsp", "varp", "layers"):
            setattr(self, slot, _ElemMapping(handle, slot))


def _read_h5ad_metadata(path: Path) -> dict:
    """``obs``, ``var`` and ``uns`` of the h5ad at ``path``, the keys of its
    other slots and whether it has ``.raw``, without loading any matrix."""
    _finish_interrupted_swaps(path)
    with h5py.File(path, "r") as handle:
        slots = _H5Slots(handle)
        return {
            "obs": read_elem(handle[_table_name(handle, "obs")]),
            "var": read_elem(handle[_table_name(handle, "var")]),
            "uns": read_elem(handle["uns"]) if "uns" in handle else {},
            **{slot: list(getattr(slots, slot)) for slot in ("layers", "obsm", "varm", "obsp", "varp")},
            "has_raw": "raw" in handle,
        }


def resolve_data_path(
    data: str | Path | "AnnData" | ad.AnnData,
    *,
    require_exists: bool = True,
) -> Path:
    """Resolve the on-disk path for a backed AnnData object or path-like input.
    
    This utility supports flexible input types for crispyx functions, allowing
    users to pass either a file path or an AnnData object.
    
    Parameters
    ----------
    data
        One of:
        - A string or Path to an h5ad file
        - A crispyx.AnnData wrapper (has .path attribute)
        - A backed anndata.AnnData object (has .filename attribute)
    require_exists
        If True (default), verify the resolved path exists.
        
    Returns
    -------
    Path
        The resolved file path.
        
    Raises
    ------
    TypeError
        If data is an in-memory (non-backed) AnnData or unsupported type.
    FileNotFoundError
        If require_exists is True and the path does not exist.
        
    Examples
    --------
    >>> from crispyx.data import resolve_data_path
    >>> path = resolve_data_path("data/counts.h5ad")
    >>> path = resolve_data_path(adata_wrapper)
    >>> path = resolve_data_path(backed_adata)
    """
    if isinstance(data, (str, Path)):
        result = Path(data)
    elif isinstance(data, AnnData):
        result = data.path
    elif isinstance(data, ad.AnnData):
        filename = getattr(data, "filename", None)
        if filename:
            result = Path(filename)
        else:
            raise TypeError(
                "This AnnData is in memory, but crispyx streams its input from disk. "
                'Save it first with adata.write_h5ad("data.h5ad") and pass the path '
                "(or an AnnData opened with anndata.read_h5ad(path, backed='r'))."
            )
    else:
        raise TypeError(
            f"Expected a path-like value or backed AnnData; received {type(data)!r}."
        )
    
    if require_exists and not result.exists():
        raise FileNotFoundError(f"Data file not found: {result}")
    
    return result


def _check_results_writable(path: Path, scratch: Path | None, name: str, alternative: str) -> None:
    """Fail before a call's passes, not after them, when its results could
    not be written to ``path``: HDF5 opens a file for writing only if no
    other handle has it open -- in this process, or, with file locking on
    (HDF5's default), another -- and the results' ``scratch`` file, if any,
    goes beside it. ``alternative`` says how to get the results in memory."""
    if not _os.access(path, _os.W_OK):
        raise PermissionError(f"{path} is not writable, so {name} could not store its results; {alternative}.")
    try:
        h5py.File(path, "r+").close()
    except OSError as err:
        raise _results_open_elsewhere(path, err, name, alternative) from err
    if scratch is None:
        return
    try:
        scratch.touch()
        scratch.unlink()
    except OSError as err:
        raise PermissionError(
            f"{name} cannot create its scratch file {scratch} beside {path} ({err}); {alternative}."
        ) from err


def _results_open_elsewhere(path: Path, err: OSError, name: str, alternative: str) -> OSError:
    return OSError(
        f"{path} is open elsewhere (another AnnData object or process holds it), so {name} could not "
        f"write its results ({err}); close it and rerun, or {alternative}."
    )


def resolve_path_to_update(
    data: str | Path | "AnnData" | ad.AnnData, table: str, *, has_inplace: bool = True,
) -> Path:
    """:func:`resolve_data_path` for a call that rewrites ``table`` (``obs`` or
    ``var``) in place: a backed anndata object holds its file open, and
    closing it would leave its layers on dead handles and its table stale.
    ``has_inplace``: the call can return its result instead (``inplace=False``)."""
    if isinstance(data, ad.AnnData) and data.isbacked:
        raise ValueError(
            f"A backed anndata object holds its file open, so its {table} cannot be rewritten in place: "
            "pass the path or cx.read_h5ad_ondisk(path) instead" + (", or inplace=False." if has_inplace else ".")
        )
    return resolve_data_path(data)


def _anndata_nbytes(adata: ad.AnnData) -> int:
    """Approximate size of ``adata`` written to an ``.h5ad``: its matrices
    (``X``, ``raw``, ``layers``, ``obsm`` ...) and its ``obs``/``var``."""
    def nbytes(value: Any) -> int:
        if sp.issparse(value):
            return value.data.nbytes + value.indices.nbytes + value.indptr.nbytes
        if isinstance(value, pd.DataFrame):
            return int(value.memory_usage(deep=True).sum())
        return int(getattr(value, "nbytes", 0))

    matrices = [adata.X, adata.obs, adata.var]
    if adata.raw is not None:
        matrices += [adata.raw.X, adata.raw.var]
    for slot in (adata.layers, adata.obsm, adata.varm, adata.obsp, adata.varp):
        # anndata >= 0.13 also lists X under the key None in .layers.
        matrices += [value for key, value in slot.items() if key is not None]
    return sum(nbytes(m) for m in matrices if m is not None)


def accepts_in_memory(fn: Callable | None = None, *, output_required: bool = True) -> Callable:
    """Let ``fn`` take an in-memory :class:`anndata.AnnData` as ``data``.

    The object is written to a scratch ``.h5ad`` in a new directory under
    :func:`_scratch_root`, ``fn`` streams that file, and the directory --
    with anything ``fn`` derives beside its input, such as ``nb_glm_test``'s
    sorted copy -- is removed when ``fn`` returns or raises, or by a later
    run's sweep after a kill. Paths and backed AnnData pass through
    unchanged.

    An output is named after its input file by default, so with in-memory
    input ``output_path`` (or ``output_dir``) is required, unless
    ``output_required=False`` says ``fn`` writes nothing without one;
    ``resume=True`` passed explicitly is refused, since it identifies a run
    by its input file; a ``resume`` left at its default is turned off.
    """
    if fn is None:
        return functools.partial(accepts_in_memory, output_required=output_required)
    signature = inspect.signature(fn)
    needs_output = output_required and "output_path" in signature.parameters
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(data, *args, **kwargs):
        if not isinstance(data, ad.AnnData) or getattr(data, "filename", None):
            return fn(data, *args, **kwargs)
        bound = signature.bind_partial(data, *args, **kwargs)
        bound.apply_defaults()
        given = bound.arguments
        output_path, output_dir = given.get("output_path"), given.get("output_dir")
        if needs_output and output_path is None and output_dir is None:
            raise ValueError(
                f"{name}: an in-memory AnnData has no file to name the output after; "
                "pass output_path."
            )
        if kwargs.get("resume"):
            raise ValueError(
                f"{name}: resume identifies a run by its input file, which an in-memory "
                'AnnData does not have; save it with adata.write_h5ad("data.h5ad") and '
                "pass the path to resume."
            )
        if "resume" in signature.parameters:
            kwargs["resume"] = False  # the scratch copy is new on every call
        # Room for the copy and one file derived from it (nb_glm_test's sorted copy).
        required = 2 * _anndata_nbytes(data)
        fallback = Path(output_path).parent if output_path is not None else Path(output_dir or ".")
        root = _scratch_root(required, fallback)
        root.mkdir(parents=True, exist_ok=True)
        _sweep_stale_scratch_copies(root, fn_name=name, verbose=given.get("verbose", False))
        scratch = Path(tempfile.mkdtemp(prefix=f"{_SCRATCH_PREFIX}{name}_{_os.getpid()}-{_HOST_TAG}_", dir=root))
        try:
            path = scratch / "input.h5ad"
            warn_if_disk_space_low(required, path, context=name)
            data.write_h5ad(path)
            return fn(path, *args, **kwargs)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    return wrapper


def _refuse_overwriting_input(inputs: Sequence[Any], output_path: str | Path) -> None:
    """Raise ``ValueError`` when ``output_path`` is one of the input files.

    Writers build their output while still reading the input, so writing over
    it would destroy the data mid-run. Inputs that are not paths (in-memory
    AnnData) or do not exist are ignored.
    """
    output = Path(output_path)
    if not output.exists():
        return
    for source in inputs:
        if not isinstance(source, (str, _os.PathLike)):
            continue
        try:
            same = _os.path.samefile(source, output)
        except OSError:
            continue
        if same:
            raise ValueError(
                f"output_path '{output}' is the input file; write to a different "
                "path so the input is not overwritten."
            )


def resolve_output_path(
    input_path: str | Path,
    *,
    suffix: str,
    data_name: str | None = None,
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,  # deprecated; use output_path; will be removed in next major version
) -> Path:
    """Construct an informative output path for an intermediate ``.h5ad`` file.

    Output names follow the pattern ``{stem}_cx_{suffix}.h5ad`` where *stem*
    is the input file's stem (or ``data_name`` when provided).  The ``_cx_``
    token sits between the input identity and the processing step so that:

    * filenames sort naturally by input first, then by operation;
    * the producing tool is unambiguously marked without cluttering the start
      of the filename.

    When ``output_path`` is provided it is returned directly, bypassing all
    name computation.  This lets callers enforce an exact output filename.
    Either way, a path that is the input file itself raises ``ValueError``.

    .. deprecated::
        ``output_dir`` is kept for backward compatibility and will be removed
        in the next major version.  Use ``output_path`` instead.
    """
    resolved = _compose_output_path(
        input_path, suffix=suffix, data_name=data_name,
        output_path=output_path, output_dir=output_dir,
    )
    _refuse_overwriting_input([input_path], resolved)
    return resolved


def _compose_output_path(
    input_path: str | Path,
    *,
    suffix: str,
    data_name: str | None,
    output_path: str | Path | None,
    output_dir: str | Path | None,
) -> Path:
    if output_path is not None:
        return Path(output_path)

    input_path = Path(input_path)
    output_dir = Path(output_dir) if output_dir is not None else input_path.parent

    if data_name:
        # If the provided name already encodes ``_cx_{suffix}``, use it as-is.
        # If it ends with ``_{suffix}`` (old-style, no cx marker), insert _cx.
        # Otherwise append ``_cx_{suffix}``.
        _cx_suffix = f"_cx_{suffix}"
        if data_name.endswith(_cx_suffix):
            base = data_name
        elif data_name.endswith(f"_{suffix}"):
            base = data_name[: -len(f"_{suffix}")] + _cx_suffix
        else:
            base = f"{data_name}{_cx_suffix}"
        return output_dir / f"{base}.h5ad"

    stem = input_path.stem
    if not stem:
        logger.warning(
            "resolve_output_path: input_path %r has no stem; "
            "output will be '_cx_%s.h5ad'",
            str(input_path),
            suffix,
        )
    return output_dir / f"{stem}_cx_{suffix}.h5ad"


def ensure_gene_symbol_column(
    adata: ad.AnnData | ad._core.anndata.AnnDataMixin,
    gene_name_column: str | None,
) -> pd.Index:
    """Return a vector of gene symbols and verify they look like symbols, not Ensembl IDs."""

    if gene_name_column is None:
        raw_names = adata.var_names
        logger.info(
            "No gene_name_column provided; using adata.var_names for gene identifiers."
        )
    else:
        if gene_name_column not in adata.var.columns:
            if gene_name_column == "gene_symbols":
                raw_names = adata.var_names
                logger.info(
                    "Column 'gene_symbols' not found in adata.var; "
                    "using adata.var_names for gene identifiers."
                )
            else:
                raise KeyError(
                    f"Gene name column '{gene_name_column}' was not found in adata.var. Available columns: {list(adata.var.columns)}"
                )
        else:
            raw_names = adata.var[gene_name_column]
    names = pd.Index(raw_names).astype(str)
    _validate_gene_symbols(names)
    return names


def _validate_gene_symbols(names: Sequence[str]) -> None:
    """Perform a basic sanity check that the provided gene identifiers look like symbols."""

    if len(names) == 0:
        raise ValueError("No gene names were provided.")
    names = pd.Index(names).astype(str)
    prefixes = names.str.upper().str.slice(0, 3)
    ensembl_like = prefixes.isin([p[:3] for p in ENSEMBL_PREFIXES]).sum()
    if ensembl_like > len(names) / 2:
        raise ValueError(
            "The majority of provided gene identifiers appear to be Ensembl-style IDs. "
            "Please supply a column containing gene symbols."
        )


def resolve_control_label(
    labels: Sequence[str],
    control_label: str | None,
    *,
    verbose: int | bool = True,
) -> str:
    """Return an explicit control label, inferring one when necessary.

    A label is inferred only when exactly one label looks like a control
    (``ctrl``, ``control``, ``non-target``..., or exactly ``NTC``, in any
    case). When several do,
    the choice is not crispyx's to make -- in Huang et al.'s screens
    ``CTRL`` is the chymotrypsin-like gene, knocked down like any other,
    beside the ``Non-Targeting`` controls -- so it raises and asks for
    ``control_label``.
    """

    if control_label is not None:
        return str(control_label)

    index = pd.Index(pd.unique(pd.Index(labels).astype(str)))
    if index.empty:
        raise ValueError(
            "Cannot infer control label because no perturbation labels were provided."
        )
    terms = ("ctrl", "control", "nontarget", "non-target", "non_target")
    # Matched whole only: as a substring "ntc" is in gene symbols (KNTC1).
    exact_terms = ("ntc",)
    lower = index.str.lower()
    looks_like_control = np.array([
        text in exact_terms
        or any(term in text for term in terms)
        or ("non" in text and "target" in text)
        for text in lower
    ], dtype=bool)
    matches = [str(label) for label in index[looks_like_control]]

    if not matches:
        raise ValueError(
            "Unable to infer control label automatically. Please provide 'control_label' explicitly."
        )
    if len(matches) > 1:
        shown = ", ".join(repr(m) for m in matches[:10]) + (", ..." if len(matches) > 10 else "")
        raise ValueError(
            f"Several perturbation labels look like a control ({shown}); pass "
            "control_label to say which one is. A label such as 'CTRL' can also be a "
            "gene that was perturbed."
        )
    candidate = matches[0]

    if verbose:
        logger.info("Inferred control label '%s' from perturbation labels.", candidate)
    _messages.vprint(verbose, "resolve_control_label", f"Inferred control label '{candidate}'")
    return candidate


def read_h5ad_ondisk(
    path: str | Path,
    *,
    n_obs: int = 5,
    n_vars: int = 5,
) -> AnnData:
    """Open an ``.h5ad`` file on disk, print a preview, and return a read-only view."""

    adata_ro = AnnData(path)
    backed = adata_ro.backed
    try:
        print(backed)
        if n_obs > 0 and backed.n_obs > 0:
            print("First obs rows:")
            print(backed.obs.head(n_obs))
        if n_vars > 0 and backed.n_vars > 0:
            print("First var rows:")
            print(backed.var.head(n_vars))
    except Exception:
        adata_ro.close()
        raise
    return adata_ro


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
        "cx.data.%s(path) once to store the matrix on its fast axis.",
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


def _x_copy_bytes(path: Path) -> float:
    """Disk a temporary copy of ``X`` in the other layout needs: two copies of
    its data, read through a standardized file's external link."""
    return 2.0 * float(_matrix_shape_and_nbytes(path)[1])


def validate_format_mismatch_policy(policy: str) -> None:
    """Raise ``ValueError`` unless ``policy`` is one of the four accepted values.

    Every public entry point that takes ``format_mismatch_policy`` calls this
    first, so a typo fails immediately -- before a cached result is returned
    or a disk estimate silently drops its ``"scratch"`` entry.
    """
    if policy not in ("auto", "warn", "convert", "off"):
        raise ValueError(
            "format_mismatch_policy must be 'auto', 'warn', 'convert', or 'off', "
            f"got {policy!r}"
        )


# --- "auto" policy: is a temporary fast-axis copy worth its own read+write? ---
#
# Converting costs one full read of the source plus one full write; streaming
# off the fast axis costs one full read *per chunk*. Whether that trade pays
# off is not a property of the data but of the filesystem it sits on: a 500 MB
# file in page cache re-reads in ~0.1 s, so even 47 chunks are cheaper than the
# conversion's write, while a 40 GB screen on a network filesystem costs
# minutes per chunk and the conversion repays itself within a handful.
# Hence both gates below -- a structural one (enough repeated passes for the
# extra write to amortize at all) and a measured one (the saving is large in
# absolute terms, which only a genuinely slow read can produce). The rule errs
# towards streaming: declining costs at most the projected saving, whereas
# converting when reads are cheap costs a full write of the matrix.
_SLOW_AXIS_MIN_CHUNKS = 4
_SLOW_AXIS_MIN_SAVING_SECONDS = 60.0
#: Bounded prefix read used to measure the source's read throughput. Big
#: enough to amortize per-read latency on a network filesystem, small enough
#: to be free on a local one.
_THROUGHPUT_PROBE_BYTES = 64 << 20
#: Measurements already made in this process, keyed by file identity. The
#: probe itself warms the page cache, so a second probe of the same file
#: reads far faster than the first: without this, ``estimate_disk_usage``
#: could report a ``"scratch"`` requirement that the run it describes then
#: declines, purely because the query went first. Caching makes the two agree
#: and charges the probe once. Keyed on size and mtime, so rewriting the file
#: re-measures.
_THROUGHPUT_CACHE: dict[tuple[str, int, int], float | None] = {}


def _measure_read_throughput(path: Path) -> float | None:
    """Bytes per second reading ``X``'s value array, or ``None`` if unmeasurable.

    Times a bounded prefix read rather than the whole array, so the probe
    costs the same on a 50 MB file and a 40 TB one. Measured once per file
    per process (:data:`_THROUGHPUT_CACHE`).
    """
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return None
    if key not in _THROUGHPUT_CACHE:
        _THROUGHPUT_CACHE[key] = _probe_read_throughput(path)
    return _THROUGHPUT_CACHE[key]


def _probe_read_throughput(path: Path) -> float | None:
    """One timed prefix read of ``X``; see :func:`_measure_read_throughput`."""
    try:
        with h5py.File(path, "r") as f:
            x = f["X"]
            data = x["data"] if isinstance(x, h5py.Group) else x
            if data.ndim != 1 or data.size == 0:
                return None
            itemsize = max(int(data.dtype.itemsize), 1)
            n_probe = max(1, min(int(data.size), _THROUGHPUT_PROBE_BYTES // itemsize))
            start = _time.perf_counter()
            _ = data[:n_probe]
            elapsed = _time.perf_counter() - start
    except (OSError, KeyError, ValueError, TypeError):
        return None
    return (n_probe * itemsize) / max(elapsed, 1e-9)


class _AutoPolicy(NamedTuple):
    """What ``"auto"`` resolved to, and the numbers behind it."""

    policy: str  # "convert" | "warn" | "off"
    reason: str


def resolve_auto_format_mismatch_policy(
    path: Path, *, axis: int, chunk_size: int
) -> _AutoPolicy:
    """Resolve ``format_mismatch_policy="auto"`` for a mismatched source.

    Converts only when the projected cost of *not* converting -- one full
    re-read of ``X`` per chunk beyond the first -- is both structurally
    amortizable (:data:`_SLOW_AXIS_MIN_CHUNKS` chunks) and large in absolute
    terms (:data:`_SLOW_AXIS_MIN_SAVING_SECONDS`). Declining resolves to
    ``"warn"`` when the projected cost is material anyway (so the user hears
    about it and can convert the file once, up front) and to ``"off"`` when it
    is negligible, which keeps small local runs silent.

    Callers must have established that ``path``'s storage format really is
    mismatched with ``axis``; :func:`estimate_disk_usage` calls this too, so
    its ``"scratch"`` entry reflects what the real call will do. Within one
    process that holds exactly, because the throughput measurement is cached
    per file; a query and a run in *separate* processes can still resolve
    differently if the filesystem's speed changed between them.
    """
    shape, nbytes = _matrix_shape_and_nbytes(path)
    n_chunks = max(1, (shape[axis] + chunk_size - 1) // chunk_size)
    throughput = _measure_read_throughput(path)
    if throughput is None:
        return _AutoPolicy(
            "warn",
            "could not measure read throughput for the source; streaming from it "
            "rather than converting on a guess",
        )
    per_chunk_seconds = nbytes / throughput
    projected_seconds = (n_chunks - 1) * per_chunk_seconds
    measurement = (
        f"{n_chunks} chunks x {format_bytes(nbytes)} at "
        f"{format_bytes(throughput)}/s = {per_chunk_seconds:.2f} s per re-read, "
        f"{projected_seconds:.1f} s of re-reading beyond the first chunk"
    )
    if n_chunks >= _SLOW_AXIS_MIN_CHUNKS and projected_seconds >= _SLOW_AXIS_MIN_SAVING_SECONDS:
        return _AutoPolicy("convert", f"converting ({measurement})")
    if projected_seconds >= _SLOW_AXIS_MIN_SAVING_SECONDS:
        return _AutoPolicy(
            "warn",
            f"streaming from the source ({measurement}); fewer than "
            f"{_SLOW_AXIS_MIN_CHUNKS} chunks, so one conversion would not repay "
            "its own write",
        )
    return _AutoPolicy("off", f"streaming from the source ({measurement})")


def scratch_copy_bytes(
    path: str | Path, *, axis: int, policy: str, chunk_size: int
) -> float | None:
    """Disk the temporary fast-axis copy will need, or ``None`` for no copy.

    The one place the disk-usage resolvers in ``de.py``, ``batch.py`` and this
    module ask "will this call convert?", so an estimate agrees with what the
    run then does -- including under ``"auto"``, where the answer depends on
    measured throughput rather than on the policy alone, and so requires the
    same bounded probe read of the source that the run makes (cached, so the
    two see one measurement and the estimate is not charged twice).
    """
    validate_format_mismatch_policy(policy)
    path = Path(path)
    fmt = get_matrix_storage_format(path)
    if not ((fmt == "csr" and axis == 1) or (fmt == "csc" and axis == 0)):
        return None
    if policy in ("warn", "off"):
        return None
    if policy == "auto":
        resolved = resolve_auto_format_mismatch_policy(
            path, axis=axis, chunk_size=chunk_size
        )
        if resolved.policy != "convert":
            return None
    return _x_copy_bytes(path)


def _slow_axis_cost_message(path: Path, *, fmt: str, axis: int, chunk_size: int) -> str:
    """Quantify what streaming ``path`` off its fast axis costs, with the remedy."""
    target = "csc" if axis == 1 else "csr"
    access = "cell (row)" if axis == 0 else "gene (column)"
    shape, nbytes = _matrix_shape_and_nbytes(path)
    n_chunks = max(1, (shape[axis] + chunk_size - 1) // chunk_size)
    return (
        f"X is stored as {fmt.upper()} but is streamed by {access} chunks, so each "
        f"of the {n_chunks} chunks re-reads the whole matrix "
        f"({format_bytes(nbytes)} of data+indices, "
        f"~{format_bytes(nbytes * n_chunks)} in total) and holds it in memory. "
        f"Pass format_mismatch_policy='convert' to stream from a temporary "
        f"{target.upper()} copy instead, or run cx.pp.convert_to_{target}(path) "
        "once if several steps will reuse the file."
    )


#: Prefix of the temporary fast-axis copies :func:`stream_on_fast_axis`
#: writes. Dot-prefixed so it stays out of the way in an output directory,
#: and distinctive enough that the sweep below can only ever match our own.
_SCRATCH_PREFIX = ".cx_"
#: A temporary copy is only removed once it has gone this long untouched. A
#: conversion in progress rewrites its copy continuously, so an untouched day
#: means no live run owns it -- which is what makes the sweep safe even for a
#: copy whose PID belongs to another machine, and stops a recycled PID from
#: making a live run's copy look abandoned.
_STALE_SCRATCH_SECONDS = 24 * 60 * 60
#: Identifies the machine -- and, under containers, the PID namespace -- that
#: wrote a copy. ``scratch_dir`` is the *output* directory, which on a cluster
#: is shared between nodes and in a Nextflow/Snakemake pipeline between
#: containers, while a PID only means anything on the host that issued it:
#: without this tag a run on node B reads node A's PID as dead.
try:
    _HOST_TAG = _re.sub(r"[^0-9a-z]", "", _socket.gethostname().lower())[:16] or "unknown"
except OSError:  # pragma: no cover - the platform always knows its own name
    _HOST_TAG = "unknown"


def _process_is_alive(pid: int) -> bool:
    """Whether ``pid`` names a running process; ``True`` when unknowable."""
    try:
        _os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    except (OSError, OverflowError, ValueError):
        return True  # platform can't tell us -- never delete on a guess
    return True


def _sweep_stale_scratch_copies(
    scratch_dir: Path, *, fn_name: str, verbose: int | bool = False
) -> None:
    """Remove scratch files and directories left behind by dead runs: the
    temporary fast-axis copies, an in-memory input's copy
    (:func:`accepts_in_memory`) and a conversion's spill files.

    They are deleted in a ``finally`` block, which a ``SIGKILL`` (an
    out-of-memory kill, a scheduler timeout) skips -- leaving a hidden file
    the size of the source matrix behind. Nothing else would ever
    clean those up: ``atexit`` does not run on ``SIGKILL`` either. So a run
    that may write one first sweeps that location of runs that are
    demonstrably gone.

    "Demonstrably" is the whole difficulty: ``scratch_dir`` may be the output
    directory, which a cluster job array shares across nodes, so the owning
    PID may belong to another machine entirely and say nothing about liveness
    here. Hence the age guard below, which is the load-bearing one -- a
    conversion rewrites its copy continuously, so an untouched day rules out
    every live owner, local or remote. The PID check only refines that for
    copies this host wrote.
    """
    try:
        entries = list(scratch_dir.glob(f"{_SCRATCH_PREFIX}*"))
    except OSError:
        return
    now = _time.time()
    for entry in entries:
        # ".cx_{fn}_{pid}-{host}_{random}.{fmt}.h5ad" and its ".partial" sibling.
        match = _re.match(
            rf"^{_re.escape(_SCRATCH_PREFIX)}.+?_(\d+)-([0-9a-z]+)_", entry.name
        )
        if match is None:
            continue
        pid, host = int(match.group(1)), match.group(2)
        if pid == _os.getpid() and host == _HOST_TAG:
            continue
        try:
            # A scratch directory's files are what a live run keeps writing.
            stamps = [entry.stat().st_mtime]
            if entry.is_dir():
                stamps += [child.stat().st_mtime for child in entry.iterdir()]
        except OSError:
            continue
        if now - max(stamps) < _STALE_SCRATCH_SECONDS:
            continue
        if host == _HOST_TAG and _process_is_alive(pid):
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError:
            continue
        _messages.vprint(
            verbose, fn_name,
            f"removed a temporary copy left by an interrupted run: {entry.name}",
        )


@contextmanager
def stream_on_fast_axis(
    path: Path,
    *,
    axis: int,
    policy: str,
    fn_name: str,
    scratch_dir: Path,
    chunk_size: int,
    memory_limit_gb: float | None = None,
    verbose: int | bool = False,
    resumable: bool = False,
) -> Iterator[Path]:
    """Yield the path to stream ``axis`` chunks of ``X`` from.

    A CSR matrix streamed by columns (``axis=1``), or a CSC one streamed by
    rows (``axis=0``), makes anndata read the *whole* ``data``/``indices``
    arrays for every chunk -- one full read of the file per chunk instead of
    one in total, plus the matrix's full size in transient memory. ``policy``
    (the public ``format_mismatch_policy``) decides what to do about that:

    * ``"auto"``: measure what the re-reads would actually cost on this
      filesystem and convert only when that is worth an extra read and write
      (see :func:`resolve_auto_format_mismatch_policy`), then behave as the
      resolved policy below. This is the default everywhere.
    * ``"convert"``: write a temporary fast-axis copy under ``scratch_dir``
      (of ``X`` alone, converted as :func:`convert_to_csc` / :func:`convert_to_csr`
      do, output buffers bounded by ``memory_limit_gb``), yield its path, and delete it on exit. When the
      free space under ``scratch_dir`` cannot hold that copy, the call falls
      back to ``"warn"`` (one :class:`UserWarning` naming the shortfall) rather
      than failing with ``ENOSPC`` after minutes of I/O.
    * ``"warn"``: yield ``path`` after one :class:`UserWarning` quantifying the
      cost (and the one-time ``crispyx.data`` logger line).
    * ``"off"``: yield ``path`` silently.

    A source already stored on its fast axis, or dense, is yielded unchanged.
    The yielded path holds ``X`` only (plus ``obs``/``var``): read ``uns``,
    ``layers``, ``obsm`` etc. from the original ``path``. Callers have made the
    format decision here, so they stream the result with
    ``iter_matrix_chunks(..., warn_slow_axis=False)``.

    ``resumable`` says the caller was invoked with ``resume=True``. The copy
    made here lives only for the duration of one call, so a computation that
    takes more restarts than one -- exactly what ``resume`` exists for --
    rebuilds it from scratch every time. That is worth one warning: converting
    the source once, up front, is strictly cheaper for such a run.
    """
    validate_format_mismatch_policy(policy)
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (rows) or 1 (columns)")
    path = Path(path)
    fmt = get_matrix_storage_format(path)
    scratch_dir = Path(scratch_dir)
    if not ((fmt == "csr" and axis == 1) or (fmt == "csc" and axis == 0)):
        yield path
        return

    # Swept on every mismatched source, not only when this call converts:
    # under "auto" the decision is a fresh measurement, so a run that
    # converted once (and was killed, leaving a copy) may stream on every
    # later run and never come back to reclaim it.
    _sweep_stale_scratch_copies(scratch_dir, fn_name=fn_name, verbose=verbose)

    if policy == "auto":
        resolved = resolve_auto_format_mismatch_policy(
            path, axis=axis, chunk_size=chunk_size
        )
        _messages.vprint(
            verbose, fn_name, f"format_mismatch_policy='auto': {resolved.reason}"
        )
        policy = resolved.policy

    if policy == "off":
        yield path
        return

    target = "csc" if axis == 1 else "csr"
    access = "cell (row)" if axis == 0 else "gene (column)"
    if policy == "convert":
        scratch_dir.mkdir(parents=True, exist_ok=True)
        disk = assess_bytes(_x_copy_bytes(path), scratch_dir)
        if not disk.sufficient:
            _messages.warn(
                fn_name,
                f"the temporary {target.upper()} copy needs "
                f"~{format_bytes(disk.required_bytes)} at {disk.path} but only "
                f"{format_bytes(disk.free_bytes)} are free; streaming from the "
                f"{fmt.upper()} source instead (as format_mismatch_policy='warn' would). "
                f"Point output_path at a volume with more room, or run "
                f"cx.pp.convert_to_{target}(path) there once. "
                + _slow_axis_cost_message(path, fmt=fmt, axis=axis, chunk_size=chunk_size),
            )
            policy = "warn"
    if policy == "warn":
        _messages.warn(
            fn_name,
            _slow_axis_cost_message(path, fmt=fmt, axis=axis, chunk_size=chunk_size),
        )
        # The one-time logger guardrail, emitted once per process.
        _warn_slow_axis(fmt, axis)
        yield path
        return

    # The PID and host in the name are what let a later run recognise this
    # copy as abandoned; see _sweep_stale_scratch_copies.
    fd, tmp_name = tempfile.mkstemp(
        dir=scratch_dir,
        prefix=f"{_SCRATCH_PREFIX}{fn_name}_{_os.getpid()}-{_HOST_TAG}_",
        suffix=f".{target}.h5ad",
    )
    _os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        _messages.vprint(
            verbose, fn_name,
            f"X is {fmt.upper()}; converting to a temporary {target.upper()} copy for "
            f"{access} streaming → {tmp_path}",
        )
        if resumable:
            _messages.warn(
                fn_name,
                f"this run is resumable, but the temporary {target.upper()} copy it "
                f"streams from lives only for this call and is rebuilt from scratch on "
                f"every resume -- a cost paid once per restart, before any new work "
                f"starts. Convert the source once instead and pass the converted file: "
                f"cx.pp.convert_to_{target}(path, output_path=...). "
                f"format_mismatch_policy='off' streams the source as-is if you would "
                f"rather pay the re-read.",
            )
        _convert_layout(
            Path(path), tmp_path, target, keys=("X",), carry=False, chunk_size=None,
            memory_limit_gb=memory_limit_gb, verbose=verbose, fn_name=f"pp.convert_to_{target}",
        )
        yield tmp_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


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

    A backed file's pages are evicted from the page cache every GB read
    (:class:`~crispyx._core.budget._EvictEvery`), so a pass over a file larger
    than the job's memory does not fill its cgroup with cache. The memory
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
    read_block = _decoded_block_reader(matrix, fmt, axis, n_obs, n_vars)
    # The file the matrix's bytes are in -- through an external link, the
    # source of a standardized file -- not the file the AnnData was opened as.
    node = getattr(matrix, "group", matrix)
    source = getattr(getattr(node, "file", None), "filename", None)
    evict = _EvictEvery(source) if source is not None else None

    def read(start: int) -> tuple[slice, np.ndarray | sp.spmatrix]:
        end = min(start + chunk_size, length)
        if read_block is not None:
            block = read_block(start, end)
        elif axis == 0:
            block = matrix[start:end]
        else:
            block = matrix[:, start:end]
        if evict is not None:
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
    from ._h5codec import read_rows, supports_parallel_read

    if isinstance(matrix, h5py.Dataset):
        if axis != 0 or matrix.ndim != 2 or not supports_parallel_read(matrix):
            return None
        return lambda start, end: read_rows(matrix, start, end)

    fast = (fmt == "csr" and axis == 0) or (fmt == "csc" and axis == 1)
    group = getattr(matrix, "group", None)
    if not fast or not isinstance(group, h5py.Group):
        return None
    data_ds, indices_ds = group["data"], group["indices"]

    def read(ds, lo, hi):
        return read_rows(ds, lo, hi) if supports_parallel_read(ds) else ds[lo:hi]

    indptr = group["indptr"][:]
    # Build blocks with the same class anndata's own slicing returns.
    probe = matrix[0:1] if axis == 0 else matrix[:, 0:1]
    cls = type(probe)

    def read_block(start: int, end: int):
        lo, hi = int(indptr[start]), int(indptr[end])
        shape = (end - start, n_vars) if axis == 0 else (n_obs, end - start)
        return cls(
            (read(data_ds, lo, hi), read(indices_ds, lo, hi), indptr[start : end + 1] - lo),
            shape=shape,
        )

    return read_block


def _to_dense(matrix: np.ndarray) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix)


def normalize_total_block(
    block: np.ndarray | sp.spmatrix,
    *,
    library_size: np.ndarray | None = None,
    target_sum: float = 1e4,
    dtype: np.dtype | type = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a library-size normalised dense view of ``block``.

    Parameters
    ----------
    block:
        A slice of the expression matrix with shape ``(n_cells, n_genes)``.
    library_size:
        Optional precomputed library sizes for the cells in ``block``. When
        ``None`` the library size is computed from ``block`` directly.
    target_sum:
        Target total counts per cell after normalisation, matching the default
        used by :func:`scanpy.pp.normalize_total`.
    dtype:
        Data type for the output dense array. Defaults to float64.

    Returns
    -------
    tuple
        A tuple ``(normalised, library_size)`` where ``normalised`` is a dense
        array containing the normalised counts and ``library_size``
        contains the per-cell library sizes that were used.
    """

    dense = _to_dense(block).astype(dtype, copy=True)
    if dense.ndim != 2:
        raise ValueError("block must be two-dimensional")

    if library_size is None:
        library_size = dense.sum(axis=1)
    else:
        library_size = np.asarray(library_size, dtype=dtype)
        if library_size.shape[0] != dense.shape[0]:
            raise ValueError(
                "library_size length does not match the number of cells in block"
            )

    scale = np.divide(
        float(target_sum),
        library_size,
        out=np.zeros_like(library_size, dtype=dtype),
        where=library_size > 0,
    )
    dense *= scale[:, None]
    return dense, library_size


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
    if n_obs == 0:  # no chunks to stack
        return sp.csr_matrix((0, columns.size), dtype=matrix.dtype)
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


def _stream_write_matrix_subset(
    segments: Sequence[_RowSegment],
    *,
    dest_group: str,
    n_vars: int,
    output_path: Path,
    chunk_size: int,
    row_nnz: np.ndarray | None = None,
    total_nnz: int | None = None,
    data_dtype: np.dtype | None = None,
    chunk_cache: Any = None,
    context: str,
    row_order: np.ndarray | None = None,
    memory_limit_gb: float | None = None,
) -> None:
    """Stream the rows of ``segments``, one after another, into the CSR
    matrix ``dest_group`` (``X`` or a layer) of ``output_path``.

    With ``row_order`` (the selected rows' positions, in the order they are
    to be written), the rows are written in that order instead: placed by
    :func:`_transpose_in_bands` from passes over the rows in source order,
    in bands that fit half of ``memory_limit_gb``.

    A counting pass sizes ``data``/``indices``/``indptr`` once; the rows are
    then written in order without holding the matrix. One segment is
    :func:`write_filtered_subset` (where a ``chunk_cache`` from ``qc.py``'s
    gene-filter pass can skip re-reading the source's ``X``); several are
    :func:`concat_h5ad`. Columns selected out of order are re-sorted within
    each row, as anndata expects.
    """
    if chunk_cache is not None and len(segments) != 1:
        raise ValueError("chunk_cache describes a single source's X")
    n_obs = int(sum(int(np.count_nonzero(segment.cell_mask)) for segment in segments))
    need_counting_pass = row_nnz is None or total_nnz is None or data_dtype is None

    if need_counting_pass:
        row_nnz = np.zeros(n_obs, dtype=np.int64)
        total_nnz = 0
        dtypes: list[np.dtype] = []
        row_offset = 0
        for segment in segments:
            from_indptr = _segment_row_nnz(segment)
            if from_indptr is not None:
                counts, dtype = from_indptr
                row_nnz[row_offset : row_offset + counts.size] = counts
                total_nnz += int(counts.sum())
                if counts.sum():
                    dtypes.append(dtype)
                row_offset += counts.size
                continue
            for block in _segment_blocks(segment, chunk_size):
                csr = _ensure_csr(block)
                counts = np.diff(csr.indptr)
                row_nnz[row_offset : row_offset + counts.size] = counts
                total_nnz += int(csr.nnz)
                if csr.nnz:
                    dtypes.append(csr.data.dtype)
                row_offset += counts.size
        data_dtype = np.result_type(*dtypes) if dtypes else np.dtype(np.float32)

    warn_if_disk_space_low(
        estimate_sparse_output_bytes(total_nnz), output_path,
        context=context,
    )

    with h5py.File(output_path, "r+", libver='latest') as dest:
        if dest_group in dest:
            del dest[dest_group]
        grp = dest.create_group(dest_group)
        grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
        grp.attrs["encoding-version"] = np.bytes_("0.1.0")

        if n_obs == 0 or n_vars == 0:
            grp.create_dataset("data", shape=(0,), dtype=data_dtype)
            grp.create_dataset("indices", shape=(0,), dtype=np.int32)
            grp.create_dataset("indptr", data=np.zeros(n_obs + 1, dtype=np.int64))
            grp.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)
            return

        out_nnz = row_nnz if row_order is None else row_nnz[row_order]
        indptr = np.zeros(n_obs + 1, dtype=np.int64)
        np.cumsum(out_nnz, out=indptr[1:])

        # ~1 MB HDF5 chunks (8K to 256K elements), written from a buffer of
        # two chunks to keep the number of writes down.
        hdf5_chunk_size = min(262144, max(8192, total_nnz // 16))
        write_buffer_size = hdf5_chunk_size * 2
        data_ds = grp.create_dataset(
            "data",
            shape=(total_nnz,),
            dtype=data_dtype,
            chunks=(hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None
        )
        indices_ds = grp.create_dataset(
            "indices",
            shape=(total_nnz,),
            dtype=np.int32,
            chunks=(hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None
        )
        grp.create_dataset("indptr", data=indptr)
        grp.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)

        if row_order is None:
            offset = 0
            data_buffer: list[np.ndarray] = []
            indices_buffer: list[np.ndarray] = []
            buffer_nnz = 0
            evict = _EvictEvery(output_path, *{segment.source_path for segment in segments})

            def flush() -> None:
                nonlocal offset, data_buffer, indices_buffer, buffer_nnz
                if buffer_nnz:
                    data_ds[offset : offset + buffer_nnz] = np.concatenate(data_buffer)
                    indices_ds[offset : offset + buffer_nnz] = np.concatenate(indices_buffer)
                    offset += buffer_nnz
                    evict(buffer_nnz * (data_ds.dtype.itemsize + 4))
                data_buffer, indices_buffer, buffer_nnz = [], [], 0

            def append(chunk_data: np.ndarray, chunk_indices: np.ndarray) -> None:
                nonlocal buffer_nnz
                if len(chunk_data):
                    data_buffer.append(chunk_data)
                    indices_buffer.append(chunk_indices)
                    buffer_nnz += len(chunk_data)
                    if buffer_nnz >= write_buffer_size:
                        flush()

            if chunk_cache is not None:
                # Cached CSR chunks of X (avoids re-reading the source matrix).
                for filtered_data, filtered_indices, _n_cells in chunk_cache.iter_filtered_chunks(
                    segments[0].gene_indices, data_dtype
                ):
                    append(filtered_data, filtered_indices)
            else:
                for segment in segments:
                    for block in _segment_blocks(segment, chunk_size):
                        if sp.issparse(block):
                            csr = _ensure_csr(block, dtype=data_dtype)
                            if not csr.has_sorted_indices:
                                csr = csr.copy()
                                csr.sort_indices()
                            append(csr.data, csr.indices.astype(np.int32, copy=False))
                        else:
                            # Dense: numba-accelerated direct extraction.
                            chunk_data, chunk_indices, _row_nnz, _nnz = _extract_csr_components_dense(
                                block, data_dtype
                            )
                            append(chunk_data, chunk_indices)
            flush()

    if row_order is not None:
        _place_rows_in_order(
            segments, dest_group=dest_group, n_vars=n_vars, output_path=output_path, chunk_size=chunk_size,
            row_nnz=row_nnz, data_dtype=data_dtype, chunk_cache=chunk_cache, context=context,
            row_order=row_order, indptr=indptr, memory_limit_gb=memory_limit_gb,
        )


def _place_rows_in_order(
    segments: Sequence[_RowSegment], *, dest_group: str, n_vars: int, output_path: Path, chunk_size: int,
    row_nnz: np.ndarray, data_dtype: np.dtype, chunk_cache: Any, context: str, row_order: np.ndarray,
    indptr: np.ndarray, memory_limit_gb: float | None,
) -> None:
    """Fill :func:`_stream_write_matrix_subset`'s pre-sized ``dest_group``
    with the selected rows in ``row_order``, as :func:`sort_by_perturbation`
    places a source's rows."""
    n_obs = row_order.shape[0]
    dest = np.empty(n_obs, dtype=np.int64)
    dest[row_order] = np.arange(n_obs)

    def rows_in_source_order():
        major0 = 0
        if chunk_cache is not None:
            for data, indices, n_cells in chunk_cache.iter_filtered_chunks(segments[0].gene_indices, data_dtype):
                chunk_indptr = np.zeros(n_cells + 1, dtype=np.int64)
                np.cumsum(row_nnz[major0:major0 + n_cells], out=chunk_indptr[1:])
                yield major0, sp.csr_matrix((data, indices, chunk_indptr), shape=(n_cells, n_vars))
                major0 += n_cells
            return
        for segment in segments:
            for block in _segment_blocks(segment, chunk_size):
                csr = _ensure_csr(block, dtype=data_dtype) if sp.issparse(block) else sp.csr_matrix(
                    np.asarray(block), dtype=data_dtype)
                yield major0, csr
                major0 += csr.shape[0]

    minor_dtype = np.dtype(np.int32)
    bands = _contiguous_bands(
        row_nnz[row_order], per_item_bytes=np.dtype(data_dtype).itemsize + minor_dtype.itemsize,
        budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, context),
    )
    _transpose_in_bands(
        output_path, output_path, source_path=segments[0].source_path,
        chunks=lambda: _keyed_by_destination(rows_in_source_order(), dest, 0, n_obs),
        n_chunks=-(-n_obs // chunk_size), bands=bands, indptr=indptr, value_dtype=np.dtype(data_dtype),
        minor_dtype=minor_dtype, fn_name=context, band_kind="row", verbose=False, group=dest_group, label=context,
    )



def _resolve_axis_mask(mask, path: str | Path, axis: Literal["obs", "var"], *, name: str) -> np.ndarray | None:
    """``cell_mask`` / ``gene_mask`` of a streaming function as a boolean
    array over the file's cells (``axis="obs"``) or genes (``"var"``):
    ``None``, a boolean array of that length, or a sequence of obs or var
    names, every one of which must be in the file (a name the index repeats
    selects each of its rows). Reads the index only for names."""
    if mask is None:
        return None
    unit = "cells" if axis == "obs" else "genes"
    values = np.asarray(mask)
    with h5py.File(Path(path), "r") as f:
        group = f[_table_name(f, axis)]
        if values.dtype == bool:
            n = _h5_index_length(group)
            if values.shape != (n,):
                raise ValueError(f"{name} has shape {values.shape}; the file has {n} {unit}.")
            selected = values
        elif values.ndim == 1 and values.dtype.kind in "OUS":
            index = pd.Index(np.asarray(read_elem(group[_attr_str(group.attrs, "_index", "_index")])).astype(str))
            names = pd.Index(values.astype(str))
            missing = names[~names.isin(index)]
            if len(missing):
                raise KeyError(f"{name}: {len(missing)} names are not {axis}_names, e.g. {list(missing[:5])}.")
            selected = np.asarray(index.isin(names))
        else:
            raise TypeError(f"{name} must be a boolean array or a sequence of {axis}_names, not {values.dtype}.")
    if not selected.any():
        raise ValueError(f"{name} selects no {unit}.")
    return selected


def write_filtered_subset(
    source_path: str | Path,
    *,
    cell_mask: np.ndarray,
    gene_mask: np.ndarray,
    output_path: str | Path,
    chunk_size: int = 4096,
    var_assignments: dict[str, Sequence] | None = None,
    row_nnz: np.ndarray | None = None,
    total_nnz: int | None = None,
    data_dtype: np.dtype | None = None,
    chunk_cache: Any = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    row_order: np.ndarray | None = None,
    memory_limit_gb: float | None = None,
) -> None:
    """Stream a filtered AnnData view to disk without materialising ``X``.

    Every slot is carried through the filter, not just ``X``/``obs``/``var``:
    ``layers`` are streamed the same way as ``X`` (chunked, never fully
    materialised); ``obsm``/``varm``/``obsp``/``varp``/``uns`` are copied in
    memory (they are small relative to ``X`` — dense embeddings, sparse
    cell-cell/gene-gene graphs, or global metadata) and subset on whichever
    axis applies (``obsm``/``obsp`` by ``cell_mask``, ``varm``/``varp`` by
    ``gene_mask``). A source ``.raw`` is not copied — a warning is emitted
    instead, since regenerating it from the source is the caller's
    responsibility.

    Parameters
    ----------
    source_path
        Path to source h5ad file.
    cell_mask
        Boolean mask for cells to include.
    gene_mask
        Boolean mask for genes to include.
    output_path
        Path for output h5ad file.
    chunk_size
        Number of cells to process per chunk.
    var_assignments
        Optional dict of column assignments for var DataFrame.
    row_nnz
        Optional pre-computed non-zero counts per row for ``X``. When
        provided along with total_nnz and data_dtype, skips ``X``'s counting
        pass (layers always run their own counting pass).
    total_nnz
        Optional pre-computed total non-zero count for ``X``.
    data_dtype
        Optional pre-computed data type for ``X``'s sparse matrix.
    chunk_cache
        Optional _ChunkCache object from qc module. When provided, reads
        ``X``'s CSR data from cache instead of re-reading the source matrix.
    format_mismatch_policy
        What to do when ``X`` is CSC, which streaming by rows re-reads in
        full for every chunk; see :func:`stream_on_fast_axis`. A temporary
        CSR copy goes beside ``output_path``. Layers are streamed as stored.
    row_order
        The kept cells' order in the output, as positions among them (e.g.
        :func:`perturbation_sort_order` of their labels); None keeps the
        source's order. ``X``, the layers, ``obs``, ``obsm`` and ``obsp``
        follow it, placed from passes over the source in its own order.
    memory_limit_gb
        With ``row_order``, bounds the reordered rows held before they are
        written (half of it; ``None``: of the memory available), as in
        :func:`sort_by_perturbation`.
    """

    source_path = Path(source_path)
    output_path = Path(output_path)
    _refuse_overwriting_input([source_path], output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _replace_on_success(output_path) as partial:
        _write_filtered_subset(
            source_path,
            cell_mask=cell_mask,
            gene_mask=gene_mask,
            output_path=partial,
            chunk_size=chunk_size,
            var_assignments=var_assignments,
            row_nnz=row_nnz,
            total_nnz=total_nnz,
            data_dtype=data_dtype,
            chunk_cache=chunk_cache,
            format_mismatch_policy=format_mismatch_policy,
            row_order=row_order,
            memory_limit_gb=memory_limit_gb,
        )


def _write_filtered_subset(
    source_path: Path,
    *,
    cell_mask: np.ndarray,
    gene_mask: np.ndarray,
    output_path: Path,
    chunk_size: int,
    var_assignments: dict[str, Sequence] | None,
    row_nnz: np.ndarray | None,
    total_nnz: int | None,
    data_dtype: np.dtype | None,
    chunk_cache: Any,
    format_mismatch_policy: str,
    row_order: np.ndarray | None = None,
    memory_limit_gb: float | None = None,
) -> None:
    meta = _read_h5ad_metadata(source_path)
    obs = meta["obs"].iloc[cell_mask].copy()
    if row_order is not None:
        obs = obs.iloc[row_order]
    var = meta["var"].iloc[gene_mask].copy()
    obs.index = obs.index.astype(str)
    var.index = var.index.astype(str)
    # Drop stale categories so downstream tools (e.g. scanpy) only see
    # groups that have at least one cell in the filtered subset.
    for _col in obs.columns:
        if isinstance(obs[_col].dtype, pd.CategoricalDtype):
            obs[_col] = obs[_col].cat.remove_unused_categories()
    if var_assignments:
        for key, values in var_assignments.items():
            if len(values) != var.shape[0]:
                raise ValueError(
                    f"Length mismatch for column '{key}': expected {var.shape[0]}, received {len(values)}"
                )
            var[key] = np.asarray(values)
    if row_order is None:
        uns = filtered_sorting_metadata(meta["uns"], obs)
    else:  # the caller records the new order
        uns = {k: v for k, v in meta["uns"].items() if k != "sorting_metadata"}
    layer_keys, obsm_keys, varm_keys, obsp_keys, varp_keys = (
        meta[slot] for slot in ("layers", "obsm", "varm", "obsp", "varp")
    )

    if meta["has_raw"]:
        _messages.warn(
            "write_filtered_subset",
            "source AnnData has a `.raw` layer; it is not copied to the "
            "filtered/subsampled output. Regenerate it from the source file "
            "separately if you need it.",
        )

    n_obs = int(cell_mask.sum())
    n_vars = int(gene_mask.sum())

    gene_indices = np.flatnonzero(gene_mask)

    # Use pre-computed X values if all three are provided, otherwise compute
    need_counting_pass = row_nnz is None or total_nnz is None or data_dtype is None
    x_data_dtype = data_dtype
    if need_counting_pass:
        # _stream_write_matrix_subset will compute these; a placeholder dtype
        # is still needed for the initial ad.AnnData(...).write() below.
        x_data_dtype = None
    placeholder_dtype = x_data_dtype if x_data_dtype is not None else np.float32

    placeholder = sp.csr_matrix((n_obs, n_vars), dtype=placeholder_dtype)
    adata = ad.AnnData(placeholder, obs=obs, var=var, uns=uns)
    adata.write(output_path)

    with ExitStack() as stack:
        # A CSC X streamed by rows re-reads the whole matrix per chunk; the
        # cache, when given, holds X's rows already.
        x_path = source_path if chunk_cache is not None else stack.enter_context(stream_on_fast_axis(
            source_path, axis=0, policy=format_mismatch_policy, fn_name="write_filtered_subset",
            scratch_dir=output_path.parent, chunk_size=chunk_size,
        ))
        _stream_write_matrix_subset(
            [_RowSegment(x_path, "X", cell_mask, gene_indices)],
            dest_group="X",
            n_vars=n_vars,
            output_path=output_path,
            chunk_size=chunk_size,
            row_nnz=row_nnz,
            total_nnz=total_nnz,
            data_dtype=data_dtype,
            chunk_cache=chunk_cache,
            context="write_filtered_subset (X)",
            row_order=row_order,
            memory_limit_gb=memory_limit_gb,
        )

    for key in layer_keys:
        _stream_write_matrix_subset(
            [_RowSegment(source_path, f"layers/{key}", cell_mask, gene_indices)],
            dest_group=f"layers/{key}",
            n_vars=n_vars,
            output_path=output_path,
            chunk_size=chunk_size,
            context=f"write_filtered_subset (layers/{key})",
            row_order=row_order,
            memory_limit_gb=memory_limit_gb,
        )

    if obsm_keys or varm_keys or obsp_keys or varp_keys:
        with h5py.File(source_path, "r") as handle:
            _copy_extra_slots(
                output_path,
                source=_H5Slots(handle),
                obsm_keys=obsm_keys,
                varm_keys=varm_keys,
                obsp_keys=obsp_keys,
                varp_keys=varp_keys,
                cell_mask=cell_mask,
                gene_mask=gene_mask,
                row_order=row_order,
            )


def _file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _uns_equal(a: Any, b: Any) -> bool:
    """Whether two ``uns`` values are the same (dicts recursively, arrays
    element-wise); anything that cannot be compared counts as different."""
    try:
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            return a.keys() == b.keys() and all(_uns_equal(a[k], b[k]) for k in a)
        if isinstance(a, (np.ndarray, pd.Series, pd.DataFrame)) or isinstance(b, (np.ndarray, pd.Series, pd.DataFrame)):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return bool(a == b)
    except Exception:
        return False


def _scan_rows(
    path: Path, n_obs: int, gene_indices: np.ndarray, chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.dtype | None]:
    """Non-zero count and sum of each of the ``n_obs`` rows of ``path``'s
    ``X`` over ``gene_indices``, and the dtype of its stored values (``None``
    if there are none): the counting pass :func:`_stream_write_matrix_subset`
    would make, plus enough to tell two copies of a cell from two cells.

    A CSC ``X`` is read a block of columns at a time, which needs no
    row-major copy: only the row index and value of each entry matter."""
    with h5py.File(path, "r") as handle:
        elem = handle["X"]
        if isinstance(elem, h5py.Group) and _element_format(elem) == "csc":
            return _scan_csc_rows(elem, n_obs, gene_indices, chunk_size)
    nnz, sums, dtype = [], [], None
    segment = _RowSegment(path, "X", np.ones(n_obs, dtype=bool), gene_indices)
    for block in _segment_blocks(segment, chunk_size):
        csr = _ensure_csr(block)
        counts = np.diff(csr.indptr)
        nnz.append(counts)
        sums.append(np.bincount(np.repeat(np.arange(csr.shape[0]), counts), weights=csr.data,
                                minlength=csr.shape[0]))
        if csr.nnz:
            dtype = csr.data.dtype if dtype is None else np.result_type(dtype, csr.data.dtype)
    if not nnz:
        return np.zeros(0, dtype=np.int64), np.zeros(0), dtype
    return np.concatenate(nnz).astype(np.int64), np.concatenate(sums), dtype


def _scan_csc_rows(
    elem: h5py.Group, n_obs: int, gene_indices: np.ndarray, chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.dtype | None]:
    """:func:`_scan_rows` of a CSC matrix, in column blocks of about
    ``chunk_size`` rows' worth of entries."""
    indptr = elem["indptr"][:].astype(np.int64)
    n_cols = indptr.size - 1
    selected = np.zeros(n_cols, dtype=bool)
    selected[gene_indices[gene_indices >= 0]] = True
    nnz = np.zeros(n_obs, dtype=np.int64)
    sums = np.zeros(n_obs, dtype=np.float64)
    data_ds, indices_ds = elem["data"], elem["indices"]
    entries_per_block = max(1, chunk_size * n_cols)
    start = 0
    while start < n_cols:
        stop = int(np.searchsorted(indptr, indptr[start] + entries_per_block, side="right")) - 1
        stop = min(max(stop, start + 1), n_cols)
        lo, hi = int(indptr[start]), int(indptr[stop])
        if hi > lo:
            keep = np.repeat(selected[start:stop], np.diff(indptr[start : stop + 1]))
            rows = indices_ds[lo:hi][keep]
            nnz += np.bincount(rows, minlength=n_obs)
            sums += np.bincount(rows, weights=data_ds[lo:hi][keep], minlength=n_obs)
        start = stop
    dtype = data_ds.dtype if nnz.any() else None
    return nnz, sums, dtype


def _obsm_kind(value: Any) -> str:
    return "frame" if isinstance(value, pd.DataFrame) else "sparse" if sp.issparse(value) else "array"


def _obsm_compatible(values: Sequence[Any]) -> bool:
    """Whether ``obsm`` values from several files can be stacked: the same
    kind (array, sparse or DataFrame), width and, for DataFrames, columns."""
    first = values[0]
    return all(
        _obsm_kind(v) == _obsm_kind(first) and v.shape[1:] == first.shape[1:]
        and (_obsm_kind(v) != "frame" or v.columns.equals(first.columns))
        for v in values[1:]
    )


def _stack_obsm(parts: Sequence[Any], obs_names: pd.Index) -> Any:
    """Row-stack ``obsm`` values of one kind (see :func:`_obsm_compatible`)."""
    kind = _obsm_kind(parts[0])
    if kind == "frame":
        return pd.concat(parts).set_axis(obs_names)
    if kind == "sparse":
        return sp.vstack([sp.csr_matrix(part) for part in parts], format="csr")
    return np.concatenate([np.asarray(part) for part in parts])


def _obs_differs(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Where two obs columns of the same cells hold different values:
    numbers (and bools) compared as numbers, so ``0`` and ``0.0`` agree,
    anything else as text; missing in both counts as equal."""
    both_missing = a.isna().to_numpy() & b.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        same = a.to_numpy(dtype=np.float64, na_value=np.nan) == b.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        same = a.astype(str).to_numpy() == b.astype(str).to_numpy()
    return ~(same | both_missing)


def _merged_categorical_dtype(parts: Sequence[pd.Series], merged: pd.Series) -> pd.CategoricalDtype:
    """The dtype of a categorical column after concatenation: the files'
    own when they all have the same one (order and ``ordered`` kept), else
    their categories in order of first appearance, plus any values a file
    stored without categories."""
    dtypes = [part.dtype for part in parts]
    if all(isinstance(d, pd.CategoricalDtype) for d in dtypes) and all(d == dtypes[0] for d in dtypes):
        return dtypes[0]
    categories = pd.Index([])
    for part in parts:
        values = part.cat.categories if isinstance(part.dtype, pd.CategoricalDtype) else pd.Index(part.dropna().unique())
        categories = categories.append(values[~values.isin(categories)])
    extra = pd.Index(merged.dropna().unique())
    return pd.CategoricalDtype(categories.append(extra[~extra.isin(categories)]))


def _nullable(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """``frame`` with its bool and integer ``columns`` in nullable dtypes, so
    they stay writable beside the NA of files that lack the column or row."""
    frame = frame.copy()
    for column in frame.columns.intersection(list(columns)):
        if pd.api.types.is_bool_dtype(frame[column]):
            frame[column] = frame[column].astype("boolean")
        elif pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype("Int64")
    return frame


def _stringify_mixed_columns(obs: pd.DataFrame) -> list[str]:
    """Store as text the object columns whose values are not all text (one
    file's numbers beside another's strings), which h5ad cannot write; the
    names of the columns changed."""
    mixed = []
    for column in obs.columns:
        if obs[column].dtype != object:
            continue
        values = obs[column].dropna()
        if values.map(lambda v: isinstance(v, str)).all():
            continue
        obs[column] = obs[column].where(obs[column].isna(), obs[column].astype(str))
        mixed.append(column)
    return mixed


def _merge_column_dtypes(merged: pd.DataFrame, sources: Sequence[pd.DataFrame]) -> list[str]:
    """Give ``merged`` (the concatenation of ``sources``) one categorical dtype
    per column categorical in some source, and store as text the columns with
    text in some files and other values in others; the names of those."""
    mixed = []
    categorical = {
        c for frame in sources for c in frame.columns.intersection(merged.columns)
        if isinstance(frame[c].dtype, pd.CategoricalDtype)
    }
    for column in categorical:
        dtype = _merged_categorical_dtype([f[column] for f in sources if column in f.columns], merged[column])
        is_text = dtype.categories.map(lambda v: isinstance(v, str))
        if is_text.any() and not is_text.all():
            # h5ad cannot write mixed categories, so the column is stored as text.
            merged[column] = merged[column].where(merged[column].isna(), merged[column].astype(str))
            dtype = pd.CategoricalDtype(dtype.categories.astype(str).unique())
            mixed.append(column)
        merged[column] = merged[column].astype(dtype)
    return mixed + _stringify_mixed_columns(merged)


def concat_h5ad(
    paths: Sequence[str | Path],
    *,
    output_path: str | Path,
    join: Literal["inner", "outer"] = "inner",
    shared_cells: Literal["drop", "error"] = "drop",
    label: str | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Concatenate h5ad files along cells, on disk, dropping cells they share.

    Screens are often delivered as several files that each carry the same
    control cells; concatenating them as they are counts every shared cell
    once per file. Cells are matched by ``obs_names``: a barcode that occurs
    in more than one file must be the same cell there -- the same number of
    non-zeros and the same total over the output's genes (a gene a file
    lacks is zero there) -- or the call raises. ``obs`` values that differ
    between the copies (e.g. QC metrics computed per file) are warned about,
    and the first file's are kept.

    Each file's matrix is read twice, row chunk by row chunk: once to size
    the output and check the shared cells, once to write it into one CSR
    matrix. It is never held in memory.

    Parameters
    ----------
    paths
        The h5ad files, in output order.
    output_path
        Where to write the result (not one of ``paths``).
    join
        ``"inner"`` (default) keeps the genes every file has; ``"outer"``
        keeps every gene, as zeros in the files that lack it (pipelines that
        list only the genes detected in each sample).
    shared_cells
        ``"drop"`` (default) keeps each shared cell where it first occurs and
        drops its later copies, after checking they are the same cell.
        ``"error"`` raises if any cell occurs in more than one file.
    label
        If given, the name of an ``obs`` column recording each cell's source
        file, in the order of ``paths``: the file's stem, or the path as
        given if two files share a stem.
    chunk_size
        Number of cells read per streaming block. ``None`` (default) sizes it
        from ``memory_limit_gb`` and the output's genes, up to 4096.
    memory_limit_gb
        Memory budget in GB for the blocks read and for any temporary CSR
        copy (see ``format_mismatch_policy``). ``None`` detects the memory
        available, capped by the job's allocation when known; pass the
        run's allowance on a shared machine.
    format_mismatch_policy
        What to do with a file whose ``X`` is CSC, which streaming by rows
        re-reads in full for every chunk; see :func:`stream_on_fast_axis`.
        Temporary CSR copies go beside ``output_path``. Layers are streamed
        as stored.
    verbose
        Level 1 reports the cells and genes dropped. What is not carried over
        is a warning at any level.
    force
        Recompute even when ``output_path`` holds a result of this call: same
        files (path, size, modification time), in the same order, with the
        same arguments, as recorded in its ``uns["crispyx"]``.

    Returns
    -------
    AnnData
        The concatenated file. ``var`` holds the genes every file has, in the
        first file's order, with the first file's ``var`` columns; with
        ``join="outer"``, every file's genes in the order first seen, each
        with the values of the first file that has it (NA where that file
        lacks the column). ``X`` (always CSR) and every
        layer present in all files are concatenated; ``obs`` is the union of
        the files' columns (missing values are NA; a shared cell takes the
        values its first file lacks from a later copy); ``obsm`` keys
        present in all files as the same kind (array, sparse or DataFrame)
        and width are concatenated; ``uns`` keeps the keys every file has
        with equal values. ``obsp`` (cell-cell graphs), ``varm``/``varp``
        and ``.raw`` describe a single file and are not carried over.

    Examples
    --------
    >>> cx.pp.concat_h5ad(
    ...     ["pilot_a.h5ad", "pilot_b.h5ad"], output_path="pilot.h5ad", label="source",
    ... )
    """
    sources = [resolve_data_path(path) for path in paths]
    if not sources:
        raise ValueError("concat_h5ad needs at least one input file")
    if join not in ("inner", "outer"):
        raise ValueError(f"join must be 'inner' or 'outer'; received {join!r}")
    if shared_cells not in ("drop", "error"):
        raise ValueError(f"shared_cells must be 'drop' or 'error'; received {shared_cells!r}")
    output_path = Path(output_path)
    _refuse_overwriting_input(sources, output_path)
    if len({source.resolve() for source in sources}) != len(sources):
        raise ValueError("an input file is listed more than once")

    fingerprint = run_fingerprint(
        sources[0],
        params={"join": join, "shared_cells": shared_cells, "label": label},
        inputs=[_file_identity(source) for source in sources],
    )
    if not force and reusable(output_path, "concat", fingerprint, verbose):
        return AnnData(output_path)

    # ---- metadata of every file (obs/var/obsm/uns are small) ----
    metas = []
    for source in sources:
        meta = _read_h5ad_metadata(source)
        obs = meta["obs"]
        obs.index = obs.index.astype(str)
        if not obs.index.is_unique:
            raise ValueError(f"{source} has duplicate obs_names; make them unique first")
        var_names = pd.Index(meta["var"].index.astype(str))
        if not var_names.is_unique:
            raise ValueError(f"{source} has duplicate var_names; make them unique first")
        with h5py.File(source, "r") as handle:
            obsm = dict(_H5Slots(handle).obsm.items())
        metas.append({
            "obs": obs,
            "var": meta["var"],
            "var_names": var_names,
            "layers": meta["layers"],
            "obsm": obsm,
            "uns": {k: v for k, v in meta["uns"].items() if k != _PROVENANCE_KEY},
            "extra": [slot for slot in ("obsp", "varm", "varp") if meta[slot]]
            + (["raw"] if meta["has_raw"] else []),
        })
    name = "pp.concat_h5ad"
    if label is not None and any(label in meta["obs"].columns for meta in metas):
        raise ValueError(f"label column {label!r} already exists in obs")

    # ---- genes: those every file has (inner) or any file has (outer) ----
    genes = metas[0]["var_names"]
    for meta in metas[1:]:
        if join == "inner":
            genes = genes[genes.isin(meta["var_names"])]
        else:
            genes = genes.append(meta["var_names"][~meta["var_names"].isin(genes)])
    n_partial = len(set().union(*map(set, (meta["var_names"] for meta in metas)))) - len(
        functools.reduce(pd.Index.intersection, (meta["var_names"] for meta in metas)))
    if n_partial:
        action = "dropped" if join == "inner" else "filled with zeros where missing"
        _messages.vprint(verbose, name, f"{n_partial} genes not in every file are {action}")
    gene_indices = [meta["var_names"].get_indexer(genes).astype(np.int64) for meta in metas]

    # ---- cells: a shared cell is kept where it first occurs ----
    keep = [np.ones(len(meta["obs"]), dtype=bool) for meta in metas]
    pairs = []  # (earlier file, later file, the cells they share)
    first_seen = pd.Series(dtype=np.int64)  # obs_name -> file index of its first occurrence
    for i, meta in enumerate(metas):
        names = meta["obs"].index
        shared = names.isin(first_seen.index)
        if shared.any():
            shared_names = names[shared]
            if shared_cells == "error":
                raise ValueError(
                    f"{int(shared.sum())} cells of {sources[i]} also occur in an earlier file "
                    f"(e.g. {shared_names[:3].tolist()}); pass shared_cells='drop' to keep one copy."
                )
            for j in np.unique(first_seen[shared_names].to_numpy()):
                pairs.append((j, i, shared_names[first_seen[shared_names].to_numpy() == j]))
            keep[i] = ~shared
            _messages.vprint(
                verbose, name,
                f"{int(shared.sum())} cells of {sources[i]} already in an earlier file are dropped",
            )
        first_seen = pd.concat([first_seen, pd.Series(i, index=names[~shared], dtype=np.int64)])

    # ---- obs: union of columns; a shared cell fills what its first file lacks ----
    partial_columns = {
        c for meta in metas for c in meta["obs"].columns
        if not all(c in other["obs"].columns for other in metas)
    }
    frames = [_nullable(meta["obs"], partial_columns) for meta in metas]
    obs = pd.concat([frame[mask] for frame, mask in zip(frames, keep)], join="outer")
    categorical = {
        c for meta in metas for c in meta["obs"].columns
        if isinstance(meta["obs"][c].dtype, pd.CategoricalDtype)
    }
    for column in categorical:
        obs[column] = obs[column].astype(object)
    for frame, mask in zip(frames, keep):
        if not mask.all():
            obs.update(frame[~mask], overwrite=False)
    mixed = _merge_column_dtypes(obs, [meta["obs"] for meta in metas])
    if mixed:
        _messages.vprint(
            verbose, name,
            f"obs columns with text in some files and other values in others are stored as text: {mixed}",
        )
    if label is not None:
        labels = [source.stem for source in sources]
        if len(set(labels)) < len(labels):
            labels = [str(source) for source in sources]
        obs[label] = pd.Categorical(
            np.repeat(labels, [int(mask.sum()) for mask in keep]), categories=labels,
        )

    # ---- one pass over each X: the output's row sizes and the shared-cell check ----
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(
            # a band is read at the width of its source, which can exceed the output's
            len(obs), max(len(genes), *(len(meta["var_names"]) for meta in metas)),
            available_memory_gb=_resolve_memory_limit_bytes(memory_limit_gb, name) / 1e9,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # A CSC X is scanned as it is; for the write, each is streamed from a
    # temporary CSR copy made only while its rows are written.
    x_rows_from = [
        functools.partial(
            stream_on_fast_axis, source, axis=0, policy=format_mismatch_policy, fn_name=name,
            scratch_dir=output_path.parent, chunk_size=chunk_size, memory_limit_gb=memory_limit_gb, verbose=verbose,
        )
        for source in sources
    ]
    return _concat_matrices(
        sources, x_rows_from, metas, keep, pairs, gene_indices, genes, obs, fingerprint,
        output_path=output_path, chunk_size=chunk_size, verbose=verbose, name=name,
    )


def _concat_matrices(
    sources, x_rows_from, metas, keep, pairs, gene_indices, genes, obs, fingerprint,
    *, output_path: Path, chunk_size: int, verbose: int | bool, name: str,
) -> "AnnData":
    """The streaming half of :func:`concat_h5ad`: check the shared cells
    against each X, then write the output."""
    scans = [
        _scan_rows(source, len(meta["obs"]), indices, chunk_size)
        for source, meta, indices in zip(sources, metas, gene_indices)
    ]
    for j, i, names in pairs:
        rows_a = metas[j]["obs"].index.get_indexer(names)
        rows_b = metas[i]["obs"].index.get_indexer(names)
        (nnz_a, sums_a, _), (nnz_b, sums_b, _) = scans[j], scans[i]
        differs = (nnz_a[rows_a] != nnz_b[rows_b]) | ~np.isclose(
            sums_a[rows_a], sums_b[rows_b], rtol=1e-6, atol=1e-6,
        )
        if differs.any():
            raise ValueError(
                f"Cell {names[np.flatnonzero(differs)[0]]!r} occurs in {sources[j]} and {sources[i]} "
                "with different expression; shared barcodes must be the same cell."
            )
    for j, i, names in pairs:
        obs_a, obs_b = metas[j]["obs"].loc[names], metas[i]["obs"].loc[names]
        columns = [
            c for c in obs_a.columns.intersection(obs_b.columns)
            if _obs_differs(obs_a[c], obs_b[c]).any()
        ]
        if columns:
            _messages.warn(
                name,
                f"cells shared by {sources[j]} and {sources[i]} have different values in obs "
                f"columns {columns}; keeping those of {sources[j]}",
            )
    row_nnz = np.concatenate([nnz[mask] for (nnz, _, _), mask in zip(scans, keep)])
    dtypes = [dtype for _, _, dtype in scans if dtype is not None]
    data_dtype = np.result_type(*dtypes) if dtypes else np.dtype(np.float32)

    # ---- var, uns, layers, obsm ----
    var = metas[0]["var"].set_axis(metas[0]["var_names"])
    if len(genes) > len(var):  # outer join: a gene takes the first file's row that has it
        columns = var.columns
        rows, seen = [var], var.index
        for meta in metas[1:]:
            frame = meta["var"].set_axis(meta["var_names"])
            frame = frame.loc[~frame.index.isin(seen), frame.columns.intersection(columns)]
            rows.append(frame)
            seen = seen.append(frame.index)
        # Only a column some contributing file lacks gets NA, so only it needs a nullable dtype.
        partial = {c for c in columns for frame in rows[1:] if len(frame) and c not in frame.columns}
        var = pd.concat([_nullable(frame, partial) for frame in rows])
        mixed = _merge_column_dtypes(var, [meta["var"] for meta in metas])
        if mixed:
            _messages.vprint(
                verbose, name,
                f"var columns with text in some files and other values in others are stored as text: {mixed}",
            )
    var = var.loc[genes]
    uns = {
        key: value for key, value in metas[0]["uns"].items()
        if all(key in meta["uns"] and _uns_equal(value, meta["uns"][key]) for meta in metas[1:])
    }
    uns[_PROVENANCE_KEY] = stamp("concat", fingerprint)
    layers = [key for key in metas[0]["layers"] if all(key in meta["layers"] for meta in metas[1:])]
    obsm = {
        key: _stack_obsm([meta["obsm"][key][mask] for meta, mask in zip(metas, keep)], obs.index)
        for key in metas[0]["obsm"]
        if all(key in meta["obsm"] for meta in metas[1:])
        and _obsm_compatible([meta["obsm"][key] for meta in metas])
    }
    not_carried = sorted(
        {f"layers/{k}" for meta in metas for k in meta["layers"] if k not in layers}
        | {f"obsm/{k}" for meta in metas for k in meta["obsm"] if k not in obsm}
        | {f"uns/{k}" for meta in metas for k in meta["uns"] if k not in uns}
        | {slot for meta in metas for slot in meta["extra"]}
    )
    if not_carried:
        _messages.warn(name, f"not carried over: {not_carried}")

    def segments(key, rows_from=None):
        return [
            _RowSegment(source, key, mask, indices, opener)
            for source, mask, indices, opener in zip(
                sources, keep, gene_indices, rows_from or [None] * len(sources),
            )
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _replace_on_success(output_path) as partial:
        ad.AnnData(
            sp.csr_matrix((len(obs), len(genes)), dtype=np.float32),
            obs=obs, var=var, obsm=obsm, uns=uns,
        ).write(partial)
        _stream_write_matrix_subset(
            segments("X", x_rows_from), dest_group="X", n_vars=len(genes),
            output_path=partial, chunk_size=chunk_size, context=f"{name} (X)",
            row_nnz=row_nnz, total_nnz=int(row_nnz.sum()), data_dtype=data_dtype,
        )
        for key in layers:
            _stream_write_matrix_subset(
                segments(f"layers/{key}"), dest_group=f"layers/{key}",
                n_vars=len(genes), output_path=partial, chunk_size=chunk_size,
                context=f"{name} (layers/{key})",
            )
    _messages.print_done(verbose, name, f"{len(obs)} cells × {len(genes)} genes")
    _messages.print_saving(verbose, name, output_path)
    return AnnData(output_path)


@accepts_in_memory
def normalize_total_log1p(
    data: str | Path | "AnnData" | ad.AnnData,
    output_path: str | Path | None = None,
    *,
    normalize: bool = True,
    log1p: bool = True,
    target_sum: float = 1e4,
    chunk_size: int = 4096,
    output_dir: str | Path | None = None,
    data_name: str | None = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    verbose: int | bool = True,
) -> "AnnData":
    """Stream normalize and/or log-transform an h5ad file without loading it fully into memory.
    
    This function processes the source file in chunks, optionally applying:
    1. Total-count normalization (scanpy.pp.normalize_total equivalent)
    2. Log1p transformation (scanpy.pp.log1p equivalent)
    
    The output is written as a sparse CSR matrix. This is the streaming equivalent
    of calling ``scanpy.pp.normalize_total`` followed by ``scanpy.pp.log1p``.

    Only ``X`` is transformed. ``layers``/``obsm``/``varm``/``obsp``/``varp``/
    ``uns`` are carried through unchanged (cell/gene identity, order, and
    count never change here), same as :func:`write_filtered_subset` and
    :func:`downsample_counts`; a source ``.raw`` is dropped with a warning.

    Parameters
    ----------
    data
        Path to source h5ad file, or a backed AnnData object.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    output_path
        Path for output h5ad file. If None, uses output_dir/data_name pattern.
    normalize
        Whether to apply total-count normalization. Default True.
    log1p
        Whether to apply log1p transformation. Default True.
    target_sum
        Target total counts per cell after normalization. Default 1e4.
        Only used if normalize=True.
    chunk_size
        Number of cells to process per chunk. Default 4096.
    output_dir
        Directory for output file. Defaults to input file's directory.
    data_name
        Custom name for output file. If None, uses "normalized" suffix.
    format_mismatch_policy
        How to handle a source stored as CSC, whose row-(cell-)streaming here is
        O(total_nnz) per chunk and can be ~100x slower than CSR:

        * ``"auto"`` (default): measure the source's read throughput and
          convert only when the re-reads would actually cost more than one
          conversion does -- roughly, a large file on a slow (networked)
          filesystem streamed in many chunks. See
          :func:`resolve_auto_format_mismatch_policy`.
        * ``"warn"``: proceed but log a single actionable warning.
        * ``"convert"``: always convert the source to CSR in a temporary
          file (bounded-memory two-pass streaming) and stream from that; the
          temporary file is removed before returning.  The copy holds ``X``
          alone and needs about twice ``X``'s data in free disk space; a
          volume too small for it falls back to ``"warn"``.
        * ``"off"``: proceed silently with no warning.
    verbose
        Print progress information.
    
    Returns
    -------
    AnnData
        Read-only AnnData wrapper pointing to the output file.
    
    Examples
    --------
    >>> # Full normalization + log1p (default)
    >>> adata_norm = cx.pp.normalize_total_log1p(adata_ro, output_dir=OUTPUT_DIR, data_name="normalized")
    
    >>> # Only log1p (no normalization)
    >>> adata_log = cx.pp.normalize_total_log1p(adata_ro, normalize=False, output_dir=OUTPUT_DIR)
    
    >>> # Only normalization (no log1p)
    >>> adata_norm = cx.pp.normalize_total_log1p(adata_ro, log1p=False, output_dir=OUTPUT_DIR)
    
    >>> # Use explicit output path
    >>> adata_norm = cx.pp.normalize_total_log1p(adata_ro, "results/normalized.h5ad")

    >>> # Auto-convert a CSC source to CSR for fast cell-streaming
    >>> adata_norm = cx.pp.normalize_total_log1p(csc_path, format_mismatch_policy="convert")
    """
    if not normalize and not log1p:
        raise ValueError("At least one of normalize or log1p must be True")
    validate_format_mismatch_policy(format_mismatch_policy)

    # Resolve input path from various input types
    source_path = resolve_data_path(data, require_exists=True)

    # Resolve the output path from the *source* name here, before a temporary
    # fast-axis copy may replace the path that is actually streamed.
    if output_path is None:
        if normalize and log1p:
            suffix = "normalized_log1p"
        elif normalize:
            suffix = "normalized"
        else:
            suffix = "log1p"
        output_path = resolve_output_path(
            source_path, suffix=suffix, output_dir=output_dir, data_name=data_name,
        )
    output_path = Path(output_path)
    _refuse_overwriting_input([source_path], output_path)

    # Cell-(row-)streaming below is pathologically slow on CSC; resolve the
    # format mismatch according to policy before touching X. A temporary CSR
    # copy lives beside the output file, not in $TMPDIR. It carries X only,
    # so metadata and the non-X slots are always read from the source.
    with stream_on_fast_axis(
        source_path, axis=0, policy=format_mismatch_policy,
        fn_name="pp.normalize_total_log1p", scratch_dir=output_path.parent,
        chunk_size=chunk_size, verbose=verbose,
    ) as stream_path:
        return _normalize_total_log1p_impl(
            source_path,
            output_path,
            stream_path=stream_path,
            normalize=normalize,
            log1p=log1p,
            target_sum=target_sum,
            chunk_size=chunk_size,
            verbose=verbose,
        )


def _normalize_total_log1p_impl(
    source_path: Path,
    output_path: Path,
    *,
    stream_path: Path,
    normalize: bool,
    log1p: bool,
    target_sum: float,
    chunk_size: int,
    verbose: int | bool,
) -> "AnnData":
    """Core streaming normalize/log1p implementation (paths already resolved).

    ``X`` is streamed from ``stream_path`` (the source itself, or its
    temporary fast-axis copy); ``obs``/``var``/``uns`` and the copied
    ``layers``/``obsm``/``varm``/``obsp``/``varp`` slots come from
    ``source_path``.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ops = []
    if normalize:
        ops.append("normalize")
    if log1p:
        ops.append("log1p")
    _messages.print_saving(verbose, "pp.normalize_total_log1p", output_path)

    # Metadata and slot inventory from the source file.
    backed = read_backed(source_path)
    try:
        n_obs = backed.n_obs
        n_vars = backed.n_vars
        obs = backed.obs.copy()
        var = backed.var.copy()
        obs.index = obs.index.astype(str)
        var.index = var.index.astype(str)
        uns = dict(backed.uns)
        # anndata >= 0.13 exposes X itself as layers[None]; only real,
        # named layers should be streamed/copied here.
        layer_keys = [key for key in backed.layers.keys() if key is not None]
        obsm_keys = list(backed.obsm.keys())
        varm_keys = list(backed.varm.keys())
        obsp_keys = list(backed.obsp.keys())
        varp_keys = list(backed.varp.keys())
        has_raw = backed.raw is not None
    finally:
        backed.file.close()

    # First pass: count non-zeros per row (after normalization, same
    # sparsity as input).
    row_nnz = np.zeros(n_obs, dtype=np.int64)
    total_nnz = 0
    backed = read_backed(stream_path)
    try:
        row_offset = 0
        for slc, block in iter_matrix_chunks(
            backed, axis=0, chunk_size=chunk_size, convert_to_dense=False,
            warn_slow_axis=False,
        ):
            csr = _ensure_csr(block)
            counts = np.diff(csr.indptr)
            row_nnz[row_offset : row_offset + len(counts)] = counts
            total_nnz += int(csr.nnz)
            row_offset += len(counts)
    finally:
        backed.file.close()

    if has_raw:
        _messages.warn(
            "pp.normalize_total_log1p",
            "source AnnData has a `.raw` layer; it is not copied to the "
            "normalized output. Regenerate it from the source file "
            "separately if you need it.",
        )

    def _copy_slots(dest: Path) -> None:
        _copy_slots_unchanged(
            source_path, dest, layer_keys=layer_keys, obsm_keys=obsm_keys,
            varm_keys=varm_keys, obsp_keys=obsp_keys, varp_keys=varp_keys,
        )

    if total_nnz == 0:
        with _replace_on_success(output_path) as partial:
            # Empty matrix: write placeholder
            placeholder = sp.csr_matrix((n_obs, n_vars), dtype=np.float32)
            adata = ad.AnnData(placeholder, obs=obs, var=var, uns=uns)
            adata.write(partial)
            _copy_slots(partial)
        return AnnData(output_path)

    # Choose consistent index dtype for both indptr and indices.
    # scipy requires indptr and indices to share the same integer dtype;
    # mixed int32/int64 triggers "Output dtype not compatible" in scipy >= 1.15.
    idx_dtype = np.int32 if total_nnz <= np.iinfo(np.int32).max else np.int64

    # Compute indptr
    indptr = np.zeros(n_obs + 1, dtype=idx_dtype)
    np.cumsum(row_nnz, out=indptr[1:])

    # HDF5 chunk sizing
    hdf5_chunk_size = min(262144, max(8192, total_nnz // 16))

    with _replace_on_success(output_path) as partial:
        # Create output file with placeholder
        placeholder = sp.csr_matrix((n_obs, n_vars), dtype=np.float32)
        adata = ad.AnnData(placeholder, obs=obs, var=var, uns=uns)
        adata.write(partial)

        # Second pass: normalize, log1p, and write
        with h5py.File(partial, "r+", libver='latest') as dest:
            if "X" in dest:
                del dest["X"]
            grp = dest.create_group("X")
            grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
            grp.attrs["encoding-version"] = np.bytes_("0.1.0")
            
            data_ds = grp.create_dataset(
                "data",
                shape=(total_nnz,),
                dtype=np.float32,
                chunks=(hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None,
            )
            indices_ds = grp.create_dataset(
                "indices",
                shape=(total_nnz,),
                dtype=idx_dtype,
                chunks=(hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None,
            )
            grp.create_dataset("indptr", data=indptr)
            grp.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)

            backed = read_backed(stream_path)
            try:
                offset = 0
                evict = _EvictEvery(partial, stream_path)
                for slc, block in iter_matrix_chunks(
                    backed, axis=0, chunk_size=chunk_size, convert_to_dense=False,
                    warn_slow_axis=False,
                ):
                    csr = _ensure_csr(block)
                    
                    # Start with original data
                    processed_data = csr.data.astype(np.float32)
                    
                    # Apply normalization if requested
                    if normalize:
                        # Library size per cell
                        lib_sizes = np.asarray(csr.sum(axis=1)).ravel()
                        # Avoid division by zero
                        scale = np.divide(
                            target_sum, lib_sizes,
                            out=np.zeros_like(lib_sizes, dtype=np.float64),
                            where=lib_sizes > 0,
                        )
                        
                        # Apply normalization to data (CSR stores data in row-major order)
                        # For each row i, data[indptr[i]:indptr[i+1]] are the values
                        for i in range(csr.shape[0]):
                            start_idx = csr.indptr[i]
                            end_idx = csr.indptr[i + 1]
                            processed_data[start_idx:end_idx] = (
                                processed_data[start_idx:end_idx].astype(np.float64) * scale[i]
                            ).astype(np.float32)
                    
                    # Apply log1p if requested
                    if log1p:
                        processed_data = np.log1p(processed_data)
                    
                    # Write to HDF5
                    nnz = len(processed_data)
                    if nnz:
                        data_ds[offset : offset + nnz] = processed_data
                        indices_ds[offset : offset + nnz] = csr.indices.astype(idx_dtype)
                        offset += nnz
                        evict(nnz * 8)
            finally:
                backed.file.close()

        _copy_slots(partial)

    _messages.print_done(verbose, "pp.normalize_total_log1p", f"{n_obs} cells × {n_vars} genes")

    return AnnData(output_path)


def _row_seeds(random_state: int, n_obs: int) -> np.ndarray:
    """Deterministic per-row uint64 seeds for :func:`downsample_counts`.

    A vectorized splitmix64-style bit mix rather than one ``hashlib`` call per
    row (as ``_grouping._group_seed`` uses for per-*group* seeds) -- with up
    to millions of rows, a Python-level hash call per row would dominate
    runtime. Being a pure function of ``(random_state, row_index)``, the
    result -- and therefore each row's thinning -- is independent of
    chunk_size and chunk iteration order.

    Kept at the full 64-bit splitmix64 output (not truncated to 32 bits):
    at the "hundreds of thousands to millions of cells" scale this function
    targets, a 32-bit seed space collides between distinct rows often enough
    to give them bit-identical thinning draws (birthday bound), which breaks
    the documented per-cell independence of the sampling.
    """
    z = np.arange(n_obs, dtype=np.uint64)
    z += np.uint64(0x9E3779B97F4A7C15) + (np.uint64(random_state) << np.uint64(1))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


def _thin_csr_chunk(indptr: np.ndarray, data: np.ndarray, target: int, seeds: np.ndarray) -> None:
    """In-place exact thinning of a CSR chunk, without replacement.

    For each row whose total exceeds ``target``, draws a new per-gene count
    vector summing to ``target`` via ``Generator.multivariate_hypergeometric``
    -- the same distribution scanpy's ``downsample_counts(..., replace=False)``
    draws via its own choice/searchsorted decomposition
    (``scanpy.preprocessing._simple._downsample_array``), but as a single
    library call per row instead of a hand-rolled cumsum/choice/searchsorted/
    bincount sequence.

    ``seeds[r]`` seeds a fresh ``Generator`` for row ``r``, so results depend
    only on each row's own seed, not on how rows are grouped into chunks.
    """
    n_rows = indptr.shape[0] - 1
    for r in range(n_rows):
        start, end = indptr[r], indptr[r + 1]
        row = data[start:end]
        total = int(row.sum())
        if total <= target:
            continue
        rng = np.random.default_rng(int(seeds[r]))
        row[:] = rng.multivariate_hypergeometric(row, target)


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


@accepts_in_memory
def downsample_counts(
    data: str | Path | "AnnData" | ad.AnnData,
    output_path: str | Path | None = None,
    *,
    counts_per_cell: int,
    chunk_size: int = 4096,
    data_name: str | None = None,
    random_state: int = 0,
    verbose: int | bool = True,
) -> "AnnData":
    """Stream-thin every cell's counts down to at most ``counts_per_cell``.

    This is the streaming, dependency-free equivalent of
    ``scanpy.pp.downsample_counts(adata, counts_per_cell=..., replace=False)``:
    a cell already at or below the target is left unchanged; a cell above it
    has its counts thinned via exact sampling without replacement (see
    :func:`_thin_csr_chunk`), never loading the full matrix into memory.

    Unlike :func:`crispyx.pp.subsample`, this never changes *which* cells or
    genes are present -- it thins the values within every surviving cell. Use
    ``subsample`` first if you also want to reduce cell counts; the two are
    independent, composable streaming passes.

    Only ``X`` is thinned, matching ``scanpy.pp.downsample_counts``.
    ``layers``/``obsm``/``varm``/``obsp``/``varp``/``uns`` are carried
    through unchanged (cell/gene identity, order, and count never change
    here, only the values in ``X``); a source ``.raw`` is dropped with a
    warning, same as :func:`write_filtered_subset`. ``X`` must hold
    non-negative integer counts.

    Parameters
    ----------
    data
        Path to source h5ad file, or a backed AnnData object.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    output_path
        Path for output h5ad file. If None, derived from ``data_name``.
    counts_per_cell
        Target total count per cell. Must be a positive integer.
    chunk_size
        Number of cells to process per chunk. Default 4096.
    data_name
        Custom name for output file.
    random_state
        Seed. Thinning is deterministic for a fixed seed and independent of
        ``chunk_size``.
    verbose
        Print progress information.

    Returns
    -------
    AnnData
        Read-only AnnData wrapper pointing to the output file.
    """
    if not isinstance(counts_per_cell, (int, np.integer)) or counts_per_cell <= 0:
        raise ValueError("counts_per_cell must be a positive integer")

    source_path = resolve_data_path(data)
    output_path = resolve_output_path(
        source_path, suffix="downsample_counts", data_name=data_name, output_path=output_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _messages.print_saving(verbose, "pp.downsample_counts", output_path)

    backed = read_backed(source_path)
    try:
        n_obs, n_vars = backed.n_obs, backed.n_vars
        obs = backed.obs.copy()
        var = backed.var.copy()
        obs.index = obs.index.astype(str)
        var.index = var.index.astype(str)
        uns = dict(backed.uns)
        # anndata >= 0.13 exposes X itself as layers[None]; only real,
        # named layers should be streamed/copied here.
        layer_keys = [key for key in backed.layers.keys() if key is not None]
        obsm_keys = list(backed.obsm.keys())
        varm_keys = list(backed.varm.keys())
        obsp_keys = list(backed.obsp.keys())
        varp_keys = list(backed.varp.keys())
        has_raw = backed.raw is not None
        # Only the first chunk is checked -- same lightweight heuristic
        # de.py's t_test/wilcoxon_test use for the opposite check (that data
        # looks normalized, not raw). A cell above counts_per_cell whose data
        # isn't actually raw counts would otherwise be silently truncated to
        # int64 and thinned instead of raising.
        for _, chunk in iter_matrix_chunks(backed, axis=0, chunk_size=chunk_size, convert_to_dense=False):
            _validate_counts_chunk(chunk, context="pp.downsample_counts")
            break
    finally:
        backed.file.close()

    if has_raw:
        _messages.warn(
            "pp.downsample_counts",
            "source AnnData has a `.raw` layer; it is not copied to the "
            "downsampled output. Regenerate it from the source file "
            "separately if you need it.",
        )

    storage_format = get_matrix_storage_format(source_path)
    if storage_format == "dense":
        total_nnz_bound = n_obs * n_vars
        with h5py.File(source_path, "r") as f:
            x_obj = f["X"]
            src_dtype = x_obj.dtype if isinstance(x_obj, h5py.Dataset) else x_obj["data"].dtype
    else:
        with h5py.File(source_path, "r") as f:
            total_nnz_bound = f["X"]["data"].shape[0]
            src_dtype = f["X"]["data"].dtype

    with _replace_on_success(output_path) as partial:
        placeholder = sp.csr_matrix((n_obs, n_vars), dtype=src_dtype)
        ad.AnnData(placeholder, obs=obs, var=var, uns=uns).write(partial)

        n_thinned = 0
        if total_nnz_bound != 0:
            warn_if_disk_space_low(
                estimate_sparse_output_bytes(total_nnz_bound), partial, context="pp.downsample_counts",
            )
            idx_dtype = np.int32 if total_nnz_bound <= np.iinfo(np.int32).max else np.int64
            hdf5_chunk_size = min(262144, max(8192, total_nnz_bound // 16))
            seeds = _row_seeds(random_state, n_obs)
            row_nnz = np.zeros(n_obs, dtype=np.int64)

            with h5py.File(partial, "r+", libver="latest") as dest:
                if "X" in dest:
                    del dest["X"]
                grp = dest.create_group("X")
                grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
                grp.attrs["encoding-version"] = np.bytes_("0.1.0")

                # Upper-bounded, resizable: downsampling only ever removes nonzeros,
                # so the final size (known only after thinning) is <= total_nnz_bound.
                # One streaming pass writes at the running offset; resize() at the
                # end trims to the true final size -- no second pass over the source
                # and no re-drawing the random thinning to "just count" it first.
                data_ds = grp.create_dataset(
                    "data", shape=(total_nnz_bound,), maxshape=(total_nnz_bound,), dtype=src_dtype,
                    chunks=(hdf5_chunk_size,) if total_nnz_bound >= hdf5_chunk_size else None,
                )
                indices_ds = grp.create_dataset(
                    "indices", shape=(total_nnz_bound,), maxshape=(total_nnz_bound,), dtype=idx_dtype,
                    chunks=(hdf5_chunk_size,) if total_nnz_bound >= hdf5_chunk_size else None,
                )

                backed = read_backed(source_path)
                try:
                    offset = 0
                    row_offset = 0
                    evict = _EvictEvery(partial, source_path)
                    n_chunks = (n_obs + chunk_size - 1) // chunk_size
                    with _create_progress_context(n_chunks, "pp.downsample_counts", verbose, unit="chunk") as pbar:
                        for slc, block in iter_matrix_chunks(backed, axis=0, chunk_size=chunk_size, convert_to_dense=False):
                            csr = _ensure_csr(block)
                            n_rows = csr.shape[0]
                            chunk_seeds = seeds[row_offset : row_offset + n_rows]

                            # The thinning kernel needs exact integer counts; work in
                            # int64 regardless of the source's on-disk dtype (often
                            # float32) and cast back only when writing out.
                            row_totals_before = np.asarray(csr.sum(axis=1)).ravel()
                            thinned = np.rint(csr.data).astype(np.int64)
                            _thin_csr_chunk(csr.indptr, thinned, int(counts_per_cell), chunk_seeds)
                            n_thinned += int(np.count_nonzero(row_totals_before > counts_per_cell))

                            keep = thinned > 0
                            cum_keep = np.concatenate(([0], np.cumsum(keep)))
                            row_nnz[row_offset : row_offset + n_rows] = np.diff(cum_keep[csr.indptr])

                            kept_data = thinned[keep].astype(src_dtype, copy=False)
                            kept_indices = csr.indices[keep].astype(idx_dtype, copy=False)
                            nnz = kept_data.shape[0]
                            if nnz:
                                data_ds[offset : offset + nnz] = kept_data
                                indices_ds[offset : offset + nnz] = kept_indices
                                offset += nnz
                                evict(nnz * 8)
                            row_offset += n_rows
                            pbar.update(1)
                finally:
                    backed.file.close()

                data_ds.resize((offset,))
                indices_ds.resize((offset,))
                indptr = np.zeros(n_obs + 1, dtype=idx_dtype)
                np.cumsum(row_nnz, out=indptr[1:])
                grp.create_dataset("indptr", data=indptr)
                grp.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)

        # Only X's counts are thinned; every other slot is carried through.
        _copy_slots_unchanged(
            source_path, partial, layer_keys=layer_keys, obsm_keys=obsm_keys,
            varm_keys=varm_keys, obsp_keys=obsp_keys, varp_keys=varp_keys,
        )

    _messages.print_done(
        verbose, "pp.downsample_counts",
        f"{n_thinned}/{n_obs} cells thinned to <= {counts_per_cell} counts",
    )
    return AnnData(output_path)


def _recover_counts_block(csr: sp.csr_matrix, n_counts: np.ndarray | None, *, context: str) -> np.ndarray:
    """The integer counts behind one CSR block of ``log1p(normalize_total(counts))``
    values, as float32 in the block's own order; see :func:`recover_counts`.
    ``csr`` holds no stored zeros: one would be a cell's smallest value."""
    values = np.expm1(csr.data.astype(np.float64))
    if values.size == 0:
        return values.astype(np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{context}: X holds negative or non-finite values; not log1p data")
    counts = np.diff(csr.indptr)
    nonempty = counts > 0
    if n_counts is not None:
        sums = np.add.reduceat(values, csr.indptr[:-1][nonempty])
        scale = np.ones(csr.shape[0])
        scale[nonempty] = n_counts[nonempty] / sums
    else:
        scale = np.ones(csr.shape[0])
        scale[nonempty] = 1.0 / np.minimum.reduceat(values, csr.indptr[:-1][nonempty])
    recovered = values * np.repeat(scale, counts)
    rounded = np.rint(recovered)
    off = np.abs(recovered - rounded) > _RECOVER_COUNTS_TOLERANCE
    if off.any() or (rounded < 1).any():
        bad_rows = np.unique(np.repeat(np.arange(csr.shape[0]), counts)[off | (rounded < 1)])
        how = "the cell's total" if n_counts is not None else "the cell's smallest value as one count"
        raise ValueError(
            f"{context}: the recovered values of {len(bad_rows)} cells in a block of {csr.shape[0]} "
            f"are not integers (scaling by {how}; max deviation "
            f"{np.abs(recovered - rounded).max():.3f}). Either X is not log1p of a total-count "
            "normalisation, or these cells' smallest count is above 1: pass n_counts_column "
            "with each cell's original total."
        )
    return rounded.astype(np.float32)


#: How far a recovered value may lie from an integer before the recovery is
#: refused. float32 log1p and expm1 of counts up to ~1e5 round-trip within 0.01.
_RECOVER_COUNTS_TOLERANCE = 0.02


@accepts_in_memory
def recover_counts(
    data: str | Path | "AnnData" | ad.AnnData,
    output_path: str | Path | None = None,
    *,
    n_counts_column: str | None = None,
    chunk_size: int = 4096,
    data_name: str | None = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    verbose: int | bool = True,
) -> "AnnData":
    """Recover the integer counts behind a ``log1p(normalize_total(counts))``
    matrix, streamed.

    Screens are often published only after total-count normalisation and
    ``log1p``, while :func:`crispyx.tl.nb_glm_test`, pseudo-bulk count sums and
    :func:`downsample_counts` need the counts. ``expm1`` undoes the log and
    leaves each cell's counts multiplied by one factor, the normalisation
    target over the cell's total. That factor is recovered per cell:

    * with ``n_counts_column``, an ``obs`` column holding each cell's original
      total, as the total over the cell's ``expm1`` sum, which is exact;
    * otherwise as one over the cell's smallest non-zero ``expm1`` value,
      exact whenever the cell's smallest count is 1, which holds for
      practically every real cell.

    Every recovered value must lie within 0.02 of an integer and be at least
    1, or the call raises: a cell whose smallest count is 2 or more, a wrong
    total, or a matrix that is not ``log1p`` of a total-count normalisation
    all fail rather than yield rounded nonsense. A matrix that already holds
    integer counts is refused too.

    ``X`` is written as float32 CSR with the source's sparsity pattern, less
    any stored zeros. ``layers``/``obsm``/``varm``/``obsp``/``varp``/``uns`` are carried
    through unchanged; a source ``.raw`` is dropped with a warning.
    ``uns["crispyx_recover_counts"]`` records how the factor was found.

    Parameters
    ----------
    data
        Path to the source h5ad file, or a backed AnnData. An in-memory
        AnnData is streamed from a temporary copy; ``output_path`` is then
        required.
    output_path
        Path for the output h5ad file. If None, derived from ``data_name``.
    n_counts_column
        ``obs`` column with each cell's original total count, if known.
    chunk_size
        Number of cells per streamed block.
    data_name
        Custom name for the output file.
    format_mismatch_policy
        What to do with a CSC source, which streaming by rows re-reads in
        full for every chunk; see :func:`stream_on_fast_axis`.
    verbose
        Print progress information.

    Returns
    -------
    AnnData
        Read-only AnnData wrapper pointing to the output file.
    """
    name = "pp.recover_counts"
    validate_format_mismatch_policy(format_mismatch_policy)
    source_path = resolve_data_path(data)
    output_path = resolve_output_path(
        source_path, suffix="recover_counts", data_name=data_name, output_path=output_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _messages.print_saving(verbose, name, output_path)

    backed = read_backed(source_path)
    try:
        n_obs, n_vars = backed.n_obs, backed.n_vars
        obs = backed.obs.copy()
        var = backed.var.copy()
        obs.index = obs.index.astype(str)
        var.index = var.index.astype(str)
        uns = dict(backed.uns)
        layer_keys = [key for key in backed.layers.keys() if key is not None]
        obsm_keys = list(backed.obsm.keys())
        varm_keys = list(backed.varm.keys())
        obsp_keys = list(backed.obsp.keys())
        varp_keys = list(backed.varp.keys())
        has_raw = backed.raw is not None
    finally:
        backed.file.close()

    n_counts = None
    if n_counts_column is not None:
        if n_counts_column not in obs.columns:
            raise KeyError(
                f"n_counts_column '{n_counts_column}' not found in obs. Available: {list(obs.columns)}"
            )
        n_counts = pd.to_numeric(obs[n_counts_column]).to_numpy(dtype=np.float64)
        if not np.isfinite(n_counts).all() or (n_counts < 0).any():
            raise ValueError(f"{name}: '{n_counts_column}' must hold non-negative, finite totals for every cell")
    uns["crispyx_recover_counts"] = {
        "scale": f"n_counts_column:{n_counts_column}" if n_counts is not None else "row_minimum",
    }

    if has_raw:
        _messages.warn(
            name,
            "source AnnData has a `.raw` layer; it is not copied to the "
            "output. Regenerate it from the source file separately if you need it.",
        )

    with stream_on_fast_axis(
        source_path, axis=0, policy=format_mismatch_policy, fn_name=name,
        scratch_dir=output_path.parent, chunk_size=chunk_size, verbose=verbose,
    ) as stream_path:
        # First pass: the output has the source's sparsity pattern, so its
        # row pointers are known before any value is recovered. A stored
        # zero is dropped in both passes: left in, it would be a cell's
        # smallest value and its scale 1/0.
        row_nnz = np.zeros(n_obs, dtype=np.int64)
        backed = read_backed(stream_path)
        try:
            row = 0
            first = True
            for _, block in iter_matrix_chunks(
                backed, axis=0, chunk_size=chunk_size, convert_to_dense=False, warn_slow_axis=False,
            ):
                csr = _ensure_csr(block)
                csr.eliminate_zeros()
                if first and csr.nnz and _looks_like_counts(csr.data):
                    raise ValueError(
                        f"{name}: X already holds integer counts; there is nothing to recover."
                    )
                first = False
                row_nnz[row:row + csr.shape[0]] = np.diff(csr.indptr)
                row += csr.shape[0]
        finally:
            backed.file.close()
        total_nnz = int(row_nnz.sum())
        idx_dtype = np.int32 if total_nnz <= np.iinfo(np.int32).max else np.int64
        indptr = np.zeros(n_obs + 1, dtype=idx_dtype)
        np.cumsum(row_nnz, out=indptr[1:])
        hdf5_chunk_size = min(262144, max(8192, total_nnz // 16))
        warn_if_disk_space_low(estimate_sparse_output_bytes(total_nnz), output_path, context=name)

        with _replace_on_success(output_path) as partial:
            placeholder = sp.csr_matrix((n_obs, n_vars), dtype=np.float32)
            ad.AnnData(placeholder, obs=obs, var=var, uns=uns).write(partial)
            with h5py.File(partial, "r+", libver="latest") as dest:
                if "X" in dest:
                    del dest["X"]
                grp = dest.create_group("X")
                grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
                grp.attrs["encoding-version"] = np.bytes_("0.1.0")
                grp.attrs["shape"] = np.array([n_obs, n_vars], dtype=np.int64)
                chunks = (hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None
                data_ds = grp.create_dataset("data", shape=(total_nnz,), dtype=np.float32, chunks=chunks)
                indices_ds = grp.create_dataset("indices", shape=(total_nnz,), dtype=idx_dtype, chunks=chunks)
                grp.create_dataset("indptr", data=indptr)

                backed = read_backed(stream_path)
                try:
                    offset = 0
                    row = 0
                    evict = _EvictEvery(partial, stream_path)
                    n_chunks = (n_obs + chunk_size - 1) // chunk_size
                    with _create_progress_context(n_chunks, name, verbose, unit="chunk") as pbar:
                        for _, block in iter_matrix_chunks(
                            backed, axis=0, chunk_size=chunk_size, convert_to_dense=False,
                            warn_slow_axis=False,
                        ):
                            csr = _ensure_csr(block)
                            csr.eliminate_zeros()
                            totals = None if n_counts is None else n_counts[row:row + csr.shape[0]]
                            values = _recover_counts_block(csr, totals, context=name)
                            nnz = values.shape[0]
                            if nnz:
                                data_ds[offset:offset + nnz] = values
                                indices_ds[offset:offset + nnz] = csr.indices.astype(idx_dtype, copy=False)
                                offset += nnz
                                evict(nnz * 8)
                            row += csr.shape[0]
                            pbar.update(1)
                finally:
                    backed.file.close()

            _copy_slots_unchanged(
                source_path, partial, layer_keys=layer_keys, obsm_keys=obsm_keys,
                varm_keys=varm_keys, obsp_keys=obsp_keys, varp_keys=varp_keys,
            )

    _messages.print_done(verbose, name, f"{n_obs} cells × {n_vars} genes, {total_nnz} counts recovered")
    return AnnData(output_path)


def _gene_groups(var: pd.DataFrame, by: "str | pd.Series | Sequence", *, context: str) -> tuple[np.ndarray, pd.DataFrame]:
    """The group of every source gene (``-1`` for a dropped one) and the
    ``var`` table of the collapsed genes, one row per group in the order the
    groups first appear. A Series ``by`` is aligned to ``var`` by its index,
    any other sequence by position."""
    by_column = by if isinstance(by, str) else None
    if by_column is not None:
        if by_column not in var.columns:
            raise KeyError(f"{context}: var has no column '{by_column}'. Available: {list(var.columns)}")
        keys = var[by_column]
    elif isinstance(by, pd.Series):
        index = pd.Index(by.index.astype(str))
        if index.has_duplicates:
            raise ValueError(f"{context}: the index of `by` names some genes more than once")
        missing = var.index.difference(index)
        if len(missing):
            raise KeyError(
                f"{context}: `by` has no key for {len(missing)} of {len(var)} genes (first: {missing[:3].tolist()}); "
                "index a Series by var_names, or pass a list or array for one key per gene in var order"
            )
        keys = pd.Series(by.to_numpy(), index=index).reindex(var.index)
    else:
        values = np.asarray(by, dtype=object)
        if len(values) != len(var):
            raise ValueError(f"{context}: `by` has {len(values)} keys for {len(var)} genes")
        keys = pd.Series(values, index=var.index)
    keys = keys.astype(object).where(keys.notna(), None)
    keys = keys.map(lambda k: None if k is None or str(k) == "" else str(k))
    kept = keys.notna().to_numpy()
    if not kept.any():
        raise ValueError(f"{context}: every gene has a missing key; nothing would be left")
    codes, groups = pd.factorize(keys[kept], sort=False)
    group_of_gene = np.full(len(var), -1, dtype=np.int64)
    group_of_gene[kept] = codes
    new_var = pd.DataFrame(index=pd.Index(groups, name=var.index.name, dtype=object))
    new_var["n_source_genes"] = np.bincount(codes, minlength=len(groups))
    source = var.loc[kept]
    for column in source.columns:
        if column == by_column or column == "n_source_genes":
            continue
        values = source[column].astype(object).where(source[column].notna(), None).to_numpy()
        per_group = pd.Series(values).groupby(codes).nunique(dropna=False)
        if (per_group == 1).all():
            first = np.zeros(len(groups), dtype=np.int64)
            first[codes[::-1]] = np.arange(len(codes))[::-1]
            new_var[column] = source[column].to_numpy()[first]
    return group_of_gene, new_var


@accepts_in_memory
def collapse_genes(
    data: str | Path | "AnnData" | ad.AnnData,
    output_path: str | Path | None = None,
    *,
    by: "str | pd.Series | Sequence",
    chunk_size: int = 4096,
    data_name: str | None = None,
    format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    verbose: int | bool = True,
) -> "AnnData":
    """Sum the rows of ``var`` that are one gene, streamed.

    A published matrix often carries one gene on several rows: Ensembl IDs
    that share a symbol, the ``_PAR_Y`` copy of a pseudo-autosomal gene beside
    its X copy, ``GENE-1``/``GENE-2`` left by ``var_names_make_unique``, or
    the rows of two annotation releases after a concatenation. Summing them
    makes the gene one feature, so a test does not split its counts, a
    symbol does not name two rows and a join across screens pairs the right
    genes. The grouping key is supplied by the caller: a ``var`` column, or a
    Series/array with one key per source gene. A gene whose key is missing
    (``NA`` or ``""``) is dropped. The release-pinned mapping that derives
    such a key from Ensembl history is planned for a later version; until
    then build it with your own reference table.

    The output ``var`` has one row per key, in the order the keys first
    appear, a ``n_source_genes`` column, and every source ``var`` column that
    takes a single value within each group (a column that differs between the
    rows of a gene is dropped). ``X`` is written as float32 CSR; ``obs``,
    ``obsm``, ``obsp`` and ``uns`` are carried through, while ``layers``,
    ``varm``, ``varp`` and ``.raw``, which are per source gene, are dropped
    with a warning. ``uns["crispyx_collapse_genes"]`` records the counts.

    Parameters
    ----------
    data
        Path to the source h5ad file, or a backed AnnData. An in-memory
        AnnData is streamed from a temporary copy; ``output_path`` is then
        required.
    output_path
        Path for the output h5ad file. If None, derived from ``data_name``.
    by
        A ``var`` column name, a Series indexed by ``var_names`` (aligned by
        index; every gene must have an entry), or a list or array with one
        key per source gene in ``var`` order.
    chunk_size
        Number of cells per streamed block.
    data_name
        Custom name for the output file.
    format_mismatch_policy
        What to do with a CSC source, which streaming by rows re-reads in
        full for every chunk; see :func:`stream_on_fast_axis`.
    verbose
        Print progress information.

    Returns
    -------
    AnnData
        Read-only AnnData wrapper pointing to the output file.
    """
    name = "pp.collapse_genes"
    validate_format_mismatch_policy(format_mismatch_policy)
    source_path = resolve_data_path(data)
    output_path = resolve_output_path(
        source_path, suffix="collapse_genes", data_name=data_name, output_path=output_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _messages.print_saving(verbose, name, output_path)

    meta = _read_h5ad_metadata(source_path)
    obs, var, uns = meta["obs"], meta["var"], dict(meta["uns"])
    obs.index = obs.index.astype(str)
    var.index = var.index.astype(str)
    n_obs, n_vars = len(obs), len(var)
    group_of_gene, new_var = _gene_groups(var, by, context=name)
    n_genes = len(new_var)
    n_dropped = int((group_of_gene < 0).sum())
    kept = group_of_gene >= 0
    summing = sp.csc_matrix(
        (np.ones(int(kept.sum()), dtype=np.float32), (np.flatnonzero(kept), group_of_gene[kept])),
        shape=(n_vars, n_genes),
    )
    uns["crispyx_collapse_genes"] = {
        "by": by if isinstance(by, str) else "keys",
        "n_source_genes": n_vars,
        "n_genes": n_genes,
        "n_dropped": n_dropped,
    }
    dropped_slots = [slot for slot in ("layers", "varm", "varp") if meta[slot]] + (["raw"] if meta["has_raw"] else [])
    if dropped_slots:
        _messages.warn(
            name,
            f"{', '.join(dropped_slots)} are per source gene and are not copied to the output; "
            "collapse each layer you need separately.",
        )
    _messages.vprint(
        verbose, name,
        f"{n_vars} genes → {n_genes} ({int((new_var['n_source_genes'] > 1).sum())} summed from several rows, "
        f"{n_dropped} dropped for a missing key)",
    )

    with stream_on_fast_axis(
        source_path, axis=0, policy=format_mismatch_policy, fn_name=name,
        scratch_dir=output_path.parent, chunk_size=chunk_size, verbose=verbose,
    ) as stream_path:
        with h5py.File(stream_path, "r") as handle:
            source_nnz = handle["X/data"].shape[0] if isinstance(handle["X"], h5py.Group) else n_obs * n_vars
        warn_if_disk_space_low(estimate_sparse_output_bytes(source_nnz), output_path, context=name)
        hdf5_chunk_size = min(262144, max(8192, source_nnz // 16))

        with _replace_on_success(output_path) as partial:
            placeholder = sp.csr_matrix((n_obs, n_genes), dtype=np.float32)
            ad.AnnData(placeholder, obs=obs, var=new_var, uns=uns).write(partial)
            with h5py.File(partial, "r+", libver="latest") as dest:
                if "X" in dest:
                    del dest["X"]
                grp = dest.create_group("X")
                grp.attrs["encoding-type"] = np.bytes_("csr_matrix")
                grp.attrs["encoding-version"] = np.bytes_("0.1.0")
                grp.attrs["shape"] = np.array([n_obs, n_genes], dtype=np.int64)
                data_ds = grp.create_dataset(
                    "data", shape=(0,), maxshape=(None,), dtype=np.float32, chunks=(hdf5_chunk_size,),
                )
                indices_ds = grp.create_dataset(
                    "indices", shape=(0,), maxshape=(None,), dtype=np.int32, chunks=(hdf5_chunk_size,),
                )
                indptr_ds = grp.create_dataset("indptr", shape=(n_obs + 1,), dtype=np.int64)
                indptr_ds[0] = 0

                backed = read_backed(stream_path)
                try:
                    offset = 0
                    row = 0
                    evict = _EvictEvery(partial, stream_path)
                    n_chunks = (n_obs + chunk_size - 1) // chunk_size
                    with _create_progress_context(n_chunks, name, verbose, unit="chunk") as pbar:
                        for _, block in iter_matrix_chunks(
                            backed, axis=0, chunk_size=chunk_size, convert_to_dense=False,
                            warn_slow_axis=False,
                        ):
                            csr = sp.csr_matrix(_ensure_csr(block, dtype=np.float32) @ summing)
                            csr.sum_duplicates()
                            csr.sort_indices()
                            nnz = csr.nnz
                            if nnz:
                                data_ds.resize((offset + nnz,))
                                indices_ds.resize((offset + nnz,))
                                data_ds[offset:offset + nnz] = csr.data
                                indices_ds[offset:offset + nnz] = csr.indices.astype(np.int32, copy=False)
                                evict(nnz * 8)
                            indptr_ds[row + 1:row + 1 + csr.shape[0]] = csr.indptr[1:].astype(np.int64) + offset
                            offset += nnz
                            row += csr.shape[0]
                            pbar.update(1)
                finally:
                    backed.file.close()
                total_nnz = offset

            if meta["obsm"] or meta["obsp"]:
                with h5py.File(source_path, "r") as handle:
                    _copy_extra_slots(
                        partial, source=_H5Slots(handle), obsm_keys=meta["obsm"], varm_keys=[],
                        obsp_keys=meta["obsp"], varp_keys=[], cell_mask=None, gene_mask=None,
                    )

    _messages.print_done(verbose, name, f"{n_obs} cells × {n_genes} genes, {total_nnz} non-zeros")
    return AnnData(output_path)


def _conversion_buffer_budget_bytes(memory_limit_gb: float | None, name: str | None = None) -> float:
    """Bytes the CSR<->CSC converters may hold in their output buffers.

    Half of the call's budget (:func:`_resolve_memory_limit_bytes`: the
    limit less what the process held once crispyx was imported, capped by what the job will grant);
    the other half is headroom for the per-chunk working set.
    """
    return 0.5 * _resolve_memory_limit_bytes(memory_limit_gb, name)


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


class _KeyedRows(NamedTuple):
    """A CSR row chunk whose row ``i`` is output row ``keys[i]``: a row
    permutation, placed by copying each row whole (:func:`_copy_rows_band`)
    rather than by transposing."""

    keys: np.ndarray
    csr: sp.csr_matrix

    @property
    def nnz(self) -> int:
        return self.csr.nnz

    def keyed_columns(self, n_out: int) -> sp.csc_matrix:
        """The chunk as columns whose indices are output rows, for the spill
        path, which splits non-zeros by band."""
        csc = self.csr.tocsc()
        return sp.csc_matrix((csc.data, self.keys[csc.indices], csc.indptr), shape=(n_out, csc.shape[1]))


@njit(cache=True)
def _copy_rows_band(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, keys: np.ndarray, lo: int, hi: int,
    offset: np.ndarray, out_vals: np.ndarray, out_minor: np.ndarray,
) -> None:
    """Copy each CSR row ``i`` whose output row ``keys[i]`` falls in band
    ``[lo, hi)`` to that row's place in the band's buffers (``offset[k - lo]``,
    advanced in place)."""
    for i in range(indptr.shape[0] - 1):
        k = keys[i]
        if lo <= k < hi:
            pos = offset[k - lo]
            for j in range(indptr[i], indptr[i + 1]):
                out_vals[pos] = data[j]
                out_minor[pos] = indices[j]
                pos += 1
            offset[k - lo] = pos


@contextmanager
def _replace_on_success(output_path: Path) -> Iterator[Path]:
    """Yield a partial path beside ``output_path``; rename it over
    ``output_path`` only when the block completes and the file's sparse
    layout checks out.

    Every writer fills its output over time -- the converters pre-size ``X``
    and fill it band by band, the streaming writers append to it -- so a run
    killed midway (Ctrl-C, OOM, ENOSPC, a scheduler timeout) would otherwise
    leave a structurally valid file whose missing part reads as zeros, and a
    later call could take it for a result. Writing to a partial name and
    renaming on success means ``output_path`` either holds a complete result
    or is whatever was there before; the partial file is removed on any exit
    that is not a normal completion.

    The partial name carries this process's PID and host, so two jobs that
    write the same output (a job array with one misconfigured path, a rerun
    started before the first finished) each write their own file and the
    later rename wins with a complete one, rather than one job renaming the
    other's half-written file into place.

    Before the rename, :func:`check_sparse_layout` reads the file's
    compressed-sparse ``X`` pointers: a write that stopped short of the
    pointers' last entry is refused here rather than returned.
    """
    # Hidden while it is being written, but only one leading dot: the target
    # may itself be a dot-prefixed scratch copy, and "..cx_x.h5ad.partial"
    # would not match the stale-copy sweep's pattern.
    stem = output_path.name if output_path.name.startswith(".") else f".{output_path.name}"
    partial = output_path.with_name(f"{stem}.{_os.getpid()}-{_HOST_TAG}.partial")
    try:
        yield partial
        check_sparse_layout(partial)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise
    partial.replace(output_path)


def check_sparse_layout(path: str | Path) -> None:
    """Raise ``ValueError`` if the compressed-sparse ``X`` of the h5ad at
    ``path`` has inconsistent pointers.

    Reads ``X/indptr`` and the lengths of ``X/data`` and ``X/indices`` only,
    never the values, so it costs one small read on any file. A dense or
    absent ``X`` passes. The checks are the ones a truncated or interleaved
    write fails: ``indptr`` has ``shape[0] + 1`` (CSR) or ``shape[1] + 1``
    (CSC) entries, starts at zero, never decreases, and ends at the length
    of ``data``, which equals the length of ``indices``.
    """
    path = Path(path)
    with h5py.File(path, "r") as handle:
        if "X" not in handle or not isinstance(handle["X"], h5py.Group):
            return
        group = handle["X"]
        encoding = group.attrs.get("encoding-type")
        encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
        if encoding not in ("csr_matrix", "csc_matrix"):
            return
        shape = tuple(int(n) for n in group.attrs["shape"])
        n_major = shape[0] if encoding == "csr_matrix" else shape[1]
        indptr = group["indptr"][...]
        n_data, n_indices = group["data"].shape[0], group["indices"].shape[0]
    problems = []
    if indptr.shape != (n_major + 1,):
        problems.append(f"indptr has {indptr.shape[0]} entries, expected {n_major + 1}")
    if indptr.size and indptr[0] != 0:
        problems.append(f"indptr starts at {indptr[0]}, not 0")
    if indptr.size and np.any(np.diff(indptr) < 0):
        problems.append("indptr decreases")
    if indptr.size and indptr[-1] != n_data:
        problems.append(f"indptr ends at {indptr[-1]} but data has {n_data} values")
    if n_data != n_indices:
        problems.append(f"data has {n_data} values but indices has {n_indices}")
    if problems:
        raise ValueError(
            f"{path.name}: the {encoding} X is inconsistent ({'; '.join(problems)}); "
            "the file was not written completely"
        )


def _presized_sparse(
    dest: h5py.File,
    key: str,
    *,
    encoding: str,
    shape: tuple[int, int],
    indptr: np.ndarray,
    total_nnz: int,
    value_dtype: np.dtype,
    index_dtype: np.dtype,
) -> None:
    """Replace ``key`` of the open h5ad ``dest`` with a compressed-sparse
    group whose ``data``/``indices`` are pre-sized to ``total_nnz``."""
    if key in dest:
        del dest[key]
    grp = dest.create_group(key)
    grp.attrs["encoding-type"] = np.bytes_(encoding)
    grp.attrs["encoding-version"] = np.bytes_("0.1.0")
    grp.attrs["shape"] = np.array(shape, dtype=np.int64)
    hdf5_chunk_size = min(262144, max(8192, total_nnz // 16))
    chunk_arg = (hdf5_chunk_size,) if total_nnz >= hdf5_chunk_size else None
    grp.create_dataset("data", shape=(total_nnz,), dtype=value_dtype, chunks=chunk_arg)
    grp.create_dataset("indices", shape=(total_nnz,), dtype=index_dtype, chunks=chunk_arg)
    grp.create_dataset("indptr", data=indptr)


# Bytes of one band written per call; the output's page cache is evicted
# between calls, so a band of tens of GB never sits in a job's page cache
# all at once.
_BAND_WRITE_BYTES = 1 << 30


def _write_band(
    ds_data: h5py.Dataset,
    ds_secondary: h5py.Dataset,
    base: int,
    values: np.ndarray,
    secondary: np.ndarray,
    evict: _EvictEvery,
) -> None:
    """Write a finished band of ``values`` and its row (CSC) or column (CSR)
    indices into the pre-sized datasets at ``base``, in slices of about
    ``_BAND_WRITE_BYTES``, reporting each slice to ``evict``."""
    per_item = values.itemsize + secondary.itemsize
    step = max(1, _BAND_WRITE_BYTES // per_item)
    for start in range(0, values.shape[0], step):
        stop = min(start + step, values.shape[0])
        ds_data[base + start:base + stop] = values[start:stop]
        ds_secondary[base + start:base + stop] = secondary[start:stop]
        evict((stop - start) * per_item)


@njit(cache=True)
def _split_by_band(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    major0: int,
    band_of: np.ndarray,
    cursor: np.ndarray,
    keys: np.ndarray,
    minors: np.ndarray,
    vals: np.ndarray,
) -> None:
    """Group one compressed chunk's non-zeros by the band of their key
    (``band_of[key]``), each band's in source order: band ``b`` fills
    ``keys``/``minors``/``vals`` from ``cursor[b]``, which is advanced."""
    for m in range(indptr.shape[0] - 1):
        minor = major0 + m
        for j in range(indptr[m], indptr[m + 1]):
            k = indices[j]
            b = band_of[k]
            pos = cursor[b]
            keys[pos] = k
            minors[pos] = minor
            vals[pos] = data[j]
            cursor[b] = pos + 1


@njit(cache=True)
def _scatter_coo(
    keys: np.ndarray,
    minors: np.ndarray,
    vals: np.ndarray,
    lo: int,
    offset: np.ndarray,
    out_vals: np.ndarray,
    out_minor: np.ndarray,
) -> None:
    """:func:`_scatter_band` for non-zeros already split out as
    ``(key, minor, value)`` triples of band ``[lo, ...)``, in source order."""
    for i in range(keys.shape[0]):
        k = keys[i] - lo
        pos = offset[k]
        out_vals[pos] = vals[i]
        out_minor[pos] = minors[i]
        offset[k] = pos + 1


def _source_chunks(
    source_path: Path, axis: int, chunk_size: int, key: str = "X",
) -> Iterator[tuple[int, sp.spmatrix]]:
    """``(first major index, chunk)`` over the matrix ``key`` of the source:
    CSR row chunks for ``axis=0``, CSC column chunks for ``axis=1``."""
    with _open_matrix(source_path, key) as matrix:
        major0 = 0
        for _slc, block in iter_matrix_chunks(None, matrix=matrix, axis=axis, chunk_size=chunk_size,
                                              convert_to_dense=False):
            if axis == 0:
                chunk = _ensure_csr(block)
            else:
                chunk = sp.csc_matrix(block) if sp.issparse(block) else sp.csc_matrix(np.asarray(block))
            yield major0, chunk
            major0 += chunk.shape[axis]


#: Spilled triples read back per call when a band is rebuilt from its files.
_SPILL_READ_ITEMS = 1 << 25

#: File descriptors kept free for everything else the process opens.
_SPARE_OPEN_FILES = 64


def _scratch_root(required_bytes: float, fallback: Path) -> Path:
    """Where a scratch file of ``required_bytes`` goes: the temporary
    directory -- node-local on a cluster, off a synced or shared output
    volume on a personal computer -- when it is on disk and has room, else
    ``fallback``. A RAM-backed one (:func:`~crispyx._core.budget._is_ram_backed`)
    would hold the file in memory, charged to the job's limit."""
    tmp = Path(tempfile.gettempdir())
    free = _free_bytes_at(tmp)
    if not _is_ram_backed(tmp) and free is not None and free >= 1.1 * required_bytes:
        return tmp
    return fallback


def _spill_dir(
    spill_bytes: float, output_path: Path, output_bytes: float, source_path: Path, reread_bytes: float
) -> Path | None:
    """Where the converters can spill ``spill_bytes`` instead of re-reading
    ``reread_bytes`` of the source: the temporary directory, else the
    output's directory, or ``None`` when neither qualifies. A candidate must
    be on disk (not RAM-backed), have room -- on the output's filesystem,
    for the output still to be written too -- and, on the source's
    filesystem, be cheaper than the re-reads: spilling writes and reads
    back ``spill_bytes``. Free space unknown disqualifies a candidate."""
    output_dir = output_path.parent

    def device(path: Path) -> int | None:
        try:
            return path.stat().st_dev
        except OSError:
            return None

    output_dev, source_dev = device(output_dir), device(source_path)
    for candidate in (Path(tempfile.gettempdir()), output_dir):
        free, dev = _free_bytes_at(candidate), device(candidate)
        if free is None or dev is None or _is_ram_backed(candidate):
            continue
        if dev == source_dev and 2 * spill_bytes >= reread_bytes:
            continue
        if free >= 1.1 * spill_bytes + (output_bytes if dev == output_dev else 0.0):
            return candidate
    return None


def _reserve_open_files(n: int) -> bool:
    """Whether ``n`` more files can be open at once, raising the soft
    ``RLIMIT_NOFILE`` toward the hard limit when it is too low (it is often
    1024 on a cluster node, with a much higher hard limit)."""
    try:
        import resource
    except ImportError:  # Windows: no per-process descriptor limit to raise
        return True
    try:
        in_use = len(_os.listdir("/proc/self/fd"))
    except OSError:
        in_use = _SPARE_OPEN_FILES
    needed = in_use + n + _SPARE_OPEN_FILES
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= needed:
        return True
    if hard != resource.RLIM_INFINITY and hard < needed:
        return False
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
    except (OSError, ValueError):
        return False
    return True


def _transpose_in_bands(
    partial: Path,
    output_path: Path,
    *,
    source_path: Path,
    chunks: "Callable[[], Iterator[tuple[int, sp.spmatrix]]]",
    n_chunks: int,
    bands: list[tuple[int, int]],
    indptr: np.ndarray,
    value_dtype: np.dtype,
    minor_dtype: np.dtype,
    fn_name: str,
    band_kind: str,
    verbose: int | bool,
    group: str = "X",
    label: str | None = None,
) -> None:
    """Fill the pre-sized ``{group}/data`` and ``{group}/indices`` of
    ``partial`` with the transpose of the compressed chunks ``chunks()``
    yields, ``(first major index, chunk)`` in source order, whose indices are
    the output's keys (columns for CSC, rows for CSR), or :class:`_KeyedRows`
    whose rows are copied whole: one band of keys at a time. ``chunks()``
    gives a fresh pass over ``source_path`` each call.

    With one band the source is read once. With several, each band reads
    the source again -- except where page cache counts against a memory
    limit (:func:`~crispyx._core.budget._page_cache_is_charged`, e.g. a Slurm
    job). There a re-read cannot come from cache, since the source's pages
    are evicted, so the source is read once where :func:`_spill_dir` finds
    somewhere worth spilling to: the first band is built in memory while the
    others' non-zeros are appended to one spill file per band, each then
    read back to build its band. Elsewhere a re-read is served from cache
    and spilling would only add disk traffic. All paths give the same bytes.
    """
    minor_dtype = np.dtype(minor_dtype)
    n_keys = indptr.shape[0] - 1
    key_dtype = np.dtype(np.int32 if n_keys <= np.iinfo(np.int32).max else np.int64)
    # One record per spilled non-zero, widest field first so every field is
    # aligned (align=True pads the record to a multiple of the widest).
    fields = sorted([("key", key_dtype), ("minor", minor_dtype), ("value", value_dtype)],
                    key=lambda field: -field[1].itemsize)
    record_dtype = np.dtype(fields, align=True)
    total_nnz = int(indptr[-1])
    output_bytes = total_nnz * (value_dtype.itemsize + minor_dtype.itemsize)
    n_bands = len(bands)
    spill_bytes = (total_nnz - int(indptr[bands[0][1]])) * record_dtype.itemsize
    spill = n_bands > 1 and _page_cache_is_charged()
    spill_dir = None
    if spill and _reserve_open_files(n_bands - 1):
        reread_bytes = (n_bands - 1) * _matrix_shape_and_nbytes(source_path, group)[1]
        spill_dir = _spill_dir(spill_bytes, output_path, output_bytes, source_path, reread_bytes)
    if n_bands > 1:
        if spill_dir is not None:
            how = f"one pass over the source, spilling {format_bytes(spill_bytes)} to {spill_dir}"
        elif spill:
            how = f"{n_bands} passes over the source (spilling {format_bytes(spill_bytes)} does not pay here)"
        else:
            how = f"{n_bands} passes over the source"
        _messages.vprint(
            verbose, fn_name,
            f"output buffers need {format_bytes(output_bytes)}; converting in "
            f"{n_bands} {band_kind} bands, {how}",
        )

    def band_buffers(lo: int, hi: int):
        base = int(indptr[lo])
        n = int(indptr[hi]) - base
        # offset[k] = next write position within the band for key lo + k;
        # int64 so positions can exceed INT32_MAX when total_nnz > 2^31.
        return base, np.empty(n, dtype=value_dtype), np.empty(n, dtype=minor_dtype), indptr[lo:hi].astype(np.int64) - base

    label = label or f"{fn_name} (pass 2)"
    with h5py.File(partial, "r+") as dest:
        ds_data, ds_minor = dest[f"{group}/data"], dest[f"{group}/indices"]
        evict = _EvictEvery(partial)
        if spill_dir is None:
            with _create_progress_context(n_chunks * n_bands, label, verbose, unit="chunk") as pbar:
                for lo, hi in bands:
                    base, band_vals, band_minor, offset = band_buffers(lo, hi)
                    for major0, chunk in chunks():
                        if isinstance(chunk, _KeyedRows) and chunk.nnz:
                            csr = chunk.csr
                            _copy_rows_band(csr.indptr, csr.indices, csr.data, chunk.keys, lo, hi,
                                            offset, band_vals, band_minor)
                        elif chunk.nnz:
                            _scatter_band(chunk.indptr, chunk.indices, chunk.data, major0, lo, hi,
                                          offset, band_vals, band_minor)
                        pbar.update(1)
                    _write_band(ds_data, ds_minor, base, band_vals, band_minor, evict)
                    del band_vals, band_minor
            return

        band_of = np.repeat(np.arange(n_bands, dtype=np.int32), [hi - lo for lo, hi in bands])
        _sweep_stale_scratch_copies(spill_dir, fn_name=fn_name, verbose=verbose)
        # fn_name may name a matrix ("... (layers/counts)"): no "/" or space in a file name.
        stem = _re.sub(r"[^\w.-]+", "_", fn_name)
        scratch = Path(tempfile.mkdtemp(prefix=f"{_SCRATCH_PREFIX}{stem}_{_os.getpid()}-{_HOST_TAG}_",
                                        dir=spill_dir))
        paths = [scratch / f"band{b}" for b in range(n_bands)]
        spill_evict = _EvictEvery(*paths[1:])
        try:
            with _create_progress_context(n_chunks + n_bands - 1, label, verbose, unit="step") as pbar:
                lo0, hi0 = bands[0]
                base0, band_vals, band_minor, offset0 = band_buffers(lo0, hi0)
                handles = []
                try:
                    for path in paths[1:]:
                        handles.append(open(path, "wb"))
                    for major0, chunk in chunks():
                        if isinstance(chunk, _KeyedRows):
                            chunk, major0 = chunk.keyed_columns(n_keys), 0
                        if chunk.nnz:
                            counts = np.bincount(band_of[chunk.indices], minlength=n_bands)
                            starts = np.zeros(n_bands + 1, dtype=np.int64)
                            np.cumsum(counts, out=starts[1:])
                            records = np.empty(chunk.nnz, dtype=record_dtype)
                            _split_by_band(chunk.indptr, chunk.indices, chunk.data, major0, band_of,
                                           starts[:-1].copy(), records["key"], records["minor"], records["value"])
                            first = records[:starts[1]]
                            _scatter_coo(first["key"], first["minor"], first["value"], lo0,
                                         offset0, band_vals, band_minor)
                            for b in range(1, n_bands):
                                handles[b - 1].write(records[starts[b]:starts[b + 1]])
                            spill_evict(int(chunk.nnz - starts[1]) * record_dtype.itemsize)
                        pbar.update(1)
                finally:
                    for handle in handles:
                        handle.close()
                _write_band(ds_data, ds_minor, base0, band_vals, band_minor, evict)
                del band_vals, band_minor
                for b in range(1, n_bands):
                    lo, hi = bands[b]
                    base, band_vals, band_minor, offset = band_buffers(lo, hi)
                    remaining = band_vals.shape[0]
                    with open(paths[b], "rb") as handle:
                        while remaining:
                            n = min(remaining, _SPILL_READ_ITEMS)
                            records = np.fromfile(handle, dtype=record_dtype, count=n)
                            _scatter_coo(records["key"], records["minor"], records["value"], lo,
                                         offset, band_vals, band_minor)
                            spill_evict(n * record_dtype.itemsize)
                            remaining -= n
                    paths[b].unlink()
                    _write_band(ds_data, ds_minor, base, band_vals, band_minor, evict)
                    del band_vals, band_minor
                    pbar.update(1)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


_CARRIED_SLOTS = ("obsm", "varm", "obsp", "varp", "uns", "raw")


def _convert_layout(
    source_path: Path,
    output_path: Path,
    target: str,
    *,
    keys: Sequence[str],
    carry: bool,
    chunk_size: int | None,
    memory_limit_gb: float | None,
    verbose: int | bool,
    fn_name: str,
) -> tuple[int, int]:
    """Write the h5ad at ``source_path`` to ``output_path`` with the
    matrices ``keys`` (``"X"``, ``"layers/<name>"``) stored as ``target``
    (``"csr"`` or ``"csc"``), one after another, each within
    ``memory_limit_gb``: a matrix already stored so is copied, any other
    counted in one pass and written in a second, a band of its output at a
    time (:func:`_transpose_in_bands`). With ``carry``, ``obsm``/``varm``/
    ``obsp``/``varp``/``uns``/``raw`` are copied as HDF5 objects, values
    untouched; without, the output holds ``obs``, ``var`` and ``keys``
    alone. Returns ``(n_obs, n_vars)``."""
    _finish_interrupted_swaps(source_path)
    with h5py.File(source_path, "r") as src:
        obs, var = (read_elem(src[_table_name(src, slot)]) for slot in ("obs", "var"))
        formats = {key: _element_format(src[key]) for key in keys}
    obs.index, var.index = obs.index.astype(str), var.index.astype(str)
    n_obs, n_vars = len(obs), len(var)
    with _replace_on_success(output_path) as partial:
        ad.AnnData(obs=obs, var=var).write(partial)
        evict = _EvictEvery(partial, source_path)
        for key in keys:
            if formats[key] == target:
                with h5py.File(source_path, "r") as src, h5py.File(partial, "r+") as dest:
                    if key in dest:
                        del dest[key]
                    _copy_h5_object(src[key], dest, key, evict)
            else:
                _convert_matrix(
                    source_path, partial, output_path, key, formats[key], target, n_obs=n_obs, n_vars=n_vars,
                    chunk_size=chunk_size, memory_limit_gb=memory_limit_gb, verbose=verbose, fn_name=fn_name,
                )
        if carry:
            with h5py.File(source_path, "r") as src, h5py.File(partial, "r+") as dest:
                for slot in _CARRIED_SLOTS:
                    if slot in dest:
                        del dest[slot]
                    if slot in src:
                        _copy_h5_object(src[slot], dest, slot, evict)
                if _PROVENANCE_KEY in dest.get("uns", {}):  # the source's stamp is not this file's
                    del dest["uns"][_PROVENANCE_KEY]
    return n_obs, n_vars


def _convert_matrix(
    source_path: Path,
    partial: Path,
    output_path: Path,
    key: str,
    fmt: str,
    target: str,
    *,
    n_obs: int,
    n_vars: int,
    chunk_size: int | None,
    memory_limit_gb: float | None,
    verbose: int | bool,
    fn_name: str,
) -> None:
    """Write the matrix ``key`` of ``source_path``, stored as ``fmt``, into
    ``partial`` at ``key`` as ``target``: its non-zeros counted per output
    row (CSR) or column (CSC) in one pass, then written in a second. A CSC
    source is read by columns, anything else by rows; rows read into CSR
    are copied in place, any other pass scattered a band at a time."""
    label = fn_name if key == "X" else f"{fn_name} ({key})"
    by_rows = target == "csr"
    read_axis = 1 if fmt == "csc" else 0
    if chunk_size is None:  # rows of n_vars values, or columns of n_obs
        n_read, n_across = (n_obs, n_vars) if read_axis == 0 else (n_vars, n_obs)
        chunk_size = calculate_optimal_chunk_size(
            n_read, n_across, available_memory_gb=_resolve_memory_limit_bytes(memory_limit_gb, fn_name) / 1e9,
        )
        _messages.vprint(verbose, label, f"chunk_size={chunk_size} {'rows' if read_axis == 0 else 'columns'} (auto)")
    n_major, n_minor = (n_obs, n_vars) if by_rows else (n_vars, n_obs)
    n_chunks = -(-(n_obs if read_axis == 0 else n_vars) // chunk_size)
    major_nnz = np.zeros(n_major, dtype=np.int64)
    total_nnz = 0
    with _open_matrix(source_path, key) as matrix, _create_progress_context(
        n_chunks, f"{label} (pass 1)", verbose, unit="chunk"
    ) as pbar:
        # A storage-format change must not change the values: keep the dtype
        # (float16 as float32, which holds it exactly: scipy.sparse has no float16).
        value_dtype = np.dtype(np.float32 if matrix.dtype == np.float16 else matrix.dtype)
        for slc, block in iter_matrix_chunks(None, matrix=matrix, axis=read_axis, chunk_size=chunk_size,
                                             convert_to_dense=False):
            block = _ensure_csr(block) if read_axis == 0 else sp.csc_matrix(block)
            if by_rows and read_axis == 0:
                major_nnz[slc] += np.diff(block.indptr)
            else:
                major_nnz += np.bincount(block.indices, minlength=n_major)
            total_nnz += block.nnz
            pbar.update(1)
    indptr = np.zeros(n_major + 1, dtype=np.int32 if total_nnz <= np.iinfo(np.int32).max else np.int64)
    np.cumsum(major_nnz, out=indptr[1:])
    minor_dtype = np.dtype(np.int32 if n_minor <= np.iinfo(np.int32).max else np.int64)
    with h5py.File(partial, "r+") as dest:
        _presized_sparse(
            dest, key, encoding=f"{target}_matrix", shape=(n_obs, n_vars), indptr=indptr, total_nnz=total_nnz,
            value_dtype=value_dtype, index_dtype=minor_dtype,
        )
    if total_nnz == 0:
        return
    if by_rows and read_axis == 0:
        # Rows read into CSR are already in the output's order: written
        # straight into place, with no band buffer.
        with _open_matrix(source_path, key) as matrix, h5py.File(partial, "r+") as dest, _create_progress_context(
            n_chunks, f"{label} (pass 2)", verbose, unit="chunk"
        ) as pbar:
            ds_data, ds_indices = dest[f"{key}/data"], dest[f"{key}/indices"]
            evict = _EvictEvery(partial)
            for slc, block in iter_matrix_chunks(None, matrix=matrix, axis=0, chunk_size=chunk_size,
                                                 convert_to_dense=False):
                csr = _ensure_csr(block)
                if csr.nnz:
                    start = int(indptr[slc.start])
                    ds_data[start:start + csr.nnz] = csr.data.astype(value_dtype, copy=False)
                    ds_indices[start:start + csr.nnz] = csr.indices.astype(minor_dtype, copy=False)
                    evict(csr.nnz * (value_dtype.itemsize + minor_dtype.itemsize))
                pbar.update(1)
        return
    bands = _contiguous_bands(
        major_nnz, per_item_bytes=value_dtype.itemsize + minor_dtype.itemsize,
        budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, fn_name),
    )
    _transpose_in_bands(
        partial, output_path,
        source_path=source_path, chunks=lambda: _source_chunks(source_path, read_axis, chunk_size, key),
        n_chunks=n_chunks, bands=bands, indptr=indptr, value_dtype=value_dtype, minor_dtype=minor_dtype,
        fn_name=fn_name, band_kind="row" if by_rows else "column", verbose=verbose, group=key,
        label=f"{label} (pass 2)",
    )


def _convert_file(
    data: str | Path | "AnnData" | ad.AnnData,
    target: str,
    *,
    output_path: str | Path | None,
    chunk_size: int | None,
    memory_limit_gb: float | None,
    output_dir: str | Path | None,
    data_name: str | None,
    verbose: int | bool,
) -> "AnnData":
    """:func:`convert_to_csr` and :func:`convert_to_csc`: ``X`` and every
    layer stored as ``target``, the other slots copied."""
    name = f"pp.convert_to_{target}"
    source_path = resolve_data_path(data, require_exists=True)
    _finish_interrupted_swaps(source_path)
    with h5py.File(source_path, "r") as src:
        keys = (["X"] if "X" in src else []) + [f"layers/{key}" for key in src.get("layers", {})]
        if all(_element_format(src[key]) == target for key in keys):
            _messages.vprint(verbose, name, f"Already {target.upper()}, returning source unchanged")
            return AnnData(source_path)
    if output_path is None:
        output_path = resolve_output_path(source_path, suffix=target, output_dir=output_dir, data_name=data_name)
    output_path = Path(output_path)
    _refuse_overwriting_input([source_path], output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    warn_if_disk_space_low(_converted_file_bytes(source_path), output_path, context=name)
    _messages.vprint(verbose, name, f"{source_path} → {output_path}")
    n_obs, n_vars = _convert_layout(
        source_path, output_path, target, keys=keys, carry=True, chunk_size=chunk_size,
        memory_limit_gb=memory_limit_gb, verbose=verbose, fn_name=name,
    )
    n_layers = len(keys) - ("X" in keys)
    stored = " and ".join((["X"] if "X" in keys else []) + ([f"{n_layers} layer{'s' if n_layers > 1 else ''}"] if n_layers else []))
    _messages.print_done(verbose, name, f"{n_obs} cells × {n_vars} genes, {stored} as {target.upper()}")
    return AnnData(output_path)


def convert_to_csc(
    data: str | Path | "AnnData" | ad.AnnData,
    *,
    output_path: str | Path | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    output_dir: str | Path | None = None,
    data_name: str | None = None,
    verbose: int | bool = True,
) -> "AnnData":
    """Convert a backed h5ad file's matrix from CSR (or dense) to CSC format.

    CSC format allows O(nnz_in_chunk) column-slicing instead of O(total_nnz)
    that CSR requires.  This is required for efficient Wilcoxon rank-sum testing,
    which iterates over gene chunks with ``axis=1`` access patterns.

    The conversion streams the source by rows: one counting pass, then the
    non-zeros are scattered into CSC output buffers one *column band* at a
    time and each finished band is written into the pre-sized output file.
    A band is as many contiguous columns as fit half of ``memory_limit_gb``,
    so peak memory is bounded by that budget (plus one row-chunk working
    buffer) regardless of the matrix size. When the whole output fits -- the
    common case -- there is a single band and hence a single second pass; a
    matrix ``K`` times larger than the budget costs ``K`` passes over the
    source instead of running out of memory.

    Every layer is converted the same way, one after another, each within
    ``memory_limit_gb``; ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns`` and
    ``.raw`` are copied unchanged. The output is the same file in the other
    layout.

    Peak *disk* usage is not similarly bounded: the source and destination
    files coexist until the caller deletes the source, so this temporarily
    requires roughly 2x the matrices' uncompressed data in free disk space
    (e.g. ~54 GB for a 27 GB screen), a standardized file's linked matrices
    included.  A warning is emitted automatically if the output filesystem
    looks too tight for that.

    If ``X`` and every layer are already CSC, no file is written; the function
    returns a backed AnnData pointing to the original file.

    Parameters
    ----------
    data
        Path to source h5ad file (CSR or dense), or a backed AnnData.
    output_path
        Explicit path for the output file.  If ``None``, a path is derived from
        ``output_dir``/``data_name`` with ``"_csc"`` appended to the stem.
    chunk_size
        Number of rows (cells) to read at a time during both passes.  Default 4096.
    memory_limit_gb
        Memory budget in GB; the output buffers use at most half of it, and
        the matrix is converted in several column bands when it does not fit.
        When ``None`` (default), detected via ``psutil``. On HPC nodes, pass
        the SLURM ``--mem`` value.
    output_dir
        Directory for the output file.  Defaults to the source file's directory.
    data_name
        Custom name used when building the output filename.
    verbose
        Print progress messages.

    Returns
    -------
    AnnData
        Backed (read-only) AnnData pointing to the written CSC h5ad file,
        or to the source file if all of it was already CSC.

    Examples
    --------
    >>> adata_csc = cx.pp.convert_to_csc(preprocessed_path, output_dir=OUTPUT_DIR)
    """
    return _convert_file(
        data, "csc", output_path=output_path, chunk_size=chunk_size, memory_limit_gb=memory_limit_gb,
        output_dir=output_dir, data_name=data_name, verbose=verbose,
    )


_TEXT_BLOCK_LINES = 65536  # lines held before a block is written: each also holds small Python objects


def _text_stream(raw):
    """A text stream over the binary file ``raw``, decompressed by its name's
    suffix (``.gz``, ``.bz2``); ``raw.tell()`` keeps counting the bytes read
    from the file itself."""
    import io
    suffix = Path(raw.name).suffix
    if suffix == ".gz":
        import gzip
        return io.TextIOWrapper(gzip.GzipFile(fileobj=raw))
    if suffix == ".bz2":
        import bz2
        return io.TextIOWrapper(bz2.BZ2File(raw))
    return io.TextIOWrapper(raw)


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _append_sparse_block(h5: h5py.File, block: sp.spmatrix, key: str = "X") -> None:
    """Append ``block`` to the compressed-sparse matrix at ``key`` of the open
    h5ad ``h5`` along its compressed axis, creating it from the first block."""
    if key in h5:
        sparse_dataset(h5[key]).append(block)
    else:
        # int64 indptr: room for over 2**31 non-zeros. Set on a shallow copy, which leaves the
        # caller's matrix untouched; the constructor would narrow it back to int32.
        block = type(block)((block.data, block.indices, block.indptr), shape=block.shape, copy=False)
        block.indptr = block.indptr.astype(np.int64)
        parent, _, name = key.rpartition("/")  # anndata takes no "/" in a key
        write_elem(h5[parent] if parent else h5, name, block)


def _obs_column_kind(column: pd.Series) -> str:
    """What an ``obs`` column holds, as far as stacking blocks of it goes:
    numbers of any width stack, as do categoricals of any categories of
    one kind; a column of numbers in one block and strings in another
    does not."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return f"categorical of {_obs_column_kind(pd.Series(dtype.categories))}"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    kind = pd.api.types.infer_dtype(column, skipna=True)
    return "string" if kind in ("string", "empty") else kind


class H5adWriter:
    """An h5ad file written a block of cells at a time, never held whole.

    For cells that arrive in batches -- a model generating them, a
    simulation, a conversion from another format -- where building the
    whole matrix in memory before :meth:`anndata.AnnData.write_h5ad` would
    not fit::

        with cx.H5adWriter("generated.h5ad", var=var) as writer:
            for x_block, obs_block, counts_block in batches:
                writer.append(x_block, obs=obs_block, layers={"counts": counts_block})

    Each block (dense or sparse, cells x ``var``) is stored as CSR with its
    zeros dropped, cast to ``dtype``, and appended to ``X`` on disk; the
    layers and ``obs`` columns of the first block are the file's, and every
    later block must have the same ones (layers in any order). ``var`` and
    ``uns`` are written when the writer opens; ``obs`` is kept in memory
    (one row per cell) and written when it closes, each categorical
    column with the categories of every block in order of appearance. The file
    appears at ``path`` only then: an exception inside the ``with`` block,
    or a writer never closed, leaves nothing there. Memory: one block and
    its CSR copy, plus ``obs``. A writer closed with no block appended
    writes a file of no cells.

    Parameters
    ----------
    path
        The h5ad file to write; an existing file is replaced on close.
    var
        The genes (features): every block has one column per row of it.
    dtype
        The values' type in ``X`` and every layer.
    uns
        Written to ``uns`` as the writer opens.
    verbose
        Print the cells and genes written on close.

    Methods
    -------
    append(X, *, obs=None, layers=None)
        Add a block of cells. ``obs`` has one row per cell (its index the
        cell names, which must not repeat over the file); without it the
        cells are numbered on from the last block.
    close()
        Write ``obs`` and put the file in place;
        returns it as a backed :class:`AnnData`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        var: pd.DataFrame,
        dtype: str | np.dtype = "float32",
        uns: dict | None = None,
        verbose: int | bool = True,
    ) -> None:
        self.path = Path(path)
        self.var = var.copy()
        self.var.index = self.var.index.astype(str)
        self.dtype = np.dtype(dtype)
        if self.dtype == np.float16:
            raise ValueError("H5adWriter: dtype float16 is not supported (scipy.sparse has none); use float32")
        self.uns = dict(uns or {})
        self.verbose = verbose
        self._obs: list[pd.DataFrame] = []
        self._names: set[str] = set()
        self._layers: tuple[str, ...] | None = None
        self._n_obs = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._replace = _replace_on_success(self.path)
        self._partial = self._replace.__enter__()
        self._h5: h5py.File | None = h5py.File(self._partial, "w")
        self._h5.attrs["encoding-type"], self._h5.attrs["encoding-version"] = "anndata", "0.1.0"
        self._evict = _EvictEvery(self._partial)
        try:  # given now, so a value h5ad cannot hold fails before any block is written
            holder = ad.AnnData(var=self.var)
            holder.strings_to_categoricals()  # text with missing values, as AnnData.write stores it
            write_elem(self._h5, "var", holder.var)
            write_elem(self._h5, "uns", self.uns)
        except BaseException as error:
            self._abort(type(error), error, error.__traceback__)
            raise

    def __enter__(self) -> "H5adWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._h5 is None:  # closed inside the block: the file is in place
            return
        if exc_type is None:
            self.close()
        else:
            self._abort(exc_type, exc, tb)

    def __del__(self) -> None:  # a writer dropped unclosed leaves no partial file
        if getattr(self, "_h5", None) is not None:
            try:
                self._abort(RuntimeError, RuntimeError("H5adWriter dropped without close()"), None)
            except Exception:
                pass

    def _abort(self, exc_type, exc, tb) -> None:
        """Close the partial file and remove it."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        self._replace.__exit__(exc_type, exc, tb)

    def _block(self, matrix, what: str) -> sp.csr_matrix:
        """``matrix`` as a canonical CSR block of ``dtype`` without stored zeros."""
        if not sp.issparse(matrix):
            matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.var):
            raise ValueError(
                f"H5adWriter: {what} has shape {matrix.shape}; every block has {len(self.var)} columns, one per var row"
            )
        block = _ensure_csr(matrix, dtype=self.dtype)
        if block is matrix and (not block.has_canonical_format or not block.data.all()):
            block = block.copy()  # not the caller's matrix
        if not block.has_canonical_format:
            block.sum_duplicates()
        block.eliminate_zeros()
        return block

    def append(self, X, *, obs: pd.DataFrame | None = None, layers: dict | None = None) -> None:
        """Add a block of cells (see the class)."""
        if self._h5 is None:
            raise ValueError("H5adWriter: append after close")
        block = self._block(X, "X")
        n = block.shape[0]
        layers = dict(layers or {})
        if any("/" in str(key) for key in layers):
            raise ValueError(f"H5adWriter: layer names cannot hold '/' (an HDF5 path separator): {list(layers)}")
        if self._layers is not None and set(layers) != set(self._layers):
            raise ValueError(f"H5adWriter: a block with layers {list(layers)}; the file's are {list(self._layers)}")
        layer_blocks = {key: self._block(value, f"layers[{key!r}]") for key, value in layers.items()}
        for key, value in layer_blocks.items():
            if value.shape[0] != n:
                raise ValueError(f"H5adWriter: layers[{key!r}] has {value.shape[0]} rows for {n} cells in X")
        if obs is None:
            obs = pd.DataFrame(index=pd.Index([str(i) for i in range(self._n_obs, self._n_obs + n)]))
        elif len(obs) != n:
            raise ValueError(f"H5adWriter: obs has {len(obs)} rows for {n} cells in X")
        obs = obs.copy()
        obs.index = obs.index.astype(str)
        if self._obs:  # stacked on close: checked now, before more blocks are written
            first = self._obs[0]
            if list(obs.columns) != list(first.columns):
                raise ValueError(f"H5adWriter: a block with obs columns {list(obs.columns)}; the file's are "
                                 f"{list(first.columns)}")
            for col in obs.columns:
                kind, expected = _obs_column_kind(obs[col]), _obs_column_kind(first[col])
                if n and kind != expected:
                    raise ValueError(f"H5adWriter: obs[{col!r}] holds {kind} in this block, {expected} in the first")
        names = set(obs.index)
        repeated = (len(names) < n) or not self._names.isdisjoint(names)
        if repeated:
            raise ValueError("H5adWriter: cell names repeat; give each cell its own obs index")
        if n == 0:
            return
        _append_sparse_block(self._h5, block)
        if layer_blocks and "layers" not in self._h5:
            group = self._h5.create_group("layers")
            group.attrs["encoding-type"], group.attrs["encoding-version"] = "dict", "0.1.0"
        for key, value in layer_blocks.items():
            _append_sparse_block(self._h5, value, f"layers/{key}")
        self._evict(sum(b.nnz for b in (block, *layer_blocks.values())) * (self.dtype.itemsize + 4))
        if self._layers is None:  # set by the first block stored, as the obs columns
            self._layers = tuple(layers)
        self._names |= names
        self._obs.append(obs)
        self._n_obs += n

    def close(self) -> "AnnData":
        """Write ``obs`` and put the file at ``path``."""
        if self._h5 is None:
            raise ValueError("H5adWriter: already closed")
        try:
            if "X" not in self._h5:
                write_elem(self._h5, "X", sp.csr_matrix((0, len(self.var)), dtype=self.dtype))
            obs = pd.concat(self._obs) if self._obs else pd.DataFrame(index=pd.Index([], dtype=str))
            for col in obs.columns:  # categories of every block in order of appearance, not object
                first = self._obs[0][col].dtype
                if isinstance(first, pd.CategoricalDtype):
                    categories = first.categories
                    for block in self._obs[1:]:
                        new = block[col].cat.categories
                        categories = categories.append(new[~new.isin(categories)])
                    obs[col] = pd.Categorical(obs[col], categories=categories, ordered=first.ordered)
            # Text columns with missing values become categoricals, as
            # AnnData.write stores them; h5ad has no other encoding for them.
            holder = ad.AnnData(obs=obs)
            holder.strings_to_categoricals()
            write_elem(self._h5, "obs", holder.obs)
            self._h5.close()
            self._h5 = None
        except BaseException as error:
            self._abort(type(error), error, error.__traceback__)
            raise
        self._replace.__exit__(None, None, None)
        _messages.print_done(
            self.verbose, "H5adWriter", f"{self._n_obs:,} cells × {len(self.var):,} genes written to {self.path}",
        )
        return AnnData(self.path)


def read_text(
    filename: str | Path,
    *,
    output_path: str | Path,
    delimiter: str | None = None,
    first_column_names: bool | None = None,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a text table of counts into an h5ad file, never holding it in memory.

    :func:`anndata.io.read_text` (Scanpy's ``sc.read_text``) with its
    names, defaults, header rules and parsing, for tables too large for
    memory: the table is read one line at a time and written to
    ``output_path`` as a CSR matrix in blocks sized to ``memory_limit_gb``.
    As in anndata, lines starting with ``#`` are comments; the first line
    holds the column names when its last field is not a number, else the
    last comment line does, else the columns are numbered; each line's
    first field is its row name when ``first_column_names`` is True, or,
    with None, when the first data line starts with something that is not
    a number; a first line one field shorter than the second is integer
    column names over integer row names; a header one field longer than
    the data drops its first name (the corner label); quotes around names
    are removed. Every data line must have as many values as the first,
    and every value must parse as ``dtype``.

    The file's rows are cells unless ``transpose`` is True, which takes them
    as genes, the layout of many published count tables (``.T`` after
    ``sc.read_text``). The genes are then written as columns of a scratch
    CSC file beside the output and turned into CSR as :func:`convert_to_csr`
    does, which needs about twice the matrix's size on disk while it runs.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused, so a pipeline converts its
    table once (``force=True`` converts again).

    Parameters
    ----------
    filename
        The text file; ``.gz`` and ``.bz2`` are decompressed as read.
    output_path
        The h5ad file to write.
    delimiter
        The field separator; None splits at any run of whitespace.
    first_column_names
        Whether each line starts with its row name; None decides from the
        first data line.
    dtype
        The stored values' type.
    transpose
        Rows of the file are genes and columns cells.
    memory_limit_gb
        Bounds the block of non-zeros held before it is written, and with
        ``transpose`` the memory of the conversion to CSR (``None``: the
        memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    return _read_table(
        "read_text", filename, output_path=output_path, delimiter=delimiter, first_column_names=first_column_names,
        dtype=dtype, transpose=transpose, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def read_csv(
    filename: str | Path,
    *,
    output_path: str | Path,
    delimiter: str | None = ",",
    first_column_names: bool | None = None,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """:func:`read_text` with the delimiter ``","``, as :func:`anndata.io.read_csv`
    is to :func:`anndata.io.read_text`."""
    return _read_table(
        "read_csv", filename, output_path=output_path, delimiter=delimiter, first_column_names=first_column_names,
        dtype=dtype, transpose=transpose, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def _read_table(
    name: str, filename, *, output_path, delimiter, first_column_names, dtype, transpose, memory_limit_gb, verbose,
    force,
) -> "AnnData":
    """:func:`read_text` and :func:`read_csv`, reporting as ``name``."""
    path = Path(filename)
    output_path = Path(output_path)
    _refuse_overwriting_input([path], output_path)
    fingerprint = run_fingerprint(path, params={
        "delimiter": delimiter, "first_column_names": first_column_names, "dtype": str(np.dtype(dtype)),
        "transpose": bool(transpose),
    })
    if not force and reusable(output_path, "text", fingerprint, verbose):
        return AnnData(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    # A block of non-zeros is held about three times over while it is written
    # (the lines' arrays, their concatenation, the sparse block): a tenth of
    # the budget for it.
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    block_nnz = int(np.clip(budget * 0.1 / (3 * (dtype.itemsize + 4)), 1e5, 1 << 26))
    scratch = None
    if transpose:
        _sweep_stale_scratch_copies(output_path.parent, fn_name=name, verbose=verbose)
        scratch = Path(tempfile.mkdtemp(prefix=f"{_SCRATCH_PREFIX}{name}_{_os.getpid()}-{_HOST_TAG}_",
                                        dir=output_path.parent))

    with _replace_on_success(output_path) as partial:
        work = scratch / "genes_as_columns.h5ad" if transpose else partial
        try:
            with open(path, "rb") as raw, _text_stream(raw) as handle, h5py.File(work, "w") as h5, \
                    _create_progress_context(max(1, path.stat().st_size >> 20), name, verbose, unit="MB") as pbar:
                h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
                evict = _EvictEvery(work, path)
                comments: list[str] = []
                col_names: list[str] | None = None
                row_names: list[str] = []
                auto_names = first_column_names is None
                n_values = first_row = None  # set together, by the first data line
                indptr, indices, values = [0], [], []
                n_lines, read_mb = 0, 0

                def flush():
                    block = sp.csr_matrix(
                        (np.concatenate(values), np.concatenate(indices), np.asarray(indptr, dtype=np.int64)),
                        shape=(len(indptr) - 1, n_values),
                    )
                    block = block.T.tocsc() if transpose else block  # genes as columns
                    _append_sparse_block(h5, block)
                    evict(block.nnz * (dtype.itemsize + 4))
                    indptr[:] = [0]
                    indices.clear()
                    values.clear()

                def add(row: np.ndarray):
                    nonzero = np.flatnonzero(row)
                    indices.append(nonzero.astype(np.int32))
                    values.append(row[nonzero])
                    indptr.append(indptr[-1] + nonzero.size)

                for number, line in enumerate(handle, start=1):
                    line = line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    if n_lines == 0 and col_names is None and line.startswith("#"):
                        comment = line.lstrip("# ")
                        if comment:
                            comments.append(comment)
                        continue
                    fields = line.split(delimiter)
                    if n_lines == 0 and col_names is None:
                        if delimiter is not None and len(fields) == 1:
                            raise ValueError(f"{name}: did not find delimiter {delimiter!r} in the first line of {path}")
                        if not _is_float(fields[-1]):
                            col_names = fields
                            continue
                    if first_column_names is None:
                        first_column_names = not _is_float(fields[0])
                    if (n_lines == 1 and auto_names and not first_column_names and not row_names
                            and col_names is None and len(fields) == n_values + 1):
                        # anndata: integer column names over integer row names
                        col_names = [str(int(float(v))) for v in first_row]
                        indptr[:] = [0]
                        indices.clear()
                        values.clear()
                        n_lines, n_values, first_column_names = 0, None, True
                    if first_column_names:
                        row_names.append(fields[0].strip('"'))
                        fields = fields[1:]
                    try:
                        row = np.array(fields, dtype=dtype)
                    except ValueError as error:
                        raise ValueError(f"{name}: line {number} of {path}: {error}") from None
                    if row.size == 0:
                        raise ValueError(f"{name}: line {number} of {path} has no values")
                    if n_values is None:
                        n_values, first_row = row.size, row
                    elif row.size != n_values:
                        raise ValueError(f"{name}: line {number} of {path} has {row.size} values; the first had {n_values}")
                    add(row)
                    n_lines += 1
                    if n_lines > 1 and (indptr[-1] >= block_nnz or len(indptr) > _TEXT_BLOCK_LINES):
                        flush()
                    done_mb = raw.tell() >> 20
                    if done_mb > read_mb:
                        pbar.update(done_mb - read_mb)
                        evict((done_mb - read_mb) << 20)
                        read_mb = done_mb
                pbar.update(max(1, path.stat().st_size >> 20) - read_mb)  # a file under 1 MiB
                if n_values is None:
                    raise ValueError(f"{name}: {path} has no data lines")
                if len(indptr) > 1 or "X" not in h5:
                    flush()

                if col_names is None:
                    col_names = comments[-1].split() if comments else [str(i) for i in range(n_values)]
                if len(col_names) == n_values + 1:
                    col_names = col_names[1:]
                if len(col_names) != n_values:
                    raise ValueError(f"{name}: {len(col_names)} column names for {n_values} values per line in {path}")
                col_index = pd.Index([c.strip('"') for c in col_names], dtype=str)
                row_index = pd.Index(row_names if row_names else [str(i) for i in range(n_lines)], dtype=str)
                cells, genes = (col_index, row_index) if transpose else (row_index, col_index)
                write_elem(h5, "obs", pd.DataFrame(index=cells))
                write_elem(h5, "var", pd.DataFrame(index=genes))
                write_elem(h5, "uns", {})
            if transpose:
                warn_if_disk_space_low(_x_copy_bytes(work), partial, context=name)
                _convert_layout(
                    work, partial, "csr", keys=("X",), carry=True, chunk_size=None,
                    memory_limit_gb=memory_limit_gb, verbose=False, fn_name=name,
                )
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
        write_stamp(partial, stamp("text", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {len(cells):,} cells x {len(genes):,} genes")
    return AnnData(output_path)


#: Entries parsed per block at most.
_MTX_BLOCK_ENTRIES = 1 << 24

#: Bytes a block holds per entry: pandas' parsed columns and parser buffers
#: (about 90, measured), their zero-based copies and the spill records.
_MTX_ENTRY_BYTES = 160


def _mtx_header(handle, name: str, path: Path) -> tuple[int, int, int, str]:
    """``(rows, columns, entries, field)`` of the MatrixMarket coordinate
    file open as the text stream ``handle``, which is left at the first
    entry; ``field`` is ``"integer"`` or ``"real"``."""
    banner = handle.readline().lower().split()
    if banner[:3] != ["%%matrixmarket", "matrix", "coordinate"] or len(banner) != 5:
        raise ValueError(
            f"{name}: {path} does not start with a '%%MatrixMarket matrix coordinate' header"
        )
    if banner[3] not in ("integer", "real") or banner[4] != "general":
        raise ValueError(
            f"{name}: {path} is a '{banner[3]} {banner[4]}' matrix; only 'integer' or 'real' "
            "'general' ones are streamed (scipy.io.mmread reads the others, in memory)"
        )
    for line in handle:
        if line.startswith("%") or not line.strip():
            continue
        try:
            n_rows, n_cols, n_entries = (int(field) for field in line.split())
            if min(n_rows, n_cols, n_entries) < 0:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"{name}: {path}: expected 'rows columns entries' after the header, found {line.strip()!r}"
            ) from None
        return n_rows, n_cols, n_entries, banner[3]
    raise ValueError(f"{name}: {path} has no 'rows columns entries' line")


def _mtx_blocks(handle, name: str, path: Path, dtype: np.dtype, block_entries: int, exact: bool):
    """``(rows, columns, values)`` of the entries left in ``handle``, a block
    at a time: one-based int64 indices as written, values as ``dtype``.
    Raises on a line that is not three numbers and on a value ``dtype``
    cannot hold. ``exact`` parses decimal values with correct rounding, as
    ``scipy.io.mmread`` does; pandas' default converter is a third faster and
    can be one unit in the last place off, which integers never are."""
    # pandas casts to a narrower integer by wrapping around, so integers are
    # parsed as int64 and checked. A fourth name with index_col=False keeps a
    # line's fields in place: without them, pandas takes the first field of a
    # four-field line for an index and reads the other three. Only an absent
    # field is missing: pandas' words for a missing value (NA, null, ...)
    # would hide a fourth field that is one of them.
    integer = dtype.kind in "iu"
    names = ["row", "col", "value", "extra"]
    reader = pd.read_csv(
        handle, sep=r"\s+", header=None, names=names, index_col=False,
        dtype={"row": np.int64, "col": np.int64, "value": np.int64 if integer else dtype}, chunksize=block_entries,
        float_precision="round_trip" if exact else None, keep_default_na=False, na_values={name: [""] for name in names},
    )
    while True:
        try:
            frame = next(reader)
        except StopIteration:
            return
        except (ValueError, OverflowError) as error:  # a field that is not a number, or too many fields
            raise ValueError(f"{name}: {path}: {error}") from None
        if not len(frame):  # no entries at all: pandas yields one empty block
            continue
        if frame["extra"].notna().any():
            raise ValueError(f"{name}: {path} has a line with more than three fields")
        values = frame["value"].to_numpy()
        if integer:
            limits = np.iinfo(dtype)
            if values.min() < limits.min or values.max() > limits.max:
                raise ValueError(f"{name}: {path} has a value that does not fit dtype {dtype}")
            values = values.astype(dtype)
        elif np.isnan(values).any():
            raise ValueError(f"{name}: {path} has an entry without a value")
        elif np.isinf(values).any():
            raise ValueError(f"{name}: {path} has a value that does not fit dtype {dtype}")
        yield frame["row"].to_numpy(), frame["col"].to_numpy(), values
        del frame, values  # or the block stays while the next is parsed


def _spilled_records(path: Path, record_dtype: np.dtype, count: int) -> Iterator[np.ndarray]:
    """The records of a spill file, ``count`` at a time."""
    with open(path, "rb") as handle:
        while True:
            records = np.fromfile(handle, dtype=record_dtype, count=count)
            if not records.size:
                return
            yield records


def _append_mtx_band(
    h5: h5py.File, path: Path, record_dtype: np.dtype, lo: int, hi: int, n_genes: int, max_items: int,
    evict: _EvictEvery, source: str,
) -> None:
    """Append the cells ``[lo, hi)``, whose ``(cell, gene, value)`` records
    were spilled to ``path``, to the CSR ``X`` of ``h5``: columns sorted,
    duplicate entries summed. One block when the records fit ``max_items``;
    else the cells are split by their counts into parts that do, and the
    file is read once per part, in pieces no larger than a part. Each array
    is dropped as soon as the next step has what it needs, so a block is
    never held beside the next one's records. ``source`` names the matrix
    file in the error raised when summed duplicates do not fit the dtype."""
    spans = [(lo, hi)]
    piece = min(_SPILL_READ_ITEMS, max_items)
    if path.stat().st_size // record_dtype.itemsize > max_items:
        counts = np.zeros(hi - lo, dtype=np.int64)
        for records in _spilled_records(path, record_dtype, piece):
            counts += np.bincount(records["cell"] - lo, minlength=hi - lo)
        spans = [(lo + a, lo + b) for a, b in _contiguous_bands(counts, per_item_bytes=1, budget_bytes=max_items)]
    for a, b in spans:
        if len(spans) == 1:
            records = np.fromfile(path, dtype=record_dtype)
        else:
            records = np.concatenate([
                part[(part["cell"] >= a) & (part["cell"] < b)] for part in _spilled_records(path, record_dtype, piece)
            ])
        # Contiguous copies of the fields, so the records can be freed before
        # scipy builds the block from them.
        cells, genes, values = records["cell"] - a, records["gene"].copy(), records["value"].copy()
        del records
        block = sp.csr_matrix((values, (cells, genes)), shape=(b - a, n_genes))
        if block.nnz < values.size:
            # Duplicate entries were summed, in the stored dtype: each fitted
            # it, their sum may not (integers wrap, float32 goes to inf).
            if values.dtype.kind in "iu" and values.dtype.itemsize < 8:
                sums = sp.csr_matrix((values.astype(np.int64), (cells, genes)), shape=block.shape).data
                limits = np.iinfo(values.dtype)
                fits = sums.size == 0 or (sums.min() >= limits.min and sums.max() <= limits.max)
            elif values.dtype.kind in "iu":
                # A 64-bit sum wraps in int64 as well: sum the halves of
                # value = high * 2**32 + low apart, and look at the upper one.
                high, low = (
                    sp.csr_matrix((half.astype(np.int64), (cells, genes)), shape=block.shape).data
                    for half in (values >> 32, values & 0xFFFFFFFF)
                )
                upper = high + (low >> 32)
                bound = 1 << (32 if values.dtype.kind == "u" else 31)
                fits = upper.size == 0 or (upper.min() >= bound - (1 << 32) and upper.max() < bound)
            else:
                fits = bool(np.isfinite(block.data).all())
            if not fits:
                raise ValueError(f"{source} has duplicate entries whose sum does not fit dtype {values.dtype}")
            block.eliminate_zeros()  # duplicates that cancel
        del cells, genes, values
        _append_sparse_block(h5, block)
        evict(block.nnz * (2 * block.data.itemsize + block.indices.itemsize))
        del block


def _read_mtx(
    name: str, path: Path, *, output_path, fingerprint: dict, dtype, transpose: bool,
    names: "Callable[[], tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]] | None",
    memory_limit_gb, verbose, force,
) -> "AnnData":
    """:func:`read_mtx` and :func:`read_10x_mtx`, reporting as ``name``:
    the coordinate file ``path`` into ``output_path``, its rows the genes
    when ``transpose``. ``names()`` gives the ``obs`` and ``var`` that name
    the file's cells and genes and the mask of the genes to keep (None: all);
    it is called only when the output is not reused. Without it, cells and
    genes are numbered.
    """
    output_path = Path(output_path)
    _refuse_overwriting_input([path], output_path)
    if not force and reusable(output_path, "mtx", fingerprint, verbose):
        return AnnData(output_path)
    obs, var, keep_genes = names() if names is not None else (None, None, None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    try:  # before the file is parsed and spilled, not after
        sp.csr_matrix((1, 1), dtype=dtype)
    except ValueError:
        raise ValueError(f"{name}: dtype {dtype} is not one scipy.sparse stores; use float32, float64 or an integer type") from None
    # A tenth of the budget for a parsed block, half of it for a band.
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    block_entries = min(_MTX_BLOCK_ENTRIES, max(100_000, int(budget * 0.1 / _MTX_ENTRY_BYTES)))

    scratch = None
    with _replace_on_success(output_path) as partial:
        try:
            with open(path, "rb") as raw, _text_stream(raw) as handle:
                n_rows, n_cols, n_entries, field = _mtx_header(handle, name, path)
                n_cells, n_file_genes = (n_cols, n_rows) if transpose else (n_rows, n_cols)
                for table, n, kind in ((obs, n_cells, "cells"), (var, n_file_genes, "genes")):
                    if table is not None and len(table) != n:
                        raise ValueError(f"{name}: {path} has {n:,} {kind} but {len(table):,} names were read for them")
                obs = pd.DataFrame(index=pd.RangeIndex(n_cells).astype(str)) if obs is None else obs
                var = pd.DataFrame(index=pd.RangeIndex(n_file_genes).astype(str)) if var is None else var
                gene_map = None
                if keep_genes is not None and not keep_genes.all():
                    gene_map = np.where(keep_genes, np.cumsum(keep_genes) - 1, -1)
                    var = var[keep_genes]
                n_genes = len(var)

                cell_dtype, gene_dtype = (
                    np.dtype(np.int32 if n <= np.iinfo(np.int32).max else np.int64) for n in (n_cells, n_genes)
                )
                # Widest field first, so every field is aligned.
                record_dtype = np.dtype(sorted(
                    [("cell", cell_dtype), ("gene", gene_dtype), ("value", dtype)],
                    key=lambda field: -field[1].itemsize,
                ), align=True)
                # A band holds its records twice while its block is built
                # (as read, then field by field). Cells go in contiguous
                # bands of one width: with the non-zeros spread evenly, each
                # band's fit band_items.
                band_items = max(1, int(_conversion_buffer_budget_bytes(memory_limit_gb, name) // (2 * record_dtype.itemsize)))
                n_bands = max(1, min(n_cells, -(-n_entries // band_items)))
                width = max(1, -(-n_cells // n_bands))
                root = _scratch_root(n_entries * record_dtype.itemsize, output_path.parent)
                _sweep_stale_scratch_copies(root, fn_name=name, verbose=verbose)
                scratch = Path(tempfile.mkdtemp(prefix=f"{_SCRATCH_PREFIX}{name}_{_os.getpid()}-{_HOST_TAG}_", dir=root))
                bands = [scratch / f"band{b}" for b in range(-(-n_cells // width) or 1)]
                for band in bands:
                    band.touch()

                evict = _EvictEvery(path, *bands)
                n_read, read_mb = 0, 0
                with _create_progress_context(max(1, path.stat().st_size >> 20), name, verbose, unit="MB") as pbar:
                    for rows, cols, values in _mtx_blocks(handle, name, path, dtype, block_entries, field == "real"):
                        n_read += values.size
                        cells, genes = (cols, rows) if transpose else (rows, cols)
                        if cells.min() < 1 or cells.max() > n_cells or genes.min() < 1 or genes.max() > n_file_genes:
                            raise ValueError(
                                f"{name}: {path} has an entry outside its declared {n_rows:,} x {n_cols:,} shape"
                            )
                        genes = genes - 1 if gene_map is None else gene_map[genes - 1]
                        stored = np.flatnonzero((values != 0) & (genes >= 0))
                        records = np.empty(stored.size, dtype=record_dtype)
                        records["cell"], records["gene"], records["value"] = cells[stored] - 1, genes[stored], values[stored]
                        if len(bands) > 1:
                            band_of = records["cell"] // width
                            order = np.argsort(band_of, kind="stable")
                            records = records[order]
                            bounds = np.searchsorted(band_of[order], np.arange(len(bands) + 1))
                            del band_of, order
                        else:
                            bounds = np.array([0, records.size])
                        for b in np.flatnonzero(np.diff(bounds)):
                            with open(bands[b], "ab") as spill:
                                records[bounds[b]:bounds[b + 1]].tofile(spill)
                        done_mb = raw.tell() >> 20
                        pbar.update(done_mb - read_mb)
                        evict(((done_mb - read_mb) << 20) + records.nbytes)
                        read_mb = done_mb
                        # Free this block before the next is parsed, and the
                        # last one before the bands are written.
                        del rows, cols, values, cells, genes, stored, records, bounds
                    pbar.update(max(1, path.stat().st_size >> 20) - read_mb)  # a file under 1 MiB
            if n_read != n_entries:
                raise ValueError(
                    f"{name}: {path} declares {n_entries:,} entries and has {n_read:,}: "
                    "the file is truncated or was edited"
                )

            # Each band allocates arrays of its own size: without handing the
            # freed parse blocks and bands back, the next band grows from them.
            release_freed_memory()
            with h5py.File(partial, "w") as h5:
                h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
                evict = _EvictEvery(partial, *bands)
                for b, band in enumerate(bands):
                    _append_mtx_band(h5, band, record_dtype, b * width, min(n_cells, (b + 1) * width), n_genes,
                                     band_items, evict, f"{name}: {path}")
                    band.unlink()
                    release_freed_memory()
                write_elem(h5, "obs", obs)
                write_elem(h5, "var", var)
                write_elem(h5, "uns", {})
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
        write_stamp(partial, stamp("mtx", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {n_cells:,} cells x {n_genes:,} genes")
    return AnnData(output_path)


def read_mtx(
    filename: str | Path,
    *,
    output_path: str | Path,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a MatrixMarket file of counts into an h5ad file, never holding it in memory.

    :func:`anndata.io.read_mtx` (Scanpy's ``sc.read_mtx``) for matrices too
    large for memory: that reader holds the whole matrix several times over
    (``scipy.io.mmread``, a cast, a CSR copy), while this one parses the
    entries a block at a time and writes ``output_path`` as a CSR matrix in
    bands of cells sized to ``memory_limit_gb``. As there, cells and genes
    are numbered and duplicate entries are summed; explicit zeros are not
    stored. Use :func:`read_10x_mtx` for a folder that also holds the
    barcodes and features.

    The entries may come in any order -- sorted by column (Cell Ranger),
    sorted by row, or unsorted -- because each is first appended to a
    scratch file for its band of cells, 12 bytes per non-zero for float32
    counts, in the temporary directory when that is on disk and has room,
    else beside the output; the scratch files are removed when the call
    ends.

    The file's rows are cells unless ``transpose`` is True, which takes them
    as genes (``.T`` after ``sc.read_mtx``). Only ``coordinate`` matrices
    with ``integer`` or ``real`` values and ``general`` symmetry are read,
    which is what count matrices are.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused (``force=True`` converts
    again).

    Parameters
    ----------
    filename
        The MatrixMarket file; ``.gz`` and ``.bz2`` are decompressed as read.
    output_path
        The h5ad file to write.
    dtype
        The stored values' type.
    transpose
        Rows of the file are genes and columns cells.
    memory_limit_gb
        Bounds the block of entries parsed at once and the band of cells
        built at once (``None``: the memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    path = Path(filename)
    fingerprint = run_fingerprint(path, params={"dtype": str(np.dtype(dtype)), "transpose": bool(transpose)})
    return _read_mtx(
        "read_mtx", path, output_path=output_path, fingerprint=fingerprint, dtype=dtype, transpose=transpose,
        names=None, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def _read_name_table(file: Path, name: str) -> pd.DataFrame:
    """The tab-separated barcode or feature table ``file``, every field as
    written: no quoting, no missing-value words, an empty line an empty name.
    Empty lines at its end are not names, and lines with different numbers of
    fields are refused -- pandas would pad a short one, and a feature row
    without its type would then be dropped as not ``Gene Expression``."""
    with open(file, "rb") as raw, _text_stream(raw) as handle:
        lines = handle.read().split("\n")
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        raise ValueError(f"{name}: {file} is empty")
    rows = [line.split("\t") for line in lines]
    width = len(rows[0])
    ragged = next((number for number, row in enumerate(rows, start=1) if len(row) != width), None)
    if ragged is not None:
        raise ValueError(
            f"{name}: line {ragged} of {file} has {len(rows[ragged - 1])} tab-separated fields; the first line has {width}"
        )
    return pd.DataFrame(rows)


def read_10x_mtx(
    path: str | Path,
    *,
    output_path: str | Path,
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols",
    make_unique: bool = True,
    gex_only: bool = True,
    prefix: str | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a 10x-style matrix folder into an h5ad file, never holding it in memory.

    Scanpy's ``sc.read_10x_mtx`` with its names and defaults, for matrices
    too large for memory (see :func:`read_mtx` for how the matrix is
    streamed): ``path`` holds ``matrix.mtx`` (genes as rows), ``barcodes.tsv``
    and ``features.tsv`` or ``genes.tsv``, each as it is or gzipped. The
    cells are named by the barcodes and the genes by the feature table.

    It also reads what other pipelines write in this layout and Scanpy
    refuses: a feature table with one column (the gene names, whatever
    ``var_names`` says) or two (IDs and symbols, no feature types). Names
    are taken as written: a gene called ``NA`` keeps its name, and quotes
    are part of a name.

    Parameters
    ----------
    path
        The folder holding the three files.
    output_path
        The h5ad file to write.
    var_names
        The genes are named by their symbols (the feature table's second
        column; the IDs go to ``var["gene_ids"]``) or by their IDs (its
        first; the symbols go to ``var["gene_symbols"]``).
    make_unique
        Make the names unique by appending ``-1``, ``-2``, ... to repeats
        (:func:`anndata.utils.make_index_unique`), over every feature before
        ``gex_only`` drops any. Sum the repeats instead with
        :func:`collapse_genes` when they are one gene.
    gex_only
        Keep only the rows whose feature type (the table's third column,
        stored as ``var["feature_types"]``) is ``Gene Expression``. With
        False, the other rows -- guide capture, antibody capture -- stay as
        genes; split them off with :func:`write_filtered_subset`.
    prefix
        Text before each of the three file names, as in
        ``<prefix>matrix.mtx.gz``.
    memory_limit_gb, verbose, force
        As in :func:`read_mtx`.

    Returns
    -------
    The output, backed.
    """
    name = "read_10x_mtx"
    if var_names not in ("gene_symbols", "gene_ids"):
        raise ValueError(f"{name}: var_names must be 'gene_symbols' or 'gene_ids'; received {var_names!r}")
    folder = Path(path)

    def find(*stems: str) -> Path:
        for stem in stems:
            for suffix in (".gz", ""):
                candidate = folder / f"{prefix or ''}{stem}{suffix}"
                if candidate.is_file():
                    return candidate
        wanted = " or ".join(f"{prefix or ''}{stem}" for stem in stems)
        raise FileNotFoundError(f"{name}: no {wanted} (as it is or .gz) in {folder}")

    matrix, barcode_file, feature_file = find("matrix.mtx"), find("barcodes.tsv"), find("features.tsv", "genes.tsv")
    params = {"var_names": var_names, "make_unique": bool(make_unique), "gex_only": bool(gex_only)}
    if var_names == "gene_ids" and make_unique:  # made unique since 0.2.16: rebuild outputs of earlier versions
        params["unique_ids"] = True
    fingerprint = run_fingerprint(
        matrix, params=params, inputs=[_file_identity(barcode_file), _file_identity(feature_file)],
    )

    def names() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
        barcodes, features = (_read_name_table(file, name) for file in (barcode_file, feature_file))
        obs = pd.DataFrame(index=pd.Index(barcodes[0].to_numpy(), dtype=str))
        by_symbol = features.shape[1] == 1 or var_names == "gene_symbols"
        index = pd.Index(features[min(features.shape[1] - 1, 1 if by_symbol else 0)].to_numpy(), dtype=str)
        var = pd.DataFrame(index=ad.utils.make_index_unique(index) if make_unique else index)
        if features.shape[1] > 1:
            other, column = ("gene_ids", 0) if by_symbol else ("gene_symbols", 1)
            var[other] = features[column].to_numpy()
        keep_genes = None
        if features.shape[1] > 2:
            var["feature_types"] = features[2].to_numpy()
            if gex_only:
                keep_genes = (features[2] == "Gene Expression").to_numpy()
        return obs, var, keep_genes

    return _read_mtx(
        name, matrix, output_path=output_path, fingerprint=fingerprint, dtype="float32", transpose=True,
        names=names, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


_10X_MATRIX_KEYS = {"data", "indices", "indptr", "shape", "barcodes"}


def _h5_strings(dataset: h5py.Dataset) -> np.ndarray:
    """A string dataset of a 10x HDF5 file, decoded."""
    return np.asarray(dataset.asstr()[()], dtype=object)


def _10x_h5_names(
    f: h5py.File, name: str, path: Path, *, genome: str | None, gex_only: bool,
    var_names: str, make_unique: bool,
) -> tuple[h5py.Group, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The matrix group of the open 10x HDF5 file ``f``, its ``obs``, the
    ``var`` of the kept features and the mask of those features."""
    if "matrix" in f:  # Cell Ranger 3 and later
        group = f["matrix"]
        if "features" not in group:
            raise ValueError(f"{name}: {path} has a /matrix group without features")
        table = group["features"]
        ids = _h5_strings(table["id"])
        symbols = _h5_strings(table["name"])
        columns: dict[str, np.ndarray] = {}
        if "gene_id" in table:  # a probe-barcode (Flex) matrix: one row per probe
            columns["gene_ids"], columns["probe_ids"] = _h5_strings(table["gene_id"]), ids
        else:
            columns["gene_ids"] = ids
        columns["feature_types"] = _h5_strings(table["feature_type"])
        for key, item in table.items():
            if isinstance(item, h5py.Dataset) and key not in ("id", "name", "feature_type", "gene_id", "_all_tag_keys"):
                columns[key] = _h5_strings(item) if item.dtype.kind in "SOU" else item[()]
        keep = np.ones(len(ids), dtype=bool)
        if genome is not None:
            genomes = columns.get("genome", np.array([], dtype=object))
            if genome not in set(genomes):
                raise ValueError(f"{name}: {path} has no genome {genome!r}; it has {sorted(set(genomes))}")
            keep &= genomes == genome
        if gex_only:
            keep &= columns["feature_types"] == "Gene Expression"
            if not keep.any():
                raise ValueError(f"{name}: {path} has no 'Gene Expression' features; gex_only=False keeps the others")
    else:  # Cell Ranger 2: one group per genome
        genomes = sorted(key for key, item in f.items() if isinstance(item, h5py.Group) and _10X_MATRIX_KEYS <= set(item))
        if not genomes:
            raise ValueError(f"{name}: {path} is not a 10x HDF5 matrix (no /matrix group, no genome group)")
        if genome is None and len(genomes) > 1:
            raise ValueError(f"{name}: {path} holds the genomes {genomes}; choose one with genome=")
        if genome is not None and genome not in genomes:
            raise ValueError(f"{name}: {path} has no genome {genome!r}; it has {genomes}")
        group = f[genome or genomes[0]]
        ids, symbols = _h5_strings(group["genes"]), _h5_strings(group["gene_names"])
        columns = {"gene_ids": ids}
        keep = np.ones(len(ids), dtype=bool)

    by_symbol = var_names == "gene_symbols"
    index = pd.Index(symbols if by_symbol else columns.pop("gene_ids"), dtype=str)
    if make_unique:  # over every feature, before any is dropped, as read_10x_mtx
        index = ad.utils.make_index_unique(index)
    if not by_symbol:
        columns = {"gene_symbols": symbols, **columns}
    var = pd.DataFrame({key: values[keep] for key, values in columns.items()}, index=index[keep])
    obs = pd.DataFrame(index=pd.Index(_h5_strings(group["barcodes"]), dtype=str))
    if "filtered_barcodes" in group:
        obs["filtered_barcodes"] = group["filtered_barcodes"][()].astype(bool)
    return group, obs, var, keep


def read_10x_h5(
    filename: str | Path,
    *,
    output_path: str | Path,
    genome: str | None = None,
    gex_only: bool = True,
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols",
    make_unique: bool = True,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a 10x Genomics HDF5 matrix into an h5ad file, never holding it in memory.

    Scanpy's ``sc.read_10x_h5`` with its names and defaults, for matrices
    too large for memory: Cell Ranger's ``filtered_feature_bc_matrix.h5``
    or ``raw_feature_bc_matrix.h5`` (Cell Ranger 3 and later, probe-barcode
    matrices included) and ``filtered_gene_bc_matrices_h5.h5`` (Cell Ranger
    2). The cells are named by the barcodes, the features as in
    :func:`read_10x_mtx`.

    Cell Ranger stores each barcode's counts together, so the file is
    copied a band of cells at a time, in its order, without scratch files:
    one read of the file and one write of ``output_path`` as a CSR matrix
    of float32 counts.

    ``var`` holds ``gene_ids`` (or ``gene_symbols``, with ``var_names=
    "gene_ids"``), ``feature_types`` and every other feature column of the
    file: ``genome``, and for guides ``pattern``, ``read``, ``sequence``,
    ``target_gene_id`` and ``target_gene_name``. A probe-barcode matrix's
    probes are in ``probe_ids`` and its ``gene_ids`` are the genes (Scanpy
    puts the probe IDs there), so ``var_names="gene_ids"`` names a feature
    by its gene; its ``filtered_barcodes`` flag is a column of ``obs``. A Cell Ranger 2 file holds gene expression alone: its
    ``var`` has no ``feature_types``, and ``gex_only`` has nothing to drop.
    Unlike Scanpy's reader, repeated gene symbols are made unique by
    default, as :func:`read_10x_mtx` does.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused (``force=True`` converts
    again).

    Parameters
    ----------
    filename
        The ``.h5`` file.
    output_path
        The h5ad file to write.
    genome
        Keep only this genome's features (a Cell Ranger 2 file with several
        genomes needs it).
    gex_only
        Keep only the ``Gene Expression`` features. With False, guide and
        antibody capture stay in ``X``; call guides from the output with
        :func:`crispyx.pp.assign_guides` (``feature_type="CRISPR Guide
        Capture"``) and split off the genes with
        :func:`write_filtered_subset`. A Cell Ranger 2 file has genes only.
    var_names, make_unique
        As in :func:`read_10x_mtx`.
    memory_limit_gb
        Bounds the band of cells held at once, about 25 bytes per non-zero
        (``None``: the memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    name = "read_10x_h5"
    if var_names not in ("gene_symbols", "gene_ids"):
        raise ValueError(f"{name}: var_names must be 'gene_symbols' or 'gene_ids'; received {var_names!r}")
    path, output_path = Path(filename), Path(output_path)
    _refuse_overwriting_input([path], output_path)
    fingerprint = run_fingerprint(path, params={
        "genome": genome, "gex_only": bool(gex_only), "var_names": var_names, "make_unique": bool(make_unique),
    })
    if not force and reusable(output_path, "10x_h5", fingerprint, verbose):
        return AnnData(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "r") as f, _replace_on_success(output_path) as partial:
        group, obs, var, keep = _10x_h5_names(
            f, name, path, genome=genome, gex_only=gex_only, var_names=var_names, make_unique=make_unique,
        )
        n_features, n_cells = (int(n) for n in group["shape"][()])
        if (n_features, n_cells) != (len(keep), len(obs)):
            raise ValueError(f"{name}: {path} declares {n_features:,} features x {n_cells:,} barcodes but names "
                             f"{len(keep):,} features and {len(obs):,} barcodes")
        data, indices = group["data"], group["indices"]
        indptr = group["indptr"][()].astype(np.int64)
        row_nnz = np.diff(indptr)
        if (len(indptr) != n_cells + 1 or indptr[0] != 0 or (row_nnz < 0).any()
                or indptr[-1] != data.shape[0] or indptr[-1] != indices.shape[0]):
            raise ValueError(f"{name}: {path} has inconsistent indptr, data and indices: the file is damaged")
        warn_if_disk_space_low(estimate_sparse_output_bytes(int(indptr[-1])), output_path, context=name)
        n_genes = int(keep.sum())
        index_dtype = np.dtype(np.int32 if n_genes <= np.iinfo(np.int32).max else np.int64)
        gene_map = None if keep.all() else np.where(keep, np.cumsum(keep) - 1, -1).astype(index_dtype)
        # Held per non-zero at the peak, while kept features are renumbered:
        # the values as read, the new indices, the kept mask and its running count.
        per_item = data.dtype.itemsize + indices.dtype.itemsize + index_dtype.itemsize + 1 + 8
        bands = _contiguous_bands(row_nnz, per_item_bytes=per_item,
                                  budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, name))
        del row_nnz
        evict = _EvictEvery(path, partial)
        with h5py.File(partial, "w") as h5, _create_progress_context(len(bands), name, verbose, unit="band") as pbar:
            h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
            for lo, hi in _releasing(bands):
                start, stop = indptr[lo], indptr[hi]
                values, columns = data[start:stop], indices[start:stop]
                if columns.size and (columns.min() < 0 or columns.max() >= n_features):
                    raise ValueError(f"{name}: {path} has a feature index outside its {n_features:,} features")
                pointers = indptr[lo:hi + 1] - start
                if gene_map is not None:
                    columns = gene_map[columns]
                    kept = columns >= 0
                    pointers = np.concatenate(([0], np.cumsum(kept)))[pointers]
                    values = values[kept]
                    columns = columns[kept]
                    del kept
                block = sp.csr_matrix(
                    (values.astype(np.float32, copy=False), columns.astype(index_dtype, copy=False), pointers),
                    shape=(hi - lo, n_genes),
                )
                del values, columns, pointers
                if not block.has_canonical_format:
                    block.sum_duplicates()
                block.eliminate_zeros()
                _append_sparse_block(h5, block)
                evict((stop - start) * (data.dtype.itemsize + indices.dtype.itemsize) + block.data.nbytes
                      + block.indices.nbytes)
                del block
                pbar.update(1)
            write_elem(h5, "obs", obs)
            write_elem(h5, "var", var)
            write_elem(h5, "uns", {})
        write_stamp(partial, stamp("10x_h5", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {n_cells:,} cells x {n_genes:,} features")
    return AnnData(output_path)


def convert_to_csr(
    data: str | Path | "AnnData" | ad.AnnData,
    *,
    output_path: str | Path | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    output_dir: str | Path | None = None,
    data_name: str | None = None,
    verbose: int | bool = True,
) -> "AnnData":
    """Convert a backed h5ad file's matrix from CSC (or dense) to CSR format.

    CSR format allows O(nnz_in_chunk) row-slicing instead of O(total_nnz)
    that CSC requires.  This is needed for efficient NB-GLM, size factor
    computation, and any operation that iterates over cell (row) chunks.

    The conversion mirrors :func:`convert_to_csc`: a counting pass, then the
    non-zeros are scattered into CSR output buffers one *row band* at a time,
    each band sized to fit half of ``memory_limit_gb``, so peak memory is
    bounded by that budget plus one chunk working buffer. A dense source is
    already row-ordered and is copied chunk by chunk with no whole-matrix
    buffer at all.

    Peak *disk* usage is not similarly bounded: the source and destination
    files coexist until the caller deletes the source, so this temporarily
    requires roughly 2x the matrices' uncompressed data in free disk space, a
    standardized file's linked matrices included.  A warning is emitted
    automatically if the output filesystem looks too tight for that. The
    temporary copy a ``format_mismatch_policy="convert"`` call makes needs
    the same for ``X`` alone.

    Every layer is converted the same way, one after another, each within
    ``memory_limit_gb``; ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns`` and
    ``.raw`` are copied unchanged. The output is the same file in the other
    layout.

    If ``X`` and every layer are already CSR, no file is written; the function
    returns a backed AnnData pointing to the original file.

    Parameters
    ----------
    data
        Path to source h5ad file (CSC or dense), or a backed AnnData.
    output_path
        Explicit path for the output file.  If ``None``, a path is derived from
        ``output_dir``/``data_name`` with ``"_csr"`` appended to the stem.
    chunk_size
        Number of rows (cells) to read at a time during both passes.
        Default is calculated automatically.
    memory_limit_gb
        Memory budget in GB; the output buffers use at most half of it, and a
        CSC source is converted in several row bands when it does not fit.
        When ``None`` (default), detected via ``psutil``.
    output_dir
        Directory for the output file.  Defaults to the source file's directory.
    data_name
        Custom name used when building the output filename.
    verbose
        Print progress messages.

    Returns
    -------
    AnnData
        Backed (read-only) AnnData pointing to the written CSR h5ad file,
        or to the source file if all of it was already CSR.
    """
    return _convert_file(
        data, "csr", output_path=output_path, chunk_size=chunk_size, memory_limit_gb=memory_limit_gb,
        output_dir=output_dir, data_name=data_name, verbose=verbose,
    )


def compress_h5ad(
    src: str | Path,
    dst: str | Path,
    *,
    level: int = 4,
    verify: bool = True,
    n_jobs: int = -1,
    overwrite: bool = False,
    verbose: int | bool = False,
) -> dict[str, Any]:
    """Losslessly re-encode an ``.h5ad`` (or any HDF5) file with gzip + shuffle.

    Every dataset of at least 1024 fixed-width elements -- ``X`` in any
    layout, layers, obsm/varm/obsp/varp, dataframe columns, ``uns`` arrays --
    is rewritten with HDF5's built-in shuffle and deflate filters in ~1 MiB
    chunks. Nothing else changes: the same groups, datasets, dtypes, shapes,
    sparse layout, links and attributes (values, types and order). The walk
    is independent of AnnData, so it applies to any ``.h5ad`` layout,
    including entries AnnData itself would not round-trip. Small datasets
    and variable-length strings are copied as they are.

    Any HDF5 reader decodes the result without plugins: anndata/scanpy
    (in memory and ``backed="r"``), crispyx, R (rhdf5, zellkonverter,
    anndata-R), ``h5ls``. Chunks are compressed on ``n_jobs`` threads, so a
    single file uses every core; memory stays at a few MiB per thread
    regardless of the file size. Rewriting the file also reclaims space
    freed by in-place edits (e.g. rerunning ``pp.pca`` on the same file),
    which HDF5 never returns on its own.

    Typical ratios: ~0.15-0.3 for a single-cell matrix and 0.55-0.75 for
    dense effect or DE matrices. Reading a compressed file costs
    decompression time. crispyx's streaming readers inflate its chunks on a
    thread pool, several times faster than h5py's single-threaded decoding,
    but still slower than an uncompressed read from the page cache. On fast
    local disks, compress files for archiving or sharing rather than inputs
    you are about to stream repeatedly; on HDD or network storage the smaller
    file often reads faster.

    Parameters
    ----------
    src
        Source ``.h5ad`` file. It is only read.
    dst
        Destination path. Passing ``dst=src`` (with ``overwrite=True``)
        replaces the source in place, but only after the new file is
        complete and verified; the source is never left half-written.
    level
        Deflate level, 1-9.
    verify
        Re-read both files through h5py and compare every group, attribute
        and dataset bit for bit before the destination is put in place. Costs
        roughly one extra read of both files.
    n_jobs
        Compression threads; ``-1`` uses every core.
    overwrite
        Allow replacing an existing ``dst``.
    verbose
        Show progress.

    Returns
    -------
    dict
        ``src_bytes``, ``dst_bytes``, ``ratio`` (``dst_bytes / src_bytes``)
        and ``verified``.

    Examples
    --------
    >>> cx.compress_h5ad(OUTPUT_DIR / "screen.h5ad", OUTPUT_DIR / "screen.gz.h5ad")
    >>> cx.compress_h5ad(path, path, overwrite=True)  # in place, after verification
    """
    from . import _h5codec

    src, dst = Path(src), Path(dst)
    if not 1 <= level <= 9:
        raise ValueError(f"level must be between 1 and 9, got {level}")
    if not src.exists():
        raise FileNotFoundError(f"compress_h5ad: {src} does not exist")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"compress_h5ad: {dst} exists; pass overwrite=True to replace it")
    n_threads = _resolve_n_jobs(n_jobs)
    src_bytes = src.stat().st_size

    # Worst case the output is as large as the source, and both coexist.
    estimate = warn_if_disk_space_low(src_bytes, dst, context="compress_h5ad")
    _messages.print_disk_estimate(verbose, "compress_h5ad", estimate)
    _messages.print_saving(verbose, "compress_h5ad", dst)

    with _h5codec.open_source(src) as fsrc:
        logical = 0

        def _count(_name, obj):
            nonlocal logical
            if isinstance(obj, h5py.Dataset) and obj.shape is not None:
                logical += obj.size * obj.dtype.itemsize

        fsrc.visititems(_count)
        tracks_order = _h5codec.file_tracks_order(fsrc)

    passes = 2 if verify else 1
    with _replace_on_success(dst) as partial:
        with _create_progress_context(
            max(1, round(passes * logical / 1e6)), "compress_h5ad", verbose, unit="MB",
        ) as pbar:
            def on_bytes(n: int) -> None:
                pbar.update(n / 1e6)

            with _h5codec.open_source(src) as fsrc, h5py.File(partial, "w", track_order=tracks_order) as fdst:
                _h5codec.copy_tree(fsrc, fdst, level=level, n_threads=n_threads, on_bytes=on_bytes)
            if verify:
                with _h5codec.open_source(src) as fsrc, h5py.File(partial, "r") as fdst:
                    _h5codec.verify_tree(fsrc, fdst, on_bytes=on_bytes)

    dst_bytes = dst.stat().st_size
    ratio = dst_bytes / src_bytes if src_bytes else float("nan")
    _messages.print_done(
        verbose, "compress_h5ad",
        f"{format_bytes(src_bytes)} → {format_bytes(dst_bytes)} (ratio {ratio:.2f})",
    )
    return {"src_bytes": src_bytes, "dst_bytes": dst_bytes, "ratio": ratio, "verified": verify}


# ---------------------------------------------------------------------------
# Disk-usage resolvers for crispyx.estimate_disk_usage() (see _preflight.py).
# ---------------------------------------------------------------------------


def _estimate_shape_for_conversion(path: str | Path, **_ignored) -> dict[str, float]:
    """Shared resolver for :func:`convert_to_csc` and :func:`convert_to_csr`.

    Neither function has any groups to resolve -- the estimate is just the
    same estimate their automatic warning uses.
    """
    return {"output": _converted_file_bytes(path)}


def _estimate_shape_for_normalize_total_log1p(
    path: str | Path,
    *,
    format_mismatch_policy: str = "auto",
    chunk_size: int = 4096,
    **_ignored,
) -> dict[str, float]:
    """Disk-usage resolver for :func:`normalize_total_log1p`.

    Only a conversion touches disk beyond the (nnz-bounded, not separately
    estimated here) streamed output: a temporary CSR copy of ``X`` beside
    the output. Whether one happens is
    :func:`scratch_copy_bytes`'s call, exactly as in the real run.
    """
    validate_format_mismatch_policy(format_mismatch_policy)
    scratch = scratch_copy_bytes(
        path, axis=0, policy=format_mismatch_policy, chunk_size=chunk_size
    )
    return {} if scratch is None else {"scratch": scratch}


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
        available_memory_gb = _detected_available_bytes() / 1e9
    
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
        available_memory_gb = _detected_available_bytes() / 1e9
    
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
        available_memory_gb = _detected_available_bytes() / 1e9

    _PER_CHUNK_BUDGET_FRACTION = 0.15
    per_chunk_budget = available_memory_gb * _PER_CHUNK_BUDGET_FRACTION * 1e9
    per_chunk_bytes_per_gene = n_obs * 12 + n_groups * 128
    cell_cap = max(min_chunk, int(per_chunk_budget / per_chunk_bytes_per_gene))

    chunk_size = max(min_chunk, min(cell_cap, max_chunk))

    logger.info(
        f"Calculated Wilcoxon chunk size: {chunk_size} "
        f"(dataset: {n_obs} cells × {n_vars} genes, "
        f"available memory: {available_memory_gb:.1f}GB)"
    )

    return chunk_size


def calculate_adaptive_qc_thresholds(
    adata: ad.AnnData,
    perturbation_column: str,
    mode: str = "conservative",
    sample_size: int = 10000,
    chunk_size: int | None = None,
) -> dict:
    """Calculate adaptive QC thresholds based on data distribution.
    
    Uses percentile-based approach to determine appropriate QC parameters
    that retain most of the data while filtering outliers.
    
    Parameters
    ----------
    adata
        AnnData object (can be backed).
    perturbation_column
        Column in adata.obs containing perturbation labels.
    mode
        'conservative' (10th percentile, retains ~90%) or 
        'aggressive' (5th percentile, retains ~95%).
    sample_size
        Maximum number of cells to sample for gene expression analysis.
    chunk_size
        Optional fixed chunk size to use. If None, calculated adaptively.
    
    Returns
    -------
    dict
        Dictionary with keys: min_genes, min_cells_per_perturbation,
        min_cells_per_gene, chunk_size.
    
    Examples
    --------
    >>> adata = ad.read_h5ad("data.h5ad", backed='r')
    >>> thresholds = calculate_adaptive_qc_thresholds(adata, "perturbation")
    >>> adata.file.close()
    """
    percentile = 10.0 if mode == "conservative" else 5.0
    
    # Analyze perturbation sizes
    if perturbation_column not in adata.obs.columns:
        raise KeyError(
            f"Perturbation column '{perturbation_column}' not found in adata.obs. "
            f"Available columns: {list(adata.obs.columns)}"
        )
    
    pert_counts = adata.obs[perturbation_column].value_counts()
    p_percentile = pert_counts.quantile(percentile / 100.0)
    min_cells_per_pert = int(max(5, min(50, p_percentile)))
    
    # Analyze gene expression (sample if dataset is large)
    n_sample = min(sample_size, adata.n_obs)
    if n_sample < adata.n_obs:
        sample_idx = np.random.choice(adata.n_obs, n_sample, replace=False)
        sample_idx = np.sort(sample_idx)  # Sort for efficient backed access
    else:
        sample_idx = None
    
    # Calculate cells per gene and genes per cell efficiently
    # Use chunked processing to handle backed datasets
    cells_per_gene = np.zeros(adata.n_vars, dtype=np.int64)
    genes_per_cell = np.zeros(n_sample if sample_idx is not None else adata.n_obs, dtype=np.int64)
    
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(adata.n_obs, adata.n_vars)
    cell_idx = 0
    
    for chunk_start in range(0, adata.n_obs, chunk_size):
        chunk_end = min(chunk_start + chunk_size, adata.n_obs)
        
        # Get the chunk indices
        if sample_idx is not None:
            # Get indices that fall in this chunk
            mask = (sample_idx >= chunk_start) & (sample_idx < chunk_end)
            if not mask.any():
                continue
            chunk_indices = sample_idx[mask] - chunk_start
            X_chunk = adata.X[chunk_start:chunk_end][chunk_indices]
        else:
            X_chunk = adata.X[chunk_start:chunk_end]
        
        # Process chunk (works with both sparse and dense)
        if sp.issparse(X_chunk):
            # Count non-zeros per gene (column)
            cells_per_gene += np.asarray(np.diff(X_chunk.tocsc().indptr))
            # Count non-zeros per cell (row)
            chunk_genes_per_cell = np.asarray(np.diff(X_chunk.tocsr().indptr))
        else:
            # Dense matrix
            X_chunk_bool = X_chunk > 0
            cells_per_gene += np.asarray(X_chunk_bool.sum(axis=0)).ravel()
            chunk_genes_per_cell = np.asarray(X_chunk_bool.sum(axis=1)).ravel()
        
        # Store genes per cell for this chunk
        n_cells_in_chunk = chunk_genes_per_cell.shape[0]
        genes_per_cell[cell_idx:cell_idx + n_cells_in_chunk] = chunk_genes_per_cell
        cell_idx += n_cells_in_chunk
    
    # Trim genes_per_cell if we didn't fill it completely
    genes_per_cell = genes_per_cell[:cell_idx]
    
    # Calculate thresholds from the collected statistics
    gene_percentile = np.percentile(cells_per_gene, percentile)
    min_cells_per_gene = int(max(5, min(100, gene_percentile)))
    
    median_genes = int(np.median(genes_per_cell))
    min_genes = max(5, min(50, median_genes // 10))  # 10% of median
    
    # Calculate optimal chunk size if not provided
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(adata.n_obs, adata.n_vars)
    
    thresholds = {
        "min_genes": min_genes,
        "min_cells_per_perturbation": min_cells_per_pert,
        "min_cells_per_gene": min_cells_per_gene,
        "chunk_size": chunk_size,
    }
    
    logger.info(
        f"Adaptive QC thresholds ({mode} mode):\n"
        f"  - min_genes: {min_genes}\n"
        f"  - min_cells_per_perturbation: {min_cells_per_pert} "
        f"({percentile}th percentile: {p_percentile:.1f})\n"
        f"  - min_cells_per_gene: {min_cells_per_gene} "
        f"({percentile}th percentile: {gene_percentile:.1f})\n"
        f"  - chunk_size: {chunk_size}"
    )
    
    return thresholds


def standardize_dataset(
    dataset_path: Path | str,
    perturbation_column: str,
    control_label: str | None,
    gene_name_column: str | None,
    output_dir: Path | str,
    force: bool = False,
) -> Path:
    """Standardize dataset column names and control labels with caching.
    
    Creates a standardized version of the dataset with:
    - perturbation_column renamed to 'perturbation'
    - control labels standardized to 'control'
    - gene_name_column set as var.index if specified

    Only the metadata changes, so only the metadata is written: the
    standardized file's ``X``, layers and ``raw.X`` are HDF5 external links
    into ``dataset_path`` (named relative to the cache directory), which
    anndata and crispyx read transparently. It therefore costs megabytes, not
    a copy of the counts, and needs ``dataset_path`` to stay where it is;
    a changed source is detected by the cache's fingerprint and
    re-standardized.
    
    Standardized files are cached in {output_dir}/.cache/ and reused
    unless force=True.
    
    Parameters
    ----------
    dataset_path
        Path to original dataset (.h5ad file).
    perturbation_column
        Name of perturbation column in original dataset.
    control_label
        Control label to standardize. If None, auto-detects.
    gene_name_column
        Gene name column to use as var.index. If None, uses existing var.index.
    output_dir
        Directory for cached standardized files.
    force
        If True, regenerate standardized file even if cache exists.
    
    Returns
    -------
    Path
        Path to standardized dataset (either cached or newly created).
    
    Examples
    --------
    >>> standardized_path = standardize_dataset(
    ...     "data/original.h5ad",
    ...     perturbation_column="gene",
    ...     control_label=None,
    ...     gene_name_column="gene_symbols",
    ...     output_dir="results",
    ...     force=False
    ... )
    """
    import datetime
    
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    standardized_path = cache_dir / f"standardized_{dataset_path.stem}.h5ad"

    # The cache is keyed by file name alone, so it is reused only when it
    # was made from this exact source with these arguments.
    fingerprint = run_fingerprint(
        dataset_path,
        params={
            "perturbation_column": perturbation_column,
            "control_label": control_label,
            "gene_name_column": gene_name_column,
        },
    )
    if standardized_path.exists() and not force:
        reason = reuse_mismatch(standardized_path, "standardized", fingerprint)
        if reason is None:
            logger.info(f"Using cached standardized dataset: {standardized_path}")
            return standardized_path
        logger.info(f"Not reusing cached standardized dataset {standardized_path}: {reason}")
    
    logger.info(f"Standardizing dataset: {dataset_path.name}")
    logger.info(f"  - Perturbation column: '{perturbation_column}' → 'perturbation'")
    
    # Track standardization metadata
    metadata = {
        "original_path": str(dataset_path),
        "standardization_timestamp": datetime.datetime.now().isoformat(),
        "column_mappings": {},
        "label_mappings": {},
    }
    
    # Read obs/var metadata only (without loading X into memory)
    adata = read_backed(dataset_path)
    obs_df = adata.obs.copy()
    var_df = adata.var.copy()
    uns_dict = dict(adata.uns)  # shallow copy of uns
    adata.file.close()
    
    # Standardize perturbation column in obs
    if perturbation_column != "perturbation":
        if perturbation_column not in obs_df.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' not found. "
                f"Available: {list(obs_df.columns)}"
            )
        obs_df = obs_df.rename(columns={perturbation_column: "perturbation"})
        metadata["column_mappings"]["perturbation"] = perturbation_column
        logger.info(f"  - Renamed '{perturbation_column}' → 'perturbation'")
    
    # Standardize control label
    labels = obs_df["perturbation"].astype(str).to_numpy()
    detected_control = resolve_control_label(labels, control_label, verbose=False)
    
    if detected_control != "control":
        obs_df["perturbation"] = (
            obs_df["perturbation"]
            .astype(str)
            .replace({detected_control: "control"})
        )
        metadata["label_mappings"][detected_control] = "control"
        logger.info(f"  - Standardized control: '{detected_control}' → 'control'")
    else:
        logger.info(f"  - Control label already standardized: 'control'")
    
    # Standardize gene names in var
    if gene_name_column is not None:
        if gene_name_column in var_df.columns:
            if not (var_df.index == var_df[gene_name_column]).all():
                var_df.index = var_df[gene_name_column].values
                metadata["column_mappings"]["var.index"] = gene_name_column
                logger.info(f"  - Set var.index from '{gene_name_column}'")
        else:
            logger.warning(
                f"Gene column '{gene_name_column}' not found in var. "
                f"Using existing var.index."
            )
    
    # Store metadata
    if "standardization_metadata" not in uns_dict:
        uns_dict["standardization_metadata"] = {}
    uns_dict["standardization_metadata"].update(metadata)
    
    # Only the metadata changes: the matrices are linked, not copied.
    logger.info("  - Writing standardized metadata, linking the source's matrices...")
    with _replace_on_success(standardized_path) as partial:
        _write_linked_h5ad(dataset_path, partial, obs=obs_df, var=var_df, uns=uns_dict)
        write_stamp(partial, stamp("standardized", fingerprint))
    
    logger.info(f"Saved standardized dataset: {standardized_path}")
    
    return standardized_path


def h5ad_data_bytes(path: str | Path) -> int:
    """Bytes the data of the h5ad at ``path`` occupies on disk, counting
    datasets reached through external links -- for a file written by
    :func:`standardize_dataset`, its source's matrices. The file's own size
    is only its metadata then, and sizing work from it underestimates by
    the whole matrix."""
    total = 0

    def add(_name: str, obj) -> None:
        nonlocal total
        if isinstance(obj, h5py.Dataset):
            total += obj.id.get_storage_size()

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


def _converted_file_bytes(path: str | Path) -> float:
    """Disk a whole-file conversion (:func:`convert_to_csr`,
    :func:`convert_to_csc`) needs: two copies of ``X``, every layer and
    ``raw/X``, uncompressed (as the converters write them) and read through
    a standardized file's links, which the converters write as data."""
    with h5py.File(path, "r") as f:
        keys = [key for key in ("X", "raw/X") if key in f] + [f"layers/{key}" for key in f.get("layers", {})]
    return 2.0 * float(sum(_matrix_shape_and_nbytes(Path(path), key)[1] for key in keys))


def _write_linked_h5ad(source: Path, dest: Path, *, obs: pd.DataFrame, var: pd.DataFrame, uns: dict) -> None:
    """Write an h5ad at ``dest`` with its own ``obs``, ``var`` and ``uns`` whose
    matrices -- ``X``, each layer, and ``raw/X`` -- are HDF5 external links
    into ``source``.

    Relabelling a dataset then costs its metadata, not a copy of its counts
    (hundreds of GB for a genome-wide screen, and a copy that a network
    filesystem has been seen to return short without raising). The links
    name ``source`` relative to ``dest``'s directory, which is where HDF5
    resolves them, so the pair can move together (an absolute path when no
    relative one exists, across Windows drives). Everything else is copied:
    a later write into the file -- a new layer, an ``obsm`` entry -- lands
    in ``dest``, never in ``source``. anndata and h5py read the links
    transparently; the file stays readable while ``source`` is where the link
    says.
    """
    ad.AnnData(obs=obs, var=var, uns=uns).write(dest)
    try:
        target = _os.path.relpath(_os.path.abspath(source), _os.path.abspath(Path(dest).parent))
    except ValueError:  # different drives on Windows: no relative path exists
        target = _os.path.abspath(source)
    # HDF5 accepts '/' on every platform, so the file reads the same anywhere.
    target = PurePath(target).as_posix()
    with h5py.File(source, "r") as src, h5py.File(dest, "r+") as out:
        for key in src:
            if key in ("obs", "var", "uns"):
                continue
            if key in out:
                del out[key]
            if key == "X":
                out["X"] = h5py.ExternalLink(target, "/X")
            elif key in ("layers", "raw"):
                group = out.create_group(key)
                for name, value in src[key].attrs.items():
                    group.attrs[name] = value
                for name in src[key]:
                    if key == "layers" or name == "X":
                        group[name] = h5py.ExternalLink(target, f"/{key}/{name}")
                    else:
                        src.copy(src[key][name], group, name)
            else:
                src.copy(src[key], out, key)


def _update_h5ad_dataframe(h5file: h5py.File, group_name: str, df: pd.DataFrame) -> None:
    """Update obs or var DataFrame in an h5ad file in-place.
    
    This function handles the anndata HDF5 format where DataFrames are stored
    as groups with individual columns as datasets.
    """
    if group_name not in h5file:
        return
    
    grp = h5file[group_name]
    
    # Update the index (stored as _index attribute or separate dataset)
    index_key = grp.attrs.get('_index', '_index')
    if isinstance(index_key, bytes):
        index_key = index_key.decode('utf-8')
    
    if index_key in grp:
        del grp[index_key]
    # Store index as variable-length strings
    index_vals = df.index.astype(str).values
    grp.create_dataset(index_key, data=index_vals.astype('O'), dtype=h5py.special_dtype(vlen=str))
    
    # Update column names (stored as 'column-order' attribute)
    col_names = list(df.columns)
    # HDF5 attributes don't support object dtype; encode strings as bytes
    grp.attrs['column-order'] = np.array([c.encode('utf-8') for c in col_names])
    
    # Update each column
    for col in df.columns:
        if col in grp:
            del grp[col]
        
        col_data = df[col]
        
        # Handle categorical columns
        if hasattr(col_data, 'cat'):
            # Store as categorical (anndata format)
            cat_grp = grp.create_group(col)
            cat_grp.attrs['encoding-type'] = 'categorical'
            cat_grp.attrs['encoding-version'] = '0.2.0'
            cat_grp.attrs['ordered'] = col_data.cat.ordered  # Required for anndata
            
            # Store categories
            categories = col_data.cat.categories.astype(str).values
            cat_grp.create_dataset('categories', data=categories.astype('O'), 
                                   dtype=h5py.special_dtype(vlen=str))
            
            # Store codes
            cat_grp.create_dataset('codes', data=col_data.cat.codes.values)
        elif pd.api.types.is_numeric_dtype(col_data):
            # Numeric column (includes bool).
            grp.create_dataset(col, data=col_data.values)
        else:
            # String-like column: plain object, numpy fixed-width str/bytes,
            # or any pandas string dtype (StringDtype, pandas>=3's default
            # "str" dtype) -- store as variable-length strings.
            str_vals = col_data.astype(str).values
            grp.create_dataset(col, data=str_vals.astype('O'),
                               dtype=h5py.special_dtype(vlen=str))


def needs_sorting_for_nbglm(
    path: str | Path,
    perturbation_column: str = "perturbation",
    *,
    min_cells: int = 360_000,
    min_perturbations: int = 100,
    contiguity_threshold: float = 0.5,
) -> bool:
    """Check if a dataset would benefit from sorting by perturbation for NB-GLM.
    
    Large datasets with scattered cells benefit from having cells sorted
    by perturbation label, as this enables contiguous I/O reads instead of
    random access. This is especially important when the data is stored on
    HDD (rotational disk).
    
    The default thresholds are based on I/O overhead analysis:
    - At ~100 IOPS (typical HDD), 360K cells = 1 hour of random I/O overhead
    - min_perturbations=100 ensures sufficient parallel workload to benefit
    - contiguity_threshold=0.5 catches scattered datasets
    
    Parameters
    ----------
    path
        Path to h5ad file.
    perturbation_column
        Column in obs containing perturbation labels.
    min_cells
        Minimum number of cells for sorting to be recommended.
        Default: 360,000 (~1 hour of random I/O on HDD at 100 IOPS).
    min_perturbations
        Minimum number of perturbations for sorting to be recommended.
    contiguity_threshold
        If average contiguity is below this threshold, sorting is recommended.
        Contiguity is the fraction of a perturbation's cells that are in a
        contiguous block (1.0 = perfectly contiguous, 0.0 = completely scattered).
    
    Returns
    -------
    bool
        True if sorting is recommended, False otherwise.
    """
    backed = read_backed(path)
    try:
        # A sorted file passes the contiguity check below.
        n_cells = backed.n_obs
        
        # Check cell count threshold
        if n_cells < min_cells:
            logger.debug(f"Dataset has {n_cells:,} cells < {min_cells:,}, sorting not needed")
            return False
        
        # Get perturbation labels
        if perturbation_column not in backed.obs.columns:
            logger.warning(f"Perturbation column '{perturbation_column}' not found")
            return False
        
        labels = backed.obs[perturbation_column].astype(str).to_numpy()
        unique_labels = np.unique(labels)
        n_perts = len(unique_labels)
        if len(contiguous_ranges(labels)) == n_perts:  # already sorted: one exact pass
            logger.debug(f"Dataset is already sorted by '{perturbation_column}'")
            return False
        
        # Check perturbation count threshold
        if n_perts < min_perturbations:
            logger.debug(f"Dataset has {n_perts} perturbations < {min_perturbations}, sorting not needed")
            return False
        
        # Sample perturbations to estimate contiguity
        sample_perts = unique_labels[:min(20, n_perts)]
        total_contiguity = 0.0
        
        for pert in sample_perts:
            indices = np.where(labels == pert)[0]
            if len(indices) < 2:
                total_contiguity += 1.0
                continue
            span = indices.max() - indices.min() + 1
            contiguity = len(indices) / span
            total_contiguity += contiguity
        
        avg_contiguity = total_contiguity / len(sample_perts)
        
        if avg_contiguity >= contiguity_threshold:
            logger.debug(f"Dataset contiguity {avg_contiguity:.1%} >= {contiguity_threshold:.1%}, sorting not needed")
            return False
        
        logger.info(
            f"Dataset would benefit from sorting: {n_cells:,} cells, {n_perts} perturbations, "
            f"contiguity {avg_contiguity:.1%} < {contiguity_threshold:.1%}"
        )
        return True
        
    finally:
        backed.file.close()


def perturbation_sort_order(labels: np.ndarray, control_label: str) -> np.ndarray:
    """The row order of :func:`sort_by_perturbation`: the controls first, then
    each label in alphabetical order, cells of a label in their original order."""
    labels = np.asarray(labels).astype(str)
    order = [control_label] + sorted(set(labels.tolist()) - {control_label})
    keys = pd.Categorical(labels, categories=order).codes
    return np.argsort(keys, kind="stable")


_SORTING_KEYS = ("original_path", "sorted_by", "control_label", "timestamp")


def sorting_metadata(*, perturbation_column: str, control_label: str, original_path: Path) -> dict:
    """``uns["sorting_metadata"]`` of a file whose cells are in perturbation
    order (controls first): the column, the control and the source. Where
    each label's rows are is read off ``obs``
    (:func:`~crispyx._core.grouping.contiguous_ranges`), not stored."""
    import datetime

    return {
        "original_path": str(original_path),
        "sorted_by": perturbation_column,
        "control_label": control_label,
        "timestamp": datetime.datetime.now().isoformat(),
    }


def filtered_sorting_metadata(uns: Mapping, obs: pd.DataFrame) -> dict:
    """``uns`` of a file whose rows are a subset of a source with ``uns``,
    in the source's order: a filter keeps a sorted file sorted, so its
    ``sorting_metadata`` is kept unless the kept cells' labels in ``obs`` are
    no longer contiguous (a label dropped from between two runs of another)."""
    uns = dict(uns)
    metadata = uns.pop("sorting_metadata", None)
    if metadata is None:
        return uns
    column = metadata.get("sorted_by")
    if column in obs.columns:
        labels = label_strings(obs[column])
        if len(contiguous_ranges(labels)) == len(pd.unique(labels)):
            # Only the stamp's own keys: a source sorted by an earlier release
            # also has its row map, in the source's row positions.
            uns["sorting_metadata"] = {key: metadata[key] for key in _SORTING_KEYS if key in metadata}
    return uns


def sort_by_perturbation(
    path: str | Path,
    perturbation_column: str = "perturbation",
    control_label: str | None = None,
    *,
    output_path: str | Path | None = None,
    chunk_size: int = 4096,
    memory_limit_gb: float | None = None,
    force: bool = False,
    verbose: int | bool = True,
) -> Path:
    """Sort cells by perturbation label for contiguous I/O access.
    
    Creates a new h5ad file with cells reordered so that all cells from each
    perturbation are contiguous. Control cells are placed first, followed by
    each perturbation group in alphabetical order. This enables efficient
    sequential reads when processing perturbations in parallel.
    
    The function works in streaming mode to handle datasets larger than memory.
    Sorting information is stored in uns['sorting_metadata'].
    
    Parameters
    ----------
    path
        Path to input h5ad file.
    perturbation_column
        Column in obs containing perturbation labels.
    control_label
        Label for control cells. If None, auto-detected from common patterns.
    output_path
        Path for output sorted file. If None, appends '_sorted' to input name.
    chunk_size
        Rows (or, from a CSC source, columns) read per chunk.
    memory_limit_gb
        Bounds the sorted rows held before they are written: half of it
        (``None``: of the memory available). A larger output is written in
        row bands, each reading the source once more; for a sparse source
        where page cache counts against the memory limit (a Slurm job), the
        source is instead read once and the later bands spilled to disk.
    force
        If True, recreate sorted file even if it already exists.
    verbose
        Print the file being written, or the existing copy reused.

    Returns
    -------
    Path
        Path to the sorted h5ad file.
    
    Examples
    --------
    >>> sorted_path = sort_by_perturbation(
    ...     "data/large_dataset.h5ad",
    ...     perturbation_column="perturbation",
    ...     control_label="control",
    ... )
    >>> # sorted_path is now "data/large_dataset_sorted.h5ad"
    
    Notes
    -----
    The sorted file records in uns['sorting_metadata'] the column it is
    sorted by (``sorted_by``), the ``control_label``, the
    ``original_path`` and a ``timestamp``. Each perturbation's rows are not
    stored: readers find them from ``obs`` in one pass over the labels.

    For sparse inputs the output is always written in CSR format, since sorting
    benefits row-wise (per-perturbation) access patterns used by NB-GLM. CSC
    files used by Wilcoxon do not need perturbation sorting.

    Every layer is sorted the same way, a dense one kept dense and a sparse
    one written as CSR; ``obsm`` and ``obsp`` follow the cells' new order
    and ``varm``/``varp`` are copied. A source ``.raw`` is not copied, with
    a warning, as in :func:`write_filtered_subset`.
    """
    name = "sort_by_perturbation"
    path = Path(path)
    
    # Determine output path
    if output_path is None:
        output_path = path.parent / f"{path.stem}_sorted.h5ad"
    else:
        output_path = Path(output_path)
    _refuse_overwriting_input([path], output_path)

    # Reuse an existing sorted copy only when it was made from this exact
    # source: a copy of an older version of the input would silently feed
    # its cells to every analysis that sorts first.
    fingerprint = run_fingerprint(
        path, params={"perturbation_column": perturbation_column, "control_label": control_label},
    )
    if output_path.exists() and not force:
        reason = reuse_mismatch(output_path, "sorted", fingerprint)
        if reason is None:
            _messages.vprint(verbose, name, f"reusing the perturbation-sorted copy {output_path}")
            return output_path
        logger.info(f"Not reusing sorted file {output_path}: {reason}")
    
    logger.info(f"Sorting dataset by perturbation: {path}")
    
    # Read metadata
    backed = read_backed(path)
    try:
        n_cells = backed.n_obs
        n_genes = backed.n_vars
        
        # Get perturbation labels
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' not found. "
                f"Available: {list(backed.obs.columns)}"
            )
        
        labels = backed.obs[perturbation_column].astype(str).to_numpy()
        
        # Detect control label if not specified
        if control_label is None:
            control_label = resolve_control_label(labels, None)
        
        sort_indices = perturbation_sort_order(labels, control_label)
        label_order = [control_label] + sorted(set(labels) - {control_label})
        obs, var = backed.obs.copy(), backed.var.copy()
        uns = dict(backed.uns)
        # Everything but the matrices, in the sorted order: obsm and obsp are
        # held in memory (small beside X), as write_filtered_subset holds them.
        slots = {slot: dict(getattr(backed, slot)) for slot in ("obsm", "varm", "obsp", "varp")}
        matrices = ["X", *(f"layers/{key}" for key in backed.layers.keys() if key is not None)]
        has_raw = "raw" in backed.file._file
    finally:
        backed.file.close()
    del backed
    shell = ad.AnnData(obs=obs, var=var, **slots)[sort_indices].copy()
    shell.obs = obs.iloc[sort_indices]  # subsetting the AnnData would drop unused categories
    del slots
    if has_raw:
        _messages.warn(
            name,
            "source AnnData has a `.raw` layer; it is not copied to the sorted output. "
            "Regenerate it from the source file separately if you need it.",
        )

    uns["sorting_metadata"] = sorting_metadata(
        perturbation_column=perturbation_column, control_label=control_label, original_path=path,
    )
    uns[_PROVENANCE_KEY] = stamp("sorted", fingerprint)
    shell.uns = uns
    
    # Create output file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    warn_if_disk_space_low(
        1.1 * float(h5ad_data_bytes(path)), output_path,
        context="sort_by_perturbation",
    )

    _messages.print_saving(verbose, name, output_path)

    # Written under a partial name: the provenance lands before the matrix,
    # so a run killed midway must not leave a file that passes for a
    # finished copy.
    with _replace_on_success(output_path) as partial:
        shell.write(partial)
        for key in matrices:
            with h5py.File(path, "r") as handle:
                is_dense = isinstance(handle[key], h5py.Dataset)
            writer = _write_sorted_dense if is_dense else _write_sorted_sparse
            writer(path, partial, key, sort_indices, chunk_size, memory_limit_gb=memory_limit_gb,
                   fn_name=name, verbose=verbose)
    
    _messages.print_done(
        verbose, name,
        f"{n_cells:,} cells reordered into {len(label_order)} contiguous groups (the controls first)",
    )
    return output_path


def _write_sorted_dense(
    source_path: Path,
    output_path: Path,
    key: str,
    sort_indices: np.ndarray,
    chunk_size: int,
    *,
    memory_limit_gb: float | None,
    fn_name: str,
    verbose: int | bool,
) -> None:
    """Write the rows of the dense matrix ``key`` of the source in the order
    ``sort_indices``, at ``key`` of the h5ad ``output_path``.

    As for a sparse source, the output rows are split into bands that fit
    half of ``memory_limit_gb``, and each band is filled from one sequential
    pass over the source, every row bound for it copied to its place, then
    written at once.
    """
    with h5py.File(source_path, "r") as handle:
        dtype = handle[key].dtype
        n_cells, n_genes = handle[key].shape
    dest = np.empty(n_cells, dtype=np.int64)
    dest[sort_indices] = np.arange(n_cells)
    bands = _contiguous_bands(
        np.full(n_cells, n_genes, dtype=np.int64), per_item_bytes=dtype.itemsize,
        budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, fn_name),
    )
    if len(bands) > 1:
        _messages.vprint(
            verbose, fn_name,
            f"the sorted matrix needs {format_bytes(n_cells * n_genes * dtype.itemsize)}; "
            f"writing it in {len(bands)} row bands, one sequential pass over the source each",
        )
    with h5py.File(source_path, "r") as src, h5py.File(output_path, "r+") as out:
        x_in = src[key]
        if key in out:
            del out[key]
        x_out = out.create_dataset(key, shape=(n_cells, n_genes), dtype=dtype,
                                   chunks=(max(1, min(chunk_size, n_cells)), n_genes) if n_cells else None)
        x_out.attrs["encoding-type"] = "array"
        x_out.attrs["encoding-version"] = "0.2.0"
        evict = _EvictEvery(output_path, source_path)
        n_chunks = -(-n_cells // chunk_size)
        label = fn_name if key == "X" else f"{fn_name} ({key})"
        with _create_progress_context(n_chunks * len(bands), label, verbose, unit="chunk") as pbar:
            for lo, hi in bands:
                band = np.empty((hi - lo, n_genes), dtype=dtype)
                for start in _releasing(range(0, n_cells, chunk_size)):
                    rows = dest[start:start + chunk_size]
                    inside = (rows >= lo) & (rows < hi)
                    if inside.any():
                        chunk = x_in[start:start + chunk_size]
                        band[rows[inside] - lo] = chunk[inside]
                        evict(chunk.nbytes)
                    pbar.update(1)
                x_out[lo:hi] = band
                evict(band.nbytes)
                del band


def _keyed_by_destination(chunks, dest: np.ndarray, axis: int, n_out: int):
    """The source's compressed chunks keyed by output row ``dest[row]``, for
    :func:`_transpose_in_bands` to place the rows in their new order: a CSR
    row chunk as :class:`_KeyedRows` (its rows copied whole, columns sorted),
    a CSC column chunk with its row indices replaced by output rows."""
    for major0, chunk in chunks:
        if axis == 0:
            if not chunk.has_sorted_indices:
                chunk = chunk.sorted_indices()
            yield major0, _KeyedRows(dest[major0:major0 + chunk.shape[0]], chunk)
        else:
            yield major0, sp.csc_matrix((chunk.data, dest[chunk.indices], chunk.indptr), shape=(n_out, chunk.shape[1]))


def _write_sorted_sparse(
    source_path: Path,
    output_path: Path,
    key: str,
    sort_indices: np.ndarray,
    chunk_size: int,
    *,
    memory_limit_gb: float | None,
    fn_name: str,
    verbose: int | bool,
) -> None:
    """Write the rows of the sparse matrix ``key`` of the source in the order
    ``sort_indices``, as CSR, at ``key`` of the h5ad ``output_path``.

    The output's row pointers follow from the source's row lengths, so every
    row's place is known before any value is read. The rows are then placed
    by :func:`_transpose_in_bands`, reading the source in its own order: in
    one pass when the sorted matrix fits half of ``memory_limit_gb``, else
    in row bands, one pass each or, where page cache counts against the
    memory limit, one pass spilling the later bands to disk, as the format
    converters do. Gathering each output chunk's scattered rows instead read
    a compressed source many times over.
    """
    with h5py.File(source_path, "r") as handle:
        group = handle[key]
        encoding = group.attrs.get("encoding-type")
        encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
        value_dtype = group["data"].dtype
        n_cells, n_genes = (int(n) for n in group.attrs["shape"])
        source_indptr = group["indptr"][...] if encoding == "csr_matrix" else None
    axis = 0 if encoding == "csr_matrix" else 1
    if axis == 0:
        row_nnz = np.diff(source_indptr)
    else:
        row_nnz = np.zeros(n_cells, dtype=np.int64)
        for _major0, chunk in _source_chunks(source_path, 1, chunk_size, key):
            row_nnz += np.bincount(chunk.indices, minlength=n_cells)
    out_nnz = row_nnz[sort_indices]
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(out_nnz, out=indptr[1:])
    dest = np.empty(n_cells, dtype=np.int64)
    dest[sort_indices] = np.arange(n_cells)
    minor_dtype = np.dtype(np.int32)
    bands = _contiguous_bands(
        out_nnz, per_item_bytes=value_dtype.itemsize + minor_dtype.itemsize,
        budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, fn_name),
    )
    with h5py.File(output_path, "r+") as dest_file:
        _presized_sparse(
            dest_file, key, encoding="csr_matrix", shape=(n_cells, n_genes), indptr=indptr,
            total_nnz=int(indptr[-1]), value_dtype=value_dtype, index_dtype=minor_dtype,
        )
    _transpose_in_bands(
        output_path, output_path, source_path=source_path,
        chunks=lambda: _keyed_by_destination(_source_chunks(source_path, axis, chunk_size, key), dest, axis, n_cells),
        n_chunks=-(-(n_cells if axis == 0 else n_genes) // chunk_size), bands=bands, indptr=indptr,
        value_dtype=value_dtype, minor_dtype=minor_dtype, fn_name=fn_name, band_kind="row", verbose=verbose,
        group=key, label=fn_name if key == "X" else f"{fn_name} ({key})",
    )


# =============================================================================
# Feature 1 — Backed metadata helpers (load/write obs and var without X)
# =============================================================================

def _decode_h5_str_array(arr: np.ndarray) -> np.ndarray:
    """Decode a byte/object string array to Python ``str`` values."""
    if arr.dtype.kind in ("S", "O"):
        return np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else x for x in arr]
        )
    return arr


def _read_h5_1d(item: "h5py.Dataset | h5py.Group") -> np.ndarray:
    """Read a 1-D AnnData element as a decoded numpy array.

    Handles plain datasets as well as the ``nullable-string-array`` /
    ``nullable-integer`` / ``nullable-boolean`` group encodings, where the data
    lives in a ``values`` dataset alongside a boolean ``mask``. anndata >= 0.13
    uses these group encodings by default for pandas >= 3.0 string/nullable
    columns and index, whereas older versions wrote flat datasets.
    """
    if isinstance(item, h5py.Group):
        if "values" not in item:
            raise TypeError(
                "Cannot read HDF5 group with encoding "
                f"{str(item.attrs.get('encoding-type', ''))!r} as a 1-D array."
            )
        values = _decode_h5_str_array(item["values"][()])
        if "mask" in item:
            mask = np.asarray(item["mask"][()], dtype=bool)
            if mask.any():
                values = values.astype(object)
                values[mask] = None
        return values
    return _decode_h5_str_array(item[()])


def _h5_index_length(grp: "h5py.Group") -> int:
    """Return the number of rows in an AnnData obs/var group.

    Resolves the index element (honouring the ``_index`` attribute) and reads
    its length, handling both flat datasets and ``nullable-*`` group encodings
    (where ``len(group)`` would incorrectly count the ``values``/``mask``
    members rather than the rows).
    """
    _idx_raw = grp.attrs.get("_index", "_index")
    index_key = _idx_raw.decode("utf-8") if isinstance(_idx_raw, bytes) else str(_idx_raw)
    item = grp[index_key]
    if isinstance(item, h5py.Group):
        return int(item["values"].shape[0])
    return int(item.shape[0])


def load_obs(path: str | Path) -> pd.DataFrame:
    """Load the obs metadata table from an h5ad file without reading X.

    Parameters
    ----------
    path
        Path to the h5ad file.

    Returns
    -------
    pd.DataFrame
        Full obs DataFrame in memory.
    """
    _finish_interrupted_swaps(path)
    with h5py.File(Path(path), "r") as f:
        name = _finish_dataframe_swap(f, "obs")
        if name not in f:
            raise KeyError("h5ad file has no 'obs' group.")
        return read_elem(f[name])


def load_var(path: str | Path) -> pd.DataFrame:
    """Load the var metadata table from an h5ad file without reading X.

    Parameters
    ----------
    path
        Path to the h5ad file.

    Returns
    -------
    pd.DataFrame
        Full var DataFrame in memory.
    """
    _finish_interrupted_swaps(path)
    with h5py.File(Path(path), "r") as f:
        name = _finish_dataframe_swap(f, "var")
        if name not in f:
            raise KeyError("h5ad file has no 'var' group.")
        return read_elem(f[name])


def write_obs(path: str | Path, df: pd.DataFrame) -> None:
    """Overwrite the obs metadata table in an h5ad file without touching X.

    Parameters
    ----------
    path
        Path to the h5ad file (modified in-place). A :class:`crispyx.AnnData`
        that has the file open is closed first and reopens on its next
        access; any other open handle on it must be closed by the caller.
    df
        New obs DataFrame. Must have the same number of rows as the existing
        obs table. Index values are written as cell barcodes.

    Raises
    ------
    ValueError
        If the DataFrame length does not match the existing n_obs.
    OSError
        If an h5py file or a backed anndata object holds the file open.
    """
    _replace_dataframe(Path(path), "obs", df, unit="cells")


def write_var(path: str | Path, df: pd.DataFrame) -> None:
    """Overwrite the var metadata table in an h5ad file without touching X.

    Parameters
    ----------
    path
        Path to the h5ad file (modified in-place); open handles are treated
        as in :func:`write_obs`.
    df
        New var DataFrame. Must have the same number of rows as the existing
        var table.

    Raises
    ------
    ValueError
        If the DataFrame length does not match the existing n_vars.
    OSError
        If an h5py file or a backed anndata object holds the file open.
    """
    _replace_dataframe(Path(path), "var", df, unit="genes")


def write_obs_columns(path: str | Path, columns: "Mapping[str, np.ndarray | pd.Series | Sequence]") -> None:
    """Write or overwrite the named obs columns of an h5ad file, leaving the
    other columns, the index and ``X`` untouched.

    :func:`write_obs` rewrites the whole table, and HDF5 does not reuse the
    space the old one held, so every call grows the file by the table's
    size. This writes only the named columns: the time and the growth
    follow those columns, not the table. Each column is written beside the
    old one and swapped in by renames; after a kill mid-way the next
    crispyx read or write finishes or undoes the swap. A file that cannot
    then be opened for writing and lacks a column the swap had moved aside
    is refused with an error saying so, rather than read without it.

    Parameters
    ----------
    path
        Path to the h5ad file (modified in place); open handles are treated
        as in :func:`write_obs`.
    columns
        Column name to values, one per cell. A pandas Series must carry the
        file's obs index (checked); text with fewer distinct values than
        cells is stored as categorical, as :func:`write_obs` stores it.
        The index column cannot be written here: use :func:`write_obs`.

    Raises
    ------
    ValueError
        If a column's length differs from n_obs, a Series' index from the
        file's, or a name is the index's.
    OSError
        If an h5py file or a backed anndata object holds the file open.
    """
    _write_dataframe_columns(Path(path), "obs", columns, unit="cells")


def write_var_columns(path: str | Path, columns: "Mapping[str, np.ndarray | pd.Series | Sequence]") -> None:
    """:func:`write_obs_columns` for var: write or overwrite the named var
    columns, one value per gene, leaving everything else untouched."""
    _write_dataframe_columns(Path(path), "var", columns, unit="genes")


def rename_obs_categories(path: str | Path, column: str, mapping: "Mapping[str, str]") -> None:
    """Rename categories of a categorical obs column in place.

    Only the column's list of categories is rewritten, so this takes
    milliseconds whatever the number of cells. A mapping that gives two
    categories the same name merges them, which rewrites the column's codes
    too (one small integer per cell, still not the table). Categories not in
    ``mapping`` keep their names; the column's order and ``ordered`` flag
    are kept.

    Parameters
    ----------
    path
        Path to the h5ad file (modified in place); open handles are treated
        as in :func:`write_obs`.
    column
        A categorical obs column.
    mapping
        Old category name to new name.

    Raises
    ------
    KeyError
        If the column is missing, or a key of ``mapping`` is not one of its
        categories.
    TypeError
        If the column is not categorical, or its categories are not text
        (numbers renamed to text would leave a column of mixed types).
    """
    path = Path(path)
    with _open_to_rewrite(path, "obs") as f:
        group = f[_finish_dataframe_swap(f, "obs")]
        if column not in group:
            raise KeyError(f"obs has no column {column!r}.")
        element = group[column]
        if _attr_str(element.attrs, "encoding-type") != "categorical":
            raise TypeError(f"obs[{column!r}] is not categorical.")
        categories = np.asarray(read_elem(element["categories"]))
        if categories.dtype.kind not in "OUT" or not all(isinstance(c, str) for c in categories):
            raise TypeError(
                f"obs[{column!r}] has {categories.dtype} categories; rename_obs_categories renames text "
                "categories (write the relabelled column with write_obs_columns)."
            )
        categories = categories.astype(str)
        unknown = sorted(set(mapping) - set(categories))
        if unknown:
            raise KeyError(f"obs[{column!r}] has no categories {unknown}.")
        renamed = np.array([mapping.get(c, c) for c in categories], dtype=object)
        names, first = np.unique(renamed, return_index=True)
        if names.size == renamed.size:
            _swap_member(element, "categories", renamed.astype(str))
            return
        # Merged: the new categories in the order they first occur, codes remapped.
        order = names[np.argsort(first)]
        lookup = np.searchsorted(names, renamed)  # old code -> position in names
        new_code = np.empty(names.size, dtype=np.int64)
        new_code[np.argsort(first)] = np.arange(names.size)
        recode = new_code[lookup]
        codes = element["codes"][()]
        merged = pd.Categorical.from_codes(
            np.where(codes < 0, -1, recode[np.clip(codes, 0, None)]), categories=order,
            ordered=bool(element.attrs.get("ordered", False)),
        )
        _write_columns(f, group, {column: merged}, unit="cells")


def _close_wrappers_on(path: Path) -> None:
    """Close every crispyx :class:`AnnData` wrapper on the file at ``path``
    before it is rewritten in place: HDF5 will not open a file for writing
    that this process holds open for reading, and a wrapper that has shown
    its ``obs`` or ``var`` keeps that table. A wrapper reopens, and reads
    its tables again, on its next access. Other handles (h5py, a backed
    anndata object) are the caller's to close."""
    with _WRAPPERS_LOCK:
        wrappers = list(_WRAPPERS)
    for wrapper in wrappers:
        held = wrapper._held
        if held is None:
            continue
        try:
            same = _os.path.samefile(held, path)
        except OSError:
            same = False
        if same:
            wrapper.close()


@contextmanager
def _open_to_rewrite(path: Path, key: str) -> Iterator[h5py.File]:
    """The h5ad at ``path`` opened for writing, its crispyx wrappers closed
    first, with a message naming the handle to close when another holds it."""
    _close_wrappers_on(path)
    try:
        handle = h5py.File(path, "r+")
    except OSError as error:
        if "already open" not in str(error):
            raise
        raise OSError(
            f"{path} is open elsewhere in this process (an h5py file or a backed anndata object holds it), "
            f"so its {key} table could not be rewritten ({error}); close that handle first."
        ) from error
    with handle as f:
        yield f


def _attr_str(attrs, name: str, default: str = "") -> str:
    value = attrs.get(name, default)
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _column_order(group: h5py.Group) -> list[str]:
    return [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in group.attrs.get("column-order", [])]


def _write_dataframe_columns(path: Path, key: str, columns, *, unit: str) -> None:
    """:func:`write_obs_columns` / :func:`write_var_columns`."""
    with _open_to_rewrite(path, key) as f:
        _write_columns(f, f[_finish_dataframe_swap(f, key)], columns, unit=unit)


def _write_columns(f: h5py.File, group: h5py.Group, columns, *, unit: str) -> None:
    """Write ``columns`` into the dataframe ``group`` of the open file ``f``,
    each by :func:`_swap_member`; new names are added to ``column-order``."""
    n_rows = _h5_index_length(group)
    index_name = _attr_str(group.attrs, "_index", "_index")
    index = None
    frame = {}
    for name, values in columns.items():
        if name == index_name or name == "_index":
            raise ValueError(f"{name!r} is the table's index; replace the table with write_obs/write_var instead.")
        if isinstance(values, pd.Series):
            if index is None:
                index = pd.Index(np.asarray(read_elem(group[index_name])).astype(str))
            if not values.index.astype(str).equals(index):
                raise ValueError(f"column {name!r}: the Series' index is not the file's; align it first.")
            values = values.array
        if len(values) != n_rows:
            raise ValueError(f"column {name!r} has {len(values)} values but the file has {n_rows} {unit}.")
        frame[name] = values
    holder = pd.DataFrame(frame, index=pd.RangeIndex(n_rows).astype(str))  # AnnData warns on any other
    # As AnnData.write: text with fewer distinct values than rows becomes categorical.
    ad.AnnData(obs=holder).strings_to_categoricals(holder)
    order = _column_order(group)
    for name, series in holder.items():
        # ._values: the array behind the column, as anndata's dataframe writer writes it
        _swap_member(group, name, series._values, order=order)


def _swap_member(group: h5py.Group, name: str, value, *, order: "list[str] | None" = None) -> None:
    """Write ``value`` as ``group[name]`` by anndata and swap it in by renames.

    The new element is written in :data:`_SWAP_SCRATCH` at the file's root,
    its destination in an attribute, and moved into ``group`` once whole:
    anndata (0.13.5 on) adds an element written into a dataframe group to
    its ``column-order``, a temporary name included. A dataframe's ``order``
    (its column order) gets ``name`` before the move, so
    :func:`_finish_member_swaps` can tell a whole new element from one cut
    off while written."""
    f = group.file
    old = f"{name}{_SWAP_OLD}"
    if old in group:
        del group[old]
    scratch = f.require_group(_SWAP_SCRATCH)
    tmp = f"{len(scratch)}"
    while tmp in scratch:
        tmp += "_"
    try:
        write_elem(scratch, tmp, value)
        scratch[tmp].attrs[_SWAP_TARGET] = f"{group.name}/{name}"
    except BaseException:
        if tmp in scratch:
            del scratch[tmp]
        raise
    if name in group:
        group.move(name, old)
    if order is not None and name not in order:
        order.append(name)
        group.attrs["column-order"] = order
    f.move(scratch[tmp].name, f"{group.name}/{name}")
    del group[name].attrs[_SWAP_TARGET]
    if old in group:
        del group[old]
    if not len(scratch):
        del f[_SWAP_SCRATCH]


def _members_required(group: h5py.Group) -> set[str]:
    """The members a dataframe (its columns) or categorical (codes and
    categories) group must hold."""
    if _attr_str(group.attrs, "encoding-type") == "categorical":
        return {"codes", "categories"}
    return set(_column_order(group))


def _finish_member_swaps(f: h5py.File) -> None:
    """Complete or undo :func:`_swap_member` calls a kill interrupted, in a
    file open for writing. A new element whose destination is missing and
    required (a listed column, a categorical's codes or categories) was
    whole and takes its place; any other one was cut off while written and
    is removed. Then an old element the swap had moved aside is removed, or
    moved back where nothing replaced it."""
    if _SWAP_SCRATCH in f:
        scratch = f[_SWAP_SCRATCH]
        for k in list(scratch):
            target = _attr_str(scratch[k].attrs, _SWAP_TARGET)
            parent_path, _, name = target.rpartition("/")
            parent = f.get(parent_path) if target else None
            if isinstance(parent, h5py.Group) and name not in parent and name in _members_required(parent):
                f.move(scratch[k].name, target)
                del parent[name].attrs[_SWAP_TARGET]
            else:
                del scratch[k]
        del f[_SWAP_SCRATCH]
    for key in ("obs", "var"):
        if key in f:
            _restore_old_members(f[key])


def _restore_old_members(group: h5py.Group) -> None:
    for k in [k for k in group if k.endswith(_SWAP_OLD)]:
        name = k[: -len(_SWAP_OLD)]
        if name in group:
            del group[k]
        else:
            group.move(k, name)  # the swap stopped before its new element was moved in
    for member in group.values():
        if isinstance(member, h5py.Group) and _attr_str(member.attrs, "encoding-type") == "categorical":
            _restore_old_members(member)


# The root group :func:`_swap_member` writes new elements in, and the
# attribute naming each one's destination.
_SWAP_SCRATCH, _SWAP_TARGET = ".crispyx_swap", "crispyx-swap-target"


def _replace_dataframe(path: Path, key: str, df: pd.DataFrame, *, unit: str) -> None:
    """Replace the ``obs`` or ``var`` table of the h5ad at ``path`` in place.

    The new table is encoded by anndata beside the old one and swapped in by
    renames. HDF5 cannot rename over an existing name, so a kill between the
    two renames leaves the new table under a temporary name; the next crispyx
    read or write of the file finishes the swap (see
    :func:`_finish_interrupted_swaps`), after which anndata reads it too. Resumable runs rely on this: they
    rewrite ``obs`` of a work file they may be killed in.
    """
    with _open_to_rewrite(path, key) as f:
        _swap_dataframe(f, key, df, unit=unit)


def _swap_dataframe(f: h5py.File, key: str, df: pd.DataFrame, *, unit: str) -> None:
    """:func:`_replace_dataframe` on the open, writable file ``f``, for a
    call that writes the table with its other results in one session."""
    _finish_dataframe_swap(f, key)
    n_rows = _h5_index_length(f[key])
    if len(df) != n_rows:
        raise ValueError(f"DataFrame has {len(df)} rows but the file has {n_rows} {unit}.")
    new, old = f"{key}{_SWAP_NEW}", f"{key}{_SWAP_OLD}"
    # Text columns with missing values become categoricals, as
    # AnnData.write stores them; h5ad has no other encoding for them.
    holder = ad.AnnData(obs=df) if key == "obs" else ad.AnnData(var=df)
    holder.strings_to_categoricals()
    try:
        write_elem(f, new, getattr(holder, key))
    except BaseException:
        if new in f:
            del f[new]
        raise
    f.move(key, old)
    f.move(new, key)
    del f[old]


# Names a table takes while :func:`_replace_dataframe` swaps it.
_SWAP_NEW, _SWAP_OLD = ".__new__", ".__old__"


def _table_name(f: h5py.File, key: str) -> str:
    """The name ``key``'s table is under in a file opened read-only, where an
    interrupted swap cannot be finished (see :func:`_finish_dataframe_swap`);
    ``key`` for any slot other than ``obs`` and ``var``."""
    return _finish_dataframe_swap(f, key) if key in ("obs", "var") else key


def _has_member_leftovers(f: h5py.File) -> bool:
    """Whether a :func:`_swap_member` left an element behind: a new one in
    :data:`_SWAP_SCRATCH`, or an old one in a table or categorical column."""
    if _SWAP_SCRATCH in f:
        return True
    for key in ("obs", "var"):
        for k, member in (f[key].items() if key in f else ()):
            if k.endswith(_SWAP_OLD):
                return True
            if isinstance(member, h5py.Group) and any(m.endswith(_SWAP_OLD) for m in member):
                return True
    return False


def _finish_interrupted_swaps(path: str | Path) -> None:
    """Finish any :func:`_replace_dataframe` of ``path``'s ``obs`` or ``var``
    that was interrupted, so the file reads as an h5ad again -- also to
    anndata. Readers call this before opening the file; a file that cannot
    be opened for writing is left as it is, and read through
    :func:`_table_name`."""
    with h5py.File(path, "r") as f:
        pending = any(
            f"{key}{suffix}" in f for key in ("obs", "var") for suffix in (_SWAP_NEW, _SWAP_OLD)
        ) or _has_member_leftovers(f)
    if not pending:
        return
    try:
        with h5py.File(path, "r+") as f:
            for key in ("obs", "var"):
                _finish_dataframe_swap(f, key)
        return
    except OSError as error:
        reason = error
    with h5py.File(path, "r") as f:
        missing = _missing_members(f)
    if missing:
        raise OSError(
            f"{path}: a column write was interrupted and left {', '.join(missing)} aside; crispyx finishes "
            f"it on the next read that can open the file for writing, which failed here ({reason})."
        )


def _missing_members(f: h5py.File) -> list[str]:
    """The members an interrupted :func:`_swap_member` left out of a table
    read as it is: listed columns, or a categorical's codes or categories."""
    missing = []
    for key in ("obs", "var"):
        name = _table_name(f, key)
        if name not in f:
            continue
        group = f[name]
        for column in _members_required(group):
            if column not in group:
                missing.append(f"{key}[{column!r}]")
            elif _attr_str(group[column].attrs, "encoding-type") == "categorical":
                missing += [f"{key}[{column!r}].{m}" for m in _members_required(group[column]) - set(group[column])]
    return missing


def _finish_dataframe_swap(f: h5py.File, key: str) -> str:
    """Complete or undo a :func:`_replace_dataframe` that was interrupted,
    and return the name holding the table. Killed between its two moves, the
    swap left a complete new table and no ``key``: it takes ``key``'s place.
    Anything else the swap left behind is removed. A file opened read-only
    is left as it is, and the name of the table to read is returned."""
    new, old = f"{key}{_SWAP_NEW}", f"{key}{_SWAP_OLD}"
    if f.file.mode == "r":
        return key if key in f or new not in f else new
    if new in f or old in f:
        if key not in f:
            f.move(new, key)
        for leftover in (new, old):
            if leftover in f:
                del f[leftover]
    if key in ("obs", "var"):
        _finish_member_swaps(f)  # and the columns write_obs_columns was swapping in
    return key


# =============================================================================
# Feature 2 — Gene name standardisation
# =============================================================================

def standardise_gene_names(
    path: str | Path,
    *,
    column: str | None = None,
    strip_version: bool = True,
    normalise_mt_prefix: bool = True,
    lookup_symbols: bool = False,
    species: str = "human",
    unmapped_action: Literal["keep", "error", "warn"] = "warn",
    inplace: bool = True,
) -> "pd.Series | None":
    """Standardise gene identifiers in the var metadata table.

    Applies a deterministic normalisation pipeline:

    1. Strip Ensembl version suffixes (``ENSG00000123.4`` → ``ENSG00000123``).
    2. Normalise ``mt-`` prefix to ``MT-`` (human mitochondrial convention).
    3. Optionally resolve Ensembl IDs to HGNC symbols via ``mygene``
       (requires ``pip install mygene``). A ``tqdm`` progress bar is shown
       during batched lookups.

    Parameters
    ----------
    path
        Path to the h5ad file.
    column
        var column to normalise. ``None`` normalises the index (var_names).
    strip_version
        Strip ``".N"`` Ensembl version suffixes.
    normalise_mt_prefix
        Convert lower-case ``mt-`` prefix to ``MT-``.
    lookup_symbols
        If True, query ``mygene`` to map Ensembl IDs → gene symbols.
    species
        Species string passed to ``mygene`` (default ``"human"``).
    unmapped_action
        What to do for IDs not found by mygene: ``"keep"`` leaves them
        unchanged, ``"warn"`` emits a warning, ``"error"`` raises.
    inplace
        If True, write the result back to the file and return ``None``.
        If False, return a Series without modifying the file.

    Returns
    -------
    pd.Series or None
        Normalised gene names when ``inplace=False``, else ``None``.
    """
    path = Path(path)
    df = load_var(path)

    if column is None:
        names = pd.Series(df.index.astype(str).to_numpy(), name="_index")
    else:
        if column not in df.columns:
            raise KeyError(
                f"Column '{column}' not found in var. "
                f"Available: {list(df.columns)}"
            )
        names = df[column].astype(str).copy()

    # Step 1: strip Ensembl version suffix
    if strip_version:
        names = names.str.replace(r"\.\d+$", "", regex=True)

    # Step 2: normalise mt- prefix
    if normalise_mt_prefix:
        names = names.str.replace(r"^mt-", "MT-", regex=True)

    # Step 3: optional online lookup via mygene
    if lookup_symbols:
        try:
            import mygene  # type: ignore[import]
        except ImportError:
            raise ImportError(
                "The 'mygene' package is required for online symbol lookup. "
                "Install it with: pip install mygene"
            )
        mg = mygene.MyGeneInfo()
        unique_ids = names.unique().tolist()
        symbol_map: dict[str, str] = {}
        batch_size = 1000
        batches = list(range(0, len(unique_ids), batch_size))
        try:
            from tqdm import tqdm as _tqdm  # type: ignore[import]
            it = _tqdm(batches, desc="mygene lookup", unit="batch")
        except ImportError:
            it = iter(batches)
        for start in it:
            batch = unique_ids[start : start + batch_size]
            hits = mg.querymany(
                batch,
                scopes="ensembl.gene,symbol",
                fields="symbol",
                species=species,
                verbose=False,
                as_dataframe=False,
            )
            for hit in hits:
                query_id = hit.get("query", "")
                symbol = hit.get("symbol", "")
                if symbol and not hit.get("notfound", False):
                    symbol_map[query_id] = symbol
        unmapped = [i for i in unique_ids if i not in symbol_map]
        if unmapped:
            msg = f"{len(unmapped)} gene IDs could not be mapped to symbols."
            if unmapped_action == "error":
                raise ValueError(msg + f" First 10: {unmapped[:10]}")
            elif unmapped_action == "warn":
                logger.warning("%s They will be left unchanged.", msg)
        names = names.map(lambda x: symbol_map.get(x, x))

    if not inplace:
        return names

    if column is None:
        df.index = pd.Index(names.to_numpy(), name=df.index.name)
    else:
        df[column] = names.to_numpy()

    write_var(path, df)
    return None


# =============================================================================
# Feature 3 — Perturbation label normalisation
# =============================================================================

_DEFAULT_CONTROL_ALIASES: frozenset[str] = frozenset({
    "ntc", "non-targeting", "non_targeting", "nontarget", "non-target",
    "non_target", "control", "ctrl", "scramble", "scrambled",
    "non-targeting control", "non-targeting-control",
})


def normalise_perturbation_labels(
    path: str | Path,
    column: str,
    *,
    strip_prefixes: list[str] | None = None,
    strip_suffixes: list[str] | None = None,
    strip_suffix_regex: str | None = None,
    target_pattern: str | None = None,
    control_aliases: list[str] | None = None,
    canonical_control: str = "NTC",
    inplace: bool = True,
) -> "pd.Series | None":
    """Normalise perturbation labels stored in an obs column.

    Applies transformations in order:

    1. Strip specified prefixes via vectorised ``pd.Series.str.replace``.
    2. Strip specified suffixes via vectorised ``pd.Series.str.replace``.
    3. Apply a custom regex substitution (``strip_suffix_regex``).
    4. Replace each label that matches ``target_pattern`` by its one capture
       group, the target gene; labels that do not match are left as they are.
    5. Map known control aliases to ``canonical_control``.

    Guide names put the target gene first and the rest after a separator
    (``NKX2-5_-_172659581.23-P1P2``, ``sgHLA-B-2``, ``HLA_B_GTGGGAGCCTGG...``),
    so a pattern anchored on the *rest* keeps the gene whole; splitting at the
    first separator truncates ``NKX2-5`` to ``NKX2`` and merges ``HLA-A`` and
    ``HLA-B`` into one ``HLA``. Write the pattern for the library's grammar,
    e.g. ``r"^(.+?)_[+-]_\\d+"`` for hCRISPRi-v2 names or
    ``r"^(.+)_[ACGT]{18,25}$"`` for ``GENE_spacer`` names, and check the
    result with :func:`crispyx.qc.check_perturbation_data`.

    Parameters
    ----------
    path
        Path to the h5ad file.
    column
        obs column containing perturbation labels.
    strip_prefixes
        List of prefix strings to remove (e.g. ``["sg-", "sg"]``).
    strip_suffixes
        List of suffix strings to remove (e.g. ``["_KO", "_KD", "_P1P2"]``).
    strip_suffix_regex
        A Python regex applied via ``pd.Series.str.replace`` after
        prefix/suffix stripping.
    target_pattern
        A Python regex with exactly one capture group. A label that matches
        (``re.search``) becomes the group's text; one that does not is left
        unchanged, so control names pass through to step 5.
    control_aliases
        Additional strings (case-insensitive) treated as control labels.
        The built-in aliases (``ntc``, ``ctrl``, ``scramble``, …) are always
        included.
    canonical_control
        Canonical control label substituted for all matched aliases.
    inplace
        If True, write result back and return ``None``.
        If False, return a Series without modifying the file.

    Returns
    -------
    pd.Series or None
        Normalised labels when ``inplace=False``, else ``None``.
    """
    path = Path(path)
    df = load_obs(path)

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in obs. "
            f"Available: {list(df.columns)}"
        )
    labels = df[column].astype(str)

    # Step 1: strip prefixes (vectorised)
    if strip_prefixes:
        for prefix in strip_prefixes:
            labels = labels.str.replace(
                "^" + _re.escape(prefix), "", regex=True
            )

    # Step 2: strip suffixes (vectorised)
    if strip_suffixes:
        for suffix in strip_suffixes:
            labels = labels.str.replace(
                _re.escape(suffix) + "$", "", regex=True
            )

    # Step 3: custom regex substitution (vectorised)
    if strip_suffix_regex:
        labels = labels.str.replace(strip_suffix_regex, "", regex=True)

    # Step 4: the target gene out of a guide name
    if target_pattern is not None:
        if _re.compile(target_pattern).groups != 1:
            raise ValueError("target_pattern must have exactly one capture group, the target gene")
        target = labels.str.extract(target_pattern, expand=False)
        labels = labels.where(target.isna(), target)

    # Step 5: unify control labels
    all_aliases = set(_DEFAULT_CONTROL_ALIASES)
    if control_aliases:
        all_aliases.update(a.lower() for a in control_aliases)
    is_control = labels.str.lower().isin(all_aliases)
    labels = labels.where(~is_control, other=canonical_control)

    if not inplace:
        return labels

    categorical = isinstance(df[column].dtype, pd.CategoricalDtype)
    write_obs_columns(path, {column: pd.Categorical(labels.to_numpy()) if categorical else labels.to_numpy()})
    return None


# =============================================================================
# Feature 4 — Auto-detection of metadata columns
# =============================================================================

_PERTURBATION_COL_ALIASES: frozenset[str] = frozenset({
    "perturbation", "gene", "gene_target", "condition",
    "guide_identity", "target_gene_name", "gene_name", "sgrna",
    "guide", "guide_id", "sgrna_name", "target",
})

_GENE_SYMBOL_COL_ALIASES: frozenset[str] = frozenset({
    "gene_symbols", "gene_name", "gene", "symbol",
    "hgnc_symbol", "gene_symbol", "feature_name",
})

#: Columns named for identifiers, which are never the symbol column
#: whatever their values look like (``E1``, ``LOC101``, ``FBgn0000008``).
_GENE_ID_COL_ALIASES: frozenset[str] = frozenset({
    "gene_ids", "gene_id", "ensembl_id", "ensembl_gene_id", "feature_id", "feature_ids", "id", "ids",
})

_CTRL_TERMS: frozenset[str] = frozenset({
    "ctrl", "control", "nontarget", "non-target", "non_target",
    "ntc", "scramble", "scrambled",
})


def detect_perturbation_column(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    control_label: str | None = None,
    min_unique: int = 2,
    verbose: int | bool = True,
) -> str | None:
    """Heuristically identify the obs column containing perturbation labels.

    Scoring:

    * +3 if column name matches known aliases (``perturbation``,
      ``gene_target``, …).
    * +2 if dtype is categorical or object.
    * +1 if unique-value count is in [``min_unique``, 5000].
    * +2 if at least one value matches a known control synonym or
      ``control_label`` when provided.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.data.AnnData`, or path to h5ad file.
    control_label
        Known control label; boosts the score for columns containing it.
    min_unique
        Minimum number of unique values required for the +1 bonus.
    verbose
        Log the detected column name.

    Returns
    -------
    str or None
        Column name with the highest score, or ``None`` if no column scores
        above zero.
    """
    path = resolve_data_path(adata)
    obs = load_obs(path)

    scores: dict[str, int] = {}
    for col in obs.columns:
        score = 0
        if col.lower() in _PERTURBATION_COL_ALIASES:
            score += 3
        dtype = obs[col].dtype
        if isinstance(dtype, pd.CategoricalDtype) or dtype == object:
            score += 2
        try:
            n_unique = int(obs[col].nunique())
        except Exception:
            n_unique = 0
        if min_unique <= n_unique <= 5000:
            score += 1
        lower_vals = obs[col].astype(str).str.lower()
        if control_label is not None:
            if (lower_vals == control_label.lower()).any():
                score += 2
        else:
            if lower_vals.isin(_CTRL_TERMS).any():
                score += 2
        scores[col] = score

    if not scores:
        return None
    best_col, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score <= 0:
        return None
    if verbose:
        logger.info(
            "Detected perturbation column: '%s' (score=%d).", best_col, best_score
        )
    _messages.vprint(
        verbose, "detect_perturbation_column", f"Detected '{best_col}' (score={best_score})",
    )
    return best_col


def detect_gene_symbol_column(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    verbose: int | bool = True,
) -> str | None:
    """Heuristically identify the var column containing gene symbols.

    Only a text column can hold gene names, and unless it is named for them
    (``gene_symbols``, ``symbol``, …) its values must be mostly distinct: a
    numeric or boolean column (``n_cells``, ``highly_variable``) and a label
    many genes share (``feature_types``, a chromosome) are not candidates.
    Nor is a column named for identifiers (``gene_ids``, ``feature_id``, …):
    only Ensembl IDs can be told from symbols by their values. Missing
    values do not count against a column.

    Scoring of the candidates:

    * +3 if column name matches known aliases (``gene_symbols``, ``symbol``, …).
    * +2 if values pass :func:`_validate_gene_symbols` without error.
    * +1 if values do **not** start with Ensembl prefixes.

    Returns ``None`` when no column qualifies, which signals that
    ``var_names`` should be used as a fallback.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.data.AnnData`, or path to h5ad file.
    verbose
        Log the detected column name.

    Returns
    -------
    str or None
    """
    path = resolve_data_path(adata)
    var = load_var(path)

    ensembl_3 = frozenset(p[:3].upper() for p in ENSEMBL_PREFIXES)
    scores: dict[str, int] = {}
    for col in var.columns:
        named = col.lower() in _GENE_SYMBOL_COL_ALIASES
        present = var[col].dropna()
        if (
            pd.api.types.is_numeric_dtype(var[col].dtype)
            or col.lower() in _GENE_ID_COL_ALIASES
            or (not named and present.nunique() <= len(present) / 2)
        ):
            continue
        score = 0
        if named:
            score += 3
        try:
            _validate_gene_symbols(var[col].astype(str))
            score += 2
        except ValueError:
            pass
        prefixes = var[col].astype(str).str.upper().str.slice(0, 3)
        if not prefixes.isin(ensembl_3).any():
            score += 1
        scores[col] = score

    if not scores:
        return None
    best_col, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score <= 0:
        return None
    if verbose:
        logger.info(
            "Detected gene symbol column: '%s' (score=%d).", best_col, best_score
        )
    _messages.vprint(
        verbose, "detect_gene_symbol_column", f"Detected '{best_col}' (score={best_score})",
    )
    return best_col


def infer_columns(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    control_label: str | None = None,
    verbose: int | bool = True,
) -> dict[str, str | None]:
    """Detect perturbation and gene-symbol columns in a single call.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.data.AnnData`, or path to h5ad file.
    control_label
        Known control label forwarded to :func:`detect_perturbation_column`.
    verbose
        Log detected column names.

    Returns
    -------
    dict
        ``{"perturbation_column": ..., "gene_name_column": ...}`` where each
        value is the detected column name or ``None``.
    """
    return {
        "perturbation_column": detect_perturbation_column(
            adata, control_label=control_label, verbose=verbose
        ),
        "gene_name_column": detect_gene_symbol_column(adata, verbose=verbose),
    }


# =============================================================================
# Feature 5 — Overlap analysis utilities
# =============================================================================

@dataclass
class OverlapResult:
    """Pairwise overlap statistics between named sets.

    Attributes
    ----------
    count_matrix
        (n_sets × n_sets) DataFrame of pairwise intersection sizes.
    jaccard_matrix
        (n_sets × n_sets) DataFrame of Jaccard similarity coefficients.
    set_sizes
        Series of sizes for each input set.
    """

    count_matrix: pd.DataFrame
    jaccard_matrix: pd.DataFrame
    set_sizes: pd.Series


def compute_overlap(
    sets_dict: dict[str, "set | list"],
    *,
    metric: Literal["count", "jaccard", "both"] = "both",
) -> OverlapResult:
    """Compute pairwise overlap statistics between named sets.

    Parameters
    ----------
    sets_dict
        Mapping of name → set (or list, converted to set).
    metric
        Which matrices to populate: ``"count"``, ``"jaccard"``, or
        ``"both"`` (default).

    Returns
    -------
    OverlapResult
        Object with ``count_matrix``, ``jaccard_matrix``, and ``set_sizes``.

    Examples
    --------
    >>> result = cx.tl.compute_overlap({
    ...     "dataset_A": {"BRCA1", "TP53", "EGFR"},
    ...     "dataset_B": {"TP53", "KRAS"},
    ... })
    >>> result.jaccard_matrix
    """
    names = list(sets_dict.keys())
    sets: dict[str, set] = {k: set(v) for k, v in sets_dict.items()}
    n = len(names)

    count_arr = np.zeros((n, n), dtype=np.int64)
    jaccard_arr = np.zeros((n, n), dtype=np.float64)

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            inter = len(sets[name_i] & sets[name_j])
            if metric in ("count", "both"):
                count_arr[i, j] = inter
            if metric in ("jaccard", "both"):
                union = len(sets[name_i] | sets[name_j])
                jaccard_arr[i, j] = inter / union if union > 0 else 0.0

    sizes = pd.Series({k: len(v) for k, v in sets.items()}, name="set_size")
    return OverlapResult(
        count_matrix=pd.DataFrame(count_arr, index=names, columns=names),
        jaccard_matrix=pd.DataFrame(jaccard_arr, index=names, columns=names),
        set_sizes=sizes,
    )
