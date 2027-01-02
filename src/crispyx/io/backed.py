"""The backed :class:`AnnData` and the paths a call reads and writes: input resolution, output naming,
in-memory inputs, gene-symbol and control-label checks."""

from __future__ import annotations

import functools
import inspect
import logging
import os as _os
import weakref
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset

from .._core import messages as _messages
from .._core.budget import (
    _EvictEvery,
    warn_if_disk_space_low,
)
from .._core.grouping import UNLABELLED
from .files import scratch
from .h5 import (
    _MISSING,
    _WRAPPERS,
    _WRAPPERS_LOCK,
    _copy_extra_slots,
    _copy_h5_object,
    _element_format,
    _finish_interrupted_swaps,
    _H5Slots,
    _read_h5ad_element,
    _table_name,
)

logger = logging.getLogger(__name__)

ENSEMBL_PREFIXES = ("ENS", "FBgn", "YAL", "YBL", "YCL", "YDL", "YEL", "YFL", "YGL", "YHL", "YIL", "YJL", "YKL", "YLL", "YML", "YNL", "YOL", "YPL", "YQL", "YRL", "YSL", "YTL", "YUL", "YVL", "YWL", "YXL")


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
        # The names alone: the backed AnnData would read every entry, and
        # obsm, varm, obsp and varp, to list them.
        path = self._parent._reading()
        _finish_interrupted_swaps(path)
        with h5py.File(path, "r") as handle:
            return list(handle["uns"]) if "uns" in handle else []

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


class _FileAt:
    """An object that reads the file at ``path`` when it is used: the file
    the path named when the object was made, whatever the working directory
    is by then."""

    def _name_file(self, path: str | Path) -> None:
        self._given = Path(path)
        self._absolute = _os.path.abspath(path)

    @property
    def path(self) -> Path:
        """The file: the path as given while that names it, so that messages
        keep the caller's shape, else the absolute one."""
        return self._given if _os.path.abspath(self._given) == self._absolute else Path(self._absolute)

    def __getstate__(self) -> dict:
        """A pickle names the file by ``path``, from wherever it is loaded."""
        state = {key: value for key, value in self.__dict__.items() if key != "_absolute"}
        return {**state, "_given": self.path}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._name_file(self._given)


class AnnData(_FileAt):
    """An ``.h5ad`` file, opened when first read: what crispyx's functions
    return, and take as well as a path.

    ``obs``, ``var`` and ``uns`` read only their own element, never ``X``;
    ``backed`` is the file as a backed :class:`anndata.AnnData`, ``X`` and
    the layers left on disk; ``to_memory()`` reads it all. ``close()``
    releases the file, which a later read opens again.

    Parameters
    ----------
    path
        The ``.h5ad`` file.
    mode
        ``"r"`` to read, ``"r+"`` to write through ``backed`` as well.
    """

    def __init__(self, path: str | Path, *, mode: str = "r") -> None:
        self._name_file(path)
        self._mode = mode
        self._backed: ad.AnnData | None = None
        # The absolute path of the file this wrapper holds an open handle or
        # a table of, None while it holds nothing.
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
            self._held = self._absolute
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
        _ = self.backed  # the property opens the file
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
        self._name_file(state["path"])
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


def _write_with_layers(adata: ad.AnnData) -> None:
    """Make ``adata``'s ``write_h5ad`` and ``copy`` read its layers first:
    anndata closes the file they are on before it writes them, and into that
    same file deletes them before that. It deletes ``raw`` there too, which
    it can read from nowhere else, so that is refused.

    Set on the object, as anndata picks an element's writer by its exact
    class, and through a weak reference, so that dropping the object still
    closes its file at once."""
    held = weakref.ref(adata)

    def ready(filename: "str | Path | None") -> ad.AnnData:
        self = held()
        if self is None:
            raise ReferenceError("keep what read_backed returns in a variable to write it")
        if self.isbacked:
            own = filename is None or (_os.path.exists(filename) and _os.path.samefile(filename, self.filename))
            if own and self.raw is not None:
                raise ValueError(
                    f"{self.filename} holds raw, which anndata deletes as it writes a backed object into its own file. "
                    "Write to another file, or change obs, var or a layer in place (cx.write_obs, cx.write_var, h5py)."
                )
            for key in list(self.layers):
                layer = None if key is None else self.layers[key]  # None: X, to anndata 0.14
                if isinstance(layer, h5py.Dataset):
                    self.layers[key] = layer[()]
                elif hasattr(layer, "to_memory"):  # a sparse_dataset
                    self.layers[key] = layer.to_memory()
        return self

    def write_h5ad(filename: "str | Path | None" = None, *args, **kwargs) -> None:
        ad.AnnData.write_h5ad(ready(filename), filename, *args, **kwargs)

    def copy(filename: "str | Path | None" = None) -> ad.AnnData:
        return ad.AnnData.copy(held() if filename is None else ready(filename), filename)

    adata.write_h5ad = adata.write = write_h5ad
    adata.copy = copy


def read_backed(path: str | Path, mode: Literal["r", "r+"] = "r") -> ad.AnnData:
    """Open an ``.h5ad`` file in backed mode, its matrices left on disk.

    ``X`` and every layer stay on disk and are read only as they are
    sliced; ``obs``, ``var``, ``uns``, ``obsm``, ``varm``, ``obsp``,
    ``varp`` and ``.raw``'s ``var`` are read into memory. This is
    ``anndata.read_h5ad(path, backed=mode)`` except for the layers, which
    anndata reads into memory in full -- each as large as ``X``; writing
    the object (``write_h5ad``, ``copy(filename)``) reads them too. Writing
    it into its own file raises when the file has ``raw``, which anndata
    would delete.

    Close the file with ``adata.file.close()``; the layers, like ``X``,
    cannot be read after that. ``adata.to_memory()`` loads everything.

    Parameters
    ----------
    path
        The ``.h5ad`` file.
    mode
        ``"r"`` to read, ``"r+"`` to write through the handle as well.

    Returns
    -------
    anndata.AnnData
        Backed on ``path``.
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
    try:
        layers = adata.file["layers"] if "layers" in adata.file._file else {}
        for key in layers:
            adata.layers[key] = _lazy_matrix(layers[key])
        if len(layers) or adata.raw is not None:
            _write_with_layers(adata)
    except BaseException:  # a layer that does not fit (its obs or var lost, say): leave no handle open
        adata.file.close()
        raise
    return adata


def _rows_as_slice(rows: np.ndarray, n_rows: int) -> "slice | np.ndarray":
    """``rows`` of a matrix of ``n_rows`` as a slice when they are
    consecutive ascending indices of its rows, else as given: ``[-1, 0]``
    (the last row, then the first) is no slice, and rows past the last raise
    when indexed, where a slice would stop short. A slice of a backed CSR
    matrix is one read of its ``data`` and ``indices``; an index array
    (anndata's ``get_compressed_vectors``) is two or three reads per row,
    minutes of overhead over a million cells."""
    rows = np.asarray(rows)
    if (rows.ndim == 1 and rows.size and rows.dtype.kind in "iu" and rows[0] >= 0 and rows[-1] < n_rows
            and bool((np.diff(rows) == 1).all())):
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return rows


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
        evict = _EvictEvery(dest, read=[source_path])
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
    ValueError
        If data is a view of a backed AnnData.
    FileNotFoundError
        If require_exists is True and the path does not exist.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.resolve_data_path("screen.h5ad")
    >>> cx.resolve_data_path(cx.AnnData("screen.h5ad"))  # the file it holds
    """
    if isinstance(data, (str, Path)):
        result = Path(data)
    elif isinstance(data, AnnData):
        result = data.path
    elif isinstance(data, ad.AnnData):
        filename = getattr(data, "filename", None)
        if filename and data.is_view:
            raise ValueError(
                "This AnnData is a view of a backed one, but crispyx streams the whole file: the cells and genes "
                "left out would be used too. Write the subset first with crispyx.write_filtered_subset, or pass "
                "view.to_memory() where the function takes an AnnData in memory."
            )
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


def _check_results_writable(path: Path, partial: Path | None, name: str, alternative: str) -> None:
    """Fail before a call's passes, not after them, when its results could
    not be written to ``path``: HDF5 opens a file for writing only if no
    other handle has it open -- in this process, or, with file locking on
    (HDF5's default), another -- and the results' ``partial`` file, if any,
    goes beside it. ``alternative`` says how to get the results in memory."""
    if not _os.access(path, _os.W_OK):
        raise PermissionError(f"{path} is not writable, so {name} could not store its results; {alternative}.")
    try:
        h5py.File(path, "r+").close()
    except OSError as err:
        raise _results_open_elsewhere(path, err, name, alternative) from err
    if partial is None:
        return
    try:
        partial.touch()
        partial.unlink()
    except OSError as err:
        raise PermissionError(
            f"{name} cannot create its scratch file beside {path} ({err.strerror or err}); {alternative}."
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

    The object is written to a scratch ``.h5ad`` in a new directory
    (:func:`~crispyx.io.files.scratch`), ``fn`` streams that file, and the directory --
    with anything ``fn`` derives beside its input, such as ``nb_glm_test``'s
    sorted copy -- is removed when ``fn`` returns or raises, or by a later
    run's sweep after a kill. Paths and backed AnnData pass through
    unchanged.

    An output is named after its input file by default, so with in-memory
    input ``output_path`` is required, unless ``output_required=False`` says
    ``fn`` writes nothing without one (a ``data_name``, which names a file
    beside the input, still needs one);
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
        output_path = given.get("output_path")
        if output_path is None and (needs_output or given.get("data_name")):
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
        fallback = Path(output_path).parent if output_path is not None else Path(".")
        with scratch(name, fallback, nbytes=required, directory=True, verbose=given.get("verbose", False)) as folder:
            path = folder / "input.h5ad"
            warn_if_disk_space_low(required, path, context=name)
            data.write_h5ad(path)
            return fn(path, *args, **kwargs)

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
) -> Path:
    """Construct an informative output path for an intermediate ``.h5ad`` file.

    Output names follow the pattern ``{stem}_cx_{suffix}.h5ad`` where *stem*
    is the input file's stem (or ``data_name`` when provided; a ``data_name``
    that already ends with ``_cx_{suffix}`` is the name as it is).  The ``_cx_``
    token sits between the input identity and the processing step so that:

    * filenames sort naturally by input first, then by operation;
    * the producing tool is unambiguously marked without cluttering the start
      of the filename.

    When ``output_path`` is provided it is returned directly, bypassing all
    name computation.  This lets callers enforce an exact output filename.
    Either way, a path that is the input file itself raises ``ValueError``.
    """
    resolved = _compose_output_path(
        input_path, suffix=suffix, data_name=data_name,
        output_path=output_path,
    )
    _refuse_overwriting_input([input_path], resolved)
    return resolved


def _compose_output_path(
    input_path: str | Path,
    *,
    suffix: str,
    data_name: str | None,
    output_path: str | Path | None,
) -> Path:
    if output_path is not None:
        return Path(output_path)

    input_path = Path(input_path)
    parent = input_path.parent

    if data_name:
        cx_suffix = f"_cx_{suffix}"
        base = data_name if data_name.endswith(cx_suffix) else f"{data_name}{cx_suffix}"
        return parent / f"{base}.h5ad"

    stem = input_path.stem
    if not stem:
        logger.warning(
            "resolve_output_path: input_path %r has no stem; "
            "output will be '_cx_%s.h5ad'",
            str(input_path),
            suffix,
        )
    return parent / f"{stem}_cx_{suffix}.h5ad"


def ensure_gene_symbol_column(
    adata: ad.AnnData | ad._core.anndata.AnnDataMixin,
    gene_name_column: str | None,
) -> pd.Index:
    """The genes' symbols, checked to look like symbols rather than Ensembl IDs.

    Parameters
    ----------
    adata
        An AnnData, in memory or backed.
    gene_name_column
        The ``var`` column of symbols; ``var_names`` when ``None``, or when it
        is ``"gene_symbols"`` and absent. Another absent column raises
        :class:`KeyError`.

    Returns
    -------
    pandas.Index
        One symbol per gene, as strings; a gene without one keeps its
        ``var_name``. Raises :class:`ValueError` when most start like Ensembl
        IDs, or there are none.
    """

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
    names = pd.Index(raw_names, dtype=object)  # not categorical: a var_name is no category
    names = names.where(names.notna(), adata.var_names).astype(str)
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
    ``control_label``. Missing labels are not considered.
    """

    if control_label is not None:
        return str(control_label)

    labels = pd.Index(pd.unique(pd.Index(labels)))  # each label once: what follows is per label
    index = pd.Index(pd.unique(labels[labels.notna()].astype(str))).drop(UNLABELLED, errors="ignore")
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
    """Open an ``.h5ad`` file on disk, print a preview, and return a read-only view.

    Nothing of ``X`` or the layers is read; the preview is the AnnData's
    summary and the first rows of ``obs`` and ``var``.

    Parameters
    ----------
    path
        The ``.h5ad`` file.
    n_obs, n_vars
        Rows of ``obs`` and ``var`` printed; none when 0.

    Returns
    -------
    crispyx.AnnData
        The file, opened read-only; every crispyx function takes it.

    Examples
    --------
    >>> import crispyx as cx
    >>> adata = cx.read_h5ad_ondisk("screen.h5ad")
    >>> adata.obs["perturbation"].value_counts().head()
    """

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
