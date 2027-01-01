"""Low-level HDF5 access to an ``.h5ad``: element formats, the ``obs``/``var`` tables and their columns,
slots copied between files, and table swaps a later read finishes after a kill."""

from __future__ import annotations

import os as _os
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, write_elem

from .._core.budget import (
    _EvictEvery,
)

if TYPE_CHECKING:
    from .backed import AnnData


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


#: Every live wrapper, so a function that rewrites a file in place can close
#: this process's own read handles on it and drop the tables they cached
#: (:func:`_close_wrappers_on`).
_WRAPPERS: "weakref.WeakSet[AnnData]" = weakref.WeakSet()
#: Held to add a wrapper and to list them: a set cannot be listed while
#: another thread adds to it.
_WRAPPERS_LOCK = threading.Lock()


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
    linked = _EvictEvery(read=[obj.file.filename])  # the file read, when a link leads out of the source
    for start in range(0, obj.shape[0], step):
        block = obj[start:start + step]
        out[start:start + step] = block
        evict(block.nbytes)
        linked(block.nbytes)


def _repoint_references(src: h5py.File, dest: h5py.File) -> None:
    """Point the object references copied from ``src`` into ``dest`` at
    ``dest``'s own objects. anndata 0.7 names a categorical column's
    categories by such a reference in its attributes, which reaches nothing
    from another file."""
    def repoint(name: str, obj: h5py.HLObject) -> None:
        for key, value in obj.attrs.items():
            if type(value) is h5py.Reference and value and name in dest and key in dest[name].attrs:
                target = obj.file[value].name
                if target in dest:
                    dest[name].attrs.modify(key, dest[target].ref)

    src.visititems(repoint)


def _axis_rows(value: Any, *selections: np.ndarray | None) -> Any:
    """The rows of an ``obsm``/``varm`` entry that each selection in turn (a
    mask or positions; ``None``: all) keeps, in the entry's own kind: a
    DataFrame, a sparse matrix or an array."""
    if not isinstance(value, pd.DataFrame):
        value = value.tocsr() if sp.issparse(value) else np.asarray(value)
    for rows in selections:
        if rows is not None:
            value = value.iloc[rows] if isinstance(value, pd.DataFrame) else value[rows]
    return value


def _write_axis_entry(f: h5py.File, slot: str, key: str, value: Any) -> None:
    """``value`` as ``<slot>/<key>`` (``obsm`` or ``varm``)."""
    if isinstance(value, np.ndarray):
        (write_obsm_to_h5ad if slot == "obsm" else write_varm_to_h5ad)(f, key, value)
    else:
        write_elem(f.require_group(slot), key, value)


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
            _write_axis_entry(f, "obsm", key, _axis_rows(source.obsm[key], cell_mask, row_order))
        for key in varm_keys:
            _write_axis_entry(f, "varm", key, _axis_rows(source.varm[key], gene_mask))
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


# =============================================================================
# Backed metadata helpers (load/write obs and var without X)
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

    Examples
    --------
    >>> import crispyx as cx
    >>> obs = cx.load_obs("screen.h5ad")  # obs alone; X is not read
    >>> obs["perturbation"].value_counts()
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

    Examples
    --------
    >>> import crispyx as cx
    >>> obs = cx.load_obs("screen.h5ad")
    >>> obs["is_control"] = obs["perturbation"] == "control"
    >>> cx.write_obs("screen.h5ad", obs)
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
    """:func:`~crispyx.write_obs_columns` for var: write or overwrite the
    named var columns, one value per gene, leaving everything else untouched.

    Parameters
    ----------
    path
        The ``.h5ad`` file, changed in place.
    columns
        Column name to values, one per gene."""
    _write_dataframe_columns(Path(path), "var", columns, unit="genes")


def rename_obs_categories(path: str | Path, column: str, mapping: "Mapping[str, str]") -> None:
    """Rename categories of a categorical obs column in place.

    Only the column's list of categories is rewritten, so this takes
    milliseconds whatever the number of cells. A mapping that gives two
    categories the same name merges them, which rewrites the column's codes
    too (one small integer per cell, still not the table), and of the
    colours stored for them (``uns["<column>_colors"]``) the first is kept.
    Categories not in ``mapping`` keep their names; the column's order and ``ordered`` flag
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
        colours = f.get(f"uns/{column}_colors")
        if isinstance(colours, h5py.Dataset) and colours.shape and colours.shape[0] >= renamed.size:
            _swap_member(f["uns"], f"{column}_colors", np.asarray(read_elem(colours))[np.sort(first)])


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
        if not len(scratch):  # anndata cannot read a file with a root group it does not know
            del f[_SWAP_SCRATCH]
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
    file open for writing. A new element whose destination is missing, as
    the old one was moved aside or it is a listed column, was whole and
    takes its place; any other one may have been cut off while written and
    is removed. Then an old element the swap had moved aside is removed, or
    moved back where nothing replaced it."""
    if _SWAP_SCRATCH in f:
        scratch = f[_SWAP_SCRATCH]
        for k in list(scratch):
            target = _attr_str(scratch[k].attrs, _SWAP_TARGET)
            parent_path, _, name = target.rpartition("/")
            parent = f.get(parent_path) if target else None
            if isinstance(parent, h5py.Group) and name not in parent and (
                f"{name}{_SWAP_OLD}" in parent or name in _members_required(parent)
            ):
                f.move(scratch[k].name, target)
                del parent[name].attrs[_SWAP_TARGET]
            else:
                del scratch[k]
        del f[_SWAP_SCRATCH]
    for key in ("obs", "var", "obsm", "varm", "uns"):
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
        if isinstance(member, h5py.Group) and _attr_str(member.attrs, "encoding-type") in ("categorical", "dataframe"):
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
    _rename_dataframes(f, key, np.asarray(getattr(holder, key).index, dtype=object))
    del f[old]  # last: while it is there, _finish_dataframe_swap completes the renames


def _rename_dataframes(f: h5py.File, key: str, names: np.ndarray) -> None:
    """Give the DataFrames in ``obsm`` (``key`` ``"obs"``) or ``varm`` the
    row ``names`` of ``key``'s table, where theirs differ: they repeat them,
    and anndata 0.12 refuses a file whose copies disagree."""
    for entry in f.get(f"{key}m", {}).values():
        if _attr_str(entry.attrs, "encoding-type") == "dataframe":
            index = _attr_str(entry.attrs, "_index", "_index")
            if not np.array_equal(_read_h5_1d(entry[index]), names):
                _swap_member(entry, index, names)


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
        _finish_member_swaps(f)
        _rename_dataframes(f, key, _read_h5_1d(f[key][_attr_str(f[key].attrs, "_index", "_index")]))
        for leftover in (new, old):
            if leftover in f:
                del f[leftover]
    if key in ("obs", "var"):
        _finish_member_swaps(f)  # and the columns write_obs_columns was swapping in
    return key
