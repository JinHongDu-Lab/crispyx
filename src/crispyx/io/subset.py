"""Files derived from others by rows: subsets, concatenation, and sorting by perturbation."""

from __future__ import annotations

import functools
import logging
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from .._core import messages as _messages
from .._core.budget import (
    _EvictEvery,
    _releasing,
    _resolve_memory_limit_bytes,
    estimate_sparse_output_bytes,
    warn_if_disk_space_low,
)
from .._core.checkpoint import KEY as _PROVENANCE_KEY
from .._core.checkpoint import _create_progress_context, reusable, reuse_mismatch, run_fingerprint, stamp, without_stamp
from .._core.grouping import contiguous_ranges, label_strings
from .._core.messages import format_bytes
from .backed import (
    AnnData,
    _read_h5ad_metadata,
    _refuse_overwriting_input,
    read_backed,
    resolve_control_label,
    resolve_data_path,
)
from .convert import (
    _conversion_buffer_budget_bytes,
    _KeyedRows,
    _presized_sparse,
    _replace_on_success,
    _source_chunks,
    _transpose_in_bands,
    scratch_copy_bytes,
    stream_on_fast_axis,
)
from .files import _file_identity
from .h5 import (
    _attr_str,
    _copy_extra_slots,
    _element_format,
    _h5_index_length,
    _H5Slots,
    _table_name,
    load_obs,
)
from .stream import (
    _contiguous_bands,
    _ensure_csr,
    _extract_csr_components_dense,
    _RowSegment,
    _segment_blocks,
    _segment_row_nnz,
    calculate_optimal_chunk_size,
    chunk_starts,
    h5ad_data_bytes,
)

logger = logging.getLogger(__name__)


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
        estimate_sparse_output_bytes(total_nnz, value_itemsize=np.dtype(data_dtype).itemsize), output_path,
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
            evict = _EvictEvery(output_path, read={segment.source_path for segment in segments})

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
    with the selected rows in ``row_order``, as ``sort_by_perturbation``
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
            index = _table_index(f, axis)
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
    ``gene_mask``). ``uns`` is copied without the source's provenance stamp
    (``uns["crispyx"]``), which describes the source, not the subset, and
    with its ``sorting_metadata`` kept, trimmed or dropped as the subset's
    order requires. A source ``.raw`` is not copied — a warning is emitted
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
        full for every chunk; see ``stream_on_fast_axis``. A temporary
        CSR copy goes beside ``output_path``. Layers are streamed as stored.
    row_order
        The kept cells' order in the output, as positions among them (e.g.
        ``perturbation_sort_order`` of their labels); None keeps the
        source's order. ``X``, the layers, ``obs``, ``obsm`` and ``obsp``
        follow it, placed from passes over the source in its own order.
    memory_limit_gb
        With ``row_order``, bounds the reordered rows held before they are
        written (half of it; ``None``: of the memory available), as in
        ``sort_by_perturbation``.

    Examples
    --------
    >>> import numpy as np
    >>> import crispyx as cx
    >>> adata = cx.AnnData("screen.h5ad")
    >>> cells = (adata.obs["perturbation"] != "AMIGO3").to_numpy()  # every cell but AMIGO3's
    >>> genes = np.ones(len(adata.var), dtype=bool)
    >>> cx.write_filtered_subset("screen.h5ad", cell_mask=cells, gene_mask=genes, output_path="subset.h5ad")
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
    # groups that have at least one cell in the filtered subset, and their
    # stored colours with them.
    colours = {}
    for _col in obs.columns:
        if isinstance(obs[_col].dtype, pd.CategoricalDtype):
            before = obs[_col].cat.categories
            obs[_col] = obs[_col].cat.remove_unused_categories()
            stored = meta["uns"].get(f"{_col}_colors")
            if isinstance(stored, np.ndarray) and len(stored) == len(before):
                colours[f"{_col}_colors"] = stored[before.isin(obs[_col].cat.categories)]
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
    uns = without_stamp(uns) | colours  # the source's provenance is not this file's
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
        same = label_strings(a) == label_strings(b)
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
        re-reads in full for every chunk; see ``stream_on_fast_axis``.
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
            "uns": without_stamp(meta["uns"]),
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
        chunk_size = _concat_chunk_size(
            len(obs), len(genes), [len(meta["var_names"]) for meta in metas], memory_limit_gb,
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


def _table_index(f: h5py.File, axis: str) -> pd.Index:
    """``obs_names`` or ``var_names`` (``axis``) of the open h5ad ``f``, as
    text, read without the rest of the table."""
    group = f[_table_name(f, axis)]
    return pd.Index(np.asarray(read_elem(group[_attr_str(group.attrs, "_index", "_index")])).astype(str))


def _concat_chunk_size(n_cells: int, n_genes: int, widths: Sequence[int], memory_limit_gb: float | None) -> int:
    """Cells per streaming block of :func:`concat_h5ad`, for ``n_cells`` and
    ``n_genes`` out of files ``widths`` genes wide: a band is read at the
    width of its source, which can exceed the output's."""
    return calculate_optimal_chunk_size(
        n_cells, max(n_genes, *widths),
        available_memory_gb=_resolve_memory_limit_bytes(memory_limit_gb, "pp.concat_h5ad") / 1e9,
    )


def _estimate_shape_for_concat_h5ad(
    paths: Sequence[Path], *, join: str = "inner", chunk_size: int | None = None,
    memory_limit_gb: float | None = None, format_mismatch_policy: str = "auto", **_ignored,
) -> dict[str, float]:
    """What :func:`concat_h5ad` writes: ``X`` and each layer every file has,
    as CSR with int32 indices and its files' common value dtype, holding at
    most their stored values (``"output"``; the shared cells and the genes
    an inner join drops hold fewer); and the temporary CSR copy of a CSC
    file it converts (``"scratch"``), the largest one as each is removed
    before the next file is written."""
    paths = [Path(path) for path in paths]
    var_names, obs_names, matrices = [], [], []  # each file's names, and its matrices' stored values and dtype
    for path in paths:  # one file open at a time, as the call reads them
        with h5py.File(path, "r") as f:
            var_names.append(_table_index(f, "var"))
            obs_names.append(_table_index(f, "obs"))
            matrices.append({
                key: (int(e["data"].shape[0]), e["data"].dtype) if isinstance(e, h5py.Group) else (int(np.prod(e.shape)), e.dtype)
                for key in ("X", *(f"layers/{name}" for name in f.get("layers", {})))
                for e in (f[key],)
            })
    genes = functools.reduce(pd.Index.intersection if join == "inner" else pd.Index.union, var_names)
    n_cells = len(functools.reduce(pd.Index.union, obs_names))
    output = sum(
        estimate_sparse_output_bytes(
            sum(found[key][0] for found in matrices),
            value_itemsize=np.result_type(*(found[key][1] for found in matrices)).itemsize,
        )
        for key in set.intersection(*(set(found) for found in matrices))
    )
    if chunk_size is None:
        chunk_size = _concat_chunk_size(n_cells, len(genes), [len(names) for names in var_names], memory_limit_gb)
    copies = [
        copy for path in paths
        if (copy := scratch_copy_bytes(path, axis=0, policy=format_mismatch_policy, chunk_size=chunk_size)) is not None
    ]
    return {"output": output, **({"scratch": max(copies)} if copies else {})}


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
        
        labels = label_strings(backed.obs[perturbation_column])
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
    """The row order of ``sort_by_perturbation``: the controls first, then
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
            # Only the stamp's own keys: a row map would be in the source's row positions.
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
        A label that names no cell raises a :class:`ValueError` before
        anything is written.
    output_path
        Path for output sorted file. If None, appends '_sorted' to input name.
    chunk_size
        Rows (or, from a CSC source, columns) read per chunk. From a CSC
        source, fewer columns when that many would hold more non-zeros than
        their half of ``memory_limit_gb`` allows.
    memory_limit_gb
        Bounds the sorted rows held before they are written: half of it
        (``None``: of the memory available); from a CSC source, the columns
        read at a time take the other half. A larger output is written in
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

    # The labels first, from obs alone, for the control label that orders
    # the copy, found when not given: a copy is known by it, so a call naming
    # the label the default finds reuses the copy rather than writes it again
    # (which would also turn away every result computed from it, in
    # shrink_lfc's method='full'), and one that names no cell, a typo, writes
    # nothing. Read as the table, which anndata decodes in each layout it has
    # written since 0.7 (categorical codes, say), and through an interrupted
    # rewrite (load_obs); the matrices and embeddings are not read.
    table = load_obs(path)
    if perturbation_column not in table.columns:
        raise KeyError(f"Perturbation column '{perturbation_column}' not found. Available: {list(table.columns)}")
    labels = label_strings(table[perturbation_column])
    del table
    control_label = resolve_control_label(labels, control_label, verbose=verbose)
    if not (labels == control_label).any():
        raise ValueError(
            f"{name}: control_label {control_label!r} names no cell in obs column {perturbation_column!r}"
        )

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
    shell.obs, shell.var = obs.iloc[sort_indices], var  # subsetting the AnnData would drop unused categories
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
        _estimate_shape_for_sort_by_perturbation(path)["output"], output_path,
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
        evict = _EvictEvery(output_path, read=[source_path])
        n_chunks = -(-n_cells // chunk_size)
        label = fn_name if key == "X" else f"{fn_name} ({key})"
        with _create_progress_context(n_chunks * len(bands), label, verbose, unit="chunk") as pbar:
            for lo, hi in bands:
                band = np.empty((hi - lo, n_genes), dtype=dtype)
                for start in _releasing(chunk_starts(n_cells, chunk_size)):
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


def _columns_per_chunk(indptr: np.ndarray, chunk_size: int, *, per_entry_bytes: int, budget_bytes: float) -> int:
    """Columns of a CSC matrix with pointers ``indptr`` to read per chunk:
    ``chunk_size``, halved until no run of that many consecutive columns
    holds more non-zeros than ``budget_bytes`` takes at ``per_entry_bytes``
    each; at least one, which cannot be split."""
    max_entries = max(1, int(budget_bytes // per_entry_bytes))
    size = max(1, min(chunk_size, indptr.size - 1))
    while size > 1 and int(np.max(indptr[size:] - indptr[:-size])) > max_entries:
        size //= 2
    return size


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

    A CSC source is read ``chunk_size`` columns at a time, or fewer where
    that many hold more non-zeros than the other half of ``memory_limit_gb``
    takes (:func:`_columns_per_chunk`): a column holds up to one non-zero
    per cell.
    """
    with h5py.File(source_path, "r") as handle:
        group = handle[key]
        encoding = group.attrs.get("encoding-type")
        encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
        value_dtype = group["data"].dtype
        index_dtype = group["indices"].dtype
        n_cells, n_genes = (int(n) for n in group.attrs["shape"])
        source_indptr = group["indptr"][...]
    axis = 0 if encoding == "csr_matrix" else 1
    budget_bytes = _conversion_buffer_budget_bytes(memory_limit_gb, fn_name)
    if axis == 0:
        row_nnz = np.diff(source_indptr)
    else:
        # Per non-zero of a chunk, the pass holds its value, index and 8-byte
        # output row (_keyed_by_destination) for the chunk being placed and
        # for the next as it is read, plus transients (a spilled chunk's
        # records); three of each covers them.
        chunk_size = _columns_per_chunk(
            source_indptr, chunk_size, per_entry_bytes=3 * (value_dtype.itemsize + index_dtype.itemsize + 8),
            budget_bytes=budget_bytes,
        )
        row_nnz = np.zeros(n_cells, dtype=np.int64)
        for _major0, chunk in _source_chunks(source_path, 1, chunk_size, key):
            row_nnz += np.bincount(chunk.indices, minlength=n_cells)
            del chunk  # not held through the passes below
    out_nnz = row_nnz[sort_indices]
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(out_nnz, out=indptr[1:])
    dest = np.empty(n_cells, dtype=np.int64)
    dest[sort_indices] = np.arange(n_cells)
    minor_dtype = np.dtype(np.int32)
    bands = _contiguous_bands(
        out_nnz, per_item_bytes=value_dtype.itemsize + minor_dtype.itemsize, budget_bytes=budget_bytes,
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


def _estimate_shape_for_sort_by_perturbation(path: Path, **_ignored) -> dict[str, float]:
    """The sorted copy holds the source's data, written uncompressed."""
    return {"output": 1.1 * float(h5ad_data_bytes(path, uncompressed=True))}
