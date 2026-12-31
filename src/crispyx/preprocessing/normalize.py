"""Normalisation, thinning, count recovery and gene collapsing, streamed over the file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .._core import messages as _messages
from .._core.budget import (
    _EvictEvery,
    estimate_sparse_output_bytes,
    warn_if_disk_space_low,
)
from .._core.checkpoint import _create_progress_context, without_stamp
from ..io.backed import (
    AnnData,
    _copy_slots_unchanged,
    _read_h5ad_metadata,
    _refuse_overwriting_input,
    accepts_in_memory,
    read_backed,
    resolve_data_path,
    resolve_output_path,
)
from ..io.convert import _replace_on_success, stream_on_fast_axis, validate_format_mismatch_policy
from ..io.h5 import _copy_extra_slots, _H5Slots, get_matrix_storage_format
from ..io.stream import (
    _ensure_csr,
    _index_dtype,
    _looks_like_counts,
    _to_dense,
    _validate_counts_chunk,
    iter_matrix_chunks,
)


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


@accepts_in_memory
def normalize_total_log1p(
    data: str | Path | "AnnData" | ad.AnnData,
    output_path: str | Path | None = None,
    *,
    normalize: bool = True,
    log1p: bool = True,
    target_sum: float = 1e4,
    chunk_size: int = 4096,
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
    count never change here), but for the source's provenance stamp
    (``uns["crispyx"]``), same as :func:`~crispyx.write_filtered_subset` and
    :func:`downsample_counts`; a source ``.raw`` is dropped with a warning.

    Parameters
    ----------
    data
        Path to source h5ad file, or a backed AnnData object.
        An in-memory AnnData is streamed from a temporary copy; ``output_path``
        is then required.
    output_path
        Path for output h5ad file. If None, named from data_name (or the input) beside the input.
    normalize
        Whether to apply total-count normalization. Default True.
    log1p
        Whether to apply log1p transformation. Default True.
    target_sum
        Target total counts per cell after normalization. Default 1e4.
        Only used if normalize=True.
    chunk_size
        Number of cells to process per chunk. Default 4096.
    data_name
        Custom name for output file. If None, uses "normalized" suffix.
    format_mismatch_policy
        How to handle a source stored as CSC, whose row-(cell-)streaming here is
        O(total_nnz) per chunk and can be ~100x slower than CSR:

        * ``"auto"`` (default): measure the source's read throughput and
          convert only when the re-reads would actually cost more than one
          conversion does -- roughly, a large file on a slow (networked)
          filesystem streamed in many chunks. See
          ``resolve_auto_format_mismatch_policy``.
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
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")  # per 10,000, then log1p
    >>> cx.pp.normalize_total_log1p("screen.h5ad", normalize=False, output_path="log1p.h5ad")  # log1p only
    >>> cx.pp.normalize_total_log1p("screen.h5ad", log1p=False, output_path="total.h5ad")  # normalised only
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
            source_path, suffix=suffix, data_name=data_name,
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
        uns = without_stamp(backed.uns)  # the source's provenance is not this file's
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
        for _, block in iter_matrix_chunks(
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
                evict = _EvictEvery(partial, read=[stream_path])
                for _, block in iter_matrix_chunks(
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
    ``_thin_csr_chunk``), never loading the full matrix into memory.

    Unlike :func:`crispyx.pp.subsample`, this never changes *which* cells or
    genes are present -- it thins the values within every surviving cell. Use
    ``subsample`` first if you also want to reduce cell counts; the two are
    independent, composable streaming passes.

    Only ``X`` is thinned, matching ``scanpy.pp.downsample_counts``.
    ``layers``/``obsm``/``varm``/``obsp``/``varp``/``uns`` are carried
    through unchanged (cell/gene identity, order, and count never change
    here, only the values in ``X``), but for the source's provenance stamp
    (``uns["crispyx"]``); a source ``.raw`` is dropped with a
    warning, same as :func:`~crispyx.write_filtered_subset`. ``X`` must hold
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
        uns = without_stamp(backed.uns)  # the source's provenance is not this file's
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
            idx_dtype = _index_dtype(total_nnz_bound, (n_obs, n_vars))
            warn_if_disk_space_low(
                estimate_sparse_output_bytes(
                    total_nnz_bound, value_itemsize=np.dtype(src_dtype).itemsize,
                    index_itemsize=np.dtype(idx_dtype).itemsize,
                ),
                partial, context="pp.downsample_counts",
            )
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
                    evict = _EvictEvery(partial, read=[source_path])
                    n_chunks = (n_obs + chunk_size - 1) // chunk_size
                    with _create_progress_context(n_chunks, "pp.downsample_counts", verbose, unit="chunk") as pbar:
                        for _, block in iter_matrix_chunks(backed, axis=0, chunk_size=chunk_size, convert_to_dense=False):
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
    ``log1p``, while :func:`crispyx.nb_glm_test`, pseudo-bulk count sums and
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
    through unchanged, but for the source's provenance stamp
    (``uns["crispyx"]``); a source ``.raw`` is dropped with a warning.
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
        full for every chunk; see ``stream_on_fast_axis``.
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
        uns = without_stamp(backed.uns)  # the source's provenance is not this file's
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
        idx_dtype = _index_dtype(total_nnz, (n_obs, n_vars))
        indptr = np.zeros(n_obs + 1, dtype=idx_dtype)
        np.cumsum(row_nnz, out=indptr[1:])
        hdf5_chunk_size = min(262144, max(8192, total_nnz // 16))
        warn_if_disk_space_low(
            estimate_sparse_output_bytes(total_nnz, index_itemsize=np.dtype(idx_dtype).itemsize), output_path,
            context=name,
        )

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
                    evict = _EvictEvery(partial, read=[stream_path])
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
    ``obsm``, ``obsp`` and ``uns`` (but for the source's provenance stamp,
    ``uns["crispyx"]``) are carried through, while ``layers``,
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
        full for every chunk; see ``stream_on_fast_axis``.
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
    obs, var = meta["obs"], meta["var"]
    uns = without_stamp(meta["uns"])  # the source's provenance is not this file's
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
                    evict = _EvictEvery(partial, read=[stream_path])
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
