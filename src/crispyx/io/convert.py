"""Matrix layout: CSR/CSC conversion out of core, compression, and a temporary copy on the fast axis
when a call reads against the stored one."""

from __future__ import annotations

import os as _os
import time as _time
from contextlib import contextmanager
from pathlib import Path, PurePath
from typing import Any, Callable, Iterator, NamedTuple, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem
from numba import njit

from .._core import messages as _messages
from .._core.budget import (
    Budget,
    _EvictEvery,
    _exceeds_job_headroom,
    _resolve_memory_limit_bytes,
    _resolve_n_jobs,
    assess_bytes,
    warn_if_disk_space_low,
)
from .._core.checkpoint import KEY as _PROVENANCE_KEY
from .._core.checkpoint import _create_progress_context
from .._core.messages import format_bytes
from .backed import AnnData, _refuse_overwriting_input, read_backed, resolve_data_path, resolve_output_path
from .files import _kept_fresh, _reserve_open_files, _spill_dir, _sweep_stale_scratch_copies, partial_name, scratch
from .h5 import (
    _copy_h5_object,
    _element_format,
    _finish_interrupted_swaps,
    _rename_dataframes,
    _repoint_references,
    _table_name,
    get_matrix_storage_format,
)
from .stream import (
    _SLOW_AXIS_BLOCK_BYTES,
    _contiguous_bands,
    _copied_layers_bytes,
    _ensure_csr,
    _matrix_shape_and_nbytes,
    _open_matrix,
    _scatter_band,
    _subset_output_bytes,
    _warn_slow_axis,
    _x_copy_bytes,
    _x_output_bytes,
    calculate_optimal_chunk_size,
    chunk_starts,
    iter_matrix_chunks,
    other_layout_bytes,
    read_in_other_layout,
)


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
    path: str | Path, *, axis: int, policy: str, chunk_size: int, budget: Budget | None = None
) -> float | None:
    """Disk the temporary fast-axis copy will need, or ``None`` for no copy.

    The one place the disk-usage resolvers in ``de.py``, ``batch.py`` and this
    module ask "will this call convert?", so an estimate agrees with what the
    run then does -- including under ``"auto"``, where the answer depends on
    measured throughput rather than on the policy alone, and so requires the
    same bounded probe read of the source that the run makes (cached, so the
    two see one measurement and the estimate is not charged twice). With
    ``budget`` (as the call's own stands before it reads, for a caller that
    reads through :func:`read_on_fast_axis`), a copy that fits half of what
    it leaves is held in memory instead: no disk.
    """
    validate_format_mismatch_policy(policy)
    path = Path(path)
    fmt = get_matrix_storage_format(path)
    if not ((fmt == "csr" and axis == 1) or (fmt == "csc" and axis == 0)):
        return None
    if _resolved_policy(path, axis=axis, policy=policy, chunk_size=chunk_size) != "convert":
        return None
    if budget is not None and other_layout_bytes(path) <= 0.5 * budget.left:
        return None
    return _x_copy_bytes(path)


def _warn_rebuilt_on_resume(fn_name: str, copy: str, target: str) -> None:
    """Warn a resumed run that the fast-axis ``copy`` of its source is made
    again for every restart."""
    _messages.warn(
        fn_name,
        f"this run is resumable, but the {copy} it streams from lives only for this call and is "
        f"rebuilt from scratch on every resume -- a cost paid once per restart, before any new work "
        f"starts. Convert the source once instead and pass the converted file: "
        f"cx.pp.convert_to_{target}(path, output_path=...). format_mismatch_policy='off' streams the "
        f"source as-is if you would rather pay the re-read.",
    )


def _resolved_policy(
    path: Path, *, axis: int, policy: str, chunk_size: int, fn_name: str | None = None,
    verbose: int | bool = False,
) -> str:
    """``policy``, ``"auto"`` resolved for streaming ``axis`` chunks of a
    mismatched ``path`` (:func:`resolve_auto_format_mismatch_policy`), the
    reason printed for ``fn_name``."""
    if policy != "auto":
        return policy
    resolved = resolve_auto_format_mismatch_policy(path, axis=axis, chunk_size=chunk_size)
    if fn_name is not None:
        _messages.vprint(verbose, fn_name, f"format_mismatch_policy='auto': {resolved.reason}")
    return resolved.policy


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
        f"~{format_bytes(nbytes * n_chunks)} in total). "
        f"Pass format_mismatch_policy='convert' to stream from a temporary "
        f"{target.upper()} copy instead, or run cx.pp.convert_to_{target}(path) "
        "once if several steps will reuse the file."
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
    rows (``axis=0``), is read whole for every chunk (a block at a time,
    :func:`~crispyx.io.stream.iter_matrix_chunks`) -- one full read of the
    file per chunk instead of one in total. ``policy`` (the public
    ``format_mismatch_policy``) decides what to do about that:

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
      cost (and the one-time ``crispyx.io.convert`` logger line).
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
    policy = _resolved_policy(path, axis=axis, policy=policy, chunk_size=chunk_size, fn_name=fn_name, verbose=verbose)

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

    with scratch(fn_name, scratch_dir, suffix=f".{target}.h5ad", verbose=verbose) as tmp_path:
        _messages.vprint(
            verbose, fn_name,
            f"X is {fmt.upper()}; converting to a temporary {target.upper()} copy for "
            f"{access} streaming, in {_messages.shown_path(tmp_path.parent)}",
        )
        if resumable:
            _warn_rebuilt_on_resume(fn_name, f"temporary {target.upper()} copy", target)
        _convert_layout(
            Path(path), tmp_path, target, keys=("X",), carry=False, chunk_size=None,
            memory_limit_gb=memory_limit_gb, verbose=verbose, fn_name=f"pp.convert_to_{target}",
        )
        yield tmp_path


@contextmanager
def read_on_fast_axis(
    path: Path,
    *,
    axis: int,
    policy: str,
    fn_name: str,
    scratch_dir: Path,
    chunk_size: int,
    budget: Budget,
    memory_limit_gb: float | None = None,
    verbose: int | bool = False,
    resumable: bool = False,
) -> Iterator[tuple[Path, Any]]:
    """:func:`stream_on_fast_axis` for a caller keeping a memory ``budget``:
    yields ``(path, matrix)``, the file to stream ``axis`` chunks of ``X``
    from and, unless ``None``, ``X`` itself, held in memory on that axis.

    Where ``policy`` would copy a mismatched source to a temporary file
    (``"convert"``, or ``"auto"`` resolved to it), ``X`` is read into memory
    in the other layout instead when that copy takes at most half of what
    ``budget`` leaves (:func:`~crispyx.io.stream.read_in_other_layout`): the
    one read the file copy costs, and no disk. A source streamed across its
    slow axis holds a block beyond its chunks
    (:data:`~crispyx.io.stream._SLOW_AXIS_BLOCK_BYTES`). Either is booked in
    ``budget``.
    """
    validate_format_mismatch_policy(policy)
    path = Path(path)
    fmt = get_matrix_storage_format(path)
    if not ((fmt == "csr" and axis == 1) or (fmt == "csc" and axis == 0)):
        yield path, None
        return
    policy = _resolved_policy(path, axis=axis, policy=policy, chunk_size=chunk_size, fn_name=fn_name, verbose=verbose)
    by = "gene" if axis == 1 else "cell"
    if policy == "convert" and other_layout_bytes(path) <= 0.5 * budget.left:
        _sweep_stale_scratch_copies(Path(scratch_dir), fn_name=fn_name, verbose=verbose)
        nbytes = budget.take(other_layout_bytes(path), f"X, read once and held by {by}")
        _messages.vprint(
            verbose, fn_name,
            f"X is {fmt.upper()}; reading it into memory by {by} ({format_bytes(nbytes)}) "
            "instead of a temporary copy",
        )
        target = "csc" if axis == 1 else "csr"
        if resumable:
            _warn_rebuilt_on_resume(fn_name, f"{target.upper()} copy in memory", target)
        backed = read_backed(path)
        try:
            matrix = read_in_other_layout(backed.X)
        finally:
            backed.file.close()
        yield path, matrix
        return
    if policy != "convert":
        budget.take(
            _SLOW_AXIS_BLOCK_BYTES, f"a block of {'cells' if axis == 1 else 'genes'}, to read the {fmt.upper()} file by {by}",
        )
    with stream_on_fast_axis(
        path, axis=axis, policy=policy, fn_name=fn_name, scratch_dir=scratch_dir, chunk_size=chunk_size,
        memory_limit_gb=memory_limit_gb, verbose=verbose, resumable=resumable,
    ) as stream_path:
        yield stream_path, None


def _conversion_buffer_budget_bytes(memory_limit_gb: float | None, name: str | None = None) -> float:
    """Bytes the CSR<->CSC converters may hold in their output buffers.

    Half of the call's budget (:func:`_resolve_memory_limit_bytes`: the
    limit less what the process held once crispyx was imported, capped by what the job will grant);
    the other half is headroom for the per-chunk working set.
    """
    return 0.5 * _resolve_memory_limit_bytes(memory_limit_gb, name)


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
    pointers' last entry is refused here rather than returned, the error
    naming ``output_path``.

    A kill skips the removal; the sweep at the start of the next write to
    the same directory removes such a partial once it is a day old. While
    the block runs, the partial is touched every hour
    (:func:`~crispyx.io.files._kept_fresh`), so a writer that only reads
    for a while -- a counting pass, a band's pass over the source, the
    verification of :func:`compress_h5ad` -- does not look killed to
    another host's sweep.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _sweep_stale_scratch_copies(output_path.parent, fn_name=output_path.name)
    partial = partial_name(output_path)
    try:
        with _kept_fresh(partial):
            yield partial
        check_sparse_layout(partial, shown_as=output_path)
        partial.replace(output_path)  # a refused rename, too, leaves no partial
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def check_sparse_layout(path: str | Path, *, shown_as: str | Path | None = None) -> None:
    """Raise ``ValueError`` if the compressed-sparse ``X`` of the h5ad at
    ``path`` has inconsistent pointers.

    Reads ``X/indptr`` and the lengths of ``X/data`` and ``X/indices`` only,
    never the values, so it costs one small read on any file. A dense or
    absent ``X`` passes. The checks are the ones a truncated or interleaved
    write fails: ``indptr`` has ``shape[0] + 1`` (CSR) or ``shape[1] + 1``
    (CSC) entries, starts at zero, never decreases, and ends at the length
    of ``data``, which equals the length of ``indices``. The error names the
    file ``shown_as``, by default ``path``'s name: a partial output is
    named by the output it is written for.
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
            f"{path.name if shown_as is None else shown_as}: the {encoding} X is inconsistent "
            f"({'; '.join(problems)}); the file was not written completely"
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


# Bytes of one band written per call; between calls the page cache of an
# output too large for the job is evicted, so a band of tens of GB never sits
# in it all at once.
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


#: The most spilled records read back per call when a band is rebuilt from its files.
_SPILL_READ_ITEMS = 1 << 25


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
    the source again -- except where the source and a band's buffers do not
    fit together in what a job's memory limit leaves
    (:func:`~crispyx._core.budget._exceeds_job_headroom`). There a re-read
    cannot come from cache, so the source is read once where :func:`_spill_dir` finds
    somewhere worth spilling to: the first band is built in memory while the
    others' non-zeros are appended to one spill file per band, each then
    read back to build its band, in pieces taking no more memory than the
    band's buffers. Elsewhere a re-read is served from cache and spilling
    would only add disk traffic. All paths give the same bytes.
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
    band_bytes = max(int(indptr[hi] - indptr[lo]) for lo, hi in bands) * (value_dtype.itemsize + minor_dtype.itemsize)
    source_bytes = _matrix_shape_and_nbytes(source_path, group)[1]
    spill = n_bands > 1 and _exceeds_job_headroom(source_bytes + band_bytes)
    spill_dir = None
    if spill and _reserve_open_files(n_bands - 1):
        spill_dir = _spill_dir(spill_bytes, output_path, output_bytes, source_path, (n_bands - 1) * source_bytes)
    if n_bands > 1:
        if spill_dir is not None:
            how = f"one pass over the source, spilling {format_bytes(spill_bytes)} to {_messages.shown_path(spill_dir)}"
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
        with scratch(fn_name, spill_dir, directory=True, verbose=verbose) as folder:
            paths = [folder / f"band{b}" for b in range(n_bands)]
            spill_evict = _EvictEvery(*paths[1:])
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
                            del records, first  # not held beside the next chunk, or into the bands below
                        del chunk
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
                    # A piece takes no more memory than the band's buffers: the
                    # budget's other half, which held the pass's chunks.
                    piece = max(1, min(_SPILL_READ_ITEMS,
                                       (band_vals.nbytes + band_minor.nbytes) // record_dtype.itemsize))
                    with open(paths[b], "rb") as handle:
                        while remaining:
                            n = min(remaining, piece)
                            records = np.fromfile(handle, dtype=record_dtype, count=n)
                            _scatter_coo(records["key"], records["minor"], records["value"], lo,
                                         offset, band_vals, band_minor)
                            del records  # not held beside the next piece or band
                            spill_evict(n * record_dtype.itemsize)
                            remaining -= n
                    paths[b].unlink()
                    _write_band(ds_data, ds_minor, base, band_vals, band_minor, evict)
                    del band_vals, band_minor
                    pbar.update(1)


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
                _repoint_references(src, dest)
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
    n_chunks = len(chunk_starts(n_obs if read_axis == 0 else n_vars, chunk_size))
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
        output_path = resolve_output_path(source_path, suffix=target, data_name=data_name)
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
        ``data_name`` (or the input's stem) with ``"_cx_csc"`` appended, beside the input.
    chunk_size
        Number of rows (cells) to read at a time during both passes.  Default 4096.
    memory_limit_gb
        Memory budget in GB; the output buffers use at most half of it, and
        the matrix is converted in several column bands when it does not fit.
        When ``None`` (default), detected via ``psutil``. On HPC nodes, pass
        the SLURM ``--mem`` value.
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
    >>> import crispyx as cx
    >>> csc = cx.pp.convert_to_csc("screen.h5ad", output_path="screen_csc.h5ad")
    """
    return _convert_file(
        data, "csc", output_path=output_path, chunk_size=chunk_size, memory_limit_gb=memory_limit_gb,
        data_name=data_name, verbose=verbose,
    )


def convert_to_csr(
    data: str | Path | "AnnData" | ad.AnnData,
    *,
    output_path: str | Path | None = None,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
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
        ``data_name`` (or the input's stem) with ``"_cx_csr"`` appended, beside the input.
    chunk_size
        Number of rows (cells) to read at a time during both passes.
        Default is calculated automatically.
    memory_limit_gb
        Memory budget in GB; the output buffers use at most half of it, and a
        CSC source is converted in several row bands when it does not fit.
        When ``None`` (default), detected via ``psutil``.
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
        data_name=data_name, verbose=verbose,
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
    sparse layout, links and attributes (values, types and order), except
    that an external link naming its file relative to ``src``'s folder (a
    standardized file's matrices, linked into its source) is renamed
    relative to ``dst``'s when that is another, so it still reaches the
    file. The walk is independent of AnnData, so it applies to any
    ``.h5ad`` layout, including entries AnnData itself would not
    round-trip. Small datasets and variable-length strings are copied as
    they are.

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
        and dataset bit for bit, and the file and object each external link
        reaches, before the destination is put in place. Costs roughly one
        extra read of both files.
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
    >>> import crispyx as cx
    >>> cx.compress_h5ad("screen.h5ad", "screen.gz.h5ad")
    >>> cx.compress_h5ad("screen.h5ad", "screen.h5ad", overwrite=True)  # in place, after verification
    """
    from . import codec as _h5codec

    src, dst = Path(src), Path(dst)
    if not 1 <= level <= 9:
        raise ValueError(f"level must be between 1 and 9, got {level}")
    if not src.exists():
        raise FileNotFoundError(f"compress_h5ad: {src} does not exist")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"compress_h5ad: {dst} exists; pass overwrite=True to replace it")
    n_threads = _resolve_n_jobs(n_jobs)
    src_bytes = src.stat().st_size
    estimate = warn_if_disk_space_low(
        _estimate_shape_for_compress_h5ad(src)["output"], dst, context="compress_h5ad",
    )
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
                _repoint_references(fsrc, fdst)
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
# Disk-usage resolvers for crispyx.estimate_disk_usage() (see _namespaces.py).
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


def _with_csr_copy(path: Path, output: float, *, policy: str, chunk_size: int) -> dict[str, float]:
    """``output``, and the temporary CSR copy (``"scratch"``) of a CSC input
    that the call streams by rows, when it makes one."""
    copy = scratch_copy_bytes(path, axis=0, policy=policy, chunk_size=chunk_size)
    return {"output": output} if copy is None else {"output": output, "scratch": copy}


def _estimate_shape_for_a_subset_of_the_input(
    path: Path, *, format_mismatch_policy: str = "auto", chunk_size: int = 4096, **_ignored,
) -> dict[str, float]:
    """``write_filtered_subset`` and ``subsample``: ``X`` and the layers, at most whole."""
    return _with_csr_copy(path, _subset_output_bytes(path), policy=format_mismatch_policy, chunk_size=chunk_size)


def _estimate_shape_for_thinned_counts(path: Path, **_ignored) -> dict[str, float]:
    """``downsample_counts``: at most the input's values, and its layers unchanged."""
    return {"output": _x_output_bytes(path, wide_indices=True) + _copied_layers_bytes(path)}


def _estimate_shape_for_recovered_counts(
    path: Path, *, format_mismatch_policy: str = "auto", chunk_size: int = 4096, **_ignored,
) -> dict[str, float]:
    """``recover_counts``: float32 counts, and the input's layers unchanged."""
    output = _x_output_bytes(path, float32_values=True, wide_indices=True) + _copied_layers_bytes(path)
    return _with_csr_copy(path, output, policy=format_mismatch_policy, chunk_size=chunk_size)


def _estimate_shape_for_summed_genes(
    path: Path, *, format_mismatch_policy: str = "auto", chunk_size: int = 4096, **_ignored,
) -> dict[str, float]:
    """``collapse_genes``: float32 sums; the layers are dropped."""
    return _with_csr_copy(
        path, _x_output_bytes(path, float32_values=True), policy=format_mismatch_policy, chunk_size=chunk_size,
    )


def _estimate_shape_for_compress_h5ad(path: Path, **_ignored) -> dict[str, float]:
    """At worst the compressed file is as large as the source, beside it."""
    return {"output": float(Path(path).stat().st_size)}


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
    relative one exists, across Windows drives). Both paths have their
    symlinks resolved: the operating system climbs a link's ``..`` from where
    the directory really is, not from the name it was reached by, and a
    ``source`` that is itself a symlink is linked by the file it points to,
    so repointing the symlink to another version later does not pair this
    file's metadata with that version's matrices; moving the file away from
    that one breaks the links (``standardize_dataset(force=True)`` writes
    them again). Everything else is copied:
    a later write into the file -- a new layer, an ``obsm`` entry -- lands
    in ``dest``, never in ``source``. anndata and h5py read the links
    transparently; the file stays readable while ``source`` is where the link
    says.
    """
    ad.AnnData(obs=obs, var=var, uns=uns).write(dest)
    try:
        target = _os.path.relpath(_os.path.realpath(source), _os.path.realpath(Path(dest).parent))
    except ValueError:  # different drives on Windows: no relative path exists
        target = _os.path.realpath(source)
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
        _repoint_references(src, out)
        for key, table in (("obs", obs), ("var", var)):
            _rename_dataframes(out, key, np.asarray(table.index.astype(str), dtype=object))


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
