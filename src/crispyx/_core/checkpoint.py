"""Progress bars, resumable runs and the provenance that lets a finished output stand in for a call."""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd
from anndata.io import write_elem

from .._version import __version__
from . import messages as _messages
from .budget import drop_file_cache

logger = logging.getLogger(__name__)


# Check for tqdm availability
try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _write_checkpoint_atomic(
    checkpoint_path: Path,
    data: dict,
) -> None:
    """Write checkpoint data atomically using temp file + rename.
    
    This ensures checkpoint file is never corrupted on crash.
    """
    # Ensure parent directory exists
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write to a temporary file in the same directory
    tmp_path = checkpoint_path.with_suffix(".tmp")
    try:
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2, default=_jsonable)
        os.replace(tmp_path, checkpoint_path)  # atomic, and overwrites on Windows too
    except Exception:
        # Clean up temp file on error
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


def raise_if_interrupt(error: Exception) -> None:
    """Raise the ``KeyboardInterrupt`` that ``error`` stands for, if any: a
    Ctrl-C that arrives in a compiled function comes out of it as a
    ``SystemError`` caused by the interrupt, which a handler that records a
    failed perturbation and goes on would take for one."""
    if isinstance(error, SystemError) and isinstance(error.__cause__, KeyboardInterrupt):
        raise error.__cause__


def _read_checkpoint(
    checkpoint_path: Path,
    required_keys: tuple[str, ...],
) -> dict | None:
    """Read checkpoint file, returning None if missing or corrupted.

    ``required_keys`` distinguishes a valid checkpoint from a corrupted or
    schema-mismatched one. The DE functions (through :class:`ResumableRun`)
    require ``("fingerprint",)``; ``batch_process`` uses
    its own gene-chunk schema and passes ``required_keys=("last_gene_chunk",
    "total_gene_chunks", "batches_used")``. Presence is all that is checked.

    Returns
    -------
    dict or None
        Checkpoint data if valid, None if file is missing or corrupted.
    """
    if not checkpoint_path.exists():
        return None
    try:
        with open(checkpoint_path, "r") as f:
            data = json.load(f)
        # Validate required fields
        if not isinstance(data, dict):
            return None
        if any(key not in data for key in required_keys):
            return None
        return data
    except (json.JSONDecodeError, IOError, OSError):
        return None


def _pack_bool_matrix(matrix: np.ndarray) -> dict:
    """Encode a boolean matrix compactly for a JSON checkpoint.

    A coordinate list (``np.argwhere(...).tolist()``) costs one nested JSON
    list per set element, which for ``batch_process``'s ``(n_groups,
    n_batches)`` grid is tens of thousands of them -- megabytes of
    pretty-printed JSON and ~1 s of encoding, rewritten after every gene
    chunk. Packed bits are the same information in ``n_groups * n_batches /
    8`` bytes.
    """
    matrix = np.ascontiguousarray(matrix, dtype=bool)
    return {
        "shape": list(matrix.shape),
        "bits": base64.b64encode(np.packbits(matrix).tobytes()).decode("ascii"),
    }


def _unpack_bool_matrix(payload: object, shape: tuple[int, int]) -> np.ndarray | None:
    """Decode :func:`_pack_bool_matrix`, or ``None`` if it does not fit ``shape``.

    Returning ``None`` rather than raising lets the caller fall back to its
    scan-based recovery, which is what any other unusable checkpoint does.
    """
    if not isinstance(payload, dict):
        return None
    try:
        stored_shape = tuple(int(x) for x in payload["shape"])
        raw = base64.b64decode(payload["bits"])
    except (KeyError, TypeError, ValueError, binascii.Error):
        return None
    if stored_shape != shape:
        return None
    count = shape[0] * shape[1]
    flat = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    if flat.size < count:
        return None
    return flat[:count].astype(bool).reshape(shape)


def _find_last_completed_gene_chunk(
    h5ad_path: Path,
    n_gene_chunks: int,
    chunk_size: int,
    n_genes: int,
    weight_dataset: str = "layers/weight_sum",
) -> int:
    """Scan an output file's weight layer for the last fully-written gene
    chunk, as a fallback when the checkpoint JSON is missing or corrupted.

    Used by ``batch_process``, whose gene chunks are written strictly in
    order (unlike DE's per-candidate resume, where any candidate can
    complete independently): a chunk is "done" once *every* group's row in
    its column slice of ``weight_dataset`` holds a finite, positive weight.
    ``batch_process`` writes ``weight_dataset`` last for each chunk, after
    ``X`` and every other layer, so a chunk this scan reports complete has
    all of its datasets written; a crash before that final write leaves the
    slice at its zero fill value and the chunk is redone. Scanning stops at
    the first not-fully-written chunk. Returns -1 if none are complete.

    Known limitation: a group with zero cells for every gene in a chunk has
    a legitimately-zero weight there and looks indistinguishable from
    "not yet written".

    A file another process holds open for writing raises
    :func:`held_elsewhere`, rather than reading as one with nothing done.
    """
    if not h5ad_path.exists():
        return -1
    try:
        with h5py.File(h5ad_path, "r") as f:
            if weight_dataset not in f:
                return -1
            ds = f[weight_dataset]
            last = -1
            for i in range(n_gene_chunks):
                start = i * chunk_size
                end = min(start + chunk_size, n_genes)
                column = np.asarray(ds[:, start:end])
                row_has_value = np.any(np.isfinite(column) & (column > 0), axis=1)
                if np.all(row_has_value):
                    last = i
                else:
                    break
            return last
    except BlockingIOError as error:  # held open by another process: not damaged
        raise held_elsewhere(h5ad_path, error) from error
    except Exception as e:
        logger.warning(f"Failed to scan h5ad for completed gene chunks: {e}")
        return -1


def _get_checkpoint_interval(n_perturbations: int, checkpoint_interval: int | None) -> int:
    """Determine checkpoint interval based on dataset size.
    
    Parameters
    ----------
    n_perturbations
        Total number of perturbations.
    checkpoint_interval
        User-specified interval, or None for auto.
        
    Returns
    -------
    int
        Number of perturbations to process between checkpoints.
    """
    if checkpoint_interval is not None:
        return max(1, checkpoint_interval)
    # Auto: every 1 for small datasets, every 10 for larger ones
    if n_perturbations < 100:
        return 1
    elif n_perturbations < 1000:
        return 10
    else:
        return 50


#: The source a fingerprint records for an in-memory AnnData's scratch copy.
IN_MEMORY_SOURCE = "an in-memory AnnData"


def run_fingerprint(source_path: Path, **items) -> dict:
    """Identity of a call, for deciding whether a checkpoint belongs to it.

    Covers the source file (resolved path, so any spelling of it matches;
    size; modification time) and every item passed -- the parameters that
    shape the results -- normalised through JSON so a fingerprint read back
    from a checkpoint compares equal. A scratch copy, the file an in-memory
    AnnData is written to for the call, is recorded as such
    (:data:`IN_MEMORY_SOURCE`) rather than by its path, which names the
    machine and is gone once the call returns; no such fingerprint is ever
    the same call as another (:func:`fingerprint_difference`).
    """
    source_path = Path(source_path).resolve()
    stat = source_path.stat()
    fingerprint = {
        "source": IN_MEMORY_SOURCE if _messages.in_scratch(source_path) else str(source_path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        **items,
    }
    return json.loads(json.dumps(fingerprint, default=_jsonable, sort_keys=True))


# Fingerprint keys that identify the input file (see ``run_fingerprint``).
_SOURCE_KEYS = ("source", "source_size", "source_mtime_ns")


def fingerprint_difference(previous: dict, current: dict) -> str | None:
    """Why the call fingerprinted ``previous`` is not the call ``current``,
    or ``None`` when it is.

    ``None``-valued params are ignored: an argument left at ``None`` and one
    that does not exist mean the same call, so adding or removing a
    ``None``-default parameter does not orphan every existing result and
    checkpoint. A call on an in-memory AnnData is never the same call as
    another (:data:`IN_MEMORY_SOURCE`).
    """
    # An in-memory AnnData is copied anew for each call: the copy's size and
    # time cannot tell one object, or one state of it, from another.
    if current.get("source") == IN_MEMORY_SOURCE:
        return "this call's input is an in-memory AnnData"
    if previous.get("source") == IN_MEMORY_SOURCE:
        return "it was computed from an in-memory AnnData"
    previous, current = _without_none_params(previous), _without_none_params(current)
    if previous == current:
        return None
    if previous.get("source") != current.get("source"):
        return "it was computed from another input file"
    if any(previous.get(key) != current.get(key) for key in _SOURCE_KEYS):
        return "the input file has changed since"
    if previous.get("inputs") != current.get("inputs"):
        return "an input file has changed since"
    if previous.get("crispyx") != current.get("crispyx"):
        return f"it was written by crispyx {previous['crispyx']}" if "crispyx" in previous else "it was written by another crispyx version"
    old_params = previous.get("params", {})
    new_params = current.get("params", {})
    for name in sorted(set(old_params) | set(new_params)):
        if old_params.get(name) != new_params.get(name):
            return f"argument '{name}' differs"
    for name in sorted(set(previous) | set(current)):
        if previous.get(name) != current.get(name):
            return f"'{name}' differs"
    return "its recorded inputs differ"


def _without_none_params(fingerprint: dict) -> dict:
    params = fingerprint.get("params")
    if not isinstance(params, dict):
        return fingerprint
    return {**fingerprint, "params": {k: v for k, v in params.items() if v is not None}}


def _jsonable(value):
    """JSON form of the non-JSON types a DE call's parameters can hold.

    Arrays and pandas objects (e.g. ``size_factors``) become a digest of
    their contents: a ``repr`` is truncated and rounded, so two different
    vectors could share one, and ``tolist()`` of a per-cell vector is tens of
    megabytes rewritten into the checkpoint on every save. A Series' name is
    kept beside the digest, which ignores it: per-cell labels given as a
    Series name the result's grouping column.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Series, pd.DataFrame, pd.Index)):
        hashes = pd.util.hash_pandas_object(value, index=not isinstance(value, pd.Index))
        columns = [str(c) for c in value.columns] if isinstance(value, pd.DataFrame) else None
        name = None if not isinstance(value, pd.Series) or value.name is None else str(value.name)
        return {"type": type(value).__name__, "shape": list(value.shape), "columns": columns,
                "name": name, "sha256": _sha256(hashes.to_numpy())}
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return value.tolist()
        return {"dtype": value.dtype.str, "shape": list(value.shape), "sha256": _sha256(value)}
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


#: Elements per block when a result matrix is read or rewritten a block of
#: rows at a time (32 MB of float64), so no step holds a whole result.
_BLOCK_ELEMENTS = 1 << 22


def _row_blocks(n_rows: int, n_genes: int, chunk_rows: int | None = None):
    """Slices covering ``n_rows`` rows of ``n_genes`` columns, about
    :data:`_BLOCK_ELEMENTS` elements each. With ``chunk_rows`` (the rows of
    an HDF5 chunk), each slice is whole bands of chunks, so no chunk is read
    twice."""
    step = max(1, _BLOCK_ELEMENTS // max(n_genes, 1))
    if chunk_rows:
        step = max(1, round(step / chunk_rows)) * chunk_rows
    for start in range(0, n_rows, step):
        yield slice(start, min(start + step, n_rows))


def _chunk_rows(dataset) -> int | None:
    """Rows in one HDF5 chunk of ``dataset`` (``None`` when contiguous or
    not an HDF5 dataset)."""
    chunks = getattr(dataset, "chunks", None)
    return chunks[0] if chunks else None


def _create_array(group: h5py.Group, name: str, **kwargs) -> h5py.Dataset:
    """``group.create_dataset`` tagged as an anndata dense array."""
    ds = group.create_dataset(name, **kwargs)
    ds.attrs["encoding-type"] = "array"
    ds.attrs["encoding-version"] = "0.2.0"
    return ds


def _create_unfilled_array(
    group: h5py.Group, name: str, shape: tuple[int, ...], dtype, chunks: tuple[int, ...] | None = None,
) -> h5py.Dataset:
    """An anndata dense array whose storage is allocated now but never
    filled: creating it writes nothing (on disk it is a sparse hole until
    written), and the file's layout is final from the start, so filling it
    later only writes data -- a kill mid-write leaves a readable file.
    Unwritten elements read as zero. Contiguous, or in HDF5 ``chunks``
    (every chunk allocated up front, so the layout is still final)."""
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    if chunks is not None:
        dcpl.set_chunk(tuple(int(c) for c in chunks))
    return _create_array(group, name, shape=shape, dtype=dtype, dcpl=dcpl)


#: Bytes in one HDF5 chunk of a result written in column blocks.
_COLUMN_BLOCK_CHUNK_BYTES = 1 << 20


def _column_block_chunks(n_groups: int, n_genes: int, chunk_size: int) -> tuple[int, int]:
    """HDF5 chunk shape for a result written one gene chunk (a block of
    ``chunk_size`` columns) at a time: ``(rows, chunk_size)``, ~1 MiB.

    In a row-major contiguous dataset a gene chunk is one small write per
    group row (10,922 x 4.6 KB per layer on a genome-wide screen), each
    straddling partial pages that the filesystem must read before writing.
    On a network filesystem that read is a round trip: on Lustre a
    gene chunk took 219 s to write contiguously even with its pages cached,
    and 918 s when they were evicted between chunks, against 22 s in these
    chunks. On a local disk the two layouts write alike (the chunked one
    slightly faster), so it is used everywhere; reading one row of a large
    result reads its band of chunks (~2 ms locally), and small results are
    read into memory whole anyway.
    """
    width = max(1, min(int(chunk_size), n_genes))
    rows = max(1, min(n_groups, _COLUMN_BLOCK_CHUNK_BYTES // (width * 8)))
    return rows, width


def held_elsewhere(path: Path, error: OSError) -> BlockingIOError:
    """h5py's "unable to lock file" for ``path``, naming the file and what
    likely holds it (raised ``from`` h5py's error)."""
    return BlockingIOError(
        error.errno or errno.EAGAIN,
        f"{_messages.shown_path(path)} is held open by another process (another run of this call, or a "
        "session using it), so it was left as it is: close it there, or let that run finish, and call again",
    )


def refuse_if_held(path: Path) -> None:
    """Raise :func:`held_elsewhere` if another process holds the h5 file at
    ``path`` open at all, before a call writes over it or removes it.

    HDF5 truncates a file it creates before it takes the file's lock, so a
    write over a file another process holds open destroys it and then
    fails. Only HDF5's file locks reveal a holder: with
    ``HDF5_USE_FILE_LOCKING=FALSE`` nothing does. An absent file, or one
    that does not open as HDF5, passes: the call replaces it.
    """
    try:
        h5py.File(path, "r+").close()
    except BlockingIOError as error:
        raise held_elsewhere(path, error) from error
    except OSError:
        pass


class ResumableRun:
    """A result file filled in place, and a progress checkpoint, that outlive
    an interruption.

    The work file is :attr:`work_path`, ``result.h5ad`` in a hidden
    ``.{output name}.resume`` directory beside the output (a temporary
    directory would vanish with the process, taking the finished work with
    it). ``scaffold(path)`` creates it with every dataset the run fills,
    pre-sized; the run writes its results into :attr:`file` as they are
    computed, and :meth:`finish` moves the completed file to the output.
    Nothing is held in memory or mapped, so the run's footprint does not
    grow with the result.

    The checkpoint JSON records the call's :func:`run_fingerprint` plus
    caller-defined progress. :meth:`save` puts the file's pending data on the
    disk (``fsync``) and evicts its pages before writing the checkpoint, so
    everything a checkpoint lists as done survives the process being killed,
    and the machine losing power, and little of it stays charged to the
    process's memory.

    A run resumes only when ``resume`` is set, the checkpoint's fingerprint
    matches this call (:func:`fingerprint_difference`), and the work file
    opens with every dataset in ``datasets`` at its expected shape and dtype.
    Otherwise the stale checkpoint and directory are discarded and the run
    starts fresh, so a checkpoint can never be paired with another run's
    data; a resume that throws away a checkpoint warns and says why. A work
    file another process holds open (another run of the call, a job
    submitted twice, say) raises :func:`held_elsewhere` instead: resuming
    into it or discarding it would mix the two runs' results.
    """

    def __init__(
        self,
        output_path: Path,
        checkpoint_path: Path,
        *,
        fingerprint: dict,
        resume: bool,
        scaffold: "Callable[[Path], None]",
        datasets: "dict[str, tuple[tuple[int, ...], np.typing.DTypeLike]]",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.fingerprint = fingerprint
        self.directory = output_path.with_name(f".{output_path.name}.resume")
        self.work_path = self.directory / "result.h5ad"
        self.file: h5py.File | None = None
        refuse_if_held(self.work_path)
        checkpoint = _read_checkpoint(checkpoint_path, required_keys=("fingerprint",)) if resume else None
        mismatch = (
            fingerprint_difference(checkpoint["fingerprint"], fingerprint)
            if checkpoint is not None and isinstance(checkpoint["fingerprint"], dict)
            else "it cannot be read"
        )
        if checkpoint is not None and mismatch is not None:
            _messages.emit(
                f"Not resuming from the checkpoint at {checkpoint_path}: {mismatch}. "
                "Discarding it and starting over.",
            )
        self.resumed = (
            checkpoint is not None and mismatch is None and _has_datasets(self.work_path, datasets)
        )
        self.progress = {k: v for k, v in checkpoint.items() if k != "fingerprint"} if self.resumed else {}
        if not self.resumed:
            self.discard()
            self.directory.mkdir(parents=True, exist_ok=True)
            scaffold(self.work_path)
        self.file = h5py.File(self.work_path, "r+")

    def save(self, **progress) -> None:
        """Put the work file's data on disk, then record ``progress`` in the
        checkpoint.

        Without the ``fsync``, a kill loses nothing (the data are with the
        operating system), but after a power loss a checkpoint could list
        work whose data never reached the disk, and the resume would read it
        as zeros. A run saves every few perturbations or gene chunks, so
        even at the 0.8 s a sync takes on Lustre this costs about a minute
        of a run of hours.
        """
        self.file.flush()
        os.fsync(self.file.id.get_vfd_handle())
        drop_file_cache(self.work_path)
        _write_checkpoint_atomic(self.checkpoint_path, {"fingerprint": self.fingerprint, **progress})

    def close(self) -> None:
        """Close the work file, for the steps that finish it by path."""
        if self.file is not None:
            self.file.close()
            self.file = None
        drop_file_cache(self.work_path)

    def finish(self, output_path: Path) -> None:
        """Move the completed work file to ``output_path`` and remove the
        checkpoint and directory."""
        self.close()
        os.replace(self.work_path, output_path)
        self.discard()

    def discard(self) -> None:
        """Remove the checkpoint and the work file (after success, or when stale)."""
        if self.file is not None:
            self.file.close()
            self.file = None
        self.checkpoint_path.unlink(missing_ok=True)
        shutil.rmtree(self.directory, ignore_errors=True)


def _has_datasets(path: Path, datasets: dict) -> bool:
    """Whether the h5 file at ``path`` opens and holds every dataset in
    ``datasets`` with its ``(shape, dtype)``. A file another process holds
    open for writing raises :func:`held_elsewhere`: it is in use, not
    damaged."""
    try:
        with h5py.File(path, "r") as handle:
            return all(
                name in handle
                and handle[name].shape == tuple(shape)
                and handle[name].dtype == np.dtype(dtype)
                for name, (shape, dtype) in datasets.items()
            )
    except BlockingIOError as error:  # h5py's "unable to lock file": held open by another process
        raise held_elsewhere(path, error) from error
    except (OSError, KeyError):  # absent, or a kill mid-write left it unreadable
        return False


class _DummyProgress:
    """Dummy progress bar that does nothing (for when verbose=False)."""
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        pass
    
    def update(self, n: int = 1):
        pass
    
    def set_postfix(self, **kwargs):
        pass


def _create_progress_context(
    total: int,
    desc: str,
    verbose: int | bool,
    *,
    unit: str = "perturbation",
    initial: int = 0,
) -> "_tqdm | _DummyProgress":
    """Create a progress bar context manager.

    Returns tqdm progress bar if verbose>=1 and tqdm is available,
    otherwise returns a dummy context manager.

    ``initial`` is the work a resumed run has already completed. Passing it
    here rather than calling ``update(initial)`` on a fresh bar matters in a
    log file: the latter writes a ``0/total`` line and then jumps, which
    reads as a run that restarted from nothing and then skipped ahead, and
    has already cost one investigation an afternoon. It also lets tqdm rate
    the remaining work instead of counting the skipped chunks as instant.
    """
    if int(verbose) >= 1 and HAS_TQDM and total > 0:
        return _tqdm(total=total, desc=desc, unit=unit, initial=initial)
    return _DummyProgress()


KEY = "crispyx"

#: The crispyx version that last changed what each output kind stores (its
#: layout, or the values a call writes into it). A file stamped with another
#: schema is recomputed, never read; a saved classifier of another format is
#: refused. On such a change, set the kind's entry to the release being made.
SCHEMAS = {kind: "0.3.0" for kind in ("de_result", "pseudobulk", "pseudobulk_effects", "batch", "sorted",
                                      "standardized", "concat", "residual_effects", "text", "mtx", "10x_h5",
                                      "classifier")}


def call_fingerprint(path: Path, call_args: dict, operational: frozenset, **extra) -> dict:
    """:func:`run_fingerprint` of a call: the source file, every argument in
    ``call_args`` (the function's ``locals()`` at entry) not listed as
    ``operational`` -- those decide how a call runs, not what it writes --
    and ``extra``."""
    params = {k: v for k, v in call_args.items() if k not in operational}
    return run_fingerprint(path, params=params, **extra)


def stamp(kind: str, fingerprint: dict) -> dict:
    """The ``uns["crispyx"]`` entry for an output of ``kind`` made by the
    call whose identity is ``fingerprint``."""
    return {
        "version": __version__,
        "kind": kind,
        "schema": SCHEMAS[kind],
        "fingerprint": json.dumps(fingerprint, sort_keys=True),
    }


def write_stamp(path: Path, provenance: dict) -> None:
    """Set ``uns["crispyx"]`` of the existing h5ad at ``path`` in place, for
    an output that is not written through anndata. anndata encodes the
    entry, so it reads back like one written with the rest of the file."""
    with h5py.File(path, "r+") as dest:
        uns = dest.require_group("uns")
        if KEY in uns:
            del uns[KEY]
        write_elem(uns, KEY, provenance)


def _decode(value):
    if isinstance(value, bytes):
        return value.decode()
    if hasattr(value, "item"):
        return _decode(value.item())
    return value


def without_stamp(uns: Mapping) -> dict:
    """``uns`` for a file derived from another: a copy without the source's
    provenance stamp, which describes the source, not the derived file. A
    filtered or transformed sorted copy that kept it would pass for that
    copy."""
    return {key: value for key, value in uns.items() if key != KEY}


def read_stamp(path: Path) -> dict | None:
    """``uns["crispyx"]`` of the h5ad at ``path``, or ``None`` if it has none
    (or cannot be opened). A file another process holds open for writing
    raises :func:`held_elsewhere` rather than reading as one without a
    stamp."""
    try:
        with h5py.File(path, "r") as handle:
            group = handle.get(f"uns/{KEY}")
            if not isinstance(group, h5py.Group):
                return None
            return {
                name: _decode(obj[()])
                for name, obj in group.items()
                if isinstance(obj, h5py.Dataset) and obj.shape == ()
            }
    except BlockingIOError as error:  # h5py's "unable to lock file": held open by another process
        raise held_elsewhere(path, error) from error
    except OSError:
        return None


def reuse_mismatch(path: Path, kind: str, fingerprint: dict) -> str | None:
    """Why the output at ``path`` cannot stand in for this call, or ``None``
    when it can.

    ``fingerprint`` must already be JSON-normalised, as
    :func:`~crispyx._core.checkpoint.run_fingerprint` returns it.
    """
    stored = read_stamp(path)
    if stored is None:
        return "it has no crispyx provenance"
    if stored.get("kind") != kind or stored.get("schema") != SCHEMAS[kind]:
        return (
            f"it was written by crispyx {stored.get('version', '?')} as "
            f"{stored.get('kind', '?')} layout {stored.get('schema', '?')}; "
            f"this version writes {kind} layout {SCHEMAS[kind]}"
        )
    try:
        previous = json.loads(stored.get("fingerprint", ""))
    except (TypeError, json.JSONDecodeError):
        return "its recorded inputs cannot be read"
    if not isinstance(previous, dict):
        return "its recorded inputs cannot be read"
    return fingerprint_difference(previous, fingerprint)


def reusable(path: Path, kind: str, fingerprint: dict, verbose: int | bool) -> bool:
    """Whether the existing output at ``path`` was made by this call. Prints
    the reuse notice, or why an existing output is recomputed."""
    if not path.exists():
        return False
    reason = reuse_mismatch(path, kind, fingerprint)
    if int(verbose) >= 1:
        if reason is None:
            print(f"[cx] Loading existing result: {path}")
            print("[cx] Pass force=True to rerun the analysis.")
        else:
            print(f"[cx] Existing result at {path} is not reused: {reason}; rerunning.")
    return reason is None
