"""Scratch files and partial outputs: where they go, how they are named, and
the sweep that removes those a killed run left behind."""

from __future__ import annotations

import os as _os
import re as _re
import shutil
import socket as _socket
import tempfile
import time as _time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .._core import messages as _messages
from .._core.budget import (
    _free_bytes_at,
    _is_ram_backed,
)

#: Prefix of every scratch file and folder (:func:`scratch`). Dot-prefixed so
#: it stays out of the way in an output directory, and distinctive enough
#: that the sweep below can only ever match our own.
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


#: The two names a run's own files carry, with its PID and host: a scratch
#: file or folder, ".cx_{name}_{pid}-{host}_{random}{suffix}"
#: (:func:`scratch`), and a partial output, ".{output}.{pid}-{host}.partial"
#: or ".{input}.{slot}.{pid}-{host}.partial" (:func:`partial_name`).
_OWNED_NAME = _re.compile(
    rf"^(?:{_re.escape(_SCRATCH_PREFIX)}.+?_(\d+)-([0-9a-z]+)_|\..+\.(\d+)-([0-9a-z]+)\.partial$)"
)


def partial_name(path: Path, slot: str | None = None) -> Path:
    """The hidden file beside ``path`` that a result is written to before it
    replaces ``path`` (``slot`` unset) or is copied into it (``slot``, such
    as ``"X_pca"``). Named per process and host: with HDF5 file locking off,
    as on many network filesystems, two runs on one file must not share it,
    and :func:`_sweep_stale_scratch_copies` removes it after a kill."""
    # One leading dot only: the target may itself be a dot-prefixed scratch
    # copy, and "..cx_x.h5ad.partial" would not match the sweep's pattern.
    stem = path.name if path.name.startswith(".") else f".{path.name}"
    middle = "" if slot is None else f".{slot}"
    return path.with_name(f"{stem}{middle}.{_os.getpid()}-{_HOST_TAG}.partial")


def _sweep_stale_scratch_copies(
    scratch_dir: Path, *, fn_name: str, verbose: int | bool = False
) -> None:
    """Remove the scratch files and folders (:func:`scratch`) and partial
    outputs (:func:`partial_name`) in ``scratch_dir`` that dead runs left
    behind.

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
    run rewrites its files continuously, so an untouched day rules out
    every live owner, local or remote. The PID check only refines that for
    files this host wrote.
    """
    try:
        entries = [entry for entry in scratch_dir.iterdir() if entry.name.startswith(".")]
    except OSError:
        return
    now = _time.time()
    removed, freed = 0, 0
    for entry in entries:
        match = _OWNED_NAME.match(entry.name)
        if match is None:
            continue
        pid, host = (int(match[1]), match[2]) if match[1] else (int(match[3]), match[4])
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
                size = sum(child.stat().st_size for child in entry.rglob("*") if child.is_file())
                shutil.rmtree(entry)
            else:
                size = entry.stat().st_size
                entry.unlink()
        except OSError:
            continue
        removed, freed = removed + 1, freed + size
    if removed:
        # Counted, not named: a name carries its run's host.
        _messages.vprint(
            verbose, fn_name,
            f"removed {removed} temporary file{'s' if removed > 1 else ''} that interrupted runs "
            f"left behind ({_messages.format_bytes(freed)})",
        )


def _shown(folder: Path) -> str:
    """A scratch folder as a message shows it: the temporary directory by
    that name (its path is particular to the machine and user), any other
    as the caller gave it."""
    return "the temporary directory" if Path(folder) == Path(tempfile.gettempdir()) else str(folder)


def _file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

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


@contextmanager
def scratch(
    name: str, near: str | Path, *, nbytes: float | None = None, directory: bool = False,
    suffix: str = "", verbose: int | bool = False,
) -> Iterator[Path]:
    """A new scratch file, or with ``directory`` a folder, removed on exit.

    Every scratch file crispyx writes comes from here. With ``nbytes`` it
    goes in the temporary directory when that is on disk with room
    (:func:`_scratch_root`), else in ``near``; without, in ``near``. Its name,
    ``.cx_{name}_{pid}-{host}_…{suffix}``, lets a later run's
    :func:`_sweep_stale_scratch_copies` remove it when a kill skips the
    removal here; that sweep runs on the chosen directory first, reporting
    as ``name``.
    """
    where = Path(near) if nbytes is None else _scratch_root(nbytes, Path(near))
    where.mkdir(parents=True, exist_ok=True)
    _sweep_stale_scratch_copies(where, fn_name=name, verbose=verbose)
    tag = _re.sub(r"[^\w.-]+", "_", name)  # a matrix's name, "fn (layers/counts)", has "/" and spaces
    prefix = f"{_SCRATCH_PREFIX}{tag}_{_os.getpid()}-{_HOST_TAG}_"
    if directory:
        path = Path(tempfile.mkdtemp(prefix=prefix, suffix=suffix, dir=where))
    else:
        handle, filename = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=where)
        _os.close(handle)
        path = Path(filename)
    try:
        yield path
    finally:
        if directory:
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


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
