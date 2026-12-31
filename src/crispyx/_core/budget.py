"""Memory and disk budgets: the limit a call may use, what the process and its page cache hold,
and the free space an output needs."""

from __future__ import annotations

import contextlib
import functools
import gc
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numba
import psutil

from . import messages as _messages
from .messages import format_bytes

_BYTES_PER_GB = 1e9


def _safe_resolve(path: str | Path) -> Path:
    """Absolute form of *path* for the free-space lookup; never raises.

    Falls back to the unresolved path if resolution itself fails (e.g. a
    broken symlink, an inaccessible network mount, or a loop of links, which
    raises ``RuntimeError`` before Python 3.13) -- this is only a starting
    point for the free-space walk-up below, never a correctness requirement.
    """
    try:
        return Path(path).resolve()
    except (OSError, RuntimeError):
        return Path(path)


def _free_bytes_at(path: str | Path) -> float | None:
    """Free space in bytes on the filesystem containing *path*, or ``None``
    if it could not be determined.

    Walks up to the nearest existing ancestor directory, since *path* is
    often an output file that does not exist yet. Never raises: this must
    work the same way on macOS, Linux, and Windows, where the ways a path
    lookup can fail differ (an unreachable network mount, a permission
    error walking a Windows junction, a drive that was ejected mid-check,
    ...). Any such failure degrades to "unknown" rather than propagating
    and breaking the caller's real computation, since this check is a
    diagnostic, not a precondition.
    """
    p = _safe_resolve(path)
    try:
        while not p.exists():
            parent = p.parent
            if parent == p:  # reached a filesystem root (POSIX "/" or a
                break         # Windows drive/UNC root); nothing further up.
            p = parent
        return float(shutil.disk_usage(p).free)
    except OSError:
        return None


def estimate_bytes(*dims: int, itemsize: int = 8, overhead: float = 1.0) -> float:
    """Size in bytes of a dense array with the given dimensions.

    One primitive covers both use cases in this module, since they're the
    same formula:

    - An ``np.memmap`` accumulator has a fixed, exact layout -- call with
      the default ``overhead=1.0``, e.g. ``estimate_bytes(n_pairs, n_genes)``.
    - A dense h5ad output (``X`` plus layers) additionally carries HDF5
      chunk/metadata bookkeeping -- fold the layer count in as another
      dimension and pass ``overhead~1.10``, e.g.
      ``estimate_bytes(n_obs, n_vars, n_layers, overhead=1.10)``.
    """
    n = 1
    for d in dims:
        n *= d
    return float(n * itemsize * overhead)


def estimate_sparse_output_bytes(
    nnz: int, *, value_itemsize: int = 4, index_itemsize: int = 4, overhead: float = 1.10,
) -> float:
    """Estimate an h5ad file size for a sparse (CSR/CSC) result from nnz."""
    return nnz * (value_itemsize + index_itemsize) * overhead


#: The share of a filesystem's free space a write must leave unused, or
#: :attr:`DiskEstimate.sufficient` is false and the disk warning fires.
_MIN_FREE_FRACTION = 0.10
#: A write larger than this warns whatever the free space.
_LARGE_WRITE_BYTES = 20e9


@dataclass(frozen=True)
class DiskEstimate:
    """Required vs. free space at one filesystem location.

    ``free_bytes`` is ``None`` when free space could not be determined --
    an unreachable network mount, a permission error, or some other
    platform-specific quirk. This is a real, expected state on some
    platforms/filesystems, not an error case.

    ``path`` is kept exactly as the caller wrote it, so a caller who passed
    a relative path sees that relative path echoed back instead of an
    absolute one carrying their home directory.
    """

    required_bytes: float
    free_bytes: float | None
    path: Path

    @property
    def required_gb(self) -> float:
        return self.required_bytes / _BYTES_PER_GB

    @property
    def free_gb(self) -> float | None:
        return None if self.free_bytes is None else self.free_bytes / _BYTES_PER_GB

    @property
    def sufficient(self) -> bool:
        # Fail open: an unknown free-space reading should never claim a
        # shortfall it has no evidence for.
        return self.free_bytes is None or self.required_bytes <= self.free_bytes * (1 - _MIN_FREE_FRACTION)

    def __str__(self) -> str:
        required = format_bytes(self.required_bytes)
        if self.free_bytes is None:
            return f"{required} required, free space unknown at {self.path}"
        verdict = "OK" if self.sufficient else "MAY NOT FIT"
        return (
            f"{required} required, {format_bytes(self.free_bytes)} free "
            f"at {self.path} [{verdict}]"
        )


def assess_bytes(required_bytes: float, path: str | Path) -> DiskEstimate:
    """Compare *required_bytes* against real free space at *path*."""
    return DiskEstimate(
        required_bytes=required_bytes,
        free_bytes=_free_bytes_at(path),
        path=Path(path),
    )


def warn_if_disk_space_low(
    required_bytes: float,
    output_path: str | Path,
    *,
    context: str = "",
    in_place: bool = False,
) -> DiskEstimate:
    """Warn (never raises) if *output_path*'s filesystem looks too tight.

    Free space is always auto-detected from the real filesystem via
    ``shutil.disk_usage`` -- there is no override parameter, since this is a
    feasibility heads-up, not a configurable resource budget, and its two
    thresholds are fixed. Two independent triggers:

    1. Insufficient headroom: projected usage would leave less than 10% of
       the free space on the target filesystem unused
       (:attr:`DiskEstimate.sufficient`).
    2. Large output: ``required_bytes`` alone exceeds 20 GB, regardless of
       how much free space exists, so users on a shared or quota'd volume
       get a heads-up before a multi-hour write starts.

    Behaves identically on macOS, Linux, and Windows (``shutil.disk_usage``
    is cross-platform). If free space cannot be determined at all -- an
    unreachable network mount, a permission error -- trigger 1 is skipped
    rather than guessed at; trigger 2 still fires since it doesn't depend
    on free space.

    Returns the computed :class:`DiskEstimate` so callers can print a
    ``verbose``-gated confirmation alongside this unconditional warning
    without re-running the free-space lookup.

    The free space is that of the folder holding *output_path*, as in
    ``estimate_disk_usage``: an output is written there and replaces what is
    at its path, a link included, rather than writing through it. An output
    filled in place instead (``in_place=True``: ``tl.batch_process``, so that
    a killed run can resume) is written where its path leads, through a link
    or a mount there, and that place is measured.
    """

    estimate = DiskEstimate(
        required_bytes=required_bytes,
        free_bytes=_free_bytes_at(output_path if in_place else Path(output_path).parent),
        path=Path(output_path),
    )
    label = f"{context}: " if context else ""

    if estimate.free_bytes is not None and not estimate.sufficient:
        _messages.emit(
            f"{label}estimated disk usage ({format_bytes(estimate.required_bytes)}) "
            f"leaves less than {_MIN_FREE_FRACTION:.0%} of the free space at {_messages.shown_path(estimate.path)} "
            f"({format_bytes(estimate.free_bytes)} currently free). The operation may fail "
            "with 'No space left on device'. Free up space or point output_path/TMPDIR at a "
            "volume with more room before rerunning.",
        )
    elif estimate.required_bytes > _LARGE_WRITE_BYTES:
        _messages.emit(
            f"{label}this operation will write approximately "
            f"{format_bytes(estimate.required_bytes)} to disk. "
            "Streaming keeps memory bounded, but the on-disk footprint (and the time to write "
            "it) is not -- make sure the output volume has room before running large batches.",
        )

    return estimate


def _resolve_n_jobs(n_jobs: int | None) -> int:
    """Worker count for a joblib-style ``n_jobs``, capped at the CPUs this
    process may use (affinity mask and cgroup quota, via joblib).

    ``None`` means every available CPU, as the DE functions document;
    negative values count back from it (``-1`` = all); ``0`` is an error.
    """
    cpus = joblib.cpu_count()
    return min(joblib.effective_n_jobs(-1 if n_jobs is None else n_jobs), cpus)


@contextlib.contextmanager
def _numba_threads(n_jobs: int | None):
    """Run numba's parallel kernels on ``n_jobs`` threads (as
    :func:`_resolve_n_jobs` reads it, and at most ``NUMBA_NUM_THREADS``),
    yielding that count; the previous count is restored on exit."""
    threads = max(1, min(_resolve_n_jobs(n_jobs), numba.config.NUMBA_NUM_THREADS))
    previous = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        yield threads
    finally:
        numba.set_num_threads(previous)


@functools.lru_cache(maxsize=None)
def _page_cache_is_charged() -> bool:
    """Whether this process's page cache counts against a memory limit: a
    cgroup memory limit is visible, or it runs in a Slurm job (whose limit
    a container may hide). Fixed for the life of the process.

    Without such a limit -- a laptop, a workstation, an unconstrained
    container -- the kernel reclaims page cache on its own and keeping it
    is free, so nothing is evicted (a second pass over the same file then
    reads from cache).
    """
    return _cgroup_available_bytes() is not None or "SLURM_JOB_ID" in os.environ


def _is_ram_backed(path: str | Path) -> bool:
    """Whether ``path`` lies on a filesystem held in memory (``tmpfs``,
    ``ramfs``) -- a common ``/tmp`` on cluster nodes and in containers --
    where a file takes RAM, charged to the writer's memory cgroup. Read from
    ``/proc/self/mounts``; ``False`` where that does not exist (macOS,
    Windows), which keeps such files on disk.
    """
    try:
        with open("/proc/self/mounts") as handle:
            mounts = handle.read().splitlines()
        target = os.path.realpath(path)
    except OSError:
        return False
    best, fstype = "", ""
    for line in mounts:
        fields = line.split()
        if len(fields) < 3:
            continue
        # The kernel writes a space in a mount point as "\040".
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[1])
        inside = target == point or target.startswith(point.rstrip("/") + "/")
        if inside and len(point) >= len(best):
            best, fstype = point, fields[2]
    return fstype in ("tmpfs", "ramfs")


def drop_file_cache(path: str | Path) -> None:
    """Evict *path*'s clean pages from the kernel page cache, when page cache
    counts against a memory limit (:func:`_page_cache_is_charged`).

    Under a cgroup limit (SLURM, Kubernetes), page-cache pages count toward
    it. Calling this after a streaming read, or after a block of writes,
    keeps the file's pages out of the job's budget. Pages still dirty are
    left for the kernel to write back, and a later call drops them; the file
    is not synced, which would stall each call on a network filesystem
    (~0.8 s a call on Lustre) for no gain in correctness: a killed process's
    writes are in the page cache either way.

    A no-op without such a limit, on platforms without ``posix_fadvise``
    (macOS, Windows), or when the file cannot be opened.
    """
    if not hasattr(os, "posix_fadvise") or not _page_cache_is_charged():
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def drop_read_cache(*paths: str | Path) -> None:
    """:func:`drop_file_cache` files that were only read, unless they fit
    together in what the job's memory limit leaves.

    Their pages are clean, so the kernel reclaims them before the job runs
    out: keeping files that fit costs nothing, and the next pass over them
    reads from memory. Files that do not fit would only fill the job with
    pages that are gone before they are read again. A file being written is
    evicted as it goes whatever its size (:func:`drop_file_cache`), since
    its pages cannot be reclaimed until they are on the disk. In a Slurm job
    that cannot see its limit every file is evicted.
    """
    if not _page_cache_is_charged():
        return
    headroom = _cgroup_available_bytes()
    if headroom is not None:
        try:
            if sum(os.path.getsize(path) for path in paths) <= headroom:
                return
        except OSError:
            pass
    for path in paths:
        drop_file_cache(path)


@functools.lru_cache(maxsize=None)
def _allocator_release():
    """The C allocator's call that hands freed memory back to the system:
    glibc's ``malloc_trim(0)``, macOS's ``malloc_zone_pressure_relief(NULL, 0)``,
    or ``None`` where there is none (musl, Windows)."""
    import ctypes

    try:
        libc = ctypes.CDLL(None)
    except (OSError, TypeError):  # Windows has no process-wide namespace
        return None
    for name, argtypes, restype, args in (
        ("malloc_trim", [ctypes.c_size_t], ctypes.c_int, (0,)),
        ("malloc_zone_pressure_relief", [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t, (None, 0)),
    ):
        function = getattr(libc, name, None)
        if function is not None:
            function.argtypes, function.restype = argtypes, restype
            return lambda: function(*args)
    return None


def release_freed_memory() -> None:
    """Collect garbage and return the memory freed so far to the system.

    Both glibc and macOS keep memory a process has freed, and a loop that
    allocates a different set of large arrays each time (one sample after
    another) grows its resident size from that kept memory rather than
    reusing it: twenty Scrublet runs held about twice one run's peak.
    crispyx's streaming passes return what they free as they run; call this
    for memory freed outside them, once the arrays are dropped: in a loop
    that loads, plots or fits one sample after another with other libraries
    (after ``plt.close(fig)``, say). It does nothing where the allocator has
    no such call (Windows, musl).
    """
    gc.collect()
    release = _allocator_release()
    if release is not None:
        release()


#: Seconds between two returns of freed memory during a streaming pass: the
#: memory returned is paged in again by the next chunks, so the interval
#: trades the kept memory against that time.
_RELEASE_SECONDS = 5.0


#: Growth of the swap in use during one pass past which crispyx warns.
_SWAP_GROWTH_BYTES = 1e9
_warned_swap = False


def _swap_used() -> float | None:
    """Bytes of swap in use on the system, or ``None`` when unknown."""
    try:
        return float(psutil.swap_memory().used)
    except (OSError, RuntimeError, AttributeError):
        return None


def _warn_if_swapping(start: float | None) -> None:
    """Warn, once per process, when the swap in use has grown by more than
    ``_SWAP_GROWTH_BYTES`` since ``start``: the system is writing memory
    to disk -- on macOS to files on the boot SSD -- which slows the run many
    times over and wears the drive. The swap is the whole machine's, as a
    process's own is not reported everywhere, so the message says that
    another program may have grown it."""
    global _warned_swap
    if _warned_swap or start is None:
        return
    now = _swap_used()
    if now is not None and now - start > _SWAP_GROWTH_BYTES:
        _warned_swap = True
        _messages.emit(
            f"crispyx: the machine's swap grew by {format_bytes(now - start)} during this pass. Another "
            "program may have caused it; if crispyx did, pass a lower memory_limit_gb so the run does not "
            "page to disk."
        )


class _ReleaseEvery:
    """Return the memory a streaming pass has freed to the system, at most
    every ``_RELEASE_SECONDS``: the arrays of each chunk are freed before the
    next chunk's are allocated, but the allocator keeps them (macOS most of
    all) and the resident size grows chunk after chunk, past the pass's own
    need. Only the allocator is asked (no garbage collection), so a call
    costs little, and the interval bounds it for a pass of many small
    chunks. At the same moments it checks that the pass is not pushing the
    system into swap (:func:`_warn_if_swapping`)."""

    def __init__(self) -> None:
        self._release = _allocator_release()
        self._last = -float("inf")
        self._swap_start = _swap_used()

    def __call__(self) -> None:
        if time.monotonic() - self._last >= _RELEASE_SECONDS:
            self.now()

    def now(self) -> None:
        if self._release is not None:
            self._release()
        _warn_if_swapping(self._swap_start)
        self._last = time.monotonic()


def _releasing(chunks):
    """Iterate a streaming pass's ``chunks`` (or their starts), returning the
    memory it frees to the system as it starts, every ``_RELEASE_SECONDS``
    and as it ends, also when it stops early (:class:`_ReleaseEvery`). What
    an earlier call freed is then not carried into this pass."""
    release = _ReleaseEvery()
    try:
        for chunk in chunks:
            release()
            yield chunk
    finally:
        release.now()


class _EvictEvery:
    """Count the bytes a streaming pass moves through some files and, every
    ``nbytes`` of them, evict the files ``written``
    (:func:`drop_file_cache`), so a pass over hundreds of GB keeps about
    ``nbytes`` of their pages resident rather than all of them, and the
    files ``read``, unless the job has room for them
    (:func:`drop_read_cache`).

    Call it with the size of each block read or written.
    """

    def __init__(self, *written: str | Path, read: Iterable[str | Path] = (), nbytes: int = 1 << 30) -> None:
        self.written = written
        self.read = tuple(read)
        self.nbytes = nbytes
        self._pending = 0

    def __call__(self, moved: int) -> None:
        self._pending += int(moved)
        if self._pending >= self.nbytes:
            for path in self.written:
                drop_file_cache(path)
            drop_read_cache(*self.read)
            self._pending = 0


def _estimate_gene_batch_size_fitter(
    n_samples: int,
    n_genes: int,
    n_work_arrays: int = 4,
    target_mb: float = 100.0,
) -> int:
    """Estimate optimal gene batch size based on memory constraints.
    
    Calculates batch size to keep work array memory usage under target_mb.
    Work arrays are typically (n_samples, batch_size) shaped.
    
    Parameters
    ----------
    n_samples
        Number of samples (cells) in the dataset.
    n_genes
        Total number of genes.
    n_work_arrays
        Number of work arrays allocated per batch (default 4 after optimization).
    target_mb
        Target memory usage in MB for work arrays (default 100 MB).
        
    Returns
    -------
    int
        Recommended gene batch size, clamped between 256 and n_genes.
    """
    bytes_per_gene = n_samples * 8 * n_work_arrays  # float64 = 8 bytes
    target_bytes = target_mb * 1e6
    batch_size = int(target_bytes / bytes_per_gene)
    # Clamp between 256 (minimum for efficiency) and n_genes (maximum)
    return max(256, min(batch_size, n_genes))


def _estimate_max_workers(
    n_samples: int,
    n_genes: int,
    memory_per_worker_mb: float | None = None,
    memory_limit_gb: float | None = None,
    reserved_mb: float = 0.0,
) -> int:
    """Estimate maximum number of parallel workers based on memory constraints.

    Limits worker count to prevent OOM from multiple workers each allocating
    large work arrays: as many workers as fit 80% of the budget
    (:func:`_resolve_memory_limit_bytes`), and no more than the CPUs this
    process may use.

    Parameters
    ----------
    n_samples
        Number of samples (cells) in the dataset.
    n_genes
        Total number of genes.
    memory_per_worker_mb
        Estimated memory per worker in MB. If None, calculated from data size.
    memory_limit_gb
        Explicit memory budget in GB; ``None`` uses the memory available.
    reserved_mb
        What the parent will load after this call, taken off the budget.

    Returns
    -------
    int
        Recommended maximum number of workers.
    """
    effective_mb = _resolve_memory_limit_bytes(memory_limit_gb) / 1e6 * 0.8 - reserved_mb
    if memory_per_worker_mb is None:
        # Estimate: 4 work arrays + Y subset + overhead
        n_work_arrays = 5
        memory_per_worker_mb = n_samples * n_genes * 8 * n_work_arrays / 1e6
    max_workers = max(1, int(effective_mb / memory_per_worker_mb))
    return min(max_workers, _resolve_n_jobs(None))


#: cgroup v1 files report an "unlimited" ceiling as a sentinel near 2**63
#: rather than as an absent file, so anything at or above this is no limit.
_CGROUP_UNLIMITED = 1 << 62

#: Where the cgroup hierarchy is mounted, and where this process's place in it
#: is published. Module constants so a test can point them at a tree it built.
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_CGROUP_V2_MOUNT = "/sys/fs/cgroup"
_CGROUP_V1_MEMORY_MOUNT = "/sys/fs/cgroup/memory"


def _read_cgroup_int(path: Path) -> int | None:
    """One integer from a cgroup file, or ``None`` when it cannot be used.

    Absent, unreadable, and cgroup v2's ``max`` (its word for "no limit") all
    read as ``None``; v1's ~2**63 sentinel for the same thing parses fine and
    is rejected by the caller against :data:`_CGROUP_UNLIMITED`.
    """
    try:
        raw = path.read_text().strip()
    except OSError:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_cgroup_stat(path: Path, *keys: str) -> int:
    """The sum of the ``key value`` lines ``keys`` of a cgroup
    ``memory.stat``; 0 for those that cannot be read."""
    total = 0
    try:
        with open(path) as handle:
            for line in handle:
                name, _, value = line.partition(" ")
                if name in keys:
                    total += int(value)
    except (OSError, ValueError):
        pass
    return total


def _cgroup_memory_dirs() -> list[Path]:
    """Every cgroup directory whose memory ceiling binds this process.

    Reading the hierarchy *root* alone would find a container's limit and
    nothing else: Docker and Kubernetes put the container in a cgroup
    namespace, so its own cgroup *is* what ``/sys/fs/cgroup`` shows. Slurm
    does not -- the job's ceiling sits several levels down, at
    ``/sys/fs/cgroup/system.slice/slurmstepd.scope/job_<id>/.../memory.max``
    (v2) or ``/sys/fs/cgroup/memory/slurm/uid_*/job_*/memory.limit_in_bytes``
    (v1), while the root publishes no limit at all. So the process's own path
    is resolved from ``/proc/self/cgroup``, and the whole chain up to the
    mount is returned: a limit anywhere on it binds everything below, so the
    effective allowance is the tightest of them, not the leaf's.

    Returns leaf-first, and empty off Linux or off a cgroup.
    """
    dirs: list[Path] = []
    try:
        with open(_PROC_SELF_CGROUP) as handle:
            lines = handle.read().splitlines()
    except OSError:
        return dirs
    for line in lines:
        # "<hierarchy-id>:<controllers>:<path>"; v2 is the line with no
        # controller list, v1 publishes one line per controller group.
        _, _, rest = line.partition(":")
        controllers, _, relative = rest.partition(":")
        if not relative.startswith("/"):
            continue
        if not controllers:
            mount = Path(_CGROUP_V2_MOUNT)
        elif "memory" in controllers.split(","):
            mount = Path(_CGROUP_V1_MEMORY_MOUNT)
        else:
            continue
        if not mount.is_dir():
            continue
        # Descend as far as the mount actually goes. In a cgroup namespace
        # /proc/self/cgroup still names the host-side path, none of which
        # exists under the namespaced mount, so this stops at the mount --
        # which is exactly the container's own cgroup. Off a namespace it
        # walks the whole way down to the leaf.
        leaf = mount
        for part in relative.split("/"):
            if not part:
                continue
            candidate = leaf / part
            if not candidate.is_dir():
                break
            leaf = candidate
        for directory in (leaf, *leaf.parents):
            dirs.append(directory)
            if directory == mount:
                break
    return dirs


def _cgroup_available_bytes() -> float | None:
    """Memory this process's cgroup will still grant it, or ``None``.

    Slurm, Docker and Kubernetes all cap a job's memory with a cgroup, but
    ``psutil.virtual_memory()`` reports the *host's* memory. On a shared
    compute node a job allocated 200 GB can see a machine with far more than
    that free, and sizing buffers or chunks from what it sees is how an
    auto-sized run gets OOM-killed while every crispyx budget still looks
    satisfied.

    What is returned is the *headroom* -- ceiling minus what the cgroup
    already holds -- not the ceiling, because the ceiling is what the job was
    granted in total, not what is left to allocate: a job holding 150 GB of
    its 200 GB allocation has 50 GB for the next buffer, and budgeting 200
    would OOM exactly as budgeting the host's free memory does. Usage counts
    leaves out the page cache of files (``inactive_file`` and
    ``active_file``, where pages read twice go), since what streaming an
    h5ad charges to the cgroup is reclaimed under pressure rather than
    causing it -- counting it would collapse every chunk size as soon as a
    large file had been read.
    """
    frees = [max(0.0, limit - working_set) for limit, working_set in _cgroup_limits()]
    return min(frees) if frees else None


def _cgroup_limit_bytes() -> float | None:
    """The tightest memory ceiling on this process's cgroup chain (what the
    job was granted in total, whatever it holds now), or ``None``."""
    limits = [limit for limit, _ in _cgroup_limits()]
    return min(limits) if limits else None


def _cgroup_limits():
    """``(ceiling, memory held)`` of each cgroup on this process's chain that
    sets a memory ceiling, the page cache of files left out."""
    for directory in _cgroup_memory_dirs():
        limit = _read_cgroup_int(directory / "memory.max")
        if limit is not None:  # cgroup v2
            usage = _read_cgroup_int(directory / "memory.current")
            reclaimable = _read_cgroup_stat(directory / "memory.stat", "inactive_file", "active_file")
        else:  # cgroup v1
            limit = _read_cgroup_int(directory / "memory.limit_in_bytes")
            usage = _read_cgroup_int(directory / "memory.usage_in_bytes")
            reclaimable = _read_cgroup_stat(directory / "memory.stat", "total_inactive_file", "total_active_file")
        if limit is None or not 0 < limit < _CGROUP_UNLIMITED:
            continue
        yield float(limit), max(0.0, float(usage or 0) - reclaimable)


#: What a default budget may count on when the job is at its ``memory.high``.
_THROTTLED_FLOOR_BYTES = 2e9


def _unthrottled_bytes() -> float | None:
    """What this process's cgroups can take before cgroup v2's
    ``memory.high`` (systemd's ``MemoryHigh=``), or ``None`` without one.

    Past it the kernel slows a job down rather than killing it, so a job --
    or a login session, with everything its user runs -- can be over it.
    Never less than ``_THROTTLED_FLOOR_BYTES``: a call sized from nothing
    would read its input once per row or gene.
    """
    frees = []
    for directory in _cgroup_memory_dirs():
        high = _read_cgroup_int(directory / "memory.high")
        if high:
            held = (_read_cgroup_int(directory / "memory.current") or 0) - _read_cgroup_stat(
                directory / "memory.stat", "inactive_file", "active_file")
            frees.append(max(_THROTTLED_FLOOR_BYTES, float(high - max(0, held))))
    return min(frees) if frees else None


def _slurm_allocation_bytes() -> float | None:
    """The memory Slurm allocated this job on this node, from the variables
    it exports to the job (``--mem`` as ``SLURM_MEM_PER_NODE``, ``--mem-per-cpu``
    as ``SLURM_MEM_PER_CPU`` times ``SLURM_CPUS_ON_NODE``, both in MB), or
    ``None`` outside a Slurm job or when neither is set."""
    env = os.environ
    if "SLURM_JOB_ID" not in env:
        return None
    try:
        if env.get("SLURM_MEM_PER_NODE"):
            return float(env["SLURM_MEM_PER_NODE"]) * 2**20
        if env.get("SLURM_MEM_PER_CPU") and env.get("SLURM_CPUS_ON_NODE"):
            return float(env["SLURM_MEM_PER_CPU"]) * float(env["SLURM_CPUS_ON_NODE"]) * 2**20
    except ValueError:
        pass
    return None


_warned_unknown_slurm_limit = False


def _granted_bytes() -> float | None:
    """The most memory this process's job will still grant it, when that is
    known: its headroom, the allocation less what is held now.

    The cgroup's headroom when its limit is visible
    (:func:`_cgroup_available_bytes`). Some clusters give a job a cgroup
    namespace whose limit the job cannot see from inside; Slurm's own
    record of the allocation (:func:`_slurm_allocation_bytes`), less what
    this process holds, stands in then. In a Slurm job where neither is available the allocation is
    unknown: crispyx warns once and asks for ``memory_limit_gb``, since
    sizing from the host's memory is how a run outgrows its job.
    """
    global _warned_unknown_slurm_limit
    cgroup_available = _cgroup_available_bytes()
    if cgroup_available is not None:
        return cgroup_available
    allocation = _slurm_allocation_bytes()
    if allocation is None and "SLURM_JOB_ID" in os.environ and not _warned_unknown_slurm_limit:
        _warned_unknown_slurm_limit = True
        _messages.emit(
            "crispyx: running in Slurm job "
            f"{os.environ['SLURM_JOB_ID']} but cannot see its memory limit (no cgroup "
            "limit is visible and SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU are unset); "
            "pass memory_limit_gb set to the job's --mem so crispyx does not size "
            "itself from the whole node's memory.",
        )
    return None if allocation is None else max(0.0, allocation - _resident_bytes())


def _detected_available_bytes() -> float:
    """Memory this process may actually use, in bytes.

    ``psutil.virtual_memory().available`` capped by what the job will grant
    (:func:`_granted_bytes`) and by what it can take before the kernel slows
    it down (:func:`_unthrottled_bytes`). Every crispyx auto-sizing path
    routes its host-memory reading through here so that none of them can
    budget from memory the job will not hand out.
    """
    caps = (_granted_bytes(), _unthrottled_bytes())
    return min([float(psutil.virtual_memory().available), *(cap for cap in caps if cap is not None)])


#: The default budget leaves this share of the detected memory, at least
#: ``_RESERVE_FLOOR_BYTES`` (but never more than half), to everything else.
_RESERVE_FRACTION = 0.10
_RESERVE_FLOOR_BYTES = 1e9


def _default_budget_bytes() -> float:
    """The budget when ``memory_limit_gb`` is not given: the memory the
    process may use (:func:`_detected_available_bytes`) less a reserve of a
    tenth of it, at least 1 GB. On a personal computer other programs grow
    while a call runs, and memory a budget took from them goes to swap
    (files on the boot SSD, on macOS); in a job, whatever a call does not
    count would cross the job's limit."""
    available = _detected_available_bytes()
    reserve = min(max(_RESERVE_FLOOR_BYTES, _RESERVE_FRACTION * available), 0.5 * available)
    return available - reserve


def _resident_bytes() -> int:
    """The resident memory of this process, in bytes."""
    return psutil.Process().memory_info().rss


#: What the process held once crispyx was imported (crispyx, the libraries it
#: imports, Scanpy among them, and whatever the caller loaded first): what an
#: explicit limit leaves out. Recorded once, so a budget does not change with
#: what the session holds later -- data loaded, or memory a call freed that
#: the allocator keeps -- nor with the order the libraries were imported in.
_import_footprint: int = 0


def _record_import_footprint() -> None:
    global _import_footprint
    _import_footprint = _resident_bytes()


#: A worker's size once measured (MB): kept only when the measurement ran.
_measured_worker_mb: float | None = None


def _worker_base_mb() -> float:
    """Resident size of one worker process before its tasks, in MB.

    A joblib (loky) worker imports crispyx, and Scanpy with it, to unpickle
    its function, and holds nothing of the caller's data. So it is measured
    once per session in a fresh interpreter that does the same, rather than
    taken from this process, whose size counts whatever the caller loaded
    first. When that interpreter cannot run within a minute, this process's
    import footprint stands in (never less, so it errs towards fewer
    workers) for this call only: the next call measures again.
    """
    global _measured_worker_mb
    if _measured_worker_mb is not None:
        return _measured_worker_mb
    code = "import crispyx, psutil; print(psutil.Process().memory_info().rss)"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                              timeout=60, check=True)
        _measured_worker_mb = int(done.stdout.split()[-1]) / 1e6
        return _measured_worker_mb
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return _import_footprint / 1e6


def _baseline_bytes() -> int:
    """What an explicit limit leaves out: what the process held once
    crispyx was imported."""
    return _import_footprint


def _given_limit_bytes(memory_limit_gb: float | None) -> float:
    """*memory_limit_gb* in bytes as given, capped by the job's whole
    allocation (its cgroup ceiling, else Slurm's record), not by what it has
    free now (the detected memory when ``None``): for a size that identifies
    a result (PCA's method and chunk), which must not move with crispyx's
    footprint or with what the session holds."""
    if memory_limit_gb is None:
        return _default_budget_bytes()
    ceiling = _cgroup_limit_bytes()
    if ceiling is None:
        ceiling = _slurm_allocation_bytes()
    return memory_limit_gb * 1e9 if ceiling is None else min(memory_limit_gb * 1e9, ceiling)


def _resolve_memory_limit_bytes(memory_limit_gb: float | None, name: str | None = None) -> float:
    """The bytes a call may allocate, in bytes.

    *memory_limit_gb* is the limit on the whole process, as a job's
    ``--mem`` is: capped by the job's whole allocation
    (:func:`_given_limit_bytes`), what the process held once crispyx was
    imported (:func:`_baseline_bytes`) is taken off it, as the detected memory
    already leaves out what the process holds. ``None`` is the detected
    memory less a reserve for the rest of the system
    (:func:`_default_budget_bytes`). Data the caller loads afterwards is not
    counted. Either way the result
    is capped by what the job will grant when that is known, so a budget can
    never exceed what the job may actually allocate -- see
    :func:`_granted_bytes`.

    Parameters
    ----------
    memory_limit_gb
        Memory limit of the process in gigabytes, or ``None`` for auto-detect.
    name
        The function asking, named in the :class:`MemoryError`.

    Returns
    -------
    float
        Memory budget in bytes.

    Raises
    ------
    MemoryError
        When *memory_limit_gb* is no more than the process held once crispyx
        was imported: no
        budget is left, and a call sized from none would read its input once
        per row or gene.
    """
    if memory_limit_gb is None:
        return _default_budget_bytes()
    # The limit, capped by the job's whole allocation, less the footprint;
    # then capped by the job's headroom, which leaves out all it holds.
    limit, baseline = _given_limit_bytes(memory_limit_gb), _baseline_bytes()
    if baseline >= limit:
        capped = "" if limit >= memory_limit_gb * 1e9 else f" (the job's allocation, {limit / 1e9:.2f} GB)"
        raise MemoryError(
            ("" if name is None else f"{name}: ")
            + f"memory_limit_gb={memory_limit_gb:g}{capped} leaves nothing to work with: the process held "
            f"{baseline / 1e9:.2f} GB of it once crispyx was imported. The limit is the whole process's; raise it."
        )
    granted = _granted_bytes()
    return limit - baseline if granted is None else min(limit - baseline, granted)



class Budget:
    """The memory one call may use, handed out by name.

    Resolved once from ``memory_limit_gb``, as
    :func:`_resolve_memory_limit_bytes` resolves it. :meth:`take` books what
    the call holds, until :meth:`release`; :meth:`share` gives a step a part
    of what is left, which the step frees before the next. Each is
    written in a ledger that :meth:`report` prints with ``verbose >= 2``, so
    the user sees where the memory went and a reader of the code that the
    shares of one call fit in it.
    """

    def __init__(self, memory_limit_gb: float | None, name: str) -> None:
        self.name = name
        self.total = _resolve_memory_limit_bytes(memory_limit_gb, name)
        self._held: dict[str, float] = {}
        self._ledger: list[str] = []

    @property
    def left(self) -> float:
        """The bytes the budget holds for no item."""
        return self.total - sum(self._held.values())

    def take(self, nbytes: float, item: str) -> float:
        """Book ``nbytes`` as held by ``item`` until :meth:`release`, and
        return them. Nothing is refused: what the call shares out after
        shrinks to its floor, and the ledger shows it."""
        self._held[item] = self._held.get(item, 0.0) + nbytes
        self._ledger.append(f"{item}, {format_bytes(nbytes)} held")
        return nbytes

    def release(self, item: str) -> None:
        """Book as freed what ``item`` held."""
        self._ledger.append(f"{item}, {format_bytes(self._held.pop(item))} freed")

    def share(self, fraction: float, item: str, *, floor: float = 0.0) -> float:
        """The bytes a step may use and free before the next: ``fraction``
        of what is left, and no less than ``floor`` of the budget."""
        nbytes = max(fraction * self.left, floor * self.total)
        self._ledger.append(f"{item}, {format_bytes(nbytes)}")
        return nbytes

    def report(self, verbose: int | bool) -> None:
        """Print the ledger, one line, with ``verbose >= 2``."""
        if self._ledger:
            _messages.vprint(
                verbose, self.name, f"memory budget {format_bytes(self.total)}: " + "; ".join(self._ledger), level=2,
            )

__all__ = [
    "DiskEstimate",
    "assess_bytes",
    "estimate_bytes",
    "format_bytes",
    "estimate_sparse_output_bytes",
    "warn_if_disk_space_low",
]
