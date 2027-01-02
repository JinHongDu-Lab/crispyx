"""The auto-sizing budgets must respect a cgroup allowance, not host memory.

Slurm, Docker and Kubernetes cap a job's memory with a cgroup while
``psutil.virtual_memory()`` keeps reporting the whole machine. Budgeting from
the host reading is how an auto-sized run gets OOM-killed on a shared compute
node with every crispyx budget still apparently satisfied.

The trees built here are the real layouts: a container's own cgroup is
namespaced onto the hierarchy root, while a Slurm job's sits several levels
down and the root publishes no limit at all.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crispyx._core import budget as _memory
from crispyx.io.convert import _conversion_buffer_budget_bytes

GIB = 1024**3


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    """A fake cgroup hierarchy: write ``/proc/self/cgroup`` and any files."""
    v2_mount = tmp_path / "v2"
    v1_mount = tmp_path / "v1" / "memory"
    proc = tmp_path / "proc_self_cgroup"
    v2_mount.mkdir(parents=True)
    v1_mount.mkdir(parents=True)
    monkeypatch.setattr(_memory, "_PROC_SELF_CGROUP", str(proc))
    monkeypatch.setattr(_memory, "_CGROUP_V2_MOUNT", str(v2_mount))
    monkeypatch.setattr(_memory, "_CGROUP_V1_MEMORY_MOUNT", str(v1_mount))

    class _Hierarchy:
        v2 = v2_mount
        v1 = v1_mount

        @staticmethod
        def proc_says(*lines: str) -> None:
            proc.write_text("\n".join(lines) + "\n")

        @staticmethod
        def write(directory: Path, **files: str) -> Path:
            directory.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (directory / name.replace("_", ".", 1)).write_text(content)
            return directory

    return _Hierarchy


def test_no_cgroup_reads_as_no_limit(cgroup):
    # /proc/self/cgroup absent: not Linux, or no cgroup support.
    assert _memory._cgroup_available_bytes() is None


def test_slurm_v2_job_limit_below_the_root_is_found(cgroup):
    """The regression: a Slurm job's ceiling is not at the hierarchy root.

    Slurm does not enter a cgroup namespace, so /sys/fs/cgroup is the host
    root -- which has no memory.max at all -- and the job's ceiling lives
    under system.slice/slurmstepd.scope/job_<id>/.
    """
    cgroup.proc_says("0::/system.slice/slurmstepd.scope/job_4242/step_0/user/task_0")
    cgroup.write(cgroup.v2 / "system.slice/slurmstepd.scope/job_4242",
                 memory_max=str(200 * GIB), memory_current="0")
    cgroup.write(cgroup.v2 / "system.slice/slurmstepd.scope/job_4242/step_0/user/task_0",
                 memory_max="max")
    assert not (cgroup.v2 / "memory.max").exists()  # the root knows nothing
    assert _memory._cgroup_available_bytes() == pytest.approx(200 * GIB)


def test_slurm_v1_job_limit_below_the_root_is_found(cgroup):
    cgroup.proc_says("7:memory:/slurm/uid_1000/job_4242/step_0")
    cgroup.write(cgroup.v1 / "slurm/uid_1000/job_4242",
                 memory_limit_in_bytes=str(200 * GIB), memory_usage_in_bytes="0")
    cgroup.write(cgroup.v1 / "slurm/uid_1000/job_4242/step_0")
    assert _memory._cgroup_available_bytes() == pytest.approx(200 * GIB)


def test_container_cgroup_is_read_from_the_namespaced_root(cgroup):
    """Docker/Kubernetes: the path in /proc/self/cgroup is the host's."""
    cgroup.proc_says("0::/docker/2f9c1e4b5a6d")  # does not exist under the mount
    cgroup.write(cgroup.v2, memory_max=str(64 * GIB), memory_current="0")
    assert _memory._cgroup_available_bytes() == pytest.approx(64 * GIB)


def test_the_tightest_ancestor_limit_wins(cgroup):
    """A parent's ceiling binds its children, however large the leaf's is."""
    cgroup.proc_says("0::/pod/container")
    cgroup.write(cgroup.v2 / "pod", memory_max=str(100 * GIB), memory_current="0")
    cgroup.write(cgroup.v2 / "pod/container",
                 memory_max=str(200 * GIB), memory_current="0")
    assert _memory._cgroup_available_bytes() == pytest.approx(100 * GIB)


def test_v2_max_means_unlimited(cgroup):
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max="max", memory_current=str(8 * GIB))
    assert _memory._cgroup_available_bytes() is None


def test_v1_unlimited_sentinel_is_ignored(cgroup):
    # cgroup v1 writes a value near 2**63 rather than a word when unlimited.
    cgroup.proc_says("7:memory:/")
    cgroup.write(cgroup.v1, memory_limit_in_bytes=str(2**63 - 4096))
    assert _memory._cgroup_available_bytes() is None


def test_unparseable_cgroup_file_is_ignored(cgroup):
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max="not-a-number")
    assert _memory._cgroup_available_bytes() is None


def test_headroom_excludes_memory_the_job_already_holds(cgroup):
    """The ceiling is what the job was granted; what is left is what matters.

    A job holding 150 GB of a 200 GB allocation can allocate 50 GB more, not
    200 -- budgeting the ceiling OOMs exactly as budgeting host memory does.
    """
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max=str(200 * GIB), memory_current=str(150 * GIB))
    assert _memory._cgroup_available_bytes() == pytest.approx(50 * GIB)


def test_reclaimable_page_cache_does_not_count_as_held(cgroup):
    """Streaming an h5ad charges page cache to the cgroup; it is not a loss.

    Without this, every chunk size would collapse as soon as one large file
    had been read.
    """
    cgroup.proc_says("0::/")
    cgroup.write(
        cgroup.v2,
        memory_max=str(200 * GIB),
        memory_current=str(160 * GIB),
        memory_stat=f"anon {20 * GIB}\nfile {140 * GIB}\ninactive_file {140 * GIB}\n",
    )
    assert _memory._cgroup_available_bytes() == pytest.approx(180 * GIB)


def test_page_cache_read_twice_does_not_count_as_held(cgroup):
    """The kernel moves pages read twice to its active list, and reclaims
    them too: a counts file two calls read must not shrink the third's budget."""
    cgroup.proc_says("0::/")
    cgroup.write(
        cgroup.v2,
        memory_max=str(200 * GIB),
        memory_current=str(160 * GIB),
        memory_stat=f"anon {20 * GIB}\ninactive_file {30 * GIB}\nactive_file {110 * GIB}\n",
    )
    assert _memory._cgroup_available_bytes() == pytest.approx(180 * GIB)


def test_v1_reclaimable_page_cache_uses_the_v1_stat_key(cgroup):
    cgroup.proc_says("7:memory:/")
    cgroup.write(
        cgroup.v1,
        memory_limit_in_bytes=str(200 * GIB),
        memory_usage_in_bytes=str(160 * GIB),
        memory_stat=f"total_inactive_file {100 * GIB}\ntotal_active_file {40 * GIB}\n",
    )
    assert _memory._cgroup_available_bytes() == pytest.approx(180 * GIB)


def test_a_partially_torn_down_job_tree_still_finds_the_job_limit(cgroup):
    """The descent stops at the deepest directory that exists, not at the root.

    A step's leaf directories come and go while the job's own cgroup stays;
    falling straight back to the mount when the full path is missing would
    lose the job ceiling and report the host again.
    """
    cgroup.proc_says("0::/system.slice/slurmstepd.scope/job_4242/step_0/user/task_0")
    cgroup.write(cgroup.v2 / "system.slice/slurmstepd.scope/job_4242",
                 memory_max=str(200 * GIB), memory_current="0")
    # step_0/user/task_0 was never created.
    assert _memory._cgroup_available_bytes() == pytest.approx(200 * GIB)


def test_an_unmounted_hierarchy_reads_as_no_limit(cgroup, monkeypatch):
    """/proc/self/cgroup can name a hierarchy that is not mounted here."""
    cgroup.proc_says("0::/some/path")
    monkeypatch.setattr(_memory, "_CGROUP_V2_MOUNT", "/nonexistent/cgroup")
    assert _memory._cgroup_available_bytes() is None


@pytest.mark.parametrize("layout, files", [
    ("v2 root publishes no memory.max", {}),
    ("v1 root publishes the unlimited sentinel",
     {"memory_limit_in_bytes": str(2**63 - 4096)}),
])
def test_an_uncapped_linux_host_is_unchanged_by_cgroup_detection(cgroup, layout, files):
    """Bare metal must budget from psutil exactly as it did before.

    The overwhelmingly common case: a Linux box with a cgroup hierarchy
    mounted but no memory ceiling anywhere on this process's path.
    """
    if files:
        cgroup.proc_says("7:memory:/user.slice/user-1000.slice/session-2.scope")
        cgroup.write(cgroup.v1, **files)
        cgroup.write(cgroup.v1 / "user.slice/user-1000.slice/session-2.scope")
    else:
        cgroup.proc_says("0::/user.slice/user-1000.slice/session-2.scope")
        cgroup.write(cgroup.v2 / "user.slice/user-1000.slice/session-2.scope")
    assert _memory._cgroup_available_bytes() is None, layout


def test_detected_memory_is_capped_by_the_cgroup(cgroup, monkeypatch):
    """A 200G job on a node reporting 1 TB free must budget from 200G."""
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max=str(200 * GIB), memory_current="0")
    import psutil

    class _HostMemory:
        available = 1024 * GIB  # 1 TB free on the shared node

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _HostMemory())
    assert _memory._detected_available_bytes() == pytest.approx(200 * GIB)
    assert _memory._resolve_memory_limit_bytes(None) == pytest.approx(0.9 * 200 * GIB)  # less the reserve


def test_explicit_limit_larger_than_the_cgroup_is_capped(monkeypatch):
    """An over-large memory_limit_gb cannot buy memory the cgroup won't grant.

    Passing memory_limit_gb=400 to a job allocated 200G is a real and
    already-observed mistake; it must not size buffers past the allocation.
    """
    monkeypatch.setattr(_memory, "_cgroup_available_bytes", lambda: float(200 * GIB))
    assert _memory._resolve_memory_limit_bytes(400) == pytest.approx(200 * GIB)
    # Under the ceiling, the explicit value still wins.
    assert _memory._resolve_memory_limit_bytes(100) == pytest.approx(100e9)


def test_conversion_buffer_budget_is_capped_by_the_cgroup(monkeypatch):
    monkeypatch.setattr(_memory, "_cgroup_available_bytes", lambda: float(200 * GIB))
    # Half of the requested 400 GB would be 200 GB, over the whole allocation.
    assert _conversion_buffer_budget_bytes(400) == pytest.approx(0.5 * 200 * GIB)
    # Half of a request that fits is unchanged.
    assert _conversion_buffer_budget_bytes(80) == pytest.approx(40e9)


def test_explicit_limit_leaves_out_what_the_process_holds(monkeypatch):
    """memory_limit_gb is the process's limit (a job's --mem): what the
    process held once crispyx was imported is not budget, and the budget does not move with what the
    session holds later (data, or memory a call freed that the allocator
    keeps)."""
    monkeypatch.undo()  # conftest sets crispyx's footprint to 0
    monkeypatch.setattr(_memory, "_cgroup_available_bytes", lambda: None)
    monkeypatch.setattr(_memory, "_import_footprint", int(0.4e9))
    monkeypatch.setattr(_memory, "_resident_bytes", lambda: int(5e9))  # the session grew since
    assert _memory._resolve_memory_limit_bytes(1) == pytest.approx(0.6e9)
    assert _conversion_buffer_budget_bytes(1) == pytest.approx(0.3e9)
    # Sizes that identify a result take the limit as given.
    assert _memory._given_limit_bytes(1) == pytest.approx(1e9)
    # A limit within crispyx's own footprint is an error, not a budget of 0
    # that would size a conversion to one gene per pass.
    with pytest.raises(MemoryError, match=r"memory_limit_gb=0.1 leaves nothing to work with: the process held "
                                          r"0.40 GB of it once crispyx was imported"):
        _memory._resolve_memory_limit_bytes(0.1)


def test_a_limit_as_given_is_capped_by_the_cgroup_ceiling_not_its_headroom(monkeypatch):
    """PCA's method and chunk take the limit as given: under a 16 GB cgroup,
    12 GB stays 12 GB however much the job holds, while a call's budget is
    still capped by what is free."""
    for working_set, budget in ((0.4e9, 12e9), (8.4e9, 7.6e9)):
        monkeypatch.setattr(_memory, "_cgroup_limits", lambda w=working_set: iter([(16e9, w)]))
        assert _memory._given_limit_bytes(12) == pytest.approx(12e9)
        assert _memory._resolve_memory_limit_bytes(12) == pytest.approx(budget)
    # A limit over the ceiling is capped by it.
    assert _memory._given_limit_bytes(20) == pytest.approx(16e9)


def test_a_small_limit_runs_with_the_real_footprint(tmp_path, monkeypatch):
    """The suite zeroes the footprint for its tiny limits: with the real one a
    conversion at 1 GB still runs, and a limit within it is refused."""
    import anndata as ad
    import scipy.sparse as sp

    from crispyx.io.convert import convert_to_csc, convert_to_csr

    monkeypatch.undo()
    footprint = _memory._baseline_bytes()
    assert 0.1e9 < footprint < 1e9
    x = sp.random(2000, 500, density=0.05, format="csr", random_state=0, dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData(x).write_h5ad(path)
    convert_to_csc(path, output_path=tmp_path / "csc.h5ad", memory_limit_gb=1, verbose=False).close()
    back = convert_to_csr(tmp_path / "csc.h5ad", output_path=tmp_path / "csr.h5ad", memory_limit_gb=1,
                          verbose=False)
    back.close()
    assert (ad.read_h5ad(tmp_path / "csr.h5ad").X != x).nnz == 0
    with pytest.raises(MemoryError, match=r"^pp\.convert_to_csc: memory_limit_gb=.* leaves nothing to work with"):
        convert_to_csc(path, output_path=tmp_path / "refused.h5ad", memory_limit_gb=footprint / 1e9 * 0.9,
                       verbose=False)


@pytest.fixture(scope="module")
def import_footprints():
    """The import footprint of a fresh interpreter importing crispyx alone,
    and after Scanpy and its stack. Each interpreter takes seconds to start,
    so both start at once, and run while the test that first asks for them
    goes on."""
    import subprocess
    import sys

    def start(first):
        code = f"{first}\nimport crispyx\nfrom crispyx import _memory\nprint(_memory._baseline_bytes())"
        return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=Path(_memory.__file__).parents[1])

    started = {"alone": start(""), "after": start("import numpy, pandas, scipy, anndata, scanpy")}

    def footprint(name):
        out, err = started[name].communicate()
        assert started[name].returncode == 0, err
        return int(out.split()[-1])

    yield footprint
    for process in started.values():
        process.kill()
        process.communicate()


def test_a_worker_is_sized_without_the_callers_data(monkeypatch, import_footprints):
    """A worker imports crispyx and holds none of the caller's data: 20 GB
    loaded before crispyx does not make each worker 20 GB. When no fresh
    interpreter can run, the footprint stands in. (Takes
    ``import_footprints`` so that its interpreters start meanwhile.)"""
    monkeypatch.setattr(_memory, "_import_footprint", int(20e9))
    monkeypatch.setattr(_memory, "_measured_worker_mb", None)
    real_run = _memory.subprocess.run

    def no_interpreter(*args, **kwargs):
        raise _memory.subprocess.TimeoutExpired("python", 60)

    # A failed measurement stands in for one call and is not kept ...
    monkeypatch.setattr(_memory.subprocess, "run", no_interpreter)
    assert _memory._worker_base_mb() == pytest.approx(20e3)
    assert _memory._measured_worker_mb is None
    # ... so the next call measures, and that is kept.
    monkeypatch.setattr(_memory.subprocess, "run", real_run)
    measured = _memory._worker_base_mb()
    assert 100 < measured < 2000 and _memory._measured_worker_mb == measured
    monkeypatch.setattr(_memory.subprocess, "run", no_interpreter)
    assert _memory._worker_base_mb() == measured


def test_the_import_footprint_does_not_depend_on_the_import_order(import_footprints):
    """The footprint is what the process holds once crispyx is imported, so
    libraries the caller imported first (Scanpy) are in it all the same."""
    alone, after = import_footprints("alone"), import_footprints("after")
    assert alone > 0.1e9 and abs(after - alone) < 0.1e9


def test_no_cgroup_leaves_every_budget_untouched(monkeypatch):
    monkeypatch.setattr(_memory, "_cgroup_available_bytes", lambda: None)
    assert _memory._resolve_memory_limit_bytes(170) == pytest.approx(170e9)
    assert _conversion_buffer_budget_bytes(170) == pytest.approx(85e9)
    assert np.isfinite(_memory._resolve_memory_limit_bytes(None))


@pytest.fixture
def no_slurm(monkeypatch):
    for name in ("SLURM_JOB_ID", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_memory, "_warned_unknown_slurm_limit", False)
    monkeypatch.setattr(_memory, "_cgroup_available_bytes", lambda: None)
    return monkeypatch


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"SLURM_MEM_PER_NODE": "143360"}, 140 * GIB),  # --mem=140G
        ({"SLURM_MEM_PER_CPU": "4096", "SLURM_CPUS_ON_NODE": "32"}, 128 * GIB),  # --mem-per-cpu=4G -c 32
    ],
    ids=["mem", "mem-per-cpu"],
)
def test_slurm_allocation_stands_in_for_an_invisible_cgroup(no_slurm, env, expected):
    """A job whose cgroup limit it cannot see (a cgroup namespace) is still
    held to its Slurm allocation."""
    no_slurm.setenv("SLURM_JOB_ID", "42")
    for name, value in env.items():
        no_slurm.setenv(name, value)
    # What is left of it: the allocation less what the process holds.
    no_slurm.setattr(_memory, "_resident_bytes", lambda: int(0.5e9))
    assert _memory._granted_bytes() == pytest.approx(expected - 0.5e9)
    assert _memory._resolve_memory_limit_bytes(400) == pytest.approx(expected - 0.5e9)
    assert _memory._resolve_memory_limit_bytes(100) == pytest.approx(100e9)


def test_a_limit_over_the_slurm_allocation_gives_no_more_than_the_allocation(no_slurm):
    """--mem=16G, 0.4 GB footprint: overstating the limit as 20 GB gives what
    16 GB gives, the allocation less the footprint, not the whole allocation."""
    no_slurm.setenv("SLURM_JOB_ID", "42")
    no_slurm.setenv("SLURM_MEM_PER_NODE", str(16 * 1024))
    no_slurm.setattr(_memory, "_cgroup_limits", lambda: iter([]))
    no_slurm.setattr(_memory, "_import_footprint", int(0.4e9))
    no_slurm.setattr(_memory, "_resident_bytes", lambda: int(0.4e9))
    exact = _memory._resolve_memory_limit_bytes(16 * GIB / 1e9)
    assert exact == pytest.approx(16 * GIB - 0.4e9)
    assert _memory._resolve_memory_limit_bytes(20) == pytest.approx(exact)


def test_unknown_slurm_allocation_asks_for_memory_limit_gb(no_slurm):
    no_slurm.setenv("SLURM_JOB_ID", "42")
    with pytest.warns(UserWarning, match="pass memory_limit_gb"):
        assert _memory._granted_bytes() is None
    # An explicit limit is taken as given.
    assert _memory._resolve_memory_limit_bytes(100) == pytest.approx(100e9)


def test_outside_slurm_nothing_is_granted_or_warned(no_slurm, recwarn):
    assert _memory._granted_bytes() is None
    assert not recwarn


@pytest.fixture
def evictions(monkeypatch):
    """The sizes of the files evicted, on any platform."""
    import os

    # decided once per process: decided again under the test's limit
    monkeypatch.setattr(_memory, "_page_cache_is_charged", _memory._page_cache_is_charged.__wrapped__)
    sizes = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, *args: sizes.append(os.fstat(fd).st_size), raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    return sizes


@pytest.mark.parametrize(
    "headroom, slurm, evicted",
    [(None, False, False), (10.0, False, False), (9.0, False, True), (10.0, True, False), (None, True, True)],
    ids=["personal-machine", "fits-the-job", "exceeds-the-job", "slurm-fits", "slurm-limit-hidden"],
)
def test_a_file_read_is_evicted_only_when_the_job_has_no_room_for_it(
    no_slurm, tmp_path, evictions, headroom, slurm, evicted,
):
    """A file that fits is kept, so a second pass over it reads from memory;
    without a memory limit the kernel manages page cache on its own."""
    no_slurm.setattr(_memory, "_cgroup_available_bytes", lambda: headroom)
    if slurm:
        no_slurm.setenv("SLURM_JOB_ID", "42")
        no_slurm.setenv("SLURM_MEM_PER_NODE", "1024")
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 10)
    _memory.drop_read_cache(path)
    assert evictions == ([10] if evicted else [])


@pytest.mark.parametrize("high, evicted", [("max", False), (130, False), (120, True), (90, True)])
def test_memory_high_bounds_what_stays_cached_and_no_budget(
    cgroup, tmp_path, monkeypatch, evictions, high, evicted,
):
    """Past memory.high the kernel slows a job down: a file that would take it
    there is evicted. A job can stay past it (100 held, 90 allowed), so no
    budget comes from it: a call would get nothing to work with."""
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 25)
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max="200", memory_high=str(high), memory_current="140",
                 memory_stat="anon 100\ninactive_file 30\nactive_file 10\n")
    assert _memory._cgroup_available_bytes() == 100 and _memory._cgroup_limit_bytes() == 200
    _memory.drop_read_cache(path)
    assert evictions == ([25] if evicted else [])


@pytest.mark.parametrize("headroom, evicted", [(15.0, [3, 10, 6]), (16.0, [3])], ids=["exceed-together", "fit-together"])
def test_a_pass_evicts_what_it_writes_and_keeps_what_it_reads_if_all_of_it_fits(
    no_slurm, tmp_path, evictions, headroom, evicted,
):
    """Files read are weighed together, as each may fit alone; a file being
    written is evicted whatever its size, as dirty pages cannot be reclaimed."""
    no_slurm.setattr(_memory, "_cgroup_available_bytes", lambda: headroom)
    paths = {}
    for name, size in {"written": 3, "a": 10, "b": 6}.items():
        paths[name] = tmp_path / name
        paths[name].write_bytes(b"x" * size)
    evict = _memory._EvictEvery(paths["written"], read=[paths["a"], paths["b"]], nbytes=100)
    evict(99)
    assert evictions == []
    evict(1)
    assert evictions == evicted


@pytest.mark.parametrize("fits", [True, False])
def test_nb_offset_test_keeps_the_counts_it_reads_again(cgroup, tmp_path, monkeypatch, evictions, fits):
    """Its size-factor pass and its controls' pass each evicted the counts
    under any memory limit, so the fits read them from disk again."""
    import anndata as ad
    import pandas as pd

    import crispyx as cx

    rng = np.random.default_rng(0)
    labels = np.repeat(["ctrl", "A", "B"], 40)
    path = tmp_path / "counts.h5ad"
    ad.AnnData(rng.poisson(3.0, (120, 20)).astype(np.float32),
               obs=pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(120)])).write_h5ad(path)
    size = path.stat().st_size
    monkeypatch.setitem(_memory._EvictEvery.__init__.__kwdefaults__, "nbytes", 1)  # at every chunk
    held = 100 * GIB - (size if fits else size - 1)
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max=str(100 * GIB), memory_current=str(held))
    monkeypatch.setattr(_memory, "_resolve_memory_limit_bytes", lambda limit, name=None: 1e9)
    cx.nb_offset_test(path, perturbation_column="perturbation", control_label="ctrl",
                      output_path=tmp_path / "out.h5ad", verbose=False)
    assert evictions.count(size) == (0 if fits else 2)


def test_a_budget_books_what_a_call_holds_and_shares_out_what_is_left(monkeypatch, capsys):
    """take and release move what is held; share gives a step a fraction of
    what is left, and no less than its floor of the whole; the ledger lists
    each in order, printed at verbose 2 only."""
    monkeypatch.setattr(_memory, "_resolve_memory_limit_bytes", lambda limit, name=None: 1000.0)
    budget = _memory.Budget(1.0, "f")
    assert budget.take(300, "a") == 300 and budget.left == 700
    assert budget.share(0.5, "b") == 350
    budget.take(650, "c")
    assert budget.share(0.5, "d", floor=0.1) == 100  # half of the 50 left is under the floor
    budget.release("a")
    assert budget.left == 350
    budget.report(True)
    assert capsys.readouterr().out == ""
    budget.report(2)
    assert capsys.readouterr().out == (
        "[cx] f: memory budget 1.0 KB: a, 300 B held; b, 350 B; c, 650 B held; d, 100 B; a, 300 B freed\n"
    )


@pytest.mark.parametrize("fits, linked", [(True, False), (False, False), (False, True)])
def test_scrub_multiplets_evicts_the_counts_it_reads_and_its_scratch_file(cgroup, tmp_path, monkeypatch, evictions, fits, linked):
    """On a server with a memory limit for each user, its reads of a file of 200 GB filled the limit with page cache. Of a standardized
    file, whose matrix is a link, the pages are those of its source."""
    import anndata as ad
    import pandas as pd

    import crispyx as cx
    from crispyx.io.convert import _write_linked_h5ad
    from crispyx.preprocessing import multiplets

    rng, n = np.random.default_rng(0), 240
    obs = pd.DataFrame({"guide": np.resize(["a", "b", "c"], n), "lane": np.repeat(["L1", "L2"], n // 2)},
                       index=[f"c{i}" for i in range(n)])
    path = tmp_path / "counts.h5ad"
    adata = ad.AnnData(rng.poisson(40.0, (n, 50)).astype(np.float32), obs=obs)
    adata.write_h5ad(path)
    size = path.stat().st_size
    if linked:
        path = tmp_path / "linked.h5ad"
        _write_linked_h5ad(tmp_path / "counts.h5ad", path, obs=adata.obs, var=adata.var, uns={})
    monkeypatch.setitem(_memory._EvictEvery.__init__.__kwdefaults__, "nbytes", 1)  # at every read and write
    monkeypatch.setattr(multiplets, "_READ_CELLS", 60)
    cgroup.proc_says("0::/")
    cgroup.write(cgroup.v2, memory_max=str(100 * GIB), memory_current=str(100 * GIB - (size if fits else size - 1)))
    # room for the counts of 120 cells, the first lane's: a scratch file for both
    monkeypatch.setattr(multiplets, "_resolve_memory_limit_bytes", lambda limit, name: 1.5 * 12_000 * 120.5)
    cx.pp.scrub_multiplets(path, batch_key="lane", guide_column="guide", inplace=False, verbose=False)
    assert evictions.count(size) == (0 if fits else 5)  # a read for the genes, and four for the counts
    assert [s for s in evictions if s != size] == [12_000, 24_000, 36_000, 48_000, 48_000, 48_000]  # the scratch file: four writes, and two lanes read
