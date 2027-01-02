"""Temporary files must not outlive a call that fails partway, and every one
comes from the scratch helper that places, names and sweeps it."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx.io.convert as cxm_io_convert
from crispyx._core.messages import shown_path
from crispyx.io import files
from crispyx.io.files import _HOST_TAG, scratch
from crispyx.io.subset import sort_by_perturbation
from crispyx.preprocessing import qc


def _write_counts(path: Path, *, n_cells: int = 60, n_genes: int = 12) -> Path:
    rng = np.random.default_rng(0)
    counts = sp.csr_matrix(rng.poisson(1.0, (n_cells, n_genes)).astype(np.float32))
    labels = np.array(["ctrl", "A", "B"] * (n_cells // 3))
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    ad.AnnData(counts, obs=obs, var=var).write(path)
    return path


def test_qc_gene_filter_cache_is_removed_when_filling_it_fails(tmp_path, monkeypatch):
    path = _write_counts(tmp_path / "counts.h5ad")
    cache_root = tmp_path / "tmpdir"
    cache_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(cache_root))

    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(qc, "_ensure_csr", boom)
    with pytest.raises(RuntimeError, match="injected"):
        qc._filter_genes_with_cache(
            path,
            min_cells=1,
            cell_mask=np.ones(60, dtype=bool),
            gene_cell_counts=np.full(12, 10),
            output_path=tmp_path / "out.h5ad",
            cache_mode="disk",
            verbose=False,
        )
    assert not list(cache_root.iterdir())


def test_qc_gene_filter_leaves_no_cache_whichever_opening_of_the_source_fails(tmp_path, monkeypatch):
    """The source can fail to open at any of the gene filter's reads of it,
    the pass's own included: no cache is left behind, though the error is
    still held (as a notebook holds the last)."""
    path = _write_counts(tmp_path / "counts.h5ad")
    cache_root = tmp_path / "tmpdir"
    cache_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(cache_root))
    read_backed, opened, failing = qc.read_backed, [], 0

    def opening(source):
        opened.append(source)
        if len(opened) == failing:
            raise OSError(5, "Input/output error")
        return read_backed(source)

    def run():
        return qc._filter_genes_with_cache(
            path, min_cells=1, cell_mask=np.ones(60, dtype=bool), gene_cell_counts=np.full(12, 10),
            output_path=tmp_path / "out.h5ad", cache_mode="disk", verbose=False,
        )

    monkeypatch.setattr(qc, "read_backed", opening)
    run().chunk_cache.cleanup()
    n_opens = len(opened)
    for failing in range(1, n_opens + 1):
        opened.clear()
        with pytest.raises(OSError, match="Input/output error") as held:
            run()
        assert held.value.__traceback__ is not None
        assert not list(cache_root.iterdir()), f"opening {failing} of {n_opens}"


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_qc_summary_leaves_no_cache_when_ordering_the_kept_cells_fails(tmp_path, monkeypatch, error):
    """Between the gene filter's pass, which fills the disk cache, and the
    write that reads it, the kept cells are put in perturbation order -- a
    sort of millions of cells: a failure there removes the cache too, though
    the error is still held (as a notebook holds the last)."""
    path = _write_counts(tmp_path / "counts.h5ad")
    cache_root = tmp_path / "tmpdir"
    cache_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(cache_root))
    cached = []
    filter_genes = qc._filter_genes_with_cache

    def filtering(*args, **kwargs):
        result = filter_genes(*args, **kwargs)
        cached.append(result.chunk_cache is not None)
        return result

    def ordering(*args, **kwargs):
        raise error()

    monkeypatch.setattr(qc, "_filter_genes_with_cache", filtering)
    monkeypatch.setattr(qc, "_kept_order", ordering)
    with pytest.raises(error) as held:
        qc.quality_control_summary(
            path, min_genes=1, min_cells_per_perturbation=1, min_cells_per_gene=1,
            perturbation_column="perturbation", control_label="ctrl", output_path=tmp_path / "out.h5ad",
            cache_mode="disk", force_streaming=True, sort_by_perturbation=True, verbose=False,
        )
    assert held.value.__traceback__ is not None and cached == [True]
    assert not list(cache_root.iterdir())


@pytest.mark.parametrize("failing", ["disk warning", "second file"])
def test_qc_disk_cache_that_fails_to_open_removes_its_folder(tmp_path, monkeypatch, failing):
    """A failure while the disk cache opens -- its disk warning, or opening
    its second file -- closes the file it opened and removes its scratch
    folder, though the error is still held (as a notebook holds the last)."""
    cache_root = tmp_path / "tmpdir"
    cache_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(cache_root))
    opened = []

    def too_many_files(*args, **kwargs):
        raise OSError(24, "Too many open files")

    def fail_second_open(path, mode="r"):
        if opened:
            too_many_files()
        opened.append(open(path, mode))
        return opened[-1]

    if failing == "disk warning":
        monkeypatch.setattr(qc, "warn_if_disk_space_low", too_many_files)
    else:
        monkeypatch.setattr(qc, "open", fail_second_open, raising=False)
    with pytest.raises(OSError, match="Too many open files") as held:
        qc._DiskChunkCache(tmp_path / "out.h5ad", 1000)
    assert held.value.__traceback__ is not None and not list(cache_root.iterdir())
    assert len(opened) == (1 if failing == "second file" else 0) and all(handle.closed for handle in opened)


def test_a_failed_sort_leaves_no_file(tmp_path, monkeypatch):
    path = _write_counts(tmp_path / "counts.h5ad")
    output = tmp_path / "sorted.h5ad"

    def failing_write(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(cxm_io_convert, "_write_band", failing_write)
    with pytest.raises(RuntimeError, match="injected"):
        sort_by_perturbation(path, "perturbation", "ctrl", output_path=output, force=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["counts.h5ad"]

def test_scratch_goes_to_the_temporary_directory_when_it_is_on_disk_with_room(tmp_path, monkeypatch):
    """Sized, a scratch file goes to $TMPDIR unless that is RAM-backed (the
    file would be held in memory) or short of room; else beside the output.
    Unsized, it goes beside the output. It is removed on exit either way."""
    tmp, near = tmp_path / "tmp", tmp_path / "out"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    with scratch("demo", near, nbytes=10) as path:
        assert path.parent == tmp and path.is_file()
    assert not path.exists()
    with scratch("demo", near) as path:
        assert path.parent == near
    with scratch("demo", near, nbytes=1e18) as path:
        assert path.parent == near
    monkeypatch.setattr(files, "_is_ram_backed", lambda where: True)
    with scratch("demo", near, nbytes=10, directory=True) as path:
        assert path.parent == near and path.is_dir()
        (path / "band0").write_bytes(b"x")
    assert not path.exists()


@pytest.mark.parametrize("directory", [False, True])
def test_scratch_without_a_place_to_write_says_what_to_do(tmp_path, monkeypatch, directory):
    """A temporary directory in memory and an input in a folder of another's: a bare PermissionError named only the scratch file."""
    monkeypatch.setattr(files, "_is_ram_backed", lambda where: True)

    def refused(*args, dir, **kwargs):
        raise PermissionError(13, "Permission denied", str(dir))

    monkeypatch.setattr(tempfile, "mkdtemp" if directory else "mkstemp", refused)
    with pytest.raises(PermissionError, match=r"demo needs a scratch file of 2\.0 GB.* cannot be written \(Permission denied\): set TMPDIR"):
        with scratch("demo", tmp_path, nbytes=2e9, directory=directory):
            pass


def test_scratch_is_removed_on_an_error_and_named_for_the_sweep(tmp_path):
    """A matrix's name ("fn (layers/counts)") is made safe for a file name,
    and the name keeps the PID and host the sweep reads."""
    with pytest.raises(RuntimeError, match="injected"):
        with scratch("pb.effects (layers/counts)", tmp_path, directory=True) as path:
            (path / "x").write_bytes(b"x")
            raise RuntimeError("injected")
    assert not path.exists()
    assert path.name.startswith(f".cx_pb.effects_layers_counts__{os.getpid()}-{_HOST_TAG}_")
    match = files._OWNED_NAME.match(path.name)
    assert match is not None and (int(match[1]), match[2]) == (os.getpid(), _HOST_TAG)


def test_a_write_sweeps_the_partial_outputs_dead_runs_left_beside_it(tmp_path):
    """A kill skips the removal of a partial output (``_replace_on_success``)
    and of an in-place result's (PCA, inferCNV); the next write to the
    directory removes those a day old whose process is gone, and keeps a
    live run's."""
    stale = 2 * files._STALE_SCRATCH_SECONDS
    dead = 999_999
    while files._process_is_alive(dead):  # pragma: no cover - practically never loops
        dead -= 1
    left = {}
    for key, name in (
        ("output", f".out.h5ad.{dead}-{_HOST_TAG}.partial"),
        ("in place", f".in.h5ad.X_pca.{dead}-{_HOST_TAG}.partial"),
        ("live", f".out.h5ad.{os.getppid()}-{_HOST_TAG}.partial"),
    ):
        left[key] = tmp_path / name
        left[key].write_bytes(b"x")
        os.utime(left[key], (os.path.getmtime(left[key]) - stale,) * 2)
    assert files.partial_name(tmp_path / "in.h5ad", "X_pca").name == f".in.h5ad.X_pca.{os.getpid()}-{_HOST_TAG}.partial"
    with cxm_io_convert._replace_on_success(tmp_path / "other.h5ad") as partial:
        ad.AnnData(sp.csr_matrix((2, 2), dtype=np.float32)).write(partial)
    assert not left["output"].exists() and not left["in place"].exists()
    assert left["live"].exists()


@pytest.mark.parametrize("held", ["file", "folder", "partial"])
def test_a_held_file_stays_fresh_for_another_hosts_sweep(tmp_path, monkeypatch, held):
    """A run may write a file once and then only read it for over a day (a
    fast-axis copy, an in-memory input's copy), or only read for long
    stretches while it writes its output. Another host's sweep can go by age
    alone, so every file a run holds is touched until the run lets it go,
    while an abandoned one is still removed."""
    monkeypatch.setattr(files, "_FRESHEN_SECONDS", 0.01)
    long_ago = time.time() - 2 * files._STALE_SCRATCH_SECONDS
    abandoned = tmp_path / f".cx_demo_1-{_HOST_TAG}_x.h5ad"  # PID 1 lives here: only another host's sweep removes it
    abandoned.write_bytes(b"x")
    os.utime(abandoned, (long_ago, long_ago))
    if held == "partial":
        holder = cxm_io_convert._replace_on_success(tmp_path / "out.h5ad")
    else:
        holder = scratch("demo", tmp_path, directory=held == "folder")
    with holder as path:
        if held == "partial":
            ad.AnnData(sp.csr_matrix((2, 2), dtype=np.float32)).write(path)
        os.utime(path, (long_ago, long_ago))  # written long ago, only read since
        deadline = time.monotonic() + 5
        while path.stat().st_mtime < long_ago + 60 and time.monotonic() < deadline:
            time.sleep(0.01)
        with monkeypatch.context() as other_host:
            other_host.setattr(files, "_HOST_TAG", "elsewhere")
            files._sweep_stale_scratch_copies(tmp_path, fn_name="another host's run")
        assert path.exists()
    assert not abandoned.exists()


def _positioned_cells(path: Path) -> Path:
    """120 cells of 240 genes, half on chr1 and half on chr2, for infercnv."""
    rng = np.random.default_rng(0)
    var = pd.DataFrame({"chromosome": np.repeat(["chr1", "chr2"], 120), "start": np.arange(240) * 1000},
                       index=[f"g{i}" for i in range(240)])
    var["end"] = var["start"] + 500
    ad.AnnData(sp.csr_matrix(np.log1p(rng.poisson(1.0, (120, 240))).astype(np.float32)), var=var).write(path)
    return path


@pytest.mark.parametrize("function", ["pp.pca", "tl.infercnv"])
def test_an_in_place_result_stays_fresh_for_another_hosts_sweep(tmp_path, monkeypatch, function):
    """pp.pca and tl.infercnv write their results to a partial file beside
    the input and then copy them in, only reading it: it is touched until it
    is removed, as every file a run holds."""
    import crispyx as cx
    from crispyx.preprocessing import embedding
    from crispyx.singlecell import cnv

    monkeypatch.setattr(files, "_FRESHEN_SECONDS", 0.01)
    if function == "pp.pca":
        path = _write_counts(tmp_path / "counts.h5ad")
        module, step, slot = embedding, "write_varm_to_h5ad", "X_pca"

        def run():
            cx.pp.pca(path, n_comps=3, use_highly_variable=False, show_progress=False)
    else:
        path = _positioned_cells(tmp_path / "cells.h5ad")
        module, step, slot = cnv, "write_elem", "X_cnv"

        def run():
            cx.tl.infercnv(path, window_size=20, verbose=False)
    partial, copying, kept = files.partial_name(path, slot), getattr(module, step), []

    def while_copying(*args, **kwargs):
        long_ago = time.time() - 2 * files._STALE_SCRATCH_SECONDS
        os.utime(partial, (long_ago, long_ago))  # written long ago, only read since
        deadline = time.monotonic() + 5
        while partial.stat().st_mtime < long_ago + 60 and time.monotonic() < deadline:
            time.sleep(0.01)
        with monkeypatch.context() as other_host:
            other_host.setattr(files, "_HOST_TAG", "elsewhere")
            files._sweep_stale_scratch_copies(path.parent, fn_name="another host's run")
        kept.append(partial.exists())
        return copying(*args, **kwargs)

    monkeypatch.setattr(module, step, while_copying)
    run()
    assert kept == [True] and not partial.exists()


@pytest.mark.parametrize("held", ["file", "folder", "partial"])
def test_the_touches_stop_before_a_held_file_is_let_go(tmp_path, monkeypatch, held):
    """On Windows a touch holds the file open, so a removal, rename or check
    of it then fails: a block waits for a touch under way, and stops the
    touches, before a scratch file or folder is removed, or a partial output
    checked and put in place."""
    monkeypatch.setattr(files, "_FRESHEN_SECONDS", 0.001)
    events, touching, ours, alive = [], threading.Event(), [], []
    utime = os.utime

    def slow_touch(path, *args, **kwargs):
        events.append("touch")
        touching.set()
        time.sleep(0.2)
        try:
            utime(path, *args, **kwargs)
        finally:
            events.append("touched")

    def letting_go(event, original):
        def go(*args, **kwargs):
            events.append(event)
            alive.extend(thread for thread in ours if thread.is_alive())
            return original(*args, **kwargs)
        return go

    before = set(threading.enumerate())
    if held == "partial":
        holder = cxm_io_convert._replace_on_success(tmp_path / "out.h5ad")
    else:
        holder = scratch("demo", tmp_path, directory=held == "folder")
    with holder as path:
        ours.extend(thread for thread in threading.enumerate() if thread not in before)
        if held == "partial":
            ad.AnnData(sp.csr_matrix((2, 2), dtype=np.float32)).write(path)
        monkeypatch.setattr(os, "utime", slow_touch)
        monkeypatch.setattr(Path, "unlink", letting_go("unlink", Path.unlink))
        monkeypatch.setattr(Path, "replace", letting_go("replace", Path.replace))
        monkeypatch.setattr(shutil, "rmtree", letting_go("rmtree", shutil.rmtree))
        monkeypatch.setattr(cxm_io_convert, "check_sparse_layout",
                            letting_go("check", cxm_io_convert.check_sparse_layout))
        assert touching.wait(5)
    let_go = {"file": ["unlink"], "folder": ["rmtree"], "partial": ["check", "replace"]}[held]
    assert [thread.name for thread in ours] == ["crispyx-keep-fresh"]
    assert events[-len(let_go) - 1:] == ["touched", *let_go] and alive == []


def test_a_touch_stuck_on_a_slow_filesystem_does_not_hold_up_the_run(tmp_path, monkeypatch):
    """The end of a block waits for a touch under way only briefly."""
    monkeypatch.setattr(files, "_FRESHEN_SECONDS", 0.001)
    monkeypatch.setattr(files, "_LAST_TOUCH_SECONDS", 0.05)
    stuck, released = threading.Event(), threading.Event()

    def hung(*args, **kwargs):
        stuck.set()
        released.wait(10)

    monkeypatch.setattr(os, "utime", hung)
    try:
        start = time.monotonic()
        with scratch("demo", tmp_path) as path:
            assert stuck.wait(5)
        assert time.monotonic() - start < 5 and not path.exists()
    finally:
        released.set()


def test_a_file_held_at_exit_does_not_hang_the_interpreter(tmp_path):
    """A writer never closed ends during interpreter shutdown, where waiting
    for the thread that keeps its partial fresh would hang (Python 3.13)."""
    script = (
        "import pandas as pd\n"
        "from crispyx.io.readers import H5adWriter\n"
        f"writer = H5adWriter({str(tmp_path / 'out.h5ad')!r}, var=pd.DataFrame(index=['g']))\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)
    assert not list(tmp_path.iterdir())


def test_messages_name_no_host_and_no_temporary_path(tmp_path, capsys):
    """Notebooks commit what crispyx prints: the sweep counts what it
    removed rather than naming it (a name carries its run's host), the
    temporary directory is shown by that name, and a scratch file as one in
    the folder that holds it."""
    stale = 2 * files._STALE_SCRATCH_SECONDS
    dead = 999_999
    while files._process_is_alive(dead):  # pragma: no cover - practically never loops
        dead -= 1
    folder = tmp_path / f".cx_qc_{dead}-{_HOST_TAG}_x"
    folder.mkdir()
    (folder / "chunk").write_bytes(b"x" * 1500)
    (tmp_path / f".out.h5ad.{dead}-{_HOST_TAG}.partial").write_bytes(b"x" * 500)
    for entry in (folder / "chunk", folder, tmp_path / f".out.h5ad.{dead}-{_HOST_TAG}.partial"):
        os.utime(entry, (os.path.getmtime(entry) - stale,) * 2)
    files._sweep_stale_scratch_copies(tmp_path, fn_name="qc", verbose=True)
    out = capsys.readouterr().out
    assert out == "[cx] qc: removed 2 temporary files that interrupted runs left behind (2.0 KB)\n"
    assert not list(tmp_path.iterdir())
    temporary = Path(tempfile.gettempdir())
    assert shown_path(temporary) == "the temporary directory"
    assert shown_path(temporary / f".cx_pb.effects_1-{_HOST_TAG}_x" / "bulk.h5ad") == (
        "a scratch file in the temporary directory"
    )
    assert shown_path(f"outputs/.cx_qc_1-{_HOST_TAG}_x.dat") == "a scratch file in outputs"
    assert shown_path("outputs/effects.h5ad") == "outputs/effects.h5ad"
    assert shown_path(".") == "the working directory"


@pytest.mark.parametrize("directory", [False, True], ids=["file", "folder"])
def test_a_scratch_path_keeps_the_folder_as_the_caller_gave_it(tmp_path, monkeypatch, directory):
    """tempfile makes a scratch name absolute (mkdtemp from Python 3.12):
    the path stays in the folder as given, so a message shows "outputs",
    not the machine's absolute working directory."""
    monkeypatch.chdir(tmp_path)
    with scratch("demo", "outputs", directory=directory) as path:
        assert path.parent == Path("outputs") and path.exists()
        assert shown_path(path) == "a scratch file in outputs"
    assert not path.exists()


def test_a_folder_of_ones_own_named_like_scratch_is_not_scratch(tmp_path):
    """Only a name as scratch() gives it, ".cx_{name}_{pid}-{host}_…", marks
    a scratch file: a user's own ".cx_runs" folder keeps its path in messages
    and in a result's record of its counts."""
    from crispyx._core.messages import in_scratch
    from crispyx.de.nb_glm import _counts_path_uns

    copy = Path(tempfile.gettempdir()) / f".cx_t_test_12-{_HOST_TAG}_ab" / "input.h5ad"
    assert in_scratch(copy) and in_scratch(f"outputs/.cx_qc_1-{_HOST_TAG}_x.dat")
    assert _counts_path_uns(copy, Path("outputs/de.h5ad")) == {}
    own = tmp_path / ".cx_runs" / "screen.h5ad"
    own.parent.mkdir()
    own.write_bytes(b"counts")
    assert not in_scratch(own)
    assert shown_path(own) == str(own)
    assert _counts_path_uns(own, tmp_path / "de.h5ad")["original_dataset_path"] == ".cx_runs/screen.h5ad"


def test_a_scratch_output_is_not_announced_by_its_path(tmp_path, monkeypatch, capsys):
    """pb.effects on cells aggregates into a scratch file; pb.aggregate's
    announcement of it names neither the temporary directory nor the host."""
    import crispyx as cx

    monkeypatch.chdir(tmp_path)
    counts = _write_counts(Path("cells.h5ad"))
    obs = cx.load_obs(counts)
    obs["batch"] = "b1"
    cx.write_obs(counts, obs)
    cx.pb.effects(
        counts, perturbation_column="perturbation", batch_column="batch", control_label="ctrl",
        output_path="effects.h5ad",
    )
    out = capsys.readouterr().out
    assert "pb.aggregate: Saving → a scratch file in the temporary directory" in out
    assert tempfile.gettempdir() not in out and f"-{_HOST_TAG}_" not in out


def test_scratch_files_come_from_the_one_helper():
    """Only :func:`crispyx.io.files.scratch` creates temporary files, so every
    one is placed off a RAM-backed $TMPDIR, named for the sweep and removed."""
    package = Path(__file__).resolve().parents[2] / "src" / "crispyx"
    makers = {"mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryDirectory", "TemporaryFile", "SpooledTemporaryFile"}
    found = []
    for path in sorted(package.rglob("*.py")):
        if path.relative_to(package).as_posix() == "io/files.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            name = getattr(node, "attr", None) or getattr(node, "id", None)
            if name in makers:
                found.append(f"{path.relative_to(package)}:{node.lineno} {name}")
    assert found == []
