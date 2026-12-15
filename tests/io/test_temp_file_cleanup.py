"""Temporary files must not outlive a call that fails partway, and every one
comes from the scratch helper that places, names and sweeps it."""

from __future__ import annotations

import ast
import os
import tempfile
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
