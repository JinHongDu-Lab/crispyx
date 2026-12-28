"""Pytest configuration for the crispyx test suite."""

from __future__ import annotations

import os

import pytest

# Pin NUMBA_NUM_THREADS before any import so umap-learn / pynndescent cannot
# raise "Cannot set NUMBA_NUM_THREADS to a different value once the threads
# have been launched" across the full test session.
# NUMBA_THREADING_LAYER is set by crispyx.__init__ (workqueue: no OpenMP
# runtime to clash with another library's).
os.environ.setdefault("NUMBA_NUM_THREADS", "4")


def pytest_sessionstart(session):  # pragma: no cover - test harness setup
    try:
        from joblib.externals.loky import process_executor
    except Exception:
        return

    if getattr(process_executor._check_system_limits, "_crispyx_patched", False):
        return

    original = process_executor._check_system_limits

    def _check_system_limits_safe():
        try:
            return original()
        except PermissionError:
            return None

    _check_system_limits_safe._crispyx_patched = True  # type: ignore[attr-defined]
    process_executor._check_system_limits = _check_system_limits_safe


@pytest.fixture(autouse=True)
def _empty_process(monkeypatch):
    """An explicit memory_limit_gb reads as the budget it gives: tests pass
    tiny limits to force banded and on-disk paths, which crispyx's import
    footprint (0.3-0.4 GB) would exceed. Tests of that term set it."""
    from crispyx._core import budget as _memory

    monkeypatch.setattr(_memory, "_baseline_bytes", lambda: 0)
    # The system's swap moves with whatever else runs; its test sets it.
    monkeypatch.setattr(_memory, "_swap_used", lambda: None)


@pytest.fixture
def held_by_another_process():
    """A context manager holding an h5 file open in another process, for
    writing as a run elsewhere would (``mode="r+"``) or for reading as a
    session would (``mode="r"``); skips the test where HDF5 takes no file
    locks (``HDF5_USE_FILE_LOCKING=FALSE``, say)."""
    import contextlib
    import subprocess
    import sys

    import h5py

    @contextlib.contextmanager
    def hold(path, mode="r+"):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import sys, h5py\nf = h5py.File(sys.argv[1], sys.argv[2])\n"
             "print('held', flush=True)\nsys.stdin.read()\nf.close()", str(path), mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            # Skip what the interpreter prints first (a BLAS notice, say).
            assert any(line.strip() == "held" for line in holder.stdout), "the other process could not open the file"
            try:  # a reader's lock keeps out a writer, a writer's anyone
                h5py.File(path, "r+" if mode == "r" else "r").close()
            except BlockingIOError:
                pass
            else:
                pytest.skip("HDF5 takes no file locks here")
            yield
        finally:
            holder.stdin.close()
            holder.wait(timeout=60)
            holder.stdout.close()

    return hold


@pytest.fixture
def pydeseq2_helper():
    """Look up one of PyDESeq2's GLM helpers by name (skipping the test
    without PyDESeq2). 0.6.0 moved ``irls_solver``, ``fit_lin_mu`` and
    ``wald_test`` to ``pydeseq2.glm`` and ``nb_nll`` to
    ``pydeseq2.distributions``; it needs Python 3.12, so the 3.11 job keeps
    0.5's ``pydeseq2.utils``."""
    import importlib

    pytest.importorskip("pydeseq2")

    def lookup(name: str):
        for module in ("pydeseq2.glm", "pydeseq2.distributions", "pydeseq2.utils"):
            try:
                return getattr(importlib.import_module(module), name)
            except (ImportError, AttributeError):
                continue
        raise ImportError(f"PyDESeq2 has no {name!r} in pydeseq2.glm, .distributions or .utils")

    return lookup
