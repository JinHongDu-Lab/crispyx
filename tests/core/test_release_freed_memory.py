"""Memory a streaming pass frees goes back to the system as it runs."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx._core import budget as _memory
from crispyx.io.stream import iter_matrix_chunks


def _count_releases(monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(_memory, "_allocator_release", lambda: lambda: calls.append(None))
    return calls


def test_releases_are_spaced_by_the_interval(monkeypatch):
    calls = _count_releases(monkeypatch)
    monkeypatch.setattr(_memory, "_RELEASE_SECONDS", float("inf"))
    release = _memory._ReleaseEvery()
    for _ in range(3):
        release()
    assert len(calls) == 1  # the first call; none again within the interval
    release.now()
    assert len(calls) == 2
    monkeypatch.setattr(_memory, "_RELEASE_SECONDS", 0.0)
    release()
    assert len(calls) == 3
    monkeypatch.setattr(_memory, "_allocator_release", lambda: None)  # an allocator without a release call
    _memory._ReleaseEvery().now()


@pytest.mark.parametrize("read_ahead", [False, True])
def test_a_pass_releases_as_it_starts_and_ends(monkeypatch, read_ahead):
    """Also when the caller stops early; in between, every interval."""
    calls = _count_releases(monkeypatch)
    adata = ad.AnnData(sp.random(10, 6, density=0.5, format="csr", random_state=0, dtype=np.float32))
    chunks = iter_matrix_chunks(adata, chunk_size=4, read_ahead=read_ahead)
    next(chunks)
    assert len(calls) == 1
    assert len(list(chunks)) == 2 and len(calls) == 2
    stopped = iter_matrix_chunks(adata, chunk_size=4, read_ahead=read_ahead)
    next(stopped)
    stopped.close()
    assert len(calls) == 4
    monkeypatch.setattr(_memory, "_RELEASE_SECONDS", 0.0)
    assert len(list(iter_matrix_chunks(adata, chunk_size=4, read_ahead=read_ahead))) == 3 and len(calls) == 8


def test_a_loop_outside_the_iterator_releases_too(monkeypatch):
    calls = _count_releases(monkeypatch)
    assert list(_memory._releasing(range(3))) == [0, 1, 2] and len(calls) == 2  # as it starts and ends
    stopped = _memory._releasing(range(3))
    next(stopped)
    stopped.close()
    assert len(calls) == 4
    assert list(_memory._releasing([])) == [] and len(calls) == 5


def test_pseudobulk_passes_release(tmp_path, monkeypatch):
    """aggregate_pseudobulk reads its chunks itself: both its passes hand
    freed memory back, and no dense block outlives its chunk."""
    rng = np.random.default_rng(0)
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (40, 8)).astype(np.float32)),
                       obs=pd.DataFrame({"group": np.repeat(["a", "b"], 20)}, index=[f"c{i}" for i in range(40)]))
    path = tmp_path / "counts.h5ad"
    adata.write_h5ad(path)
    calls = _count_releases(monkeypatch)
    cx.aggregate_pseudobulk(path, groupby="group", method="sum", min_cells=1, chunk_size=10,
                            output_path=tmp_path / "pb.h5ad", verbose=False)
    assert len(calls) >= 4  # the start and end of the validation and of the sums pass
    pb = ad.read_h5ad(tmp_path / "pb.h5ad")
    np.testing.assert_array_equal(np.asarray(pb.X.todense() if sp.issparse(pb.X) else pb.X),
                                  np.vstack([adata.X[:20].sum(axis=0), adata.X[20:].sum(axis=0)]))


def test_a_pass_that_pushes_the_system_into_swap_warns_once(monkeypatch):
    """Swap in use growing by more than 1 GB during a pass warns, once per
    process; growth below that, or swap that cannot be read, does not."""
    readings = []
    monkeypatch.setattr(_memory, "_swap_used", lambda: readings.pop(0))  # reading more fails
    monkeypatch.setattr(_memory, "_RELEASE_SECONDS", 0.0)
    monkeypatch.setattr(_memory, "_warned_swap", False)

    def one_pass(*swap):
        """A one-chunk pass reading the swap in use at its start, during it and at its end."""
        readings[:] = swap
        for _ in _memory._releasing(range(1)):
            pass
        assert readings == []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        one_pass(0.0, 0.5e9, 0.9e9)  # under 1 GB more
        one_pass(None)  # cannot be read: nothing to compare with
        assert not caught
        one_pass(0.0, 2e9)  # 2 GB more: warns, and checks no more
        one_pass(0.0)
    assert len(caught) == 1 and "the machine's swap grew by 2.0 GB" in str(caught[0].message)
    assert "Another program may have caused it" in str(caught[0].message)


def test_release_freed_memory_is_public():
    assert cx.release_freed_memory is _memory.release_freed_memory and "release_freed_memory" in cx.__all__
    assert cx.release_freed_memory() is None
