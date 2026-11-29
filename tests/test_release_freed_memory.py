"""Memory a streaming pass frees goes back to the system as it runs."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from crispyx import _memory
from crispyx.data import iter_matrix_chunks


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
