"""Reading a backed sparse matrix across its slow axis -- columns of a CSR
file, rows of a CSC one -- in bounded memory (``crispyx.io.stream``)."""

from __future__ import annotations

import tracemalloc

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.io import stream
from crispyx.io.backed import read_backed
from crispyx.io.convert import compress_h5ad


def _counts(n_obs: int = 400, n_vars: int = 120, *, seed: int = 0) -> sp.csr_matrix:
    """Sparse counts with empty rows and columns, so blocks and chunks start
    and end on them."""
    rng = np.random.default_rng(seed)
    X = sp.random(n_obs, n_vars, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    X.data = np.ceil(X.data * 9)
    X = sp.csr_matrix(X.toarray() * (rng.random((n_obs, 1)) > 0.05) * (rng.random((1, n_vars)) > 0.05))
    return X


def _write(path, X, *, fmt: str, compressed: bool):
    adata = ad.AnnData(sp.csc_matrix(X) if fmt == "csc" else sp.csr_matrix(X))
    if not compressed:
        adata.write_h5ad(path)
        return path
    raw = path.with_name(f"raw_{path.name}")
    adata.write_h5ad(raw)
    compress_h5ad(raw, path)
    return path


def _assert_same(expected, actual):
    assert type(actual) is type(expected) and actual.shape == expected.shape
    assert actual.dtype == expected.dtype and actual.has_canonical_format
    expected = expected.copy()
    expected.sort_indices()
    for attr in ("data", "indices", "indptr"):
        assert np.array_equal(getattr(actual, attr), getattr(expected, attr)), attr


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_chunks_across_the_slow_axis_are_what_anndata_slices(tmp_path, monkeypatch, fmt, compressed):
    """Each chunk is gathered from blocks small enough that every read spans
    many, and equals anndata's own slicing: class, shape, dtype and entries.
    Chunks may resume part way or skip unselected stretches."""
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 512)
    path = _write(tmp_path / "x.h5ad", _counts(), fmt=fmt, compressed=compressed)
    axis = 1 if fmt == "csr" else 0
    backed = read_backed(path)
    try:
        length = backed.shape[axis]

        def sliced(slc):
            return backed.X[:, slc] if axis == 1 else backed.X[slc]

        for chunk_size, start_chunk in ((1, 0), (7, 0), (7, 3), (4096, 0)):
            chunks = list(stream.iter_matrix_chunks(
                backed, axis=axis, chunk_size=chunk_size, convert_to_dense=False, start_chunk=start_chunk,
                warn_slow_axis=False,
            ))
            assert [slc.start for slc, _ in chunks] == list(range(start_chunk * chunk_size, length, chunk_size))
            for slc, block in chunks:
                _assert_same(sliced(slc), block)
        selected = np.random.default_rng(1).random(length) > 0.6
        for slc, block in stream.iter_matrix_chunks(
            backed, axis=axis, chunk_size=9, convert_to_dense=False, selected=selected, warn_slow_axis=False,
        ):
            _assert_same(sliced(slc), block)
    finally:
        backed.file.close()


def test_a_chunk_across_the_slow_axis_holds_a_block_not_the_matrix(tmp_path, monkeypatch):
    """anndata reads the whole matrix for each slow-axis chunk; the stream
    holds its chunk, about twice over while it is assembled, and one block."""
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 1 << 20)
    X = sp.random(40_000, 2_000, density=0.05, format="csr", random_state=np.random.default_rng(0), dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData(X).write_h5ad(path)
    matrix_bytes = X.data.nbytes + X.indices.nbytes  # 32 MB
    backed = read_backed(path)
    try:
        chunks = stream.iter_matrix_chunks(backed, axis=1, chunk_size=20, convert_to_dense=False, warn_slow_axis=False)
        tracemalloc.start()
        _, block = next(chunks)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    finally:
        backed.file.close()
    chunk_bytes = block.data.nbytes + block.indices.nbytes + block.indptr.nbytes
    assert peak < 2 * chunk_bytes + 4 * (1 << 20) < matrix_bytes / 4


def test_wilcoxon_books_the_block_it_reads_a_csr_file_by_gene_with(tmp_path, capsys):
    """The ledger (verbose=2) lists the block of cells each gene chunk of a
    CSR file is read through, after the chunk; a CSC file has none. The
    results do not depend on the layout."""
    rng = np.random.default_rng(0)
    X = sp.random(300, 40, density=0.3, format="csr", random_state=rng, dtype=np.float32)
    obs = {"perturbation": np.repeat(["control", "A", "B"], 100)}
    results = {}
    for fmt in ("csr", "csc"):
        path = tmp_path / f"{fmt}.h5ad"
        ad.AnnData(X if fmt == "csr" else sp.csc_matrix(X), obs=obs).write_h5ad(path)
        capsys.readouterr()
        result = cx.wilcoxon_test(
            path, perturbation_column="perturbation", control_label="control", output_path=tmp_path / f"w_{fmt}.h5ad",
            format_mismatch_policy="off", verbose=2,
        )
        ledger = next(line for line in capsys.readouterr().out.splitlines() if "memory budget" in line)
        items = [entry.rsplit(", ", 1)[0] for entry in ledger.split(": ", 2)[2].split("; ")]
        block = ["a block of cells, to read the CSR file by gene"] if fmt == "csr" else []
        assert items == ["a chunk of 40 genes, its cells dense and every group's results", *block]
        results[fmt] = ad.read_h5ad(result.result_path)
    for layer in ("z_score", "pvalue", "logfoldchanges"):
        np.testing.assert_array_equal(results["csr"].layers[layer], results["csc"].layers[layer])
