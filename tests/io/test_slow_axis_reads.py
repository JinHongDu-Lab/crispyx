"""Reading a backed sparse matrix across its slow axis -- columns of a CSR
file, rows of a CSC one -- in bounded memory (``crispyx.io.stream``)."""

from __future__ import annotations

import logging
import re
import tracemalloc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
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


# ---------------------------------------------------------------------------
# Rows read outside the stream (read_matrix_rows) and the functions reading them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_read_matrix_rows_is_what_indexing_returns(tmp_path, monkeypatch, fmt, compressed):
    """Slices, ascending indices with and without gaps and masks; unordered
    and repeated indices of a sparse file; none at all, an empty list too."""
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 512)
    X = _counts()
    path = tmp_path / "x.h5ad"
    if fmt == "dense":
        raw = tmp_path / "raw.h5ad"
        ad.AnnData(X.toarray()).write_h5ad(raw)
        if compressed:
            compress_h5ad(raw, path)
        else:
            path = raw
    else:
        _write(path, X, fmt=fmt, compressed=compressed)
    rng = np.random.default_rng(2)
    selections = [slice(3, 90), np.arange(10, 40), np.sort(rng.choice(400, 50, replace=False)), rng.random(400) > 0.7,
                  np.array([], dtype=np.int64), []]
    if fmt != "dense":
        selections.append(np.array([399, 5, 5, 0, 217]))
    dense = X.toarray()
    backed = read_backed(path)
    try:
        for rows in selections:
            got = stream.read_matrix_rows(backed.X, rows)
            assert np.array_equal(got.toarray() if sp.issparse(got) else np.asarray(got), dense[rows])
            if fmt == "csc":
                assert type(got) is type(backed.X[:, 0:1]) and got.format == "csc"
                # scipy's own indexing by unordered rows leaves them unsorted too
                ordered = not (isinstance(rows, np.ndarray) and rows.dtype.kind in "iu" and (np.diff(rows) <= 0).any())
                assert got.has_canonical_format or not ordered
    finally:
        backed.file.close()


def test_rows_through_a_negative_index_are_those_rows(tmp_path):
    """[-1, 0] -- the last row, then the first -- is read as those rows, not
    as slice(-1, 1), which selects none: from a matrix in memory, and from a
    CSC file, whose rows crispyx gathers itself. (anndata 0.14 refuses a
    negative index into a backed CSR matrix.)"""
    X = _counts()
    path = _write(tmp_path / "x.h5ad", X, fmt="csc", compressed=False)
    backed = read_backed(path)
    try:
        for rows in (np.array([-1, 0]), np.array([-3, -2, -1])):
            for matrix in (X, backed.X):
                assert np.array_equal(stream.read_matrix_rows(matrix, rows).toarray(), X.toarray()[rows])
    finally:
        backed.file.close()
    rows = np.array([-3, -2, -1])
    assert np.array_equal(stream.read_rows_csc(path, rows).toarray(), X.toarray()[rows])


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_rows_past_the_last_raise_as_indexing_does(tmp_path, fmt):
    """Consecutive rows that run past the last are not read as a slice,
    which would stop short and return fewer rows than asked for: from a file
    and from a matrix in memory, they raise what indexing raises."""
    X = _counts()
    n_obs = X.shape[0]
    path = _write(tmp_path / "x.h5ad", X, fmt=fmt, compressed=False)
    backed = read_backed(path)
    try:
        for matrix in (backed.X, X):
            for rows in (np.array([n_obs - 1, n_obs]), np.array([n_obs])):
                with pytest.raises(Exception) as indexing:
                    matrix[rows]
                with pytest.raises(type(indexing.value)):
                    stream.read_matrix_rows(matrix, rows)
    finally:
        backed.file.close()


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_selecting_no_columns_gives_every_row_and_no_column(tmp_path, fmt):
    X = _counts()
    path = tmp_path / "x.h5ad"
    if fmt == "dense":
        ad.AnnData(X.toarray()).write_h5ad(path)
    else:
        _write(path, X, fmt=fmt, compressed=False)
    with stream._open_matrix(path, "X") as matrix:
        got = stream._selected_columns(matrix, np.array([], dtype=np.int64))
    assert sp.isspmatrix_csr(got) and got.shape == (X.shape[0], 0) and got.dtype == X.dtype


@pytest.mark.parametrize("fmt, axis", [("csc", 0), ("csr", 1)])
def test_the_slow_axis_warning_names_a_function_that_exists(monkeypatch, caplog, fmt, axis):
    monkeypatch.setattr(stream, "_SLOW_AXIS_WARNED", set())
    with caplog.at_level(logging.WARNING, logger="crispyx"):
        stream._warn_slow_axis(fmt, axis)
    (message,) = [r.getMessage() for r in caplog.records if "slower" in r.getMessage()]
    named = re.search(r"\bcx((?:\.\w+)+)\(path\)", message).group(1)
    function = cx
    for attr in named.split(".")[1:]:
        function = getattr(function, attr)
    assert callable(function) and function.__name__ == ("convert_to_csr" if fmt == "csc" else "convert_to_csc")


def test_rows_of_a_csc_file_hold_a_block_not_the_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 1 << 20)
    rng = np.random.default_rng(0)
    X = sp.random(40_000, 2_000, density=0.05, format="csc", random_state=rng, dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData(X).write_h5ad(path)
    matrix_bytes = X.data.nbytes + X.indices.nbytes  # 32 MB
    rows = np.sort(rng.choice(40_000, 500, replace=False))
    backed = read_backed(path)
    try:
        tracemalloc.start()
        got = stream.read_matrix_rows(backed.X, rows)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    finally:
        backed.file.close()
    rows_bytes = got.data.nbytes + got.indices.nbytes + got.indptr.nbytes
    assert peak < 2 * rows_bytes + 4 * (1 << 20) < matrix_bytes / 4
    assert np.array_equal(got.toarray(), X[rows].toarray())


@pytest.fixture
def slicing_across_the_slow_axis_fails(monkeypatch):
    """anndata's slicing of a backed sparse matrix across its slow axis (which
    reads the whole matrix into memory) raises, a full slice excepted."""
    from anndata._core.sparse_dataset import BaseCompressedSparseDataset

    original = BaseCompressedSparseDataset.__getitem__

    def guarded(self, index):
        row, col = self._normalize_index(index)
        slow, n = (col, self.shape[1]) if self.format == "csr" else (row, self.shape[0])
        if not (isinstance(slow, slice) and slow.indices(n) == (0, n, 1)):
            raise AssertionError(f"a backed {self.format.upper()} matrix sliced across its slow axis")
        return original(self, index)

    monkeypatch.setattr(BaseCompressedSparseDataset, "__getitem__", guarded)


def _screen(path, fmt: str):
    rng = np.random.default_rng(0)
    labels = np.array(["control"] * 120 + [label for label in ("A", "B", "C") for _ in range(30)])
    n, n_genes = labels.size, 25
    mu = rng.uniform(0.5, 6, n_genes) * np.exp(rng.normal(0, 0.3, (n, 1)))
    mu[labels == "A", :5] *= 3
    X = sp.csr_matrix(rng.negative_binomial(3, 3 / (3 + mu)).astype(np.float32))
    obs = pd.DataFrame({
        "perturbation": labels,
        "guide": np.where(labels == "control", np.where(np.arange(n) % 2, "ntc1", "ntc2"), np.char.add(labels, "_1")),
        "stratum": pd.Categorical(rng.integers(0, 2, n).astype(str)),
    }, index=[f"c{i}" for i in range(n)])
    cnv = sp.random(n, 10, density=0.4, format="csr", random_state=rng, dtype=np.float32)
    adata = ad.AnnData(X if fmt == "csr" else sp.csc_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
                       obsm={"X_cnv": cnv if fmt == "csr" else sp.csc_matrix(cnv)}, uns={"cnv": {"chr_pos": {"chr1": 0, "chr2": 6}}})
    adata.write_h5ad(path)
    return path


_NO_FILTERS = dict(min_pct_ctrl=0, min_pct_pert=0, min_mean_ctrl=0, min_mean_pert=0, min_total_count=0)


def _row_readers(path, out):
    """What each function that reads rows outside the stream returns, as arrays."""
    common = dict(perturbation_column="perturbation", control_label="control", verbose=False, n_jobs=1, **_NO_FILTERS)

    def layers(result):
        stored = ad.read_h5ad(result.result_path)
        names = sorted(name for name in stored.layers.keys() if name is not None)
        return {name: np.asarray(stored.layers[name]) for name in names} | {"X": np.asarray(stored.X)}

    nb = cx.nb_glm_test(path, output_path=out / "nb.h5ad", **common)
    return {
        "nb_glm_test": layers(nb),
        "nb_glm_test covariates": layers(cx.nb_glm_test(path, covariates=["stratum"], output_path=out / "nb_cov.h5ad", **common)),
        "nb_glm_test deseq2": layers(cx.nb_glm_test(path, size_factor_method="deseq2", output_path=out / "nb_d.h5ad", **common)),
        "nb_offset_test": layers(cx.nb_offset_test(path, strata="stratum", output_path=out / "off.h5ad", **common)),
        "nb_offset_test covariates": layers(cx.nb_offset_test(path, covariates=["stratum"], output_path=out / "off_cov.h5ad", **common)),
        "shrink_lfc": layers(cx.shrink_lfc(nb.result_path, method="full", output_path=out / "shrunk.h5ad", n_jobs=1, verbose=False)),
        "control_guide_correlation": cx.pp.control_guide_correlation(path, guide_column="guide", controls=["ntc1", "ntc2"], min_cells=5).to_numpy(),
        "pb.aggregate": ad.read_h5ad(cx.pb.aggregate(path, groupby="perturbation", method="sum", output_path=out / "pb.h5ad", verbose=False).path).X,
        "cnv_summary": cx.tl.cnv_summary(path, "perturbation").drop(columns="perturbation").to_numpy(),
    }


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_functions_reading_rows_give_one_result_for_both_layouts_and_never_slice_across(
    tmp_path, slicing_across_the_slow_axis_fails,
):
    """Each function that reads cells outside the stream (NB GLM's two-group,
    on-the-cells and DESeq2 size-factor paths, NB offset's with and without
    covariates, full shrinkage, the control guides' correlation, pseudo-bulk
    sums, the CNV summary) reads a CSC file without anndata's whole-matrix
    slicing and returns what it returns on CSR."""
    results = {}
    for fmt in ("csr", "csc"):
        out = tmp_path / fmt
        out.mkdir()
        results[fmt] = _row_readers(_screen(out / "screen.h5ad", fmt), out)
    for name, csr in results["csr"].items():
        csc = results["csc"][name]
        if isinstance(csr, dict):
            assert csr.keys() == csc.keys(), name
            for key in csr:
                a, b = csr[key], csc[key]
                a, b = (a.toarray(), b.toarray()) if sp.issparse(a) else (a, b)
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=f"{name}: {key}")
        else:
            a, b = (csr.toarray(), csc.toarray()) if sp.issparse(csr) else (np.asarray(csr, dtype=float), np.asarray(csc, dtype=float))
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=name)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_heatmap_of_some_cells_reads_only_theirs(tmp_path, slicing_across_the_slow_axis_fails):
    import matplotlib

    matplotlib.use("Agg")
    path = _screen(tmp_path / "screen.h5ad", "csc")
    cx.pl.chromosome_heatmap(path, "perturbation", max_cells=10, show=False)


# ---------------------------------------------------------------------------
# X read once into memory in the other layout (read_in_other_layout)
# ---------------------------------------------------------------------------


def test_rows_of_a_csc_file_are_reported_for_eviction(tmp_path, monkeypatch):
    """Every byte of the pass is reported for page-cache eviction, as a
    stream's are, so a pass per group does not fill a job's page cache."""
    reported = []

    class Recorder:
        def __init__(self, *written, read=(), nbytes=0):
            self.names = [Path(p).name for p in (*written, *read)]

        def __call__(self, moved):
            reported.extend((name, moved) for name in self.names)

    monkeypatch.setattr(stream, "_EvictEvery", Recorder)
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 512)
    X = _counts()
    path = _write(tmp_path / "x.h5ad", X, fmt="csc", compressed=False)
    backed = read_backed(path)
    try:
        stream.read_matrix_rows(backed.X, np.arange(0, X.shape[0], 3))
    finally:
        backed.file.close()
    assert len(reported) > 1 and {name for name, _ in reported} == {"x.h5ad"}
    assert sum(moved for _, moved in reported) == X.nnz * (4 + 4)  # float32 values, int32 indices


@pytest.mark.parametrize("arrays", [False, True], ids=["matrix", "array"])
@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_a_matrix_read_in_the_other_layout_is_scipys_conversion(tmp_path, monkeypatch, fmt, compressed, arrays):
    """Through blocks small enough that each pass spans many, with stored
    zeros kept, and exactly the bytes other_layout_bytes gives; a scipy
    array when anndata reads arrays, else a matrix."""
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 512)
    X = _counts()
    X.data[::7] = 0  # stored zeros
    path = _write(tmp_path / "x.h5ad", X, fmt=fmt, compressed=compressed)
    with ad.settings.override(use_sparse_array_on_read=arrays):
        backed = read_backed(path)
        try:
            got = stream.read_in_other_layout(backed.X)
        finally:
            backed.file.close()
    expected = (X.tocsc() if fmt == "csr" else sp.csc_matrix(X).tocsr())
    other = "csc" if fmt == "csr" else "csr"
    assert type(got) is getattr(sp, f"{other}_{'array' if arrays else 'matrix'}")
    assert got.has_canonical_format and got.dtype == X.dtype and got.nnz == X.nnz
    for attr in ("data", "indices", "indptr"):
        assert np.array_equal(getattr(got, attr), getattr(expected, attr)), attr
    assert stream.other_layout_bytes(path) == got.data.nbytes + got.indices.nbytes + got.indptr.nbytes


def test_reading_in_the_other_layout_needs_no_scipy_sparray(tmp_path, monkeypatch):
    """``scipy.sparse.sparray`` is public from SciPy 1.11, and crispyx takes 1.10."""
    monkeypatch.delattr(sp, "sparray")
    X = _counts()
    path = _write(tmp_path / "x.h5ad", X, fmt="csr", compressed=False)
    backed = read_backed(path)
    try:
        got = stream.read_in_other_layout(backed.X)
    finally:
        backed.file.close()
    assert type(got) is sp.csc_matrix and np.array_equal(got.toarray(), X.toarray())


def test_a_matrix_read_in_the_other_layout_holds_the_copy_and_a_block(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "_SLOW_AXIS_BLOCK_BYTES", 1 << 20)
    X = sp.random(40_000, 2_000, density=0.05, format="csr", random_state=np.random.default_rng(0), dtype=np.float32)
    path = tmp_path / "x.h5ad"
    ad.AnnData(X).write_h5ad(path)
    copy_bytes = stream.other_layout_bytes(path)  # 32 MB
    backed = read_backed(path)
    try:
        tracemalloc.start()
        got = stream.read_in_other_layout(backed.X)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    finally:
        backed.file.close()
    assert peak < copy_bytes + 4 * (1 << 20)
    assert (got != X.tocsc()).nnz == 0


def _wilcoxon_screen(path, fmt: str):
    rng = np.random.default_rng(0)
    X = sp.random(300, 40, density=0.3, format="csr", random_state=rng, dtype=np.float32)  # log-like values
    obs = pd.DataFrame({"perturbation": np.repeat(["control", "A", "B"], 100)}, index=[f"c{i}" for i in range(300)])
    ad.AnnData(X if fmt == "csr" else sp.csc_matrix(X), obs=obs).write_h5ad(path)
    return path


def test_wilcoxon_reads_a_csr_file_into_memory_by_gene_when_it_fits(tmp_path, capsys):
    """Converting, the CSC copy goes to memory: one read, no temporary file,
    listed in the ledger, and the disk estimate has no scratch entry. The
    results are the CSC file's."""
    from crispyx._namespaces import estimate_disk_usage

    csr, csc = _wilcoxon_screen(tmp_path / "csr.h5ad", "csr"), _wilcoxon_screen(tmp_path / "csc.h5ad", "csc")
    out = tmp_path / "out"
    assert "scratch" not in estimate_disk_usage(
        "wilcoxon_test", csr, perturbation_column="perturbation", control_label="control",
        output_path=out / "w.h5ad", format_mismatch_policy="convert",
    )
    capsys.readouterr()
    result = cx.wilcoxon_test(
        csr, perturbation_column="perturbation", control_label="control", output_path=out / "w.h5ad",
        format_mismatch_policy="convert", verbose=2,
    )
    printed = capsys.readouterr().out
    ledger = next(line for line in printed.splitlines() if "memory budget" in line)
    items = [entry.rsplit(", ", 1)[0] for entry in ledger.split(": ", 2)[2].split("; ")]
    assert items == ["a chunk of 40 genes, its cells dense and every group's results", "X, read once and held by gene"]
    assert "reading it into memory by gene" in printed and "converting to a temporary" not in printed
    assert sorted(p.name for p in out.iterdir()) == ["w.h5ad"]
    expected = cx.wilcoxon_test(
        csc, perturbation_column="perturbation", control_label="control", output_path=tmp_path / "w_csc.h5ad", verbose=0,
    )
    got, want = ad.read_h5ad(result.result_path), ad.read_h5ad(expected.result_path)
    for layer in ("z_score", "pvalue", "logfoldchanges", "pts"):
        np.testing.assert_array_equal(got.layers[layer], want.layers[layer])


def test_wilcoxon_converts_to_a_file_when_the_copy_does_not_fit(tmp_path, monkeypatch, capsys):
    """A copy larger than half of what the budget leaves goes to a temporary
    file, as the disk estimate says, and the budget holds no X."""
    from crispyx._namespaces import estimate_disk_usage
    from crispyx.io import convert

    monkeypatch.setattr(convert, "other_layout_bytes", lambda *args, **kwargs: 1e15)
    csr = _wilcoxon_screen(tmp_path / "csr.h5ad", "csr")
    kwargs = dict(perturbation_column="perturbation", control_label="control", output_path=tmp_path / "w.h5ad",
                  format_mismatch_policy="convert")
    assert "scratch" in estimate_disk_usage("wilcoxon_test", csr, **kwargs)
    capsys.readouterr()
    cx.wilcoxon_test(csr, verbose=2, **kwargs)
    printed = capsys.readouterr().out
    assert "converting to a temporary CSC copy" in printed and "reading it into memory" not in printed
    ledger = next(line for line in printed.splitlines() if "memory budget" in line)
    assert "X, read once" not in ledger and "a block of cells" not in ledger
