"""PCA, neighbors and UMAP, checked against scikit-learn where it applies.

``use_highly_variable=True`` is covered end to end in ``test_hvg.py``.
"""

from __future__ import annotations

import os
import tracemalloc
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numba
import numpy as np
import pytest
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

import crispyx as cx
from crispyx._core import budget as _memory
from crispyx.io.h5 import write_obsm_to_h5ad, write_obsp_to_h5ad, write_uns_dict_to_h5ad, write_varm_to_h5ad
from crispyx.preprocessing.embedding import (
    _fit_pca,
    _pca_chunk_size,
    _pca_peak_bytes,
    _pca_scratch_path,
    neighbors,
    umap,
)


def _counts(n_obs: int = 400, n_vars: int = 60, seed: int = 0) -> np.ndarray:
    """Sparse counts whose first five genes carry most of the variance, so the
    leading principal components are well separated."""
    rng = np.random.default_rng(seed)
    X = (rng.random((n_obs, n_vars)) < 0.3) * rng.poisson(4, (n_obs, n_vars))
    X[:, :5] *= 4
    return X.astype(np.float32)


def _write(path: Path, X: np.ndarray, **slots) -> Path:
    adata = ad.AnnData(sparse.csr_matrix(X), **slots)
    adata.obs_names = [f"cell_{i}" for i in range(X.shape[0])]
    adata.var_names = [f"gene_{j}" for j in range(X.shape[1])]
    adata.write(path)
    return path


def _assert_same_up_to_sign(actual: np.ndarray, expected: np.ndarray, **tol) -> None:
    """Principal axes are defined up to sign; compare column by column."""
    for j in range(expected.shape[1]):
        sign = np.sign(actual[:, j] @ expected[:, j]) or 1.0
        np.testing.assert_allclose(sign * actual[:, j], expected[:, j], err_msg=f"component {j}", **tol)


@pytest.fixture
def backed(tmp_path):
    X = _counts()
    adata = ad.read_h5ad(_write(tmp_path / "pca.h5ad", X), backed="r")
    yield adata, X.astype(np.float64)
    adata.file.close()


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_vars, kwargs, expected_method",
    [
        (5_000, dict(memory_limit_gb=32), "covariance"),     # 0.2 GB matrix
        (50_000, dict(memory_limit_gb=16), "incremental"),   # 20 GB matrix
        (16_000, dict(memory_limit_gb=8), "covariance"),     # 2 GB matrix: fits, so the exact method
        (5_000, dict(memory_limit_gb=32, method="incremental"), "incremental"),
    ],
    ids=["auto-small", "auto-large", "auto-fits", "explicit"],
)
def test_pca_chunk_size_selects_method(n_vars, kwargs, expected_method):
    chunk_size, method = _pca_chunk_size(n_vars, 50, **kwargs)
    assert isinstance(chunk_size, int) and chunk_size > 0
    assert method == expected_method


def test_pca_chunk_size_fits_the_budget():
    chunk_size, method = _pca_chunk_size(20_000, 50, memory_limit_gb=1, method="incremental")
    assert 256 <= chunk_size <= 4096
    assert _pca_peak_bytes(method, 20_000, 50, chunk_size) <= 0.5e9 or chunk_size == 256
    assert _pca_chunk_size(1_000, 50, memory_limit_gb=1, min_chunk=128, max_chunk=256)[0] <= 256


def test_forced_covariance_over_the_budget_raises():
    with pytest.raises(MemoryError, match="method='incremental'"):
        _pca_chunk_size(30_000, 50, memory_limit_gb=4, method="covariance")  # 7.2 GB matrix


@pytest.mark.parametrize("dense", [False, True])
def test_covariance_pca_matches_sklearn(dense):
    X = _counts().astype(np.float64)
    adata = ad.AnnData(X if dense else sparse.csr_matrix(X))
    cx.pp.pca(adata, n_comps=10, method="covariance", chunk_size=64, show_progress=False)
    ref = PCA(10, svd_solver="full").fit(X)
    np.testing.assert_allclose(adata.uns["pca"]["variance_ratio"], ref.explained_variance_ratio_, atol=1e-12)
    np.testing.assert_allclose(adata.uns["pca"]["variance"], ref.explained_variance_, rtol=1e-10)  # n - 1
    _assert_same_up_to_sign(adata.varm["PCs"], ref.components_.T, atol=1e-6)  # stored as float32
    _assert_same_up_to_sign(adata.obsm["X_pca"], ref.transform(X), rtol=1e-5, atol=1e-5)
    assert adata.uns["pca"]["method"] == "covariance"
    assert adata.uns["pca"]["chunk_size"] == 64


@pytest.mark.parametrize("method", ["covariance", "incremental"])
def test_components_have_a_canonical_sign(method):
    """scikit-learn's convention: each component's largest loading is
    positive, whatever sign LAPACK returned, so X_pca is the same on any
    BLAS."""
    adata = ad.AnnData(sparse.csr_matrix(_counts()))
    cx.pp.pca(adata, n_comps=10, method=method, chunk_size=64, use_highly_variable=False, show_progress=False)
    pcs = adata.varm["PCs"]
    assert np.all(pcs[np.argmax(np.abs(pcs), axis=0), np.arange(pcs.shape[1])] > 0)


def test_covariance_pca_is_exact_for_genes_with_large_means():
    """E[x²] - E[x]² cancels for a gene whose mean dwarfs its spread; the
    accumulation shifts by the first chunk's means first."""
    X = _counts().astype(np.float64)
    X[:, :5] += 1e7
    fit = _fit_pca(sparse.csr_matrix(X), "covariance", 10, 64, None, show_progress=False)
    ref = PCA(10, svd_solver="full").fit(X)
    np.testing.assert_allclose(fit["variance_ratio"], ref.explained_variance_ratio_, rtol=1e-8)
    _assert_same_up_to_sign(fit["components"].T, ref.components_.T, atol=1e-7)


def test_lanczos_finds_the_eigenpairs_eigh_does(monkeypatch):
    """The covariance fit's leading eigenpairs by Lanczos, from the upper
    triangle alone, equal LAPACK's eigh to rounding; a small matrix, or a
    Lanczos run that does not converge, goes to eigh."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import ArpackNoConvergence

    from crispyx.preprocessing import embedding

    X = np.random.default_rng(0).standard_normal((300, 120)) * np.linspace(3, 0.5, 120)
    covariance = X.T @ X / 300
    expected_values, expected_vectors = eigh(covariance, subset_by_index=[110, 119])
    upper = np.asfortranarray(np.triu(covariance))  # dsyrk leaves the lower triangle zero
    values, vectors = embedding._leading_eigenpairs(upper.copy(order="F"), 10)
    np.testing.assert_allclose(values, expected_values[::-1], rtol=1e-12)
    _assert_same_up_to_sign(vectors, expected_vectors[:, ::-1], atol=1e-10)

    calls = []

    def no_convergence(*args, **kwargs):
        calls.append(kwargs["k"])
        raise ArpackNoConvergence("no convergence", np.empty(0), np.empty((120, 0)))

    monkeypatch.setattr(embedding, "eigsh", no_convergence)
    values, vectors = embedding._leading_eigenpairs(upper.copy(order="F"), 10)
    np.testing.assert_allclose(values, expected_values[::-1], rtol=1e-12)
    _assert_same_up_to_sign(vectors, expected_vectors[:, ::-1], atol=1e-10)
    embedding._leading_eigenpairs(np.asfortranarray(upper[:40, :40]), 10)  # 4 genes a component: eigh
    assert calls == [10]


def test_a_zero_covariance_falls_back_to_eigh():
    """Every gene constant: the covariance is zero, ARPACK loses its start
    vector (ArpackError, not ArpackNoConvergence), and eigh gives zero
    eigenpairs."""
    from crispyx.preprocessing import embedding

    values, vectors = embedding._leading_eigenpairs(np.zeros((150, 150), order="F"), 20)
    assert values.shape == (20,) and not values.any()
    assert vectors.shape == (150, 20) and np.isfinite(vectors).all()


def test_a_repeated_leading_eigenvalue_is_found_every_time():
    """Lanczos from one start vector finds a repeated eigenvalue only as
    many times as rounding seeds its copies, and returns a smaller one in
    place of a copy it misses (unchecked, 15 of 20 calls found 18 of the 20
    copies when this test was written); checked against the matrix deflated
    by the vectors found, every call gives eigh's eigenpairs."""
    from scipy.linalg import eigh

    from crispyx.preprocessing import embedding

    n, k = 400, 50
    rotation, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))
    matrix = (rotation * np.concatenate([np.full(20, 5.0), np.linspace(4, 0.1, n - 20)])) @ rotation.T
    matrix = (matrix + matrix.T) / 2
    expected = eigh(matrix, subset_by_index=[n - k, n - 1], eigvals_only=True)[::-1]
    for _ in range(20):
        values, vectors = embedding._leading_eigenpairs(np.asfortranarray(np.triu(matrix)), k)
        np.testing.assert_allclose(values, expected, rtol=1e-12)
        np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-10)


def test_covariance_pca_does_not_depend_on_the_chunk():
    matrix = sparse.csr_matrix(_counts())
    a, b = (_fit_pca(matrix, "covariance", 10, chunk, None, show_progress=False) for chunk in (64, 400))
    np.testing.assert_allclose(a["components"], b["components"], atol=1e-12)
    np.testing.assert_allclose(a["variance"], b["variance"], rtol=1e-12)


def test_default_chunk_does_not_depend_on_free_memory():
    """With the memory to spare, the chunk (which IncrementalPCA's result
    depends on) is the same on every machine."""
    chunks = {_pca_chunk_size(2_000, 50, memory_limit_gb=gb, method="incremental")[0] for gb in (4, 16, 256)}
    assert chunks == {4096}


def test_incremental_pca_matches_sklearn_on_leading_components(backed):
    """Incremental PCA is approximate; the well-separated leading components agree."""
    adata, X = backed
    fit = _fit_pca(adata.X, "incremental", 10, 64, None, show_progress=False)
    ref = PCA(10, svd_solver="full").fit(X)
    assert fit["components"].shape == (10, X.shape[1])
    np.testing.assert_allclose(fit["variance_ratio"], ref.explained_variance_ratio_, atol=0.01)
    scores = (X - fit["mean"]) @ fit["components"].T
    _assert_same_up_to_sign(scores[:, :5], ref.transform(X)[:, :5], rtol=0.01, atol=0.05)


def test_incremental_pca_fits_a_short_final_chunk():
    """400 cells in chunks of 98 leave 8 < n_comps: they join the chunk before
    rather than being left out of the fit."""
    X = _counts()
    fit = _fit_pca(sparse.csr_matrix(X), "incremental", 10, 98, None, show_progress=False)
    np.testing.assert_allclose(fit["mean"], X.astype(np.float64).mean(axis=0), rtol=1e-12)


def _traced_peak(fn) -> int:
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_covariance_fit_holds_one_gene_by_gene_matrix():
    n_vars, chunk = 3_000, 512
    matrix = sparse.random(2_048, n_vars, density=0.05, format="csr", random_state=0, dtype=np.float32)
    peak =_traced_peak(lambda: _fit_pca(matrix, "covariance", 20, chunk, None, show_progress=False))
    assert peak < 1.25 * 8 * n_vars**2 + 16 * chunk * n_vars


def test_backed_pca_memory_does_not_grow_with_the_cells(tmp_path):
    """Scores are written to the file a chunk at a time: 4x the cells adds far
    less than the n x k float32 score matrix."""
    n_comps, peaks = 20, {}
    for n_obs in (10_000, 40_000):
        X = sparse.random(n_obs, 40, density=0.3, format="csr", random_state=0, dtype=np.float32)
        path = tmp_path / f"cells_{n_obs}.h5ad"
        ad.AnnData(X).write(path)
        backed = cx.AnnData(path)
        peaks[n_obs] = _traced_peak(
            lambda backed=backed: cx.pp.pca(backed, n_comps=n_comps, chunk_size=2_048, show_progress=False)
        )
        with h5py.File(path, "r") as f:
            assert f["obsm/X_pca"].shape == (n_obs, n_comps)
            assert list(f["obsm"]) == ["X_pca"]
        assert not _pca_scratch_path(path).exists()
    assert peaks[40_000] - peaks[10_000] < 0.5 * 30_000 * n_comps * 4


@pytest.mark.parametrize("use_highly_variable", [False, True])
def test_pca_writes_results_to_the_backed_file(tmp_path, use_highly_variable):
    """cx.pp.pca on an on-disk AnnData writes X_pca / PCs / uns to the file,
    restricted to the highly variable genes only when asked."""
    X = _counts()
    hvg = np.arange(X.shape[1]) < 30
    path = _write(tmp_path / "pca.h5ad", X)
    adata = ad.read_h5ad(path)
    adata.var["highly_variable"] = hvg
    adata.write(path)

    backed = cx.read_h5ad_ondisk(path)
    assert cx.pp.pca(backed, n_comps=8, use_highly_variable=use_highly_variable, show_progress=False) is None

    reopened = cx.read_h5ad_ondisk(path)
    used = X[:, hvg] if use_highly_variable else X
    ref = PCA(8, svd_solver="full").fit(used.astype(np.float64))
    _assert_same_up_to_sign(np.asarray(reopened.obsm["X_pca"]), ref.transform(used), rtol=1e-4, atol=1e-3)
    pcs = np.asarray(reopened.varm["PCs"])
    assert pcs.shape == (X.shape[1], 8)
    np.testing.assert_array_equal(np.any(pcs != 0, axis=1), hvg if use_highly_variable else np.ones_like(hvg))
    info = reopened.uns["pca"].load()
    assert info["n_comps"] == 8
    assert bool(info["use_highly_variable"]) is use_highly_variable
    np.testing.assert_allclose(info["variance_ratio"], ref.explained_variance_ratio_, rtol=1e-4)


@pytest.mark.parametrize("order", ["C", "F"])
def test_pca_leaves_an_in_memory_matrix_untouched(order):
    """Rows of a dense float64 X can reach the projection as views (a one-row
    tail chunk, or a Fortran-ordered X in one chunk); centring must not write
    through them."""
    X = np.asarray(np.random.default_rng(0).random((257, 50)), order=order)
    adata = ad.AnnData(X.copy(order=order))
    cx.pp.pca(adata, n_comps=5, chunk_size=256 if order == "C" else 512, use_highly_variable=False, show_progress=False)
    np.testing.assert_array_equal(adata.X, X)


def test_pca_on_a_linked_file_with_a_read_only_source(tmp_path):
    """A standardized file's X is an external link: PCA writes to the linked
    file and only reads the source, which may be read-only."""
    from crispyx.io.convert import _write_linked_h5ad

    source, linked = tmp_path / "source.h5ad", tmp_path / "linked.h5ad"
    adata = ad.AnnData(sparse.csr_matrix(_counts()))
    adata.write(source)
    _write_linked_h5ad(source, linked, obs=adata.obs, var=adata.var, uns={})
    source.chmod(0o444)
    try:
        if os.access(source, os.W_OK):
            pytest.skip("running as a user who can write a read-only file")
        cx.pp.pca(cx.AnnData(linked), n_comps=5, show_progress=False)
    finally:
        source.chmod(0o644)
    assert ad.read_h5ad(linked).obsm["X_pca"].shape == (400, 5)


def test_interrupted_pca_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = _write(tmp_path / "pca.h5ad", _counts())
    cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)
    before = ad.read_h5ad(path).obsm["X_pca"]

    def fail(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("crispyx.preprocessing.embedding._project", fail)
    with pytest.raises(KeyboardInterrupt):
        cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)
    with h5py.File(path, "r") as f:
        assert list(f["obsm"]) == ["X_pca"]
    assert not _pca_scratch_path(path).exists()
    np.testing.assert_array_equal(ad.read_h5ad(path).obsm["X_pca"], before)


def test_pca_on_a_path_writes_to_the_file(tmp_path):
    path = _write(tmp_path / "pca.h5ad", _counts())
    assert cx.pp.pca(str(path), n_comps=8, show_progress=False) is None
    assert ad.read_h5ad(path).obsm["X_pca"].shape == (400, 8)


def test_pca_disk_estimate_is_what_it_writes(tmp_path):
    """estimate_disk_usage("pca") gives the arrays pca adds to the file, over
    the components it can have (12 highly variable genes, so 12 of the 20
    asked), and its uncompressed scores for the scratch file beside it."""
    X = _counts()
    path = _write(tmp_path / "pca.h5ad", X, var={"highly_variable": np.arange(X.shape[1]) < 12})
    estimate = cx.estimate_disk_usage("pca", path, n_comps=20)
    assert cx.estimate_disk_usage("pca", path, n_comps=20, copy=True) == {}  # nothing is written
    cx.pp.pca(path, n_comps=20, show_progress=False)
    with h5py.File(path, "r") as f:
        assert f["obsm/X_pca"].shape == (X.shape[0], 12)
        written = sum(f[key][()].nbytes for key in ("obsm/X_pca", "varm/PCs", "var/pca_mean"))
        scores_on_disk = f["obsm/X_pca"].id.get_storage_size()
    assert estimate["output"].required_bytes == written
    assert scores_on_disk <= estimate["scratch"].required_bytes == 4 * X.shape[0] * 12
    assert str(estimate["scratch"].path) == str(tmp_path)


def test_pca_copy_from_a_path_returns_the_same_embedding(tmp_path):
    path = _write(tmp_path / "pca.h5ad", _counts())
    copied = cx.pp.pca(path, n_comps=8, copy=True, show_progress=False)
    assert isinstance(copied, ad.AnnData)
    assert "X_pca" not in ad.read_h5ad(path).obsm  # copy leaves the file alone
    backed = cx.read_h5ad_ondisk(path)
    cx.pp.pca(backed, n_comps=8, show_progress=False)
    np.testing.assert_allclose(copied.obsm["X_pca"], np.asarray(cx.read_h5ad_ondisk(path).obsm["X_pca"]))


# ---------------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------------

def _embedded(n_obs: int = 150, n_dims: int = 8, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    return ad.AnnData(sparse.csr_matrix((n_obs, 5)), obsm={"X_pca": rng.normal(size=(n_obs, n_dims)).astype(np.float32)})


def _neighbor_sets(distances) -> list[set[int]]:
    d = sparse.csr_matrix(distances)
    return [set(d.indices[d.indptr[i]:d.indptr[i + 1]]) for i in range(d.shape[0])]


@pytest.mark.parametrize("n_pcs", [None, 5])
def test_sklearn_neighbors_match_nearest_neighbors(n_pcs):
    adata = _embedded()
    neighbors(adata, n_neighbors=10, n_pcs=n_pcs, method="sklearn", show_progress=False)
    emb = adata.obsm["X_pca"][:, : n_pcs or adata.obsm["X_pca"].shape[1]]
    _, idx = NearestNeighbors(n_neighbors=10).fit(emb).kneighbors(emb)
    assert _neighbor_sets(adata.obsp["distances"]) == [set(row) for row in idx]
    assert adata.obsp["connectivities"].shape == (adata.n_obs, adata.n_obs)
    params = adata.uns["neighbors"]["params"]
    assert (params["n_neighbors"], params["method"], params["metric"]) == (10, "sklearn", "euclidean")
    assert params["n_pcs"] == (n_pcs or emb.shape[1])


def test_umap_method_neighbors_agree_with_exact_neighbors():
    pytest.importorskip("pynndescent")
    adata = _embedded(n_obs=100)
    neighbors(adata, n_neighbors=10, method="umap", show_progress=False)
    emb = adata.obsm["X_pca"]
    _, idx = NearestNeighbors(n_neighbors=10).fit(emb).kneighbors(emb)
    found = _neighbor_sets(adata.obsp["distances"])
    overlap = np.mean([len(f & set(row)) / 10 for f, row in zip(found, idx)])
    assert overlap > 0.95  # approximate search, exact on almost every row at this size


def test_neighbors_copy_leaves_the_input_untouched():
    adata = _embedded()
    result = neighbors(adata, n_neighbors=10, copy=True, method="sklearn", show_progress=False)
    assert "distances" in result.obsp
    assert "distances" not in adata.obsp


def test_neighbors_without_pca_raises():
    with pytest.raises(ValueError, match="not found in adata.obsm"):
        neighbors(ad.AnnData(sparse.random(50, 20, density=0.3, format="csr", random_state=0)), n_neighbors=10)


def test_connectivities_are_scanpys_fuzzy_graph():
    """The weights are UMAP's fuzzy simplicial set, as Scanpy builds it on
    the same neighbours: no self-edges, symmetric, at most 1."""
    import scanpy as sc

    adata = _embedded()
    neighbors(adata, n_neighbors=10, method="sklearn", show_progress=False)
    expected = adata.copy()
    sc.pp.neighbors(expected, n_neighbors=10, use_rep="X_pca", transformer="sklearn")
    connectivities = adata.obsp["connectivities"]
    np.testing.assert_allclose(connectivities.toarray(), expected.obsp["connectivities"].toarray(), atol=1e-5)  # distances in float32 there
    assert connectivities.diagonal().max() == 0 and connectivities.max() <= 1
    assert abs(connectivities - connectivities.T).max() == 0


# ---------------------------------------------------------------------------
# UMAP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_components", [2, 3])
def test_umap_embedding(n_components):
    adata = _embedded()
    neighbors(adata, n_neighbors=10, method="sklearn", show_progress=False)
    result = umap(adata, n_components=n_components, min_dist=0.3, spread=1.5, copy=True)
    assert result is not adata
    assert "X_umap" not in adata.obsm
    assert umap(adata, n_components=n_components) is None  # in place
    assert adata.obsm["X_umap"].shape == (adata.n_obs, n_components)
    assert result.obsm["X_umap"].shape == (adata.n_obs, n_components)
    assert np.isfinite(result.obsm["X_umap"]).all()
    assert "umap" in result.uns


@pytest.fixture(scope="module")
def branches() -> ad.AnnData:
    """600 cells along four branches of a 3-D latent, embedded in 20
    components, with their 15-neighbour graph: connected, and enough cells
    for the layout's threads to race. Read only: copy before changing."""
    rng = np.random.default_rng(0)
    n = 600
    branch, t = rng.integers(0, 4, n), rng.uniform(0, 1, n)
    latent = t[:, None] * rng.normal(size=(4, 3))[branch] * 5 + rng.normal(scale=0.05, size=(n, 3))
    adata = ad.AnnData(sparse.csr_matrix((n, 5)), obsm={"X_pca": (latent @ rng.normal(size=(3, 20))).astype(np.float32)})
    neighbors(adata, n_neighbors=15, method="sklearn", show_progress=False)
    return adata


@pytest.mark.skipif(
    min(_memory._resolve_n_jobs(None), numba.config.NUMBA_NUM_THREADS) < 2, reason="one thread: nothing runs in parallel"
)
def test_umap_on_threads_keeps_the_graphs_neighbours(branches):
    """n_jobs > 1 lays the graph out on threads: not the serial embedding to
    the bit, but as faithful to the graph, and the record says so."""
    adata = branches
    graph = _neighbor_sets(adata.obsp["distances"])

    def kept(embedding):
        found = NearestNeighbors(n_neighbors=15).fit(embedding).kneighbors(embedding, return_distance=False)
        return np.mean([len(set(row) & cell) / 15 for row, cell in zip(found, graph)])

    serial = umap(adata, n_jobs=1, copy=True)
    threaded = umap(adata, n_jobs=4, copy=True)
    assert "n_jobs" not in serial.uns["umap"]["params"] and threaded.uns["umap"]["params"]["n_jobs"] > 1
    serial, threaded = serial.obsm["X_umap"], threaded.obsm["X_umap"]
    assert np.isfinite(threaded).all() and abs(kept(threaded) - kept(serial)) < 0.03


@pytest.mark.parametrize("copy", [False, True])
def test_umap_leaves_the_graph_as_it_is(branches, copy):
    """Weak edges too, which umap-learn drops for its layout."""
    adata = branches.copy()
    before = adata.obsp["connectivities"].copy()
    before.data[::50] = 1e-4
    adata.obsp["connectivities"] = before.copy()
    umap(adata, n_jobs=1, copy=copy)
    np.testing.assert_array_equal(adata.obsp["connectivities"].data, before.data)


def test_umap_takes_copy_in_scanpys_position():
    """``n_jobs`` came after scanpy's arguments, so ``copy`` keeps its place."""
    adata = _embedded()
    neighbors(adata, n_neighbors=10, method="sklearn", show_progress=False)
    out = umap(adata, 0.5, 1.0, 2, "neighbors", 0, True)
    assert out is not adata and "X_umap" in out.obsm and "X_umap" not in adata.obsm
    assert cx.tl.umap(adata, 0.5, 1.0, 2, "neighbors", 0, True) is not None


def test_umap_of_too_few_cells_for_the_spectral_start_starts_at_random():
    adata = _embedded(n_obs=3)
    neighbors(adata, n_neighbors=3, method="sklearn", show_progress=False)
    with pytest.warns(UserWarning, match="too few for the spectral start"):
        umap(adata, n_jobs=1)
    assert adata.obsm["X_umap"].shape == (3, 2) and np.isfinite(adata.obsm["X_umap"]).all()
    single = _embedded(n_obs=1)
    neighbors(single, n_neighbors=1, method="sklearn", show_progress=False)
    with pytest.raises(ValueError, match="has no edges"):
        umap(single, n_jobs=1)


def test_umap_without_neighbors_raises():
    with pytest.raises(ValueError, match="not found in adata.uns"):
        umap(_embedded())


def test_pca_neighbors_umap_pipeline_on_a_backed_file(tmp_path):
    path = _write(tmp_path / "pipeline.h5ad", _counts(n_obs=100))
    backed = cx.read_h5ad_ondisk(path)
    cx.pp.pca(backed, n_comps=15, show_progress=False)
    copied = cx.pp.pca(backed, n_comps=15, copy=True, show_progress=False)
    assert isinstance(copied, ad.AnnData)
    copied = cx.pp.neighbors(backed, n_neighbors=5, method="sklearn", copy=True, show_progress=False)
    assert isinstance(copied, ad.AnnData) and "distances" in copied.obsp
    assert cx.pp.neighbors(backed, n_neighbors=5, method="sklearn", show_progress=False) is None
    cx.tl.umap(backed)

    reopened = cx.read_h5ad_ondisk(path)
    assert reopened.obsm["X_pca"].shape == (100, 15)
    assert reopened.obsp["distances"].shape == (100, 100)
    assert reopened.obsp["connectivities"].nnz > 0
    assert reopened.obsm["X_umap"].shape == (100, 2)
    assert reopened.uns["neighbors"].load()["params"]["n_neighbors"] == 5
    assert "umap" in reopened.uns


def test_pca_neighbors_and_umap_take_data_by_name(tmp_path):
    """Their first parameter is ``data``, as every crispyx function's is,
    given a path or an AnnData."""
    path = _write(tmp_path / "named.h5ad", _counts(n_obs=100))
    cx.pp.pca(data=path, n_comps=5, use_highly_variable=False, show_progress=False)
    cx.pp.neighbors(data=path, n_neighbors=5, method="sklearn", show_progress=False)
    cx.tl.umap(data=path, n_jobs=1)
    assert {"X_pca", "X_umap"} <= set(ad.read_h5ad(path).obsm)
    copied = cx.pp.pca(data=ad.read_h5ad(path), n_comps=5, copy=True, show_progress=False)
    assert copied.obsm["X_pca"].shape == (100, 5)


def test_leiden_matches_scanpy_on_the_stored_graph(tmp_path):
    pytest.importorskip("igraph")
    import scanpy as sc

    path = _write(tmp_path / "leiden.h5ad", _counts(n_obs=150))
    cx.pp.pca(path, n_comps=10, show_progress=False)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", show_progress=False)
    cx.tl.leiden(path, 0.8, random_state=3)
    stored = ad.read_h5ad(path)
    expected = stored.copy()
    sc.tl.leiden(expected, 0.8, flavor="igraph", directed=False, n_iterations=2, random_state=3)
    assert stored.obs["leiden"].dtype == "category"
    assert stored.obs["leiden"].tolist() == expected.obs["leiden"].tolist()
    assert list(stored.obs["leiden"].cat.categories) == list(expected.obs["leiden"].cat.categories)
    assert stored.uns["leiden"]["params"]["resolution"] == 0.8


def test_leiden_without_neighbors_raises(tmp_path):
    pytest.importorskip("igraph")
    path = _write(tmp_path / "plain.h5ad", _counts(n_obs=20))
    with pytest.raises(ValueError, match="run cx.pp.neighbors first"):
        cx.tl.leiden(path)
    with pytest.raises(ValueError, match=r"read_h5ad_ondisk\(path\) instead\.$"):  # no inplace=False to offer
        cx.tl.leiden(ad.read_h5ad(path, backed="r"))


def test_leiden_passes_scanpy_no_argument_it_deprecates(tmp_path):
    """Scanpy 1.13 deprecates leiden's neighbors_key and key_added; crispyx
    passes neither, whatever keys its own caller gives."""
    pytest.importorskip("igraph")
    path = _write(tmp_path / "leiden.h5ad", _counts(n_obs=150))
    cx.pp.pca(path, n_comps=10, show_progress=False)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", key_added="alt", show_progress=False)
    package = Path(cx.__file__).resolve().parent
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cx.tl.leiden(path, 0.8, neighbors_key="alt", key_added="clusters")
    ours = [f"{w.filename}:{w.lineno}: {w.message}" for w in caught
            if issubclass(w.category, FutureWarning) and Path(w.filename).resolve().is_relative_to(package)]
    assert not ours
    assert ad.read_h5ad(path).obs["clusters"].nunique() > 1


# ---------------------------------------------------------------------------
# h5ad write helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("slot", ["obsm", "varm", "obsp", "uns"])
def test_write_helpers_round_trip(tmp_path, slot):
    rng = np.random.default_rng(0)
    path = tmp_path / "slots.h5ad"
    ad.AnnData(sparse.random(50, 20, density=0.3, format="csr", random_state=0)).write(path)
    if slot == "obsm":
        value = rng.normal(size=(50, 10)).astype(np.float32)
        write_obsm_to_h5ad(path, "embedding", value)
        np.testing.assert_array_equal(ad.read_h5ad(path).obsm["embedding"], value)
    elif slot == "varm":
        value = rng.normal(size=(20, 5)).astype(np.float32)
        write_varm_to_h5ad(path, "PCs", value)
        np.testing.assert_array_equal(ad.read_h5ad(path).varm["PCs"], value)
    elif slot == "obsp":
        value = sparse.random(50, 50, density=0.1, format="csr", random_state=1)
        write_obsp_to_h5ad(path, "connectivities", value)
        np.testing.assert_array_equal(ad.read_h5ad(path).obsp["connectivities"].toarray(), value.toarray())
    else:
        value = {"variance_ratio": np.array([0.5, 0.3, 0.1]), "n_comps": 10, "method": "covariance"}
        write_uns_dict_to_h5ad(path, "pca", value)
        stored = ad.read_h5ad(path).uns["pca"]
        np.testing.assert_array_equal(stored["variance_ratio"], value["variance_ratio"])
        assert stored["n_comps"] == 10 and stored["method"] == "covariance"


def test_uns_text_arrays_are_written_and_other_object_arrays_refused(tmp_path):
    path = _write(tmp_path / "uns.h5ad", _counts())
    write_uns_dict_to_h5ad(path, "labels", {"names": np.array(["a", "b"], dtype=object), "codes": ["x", "y"]})
    stored = ad.read_h5ad(path).uns["labels"]
    assert list(stored["names"]) == ["a", "b"] and list(stored["codes"]) == ["x", "y"]
    with pytest.raises(TypeError, match="only when it holds strings"):
        write_uns_dict_to_h5ad(path, "mixed", {"v": np.array([1, None, 2.5], dtype=object)})
    with pytest.raises(TypeError, match="mixing text and other values"):
        write_uns_dict_to_h5ad(path, "mixed", {"v": ["a", 1, 2.5]})  # NumPy makes this '<U32', not object


def test_pca_fails_before_the_passes_when_the_file_is_open_elsewhere(tmp_path, monkeypatch):
    """The results could not be written while another handle holds the file:
    say so before computing anything, not after."""
    path = _write(tmp_path / "pca.h5ad", _counts())

    def never(*args, **kwargs):
        raise AssertionError("fit ran although the results could not be written")

    monkeypatch.setattr("crispyx.preprocessing.embedding._fit_pca", never)
    with h5py.File(path, "r"):
        with pytest.raises(OSError, match="open elsewhere"):
            cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)


def test_pca_without_any_highly_variable_gene_raises():
    adata = ad.AnnData(sparse.csr_matrix(_counts()))
    adata.var["highly_variable"] = False
    with pytest.raises(ValueError, match="marks no genes"):
        cx.pp.pca(adata, n_comps=5, show_progress=False)


def test_pca_records_the_chunk_the_fit_used():
    """IncrementalPCA needs at least n_comps rows per chunk."""
    adata = ad.AnnData(sparse.csr_matrix(_counts()))
    cx.pp.pca(adata, n_comps=20, method="incremental", chunk_size=8, use_highly_variable=False, show_progress=False)
    assert adata.uns["pca"]["chunk_size"] == 20


def test_a_handle_opened_during_the_passes_gives_the_clear_error(tmp_path, monkeypatch):
    from crispyx.preprocessing import embedding as dimred

    path = _write(tmp_path / "pca.h5ad", _counts())
    project, held = dimred._project, []

    def project_then_open(*args, **kwargs):
        project(*args, **kwargs)
        held.append(h5py.File(path, "r"))  # a reader arriving mid-run

    monkeypatch.setattr(dimred, "_project", project_then_open)
    try:
        with pytest.raises(OSError, match="open elsewhere"):
            cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)
    finally:
        for f in held:
            f.close()
    assert not _pca_scratch_path(path).exists()


def test_pca_on_a_read_only_file_says_so(tmp_path):
    path = _write(tmp_path / "pca.h5ad", _counts())
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("running as a user who can write a read-only file")
        with pytest.raises(PermissionError, match="not writable"):
            cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)
    finally:
        path.chmod(0o644)


def test_recorded_chunk_is_capped_by_the_cells():
    adata = ad.AnnData(sparse.csr_matrix(_counts()))
    cx.pp.pca(adata, n_comps=5, method="covariance", use_highly_variable=False, show_progress=False)
    assert adata.uns["pca"]["chunk_size"] == adata.n_obs


def test_returned_scores_do_not_steer_the_method(monkeypatch):
    """Both methods hold the same scores, so they must not tip auto to the
    slower, approximate one."""
    assert _pca_chunk_size(2_000, 50, n_obs_in_memory=2_000_000, memory_limit_gb=1)[1] == "covariance"


def test_pca_checks_the_scratch_directory_before_the_passes(tmp_path, monkeypatch):
    path = _write(tmp_path / "pca.h5ad", _counts())

    def never(*args, **kwargs):
        raise AssertionError("fit ran although the scratch file could not be created")

    monkeypatch.setattr("crispyx.preprocessing.embedding._fit_pca", never)
    tmp_path.chmod(0o555)
    try:
        if os.access(tmp_path, os.W_OK):
            pytest.skip("running as a user who can write a read-only directory")
        with pytest.raises(PermissionError, match="scratch file"):
            cx.pp.pca(cx.AnnData(path), n_comps=5, show_progress=False)
    finally:
        tmp_path.chmod(0o755)


def test_progress_bars_follow_tqdm_disable(tmp_path):
    """HVG selection and PCA draw their bars through the shared helper, so
    TQDM_DISABLE silences them as it does every other crispyx bar. tqdm reads
    the variable when it is imported, hence a fresh interpreter per case."""
    import os
    import subprocess
    import sys

    script = (
        "import os\n"
        "import crispyx as cx\n"
        "path = os.environ['BARS_PATH']\n"
        "cx.pp.highly_variable_genes(path, flavor='mean_dispersion', n_top_genes=20, cell_mask=None)\n"
        "cx.pp.pca(path, n_comps=5)\n"
    )
    source = str(Path(cx.__file__).parents[1])

    def start(name, **extra):
        env = {k: v for k, v in os.environ.items() if k != "TQDM_DISABLE"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [source, env.get("PYTHONPATH")]))
        env["BARS_PATH"] = str(_write(tmp_path / f"{name}.h5ad", _counts()))
        with open(tmp_path / f"{name}.err", "w") as err:
            return subprocess.Popen([sys.executable, "-c", script], env={**env, **extra},
                                    stdout=subprocess.DEVNULL, stderr=err), tmp_path / f"{name}.err"

    def stderr(started):
        run, err = started
        run.wait()
        assert run.returncode == 0, err.read_text()
        return err.read_text()

    # The two interpreters run side by side, each on its own file.
    started = start("shown"), start("hidden", TQDM_DISABLE="1")
    shown, hidden = (stderr(run) for run in started)
    for bar in ("Computing gene moments", "Computing covariance", "Transforming data"):
        assert bar in shown
        assert bar not in hidden


def test_show_progress_none_means_no_bar(tmp_path):
    path = _write(tmp_path / "quiet.h5ad", _counts())
    cx.pp.pca(path, n_comps=5, show_progress=None)
    assert ad.read_h5ad(path).obsm["X_pca"].shape == (400, 5)


def test_pca_refuses_what_does_not_fit_beside_the_footprint(monkeypatch):
    """Nothing held after the import: a forced method that fits the limit but
    not the limit less crispyx's footprint is refused, not run past it."""
    from crispyx._core import budget as _memory

    monkeypatch.setattr(_memory, "_cgroup_limits", lambda: iter([]))
    monkeypatch.setattr(_memory, "_baseline_bytes", lambda: int(0.4e9))
    with pytest.raises(MemoryError, match=r"over the 3.2 GB the process has free of memory_limit_gb=3.6\. Use"):
        _pca_chunk_size(20_000, 50, method="covariance", memory_limit_gb=3.6)
    assert _pca_chunk_size(20_000, 50, method="covariance", memory_limit_gb=4)[1] == "covariance"


def test_pca_scores_over_the_room_say_so(monkeypatch):
    """When the returned scores alone exceed what is free, the advice is
    about them, not about the method or the genes."""
    from crispyx._core import budget as _memory

    monkeypatch.setattr(_memory, "_cgroup_limits", lambda: iter([]))
    monkeypatch.setattr(_memory, "_baseline_bytes", lambda: int(0.4e9))
    with pytest.raises(MemoryError, match=r"PCA's scores \(5,000,000 cells x 50 components, 1.0 GB\) exceed the "
                                          r"0.8 GB .* without copy=True"):
        _pca_chunk_size(2_000, 50, n_obs_in_memory=5_000_000, method="incremental", memory_limit_gb=1.2)


def test_pca_method_and_chunk_take_the_limit_as_given(monkeypatch):
    """They identify the result, so crispyx's own footprint does not move
    them: the same file at the same limit gets the same PCA."""
    from crispyx._core import budget as _memory

    sizes = []
    for footprint in (0, int(0.4e9)):
        monkeypatch.setattr(_memory, "_baseline_bytes", lambda f=footprint: f)
        sizes.append(_pca_chunk_size(20_000, 50, n_obs_in_memory=0, memory_limit_gb=1))
    assert sizes[0] == sizes[1]
    # Under a cgroup the size is the same while the data the job holds fits
    # in the limit's spare room (covariance at 4,096 cells: 4.6 GB of the
    # 6 GB usable of 12 GB).
    monkeypatch.setattr(_memory, "_baseline_bytes", lambda: 0)
    def held(working_set):
        monkeypatch.setattr(_memory, "_cgroup_limits", lambda: iter([(16e9, working_set)]))
    for working_set in (0.4e9, 4e9):
        held(working_set)
        assert _pca_chunk_size(20_000, 50, memory_limit_gb=12) == (4096, "covariance")
    # Holding more, the choice is made again with the same headroom: 2 GB
    # past the spare room leaves 4 GB, so covariance's chunk is lowered (the
    # same PCA) ...
    held(6e9)
    chunk, method = _pca_chunk_size(20_000, 50, memory_limit_gb=12)
    assert method == "covariance" and 256 <= chunk < 4096
    assert _pca_peak_bytes(method, 20_000, 50, chunk) <= 4e9
    # ... and IncrementalPCA's with a warning, as its result changes.
    with pytest.warns(UserWarning, match=r"method='incremental' in chunks of \d+ cells rather than "
                                         r"method='incremental' in chunks of 4096 .* IncrementalPCA's result"):
        chunk, method = _pca_chunk_size(20_000, 50, method="incremental", memory_limit_gb=12)
    assert chunk < 4096
    # 1.6 GB left: auto turns to IncrementalPCA, as the 3.4 GB covariance
    # PCA no longer fits; a forced covariance still runs, within the 7.6 GB free.
    held(8.4e9)
    with pytest.warns(UserWarning, match=r"method='incremental' .* rather than method='covariance'"):
        assert _pca_chunk_size(20_000, 50, memory_limit_gb=12)[1] == "incremental"
    assert _pca_chunk_size(20_000, 50, method="covariance", memory_limit_gb=12) == (256, "covariance")
    # 1 GB free: refused only when even the smallest chunk does not fit.
    held(15e9)
    with pytest.warns(UserWarning):
        assert _pca_chunk_size(20_000, 50, memory_limit_gb=12) == (256, "incremental")
    with pytest.raises(MemoryError, match=r"method='covariance' on 20000 genes needs 3.\d GB even in chunks of "
                                          r"256 cells \(a 3.2 GB gene x gene matrix\), over the 1.0 GB the process "
                                          r"has free of memory_limit_gb=12. .* or free memory the job holds"):
        _pca_chunk_size(20_000, 50, method="covariance", memory_limit_gb=12)


# ---------------------------------------------------------------------------
# A second graph and embedding beside the first; Harmony
# ---------------------------------------------------------------------------

def _two_batches(tmp_path, n_obs: int = 150):
    """A file whose stored components differ between two batches by a shift
    on the first one."""
    import pandas as pd

    rng = np.random.default_rng(0)
    batch = np.repeat(["a", "b"], n_obs // 2)
    pcs = rng.normal(size=(n_obs, 8)).astype(np.float32)
    pcs[batch == "b", 0] += 10
    adata = ad.AnnData(sparse.csr_matrix((n_obs, 5), dtype=np.float32),
                       obs=pd.DataFrame({"batch": batch}, index=[f"c{i}" for i in range(n_obs)]),
                       obsm={"X_pca": pcs})
    path = tmp_path / "batches.h5ad"
    adata.write_h5ad(path)
    return path, pcs, batch


def test_a_second_graph_embedding_and_clusters_beside_the_first(tmp_path):
    """key_added (Scanpy's names) keeps the first graph, embedding and
    clusters in the file; umap and leiden read the graph a key names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path, pcs, batch = _two_batches(tmp_path)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", show_progress=False)
    cx.tl.umap(path)
    cx.tl.leiden(path)
    first = ad.read_h5ad(path)
    unshifted = pcs.copy()
    unshifted[batch == "b", 0] -= 10
    write_obsm_to_h5ad(path, "X_alt", unshifted)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", use_rep="X_alt", key_added="alt", show_progress=False)
    cx.tl.umap(path, neighbors_key="alt", key_added="X_umap_alt")
    cx.tl.leiden(path, neighbors_key="alt", key_added="leiden_alt")
    stored = ad.read_h5ad(path)
    assert stored.uns["alt"]["connectivities_key"] == "alt_connectivities"
    assert stored.uns["alt"]["distances_key"] == "alt_distances" and stored.uns["alt"]["params"]["use_rep"] == "X_alt"
    for key in ("distances", "connectivities"):
        assert (stored.obsp[key] != first.obsp[key]).nnz == 0
    np.testing.assert_array_equal(stored.obsm["X_umap"], first.obsm["X_umap"])
    assert (stored.obs["leiden"] == first.obs["leiden"]).all()
    # The second graph is the one an in-memory run builds on that representation.
    memory = ad.AnnData(sparse.csr_matrix((len(pcs), 5)), obsm={"X_alt": unshifted})
    neighbors(memory, n_neighbors=10, method="sklearn", use_rep="X_alt", key_added="alt", show_progress=False)
    assert "neighbors" not in memory.uns and (memory.obsp["alt_distances"] != stored.obsp["alt_distances"]).nnz == 0
    umap(memory, neighbors_key="alt", key_added="X_umap_alt")
    assert "X_umap" not in memory.obsm and memory.obsm["X_umap_alt"].shape == (len(pcs), 2)
    assert stored.obsm["X_umap_alt"].shape == (len(pcs), 2) and np.isfinite(stored.obsm["X_umap_alt"]).all()
    assert "X_umap_alt" in stored.uns and "leiden_alt" in stored.obs
    # The shift splits the first graph's clusters by batch, not the second's.
    purity = lambda key: stored.obs.groupby(key, observed=True)["batch"].agg(lambda b: b.value_counts(normalize=True).iloc[0]).min()
    assert purity("leiden") == 1.0 and purity("leiden_alt") < 0.9
    cx.pl.umap(path, basis="X_umap_alt", color="batch", show=False)
    plt.close("all")
    with pytest.raises(ValueError, match="X_umap_none not found"):
        cx.pl.umap(path, basis="X_umap_none", show=False)
    # The embedding's key is not the graph's: its parameters would replace the graph's record.
    with pytest.raises(ValueError, match="'alt' is the key of a neighbour graph"):
        cx.tl.umap(path, neighbors_key="alt", key_added="alt")
    copied = neighbors(cx.read_h5ad_ondisk(path), n_neighbors=5, method="sklearn", use_rep="X_alt", key_added="five",
                       copy=True, show_progress=False)
    assert "five" in copied.uns and "five" not in ad.read_h5ad(path).uns
    # Nor the key of another graph in the file.
    with pytest.raises(ValueError, match="'neighbors' is the key of a neighbour graph"):
        cx.tl.umap(path, neighbors_key="alt", key_added="neighbors")
    with pytest.raises(ValueError, match="key_added='X_alt' is the representation the graph was built on"):
        cx.tl.umap(path, neighbors_key="alt", key_added="X_alt")
    with pytest.raises(ValueError, match="key_added='alt' is the key of a neighbour graph: the clusters'"):
        cx.tl.leiden(path, neighbors_key="alt", key_added="alt")
    # A failed plot does not keep the file open: the next write goes through.
    with pytest.raises(ValueError, match="X_umap_none not found") as failed:
        cx.pl.umap(path, basis="X_umap_none", show=False)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", use_rep="X_alt", key_added="alt", show_progress=False)
    del failed
    # The graph's representation gone from the file: a random start, not Scanpy's lookup failing.
    with h5py.File(path, "a") as f:
        del f["obsm"]["X_alt"]
    cx.tl.umap(path, neighbors_key="alt", key_added="X_umap_random")
    assert ad.read_h5ad(path).obsm["X_umap_random"].shape == (len(pcs), 2)
    in_memory = umap(cx.read_h5ad_ondisk(path), neighbors_key="alt", key_added="X_umap_random2", copy=True)
    assert in_memory.obsm["X_umap_random2"].shape == (len(pcs), 2)
    assert in_memory.uns["alt"]["params"]["use_rep"] == "X_alt"  # the graph's record is as it was
    # A graph asked for more components than there are records those it used, so umap finds them.
    cx.pp.neighbors(path, n_neighbors=10, n_pcs=20, method="sklearn", key_added="wide", show_progress=False)
    assert ad.read_h5ad(path).uns["wide"]["params"]["n_pcs"] == pcs.shape[1]
    cx.tl.umap(path, neighbors_key="wide", key_added="X_umap_wide")


def test_harmony_integrate_matches_harmonypy(tmp_path):
    harmonypy = pytest.importorskip("harmonypy")
    path, pcs, batch = _two_batches(tmp_path)
    cx.pp.harmony_integrate(path, "batch", verbose=False)
    stored = ad.read_h5ad(path)
    expected = np.asarray(harmonypy.run_harmony(pcs.astype(np.float64), stored.obs[["batch"]], ["batch"],
                                                verbose=False).Z_corr)
    expected = expected if expected.shape == pcs.shape else expected.T
    corrected = stored.obsm["X_pca_harmony"]
    assert corrected.dtype == np.float32
    np.testing.assert_allclose(corrected, expected, atol=1e-5)
    np.testing.assert_array_equal(stored.obsm["X_pca"], pcs)
    gap = lambda x: abs(x[batch == "b", 0].mean() - x[batch == "a", 0].mean())
    assert gap(corrected) < gap(pcs)
    # Another key, from a crispyx AnnData, with harmonypy's own arguments.
    obs = cx.load_obs(path)
    cx.write_obs(path, obs.assign(lane=np.tile(["x", "y", "z"], len(obs) // 3)))
    cx.pp.harmony_integrate(cx.read_h5ad_ondisk(path), ("batch", "lane"), adjusted_basis="X_h2", max_iter_harmony=2,
                            sigma=0.2, verbose=False)
    assert ad.read_h5ad(path).obsm["X_h2"].shape == pcs.shape
    # Another crispyx AnnData on the file is closed for the write, not left to fail it after the run.
    other = cx.read_h5ad_ondisk(path)
    assert len(other.obs) == len(pcs)
    cx.pp.harmony_integrate(str(path), "batch", adjusted_basis="X_h3", max_iter_harmony=1, verbose=False)
    assert ad.read_h5ad(path).obsm["X_h3"].shape == pcs.shape
    with pytest.raises(KeyError, match="obs has no column 'sample'"):
        cx.pp.harmony_integrate(path, "sample", verbose=False)
    with pytest.raises(KeyError, match="obsm has no 'X_none'; run cx.pp.pca first"):
        cx.pp.harmony_integrate(path, "batch", basis="X_none", verbose=False)
    obs = cx.load_obs(path)
    obs["batch"] = obs["batch"].astype(object).where(np.arange(len(obs)) > 3)
    cx.write_obs(path, obs)
    with pytest.raises(ValueError, match="has missing values"):
        cx.pp.harmony_integrate(path, "batch", verbose=False)


def test_harmony_without_harmonypy_says_how_to_install(tmp_path, monkeypatch):
    import sys

    path, _, _ = _two_batches(tmp_path)
    monkeypatch.setitem(sys.modules, "harmonypy", None)
    with pytest.raises(ImportError, match=r"pip install 'crispyx\[harmony\]'"):
        cx.pp.harmony_integrate(path, "batch")


def _starts(monkeypatch) -> list:
    """The representations :func:`crispyx.preprocessing.embedding._spectral_start` is given."""
    from crispyx.preprocessing import embedding as dimred

    seen, start = [], dimred._spectral_start
    monkeypatch.setattr(dimred, "_spectral_start", lambda graph, rep, *args: seen.append(rep) or start(graph, rep, *args))
    return seen


def test_spectral_start_is_umap_learns(branches):
    """On a connected graph, the eigenvectors umap-learn's spectral start
    takes, to solver tolerance, whatever their sign."""
    from scipy.linalg import subspace_angles
    from umap.spectral import spectral_layout
    from umap.umap_ import noisy_scale_coords

    from crispyx.preprocessing.embedding import _spectral_start

    pcs = branches.obsm["X_pca"].astype(np.float64)
    graph = branches.obsp["connectivities"].tocoo(copy=True)
    graph.data[graph.data < graph.data.max() / 200] = 0
    graph.eliminate_zeros()
    theirs, ours = np.random.RandomState(0), np.random.RandomState(0)
    expected = noisy_scale_coords(spectral_layout(pcs, graph, 2, theirs), theirs, max_coord=10, noise=0.0001)
    start = _spectral_start(branches.obsp["connectivities"].copy(), pcs, 2, 200, ours, {})
    assert np.degrees(subspace_angles(expected, start)).max() < 0.1
    np.testing.assert_array_equal(ours.random_sample(5), theirs.random_sample(5))  # the layout's stream


def test_umap_takes_the_graph_as_scanpy_would(tmp_path, monkeypatch):
    """A graph in pieces is embedded as Scanpy embeds it, in memory and on a
    file; the spectral start of any graph is on the representation Scanpy
    takes; one whose obsm representation is gone starts at random, adding
    nothing to the object but the embedding."""
    import scanpy as sc

    rng = np.random.default_rng(0)
    pieces = ad.AnnData(sparse.csr_matrix((100, 5)), obsm={
        "X_pca": (rng.normal(size=(100, 8)) + np.repeat([[0.0], [100.0]], 50, axis=0)).astype(np.float32)})
    neighbors(pieces, n_neighbors=10, method="sklearn", show_progress=False)
    expected = pieces.copy()
    sc.tl.umap(expected, random_state=0)
    pieces.write_h5ad(tmp_path / "pieces.h5ad")
    umap(pieces, n_jobs=1)
    np.testing.assert_array_equal(pieces.obsm["X_umap"], expected.obsm["X_umap"])
    cx.tl.umap(tmp_path / "pieces.h5ad", n_jobs=1)
    stored = ad.read_h5ad(tmp_path / "pieces.h5ad")
    np.testing.assert_array_equal(stored.obsm["X_umap"], expected.obsm["X_umap"])
    # Scanpy 1.13 also records its defaults, which an absent key means to every Scanpy
    defaults = {"compatibility_layout": True, "random_state": 0}
    assert {**defaults, **stored.uns["umap"]["params"]} == {**defaults, **expected.uns["umap"]["params"]}
    seen = _starts(monkeypatch)
    on_x = ad.AnnData(rng.normal(size=(100, 30)).astype(np.float32))
    sc.pp.neighbors(on_x, n_neighbors=10)  # 30 genes: Scanpy takes X, and records no representation
    umap(on_x, n_jobs=1)
    wide = ad.AnnData(rng.normal(size=(100, 80)).astype(np.float32))
    sc.pp.neighbors(wide, n_neighbors=10, n_pcs=0)  # Scanpy's older way of asking for X, on more than 50 genes
    umap(wide, n_jobs=1)
    assert len(seen) == 2 and np.array_equal(seen[0], on_x.X) and np.array_equal(seen[1], wide.X)
    gone = ad.AnnData(rng.normal(size=(100, 80)).astype(np.float32),
                      obsm={"X_alt": rng.normal(size=(100, 6)).astype(np.float32)})
    neighbors(gone, n_neighbors=10, method="sklearn", use_rep="X_alt", show_progress=False)
    del gone.obsm["X_alt"]
    umap(gone)
    assert len(seen) == 2  # a random start
    assert list(gone.obsm) == ["X_umap"] and "pca" not in gone.uns  # no PCA of X on the way
    assert gone.uns["neighbors"]["params"]["use_rep"] == "X_alt"


def test_umap_refuses_a_representation_narrower_than_its_graph():
    """PCA rerun with fewer components after the graph: the spectral start
    would not be on the graph's representation, so umap raises, as Scanpy."""
    adata = _embedded(n_obs=200)
    neighbors(adata, n_neighbors=10, method="sklearn", show_progress=False)
    adata.obsm["X_pca"] = adata.obsm["X_pca"][:, :3]
    with pytest.raises(ValueError, match="rerun cx.pp.neighbors"):
        umap(adata)


def test_graph_and_embedding_are_written_with_the_file_open_in_another_object(tmp_path):
    """Another crispyx AnnData on the file is closed for the write, and the
    file is checked before the search or the embedding, not after it."""
    path, pcs, _ = _two_batches(tmp_path)
    other = cx.read_h5ad_ondisk(path)
    assert other.n_obs == len(pcs)
    cx.pp.neighbors(str(path), n_neighbors=10, method="sklearn", show_progress=False)
    assert other.n_obs == len(pcs)  # reopened
    cx.tl.umap(str(path))
    stored = ad.read_h5ad(path)
    assert "connectivities" in stored.obsp and stored.obsm["X_umap"].shape == (len(pcs), 2)
    with h5py.File(path, "r"):  # a handle that is not crispyx's stays the caller's to close
        with pytest.raises(OSError, match="open elsewhere.*copy=True"):
            cx.pp.neighbors(str(path), n_neighbors=10, method="sklearn", show_progress=False)
        with pytest.raises(OSError, match="open elsewhere.*copy=True"):
            cx.tl.umap(str(path))


def test_keys_already_in_uns(tmp_path):
    """A graph may be computed again under its key, but does not replace
    another kind of entry; an embedding's key may name any entry but a graph."""
    path, pcs, _ = _two_batches(tmp_path)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", key_added="alt", show_progress=False)
    cx.pp.neighbors(path, n_neighbors=5, method="sklearn", key_added="alt", show_progress=False)
    assert ad.read_h5ad(path).uns["alt"]["params"]["n_neighbors"] == 5
    cx.tl.umap(path, neighbors_key="alt", key_added="X_umap_alt")
    with pytest.raises(ValueError, match="key_added='X_umap_alt' is taken in uns by something that is not a neighbour"):
        cx.pp.neighbors(path, n_neighbors=5, method="sklearn", key_added="X_umap_alt", show_progress=False)
    # "neighbors" is the default key: plain obsp names, which the default umap and leiden read.
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", key_added="neighbors", show_progress=False)
    stored = ad.read_h5ad(path)
    assert stored.uns["neighbors"]["connectivities_key"] == "connectivities" and "neighbors_distances" not in stored.obsp
    cx.tl.leiden(path)
    # A graph under the embedding's default key: the default umap would replace its record.
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", key_added="umap", show_progress=False)
    with pytest.raises(ValueError, match="'umap' is the key of a neighbour graph"):
        cx.tl.umap(path, neighbors_key="umap")
    with pytest.raises(ValueError, match="'umap' is the key of a neighbour graph"):
        cx.tl.umap(path)
    cx.tl.umap(path, neighbors_key="umap", key_added="X_umap_own")
    memory = ad.AnnData(sparse.csr_matrix((len(pcs), 5)), obsm={"X_pca": pcs}, uns={"note": "hello"})
    neighbors(memory, n_neighbors=10, method="sklearn", show_progress=False)
    umap(memory, key_added="note")  # a string entry is not a graph: no error from looking inside it
    assert memory.obsm["note"].shape == (len(pcs), 2)
    with pytest.raises(ValueError, match="key_added='note' is taken in uns"):
        neighbors(memory, n_neighbors=10, method="sklearn", key_added="note", show_progress=False)


def test_a_sparse_representation(tmp_path):
    """A graph on a sparse obsm entry (copy-number profiles, say), its
    embedding from the file, and Harmony on it."""
    pytest.importorskip("harmonypy")
    path, pcs, batch = _two_batches(tmp_path)
    adata = ad.read_h5ad(path)
    adata.obsm["X_sparse"] = sparse.csr_matrix(np.where(np.abs(pcs) > 0.5, pcs, 0))
    adata.write_h5ad(path)
    cx.pp.neighbors(path, n_neighbors=10, method="sklearn", use_rep="X_sparse", key_added="sparse", show_progress=False)
    cx.tl.umap(path, neighbors_key="sparse", key_added="X_umap_sparse")
    cx.pp.harmony_integrate(path, "batch", basis="X_sparse", adjusted_basis="X_sparse_harmony", max_iter_harmony=1,
                            verbose=False)
    stored = ad.read_h5ad(path)
    assert stored.obsm["X_umap_sparse"].shape == (len(pcs), 2) and stored.obsm["X_sparse_harmony"].shape == pcs.shape
    dense = ad.AnnData(sparse.csr_matrix((len(pcs), 5)), obsm={"X_sparse": adata.obsm["X_sparse"].toarray()})
    neighbors(dense, n_neighbors=10, method="sklearn", use_rep="X_sparse", show_progress=False)
    np.testing.assert_allclose(dense.obsp["distances"].toarray(), stored.obsp["sparse_distances"].toarray(), atol=1e-4)


def test_uns_is_written_with_anndata_encoding(tmp_path):
    """Every group carries anndata's encoding, so reading it back does not
    warn that the file was written in an old format."""
    import warnings

    path = _write(tmp_path / "uns.h5ad", _counts())
    write_uns_dict_to_h5ad(path, "k", {"a": 1, "t": (1, 2), "nested": {"b": np.arange(3), "s": "x"}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stored = ad.read_h5ad(path).uns["k"]
    assert not [w for w in caught if "encoding metadata" in str(w.message)]
    assert stored["a"] == 1 and stored["nested"]["s"] == "x"
    np.testing.assert_array_equal(stored["t"], [1, 2])
    np.testing.assert_array_equal(stored["nested"]["b"], np.arange(3))
