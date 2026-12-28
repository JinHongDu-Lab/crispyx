"""tl.ingest: query cells placed on a reference's PCA and UMAP, labels carried over."""

from __future__ import annotations

import shutil

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx

N_GENES = 60


def _cells(n_per_cluster, seed, genes=None):
    """Log-normalised-like values of three clusters, each with its own genes up."""
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for k in range(3):
        mean = np.full(N_GENES, 0.3)
        mean[k * 15:(k + 1) * 15] = 2.5
        blocks.append(np.log1p(rng.poisson(np.expm1(mean), (n_per_cluster, N_GENES))))
        labels += [f"type{k}"] * n_per_cluster
    obs = pd.DataFrame({"cell_type": pd.Categorical(labels)},
                       index=[f"s{seed}_c{i}" for i in range(3 * n_per_cluster)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)])
    adata = ad.AnnData(sp.csr_matrix(np.vstack(blocks).astype(np.float32)), obs=obs, var=var)
    return adata if genes is None else adata[:, genes].copy()


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A reference with PCA, a neighbour graph and UMAP, built once and
    read-only: tl.ingest leaves it as it was, and a test that changes it
    works on a copy."""
    path = tmp_path_factory.mktemp("reference") / "reference.h5ad"
    _cells(150, seed=0).write(path)
    cx.pp.pca(path, n_comps=10, use_highly_variable=False, show_progress=False)
    cx.pp.neighbors(path, n_neighbors=15, show_progress=False)
    cx.tl.umap(path)
    path.chmod(0o444)
    return path


def _nearest_type(ref, points):
    """Each point's cluster by the nearest reference centroid in UMAP."""
    centroids = ref.obs.groupby("cell_type", observed=True).apply(
        lambda frame: ref.obsm["X_umap"][ref.obs_names.get_indexer(frame.index)].mean(axis=0)
    )
    distance = np.stack([np.linalg.norm(points - c, axis=1) for c in centroids])
    return centroids.index[distance.argmin(axis=0)]


def test_query_is_placed_and_labelled(reference, tmp_path):
    """Genes in another order with an extra one; written to the query file."""
    genes = [f"g{i}" for i in reversed(range(N_GENES))]
    query = _cells(30, seed=1, genes=genes)
    query = ad.concat([query, ad.AnnData(sp.csr_matrix((query.n_obs, 1)), obs=query.obs[[]],
                                         var=pd.DataFrame(index=["extra"]))], axis=1, merge="first")
    truth = _cells(30, seed=1).obs["cell_type"].to_numpy()
    path = tmp_path / "query.h5ad"
    query.write(path)
    cx.tl.ingest(path, reference, obs="cell_type", show_progress=False)

    ref, got = ad.read_h5ad(reference), ad.read_h5ad(path)
    x = got[:, ref.var_names].X.toarray().astype(np.float64)
    expected = (x - ref.var["pca_mean"].to_numpy()) @ ref.varm["PCs"]
    np.testing.assert_allclose(got.obsm["X_pca"], expected, rtol=1e-4, atol=1e-4)
    assert isinstance(got.obs["cell_type"].dtype, pd.CategoricalDtype)
    assert (got.obs["cell_type"].to_numpy() == truth).mean() >= 0.95
    assert (np.asarray(_nearest_type(ref, got.obsm["X_umap"])) == truth).mean() >= 0.95


def test_the_reference_itself_keeps_its_components(reference):
    """Ingesting the reference's own cells reproduces its X_pca; in memory, and
    the reference file is left as it was."""
    before = reference.read_bytes()
    query = ad.read_h5ad(reference)
    query.obsm.clear()
    cx.tl.ingest(query, reference, embedding_method="pca", show_progress=False)
    np.testing.assert_allclose(query.obsm["X_pca"], ad.read_h5ad(reference).obsm["X_pca"], rtol=1e-4, atol=1e-4)
    assert "X_umap" not in query.obsm
    assert reference.read_bytes() == before


def test_the_query_and_the_reference_are_named_data_and_reference(reference):
    """As every crispyx function names its input, and as ``cx.tl.ingest`` did."""
    query = _cells(5, seed=5)
    cx.tl.ingest(data=query, reference=reference, embedding_method="pca", show_progress=False)
    assert query.obsm["X_pca"].shape == (15, 10)


def test_a_missing_gene_or_an_old_pca_is_an_error(reference, tmp_path):
    query = _cells(5, seed=2, genes=[f"g{i}" for i in range(1, N_GENES)])
    with pytest.raises(ValueError, match=r"lacks 1 of the reference's 60 PCA genes \(\['g0'\]\)"):
        cx.tl.ingest(query, reference, show_progress=False)
    old = tmp_path / "old.h5ad"
    shutil.copyfile(reference, old)
    cx.write_var(old, cx.load_var(old).drop(columns="pca_mean"))
    with pytest.raises(ValueError, match="run cx.pp.pca"):
        cx.tl.ingest(_cells(5, seed=2), old, show_progress=False)


def test_a_gene_subset_of_the_reference_keeps_the_means_aligned(reference, tmp_path):
    """Genes dropped after PCA (those with no loading, and some others): the
    means follow the loadings, so the query is projected as on the full file."""
    ref = ad.read_h5ad(reference)
    keep = np.ones(ref.n_vars, dtype=bool)
    keep[::7] = False
    subset = tmp_path / "subset.h5ad"
    cx.write_filtered_subset(reference, cell_mask=np.ones(ref.n_obs, dtype=bool), gene_mask=keep,
                             output_path=subset)
    query = _cells(10, seed=3)
    cx.tl.ingest(query, subset, embedding_method="pca", show_progress=False)
    small = ad.read_h5ad(subset)
    x = query[:, small.var_names].X.toarray().astype(np.float64)
    expected = (x - small.var["pca_mean"].to_numpy()) @ small.varm["PCs"]
    np.testing.assert_allclose(query.obsm["X_pca"], expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(small.var["pca_mean"].to_numpy(), ref.var["pca_mean"].to_numpy()[keep])


def test_pca_alone_needs_no_graph(tmp_path):
    path = tmp_path / "pca_only.h5ad"
    _cells(30, seed=0).write(path)
    cx.pp.pca(path, n_comps=5, use_highly_variable=False, show_progress=False)
    query = _cells(5, seed=4)
    cx.tl.ingest(query, path, embedding_method="pca", show_progress=False)
    assert query.obsm["X_pca"].shape == (15, 5)
    with pytest.raises(ValueError, match="no neighbour graph"):
        cx.tl.ingest(_cells(5, seed=4), path, show_progress=False)
