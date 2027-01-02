"""tl.nmf_programs / tl.meta_programs, and crispyx's sparse NMF."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.singlecell import programs
from crispyx.singlecell import programs as _nmf
from crispyx.singlecell.programs import _csr_times_dense, _csr_transpose_times_dense


def _planted(tmp_path, n_samples=12, cells=150, g=500, size=60, n_shared=3, seed=0, fmt="csr"):
    """Log-normalised counts of samples sharing ``n_shared`` programmes of
    ``size`` genes (g0-g59, g60-g119, ...), each with one of its own."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.6, 0.6, g)
    shared = [np.arange(i * size, (i + 1) * size) for i in range(n_shared)]
    blocks, labels = [], []
    for s in range(n_samples):
        own = rng.choice(np.arange(n_shared * size, g), size, replace=False)
        mu = np.tile(base, (cells, 1))
        for genes in shared + [own]:
            mu[:, genes] += rng.gamma(0.5, 2.0, (cells, 1)) * rng.uniform(0.5, 1.5, len(genes))
        blocks.append(rng.poisson(mu * rng.uniform(0.5, 1.5, (cells, 1))))
        labels += [f"s{s:02d}"] * cells
    X = np.vstack(blocks).astype(np.float64)
    X = np.log1p(X / X.sum(1, keepdims=True) * 1e4).astype(np.float32)
    stored = sp.csr_matrix(X) if fmt == "csr" else sp.csc_matrix(X)
    path = tmp_path / f"planted_{fmt}.h5ad"
    ad.AnnData(stored, obs=pd.DataFrame({"sample": labels}, index=[f"c{i}" for i in range(len(X))]),
               var=pd.DataFrame(index=[f"g{j}" for j in range(g)])).write_h5ad(path)
    return path, [{f"g{j}" for j in s} for s in shared]


def _centred(X, n_genes):
    X = sp.csr_matrix(X, dtype=np.float64)
    mean = X.mean(0).A1
    top = np.sort(np.argsort(-mean)[:n_genes])
    X = X[:, top].tocoo()
    X.data = np.maximum(X.data - mean[top][X.col], 0)
    X = sp.csr_matrix(X)
    X.eliminate_zeros()
    return X


def test_sparse_times_dense_kernel():
    rng = np.random.default_rng(0)
    X = sp.random(300, 200, density=0.1, format="csr", dtype=np.float32, random_state=1)
    B = rng.random((200, 7))
    out = np.empty((300, 7))
    arrays = (X.indptr.astype(np.int64), X.indices.astype(np.int32), X.data)
    _csr_times_dense(*arrays, B, out)
    np.testing.assert_allclose(out, X.astype(np.float64) @ B, rtol=1e-12)
    C = rng.random((300, 7))
    transposed = np.empty((200, 7))
    _csr_transpose_times_dense(*arrays, C, transposed)
    np.testing.assert_allclose(transposed, X.T.astype(np.float64) @ C, rtol=1e-12)


@pytest.mark.parametrize("k", [3, 6])
def test_nmf_reaches_scikit_learns_solution(tmp_path, k):
    from sklearn.decomposition import NMF

    path, _ = _planted(tmp_path, n_samples=1, cells=300)
    X = _centred(ad.read_h5ad(path).X, 300)
    W0, H0 = _nmf.nndsvda(_nmf.SparseOperand(X).matrix, k, 0)  # the start nmf takes, from its float32 X
    ours = _nmf.nmf(X, k)
    assert ours.converged
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = NMF(k, init="custom", solver="cd", tol=1e-8, max_iter=5000)
        reference.fit_transform(X, W=W0.copy(), H=H0.copy())
    assert ours.loss == pytest.approx(0.5 * reference.reconstruction_err_ ** 2, rel=1e-5)
    tops = [set(np.argsort(-h)[:50]) for h in reference.components_]
    assert min(max(len(set(np.argsort(-h)[:50]) & t) for t in tops) for h in ours.H) >= 48
    # NNDSVDa is deterministic for a seed: a second fit is identical.
    np.testing.assert_array_equal(_nmf.nmf(X, k).H, ours.H)


def test_programmes_and_meta_programmes_recover_the_shared_ones(tmp_path):
    path, shared = _planted(tmp_path, n_samples=8, cells=100)
    table = cx.tl.nmf_programs(path, "sample", ranks=(3, 4, 5), n_genes=300, n_jobs=1, verbose=False)
    assert list(table.columns) == ["batch", "rank", "program", "order", "gene", "score"]
    assert table["program"].nunique() == 8 * (3 + 4 + 5)
    assert (table.groupby("program").size() == 50).all()
    first = table[table["program"] == "s00.3.1"]
    assert (np.diff(first["score"].to_numpy()) <= 0).all() and first["order"].tolist() == list(range(1, 51))
    genes, members = cx.tl.meta_programs(table)
    assert list(genes.columns) == ["meta_program", "order", "gene"]
    found = {mp: set(g["gene"]) for mp, g in genes.groupby("meta_program")}
    for planted in shared:  # each shared programme is one meta-programme, with one programme per sample
        mp = max(found, key=lambda m: len(found[m] & planted))
        assert len(found[mp] & planted) == 50
        joined = members[members["meta_program"] == mp]
        assert len(joined) == 8 and joined["batch"].nunique() == 8


def test_csc_files_memory_groups_and_cell_masks_give_the_same_programmes(tmp_path, monkeypatch):
    path, _ = _planted(tmp_path, n_samples=3)
    kwargs = dict(ranks=(3,), n_genes=300, verbose=False)
    expected = cx.tl.nmf_programs(path, "sample", **kwargs)
    csc, _ = _planted(tmp_path, n_samples=3, fmt="csc")
    pd.testing.assert_frame_equal(cx.tl.nmf_programs(csc, "sample", n_jobs=1, **kwargs), expected)
    # Room for one sample at a time: three read passes, the same programmes. A sample's bound is
    # its stored values over its 300 genes of highest mean; it needs 8 bytes per value, 8 more as it is joined.
    adata = ad.read_h5ad(path)
    bounds = []
    for s in ("s00", "s01", "s02"):
        X = adata[adata.obs["sample"] == s].X
        top = np.argsort(-X.mean(0).A1, kind="stable")[:300]
        bounds.append(X[:, top].nnz)
    one_fit = 16 * (150 + 300) * (3 + 10)  # a fit's working memory, one thread
    room = (1.05 * 16 * max(bounds) + one_fit) * 8 / 7 + 8.0 * 3 * adata.n_vars  # beside the means and a chunk
    reads = []
    original = programs.iter_matrix_chunks
    monkeypatch.setattr(programs, "iter_matrix_chunks", lambda *a, **k: reads.append(1) or original(*a, **k))
    monkeypatch.setattr(programs, "_resolve_memory_limit_bytes", lambda *a: room)
    pd.testing.assert_frame_equal(cx.tl.nmf_programs(path, "sample", n_jobs=1, **kwargs), expected)
    assert len(reads) == 4  # the gene means, then one pass per sample
    monkeypatch.undo()
    # A cell mask of one sample's cells: that sample alone, as without a batch_key on it.
    sample = cx.load_obs(path)["sample"].to_numpy()
    alone = cx.tl.nmf_programs(path, None, cell_mask=sample == "s01", n_jobs=1, **kwargs)
    ours = expected[expected["batch"] == "s01"].reset_index(drop=True)
    np.testing.assert_array_equal(alone["gene"].to_numpy(), ours["gene"].to_numpy())
    np.testing.assert_allclose(alone["score"], ours["score"], rtol=1e-6)


def test_disk_estimate_is_the_csr_copy_a_csc_file_is_read_through(tmp_path, monkeypatch):
    """estimate_disk_usage("nmf_programs") gives the temporary CSR copy of a
    CSC file, beside the input ("scratch"), when format_mismatch_policy makes
    one, as the run does; nothing for a CSR file or a policy that streams."""
    from crispyx.io import convert
    from crispyx.io.stream import _x_copy_bytes

    csc, _ = _planted(tmp_path, n_samples=2, cells=60, fmt="csc")
    csr, _ = _planted(tmp_path, n_samples=2, cells=60)
    estimate = cx.estimate_disk_usage("nmf_programs", csc, format_mismatch_policy="convert")
    assert estimate.keys() == {"scratch"} and str(estimate["scratch"].path) == str(tmp_path)
    copies = []
    original = convert._convert_layout
    monkeypatch.setattr(convert, "_convert_layout", lambda source, dest, *a, **k: (
        copies.append(dest), original(source, dest, *a, **k))[1])
    cx.tl.nmf_programs(csc, "sample", ranks=(3,), n_genes=300, format_mismatch_policy="convert", verbose=False)
    assert [path.parent for path in copies] == [tmp_path]
    assert estimate["scratch"].required_bytes == _x_copy_bytes(csc)
    assert cx.estimate_disk_usage("nmf_programs", csc, format_mismatch_policy="warn") == {}
    assert cx.estimate_disk_usage("nmf_programs", csr, format_mismatch_policy="convert") == {}
    with pytest.raises(ValueError, match="format_mismatch_policy"):
        cx.estimate_disk_usage("nmf_programs", csc, format_mismatch_policy="convrt")


def test_nmf_programs_errors(tmp_path, monkeypatch):
    path, _ = _planted(tmp_path, n_samples=2, cells=20)
    with pytest.raises(ValueError, match=r"fewer cells than the largest rank \(30\) in s00 \(20\), s01 \(20\)"):
        cx.tl.nmf_programs(path, "sample", ranks=(30,), verbose=False)
    with pytest.raises(KeyError, match="obs has no column 'donor'"):
        cx.tl.nmf_programs(path, "donor", verbose=False)
    with pytest.raises(ValueError, match="n_top must be between 1 and n_genes"):
        cx.tl.nmf_programs(path, "sample", n_genes=40, verbose=False)
    with pytest.raises(ValueError, match="max_iter must be at least 1 and tol non-negative"):
        cx.tl.nmf_programs(path, "sample", max_iter=0, verbose=False)
    empty = tmp_path / "empty.h5ad"  # no stored value at all
    ad.AnnData(sp.csr_matrix((20, 100), dtype=np.float32), obs=pd.DataFrame({"sample": ["a"] * 20},
               index=[f"c{i}" for i in range(20)]), var=pd.DataFrame(index=[f"g{j}" for j in range(100)])).write_h5ad(empty)
    with pytest.raises(ValueError, match="fewer than 50 expressed genes"):
        cx.tl.nmf_programs(empty, "sample", verbose=False)
    with pytest.raises(ValueError, match=r"fewer than 12 expressed genes \(n_top, and the largest rank\) in s00, s01"):
        cx.tl.nmf_programs(path, "sample", ranks=(12,), n_genes=10, n_top=5, verbose=False)
    with pytest.raises(ValueError, match="NMF rank 9 must be between 1 and the smaller of X's 20 rows and 6 columns"):
        _nmf.nmf(sp.random(20, 6, density=0.5, format="csr", random_state=0), 9)
    monkeypatch.setattr(programs, "_resolve_memory_limit_bytes", lambda *a: 50_000)
    with pytest.raises(MemoryError, match="one fit of the largest sample at rank 9 needs .* raise memory_limit_gb"):
        cx.tl.nmf_programs(path, "sample", n_genes=300, verbose=False)
    # Room for a fit's working memory, not for a 150-cell sample's values.
    larger, _ = _planted(tmp_path, n_samples=2, cells=150, seed=3)
    monkeypatch.setattr(programs, "_resolve_memory_limit_bytes", lambda *a: 350_000)
    with pytest.raises(MemoryError, match=r"sample s00 \(150 cells, up to .* raise memory_limit_gb, or lower n_genes"):
        cx.tl.nmf_programs(larger, "sample", ranks=(3,), n_genes=300, n_jobs=1, verbose=False)
    monkeypatch.undo()
    adata = ad.read_h5ad(path)
    X = adata.X.toarray()
    X[adata.obs["sample"] == "s01"] -= 1  # scaled, not log-normalised
    adata.X = sp.csr_matrix(X)
    adata.write_h5ad(path)
    with pytest.raises(ValueError, match="negative values; pass log-normalised expression"):
        cx.tl.nmf_programs(path, "sample", n_genes=300, ranks=(3,), verbose=False)
    # Cells left out by cell_mask are not checked, though they share a chunk with the cells used.
    used = (adata.obs["sample"] == "s00").to_numpy()
    table = cx.tl.nmf_programs(path, "sample", cell_mask=used, n_genes=300, ranks=(3,), verbose=False)
    assert set(table["batch"]) == {"s00"}


def _table(programmes: dict[str, list[str]]) -> pd.DataFrame:
    """A programme table from ``{"<batch>.<rank>.<component>": genes}``, scores falling with order."""
    return pd.DataFrame([
        {"batch": p.split(".")[0], "program": p, "order": i + 1, "gene": g, "score": 100.0 - i}
        for p, genes in programmes.items() for i, g in enumerate(genes)
    ])


def _genes(start, n=50):
    return [f"g{j}" for j in range(start, start + n)]


def test_meta_programme_rules():
    progs = {}
    for s in range(7):  # seven samples share a programme (g0-g49) at two ranks, shifted a little per sample
        progs[f"s{s}.4.1"] = _genes(s)
        progs[f"s{s}.5.1"] = _genes(s + 2)              # 48 shared with rank 4: robust
        progs[f"s{s}.5.2"] = _genes(1000 + 100 * s)     # its own genes, at one rank only: not robust
    progs["s0.6.1"] = _genes(3)                          # robust too, but redundant with s0's first choice
    progs["x.4.1"] = _genes(500)                          # robust in its sample, shared with no other sample
    progs["x.5.1"] = _genes(505)
    genes, members = cx.tl.meta_programs(_table(progs))
    kept = set(members["program"])
    assert not any(p.endswith(".5.2") for p in kept) and not kept & {"x.4.1", "x.5.1"}
    assert members.groupby("batch").size().eq(1).all() and len(members) == 7  # one per sample
    assert set(members["meta_program"]) == {"MP1"} and genes["meta_program"].eq("MP1").all()
    # The genes: those of most programmes, g8-g49 in all seven or nearly, then ties broken by score.
    assert set(_genes(8, 42)) <= set(genes["gene"]) and len(genes) == 50
    # Six programmes share 10+ genes with each founder candidate: not more than min_group_size=6.
    # Without an order column: the founder's genes are taken by score, the result is the same.
    unordered, _ = cx.tl.meta_programs(_table(progs).drop(columns="order"))
    pd.testing.assert_frame_equal(unordered, genes)
    genes, members = cx.tl.meta_programs(_table(progs), min_group_size=6)
    assert genes.empty and members["meta_program"].isna().all()


def test_meta_programmes_check_their_input():
    with pytest.raises(KeyError, match=r"programs has no column \['score'\]"):
        cx.tl.meta_programs(pd.DataFrame({"batch": [], "program": [], "gene": []}))
    table = _table({"a.4.1": _genes(0), "b.4.1": _genes(0, 40)})
    with pytest.raises(ValueError, match=r"the same number of genes \(40-50 here\)"):
        cx.tl.meta_programs(table)
