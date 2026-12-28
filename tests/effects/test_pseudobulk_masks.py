"""pb.aggregate with cell_mask / gene_mask (the result of the subset file,
without writing it) and counts_per_cell (the result of downsample_counts,
without the thinned copy)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.io.subset as cxm_io_subset


def _screen(tmp_path, n=400, n_genes=30, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.negative_binomial(2, 0.05, (n, n_genes)).astype(np.float32)
    counts[rng.random((n, n_genes)) < 0.5] = 0
    obs = pd.DataFrame(
        {"donor": rng.choice(["d1", "d2", "d3"], n), "day": rng.choice(["0", "7"], n)},
        index=[f"c{i}" for i in range(n)],
    )
    path = tmp_path / "s.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])).write(path)
    return path, obs


@pytest.fixture(scope="module")
def screen(tmp_path_factory):
    """:func:`_screen`, written once and read-only: each test writes its outputs to its own tmp_path."""
    path, obs = _screen(tmp_path_factory.mktemp("screen"))
    path.chmod(0o444)
    return path, obs


@pytest.fixture(scope="module")
def thinned(screen, tmp_path_factory):
    """The screen thinned to 300 counts per cell by pp.downsample_counts."""
    path = tmp_path_factory.mktemp("thinned") / "thin.h5ad"
    cx.pp.downsample_counts(screen[0], path, counts_per_cell=300, random_state=5, verbose=False)
    return path


def _x(result):
    x = result.backed.X[:]
    out = (x.toarray() if sp.issparse(x) else np.asarray(x)), result.backed.obs.copy(), list(result.backed.var_names)
    result.close()
    return out


AGG = dict(groupby=["donor", "day"], min_cells=5, verbose=False)


@pytest.mark.parametrize("method", ["sum", "mean_log1p"])
def test_masks_give_the_result_of_the_subset_file(screen, tmp_path, method):
    path, obs = screen
    cells = np.random.default_rng(1).random(len(obs)) < 0.6
    genes = np.arange(30) % 4 != 0
    sub = tmp_path / "sub.h5ad"
    cxm_io_subset.write_filtered_subset(path, cell_mask=cells, gene_mask=genes, output_path=sub)
    want = _x(cx.pb.aggregate(sub, method=method, output_path=tmp_path / "want.h5ad", **AGG))
    got = _x(cx.pb.aggregate(path, method=method, cell_mask=cells, gene_mask=genes,
                             output_path=tmp_path / "got.h5ad", **AGG))
    np.testing.assert_allclose(got[0], want[0])
    pd.testing.assert_frame_equal(got[1], want[1])
    assert got[2] == want[2]
    names = _x(cx.pb.aggregate(path, method=method, cell_mask=list(obs.index[cells]),
                               gene_mask=[f"g{j}" for j in np.flatnonzero(genes)],
                               output_path=tmp_path / "names.h5ad", **AGG))
    np.testing.assert_array_equal(names[0], got[0])


@pytest.mark.parametrize("limit_bytes", [1000, 200])
def test_the_disk_estimate_sizes_the_profiles_of_the_masks(screen, tmp_path, monkeypatch, limit_bytes):
    """``estimate_disk_usage`` sizes ``pb.aggregate``'s profiles from the
    cells in ``cell_mask`` and the genes in ``gene_mask``, as the run does:
    whether they are summed in a scratch file ("tempdir"), and the file of
    them ("output"). Unmasked, 6 profiles (3 donors x 2 days) of 30 genes
    would not fit in half of either budget; the 3 of day 0 over 5 genes fit
    in half of 1,000 bytes but not of 200."""
    import crispyx.effects.pseudobulk as pb_mod
    from crispyx._core.budget import estimate_bytes

    path, obs = screen
    spilled = []
    original = pb_mod._accumulators

    def recording(count, n_rows, n_genes, *, on_disk, **rest):
        if on_disk:
            spilled.append(count * estimate_bytes(max(n_rows, 1), n_genes))
        return original(count, n_rows, n_genes, on_disk=on_disk, **rest)

    monkeypatch.setattr(pb_mod, "_accumulators", recording)
    kwargs = dict(groupby=["donor", "day"], min_cells=1, cell_mask=(obs["day"] == "0").to_numpy(),
                  gene_mask=[f"g{j}" for j in range(5)], memory_limit_gb=limit_bytes / 1e9)
    estimate = cx.estimate_disk_usage("aggregate_pseudobulk", path, **kwargs)
    result = cx.pb.aggregate(path, method="sum", output_path=tmp_path / "pb.h5ad", verbose=False, **kwargs)
    assert result.shape == (3, 5)
    run = {"output": estimate_bytes(*result.shape, overhead=1.10), **({"tempdir": sum(spilled)} if spilled else {})}
    result.close()
    assert {key: e.required_bytes for key, e in estimate.items()} == run
    assert bool(spilled) == (limit_bytes == 200)


def test_a_different_mask_is_not_the_reused_result(screen, tmp_path):
    path, obs = screen
    cells = np.arange(len(obs)) % 2 == 0
    out = tmp_path / "o.h5ad"
    first = _x(cx.pb.aggregate(path, method="sum", cell_mask=cells, output_path=out, **AGG))[0]
    second = _x(cx.pb.aggregate(path, method="sum", cell_mask=~cells, output_path=out, **AGG))[0]
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("method", ["sum", "mean_log1p"])
@pytest.mark.parametrize("bootstrap_size", [None, 30])
def test_thinning_equals_downsample_counts_then_aggregate(screen, thinned, tmp_path, method, bootstrap_size):
    path = screen[0]
    args = dict(method=method, bootstrap_size=bootstrap_size, random_state=5, **AGG)
    want = _x(cx.pb.aggregate(thinned, output_path=tmp_path / "want.h5ad", **args))[0]
    for chunk_size in (37, 1000):  # eleven chunks, the last one short; one chunk
        got = _x(cx.pb.aggregate(path, counts_per_cell=300, chunk_size=chunk_size,
                                 output_path=tmp_path / f"got{chunk_size}.h5ad", **args))[0]
        np.testing.assert_allclose(got, want)
    plain = _x(cx.pb.aggregate(path, output_path=tmp_path / "plain.h5ad", **args))[0]
    assert not np.allclose(plain, want)


def test_masked_thinning_equals_the_subset_file_route(screen, tmp_path):
    """With masks, thinning draws as downsample_counts does on the file
    write_filtered_subset writes, whose rows are numbered afresh."""
    path, obs = screen
    cells = np.arange(len(obs)) % 3 > 0
    genes = np.arange(30) % 5 > 0
    sub, thinned = tmp_path / "sub.h5ad", tmp_path / "thin.h5ad"
    cxm_io_subset.write_filtered_subset(path, cell_mask=cells, gene_mask=genes, output_path=sub)
    cx.pp.downsample_counts(sub, thinned, counts_per_cell=200, random_state=5, verbose=False)
    args = dict(method="sum", random_state=5, **AGG)
    want = _x(cx.pb.aggregate(thinned, output_path=tmp_path / "want.h5ad", **args))[0]
    got = _x(cx.pb.aggregate(path, cell_mask=cells, gene_mask=genes, counts_per_cell=200, chunk_size=37,
                             output_path=tmp_path / "got.h5ad", **args))[0]
    np.testing.assert_array_equal(got, want)


def test_thinning_is_recorded_and_refused_on_continuous_values(screen, tmp_path):
    path = screen[0]
    result = cx.pb.aggregate(path, method="sum", counts_per_cell=100, output_path=tmp_path / "t.h5ad", **AGG)
    assert result.backed.uns["crispyx_pseudobulk"]["counts_per_cell"] == 100
    result.close()
    adata = ad.read_h5ad(path)
    adata.layers["log"] = np.log1p(adata.X.toarray())
    adata.write(tmp_path / "log.h5ad")
    with pytest.raises(ValueError, match="counts_per_cell thins raw counts"):
        cx.pb.aggregate(tmp_path / "log.h5ad", method="mean_log1p", layer="log", counts_per_cell=100,
                        output_path=tmp_path / "l.h5ad", **AGG)
    with pytest.raises(ValueError, match="at least 1"):
        cx.pb.aggregate(path, method="sum", counts_per_cell=0, output_path=tmp_path / "z.h5ad", **AGG)
