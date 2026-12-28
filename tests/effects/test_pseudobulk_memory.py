"""Tests for pseudo-bulk chunk-size auto-selection and ``memory_limit_gb``."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.effects import pseudobulk as pb_mod
from crispyx.effects.pseudobulk import compute_normalized_effects


def _write(tmp_path, n_cells=40, n_genes=6, name="data.h5ad"):
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(n_cells, n_genes)).astype(float)
    perturbation = (["ctrl"] * (n_cells // 2)) + (["A"] * (n_cells - n_cells // 2))
    obs = pd.DataFrame(
        {"perturbation": perturbation},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene_symbols": [f"G{i}" for i in range(n_genes)]},
        index=[f"g{i}" for i in range(n_genes)],
    )
    adata = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    path = tmp_path / name
    adata.write(path)
    return path


def test_namespace_chunk_size_defaults_none(tmp_path):
    """``cx.pb.normalized_effects`` auto-sizes by default and matches an
    explicit chunk size bit-for-bit."""
    path = _write(tmp_path)
    auto = cx.pb.normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", output_path=tmp_path / "auto.h5ad",
    ).to_memory()
    explicit = cx.pb.normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", chunk_size=3,
        output_path=tmp_path / "explicit.h5ad",
    ).to_memory()
    np.testing.assert_allclose(auto.X, explicit.X, rtol=1e-12, atol=1e-14)


def test_chunks_are_sized_from_what_the_accumulators_leave_of_the_budget(tmp_path, monkeypatch):
    """``pb.normalized_effects`` sizes its chunks from the budget
    ``memory_limit_gb`` resolves to, less the accumulators when they stay in
    memory (when they fit in half of it, and beside the result in all of
    it), as ``pb.aggregate`` does."""
    path = _write(tmp_path)
    seen = []
    orig = pb_mod.calculate_optimal_chunk_size

    def spy(n_obs, n_vars, available_memory_gb=None, **kw):
        seen.append(available_memory_gb)
        return orig(n_obs, n_vars, available_memory_gb=available_memory_gb, **kw)

    monkeypatch.setattr(pb_mod, "calculate_optimal_chunk_size", spy)
    # The process held half of any limit once crispyx was imported.
    monkeypatch.setattr(pb_mod, "_resolve_memory_limit_bytes", lambda limit_gb, name=None: limit_gb * 1e9 / 2)
    accumulators = 2 * 6 * 8  # the sums and sums of squares of the one pair (A in the one batch), 6 genes
    # 2 GB, which holds them; 700 bytes, which holds the result (4 matrices of 1 x 6: 192 bytes) and finalising
    # A's pair (10 temporaries of 6 genes: 480 bytes) but not them beside it
    for limit_gb in (4.0, 1.4e-6):
        compute_normalized_effects(
            path, perturbation_column="perturbation", control_label="ctrl",
            method="mean_log1p",
            gene_name_column="gene_symbols", memory_limit_gb=limit_gb,
            output_path=tmp_path / f"out_{limit_gb}.h5ad", verbose=False,
        )
    assert seen == pytest.approx([(2e9 - accumulators) / 1e9, 700 / 1e9])


def test_normalized_effects_counts_its_result_in_the_memory_budget(tmp_path, monkeypatch):
    """The result is built in memory beside the accumulators held there:
    without batches, with ``"mean_log1p"``, four perturbations x genes
    float64 matrices (the effect, the profile and two standard errors),
    twice the accumulators, then finalised a block of perturbations at a
    time, ten temporaries of a pair's genes each. A budget the result and
    one perturbation's block exceed raises ``MemoryError`` before the matrix
    is read, and so does the call's disk estimate; accumulators that fit in
    half the budget but not beside them go to disk."""
    # A against ctrl, 6 genes: a result of 4 x 48 bytes, a block of 10 x 48, accumulators of 2 x 48
    path = _write(tmp_path)
    placements = []
    original = pb_mod._accumulators

    def recording(*args, on_disk, **kwargs):
        placements.append(on_disk)
        return original(*args, on_disk=on_disk, **kwargs)

    def run(limit_bytes):
        return compute_normalized_effects(
            path, perturbation_column="perturbation", control_label="ctrl", gene_name_column="gene_symbols",
            memory_limit_gb=limit_bytes / 1e9, output_path=tmp_path / f"out_{limit_bytes}.h5ad", verbose=False,
        ).to_memory()

    monkeypatch.setattr(pb_mod, "_accumulators", recording)
    refused = (r"result's matrices of 1 perturbations x 6 genes need 192 B, and finalising them one perturbation "
               r"at a time 480 B more; the budget is 671 B")
    with monkeypatch.context() as unread:
        unread.setattr(pb_mod, "iter_matrix_chunks", lambda *args, **kwargs: pytest.fail("read the matrix"))
        with pytest.raises(MemoryError, match=refused):
            run(671)
    with pytest.raises(MemoryError, match=refused):
        cx.estimate_disk_usage("compute_normalized_effects", path, perturbation_column="perturbation",
                               control_label="ctrl", memory_limit_gb=671e-9)
    beside = run(672)  # the accumulators fit in half of it, but not beside the result and the block
    held = run(768)  # in half of it, and beside them in all of it
    assert placements == [True, False]
    np.testing.assert_allclose(beside.X, held.X, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "perturbations, limit_bytes, advice",
    [
        # one perturbation's result (240 B) and block (9,600 B) do not fit in 9,000 B, whatever the others
        (["A"], 9000, r"most batches \(20\), finalised in one block, does not fit even alone: pass a coarser"),
        (["A", "B", "C"], 9000, r"most batches \(20\), finalised in one block, does not fit even alone"),
        # nor beside 50 perturbations' results (12,000 B), which outweigh one block
        ([f"P{i}" for i in range(50)], 9000, r"most batches \(20\), finalised in one block, does not fit even alone"),
        # they fit in 10,000 B alone, but not beside the others' results
        (["A", "B", "C"], 10000, r"Pass fewer perturbations"),
    ],
)
def test_normalized_effects_advice_names_what_would_fit(tmp_path, perturbations, limit_bytes, advice):
    """Each perturbation is in 20 batches, so is finalised as one block of 20
    pairs, 9,600 B of temporaries over 6 genes, beside a result of 240 B a
    perturbation. When even one perturbation does not fit, the advice is
    coarser batches; when one would, fewer perturbations."""
    rng = np.random.default_rng(0)
    labels = np.repeat(["ctrl", *perturbations], 40)
    obs = pd.DataFrame({"perturbation": labels, "batch": [f"b{i % 20}" for i in range(labels.size)]},
                       index=[f"cell_{i}" for i in range(labels.size)])
    path = tmp_path / "batches.h5ad"
    ad.AnnData(sp.csr_matrix(rng.poisson(2.0, (labels.size, 6)).astype(float)), obs=obs,
               var=pd.DataFrame(index=[f"g{i}" for i in range(6)])).write(path)
    kwargs = dict(perturbation_column="perturbation", control_label="ctrl", batch_column="batch",
                  memory_limit_gb=limit_bytes / 1e9)
    with pytest.raises(MemoryError, match=advice):
        compute_normalized_effects(path, output_path=tmp_path / "effects.h5ad", verbose=False, **kwargs)
    with pytest.raises(MemoryError, match=advice):
        cx.estimate_disk_usage("compute_normalized_effects", path, **kwargs)


@pytest.mark.parametrize(
    "limit_bytes, held, blocks",
    [
        # the accumulators (384 bytes) in memory: 960 bytes left beside them and the result, two pairs' temporaries
        (2112, True, [2, 2]),
        # on disk (1,632 bytes do not fit): 732 bytes left beside the result, one pair's
        (1500, False, [1, 1, 1, 1]),
    ],
)
def test_normalized_effects_finalises_blocks_the_budget_holds(tmp_path, monkeypatch, limit_bytes, held, blocks):
    """The result is finalised a block of perturbations at a time, as many
    pairs as the budget holds beside the result and the accumulators held
    in memory, ten temporaries of a pair's genes each with
    ``"mean_log1p"``. The blocks were 256 MB, whatever the budget."""
    rng = np.random.default_rng(0)
    labels = np.repeat(["ctrl", "A", "B", "C", "D"], 6)
    obs = pd.DataFrame({"perturbation": labels}, index=[f"cell_{i}" for i in range(labels.size)])
    path = tmp_path / "four.h5ad"
    ad.AnnData(sp.csr_matrix(rng.poisson(2.0, (labels.size, 6)).astype(float)), obs=obs,
               var=pd.DataFrame(index=[f"g{i}" for i in range(6)])).write(path)
    result, per_pair = 4 * 4 * 48, 10 * 48  # 4 matrices of 4 perturbations x 6 genes; a pair's temporaries
    accumulators = 2 * 4 * 48  # the sums and squares of 4 pairs
    placements, seen = [], []
    original_accumulators, original_add = pb_mod._accumulators, pb_mod._add_by_sorted_group

    def recording(*args, on_disk, **kwargs):
        placements.append(on_disk)
        return original_accumulators(*args, on_disk=on_disk, **kwargs)

    def adding(out, groups, values):
        # A block's sums go into one new (perturbations, genes) array: its first call gives the block's pairs.
        if out.ndim == 2 and (not seen or out is not seen[-1][0]):
            seen.append((out, values.shape[0]))
        return original_add(out, groups, values)

    monkeypatch.setattr(pb_mod, "_accumulators", recording)
    monkeypatch.setattr(pb_mod, "_add_by_sorted_group", adding)
    reference = compute_normalized_effects(path, perturbation_column="perturbation", control_label="ctrl",
                                           output_path=tmp_path / "reference.h5ad", verbose=False).to_memory()
    seen.clear()
    limited = compute_normalized_effects(path, perturbation_column="perturbation", control_label="ctrl",
                                         memory_limit_gb=limit_bytes / 1e9, output_path=tmp_path / "limited.h5ad",
                                         verbose=False).to_memory()
    assert placements == [False, not held]
    assert [pairs for _, pairs in seen] == blocks
    assert result + (accumulators if held else 0) + per_pair * max(blocks) <= limit_bytes
    np.testing.assert_allclose(limited.X, reference.X, rtol=1e-12, atol=1e-14)
    for layer in ("perturbation_profile", "standard_error", "standard_error_robust"):
        np.testing.assert_allclose(limited.layers[layer], reference.layers[layer], rtol=1e-12, equal_nan=True)


def test_normalized_effects_finalises_without_the_last_chunk(tmp_path, monkeypatch):
    """The blocks take all the budget leaves beside the result: the pass's
    last chunk, a dense float64 copy of 2,000 cells here (4.8 MB), must not
    stay alive into the finalisation."""
    import tracemalloc

    rng = np.random.default_rng(1)
    labels = np.repeat(["ctrl", "A", "B", "C"], 1000)
    path = tmp_path / "wide.h5ad"
    ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (labels.size, 300)).astype(np.float32)),
               obs=pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(labels.size)]),
               var=pd.DataFrame(index=[f"g{i}" for i in range(300)])).write(path)
    live, original_add = [], pb_mod._add_by_sorted_group

    def adding(out, groups, values):
        if not live:  # the finalisation's first sum
            live.append(tracemalloc.get_traced_memory()[0] - start)
        return original_add(out, groups, values)

    monkeypatch.setattr(pb_mod, "_add_by_sorted_group", adding)
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        compute_normalized_effects(path, perturbation_column="perturbation", control_label="ctrl",
                                   chunk_size=2000, output_path=tmp_path / "effects.h5ad", verbose=False)
    finally:
        tracemalloc.stop()
    assert live and live[0] < 2e6


def test_memory_limit_result_invariance(tmp_path):
    """Results are identical regardless of ``memory_limit_gb`` (only the chunk
    size, not the numbers, changes)."""
    path = _write(tmp_path)
    small = compute_normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", memory_limit_gb=0.001,
        output_path=tmp_path / "small.h5ad",
    ).to_memory()
    big = compute_normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", memory_limit_gb=256.0,
        output_path=tmp_path / "big.h5ad",
    ).to_memory()
    np.testing.assert_allclose(small.X, big.X, rtol=1e-12, atol=1e-14)


def test_memory_limit_with_batch_correction(tmp_path):
    """``memory_limit_gb`` works together with batch correction and does not
    change the computed effect."""
    rng = np.random.default_rng(1)
    n_cells, n_genes = 60, 5
    counts = rng.poisson(2.0, size=(n_cells, n_genes)).astype(float)
    perturbation = np.where(np.arange(n_cells) % 2 == 0, "ctrl", "A")
    batch = np.where(np.arange(n_cells) < n_cells // 2, "b1", "b2")
    obs = pd.DataFrame(
        {"perturbation": perturbation, "batch": batch},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene_symbols": [f"G{i}" for i in range(n_genes)]},
        index=[f"g{i}" for i in range(n_genes)],
    )
    path = tmp_path / "b.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write(path)

    ref = compute_normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", batch_column="batch", chunk_size=64,
        output_path=tmp_path / "ref.h5ad",
    ).to_memory()
    limited = compute_normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", batch_column="batch", memory_limit_gb=0.001,
        output_path=tmp_path / "lim.h5ad",
    ).to_memory()
    np.testing.assert_allclose(ref.X, limited.X, rtol=1e-10, atol=1e-12)


def test_aggregate_profiles_in_memory_or_on_disk_give_the_same_result(tmp_path, monkeypatch):
    """``pb.aggregate`` holds its profiles in memory when they fit in half the
    budget, else in a scratch file that is removed after the call; the two
    give the same profiles."""
    import tempfile

    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    placements = []
    original = pb_mod._accumulators

    def recording(*args, on_disk, **kwargs):
        placements.append(on_disk)
        return original(*args, on_disk=on_disk, **kwargs)

    monkeypatch.setattr(pb_mod, "_accumulators", recording)
    path = _write(tmp_path)
    common = dict(groupby="perturbation", method="mean_log1p", gene_name_column="gene_symbols", chunk_size=7)
    in_memory = cx.aggregate_pseudobulk(path, output_path=tmp_path / "ram.h5ad", **common).to_memory()
    on_disk = cx.aggregate_pseudobulk(path, output_path=tmp_path / "disk.h5ad", memory_limit_gb=1e-9,
                                      **common).to_memory()
    assert placements == [False, True]
    np.testing.assert_array_equal(np.asarray(in_memory.X), np.asarray(on_disk.X))
    assert not list(scratch.iterdir())


def test_warns_when_disk_space_low_for_batch_corrected_accumulator(tmp_path, monkeypatch):
    """The batch-corrected accumulator, spilled to disk when it does not fit
    the memory budget, warns on a near-full disk but still completes."""
    import shutil
    import types

    from crispyx.effects.pseudobulk import compute_normalized_effects

    rng = np.random.default_rng(2)
    n_cells, n_genes = 40, 5
    counts = rng.poisson(2.0, size=(n_cells, n_genes)).astype(float)
    perturbation = np.where(np.arange(n_cells) % 2 == 0, "ctrl", "A")
    batch = np.where(np.arange(n_cells) < n_cells // 2, "b1", "b2")
    obs = pd.DataFrame(
        {"perturbation": perturbation, "batch": batch},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    path = tmp_path / "low_disk.h5ad"
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write(path)

    monkeypatch.setattr(
        shutil, "disk_usage",
        lambda p: types.SimpleNamespace(total=1000, used=999, free=1),
    )
    with pytest.warns(UserWarning, match="pb.normalized_effects accumulator"):
        result = compute_normalized_effects(
            path, perturbation_column="perturbation", control_label="ctrl",
            batch_column="batch", output_path=tmp_path / "out.h5ad",
            # the result (5 matrices of 1 x 5: 200 bytes) and finalising A's 2 pairs (10 temporaries of 5 genes
            # a pair: 800 bytes), not the accumulators beside them
            memory_limit_gb=1000e-9,
            chunk_size=8,
        ).to_memory()
    assert result.shape[0] == 1


def test_pseudobulk_outputs_are_written_in_blocks(tmp_path, monkeypatch):
    """The profiles are copied into the output a block of rows at a time,
    and effects a block of genes at a time into (rows, block) HDF5 chunks;
    the values do not depend on the block size."""
    import h5py

    from crispyx._core import checkpoint as _checkpoint

    rng = np.random.default_rng(1)
    n_cells, n_genes = 120, 9
    obs = pd.DataFrame({"perturbation": np.resize(["ctrl", "A", "B", "C"], n_cells),
                        "batch": np.repeat(["b0", "b1", "b2"], n_cells // 3)},
                       index=[f"cell_{i}" for i in range(n_cells)])
    path = tmp_path / "data.h5ad"
    ad.AnnData(sp.csr_matrix(rng.poisson(2.0, (n_cells, n_genes)).astype(float)), obs=obs,
               var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)

    def run(name):
        agg = cx.aggregate_pseudobulk(path, groupby=["perturbation", "batch"], method="mean_log1p",
                                      output_path=tmp_path / f"{name}_agg.h5ad", verbose=False).to_memory()
        eff = cx.compute_pseudobulk_effects(path, perturbation_column="perturbation", batch_column="batch",
                                            control_label="ctrl", aggregate_batches=True,
                                            output_path=tmp_path / f"{name}_eff.h5ad", verbose=False)
        eff.close()
        return agg, ad.read_h5ad(tmp_path / f"{name}_eff.h5ad")

    agg, eff = run("one_block")
    monkeypatch.setattr(_checkpoint, "_BLOCK_ELEMENTS", 2 * n_genes)  # 2 rows a block
    small_agg, small_eff = run("small_blocks")
    np.testing.assert_array_equal(agg.X, small_agg.X)
    layers = sorted(k for k in eff.layers if k is not None)  # anndata >= 0.13 lists X as None
    for a, b in [(eff.X, small_eff.X), *((eff.layers[k], small_eff.layers[k]) for k in layers)]:
        np.testing.assert_array_equal(a, b)
    assert layers == ["reference_profile", "target_profile"]
    with h5py.File(tmp_path / "one_block_eff.h5ad", "r") as f:
        assert f["X"].chunks[1] == n_genes  # one gene block: all 9 genes
