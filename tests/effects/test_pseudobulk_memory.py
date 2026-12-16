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


def test_memory_limit_threaded_into_chunk_sizing(tmp_path, monkeypatch):
    """``memory_limit_gb`` is forwarded to ``calculate_optimal_chunk_size`` as
    ``available_memory_gb``."""
    path = _write(tmp_path)
    seen = {}
    orig = pb_mod.calculate_optimal_chunk_size

    def spy(n_obs, n_vars, available_memory_gb=None, **kw):
        seen["available_memory_gb"] = available_memory_gb
        return orig(n_obs, n_vars, available_memory_gb=available_memory_gb, **kw)

    monkeypatch.setattr(pb_mod, "calculate_optimal_chunk_size", spy)
    compute_normalized_effects(
        path, perturbation_column="perturbation", control_label="ctrl",
        method="mean_log1p",
        gene_name_column="gene_symbols", memory_limit_gb=4.0,
        output_path=tmp_path / "out.h5ad",
    )
    assert seen["available_memory_gb"] == 4.0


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
    original = pb_mod._accumulator

    def recording(*args, on_disk, **kwargs):
        placements.append(on_disk)
        return original(*args, on_disk=on_disk, **kwargs)

    monkeypatch.setattr(pb_mod, "_accumulator", recording)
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
            batch_column="batch", output_path=tmp_path / "out.h5ad", memory_limit_gb=1e-9,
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
