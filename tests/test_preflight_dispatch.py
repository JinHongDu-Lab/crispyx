"""Tests for the public on-demand query crispyx.estimate_disk_usage()."""

from __future__ import annotations

import importlib
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

import crispyx as cx
from crispyx._core.budget import DiskEstimate
from crispyx._namespaces import estimate_disk_usage


def _make_normalised_h5ad(
    tmp_path: Path, n_cells: int = 60, n_genes: int = 20, n_perts: int = 3,
    with_batch: bool = False,
) -> Path:
    rng = np.random.default_rng(0)
    counts = rng.poisson(2, size=(n_cells, n_genes)).astype(float)
    labels = (
        ["control"] * (n_cells // 2)
        + [f"pert_{i}" for i in range(n_perts) for _ in range(n_cells // (2 * n_perts))]
    )
    while len(labels) < n_cells:
        labels.append("control")
    labels = labels[:n_cells]
    obs_dict = {"perturbation": labels}
    if with_batch:
        obs_dict["batch"] = [f"b{i % 3}" for i in range(n_cells)]
    obs = pd.DataFrame(obs_dict, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_genes)])
    adata = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = sp.csr_matrix(adata.X)
    path = tmp_path / "test_norm.h5ad"
    adata.write(path)
    return path


def _make_csr_h5ad(tmp_path: Path, n_cells: int = 40, n_genes: int = 15) -> Path:
    rng = np.random.default_rng(1)
    counts = rng.poisson(3, size=(n_cells, n_genes)).astype(np.float32)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    adata = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    path = tmp_path / "csr_source.h5ad"
    adata.write(path)
    return path


class TestEstimateDiskUsage:
    def test_accepts_function_name_string(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path)
        result = estimate_disk_usage(
            "t_test", path, perturbation_column="perturbation", control_label="control",
        )
        # DE partial results live beside the output (resumable), not in $TMPDIR.
        assert "tempdir" not in result
        assert isinstance(result["output"], DiskEstimate)
        assert result["output"].required_bytes > 0

    def test_accepts_function_object(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path)
        by_name = estimate_disk_usage(
            "t_test", path, perturbation_column="perturbation", control_label="control",
        )
        by_ref = estimate_disk_usage(
            cx.t_test, path, perturbation_column="perturbation", control_label="control",
        )
        assert by_name.keys() == by_ref.keys()
        assert by_name["output"].required_bytes == by_ref["output"].required_bytes

    def test_normalized_effects_accepts_label_and_batch_series(self, tmp_path):
        """Series labels and batches give the estimate their obs columns give."""
        path = _make_normalised_h5ad(tmp_path, with_batch=True)
        obs = ad.read_h5ad(path).obs
        by_column = estimate_disk_usage(
            "compute_normalized_effects", path, perturbation_column="perturbation", batch_column="batch",
            memory_limit_gb=7.5e-6,  # the accumulators on disk, a "tempdir" entry to compare too
        )
        by_series = estimate_disk_usage(
            "compute_normalized_effects", path,
            perturbation_column=obs["perturbation"].rename("target"), batch_column=obs["batch"].rename("lane"),
            memory_limit_gb=7.5e-6,
        )
        assert by_column.keys() == {"tempdir", "output"}
        for key in ("tempdir", "output"):
            assert by_series[key].required_bytes == by_column[key].required_bytes

    def test_unregistered_function_raises_with_supported_list(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path)
        with pytest.raises(ValueError, match="No disk-usage estimator registered"):
            estimate_disk_usage("not_a_real_function", path)

    def test_conversion_functions_ignore_irrelevant_kwargs(self, tmp_path):
        path = _make_csr_h5ad(tmp_path)
        result = estimate_disk_usage(
            "convert_to_csc", path, chunk_size=4096, verbose=False,
        )
        from crispyx.io.stream import _matrix_shape_and_nbytes  # X's uncompressed data, linked or not
        assert result["output"].required_bytes == pytest.approx(2 * _matrix_shape_and_nbytes(path)[1])

    def test_wilcoxon_reports_the_output_location(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path)
        result = estimate_disk_usage(
            "wilcoxon_test", path, perturbation_column="perturbation", control_label="control",
        )
        assert result.keys() == {"output"}

    def test_wilcoxon_stratified_reports_output_and_csc_scratch_copy(self, tmp_path, monkeypatch):
        """A CSR source converted to a file -- its CSC copy too large for
        memory -- also needs scratch space beside the output for it."""
        monkeypatch.setattr(cx.io.convert, "other_layout_bytes", lambda *args, **kwargs: 1e15)
        path = _make_normalised_h5ad(tmp_path, with_batch=True)  # written as CSR
        result = estimate_disk_usage(
            "wilcoxon_test", path,
            perturbation_column="perturbation", control_label="control", batch_column="batch",
            format_mismatch_policy="convert",
        )
        assert result.keys() == {"output", "scratch"}
        from crispyx.io.stream import _matrix_shape_and_nbytes  # X's data, linked or not
        assert result["scratch"].required_bytes == pytest.approx(2 * _matrix_shape_and_nbytes(path)[1])

        without_conversion = estimate_disk_usage(
            "wilcoxon_test", path,
            perturbation_column="perturbation", control_label="control", batch_column="batch",
            format_mismatch_policy="warn",
        )
        assert without_conversion.keys() == {"output"}

    def test_auto_policy_estimate_tracks_the_decision_the_run_will_make(self, tmp_path):
        """Under "auto" the scratch entry appears only when the run would
        actually convert -- a fixture this small never justifies it."""
        path = _make_normalised_h5ad(tmp_path, with_batch=True)  # CSR
        result = estimate_disk_usage(
            "wilcoxon_test", path,
            perturbation_column="perturbation", control_label="control", batch_column="batch",
        )
        assert "scratch" not in result

    def test_scratch_is_assessed_at_output_location(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path)
        out_dir = tmp_path / "elsewhere"
        out_dir.mkdir()
        result = estimate_disk_usage(
            "batch_process", path, perturbation_column="perturbation", batch_column="batch",
            output_path=out_dir / "result.h5ad", format_mismatch_policy="convert",
        )
        assert {"output", "scratch"} <= result.keys()
        assert str(result["scratch"].path) == str(out_dir)

    def test_aggregate_pseudobulk(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path, with_batch=True)
        result = estimate_disk_usage(
            "aggregate_pseudobulk", path, groupby=["perturbation", "batch"],
        )
        assert result.keys() == {"output"}  # the profiles fit in half the memory budget, so stay in memory

    def test_reachable_via_tl_namespace_and_matches_top_level(self, tmp_path, monkeypatch):
        """cx.tl.estimate_disk_usage is the same function as cx.estimate_disk_usage."""
        from types import SimpleNamespace

        import psutil

        # Chunk sizes follow the available memory, which drifts between the
        # two calls; pin it so both estimate the same run.
        pinned = SimpleNamespace(available=8 * 1024**3, total=16 * 1024**3)
        monkeypatch.setattr(psutil, "virtual_memory", lambda: pinned)
        path = _make_normalised_h5ad(tmp_path)
        via_top_level = cx.estimate_disk_usage(
            "t_test", path, perturbation_column="perturbation", control_label="control",
        )
        via_tl = cx.tl.estimate_disk_usage(
            "t_test", path, perturbation_column="perturbation", control_label="control",
        )
        # Free space is read live and can move between the two calls.
        assert {k: (e.required_bytes, e.path) for k, e in via_top_level.items()} == {
            k: (e.required_bytes, e.path) for k, e in via_tl.items()
        }


def _make_screen_h5ad(tmp_path: Path, *, counts: bool) -> Path:
    """60 controls and three perturbations of 40 cells, two guides each,
    over 50 genes: Poisson counts, or their log-normalised values."""
    rng = np.random.default_rng(2)
    labels = ["control"] * 60 + [f"pert_{i}" for i in range(3) for _ in range(40)]
    guides = ["ntc"] * 60 + [f"pert_{i}_g{j % 2}" for i in range(3) for j in range(40)]
    obs = pd.DataFrame({"perturbation": labels, "guide": guides}, index=[f"c{i}" for i in range(len(labels))])
    adata = ad.AnnData(
        sp.csr_matrix(rng.poisson(2, size=(len(labels), 50)).astype(np.float32)),
        obs=obs, var=pd.DataFrame(index=[f"gene{j}" for j in range(50)]),
    )
    if not counts:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    path = tmp_path / ("counts.h5ad" if counts else "normalised.h5ad")
    adata.write(path)
    return path


def _matrix_storage(path: Path) -> int:
    """The storage HDF5 allocated for a DE result's matrices: every dataset
    of ``X``'s shape (``X``, the layers, and Scanpy's copy), chunks whole."""
    sizes = []
    with h5py.File(path, "r") as handle:
        shape = handle["X"].shape

        def add_matrix(key: str, item) -> None:
            if isinstance(item, h5py.Dataset) and item.shape == shape:
                sizes.append(item.id.get_storage_size())

        handle.visititems(add_matrix)
    return sum(sizes)


#: The module whose disk warning each DE estimate stands for.
_DE_MODULES = {"t_test": "t_test", "wilcoxon_test": "wilcoxon", "nb_glm_test": "nb_glm", "nb_offset_test": "nb_offset"}


def _run_warning_bytes(monkeypatch, name: str) -> list[float]:
    """The bytes each disk warning of the DE function ``name`` is given."""
    module = importlib.import_module(f"crispyx.de.{_DE_MODULES[name]}")
    warned, real = [], module.warn_if_disk_space_low

    def warn(required_bytes, *args, **kwargs):
        warned.append(required_bytes)
        return real(required_bytes, *args, **kwargs)

    monkeypatch.setattr(module, "warn_if_disk_space_low", warn)
    return warned


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("t_test", {}),
        ("t_test", {"control_label": "rest", "scanpy_format": True}),
        ("wilcoxon_test", {}),
        ("wilcoxon_test", {"control_label": "rest", "scanpy_format": True}),
        # gene chunks of 7 leave the last column of HDF5 chunks 6 of 7 genes empty, allocated all the same
        ("wilcoxon_test", {"chunk_size": 7}),
        ("wilcoxon_test", {"chunk_size": 7, "control_label": "rest", "scanpy_format": True}),
        ("nb_glm_test", {}),
        ("nb_glm_test", {"lfc_shrinkage_type": "apeglm", "scanpy_format": True}),
        ("nb_offset_test", {}),
        ("nb_offset_test", {"cluster": "guide", "scanpy_format": True}),
        # the controls and pert_0 and pert_1, on 30 of the 50 genes
        ("nb_offset_test", {"cell_mask": [f"c{i}" for i in range(140)], "gene_mask": [f"gene{j}" for j in range(30)]}),
    ],
)
def test_de_estimate_is_the_matrices_the_run_writes(tmp_path, monkeypatch, name, kwargs):
    """A DE estimate, and the run's own disk warning, count the storage HDF5
    allocates for the result's matrices once, as the run fills its result
    file in place (Wilcoxon's in column-block chunks, each allocated whole),
    and Scanpy's copy of them with ``scanpy_format``: all of a large
    result's file but its names and metadata."""
    path = _make_screen_h5ad(tmp_path, counts=name in ("nb_glm_test", "nb_offset_test"))
    kwargs = {"perturbation_column": "perturbation", "control_label": "control", **kwargs}
    estimate = estimate_disk_usage(name, path, **kwargs)["output"].required_bytes
    warned = _run_warning_bytes(monkeypatch, name)
    getattr(cx, name)(path, output_path=tmp_path / "result.h5ad", verbose=False, **kwargs)
    assert warned == [estimate] and estimate == _matrix_storage(tmp_path / "result.h5ad")


def test_wilcoxon_estimate_counts_partly_filled_chunks_whole(tmp_path, monkeypatch):
    """Groups that do not fill the last row of chunks are allocated whole as
    well: 3 groups and 50 genes in chunks of 2 x 7 take 4 x 56."""
    from crispyx._core import checkpoint

    monkeypatch.setattr(checkpoint, "_COLUMN_BLOCK_CHUNK_BYTES", 2 * 7 * 8)
    path = _make_screen_h5ad(tmp_path, counts=False)
    kwargs = {"perturbation_column": "perturbation", "control_label": "control", "chunk_size": 7}
    estimate = estimate_disk_usage("wilcoxon_test", path, **kwargs)["output"].required_bytes
    cx.wilcoxon_test(path, output_path=tmp_path / "result.h5ad", verbose=False, **kwargs)
    with h5py.File(tmp_path / "result.h5ad", "r") as handle:
        assert handle["X"].shape == (3, 50) and handle["X"].chunks == (2, 7)
    # X, z, pvalue, pvalue_adj, logfoldchanges, u and pts
    assert estimate == _matrix_storage(tmp_path / "result.h5ad") == 4 * 56 * (4 + 4 + 8 + 8 + 4 + 4 + 4)


def test_shrink_lfc_estimate_is_what_the_call_warns_with(tmp_path, monkeypatch):
    """Both count the copy of the result and the two float64 layers the call
    adds to it. The estimate counted every matrix as float64, though z-scores,
    pts and two dispersion layers are float32, and left out the two layers."""
    import crispyx.de.shrink as cxm_de_shrink

    path = _make_screen_h5ad(tmp_path, counts=True)
    result = cx.nb_glm_test(path, perturbation_column="perturbation", control_label="control",
                            output_path=tmp_path / "de.h5ad", verbose=False).result_path
    estimate = estimate_disk_usage("shrink_lfc", result)["output"].required_bytes
    warned, real = [], cxm_de_shrink.warn_if_disk_space_low
    monkeypatch.setattr(cxm_de_shrink, "warn_if_disk_space_low",
                        lambda required, *args, **kwargs: (warned.append(required), real(required, *args, **kwargs))[1])
    shrunk = cx.tl.shrink_lfc(result, output_path=tmp_path / "shrunk.h5ad", verbose=False).result_path
    assert warned == [estimate]
    with h5py.File(shrunk, "r") as handle:
        added = sum(handle[f"layers/{name}"].nbytes for name in ("logfoldchange_raw", "standard_error_raw"))
    assert estimate == result.stat().st_size + added


@pytest.mark.parametrize("spill", [False, True])
@pytest.mark.parametrize(
    "name, kwargs, spill_bytes",
    [
        # 12 profiles x 20 genes (1,920 bytes): not in half of 2,500 bytes
        ("aggregate_pseudobulk", {"groupby": ["perturbation", "batch"], "method": "mean_log1p", "min_cells": 1},
         2500),
        # the sums and squares of 9 pairs (2,880): in half of 7,500, not in it beside the result's 5 matrices
        # (2,400) and finalising a perturbation's 3 pairs (10 temporaries of 20 genes a pair: 4,800)
        ("compute_normalized_effects", {"perturbation_column": "perturbation", "batch_column": "batch"}, 7500),
        # the sums of 3 perturbations (480): in half of 2,200, not in it beside the result's 2 matrices (960)
        # and finalising one perturbation (7 temporaries: 1,120)
        ("compute_normalized_effects", {"perturbation_column": "perturbation", "method": "log_mean"}, 2200),
        # their sums and squares (960): in half of 4,000, not in it beside the result's 4 matrices (1,920)
        # and finalising one perturbation (10 temporaries: 1,600)
        ("compute_normalized_effects", {"perturbation_column": "perturbation"}, 4000),
    ],
)
def test_pseudobulk_tempdir_entry_is_what_the_run_spills(tmp_path, monkeypatch, name, kwargs, spill_bytes, spill):
    """The profiles of ``pb.aggregate`` and the accumulators of
    ``pb.normalized_effects`` are a "tempdir" entry, of their size, exactly
    when the run puts them in scratch files: when they do not fit in half
    the memory budget, or ``pb.normalized_effects``' in all of it beside
    its result and the finalisation's smallest block."""
    from crispyx._core.budget import estimate_bytes
    from crispyx.effects import pseudobulk as pb_mod

    spilled = []
    original = pb_mod._accumulators

    def recording(count, n_rows, n_genes, *, on_disk, **rest):
        if on_disk:
            spilled.append(count * estimate_bytes(max(n_rows, 1), n_genes))
        return original(count, n_rows, n_genes, on_disk=on_disk, **rest)

    monkeypatch.setattr(pb_mod, "_accumulators", recording)
    path = _make_normalised_h5ad(tmp_path, with_batch=True)
    memory_limit_gb = spill_bytes / 1e9 if spill else None
    estimate = estimate_disk_usage(name, path, memory_limit_gb=memory_limit_gb, **kwargs)
    getattr(cx, name)(path, output_path=tmp_path / "result.h5ad", memory_limit_gb=memory_limit_gb, verbose=False,
                      **kwargs).close()
    assert (estimate["tempdir"].required_bytes if "tempdir" in estimate else 0) == sum(spilled)
    assert len(spilled) == spill


@pytest.mark.parametrize("memory_limit_gb", [None, 1e-9])
@pytest.mark.parametrize("keep_profiles", [False, True])
@pytest.mark.parametrize("aggregate_batches", [False, True])
def test_pseudobulk_effects_from_cells_estimate_where_the_run_writes(
    tmp_path, monkeypatch, aggregate_batches, keep_profiles, memory_limit_gb,
):
    """From cells, ``pb.effects`` writes the effects beside the output
    ("output"), the profiles to ``bulk_output_path`` ("bulk_output", at its
    folder) or a scratch file, and its scratch files (that file; the
    profiles while they are summed, when they do not fit in half the memory
    budget; a CSC copy of the file of them) into one scratch folder placed
    with room for them all ("tempdir"): each entry is what the run writes or
    reserves, where it does. The temporary directory here has room for the
    file of profiles, or for the profiles summed, but not for both."""
    import tempfile
    from contextlib import contextmanager

    import crispyx.io.files as files
    from crispyx._core.budget import estimate_bytes
    from crispyx.effects import pseudobulk as pb_mod

    path = _make_normalised_h5ad(tmp_path, with_batch=True)  # the controls and 3 perturbations in 3 batches
    tmp, results, kept = tmp_path / "tmp", tmp_path / "results", tmp_path / "kept"
    for folder in (tmp, results, kept):
        folder.mkdir()
    bulk = estimate_bytes(12, 20, overhead=1.10)  # the file of 12 profiles of 20 genes, dense at most
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    monkeypatch.setattr(files, "_is_ram_backed", lambda folder: False)
    monkeypatch.setattr(files, "_free_bytes_at", lambda folder: 1.15 * bulk if Path(folder) == tmp else 1e12)
    reserved, inner = [], []
    original = pb_mod.scratch

    @contextmanager
    def recording(name, near, *, nbytes=None, **kwargs):
        with original(name, near, nbytes=nbytes, **kwargs) as folder:
            (inner if nbytes is None else reserved).append((folder, nbytes))
            yield folder

    monkeypatch.setattr(pb_mod, "scratch", recording)
    kwargs = dict(perturbation_column="perturbation", batch_column="batch", control_label="control", min_cells=1,
                  aggregate_batches=aggregate_batches, memory_limit_gb=memory_limit_gb,
                  bulk_output_path=kept / "bulk.h5ad" if keep_profiles else None, output_path=results / "effects.h5ad")
    estimate = estimate_disk_usage("compute_pseudobulk_effects", path, **kwargs)
    cx.pb.effects(path, verbose=False, **kwargs).close()

    with h5py.File(results / "effects.h5ad", "r") as handle:
        written = sum(handle[key].nbytes for key in ("X", "layers/target_profile", "layers/reference_profile"))
    run = {"output": (written, results)}
    if keep_profiles:
        with h5py.File(kept / "bulk.h5ad", "r") as handle:
            run["bulk_output"] = (estimate_bytes(*handle["X"].shape, overhead=1.10), kept)
    assert len(reserved) == (memory_limit_gb is not None or not keep_profiles)
    for folder, nbytes in reserved:
        run["tempdir"] = (nbytes, folder.parent)
        assert all(folder in held.parents for held, _ in inner)
    assert len(inner) == (memory_limit_gb is not None)  # the profiles summed in a file
    assert {key: (e.required_bytes, Path(e.path)) for key, e in estimate.items()} == run


def test_scratch_follows_output_path_like_the_real_call(tmp_path, monkeypatch):
    monkeypatch.setattr(cx.io.convert, "other_layout_bytes", lambda *args, **kwargs: 1e15)  # a copy on disk
    path = _make_normalised_h5ad(tmp_path)
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    result = estimate_disk_usage(
        "wilcoxon_test", path, perturbation_column="perturbation", control_label="control",
        output_path=out_dir / "run1.h5ad", format_mismatch_policy="convert",
    )
    assert str(result["scratch"].path) == str(out_dir)


def test_invalid_policy_raises_instead_of_dropping_scratch(tmp_path):
    path = _make_normalised_h5ad(tmp_path)
    with pytest.raises(ValueError, match="format_mismatch_policy"):
        estimate_disk_usage(
            "wilcoxon_test", path, perturbation_column="perturbation", control_label="control",
            format_mismatch_policy="convrt",
        )
    with pytest.raises(ValueError, match="format_mismatch_policy"):
        estimate_disk_usage(
            "batch_process", path, perturbation_column="perturbation", batch_column="batch",
            format_mismatch_policy="convrt",
        )


#: The function holding each disk-space warning, and the public functions whose
#: estimator (cx.estimate_disk_usage) covers it.
_COVERED_BY = {
    "t_test": ["t_test"],
    "nb_glm_test": ["nb_glm_test"],
    "nb_offset_test": ["nb_offset_test"],
    "wilcoxon_test": ["wilcoxon_test"],
    "shrink_lfc": ["shrink_lfc"],
    "batch_process": ["batch_process"],
    "compute_normalized_effects": ["compute_normalized_effects"],
    "_accumulators": ["aggregate_pseudobulk", "compute_normalized_effects"],
    "_aggregate_pseudobulk": ["aggregate_pseudobulk", "compute_pseudobulk_effects"],
    "_profiles_by_column": ["compute_pseudobulk_effects"],
    "compute_pseudobulk_effects._run_from_bulk": ["compute_pseudobulk_effects"],
    "residual_effects": ["residual_effects"],
    "_convert_file": ["convert_to_csc", "convert_to_csr"],
    "compress_h5ad": ["compress_h5ad"],
    "read_10x_h5": ["read_10x_h5"],
    "_stream_write_matrix_subset": [
        "write_filtered_subset", "subsample", "quality_control_summary", "qc_summary", "concat_h5ad",
    ],
    "sort_by_perturbation": ["sort_by_perturbation"],
    "recover_counts": ["recover_counts"],
    "collapse_genes": ["collapse_genes"],
    "downsample_counts": ["downsample_counts"],
    "_DiskChunkCache.__init__": ["quality_control_summary", "qc_summary"],
    "infercnv": ["infercnv"],
    "copykat": ["copykat"],
    "_counts_by_batch": ["scrub_multiplets"],
}
#: Disk-space warnings no estimator can cover, and why.
_UNCOVERED = {
    "accepts_in_memory.wrapper": "the copy of an in-memory AnnData, which estimate_disk_usage does not take",
    "_read_table": "read_csv and read_text: a text table's non-zeros are known only once it is read",
}


def _disk_warning_holders() -> set[str]:
    """Each function (``Class.method`` for a method, ``outer.inner`` for a
    nested function) holding a call to warn_if_disk_space_low."""
    import ast

    package = Path(__file__).resolve().parents[1] / "src" / "crispyx"
    holders = set()

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, [*scope, child.name])
                continue
            if isinstance(child, ast.Call):
                callee = child.func
                if getattr(callee, "id", getattr(callee, "attr", None)) == "warn_if_disk_space_low":
                    holders.add(".".join(scope[-2:]))
            visit(child, scope)

    for path in package.rglob("*.py"):
        visit(ast.parse(path.read_text()), [])
    return holders - {"warn_if_disk_space_low"}


def test_every_disk_warning_has_an_estimator():
    """A function that warns about disk space before writing has an
    estimator, so the size can be asked before the call; a new warning
    fails here until it is given one or a reason it cannot have one."""
    from crispyx._namespaces import _RESOLVERS

    assert _disk_warning_holders() == set(_COVERED_BY) | set(_UNCOVERED)
    missing = sorted({name for names in _COVERED_BY.values() for name in names} - set(_RESOLVERS))
    assert missing == []


@pytest.mark.parametrize("name", ["write_filtered_subset", "subsample", "downsample_counts", "recover_counts",
                                  "collapse_genes"])
def test_writers_of_part_of_the_input_are_bounded_by_it(tmp_path, name):
    from crispyx._core.budget import estimate_sparse_output_bytes

    path = _make_csr_h5ad(tmp_path)
    nnz = ad.read_h5ad(path).X.nnz
    assert estimate_disk_usage(name, path)["output"].required_bytes == estimate_sparse_output_bytes(nnz)


@pytest.mark.parametrize("name, kwargs", [
    ("subsample", {"frac": 0.99, "groupby": "perturbation"}),
    ("downsample_counts", {"counts_per_cell": 10**6}),
    ("recover_counts", {}),
    ("qc_summary", {"perturbation_column": "perturbation", "control_label": "ctrl", "min_genes": 0,
                    "min_cells_per_perturbation": 0, "min_cells_per_gene": 0}),
])
def test_estimates_count_the_layers_the_call_writes(tmp_path, name, kwargs):
    rng = np.random.default_rng(0)
    counts = sp.random(600, 400, density=0.3, format="csr", dtype=np.float32, random_state=0,
                       data_rvs=lambda n: rng.integers(1, 5, n))
    x = (counts * np.float32(0.37)).log1p() if name == "recover_counts" else counts
    obs = pd.DataFrame({"perturbation": ["ctrl", "P1"] * 300}, index=[f"c{i}" for i in range(600)])
    layers = {"a": counts, "b": counts.toarray()}
    path, out = tmp_path / "in.h5ad", tmp_path / "out.h5ad"
    ad.AnnData(x, obs=obs, layers=layers).write_h5ad(path)
    required = estimate_disk_usage(name, path, **kwargs)["output"].required_bytes
    getattr(cx.pp, name)(path, output_path=out, verbose=False, **kwargs)
    with h5py.File(out, "r") as f:
        stored = [f["X"], *f["layers"].values()]
        written = sum(m["data"].nbytes + m["indices"].nbytes if isinstance(m, h5py.Group) else m.nbytes for m in stored)
    assert len(stored) == 3 and written <= required


@pytest.mark.parametrize("name", ["write_filtered_subset", "subsample", "recover_counts", "collapse_genes",
                                  "qc_summary"])
def test_estimates_count_the_csr_copy_of_a_csc_input(tmp_path, monkeypatch, name):
    from crispyx.io import convert
    from crispyx.io.stream import _x_copy_bytes

    path = tmp_path / "csc.h5ad"
    ad.AnnData(sp.random(60, 40, density=0.3, format="csc", dtype=np.float32, random_state=0)).write_h5ad(path)
    for policy, copied in (("convert", True), ("warn", False)):
        monkeypatch.setattr(convert, "_resolved_policy", lambda *args, resolved=policy, **kwargs: resolved)
        estimate = estimate_disk_usage(name, path)
        assert ("scratch" in estimate) == copied
        assert not copied or estimate["scratch"].required_bytes == _x_copy_bytes(path)


def test_concat_takes_a_list_of_files_and_the_others_one(tmp_path):
    path = _make_csr_h5ad(tmp_path)
    with pytest.raises(TypeError, match="concat_h5ad reads a list of files"):
        estimate_disk_usage("concat_h5ad", path)
    with pytest.raises(ValueError, match="at least one input file"):
        estimate_disk_usage("concat_h5ad", [])
    with pytest.raises(TypeError, match="subsample reads one file"):
        estimate_disk_usage("subsample", [path])


def test_qc_summary_counts_its_chunk_cache_unless_it_keeps_none(tmp_path):
    path = _make_csr_h5ad(tmp_path)
    assert {"output", "tempdir"} == set(estimate_disk_usage("qc_summary", path))
    assert {"output"} == set(estimate_disk_usage("quality_control_summary", path, cache_mode="memory"))


def test_sort_and_compress_estimates_are_what_the_calls_warn_with(tmp_path):
    from crispyx.io.stream import h5ad_data_bytes

    path = _make_csr_h5ad(tmp_path)
    assert estimate_disk_usage("sort_by_perturbation", path)["output"].required_bytes == pytest.approx(
        1.1 * h5ad_data_bytes(path, uncompressed=True))
    assert estimate_disk_usage("compress_h5ad", path)["output"].required_bytes == path.stat().st_size


def test_the_sort_estimate_covers_the_copy_of_a_compressed_file(tmp_path):
    """The sorted copy is written uncompressed."""
    adata = ad.AnnData(np.random.default_rng(0).poisson(1.0, (600, 300)).astype(np.float32),
                       obs=pd.DataFrame({"perturbation": ["ctrl", "A"] * 300}, index=[f"c{i}" for i in range(600)]))
    path, out = tmp_path / "small.h5ad", tmp_path / "sorted.h5ad"
    adata.write_h5ad(path, compression="gzip")
    from crispyx.io.subset import sort_by_perturbation

    sort_by_perturbation(path, "perturbation", "ctrl", output_path=out, verbose=False)
    assert out.stat().st_size > 2 * path.stat().st_size
    assert estimate_disk_usage("sort_by_perturbation", path)["output"].required_bytes > 0.9 * out.stat().st_size


def test_the_compress_estimate_is_of_the_folder_dst_is_in(tmp_path):
    path = _make_csr_h5ad(tmp_path)
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    assert estimate_disk_usage("compress_h5ad", path, dst=folder / "out.h5ad")["output"].path == folder


def test_de_estimates_take_scanpys_names(tmp_path):
    path = _make_normalised_h5ad(tmp_path)
    for name in ("t_test", "wilcoxon_test", "nb_glm_test", "nb_offset_test"):
        by_alias = estimate_disk_usage(name, path, groupby="perturbation", reference="control")
        by_name = estimate_disk_usage(name, path, perturbation_column="perturbation", control_label="control")
        assert by_alias["output"].required_bytes == by_name["output"].required_bytes > 0

