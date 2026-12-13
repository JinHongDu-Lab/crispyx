"""Tests for the public on-demand query crispyx.estimate_disk_usage()."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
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

    def test_batch_column_adds_tempdir_entry(self, tmp_path):
        path = _make_normalised_h5ad(tmp_path, with_batch=True)
        result = estimate_disk_usage(
            "compute_normalized_effects", path,
            perturbation_column="perturbation", batch_column="batch",
        )
        assert {"tempdir", "output"} <= result.keys()

    def test_no_batch_column_still_counts_the_accumulators(self, tmp_path):
        """Without batches the data is one batch, streamed the same way."""
        path = _make_normalised_h5ad(tmp_path)
        result = estimate_disk_usage(
            "compute_normalized_effects", path, perturbation_column="perturbation",
        )
        assert {"tempdir", "output"} <= result.keys()

    def test_normalized_effects_accepts_label_and_batch_series(self, tmp_path):
        """Series labels and batches give the estimate their obs columns give."""
        path = _make_normalised_h5ad(tmp_path, with_batch=True)
        obs = ad.read_h5ad(path).obs
        by_column = estimate_disk_usage(
            "compute_normalized_effects", path, perturbation_column="perturbation", batch_column="batch",
        )
        by_series = estimate_disk_usage(
            "compute_normalized_effects", path,
            perturbation_column=obs["perturbation"].rename("target"), batch_column=obs["batch"].rename("lane"),
        )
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

    def test_wilcoxon_stratified_reports_output_and_csc_scratch_copy(self, tmp_path):
        """A CSR source that will be converted also needs scratch space beside
        the output for the temporary CSC copy."""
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
        assert {"tempdir", "output"} <= result.keys()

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

    def test_estimate_matches_scale_of_real_run(self, tmp_path):
        """The estimate should be the right order of magnitude, not just nonzero."""
        path = _make_normalised_h5ad(tmp_path, n_cells=200, n_genes=500, n_perts=5)
        result = estimate_disk_usage(
            "t_test", path, perturbation_column="perturbation", control_label="control",
        )
        # Partial arrays + final h5ad: 5 groups x 500 genes x (7 x 8-byte + 6 x 4-byte).
        assert result["output"].required_bytes == pytest.approx(5 * 500 * (7 * 8 + 6 * 4))


def test_scratch_follows_output_dir_like_the_real_call(tmp_path):
    path = _make_normalised_h5ad(tmp_path)
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    result = estimate_disk_usage(
        "wilcoxon_test", path, perturbation_column="perturbation", control_label="control",
        output_dir=out_dir, data_name="run1", format_mismatch_policy="convert",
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
