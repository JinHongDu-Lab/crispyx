"""Streamlined CRISPR screen analysis toolkit with Scanpy-style entry points."""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# OpenMP conflict guard — must precede any Numba import
# ---------------------------------------------------------------------------
# A process that loads another OpenMP runtime beside Numba's (PyTorch's, or
# Intel's with MKL) can crash Numba's "omp" layer (Segfault 11 on macOS,
# where anndata 0.11 imported PyTorch whenever it was installed);
# pynndescent, UMAP's neighbour search, also moves off that layer.
# "workqueue" uses no OpenMP, and crispyx's parallel kernels (the Wilcoxon
# test, nb_offset_test, UMAP) run as fast on it as on "omp" or "tbb". It
# aborts when two threads launch parallel kernels at once; crispyx's thread
# pools run NumPy, SciPy and serial kernels only. Set NUMBA_THREADING_LAYER
# to override.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

from ._core.budget import release_freed_memory

# ---------------------------------------------------------------------------
# Scanpy-style namespace singletons: cx.pp, cx.pb, cx.tl, cx.pl
# ---------------------------------------------------------------------------
from ._namespaces import (
    _PlottingNamespace,
    _PreprocessingNamespace,
    _PseudobulkNamespace,
    _ToolsNamespace,
    estimate_disk_usage,
)
from ._version import __version__
from .de.logistic import LogisticClassifier
from .de.nb_glm import nb_glm_test
from .de.nb_offset import nb_offset_test
from .de.overlap import OverlapResult, compute_overlap
from .de.result import RankGenesGroupsResult
from .de.shrink import ShrunkLFC, shrink_lfc, shrink_lfc_arrays
from .de.t_test import t_test
from .de.wilcoxon import wilcoxon_test

# ---------------------------------------------------------------------------
# Public API re-exports
# ---------------------------------------------------------------------------
from .effects.batch import BatchReducer, BatchStatistic, batch_process
from .effects.pseudobulk import (
    PseudobulkMethod,
    aggregate_pseudobulk,
    compute_normalized_effects,
    compute_pseudobulk_effects,
)
from .effects.residual import residual_effects
from .io.backed import AnnData, ensure_gene_symbol_column, read_backed, read_h5ad_ondisk, resolve_data_path
from .io.convert import compress_h5ad, convert_to_csc, convert_to_csr
from .io.h5 import load_obs, load_var, rename_obs_categories, write_obs, write_obs_columns, write_var, write_var_columns
from .io.readers import H5adWriter, read_10x_h5, read_10x_mtx, read_csv, read_mtx, read_text
from .io.subset import concat_h5ad, write_filtered_subset
from .plotting import (
    materialize_rank_genes_groups,
    plot_chromosome_heatmap,
    plot_control_guide_correlation,
    plot_dotplot,
    plot_ma,
    plot_overlap_heatmap,
    plot_pca,
    plot_pca_loadings,
    plot_pca_variance_ratio,
    plot_qc_perturbation_counts,
    plot_qc_summary,
    plot_top_genes_bar,
    plot_umap,
    plot_violin,
    plot_volcano,
    rank_genes_groups_df,
)
from .preprocessing.hvg import highly_variable_genes
from .preprocessing.metadata import (
    detect_gene_symbol_column,
    detect_perturbation_column,
    infer_columns,
    normalise_perturbation_labels,
    standardise_gene_names,
)
from .preprocessing.multiplets import scrub_multiplets
from .preprocessing.normalize import collapse_genes, downsample_counts, normalize_total_log1p, recover_counts
from .preprocessing.qc import (
    Issue,
    assign_guides,
    calculate_qc_metrics,
    check_perturbation_data,
    compare_controls,
    control_guide_correlation,
    filter_cells_by_gene_count,
    filter_genes_by_cell_count,
    filter_perturbations_by_cell_count,
    mad_outliers,
    quality_control_summary,
    raise_on_errors,
    scrublet,
)
from .preprocessing.sample import subsample
from .profiling import (
    MemoryProfiler,
    Profiler,
    TimingProfiler,
    plot_benchmark_comparison,
)
from .singlecell.classify import HierarchicalClassifier
from .singlecell.score import cell_cycle_genes

pp = _PreprocessingNamespace()
pb = _PseudobulkNamespace()
tl = _ToolsNamespace()
pl = _PlottingNamespace()

# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "__version__",
    # Namespace singletons
    "pp",
    "pb",
    "tl",
    "pl",
    # Quality control
    "calculate_qc_metrics",
    "mad_outliers",
    "scrublet",
    "scrub_multiplets",
    "filter_cells_by_gene_count",
    "filter_genes_by_cell_count",
    "filter_perturbations_by_cell_count",
    "quality_control_summary",
    "compare_controls",
    "control_guide_correlation",
    "assign_guides",
    "check_perturbation_data",
    "Issue",
    "raise_on_errors",
    "plot_control_guide_correlation",
    "highly_variable_genes",
    # Subsampling
    "subsample",
    "cell_cycle_genes",
    # Pseudo-bulk
    "PseudobulkMethod",
    "aggregate_pseudobulk",
    "compute_normalized_effects",
    "residual_effects",
    "compute_pseudobulk_effects",
    # Generic batch statistics
    "BatchReducer",
    "BatchStatistic",
    "batch_process",
    # Differential expression
    "RankGenesGroupsResult",
    "t_test",
    "wilcoxon_test",
    "nb_glm_test",
    "nb_offset_test",
    "shrink_lfc",
    "shrink_lfc_arrays",
    "ShrunkLFC",
    # Data utilities
    "AnnData",
    "ensure_gene_symbol_column",
    "read_h5ad_ondisk",
    "read_backed",
    "read_10x_h5",
    "H5adWriter",
    "read_10x_mtx",
    "read_csv",
    "read_mtx",
    "read_text",
    "resolve_data_path",
    "normalize_total_log1p",
    "downsample_counts",
    "recover_counts",
    "collapse_genes",
    "convert_to_csc",
    "convert_to_csr",
    "compress_h5ad",
    "concat_h5ad",
    "load_obs",
    "load_var",
    "write_obs",
    "write_obs_columns",
    "write_var",
    "write_var_columns",
    "rename_obs_categories",
    "write_filtered_subset",
    "standardise_gene_names",
    "normalise_perturbation_labels",
    "detect_perturbation_column",
    "detect_gene_symbol_column",
    "infer_columns",
    "OverlapResult",
    "compute_overlap",
    # Cell-type classifiers (cx.tl.celltypist trains and applies them)
    "LogisticClassifier",
    "HierarchicalClassifier",
    # Disk-usage estimation
    "estimate_disk_usage",
    # Memory
    "release_freed_memory",
    # Profiling
    "Profiler",
    "MemoryProfiler",
    "TimingProfiler",
    "plot_benchmark_comparison",
    # Plotting
    "materialize_rank_genes_groups",
    "rank_genes_groups_df",
    "plot_pca",
    "plot_pca_variance_ratio",
    "plot_pca_loadings",
    "plot_umap",
    "plot_dotplot",
    "plot_violin",
    "plot_chromosome_heatmap",
    "plot_volcano",
    "plot_ma",
    "plot_top_genes_bar",
    "plot_qc_perturbation_counts",
    "plot_qc_summary",
    "plot_overlap_heatmap",
]

# What an explicit memory_limit_gb leaves out: everything the process holds
# once crispyx is imported, recorded once (see
# _memory._resolve_memory_limit_bytes). Scanpy (and Matplotlib with it),
# which the plots, scrublet and the graph steps use, is imported here so that
# it is counted whether or not the caller imported it first.
import scanpy as _scanpy  # noqa: E402, F401

from ._core import budget as _memory  # noqa: E402

_memory._record_import_footprint()
