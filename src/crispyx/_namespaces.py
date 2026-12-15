"""Scanpy-style namespace classes (pp, pb, tl, pl) for crispyx."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

import anndata as ad
import numpy as np
import pandas as pd

from ._core.budget import DiskEstimate, assess_bytes
from ._core.grouping import REST, resolve_group_reference_aliases
from .de import methods as _de
from .de.methods import (
    RankGenesGroupsResult,
    nb_glm_test,
    nb_offset_test,
    shrink_lfc,
    shrink_lfc_arrays,
    t_test,
    wilcoxon_test,
)
from .de.overlap import compute_overlap
from .effects import batch as _batch
from .effects import pseudobulk as _pseudobulk
from .effects import residual as _residual
from .effects.batch import BatchReducer, batch_process
from .effects.pseudobulk import (
    NormalizedEffectMethod,
    PseudobulkMethod,
    aggregate_pseudobulk,
    compute_normalized_effects,
    compute_pseudobulk_effects,
)
from .effects.residual import ResidualNull, residual_effects
from .io import convert as _convert
from .io import readers as _readers
from .io import stream as _stream
from .io import subset as _subset
from .io.backed import AnnData, resolve_data_path, resolve_output_path
from .io.convert import convert_to_csc, convert_to_csr
from .io.files import _scratch_root
from .io.subset import concat_h5ad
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
from .plotting import rank_genes_groups as plot_rank_genes_groups
from .preprocessing import qc as _qc
from .preprocessing.hvg import highly_variable_genes
from .preprocessing.normalize import collapse_genes, downsample_counts, normalize_total_log1p, recover_counts
from .preprocessing.qc import (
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
    scrublet,
)
from .preprocessing.sample import subsample


@contextmanager
def _opened(data):
    """``data`` as the embedding functions take it: a path is opened as a
    crispyx AnnData, which they write their results through, and closed when
    the call ends. A call that fails then does not leave the file held open,
    refusing the next write to it."""
    if not isinstance(data, (str, Path)):
        yield data
        return
    adata = AnnData(data)
    try:
        yield adata
    finally:
        adata.close()


# ---------------------------------------------------------------------------
# Namespace classes
# ---------------------------------------------------------------------------

class _PreprocessingNamespace:
    """Scanpy-style preprocessing entry points (``cx.pp``)."""

    def filter_cells(
        self,
        data: str | Path | ad.AnnData,
        *,
        min_genes: int = 100,
        gene_name_column: str | None = None,
        chunk_size: int = 2048,
        verbose: int | bool = True,
    ):
        return filter_cells_by_gene_count(
            data,
            min_genes=min_genes,
            gene_name_column=gene_name_column,
            chunk_size=chunk_size,
            verbose=verbose,
        )

    def filter_genes(
        self,
        data: str | Path | ad.AnnData,
        *,
        min_cells: int = 100,
        cell_mask: np.ndarray | None = None,
        gene_name_column: str | None = None,
        chunk_size: int = 2048,
        verbose: int | bool = True,
    ):
        return filter_genes_by_cell_count(
            data,
            min_cells=min_cells,
            cell_mask=cell_mask,
            gene_name_column=gene_name_column,
            chunk_size=chunk_size,
            verbose=verbose,
        )

    def filter_perturbations(
        self,
        data: str | Path | ad.AnnData,
        *,
        perturbation_column: str,
        control_label: str | None = None,
        min_cells: int = 50,
        base_mask: np.ndarray | None = None,
        verbose: int | bool = True,
    ):
        return filter_perturbations_by_cell_count(
            data,
            perturbation_column=perturbation_column,
            control_label=control_label,
            min_cells=min_cells,
            base_mask=base_mask,
            verbose=verbose,
        )

    def subsample(
        self,
        data: str | Path | ad.AnnData,
        *,
        n: int | None = None,
        frac: float | None = None,
        groupby: str | Sequence[str] | None = None,
        unit: str = "cell",
        drop_insufficient: bool = True,
        random_state: int = 0,
        chunk_size: int = 4096,
        output_path: str | Path | None = None,
        data_name: str | None = None,
        verbose: int | bool = True,
    ):
        """Stream a stratified or cluster-sampled subset to disk.

        See :func:`crispyx.subsample` for the full parameter documentation.
        """
        return subsample(
            data,
            n=n,
            frac=frac,
            groupby=groupby,
            unit=unit,
            drop_insufficient=drop_insufficient,
            random_state=random_state,
            chunk_size=chunk_size,
            output_path=output_path,
            data_name=data_name,
            verbose=verbose,
        )

    def qc_summary(
        self,
        data: str | Path | ad.AnnData,
        *,
        min_genes: int = 100,
        min_cells_per_perturbation: int = 50,
        min_cells_per_gene: int = 100,
        perturbation_column: str,
        control_label: str | None = None,
        gene_name_column: str | None = None,
        chunk_size: int = 2048,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        cache_mode: Literal['memory', 'disk', 'none'] = 'disk',
        memory_limit_gb: float | None = None,
        sort_by_perturbation: bool = False,
        verbose: int | bool = True,
    ) -> AnnData:
        """Filter cells, perturbations and genes, and write the filtered file.

        The file is ``output_path``, else ``{data_name}_cx_filtered.h5ad``
        beside the input, else named from the input there, as every
        writer's output is. Returns it as a backed :class:`crispyx.AnnData`.
        :func:`crispyx.quality_control_summary` takes the same arguments
        (see it for each one) and returns the masks and the per-cell and
        per-gene counts as well, which the QC plots take; without a path
        it writes nothing and returns only those.
        """
        if output_path is None and data_name is None:
            if isinstance(data, ad.AnnData) and not getattr(data, "filename", None):
                raise ValueError(
                    "pp.qc_summary: an in-memory AnnData has no file to name the output after; pass output_path."
                )
            output_path = resolve_output_path(resolve_data_path(data), suffix="filtered")
        result = quality_control_summary(
            data,
            min_genes=min_genes,
            min_cells_per_perturbation=min_cells_per_perturbation,
            min_cells_per_gene=min_cells_per_gene,
            perturbation_column=perturbation_column,
            control_label=control_label,
            gene_name_column=gene_name_column,
            chunk_size=chunk_size,
            data_name=data_name,
            output_path=output_path,
            cache_mode=cache_mode,
            memory_limit_gb=memory_limit_gb,
            sort_by_perturbation=sort_by_perturbation,
            verbose=verbose,
        )
        return result.filtered

    def compare_controls(self, data, **kwargs):
        """Whether cells used as controls behave alike, e.g. unassigned cells
        and cells with a non-targeting guide.

        See :func:`crispyx.preprocessing.qc.compare_controls`.
        """
        return compare_controls(data, **kwargs)

    def control_guide_correlation(self, data, **kwargs):
        """Correlation between the control guides' expression profiles.

        See :func:`crispyx.preprocessing.qc.control_guide_correlation`.
        """
        return control_guide_correlation(data, **kwargs)

    def assign_guides(self, guide_counts, guide_names=None, **kwargs):
        """The guide that dominates each cell's guide-capture counts, or NA.

        See :func:`crispyx.preprocessing.qc.assign_guides`.
        """
        return assign_guides(guide_counts, guide_names, **kwargs)

    def calculate_qc_metrics(self, data, **kwargs):
        """Per-cell and per-gene QC metrics (Scanpy's), in one pass over the matrix.

        See :func:`crispyx.preprocessing.qc.calculate_qc_metrics`.
        """
        return calculate_qc_metrics(data, **kwargs)

    def mad_outliers(self, data, keys, **kwargs):
        """Flag cells more than ``nmads`` MADs from their group's median.

        See :func:`crispyx.preprocessing.qc.mad_outliers`.
        """
        return mad_outliers(data, keys, **kwargs)

    def scrublet(self, data, **kwargs):
        """Scrublet doublet scores per batch, one batch in memory at a time.

        See :func:`crispyx.preprocessing.qc.scrublet`.
        """
        return scrublet(data, **kwargs)

    def genomic_position_from_gtf(self, data, gtf_file, **kwargs):
        """Each gene's chromosome, start and end from a GTF file, into ``var``.

        See :func:`crispyx.singlecell.cnv.genomic_position_from_gtf`.
        """
        from .singlecell.cnv import genomic_position_from_gtf as _genomic_position_from_gtf

        return _genomic_position_from_gtf(data, gtf_file, **kwargs)

    def check_data(self, data, **kwargs):
        """Check a screen's file for labels, genes and counts that would
        mislead an analysis.

        See :func:`crispyx.preprocessing.qc.check_perturbation_data`.
        """
        return check_perturbation_data(data, **kwargs)

    def convert_to_csc(
        self,
        data: str | Path | ad.AnnData,
        *,
        output_path: str | Path | None = None,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        data_name: str | None = None,
        verbose: int | bool = True,
    ) -> AnnData:
        """Convert a backed h5ad file's matrix to CSC format.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData.
        output_path
            Explicit output path.  If None, named from data_name (or the input) beside the input.
        chunk_size
            Rows per streaming chunk.  Default auto.
        memory_limit_gb
            Memory budget in GB for the output buffers (half of it); larger
            matrices are converted in several column bands. Default: detected
            via psutil. On HPC nodes, pass the SLURM ``--mem`` value.
        data_name
            Custom name suffix.
        verbose
            Print progress.

        Returns
        -------
        AnnData
            Backed AnnData pointing to the CSC output file.
        """
        return convert_to_csc(
            data,
            output_path=output_path,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            data_name=data_name,
            verbose=verbose,
        )

    def convert_to_csr(
        self,
        data: str | Path | ad.AnnData,
        *,
        output_path: str | Path | None = None,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        data_name: str | None = None,
        verbose: int | bool = True,
    ) -> AnnData:
        """Convert a backed h5ad file's matrix to CSR format.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData.
        output_path
            Explicit output path.  If None, named from data_name (or the input) beside the input.
        chunk_size
            Rows (or columns for CSC source) per streaming chunk.  Default auto.
        memory_limit_gb
            Memory budget in GB for the output buffers (half of it); a CSC
            source is converted in several row bands when it does not fit.
            Default: detected via psutil. On HPC nodes, pass the SLURM
            ``--mem`` value.
        data_name
            Custom name suffix.
        verbose
            Print progress.

        Returns
        -------
        AnnData
            Backed AnnData pointing to the CSR output file.
        """
        return convert_to_csr(
            data,
            output_path=output_path,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            data_name=data_name,
            verbose=verbose,
        )

    def normalize_total_log1p(
        self,
        data: str | Path | ad.AnnData,
        output_path: str | Path | None = None,
        *,
        normalize: bool = True,
        log1p: bool = True,
        target_sum: float = 1e4,
        chunk_size: int = 4096,
        data_name: str | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
        verbose: int | bool = True,
    ) -> AnnData:
        """Stream normalize and/or log-transform an h5ad file.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData.
        output_path
            Path for output. If None, named from data_name (or the input) beside the input.
        normalize
            Apply total-count normalization. Default True.
        log1p
            Apply log1p transformation. Default True.
        target_sum
            Target counts per cell. Default 1e4.
        chunk_size
            Cells per chunk. Default 4096.
        data_name
            Custom output name suffix.
        format_mismatch_policy
            How to handle a CSC source (slow for cell-streaming): 'auto'
            (default; convert only when measurement says the repeated reads
            cost more than one conversion), 'convert' (always stream via a
            temporary CSR copy), 'warn', or 'off'.
        verbose
            Print progress.

        Returns
        -------
        AnnData
            Read-only AnnData wrapper pointing to output file.
        """
        return normalize_total_log1p(
            data,
            output_path,
            normalize=normalize,
            log1p=log1p,
            target_sum=target_sum,
            chunk_size=chunk_size,
            data_name=data_name,
            format_mismatch_policy=format_mismatch_policy,
            verbose=verbose,
        )

    def downsample_counts(
        self,
        data: str | Path | ad.AnnData,
        output_path: str | Path | None = None,
        *,
        counts_per_cell: int,
        chunk_size: int = 4096,
        data_name: str | None = None,
        random_state: int = 0,
        verbose: int | bool = True,
    ) -> AnnData:
        """Stream-thin every cell's counts down to at most ``counts_per_cell``.

        See :func:`crispyx.preprocessing.normalize.downsample_counts` for the full parameter
        documentation. Dependency-free streaming equivalent of
        ``scanpy.pp.downsample_counts(..., replace=False)``.
        """
        return downsample_counts(
            data,
            output_path,
            counts_per_cell=counts_per_cell,
            chunk_size=chunk_size,
            data_name=data_name,
            random_state=random_state,
            verbose=verbose,
        )

    def recover_counts(
        self,
        data: str | Path | ad.AnnData,
        output_path: str | Path | None = None,
        *,
        n_counts_column: str | None = None,
        chunk_size: int = 4096,
        data_name: str | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
        verbose: int | bool = True,
    ) -> AnnData:
        """Recover the integer counts behind a ``log1p(normalize_total(counts))``
        matrix, streamed.

        See :func:`crispyx.preprocessing.normalize.recover_counts` for the full parameter
        documentation.
        """
        return recover_counts(
            data,
            output_path,
            n_counts_column=n_counts_column,
            chunk_size=chunk_size,
            data_name=data_name,
            format_mismatch_policy=format_mismatch_policy,
            verbose=verbose,
        )

    def collapse_genes(
        self,
        data: str | Path | ad.AnnData,
        output_path: str | Path | None = None,
        *,
        by: "str | pd.Series | Sequence",
        chunk_size: int = 4096,
        data_name: str | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
        verbose: int | bool = True,
    ) -> AnnData:
        """Sum the rows of ``var`` that are one gene, under a caller-supplied
        key, streamed.

        See :func:`crispyx.preprocessing.normalize.collapse_genes` for the full parameter
        documentation.
        """
        return collapse_genes(
            data,
            output_path,
            by=by,
            chunk_size=chunk_size,
            data_name=data_name,
            format_mismatch_policy=format_mismatch_policy,
            verbose=verbose,
        )

    def concat_h5ad(
        self,
        paths: Sequence[str | Path],
        *,
        output_path: str | Path,
        join: Literal["inner", "outer"] = "inner",
        shared_cells: Literal["drop", "error"] = "drop",
        label: str | None = None,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
        verbose: int | bool = True,
        force: bool = False,
    ) -> AnnData:
        """Concatenate h5ad files along cells on disk, dropping shared cells.

        See :func:`crispyx.io.subset.concat_h5ad` for the full parameter
        documentation.
        """
        return concat_h5ad(
            paths,
            output_path=output_path,
            join=join,
            shared_cells=shared_cells,
            label=label,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            format_mismatch_policy=format_mismatch_policy,
            verbose=verbose,
            force=force,
        )

    def highly_variable_genes(
        self,
        data: str | Path | ad.AnnData,
        *,
        flavor: Literal["seurat_v3", "seurat_v3_paper", "mean_dispersion"] = "seurat_v3",
        n_top_genes: int | None = 2000,
        min_mean: float = 0.0125,
        max_mean: float = 3.0,
        min_disp: float = 0.5,
        n_bins: int = 20,
        span: float = 0.3,
        layer: str | None = None,
        batch_key: str | None = None,
        perturbation_column: str | None = None,
        control_label: str | None = None,
        cell_mask: "Literal['control'] | np.ndarray | Sequence[str] | None" = "control",
        gene_name_column: str | None = None,
        chunk_size: int | None = None,
        inplace: bool = True,
        verbose: int | bool = True,
    ):
        """Select highly variable genes, streamed off disk.

        See :func:`crispyx.preprocessing.hvg.highly_variable_genes` for the full parameter
        documentation, including the ``cell_mask="control"`` default.
        """
        return highly_variable_genes(
            data,  # not its path: an open crispyx wrapper is closed before the var write
            flavor=flavor,
            n_top_genes=n_top_genes,
            min_mean=min_mean,
            max_mean=max_mean,
            min_disp=min_disp,
            n_bins=n_bins,
            span=span,
            layer=layer,
            batch_key=batch_key,
            perturbation_column=perturbation_column,
            control_label=control_label,
            cell_mask=cell_mask,
            gene_name_column=gene_name_column,
            chunk_size=chunk_size,
            inplace=inplace,
            verbose=verbose,
        )

    def pca(
        self,
        data: str | Path | ad.AnnData,
        n_comps: int = 50,
        method: str = "auto",
        use_highly_variable: bool = True,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        random_state: int = 0,
        copy: bool = False,
        show_progress: bool = True,
    ) -> ad.AnnData | None:
        """Compute streaming PCA on backed AnnData.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData.
        n_comps
            Number of principal components. Default 50.
        method
            'auto', 'covariance' (exact, one gene x gene matrix) or
            'incremental' (IncrementalPCA). Default 'auto'.
        use_highly_variable
            Use only HVGs if available. Default True.
        chunk_size
            Cells per chunk. Auto-calculated if None.
        memory_limit_gb
            Memory budget in GB; detected when None.
        random_state
            Not used (both methods are deterministic).
        copy
            If True, load the data into memory and return a copy with the
            results instead of writing them to the file.
        show_progress
            Show progress bars.

        Returns
        -------
        AnnData or None
            Modified AnnData if copy=True, else None.
        """
        from .preprocessing.embedding import pca as _pca

        with _opened(data) as adata:
            return _pca(
                adata,
                n_comps=n_comps,
                method=method,
                use_highly_variable=use_highly_variable,
                chunk_size=chunk_size,
                memory_limit_gb=memory_limit_gb,
                random_state=random_state,
                copy=copy,
                show_progress=show_progress,
            )

    def neighbors(
        self,
        data: str | Path | ad.AnnData,
        n_neighbors: int = 15,
        n_pcs: int | None = None,
        use_rep: str = "X_pca",
        metric: str = "euclidean",
        method: str = "umap",
        random_state: int = 0,
        copy: bool = False,
        show_progress: bool = True,
        key_added: str | None = None,
    ) -> ad.AnnData | None:
        """Compute k-nearest neighbors graph from embeddings.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData with PCA results.
        n_neighbors
            Number of neighbors. Default 15.
        n_pcs
            Number of PCs to use. Default None uses all.
        use_rep
            Key in .obsm for embeddings. Default 'X_pca'.
        metric
            Distance metric. Default 'euclidean'.
        method
            'umap' (fast, pynndescent) or 'sklearn' (exact).
        random_state
            Random seed.
        copy
            If True, return copy with results.
        show_progress
            Show progress.
        key_added
            Store the graph as ``uns[key_added]``,
            ``obsp["<key_added>_distances"]`` and
            ``obsp["<key_added>_connectivities"]`` (Scanpy's names), beside
            any other graph in the file; ``None`` uses ``"neighbors"``,
            ``"distances"`` and ``"connectivities"``.

        Returns
        -------
        AnnData or None
            Modified AnnData if copy=True, else None.
        """
        from .preprocessing.embedding import neighbors as _neighbors

        with _opened(data) as adata:
            return _neighbors(
                adata,
                n_neighbors=n_neighbors,
                n_pcs=n_pcs,
                use_rep=use_rep,
                metric=metric,
                method=method,
                random_state=random_state,
                copy=copy,
                show_progress=show_progress,
                key_added=key_added,
            )

    def harmony_integrate(self, data, key, **kwargs) -> None:
        """Harmony's batch-corrected components from the stored PCA, written to ``obsm``.

        See :func:`crispyx.preprocessing.embedding.harmony_integrate`.
        """
        from .preprocessing.embedding import harmony_integrate as _harmony_integrate

        return _harmony_integrate(data, key, **kwargs)


class _PseudobulkNamespace:
    """Pseudo-bulk estimators (``cx.pb``)."""

    def aggregate(
        self,
        data: str | Path | ad.AnnData,
        *,
        groupby: str | Sequence[str],
        method: PseudobulkMethod,
        layer: str | None = None,
        gene_name_column: str | None = None,
        perturbations: Iterable[str] | None = None,
        cell_mask: "np.ndarray | Sequence[str] | None" = None,
        gene_mask: "np.ndarray | Sequence[str] | None" = None,
        min_cells: int = 5,
        bootstrap_size: int | None = None,
        counts_per_cell: int | None = None,
        random_state: int = 0,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        verbose: int | bool = True,
        force: bool = False,
    ) -> AnnData:
        """Aggregate absolute profiles for observed combinations in ``groupby``.

        See :func:`crispyx.effects.pseudobulk.aggregate_pseudobulk` for the input
        contracts, bootstrap behavior, and output schema.
        """
        return aggregate_pseudobulk(
            data,
            groupby=groupby,
            method=method,
            layer=layer,
            gene_name_column=gene_name_column,
            perturbations=perturbations,
            cell_mask=cell_mask,
            gene_mask=gene_mask,
            min_cells=min_cells,
            bootstrap_size=bootstrap_size,
            counts_per_cell=counts_per_cell,
            random_state=random_state,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            data_name=data_name,
            output_path=output_path,
            verbose=verbose,
            force=force,
        )

    def effects(
        self,
        data: str | Path | ad.AnnData,
        *,
        perturbation_column: str | None = None,
        groupby: str | None = None,
        batch_column: str | None = None,
        control_label: str | None = None,
        reference: str | None = None,
        aggregate_batches: bool = False,
        method: PseudobulkMethod = "mean_log1p",
        layer: str | None = None,
        gene_name_column: str | None = None,
        perturbations: Iterable[str] | None = None,
        min_cells: int = 5,
        bootstrap_size: int | None = None,
        random_state: int = 0,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        bulk_output_path: str | Path | None = None,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        verbose: int | bool = True,
        force: bool = False,
    ) -> AnnData:
        """Compute within-batch target-minus-reference pseudobulk effects."""
        return compute_pseudobulk_effects(
            data,
            perturbation_column=perturbation_column,
            groupby=groupby,
            batch_column=batch_column,
            control_label=control_label,
            reference=reference,
            aggregate_batches=aggregate_batches,
            method=method,
            layer=layer,
            gene_name_column=gene_name_column,
            perturbations=perturbations,
            min_cells=min_cells,
            bootstrap_size=bootstrap_size,
            random_state=random_state,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            bulk_output_path=bulk_output_path,
            data_name=data_name,
            output_path=output_path,
            verbose=verbose,
            force=force,
        )

    def normalized_effects(
        self,
        data: str | Path | ad.AnnData,
        *,
        perturbation_column: str | None = None,
        groupby: str | None = None,
        control_label: str | None = None,
        reference: str | None = None,
        method: NormalizedEffectMethod = "mean_log1p",
        baseline_count: float = 1.0,
        gene_name_column: str | None = None,
        perturbations: Iterable[str] | None = None,
        batch_column: str | None = None,
        chunk_size: int | None = None,
        memory_limit_gb: float | None = None,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        verbose: int | bool = True,
    ):
        """Library-size-normalised target-minus-reference effects, in one pass.

        See :func:`crispyx.compute_normalized_effects`.
        """
        return compute_normalized_effects(
            data,
            perturbation_column=perturbation_column,
            groupby=groupby,
            control_label=control_label,
            reference=reference,
            method=method,
            baseline_count=baseline_count,
            gene_name_column=gene_name_column,
            perturbations=perturbations,
            batch_column=batch_column,
            chunk_size=chunk_size,
            memory_limit_gb=memory_limit_gb,
            data_name=data_name,
            output_path=output_path,
            verbose=verbose,
        )


class _ToolsNamespace:
    """Differential expression and analysis tools (``cx.tl``)."""

    def umap(
        self,
        data: str | Path | ad.AnnData,
        min_dist: float = 0.5,
        spread: float = 1.0,
        n_components: int = 2,
        neighbors_key: str = "neighbors",
        random_state: int = 0,
        copy: bool = False,
        key_added: str | None = None,
        n_jobs: int | None = None,
    ) -> ad.AnnData | None:
        """Compute UMAP embedding from pre-computed neighbor graph.

        Parameters
        ----------
        data
            Path to h5ad file or backed AnnData with neighbors computed.
        min_dist
            Minimum distance between embedded points. Default 0.5.
        spread
            Effective scale of embedded points. Default 1.0.
        n_components
            Number of UMAP dimensions. Default 2.
        neighbors_key
            Key in .uns for neighbor graph. Default 'neighbors'.
        random_state
            Random seed. It fixes the embedding only with ``n_jobs=1``; on
            several threads (the default) two seeded runs differ.
        copy
            Return copy with results instead of in-place.
        key_added
            Store the embedding in ``obsm[key_added]`` and its parameters in
            ``uns[key_added]``; ``None`` uses ``"X_umap"`` and ``"umap"``.
        n_jobs
            Threads for the layout; ``None`` (default) uses every available
            CPU. A seeded run is reproducible only with ``n_jobs=1``.

        Returns
        -------
        AnnData or None
            Modified AnnData if copy=True, else None.
        """
        from .preprocessing.embedding import umap as _umap

        with _opened(data) as adata:
            return _umap(
                adata,
                min_dist=min_dist,
                spread=spread,
                n_components=n_components,
                neighbors_key=neighbors_key,
                random_state=random_state,
                n_jobs=n_jobs,
                copy=copy,
                key_added=key_added,
            )

    def ingest(self, data, reference, **kwargs) -> None:
        """Place the cells of ``data`` on the embedding of ``reference``
        without recomputing it, reading ``data``'s matrix from disk.

        See :func:`crispyx.preprocessing.embedding.ingest`.
        """
        from .preprocessing.embedding import ingest as _ingest

        return _ingest(data, reference, **kwargs)

    def celltypist_refit(self, model, reference, labels, **kwargs):
        """A trained CellTypist model refitted on labelled cells, from where it
        stands (few cells of a new study, or the old reference with new cells).

        See :func:`crispyx.singlecell.classify.refit`.
        """
        from .singlecell.classify import refit as _refit

        return _refit(model, reference, labels, **kwargs)

    def celltypist(self, data, model=None, **kwargs):
        """Cell-type annotation by CellTypist's method: train on a labelled
        ``reference``, annotate ``data``, or both; returns the model (a
        hierarchy of classifiers for several label columns).

        See :func:`crispyx.singlecell.classify.celltypist`.
        """
        from .singlecell.classify import celltypist as _celltypist

        return _celltypist(data, model, **kwargs)

    def leiden(self, data, resolution: float = 1.0, **kwargs) -> None:
        """Leiden clusters of the stored neighbour graph, written to ``obs``.

        See :func:`crispyx.preprocessing.embedding.leiden`.
        """
        from .preprocessing.embedding import leiden as _leiden

        return _leiden(data, resolution, **kwargs)

    def score_genes(self, data, gene_list, **kwargs):
        """Score each cell on a gene set against matched reference genes.

        See :func:`crispyx.singlecell.score.score_genes`.
        """
        from .singlecell.score import score_genes as _score_genes

        return _score_genes(data, gene_list, **kwargs)

    def score_genes_cell_cycle(self, data, **kwargs):
        """S and G2/M scores and the cell-cycle phase of each cell.

        See :func:`crispyx.singlecell.score.score_genes_cell_cycle`.
        """
        from .singlecell.score import score_genes_cell_cycle as _score_genes_cell_cycle

        return _score_genes_cell_cycle(data, **kwargs)

    def nmf_programs(self, data, batch_key=None, **kwargs):
        """NMF programmes of each sample, at several ranks.

        See :func:`crispyx.singlecell.programs.nmf_programs`.
        """
        from .singlecell.programs import nmf_programs as _nmf_programs

        return _nmf_programs(data, batch_key, **kwargs)

    def meta_programs(self, programs, **kwargs):
        """Meta-programmes: the NMF programmes recurring across samples, clustered.

        See :func:`crispyx.singlecell.programs.meta_programs`.
        """
        from .singlecell.programs import meta_programs as _meta_programs

        return _meta_programs(programs, **kwargs)

    def infercnv(self, data, **kwargs):
        """Copy-number profiles of cells from expression along the genome.

        See :func:`crispyx.singlecell.cnv.infercnv`.
        """
        from .singlecell.cnv import infercnv as _infercnv

        return _infercnv(data, **kwargs)

    def copykat(self, data, **kwargs):
        """Segmented copy-number profiles and aneuploid cells, by CopyKAT's method.

        See :func:`crispyx.singlecell.cnv.copykat`.
        """
        from .singlecell.cnv import copykat as _copykat

        return _copykat(data, **kwargs)

    def cnv_summary(self, data, groupby, **kwargs):
        """Each group's mean copy-number profile per chromosome and its CNV score.

        See :func:`crispyx.singlecell.cnv.cnv_summary`.
        """
        from .singlecell.cnv import cnv_summary as _cnv_summary

        return _cnv_summary(data, groupby, **kwargs)

    def batch_process(
        self,
        data: str | Path | ad.AnnData,
        reducer: BatchReducer,
        *,
        perturbation_column: str | None = None,
        groupby: str | None = None,
        control_label: str | None = None,
        reference: str | None = None,
        gene_name_column: str | None = None,
        perturbations: Iterable[str] | None = None,
        batch_column: str,
        mode: Literal["group", "comparison"] = "group",
        statistic_name: str,
        chunk_size: int | None = None,
        cell_chunk_size: int | None = None,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        verbose: int | bool = True,
        memory_limit_gb: float | None = None,
        force: bool = False,
        resume: bool = False,
        checkpoint_interval: int | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
    ) -> AnnData:
        """Compute a streaming gene-wise statistic within biological batches.

        ``data`` must be an h5ad path or backed AnnData. ``reducer`` must be a
        :class:`crispyx.BatchReducer` that consumes dense cell chunks and
        finalizes to one value per gene.

        The grouping arguments match differential expression:
        ``groupby`` aliases ``perturbation_column`` and ``reference`` aliases
        ``control_label``. See :func:`crispyx.effects.batch.batch_process` for complete
        input requirements and reducer examples.
        """
        return batch_process(
            data,
            reducer,
            perturbation_column=perturbation_column,
            groupby=groupby,
            control_label=control_label,
            reference=reference,
            gene_name_column=gene_name_column,
            perturbations=perturbations,
            batch_column=batch_column,
            mode=mode,
            statistic_name=statistic_name,
            chunk_size=chunk_size,
            cell_chunk_size=cell_chunk_size,
            data_name=data_name,
            output_path=output_path,
            verbose=verbose,
            memory_limit_gb=memory_limit_gb,
            force=force,
            resume=resume,
            checkpoint_interval=checkpoint_interval,
            format_mismatch_policy=format_mismatch_policy,
        )

    def rank_genes_groups(
        self,
        data: str | Path | ad.AnnData,
        *,
        perturbation_column: str | None = None,
        groupby: str | None = None,
        method: str = "wilcoxon",
        control_label: str | None = None,
        reference: str | None = None,
        gene_name_column: str | None = None,
        perturbations: Iterable[str] | None = None,
        output_path: str | Path | None = None,
        data_name: str | None = None,
        corr_method: str = "benjamini-hochberg",
        verbose: int | bool = True,
        memory_limit_gb: float | None = None,
        force: bool = False,
        **kwargs,
    ) -> RankGenesGroupsResult:
        perturbation_column, control_label = resolve_group_reference_aliases(
            perturbation_column=perturbation_column,
            groupby=groupby,
            control_label=control_label,
            reference=reference,
            fn_name="rank_genes_groups",
        )

        method_key = method.lower().replace("_", "-")
        method_map = {
            "wilcoxon": "wilcoxon",
            "wilcox": "wilcoxon",
            "wilcoxon-test": "wilcoxon",
            "wilcox-test": "wilcoxon",
            "t-test": "t_test",
            "ttest": "t_test",
            "nb-glm": "nb_glm",
            "nb-glm-test": "nb_glm",
            "logreg": "logreg",
        }
        normalised = method_map.get(method_key, method_key)
        if normalised == "nb_glm" and control_label == REST:
            raise ValueError("reference='rest' is for method='wilcoxon' and 't-test'; NB-GLM needs a control label")
        # The control, when not given, is inferred by the DE function itself,
        # so this call records the same arguments as a direct one and reuses
        # (and is reused by) its result.
        base_kwargs = dict(
            perturbation_column=perturbation_column,
            control_label=control_label,
            gene_name_column=gene_name_column,
            perturbations=perturbations,
            output_path=output_path,
            data_name=data_name,
            verbose=verbose,
            memory_limit_gb=memory_limit_gb,
            force=force,
        )

        if normalised == "wilcoxon":
            allowed = {
                "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
                "min_mean_ctrl", "min_mean_pert", "chunk_size", "tie_correct", "distribution",
                "checkpoint_interval", "resume",
                "batch_column",
                "format_mismatch_policy",
            }
            unexpected = set(kwargs) - allowed
            if unexpected:
                raise TypeError(
                    "Unexpected keyword arguments for wilcoxon method: %s"
                    % ", ".join(sorted(unexpected))
                )
            method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
            result = wilcoxon_test(
                data,
                corr_method=corr_method,
                **base_kwargs,
                **method_kwargs,
            )
            if result.result is None:
                raise RuntimeError("Wilcoxon test did not produce an AnnData result.")
            return result.result

        if normalised == "nb_glm":
            allowed = {
                "covariates",
                "size_factor_method",
                "dispersion",
                "shrink_dispersion",
                "targets_per_fit",
                "max_iter",
                "min_mu",
                "tol",
                "poisson_init_iter",
                "min_cells_expressed",
                "min_pct_ctrl", "min_pct_pert",
                "min_mean_ctrl",
                "min_mean_pert",
                "min_total_count",
                "chunk_size",
                "n_jobs",
                "checkpoint_interval", "resume",
            }
            unexpected = set(kwargs) - allowed
            if unexpected:
                raise TypeError(
                    "Unexpected keyword arguments for nb_glm method: %s"
                    % ", ".join(sorted(unexpected))
                )
            method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
            result = nb_glm_test(
                data,
                corr_method=corr_method,
                **base_kwargs,
                **method_kwargs,
            )
            if result.result is None:
                raise RuntimeError("NB-GLM test did not produce an AnnData result.")
            return result.result

        if normalised == "t_test":
            allowed = {
                "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
                "min_mean_ctrl", "min_mean_pert", "cell_chunk_size",
                "n_jobs",
                "checkpoint_interval", "resume",
            }
            unexpected = set(kwargs) - allowed
            if unexpected:
                raise TypeError(
                    (
                        "Unexpected keyword arguments for t_test method: %s. "
                        "Supported options include cell_chunk_size (cells per chunk), "
                        "min_cells_expressed, and n_jobs; perturbation_chunk_size is not yet supported."
                    )
                    % ", ".join(sorted(unexpected))
                )
            method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
            result = t_test(
                data,
                corr_method=corr_method,
                **base_kwargs,
                **method_kwargs,
            )
            if result.result is None:
                raise RuntimeError("t-test did not produce an AnnData result.")
            return result.result

        if normalised == "logreg":
            allowed = {"C", "max_iter", "tol", "chunk_size", "n_jobs"}
            unexpected = set(kwargs) - allowed
            if unexpected:
                raise TypeError(
                    "Unexpected keyword arguments for logreg method: %s" % ", ".join(sorted(unexpected))
                )
            from .de.methods import logreg_test

            result = logreg_test(data, **base_kwargs, **{key: kwargs[key] for key in allowed if key in kwargs})
            if result.result is None:
                raise RuntimeError("logreg did not produce an AnnData result.")
            return result.result

        raise ValueError(
            f"Unsupported differential expression method: {method}. "
            "Choose from 'wilcoxon', 't-test', 'nb_glm' or 'logreg'."
        )

    def nb_offset_test(self, data: str | Path | ad.AnnData, **kwargs):
        """Negative binomial test of each perturbation on its own cells, with
        the controls as a fixed per-stratum baseline.

        See :func:`crispyx.de.methods.nb_offset_test`.
        """
        return nb_offset_test(data, **kwargs)

    def shrink_lfc_arrays(self, lfc, se, *, prior_scale=None, exclude=None, floor=None,
                          centre="zero", n_cells=None):
        """apeGLM shrinkage of fold changes given as arrays, exactly.

        See :func:`crispyx.de.methods.shrink_lfc_arrays`.
        """
        return shrink_lfc_arrays(lfc, se, prior_scale=prior_scale, exclude=exclude, floor=floor,
                                 centre=centre, n_cells=n_cells)

    def shrink_lfc(
        self,
        data: str | Path | ad.AnnData,
        *,
        data_name: str | None = None,
        output_path: str | Path | None = None,
        method: str = "stats",
        prior_scale_mode: str = "global",
        min_mu: float = 0.0,
        n_jobs: int = -1,
        batch_size: int = 128,
        profiling: bool = False,
        memory_limit_gb: float | None = None,
        exclude=None,
        floor=None,
        centre: str = "zero",
        n_cells=None,
        verbose: int | bool = True,
    ):
        """Apply apeGLM LFC shrinkage to NB-GLM results.

        Parameters
        ----------
        data
            Path to h5ad file from ``nb_glm_test()`` or a backed AnnData object.
        data_name
            Name of the output file, beside the input.
        output_path
            Exact path for the output file. When provided, ``data_name`` is ignored.
        method
            Shrinkage computation method: "stats" (faster) or "full".
        prior_scale_mode
            Prior estimation scope: "global" or "per_comparison".
        min_mu
            Minimum mean for numerical stability.
        n_jobs
            Number of parallel workers. -1 uses all cores.
        batch_size
            Number of genes per batch.
        profiling
            Enable timing/memory profiling.
        memory_limit_gb
            Optional memory budget in GB. None auto-detects via psutil.
        exclude, floor, centre, n_cells
            As in :func:`crispyx.de.methods.shrink_lfc` (``method="stats"`` only).

        Returns
        -------
        RankGenesGroupsResult
            Shrunk differential expression results.
        """
        path = resolve_data_path(data)
        return shrink_lfc(
            path,
            data_name=data_name,
            output_path=output_path,
            method=method,
            prior_scale_mode=prior_scale_mode,
            min_mu=min_mu,
            n_jobs=n_jobs,
            batch_size=batch_size,
            profiling=profiling,
            memory_limit_gb=memory_limit_gb,
            exclude=exclude,
            floor=floor,
            centre=centre,
            n_cells=n_cells,
            verbose=verbose,
        )

    def residual_effects(
        self,
        data: str | Path | ad.AnnData,
        perturbation_column: str | pd.Series,
        control_label: str | None = None,
        *,
        covariates: Sequence[str],
        null: ResidualNull = "model",
        min_cells: int = 10,
        min_control_mean: float = 0.1,
        perturbations: Iterable[str] | None = None,
        gene_name_column: str | None = None,
        chunk_size: int | None = None,
        n_jobs: int | None = None,
        memory_limit_gb: float | None = None,
        format_mismatch_policy: Literal["auto", "warn", "convert", "off"] = "auto",
        data_name: str | None = None,
        output_path: str | Path | None = None,
        verbose: int | bool = True,
        force: bool = False,
    ) -> AnnData:
        """Perturbation effects adjusted for covariates by a model fitted on controls.

        See :func:`crispyx.effects.residual.residual_effects` for the full parameter
        documentation.
        """
        return residual_effects(
            data,
            perturbation_column,
            control_label,
            covariates=covariates,
            null=null,
            min_cells=min_cells,
            min_control_mean=min_control_mean,
            perturbations=perturbations,
            gene_name_column=gene_name_column,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
            memory_limit_gb=memory_limit_gb,
            format_mismatch_policy=format_mismatch_policy,
            data_name=data_name,
            output_path=output_path,
            verbose=verbose,
            force=force,
        )

    def compute_overlap(self, sets_dict, *, metric="both"):
        """Compute pairwise overlap statistics. See :func:`crispyx.compute_overlap`."""
        return compute_overlap(sets_dict, metric=metric)

    def estimate_disk_usage(self, func, data, **kwargs):
        """Estimate the disk space a crispyx function will need. See :func:`crispyx.estimate_disk_usage`."""
        return estimate_disk_usage(func, data, **kwargs)


class _PlottingNamespace:
    """Scanpy-style plotting entry points (``cx.pl``)."""

    def rank_genes_groups(self, data, **kwargs):
        return plot_rank_genes_groups(data, **kwargs)

    def rank_genes_groups_df(self, data, group, **kwargs):
        return rank_genes_groups_df(data, group, **kwargs)

    def volcano(self, **kwargs):
        return plot_volcano(**kwargs)

    def ma(self, **kwargs):
        return plot_ma(**kwargs)

    def top_genes_bar(self, **kwargs):
        return plot_top_genes_bar(**kwargs)

    def qc_perturbation_counts(self, **kwargs):
        return plot_qc_perturbation_counts(**kwargs)

    def qc_summary(self, qc_result, **kwargs):
        return plot_qc_summary(qc_result, **kwargs)

    def materialize_rank_genes_groups(self, data, **kwargs):
        return materialize_rank_genes_groups(data, **kwargs)

    def pca(self, data, **kwargs):
        """Plot PCA scatter."""
        return plot_pca(data, **kwargs)

    def pca_variance_ratio(self, data, **kwargs):
        """Plot PCA variance ratio."""
        return plot_pca_variance_ratio(data, **kwargs)

    def pca_loadings(self, data, **kwargs):
        """Plot PCA loadings."""
        return plot_pca_loadings(data, **kwargs)

    def dotplot(self, data, var_names, groupby, **kwargs):
        """Dot plot of genes by group, reading only those genes from disk.

        See :func:`crispyx.plotting.plot_dotplot`.
        """
        return plot_dotplot(data, var_names, groupby, **kwargs)

    def violin(self, data, keys, groupby=None, **kwargs):
        """Violin plots of genes or obs columns, reading only those from disk.

        See :func:`crispyx.plotting.plot_violin`.
        """
        return plot_violin(data, keys, groupby, **kwargs)

    def chromosome_heatmap(self, data, groupby, **kwargs):
        """Heatmap of copy-number profiles by group, reading only those from disk.

        See :func:`crispyx.plotting.plot_chromosome_heatmap`.
        """
        return plot_chromosome_heatmap(data, groupby, **kwargs)

    def umap(self, data, **kwargs):
        """Plot UMAP embedding."""
        return plot_umap(data, **kwargs)

    def control_guide_correlation(self, corr, **kwargs):
        """Heatmap of control guide correlations. See :func:`crispyx.plot_control_guide_correlation`."""
        return plot_control_guide_correlation(corr, **kwargs)

    def overlap_heatmap(self, result, **kwargs):
        """Plot pairwise overlap heatmap. See :func:`crispyx.plot_overlap_heatmap`."""
        return plot_overlap_heatmap(result, **kwargs)



def _estimate_cnv(name: str) -> Callable[..., dict[str, float]]:
    """``singlecell.cnv``'s estimator for ``name``, imported when called, as
    the namespaces import that module."""

    def resolve(path: Path, **kwargs) -> dict[str, float]:
        from .singlecell import cnv

        return getattr(cnv, f"_estimate_shape_for_{name}")(path, **kwargs)

    return resolve


_RESOLVERS: dict[str, Callable[..., dict[str, float]]] = {
    "compute_normalized_effects": _pseudobulk._estimate_shape_for_normalized_effects,
    "aggregate_pseudobulk": _pseudobulk._estimate_shape_for_aggregate_pseudobulk,
    "compute_pseudobulk_effects": _pseudobulk._estimate_shape_for_pseudobulk_effects,
    "residual_effects": _residual._estimate_shape_for_residual_effects,
    "t_test": _de._estimate_shape_for_t_test,
    "wilcoxon_test": _de._estimate_shape_for_wilcoxon_test,
    "nb_glm_test": _de._estimate_shape_for_nb_glm_test,
    "shrink_lfc": _de._estimate_shape_for_shrink_lfc,
    "batch_process": _batch._estimate_shape_for_batch_process,
    "convert_to_csc": _convert._estimate_shape_for_conversion,
    "convert_to_csr": _convert._estimate_shape_for_conversion,
    "normalize_total_log1p": _convert._estimate_shape_for_normalize_total_log1p,
    "nb_offset_test": _de._estimate_shape_for_nb_glm_test,
    "quality_control_summary": _qc._estimate_shape_for_quality_control_summary,
    "qc_summary": _qc._estimate_shape_for_quality_control_summary,
    "write_filtered_subset": _stream._estimate_shape_for_a_subset_of_the_input,
    "subsample": _stream._estimate_shape_for_a_subset_of_the_input,
    "downsample_counts": _stream._estimate_shape_for_a_subset_of_the_input,
    "recover_counts": _stream._estimate_shape_for_a_subset_of_the_input,
    "collapse_genes": _stream._estimate_shape_for_a_subset_of_the_input,
    "sort_by_perturbation": _subset._estimate_shape_for_sort_by_perturbation,
    "compress_h5ad": _convert._estimate_shape_for_compress_h5ad,
    "read_10x_h5": _readers._estimate_shape_for_read_10x_h5,
    "infercnv": _estimate_cnv("infercnv"),
    "copykat": _estimate_cnv("copykat"),
}

# Locations that live in the system temp directory rather than next to the
# output file. Anything not listed here is assessed against the output path.
_TEMPDIR_LOCATIONS = {"tempdir"}


def estimate_disk_usage(
    func: str | Callable,
    data: str | Path | AnnData,
    **kwargs,
) -> dict[str, DiskEstimate]:
    """Estimate the disk space a crispyx function will need, before running it.

    This is a standalone, on-demand query -- separate from the automatic
    warning crispyx already emits from inside a real call when its own
    estimate looks tight. Resolvers read only cheap ``obs``/``uns`` metadata
    in backed mode to reproduce the group/batch counts the real function
    would compute in its own preamble; they never read ``X`` in full. The one
    exception is ``format_mismatch_policy="auto"`` (the default) on a source
    stored off the axis the function streams: deciding whether that call
    would write a temporary fast-axis copy means measuring the filesystem, so
    the query makes the same bounded 64 MB probe read of ``X`` the real call
    makes. The measurement is cached per file, so a call made later in the
    same process does not pay for it again and cannot resolve the decision
    differently than this query did.

    Also available as ``cx.tl.estimate_disk_usage`` for Scanpy-style
    namespace discovery (the same pattern as ``compute_overlap``, which is
    both top-level and under ``cx.tl``); the two are the same function and
    always agree.

    Parameters
    ----------
    func
        Either the function's name (e.g. ``"compute_normalized_effects"``,
        ``"t_test"``, ``"convert_to_csc"``; every function that warns about
        disk space has one) or the function object itself
        (e.g. ``crispyx.t_test``). Both are accepted: the string form is the
        primary interface, and accepting the callable too costs one
        ``getattr`` while removing a class of typo'd-string bugs.
    data
        Path to an h5ad file, or a backed/wrapped AnnData -- same meaning as
        every other crispyx function's ``data`` parameter.
    **kwargs
        The subset of the target function's keyword arguments that affect
        group/shape counts (e.g. ``perturbation_column``, ``control_label``,
        ``batch_column``, ``groupby``, ``perturbations``, ``min_cells``).
        ``format_mismatch_policy`` matters too, as do ``chunk_size`` and
        ``memory_limit_gb`` through it: those two set how many chunks the run
        streams, which is what decides whether it converts the source and so
        whether ``"scratch"`` appears at all. Pass the ones you will pass to
        the real call; omitted, they resolve the way the real call resolves
        them.
        Keywords that genuinely cannot change the estimate (``verbose``,
        ``n_jobs``, ...) are accepted and ignored.

    Returns
    -------
    dict[str, DiskEstimate]
        Keyed by filesystem location -- ``"tempdir"`` for disk-backed
        intermediate accumulators in ``$TMPDIR``, ``"output"`` for the final
        result file, and ``"scratch"`` for the temporary fast-axis copy a
        ``format_mismatch_policy="convert"`` call writes beside the output.
        Not every function uses all of them; a conversion function like
        ``convert_to_csc`` only has ``"output"``. ``"output"`` and
        ``"scratch"`` are assessed where the target function would write:
        pass the same ``output_path`` you will pass to it; without one, the
        source file's directory.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.estimate_disk_usage(
    ...     "compute_normalized_effects", "screen.h5ad",
    ...     perturbation_column="guide_target", batch_column="gem_group",
    ... )
    {'tempdir': ..., 'output': ...}
    """
    name = getattr(func, "__name__", func)
    try:
        resolver = _RESOLVERS[name]
    except KeyError:
        raise ValueError(
            f"No disk-usage estimator registered for {name!r}. Supported: "
            f"{sorted(_RESOLVERS)}"
        ) from None

    path = resolve_data_path(data)
    required_by_location = resolver(path, **kwargs)
    # Same resolution the target functions apply to their own output (the
    # suffix only affects the filename, never the directory).
    output_parent = resolve_output_path(
        path, suffix="estimate",
        output_path=kwargs.get("output_path"),
        data_name=kwargs.get("data_name"),
    ).parent
    return {
        location: assess_bytes(
            required_bytes,
            # where the call's scratch file would go (crispyx.io.files.scratch)
            _scratch_root(required_bytes, output_parent) if location in _TEMPDIR_LOCATIONS else output_parent,
        )
        for location, required_bytes in required_by_location.items()
    }


__all__ = ["estimate_disk_usage"]
