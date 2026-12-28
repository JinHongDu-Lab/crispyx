"""QC thresholds the benchmarks take from each dataset's own distribution."""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import scipy.sparse as sp

from crispyx.io.stream import calculate_optimal_chunk_size, read_matrix_rows

logger = logging.getLogger(__name__)


def calculate_adaptive_qc_thresholds(
    adata: ad.AnnData,
    perturbation_column: str,
    mode: str = "conservative",
    sample_size: int = 10000,
    chunk_size: int | None = None,
) -> dict:
    """Calculate adaptive QC thresholds based on data distribution.
    
    Uses percentile-based approach to determine appropriate QC parameters
    that retain most of the data while filtering outliers.
    
    Parameters
    ----------
    adata
        AnnData object (can be backed).
    perturbation_column
        Column in adata.obs containing perturbation labels.
    mode
        'conservative' (10th percentile, retains ~90%) or 
        'aggressive' (5th percentile, retains ~95%).
    sample_size
        Maximum number of cells to sample for gene expression analysis.
    chunk_size
        Optional fixed chunk size to use. If None, calculated adaptively.
    
    Returns
    -------
    dict
        Dictionary with keys: min_genes, min_cells_per_perturbation,
        min_cells_per_gene, chunk_size.
    
    Examples
    --------
    >>> adata = ad.read_h5ad("data.h5ad", backed='r')
    >>> thresholds = calculate_adaptive_qc_thresholds(adata, "perturbation")
    >>> adata.file.close()
    """
    percentile = 10.0 if mode == "conservative" else 5.0
    
    # Analyze perturbation sizes
    if perturbation_column not in adata.obs.columns:
        raise KeyError(
            f"Perturbation column '{perturbation_column}' not found in adata.obs. "
            f"Available columns: {list(adata.obs.columns)}"
        )
    
    pert_counts = adata.obs[perturbation_column].value_counts()
    p_percentile = pert_counts.quantile(percentile / 100.0)
    min_cells_per_pert = int(max(5, min(50, p_percentile)))
    
    # Analyze gene expression (sample if dataset is large)
    n_sample = min(sample_size, adata.n_obs)
    if n_sample < adata.n_obs:
        sample_idx = np.random.choice(adata.n_obs, n_sample, replace=False)
        sample_idx = np.sort(sample_idx)  # Sort for efficient backed access
    else:
        sample_idx = None
    
    # Calculate cells per gene and genes per cell efficiently
    # Use chunked processing to handle backed datasets
    cells_per_gene = np.zeros(adata.n_vars, dtype=np.int64)
    genes_per_cell = np.zeros(n_sample if sample_idx is not None else adata.n_obs, dtype=np.int64)
    
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(adata.n_obs, adata.n_vars)
    cell_idx = 0
    
    for chunk_start in range(0, adata.n_obs, chunk_size):
        chunk_end = min(chunk_start + chunk_size, adata.n_obs)
        
        # Get the chunk indices
        if sample_idx is not None:
            # Get indices that fall in this chunk
            mask = (sample_idx >= chunk_start) & (sample_idx < chunk_end)
            if not mask.any():
                continue
            chunk_indices = sample_idx[mask] - chunk_start
            X_chunk = read_matrix_rows(adata.X, slice(chunk_start, chunk_end))[chunk_indices]
        else:
            X_chunk = read_matrix_rows(adata.X, slice(chunk_start, chunk_end))
        
        # Process chunk (works with both sparse and dense)
        if sp.issparse(X_chunk):
            # Count non-zeros per gene (column)
            cells_per_gene += np.asarray(np.diff(X_chunk.tocsc().indptr))
            # Count non-zeros per cell (row)
            chunk_genes_per_cell = np.asarray(np.diff(X_chunk.tocsr().indptr))
        else:
            # Dense matrix
            X_chunk_bool = X_chunk > 0
            cells_per_gene += np.asarray(X_chunk_bool.sum(axis=0)).ravel()
            chunk_genes_per_cell = np.asarray(X_chunk_bool.sum(axis=1)).ravel()
        
        # Store genes per cell for this chunk
        n_cells_in_chunk = chunk_genes_per_cell.shape[0]
        genes_per_cell[cell_idx:cell_idx + n_cells_in_chunk] = chunk_genes_per_cell
        cell_idx += n_cells_in_chunk
    
    # Trim genes_per_cell if we didn't fill it completely
    genes_per_cell = genes_per_cell[:cell_idx]
    
    # Calculate thresholds from the collected statistics
    gene_percentile = np.percentile(cells_per_gene, percentile)
    min_cells_per_gene = int(max(5, min(100, gene_percentile)))
    
    median_genes = int(np.median(genes_per_cell))
    min_genes = max(5, min(50, median_genes // 10))  # 10% of median
    
    # Calculate optimal chunk size if not provided
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(adata.n_obs, adata.n_vars)
    
    thresholds = {
        "min_genes": min_genes,
        "min_cells_per_perturbation": min_cells_per_pert,
        "min_cells_per_gene": min_cells_per_gene,
        "chunk_size": chunk_size,
    }
    
    logger.info(
        f"Adaptive QC thresholds ({mode} mode):\n"
        f"  - min_genes: {min_genes}\n"
        f"  - min_cells_per_perturbation: {min_cells_per_pert} "
        f"({percentile}th percentile: {p_percentile:.1f})\n"
        f"  - min_cells_per_gene: {min_cells_per_gene} "
        f"({percentile}th percentile: {gene_percentile:.1f})\n"
        f"  - chunk_size: {chunk_size}"
    )
    
    return thresholds
