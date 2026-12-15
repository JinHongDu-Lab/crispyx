# crispyx

[![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/crispyx?label=pypi&color=orange)](https://pypi.org/project/crispyx)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/crispyx?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=BRIGHTGREEN&left_text=downloads)](https://pepy.tech/project/crispyx)
[![Tests](https://github.com/jinhongdu-lab/crispyx/actions/workflows/tests.yml/badge.svg)](https://github.com/jinhongdu-lab/crispyx/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/crispyx/badge/?version=latest)](https://crispyx.readthedocs.io/en/latest/)

## Motivation

Genome-wide CRISPR screens routinely produce datasets with hundreds of thousands of cells and tens of thousands of genes. Standard single-cell analysis toolkits (Scanpy, Pertpy) load the entire count matrix into memory, requiring large RAM allocations and often making routine workflows impractical on laptops or shared compute nodes.

**crispyx** runs quality control, normalisation, pseudo-bulk aggregation, differential expression (t-test, Wilcoxon, NB-GLM with covariates, covariate-adjusted residual effects), control checks and PCA/KNN on screens, and the classical analysis of multi-sample single-cell datasets (QC, doublets, clusters, markers, gene-set scores, copy number), stored on disk, streaming from `.h5ad` files with a peak memory you can predict from the file's shape, so that million-cell screens run on a laptop or a cluster node. Each function's peak, and what in it still grows with the screen, is in the [memory model](https://crispyx.readthedocs.io/en/latest/large_data.html#memory-model). The API mirrors Scanpy. Counts delivered as a Cell Ranger HDF5 file, a MatrixMarket folder (`matrix.mtx` with barcodes and features) or a text table are converted to `.h5ad` the same way, a block at a time. crispyx does not read sequencing reads, and it does not replace Scanpy for what it does not stream (integration across samples, trajectories).

**Documentation:** [crispyx.readthedocs.io](https://crispyx.readthedocs.io/en/latest/) — [installation](https://crispyx.readthedocs.io/en/latest/installation.html), [quick start](https://crispyx.readthedocs.io/en/latest/quickstart.html), [tutorials](https://crispyx.readthedocs.io/en/latest/notebooks/basics_1_data.html) and [API reference](https://crispyx.readthedocs.io/en/latest/api.html).

## Installation

```bash
pip install crispyx
```

For development (editable install with all extras):

```bash
git clone https://github.com/jinhongdu-lab/crispyx.git
cd crispyx
pip install -e ".[test,benchmark,docs]"
```

crispyx supports Python 3.11–3.13 and is compatible with recent releases of the
scientific stack, including `anndata >= 0.13` and `pandas >= 3.0` (where string
metadata is stored on disk using the nullable-string encoding).

## Quick start

From a clone of the repository, on the small screen in `data/`:

<!-- test: run -->
```python
import crispyx as cx

# Filter cells, perturbations and genes; the filtered counts are written to disk
counts = cx.pp.qc_summary(
    "data/Adamson_subset.h5ad",
    perturbation_column="perturbation",
    min_genes=1000,
    min_cells_per_perturbation=50,
    min_cells_per_gene=100,
    output_path="results/counts.h5ad",
)

# Normalise and log-transform, streaming from the file
log1p = cx.pp.normalize_total_log1p(counts, "results/log1p.h5ad")

# Test each perturbation against the control cells
result = cx.tl.rank_genes_groups(
    log1p,
    groupby="perturbation",
    reference="control",
    method="wilcoxon",  # or "t-test"; method="nb_glm" takes the counts
    output_path="results/wilcoxon.h5ad",
)
print(cx.pl.rank_genes_groups_df(result, group="AARS", n_genes=5))
```

Each step reads its input from disk a chunk at a time and writes its output to the path given (without one, beside the input, named from it); scratch files go to the temporary directory (`$TMPDIR`) when it is on disk with room, else beside the output, and are removed when the call ends.

If the counts are not an `.h5ad` file yet, convert them first; neither reader holds the matrix in memory, and both reuse their output when called again:

```python
# a folder with matrix.mtx, barcodes.tsv and features.tsv (each plain or .gz)
counts = cx.read_10x_mtx("data/filtered_feature_bc_matrix", output_path="data/counts.h5ad")

# a text table with genes as rows (.gz and .bz2 are read as they are)
counts = cx.read_csv("data/counts.csv.gz", output_path="data/counts.h5ad", transpose=True)
```

For the full workflow (normalisation, PCA, pseudo-bulk, NB-GLM, LFC shrinkage, plotting, data preparation utilities), see the [Quick start](https://crispyx.readthedocs.io/en/latest/quickstart.html), which links each step's guide page, and the three basic tutorials, starting with [reading and preparing data](https://crispyx.readthedocs.io/en/latest/notebooks/basics_1_data.html), which run or name every function on a small dataset. [Covariate adjustment](https://crispyx.readthedocs.io/en/latest/covariate_adjustment.html) compares the ways to adjust for batches, donors and lines.

## Features

- **Input formats** – `.h5ad` files, read from disk in blocks; 10x HDF5 files (`cx.read_10x_h5`, Cell Ranger 2 and later); MatrixMarket folders and files (`cx.read_10x_mtx`, `cx.read_mtx`, with Scanpy's names and defaults, entries in any order, feature tables with one to three columns) and text tables (`cx.read_csv`, `cx.read_text`), each streamed into an `.h5ad` file under `memory_limit_gb`; cells made in batches written as they come (`cx.H5adWriter`)
- **Streaming QC & preprocessing** – Filter cells, perturbations, and genes; normalise and log-transform; select highly variable genes (`seurat_v3`/`mean_dispersion`, control-cells-only by default); CSC-aware streaming with `format_mismatch_policy`; streamed from disk, except that `qc_summary` reads a file into memory when it fits well within the memory budget
- **Subsampling & downsampling** – Stratified or cluster-sampled cell subsampling (`cx.pp.subsample`, exact count or proportion per stratum, drop or keep small groups) and dependency-free per-cell count thinning (`cx.pp.downsample_counts`, the streaming equivalent of `scanpy.pp.downsample_counts`) for aligning dataset scale and sequencing depth before comparing screens
- **Pseudo-bulk aggregation** – Absolute profiles over multiple grouping columns (for example, perturbation × batch), strict count sums or mean log1p expression, optional deterministic bootstrap sampling, per-cell count thinning in the same pass (`counts_per_cell`), cell and gene masks without a subset file, and explicit within-batch effect calculation
- **Differential expression** – t-test, Wilcoxon rank-sum (including batch-stratified / van Elteren test via `batch_column`), negative binomial GLM with covariates and apeGLM LFC shrinkage, and a fixed-offset NB test for many small perturbations against a large, stratified control set (`cx.tl.nb_offset_test`, with a standard error that accounts for cells sharing a guide or donor via `cluster`, and `cell_mask`/`gene_mask` to test part of a file without writing the subset); multi-core support and adaptive memory management; per-condition low-expression filtering to exclude genes that are near-zero in both groups
- **Covariate-adjusted effects** – `cx.tl.residual_effects` (Feng et al., 2026) fits each gene to covariates such as donor, lane or batch on the control cells only, and takes a perturbation's effect as the mean residual of its cells. Unlike the NB GLM, which fits the covariates on counts jointly with each perturbation, the control fit is shared by every perturbation, so a perturbation's own cells cannot shift its covariate adjustment, and all perturbations come from one streaming pass. On a 1.16-million-cell screen it reproduces the published effects and significance calls in under a minute.
- **Storage-format aware** – Gene-streaming functions (`wilcoxon_test`, `batch_process`) can convert a CSR source once to a temporary, memory-bounded CSC copy beside the output instead of re-reading the whole matrix once per gene chunk; `format_mismatch_policy="auto"` (the default) measures the source's read throughput and does so only when the re-reads would really cost more than the conversion, so a small local file is streamed as-is and a large one on a network filesystem is converted; `convert_to_csc`/`convert_to_csr` honour `memory_limit_gb` and preserve the value dtype
- **Dimension reduction** – Streaming PCA (exact from one gene × gene matrix, or incremental) sized from `memory_limit_gb`, its scores written to the file a chunk at a time; KNN and UMAP on the embedding in memory
- **Single-cell analysis** – Per-cell QC metrics, per-sample outlier flags and Scrublet doublets; Leiden clusters and one-vs-rest markers; Harmony batch correction of the stored PCA (`cx.pp.harmony_integrate`), with a second graph, UMAP and clusters kept beside the first (`key_added`); new cells placed on an existing embedding without recomputing it, with labels carried over (`cx.tl.ingest`); gene-set and cell-cycle scores (`cx.tl.score_genes`, Scanpy's scores in two streamed passes); copy-number profiles along the genome (`cx.tl.infercnv`, infercnvpy's method, streamed, per sample with `batch_key`, each reference group held out of its own reference with `holdout_key` as a null for the summaries, with gene positions read from an Ensembl, GENCODE or RefSeq GTF file), segmented profiles and aneuploid cells by CopyKAT's method with known normal cells (`cx.tl.copykat`), per-cluster summaries (`cx.tl.cnv_summary`) and heatmaps (`cx.pl.chromosome_heatmap`)
- **Cell-type annotation** – CellTypist's method (`cx.tl.celltypist`, a reimplementation of its training and annotation): trained on the sparse matrix on all cores, or from a scratch file when the reference exceeds `memory_limit_gb`, with CellTypist's labels and majority voting; CellTypist's published `.pkl` models read without running the pickle; cell types at several levels by a tree of classifiers; a model refitted on a few labelled cells of a new study (`cx.tl.celltypist_refit`); elastic-net and feature-selected models; marker genes by logistic regression (`cx.tl.rank_genes_groups(method="logreg")`)
- **Scanpy-compatible API & plotting** – Familiar `cx.pp`, `cx.pb`, `cx.tl`, and `cx.pl` namespaces; Scanpy-style rank genes plots, volcano, MA, PCA, UMAP, dot and violin plots (reading only the genes and columns drawn), QC summaries, and overlap heatmaps
- **Data preparation utilities** – Edit backed metadata without loading X, writing only the columns that change (`cx.write_obs_columns`, `cx.rename_obs_categories`); normalise perturbation labels and take target genes out of guide names (`target_pattern`); assign guides from guide-capture counts (`cx.pp.assign_guides`); recover integer counts from data published as log1p-normalised values (`cx.pp.recover_counts`); sum the rows of a gene split over several (`cx.pp.collapse_genes`); concatenate multi-file screens; check a file for the mistakes that mislead an analysis (`cx.pp.check_data`); auto-detect metadata columns
- **HPC-ready** – Resume/checkpoint for long-running jobs; configurable `memory_limit_gb`
- **Disk-aware** – Estimates and warns about scratch-disk usage before large writes or CSC/CSR conversions, and `cx.estimate_disk_usage(...)` answers "how much disk will this need?" up front; the memory savings above assume the machine has enough free disk for streaming intermediates and output files

## Performance

Across 12 public CRISPR screens, crispyx completes every dataset where Scanpy, Pertpy/PyDESeq2 and edgeR run out of memory or time, with t-test and Wilcoxon results matching Scanpy to Pearson *r* > 0.999 and NB-GLM statistics agreeing with PyDESeq2 given the same size factors (z correlation 0.997–0.9999):

<p align="center">
  <img src="docs/_static/fig2.png" width="800" alt="Benchmark results across 12 CRISPR screens: (a) dataset sizes, (b) completion status by method, (c) concordance with Scanpy, (d) runtime scaling, (e) peak memory scaling">
</p>

## Running on HPC

crispyx reads its data from disk instead of loading it into memory, so where the files live matters as
much as cores or memory. Clusters usually offer several kinds of storage:

- **A parallel filesystem** (Lustre, GPFS, BeeGFS): large and fast for big sequential reads, but slow for
  small random reads.
- **Node-local disk** (`$TMPDIR` or `/tmp` on the compute node): fast for random access, but visible to
  one node only and usually wiped when the job ends.
- **Home and project directories:** often small and not meant for heavy I/O.

Steps that stream a file chunk by chunk, such as QC, normalisation, `residual_effects` and pseudo-bulk,
run well on a parallel filesystem. Steps that read or write cells and genes in scattered order do not:
sorting cells (`sort_by_perturbation`), converting between CSR and CSC, `nb_glm_test` on a file that is
not sorted by perturbation, and streaming a matrix along the axis it is not stored by. For those, copy
the input to node-local disk, write outputs and temporary files there too (`output_path`, `TMPDIR`),
and copy the results back before the job ends:

```bash
cp /parallel-fs/project/screen.h5ad "$TMPDIR"/
python analysis.py --input "$TMPDIR/screen.h5ad" --output "$TMPDIR/results"
cp -r "$TMPDIR/results" /parallel-fs/project/
```

## Acknowledgements

crispyx builds on the foundational work of [Scanpy](https://scanpy.readthedocs.io/) (Wolf *et al.*, 2018), [Pertpy](https://pertpy.readthedocs.io/), [PyDESeq2](https://pydeseq2.readthedocs.io/) (Muzellec *et al.*, 2023), and [AnnData](https://anndata.readthedocs.io/) (Virshup *et al.*, 2024). We gratefully acknowledge these projects for establishing the single-cell analysis ecosystem in Python; crispyx extends their APIs and algorithmic designs to enable memory-efficient, streaming computation for large-scale CRISPR screen datasets. `residual_effects` implements the covariate-adjusted effect estimator of Feng *et al.* (2026, [doi:10.1016/j.xgen.2025.101076](https://doi.org/10.1016/j.xgen.2025.101076)). `celltypist` reimplements the training and annotation of [CellTypist](https://github.com/Teichlab/celltypist) (Domínguez Conde *et al.*, 2022, [doi:10.1126/science.abl5197](https://doi.org/10.1126/science.abl5197)); crispyx is independent of its authors and bundles none of their models.

## Contributing

Suggestions, bug reports, and contributions are welcome! Please open an [issue](https://github.com/jaydu1/crispyx/issues) or submit a pull request.

## License

crispyx is released under a [Modified MIT License](LICENSE).
If you use crispyx in research, please cite it — see [CITATION.cff](CITATION.cff).
