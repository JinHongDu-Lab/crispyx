# crispyx

[![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/crispyx?label=pypi&color=orange)](https://pypi.org/project/crispyx)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/crispyx?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=BRIGHTGREEN&left_text=downloads)](https://pepy.tech/project/crispyx)
[![Tests](https://github.com/jinhongdu-lab/crispyx/actions/workflows/tests.yml/badge.svg)](https://github.com/jinhongdu-lab/crispyx/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/crispyx/badge/?version=latest)](https://crispyx.readthedocs.io/en/latest/)

crispyx analyses CRISPR screens, and other single-cell datasets too large for memory, straight from `.h5ad` files on disk. Each step streams the file a chunk at a time, with a peak memory you can predict from its shape, so a million-cell screen runs on a laptop or a cluster node. The API mirrors Scanpy's (`cx.pp`, `cx.pb`, `cx.tl`, `cx.pl`).

Scanpy and Pertpy load the whole count matrix into memory, which for a genome-wide screen means tens to hundreds of GB. crispyx holds a chunk of cells or genes instead; each function's peak, and what in it still grows with the screen, is in the [memory model](https://crispyx.readthedocs.io/en/latest/large_data.html#memory-model). It does not read sequencing reads, and it does not replace Scanpy for what it does not stream (integration across samples, trajectories).

**Documentation:** [crispyx.readthedocs.io](https://crispyx.readthedocs.io/en/latest/): [installation](https://crispyx.readthedocs.io/en/latest/installation.html), [quick start](https://crispyx.readthedocs.io/en/latest/quickstart.html), [tutorials](https://crispyx.readthedocs.io/en/latest/notebooks/basics_1_data.html) and [API reference](https://crispyx.readthedocs.io/en/latest/api.html).

## Installation

```bash
pip install crispyx
```

crispyx supports Python 3.11–3.13. For development, an editable install with every extra:

```bash
git clone https://github.com/jinhongdu-lab/crispyx.git
cd crispyx
pip install -e ".[test,benchmark,docs]"
```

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

The [quick start](https://crispyx.readthedocs.io/en/latest/quickstart.html) goes on to PCA, pseudo-bulk, NB-GLM and plots, and links each step's guide; the three basic tutorials, starting with [reading and preparing data](https://crispyx.readthedocs.io/en/latest/notebooks/basics_1_data.html), run or name every function on a small dataset.

## What it does

| Task | Functions | Guide |
|---|---|---|
| Read counts into `.h5ad` | `read_10x_h5`, `read_10x_mtx`, `read_mtx`, `read_csv`, `H5adWriter` | [Data preparation](https://crispyx.readthedocs.io/en/latest/data_preparation.html) |
| Check and prepare a screen | `pp.check_data`, `pp.assign_guides`, `pp.recover_counts`, `pp.collapse_genes`, `pp.concat_h5ad` | [Data preparation](https://crispyx.readthedocs.io/en/latest/data_preparation.html) |
| Quality control and normalisation | `pp.qc_summary`, `pp.normalize_total_log1p`, `pp.highly_variable_genes`, `pp.subsample`, `pp.downsample_counts` | [Quality control](https://crispyx.readthedocs.io/en/latest/quality_control.html) |
| Differential expression | `tl.rank_genes_groups`, `t_test`, `wilcoxon_test`, `nb_glm_test`, `tl.nb_offset_test`, `tl.shrink_lfc` | [Differential expression](https://crispyx.readthedocs.io/en/latest/differential_expression.html) |
| Effects adjusted for donor, lane or batch | `tl.residual_effects`, `wilcoxon_test(batch_column=...)`, `nb_glm_test(covariates=...)` | [Covariate adjustment](https://crispyx.readthedocs.io/en/latest/covariate_adjustment.html) |
| Pseudo-bulk profiles and effects | `pb.aggregate`, `pb.effects`, `pb.normalized_effects` | [Pseudo-bulk](https://crispyx.readthedocs.io/en/latest/pseudobulk.html) |
| Control checks | `pp.compare_controls`, `pp.control_guide_correlation` | [Control checks](https://crispyx.readthedocs.io/en/latest/notebooks/control_checks.html) |
| Embeddings, clusters and integration | `pp.pca`, `pp.neighbors`, `tl.umap`, `tl.leiden`, `pp.harmony_integrate`, `tl.ingest` | [QC and embedding](https://crispyx.readthedocs.io/en/latest/notebooks/basics_2_qc_embedding.html) |
| Cell types, doublets, scores and copy number | `tl.celltypist`, `pp.scrublet`, `pp.scrub_multiplets`, `tl.score_genes`, `tl.infercnv`, `tl.copykat` | [Cell-type annotation](https://crispyx.readthedocs.io/en/latest/notebooks/cell_type_annotation.html) |
| Memory, disk and clusters | `memory_limit_gb`, `estimate_disk_usage`, resumable runs | [Working with large data](https://crispyx.readthedocs.io/en/latest/large_data.html), [Disk use and drive wear](https://crispyx.readthedocs.io/en/latest/disk_use.html) |

Each has Scanpy-style plots in `cx.pl` (volcano, MA, dot and violin plots, embeddings, QC), which read only the genes and columns they draw.

## Performance

Across 12 public CRISPR screens, crispyx completes every dataset where Scanpy, Pertpy/PyDESeq2 and edgeR run out of memory or time, with t-test and Wilcoxon results matching Scanpy to Pearson *r* > 0.999 and NB-GLM statistics agreeing with PyDESeq2 given the same size factors (z correlation 0.997–0.9999):

<p align="center">
  <img src="docs/_static/fig2.png" width="800" alt="Benchmark results across 12 CRISPR screens: (a) dataset sizes, (b) completion status by method, (c) concordance with Scanpy, (d) runtime scaling, (e) peak memory scaling">
</p>

## Acknowledgements

crispyx builds on the foundational work of [Scanpy](https://scanpy.readthedocs.io/) (Wolf *et al.*, 2018), [Pertpy](https://pertpy.readthedocs.io/), [PyDESeq2](https://pydeseq2.readthedocs.io/) (Muzellec *et al.*, 2023), and [AnnData](https://anndata.readthedocs.io/) (Virshup *et al.*, 2024). We gratefully acknowledge these projects for establishing the single-cell analysis ecosystem in Python; crispyx extends their APIs and algorithmic designs to enable memory-efficient, streaming computation for large-scale CRISPR screen datasets. `residual_effects` implements the covariate-adjusted effect estimator of Feng *et al.* (2026, [doi:10.1016/j.xgen.2025.101076](https://doi.org/10.1016/j.xgen.2025.101076)). `celltypist` reimplements the training and annotation of [CellTypist](https://github.com/Teichlab/celltypist) (Domínguez Conde *et al.*, 2022, [doi:10.1126/science.abl5197](https://doi.org/10.1126/science.abl5197)); crispyx is independent of its authors and bundles none of their models.

## Contributing

Suggestions, bug reports, and contributions are welcome! Please open an [issue](https://github.com/jinhongdu-lab/crispyx/issues) or a pull request; the [contributing guide](https://crispyx.readthedocs.io/en/latest/contributing.html) says how to set up and test a change.

## License

crispyx is released under a [Modified MIT License](LICENSE).
If you use crispyx in research, please cite it — see [CITATION.cff](CITATION.cff).
