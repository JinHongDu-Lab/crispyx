crispyx
=======

.. image:: https://img.shields.io/pypi/v/crispyx?label=pypi&color=orange
   :target: https://pypi.org/project/crispyx
   :alt: PyPI

.. image:: https://img.shields.io/badge/python-3.11+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python 3.11+

.. image:: https://img.shields.io/badge/License-Modified%20MIT-yellow.svg
   :target: https://github.com/jinhongdu-lab/crispyx/blob/main/LICENSE
   :alt: License: Modified MIT

Genome-wide CRISPR screens routinely produce datasets with hundreds of thousands
of cells and tens of thousands of genes. Standard single-cell toolkits load the
entire count matrix into memory, which can require 30–100+ GB of RAM. **crispyx**
streams data directly from on-disk AnnData ``.h5ad`` files (and converts
MatrixMarket folders and text tables of counts to one, also streamed) so that quality
control, normalisation, pseudo-bulk aggregation, and differential expression all
run without materialising the full matrix — even the largest screens can be
processed with modest resources. These memory savings assume sufficient free
disk space for streaming intermediates and the final output file; see
:ref:`disk-space` for what to expect and how to estimate
usage before running.

The API mirrors Scanpy (``cx.pp``, ``cx.pb``, ``cx.tl``, ``cx.pl``) so existing
workflows can migrate with minimal changes. The three basic tutorials, starting with
:doc:`notebooks/basics_1_data`, run or name every function on a small dataset.

Key features
------------

- **Input formats** — ``.h5ad`` files, and MatrixMarket folders or text
  tables streamed into one (:doc:`data_preparation`)
- **Streaming QC & preprocessing** — filter and normalise by streaming
  from disk (``qc_summary`` reads a small file into memory)
- **Data preparation** — normalise labels and take targets out of guide
  names, assign guides, recover counts from log1p data, collapse genes split
  over several rows, concatenate multi-file screens, and check a file before
  analysis
- **Pseudo-bulk aggregation** — average log expression and pseudo-bulk
  count matrices
- **Differential expression** — t-test, Wilcoxon, NB-GLM (DESeq2 per
  comparison) with apeGLM LFC shrinkage, and a fixed-offset NB test for many
  small perturbations against a stratified control set
- **Control checks** — do the control guides agree, and may cells without a
  detected guide join them?
- **Dimension reduction** — streaming PCA sized from ``memory_limit_gb``;
  KNN and UMAP on the embedding
- **Cell-type annotation** — CellTypist's method, trained on the sparse
  matrix in parallel or from disk; its published models; hierarchies of
  types; a model refitted on a few labelled cells of a new study
- **Scanpy-compatible API** — familiar namespaces and plotting helpers
- **HPC-ready** — resume/checkpoint, configurable memory limits, Docker
  and Singularity
- **Disk-aware** — warns before large writes or CSC/CSR conversions run low
  on scratch disk; ``cx.estimate_disk_usage(...)`` checks usage up front

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart
   notebooks/basics_1_data
   notebooks/basics_2_qc_embedding
   notebooks/basics_3_effects_tests

.. toctree::
   :maxdepth: 2
   :caption: User guide

   data_preparation
   quality_control
   pseudobulk
   differential_expression
   nb_glm
   covariate_adjustment
   large_data
   disk_use

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   notebooks/control_checks
   notebooks/size_factor_comparison
   notebooks/residual_effects_genomewide_zhu
   notebooks/residual_effects_targeted_feng
   notebooks/stratified_wilcoxon_tutorial
   notebooks/batch_statistics_tutorial
   notebooks/cell_type_annotation

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   comparison
   faq

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   changelog
