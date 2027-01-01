API reference
=============

.. code-block:: python

   import crispyx as cx

crispyx follows Scanpy's layout: ``cx.pp`` (preprocessing), ``cx.pb``
(pseudo-bulk), ``cx.tl`` (tools) and ``cx.pl`` (plotting), with the readers,
the tests and the result classes at the top level. A namespace entry is also
importable from the top level, under the name given on its page
(``cx.pp.filter_cells`` is ``cx.filter_cells_by_gene_count``). Functions take
a path to an ``.h5ad`` file or an AnnData (:doc:`data_preparation`).

.. currentmodule:: crispyx

Reading and writing files
-------------------------

.. autosummary::
   :nosignatures:
   :toctree: generated/

   read_h5ad_ondisk
   read_backed
   AnnData
   read_10x_h5
   read_10x_mtx
   read_mtx
   read_csv
   read_text
   H5adWriter
   load_obs
   load_var
   write_obs
   write_obs_columns
   write_var
   write_var_columns
   rename_obs_categories
   write_filtered_subset
   compress_h5ad
   resolve_data_path
   ensure_gene_symbol_column

Preprocessing: ``pp``
---------------------

Checks and metadata
~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.check_data
   raise_on_errors
   Issue
   infer_columns
   detect_perturbation_column
   detect_gene_symbol_column
   standardise_gene_names
   normalise_perturbation_labels

Quality control
~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.calculate_qc_metrics
   pp.mad_outliers
   pp.scrublet
   pp.scrub_multiplets
   pp.filter_cells
   pp.filter_genes
   pp.filter_perturbations
   pp.qc_summary
   quality_control_summary
   pp.compare_controls
   pp.control_guide_correlation
   pp.assign_guides

Counts, normalisation and genes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.normalize_total_log1p
   pp.downsample_counts
   pp.recover_counts
   pp.collapse_genes
   pp.highly_variable_genes
   pp.subsample
   pp.genomic_position_from_gtf

Formats and files
~~~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.convert_to_csc
   pp.convert_to_csr
   pp.concat_h5ad

Embeddings
~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.pca
   pp.neighbors
   pp.harmony_integrate

Pseudo-bulk: ``pb``
-------------------

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pb.aggregate
   pb.effects
   pb.normalized_effects

Tools: ``tl``
-------------

Differential expression
~~~~~~~~~~~~~~~~~~~~~~~

A test reloads its existing output instead of rerunning when it was computed
from the same input and arguments; ``force=True`` recomputes
(:ref:`auto-reload`).

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.rank_genes_groups
   t_test
   wilcoxon_test
   nb_glm_test
   tl.nb_offset_test
   tl.shrink_lfc
   tl.shrink_lfc_arrays
   RankGenesGroupsResult
   ShrunkLFC
   tl.compute_overlap
   OverlapResult

Covariate-adjusted effects and batch statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.residual_effects
   tl.batch_process
   BatchReducer
   BatchStatistic

Embeddings and clusters
~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.umap
   tl.ingest
   tl.leiden

Cell types, gene-set scores and programmes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CellTypist's training and annotation (Domínguez Conde et al., Science 2022;
`github.com/Teichlab/celltypist <https://github.com/Teichlab/celltypist>`_),
reimplemented from CellTypist 1.7.1 and fitted on the sparse matrix in
parallel. crispyx is independent of the CellTypist authors and bundles none of
their models; it reads their published ``.pkl`` models without running the
pickle (:meth:`LogisticClassifier.from_celltypist`). A tree of classifiers
annotates several levels, the coarse call gating the fine one, and
``celltypist_refit`` refits a model on a few cells of a new study from where
it stands: both are crispyx additions. The :doc:`notebooks/cell_type_annotation`
tutorial runs each of these.

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.celltypist
   tl.celltypist_refit
   LogisticClassifier
   HierarchicalClassifier
   tl.score_genes
   tl.score_genes_cell_cycle
   cell_cycle_genes
   tl.nmf_programs
   tl.meta_programs

Copy number
~~~~~~~~~~~

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.infercnv
   tl.copykat
   tl.cnv_summary

Disk and memory
~~~~~~~~~~~~~~~

How much a call will write, before it runs (:ref:`disk-space`), and memory
freed outside crispyx's passes handed back to the system
(:ref:`memory-model`).

.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.estimate_disk_usage
   release_freed_memory

Plotting: ``pl``
----------------

.. autosummary::
   :nosignatures:
   :toctree: generated/

   pl.rank_genes_groups
   pl.rank_genes_groups_df
   pl.materialize_rank_genes_groups
   pl.volcano
   pl.ma
   pl.top_genes_bar
   pl.qc_perturbation_counts
   pl.qc_summary
   pl.control_guide_correlation
   pl.pca
   pl.pca_variance_ratio
   pl.pca_loadings
   pl.umap
   pl.dotplot
   pl.violin
   pl.chromosome_heatmap
   pl.overlap_heatmap

Profiling
---------

.. autosummary::
   :nosignatures:
   :toctree: generated/

   Profiler
   MemoryProfiler
   TimingProfiler
   plot_benchmark_comparison

Model fitting
-------------

Batched IRLS for negative binomial and Poisson GLMs, which the tests above
use. :class:`~crispyx.de.glm.NBGLMBatchFitter` fits any dense design;
:class:`~crispyx.de.glm.StructuredGLMBatchFitter` uses the block structure of a
``[covariates | one-hot groups]`` design, the shape of every perturbation
screen; :func:`~crispyx.de.glm.fit_nb_glm_batch_auto` chooses between them.
DESeq2's Wald test of one perturbation against the controls, as
``nb_glm_test`` runs it, is :func:`~crispyx.de.glm.fit_two_group_deseq2`
(against a :func:`~crispyx.de.glm.summarize_controls` summary), and
:func:`~crispyx.de.glm.fit_glm_deseq2` fits any design on the cells.

.. autosummary::
   :nosignatures:
   :toctree: generated/

   de.glm.NBGLMBatchFitter
   de.glm.StructuredGLMBatchFitter
   de.glm.fit_nb_glm_batch_auto
   de.glm.fit_two_group_deseq2
   de.glm.summarize_controls
   de.glm.fit_glm_deseq2
