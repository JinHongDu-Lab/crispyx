API reference
=============

crispyx exposes a Scanpy-style API through four namespace singletons:

* ``cx.pp`` — Preprocessing (QC, normalisation, HVG selection, PCA, neighbours, format conversion)
* ``cx.pb`` — Pseudo-bulk aggregation
* ``cx.tl`` — Tools (differential expression, LFC shrinkage, overlap analysis, clusters, gene-set scores, expression programmes, copy number)
* ``cx.pl`` — Plotting

Most functions also accept file paths or backed AnnData objects directly.

Namespace API
-------------

Preprocessing (``cx.pp``)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: crispyx._namespaces._PreprocessingNamespace
   :members:
   :undoc-members:

Pseudo-bulk (``cx.pb``)
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: crispyx._namespaces._PseudobulkNamespace
   :members:
   :undoc-members:

Tools (``cx.tl``)
~~~~~~~~~~~~~~~~~~

.. autoclass:: crispyx._namespaces._ToolsNamespace
   :members:
   :undoc-members:

Plotting (``cx.pl``)
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: crispyx._namespaces._PlottingNamespace
   :members:
   :undoc-members:


Module Reference
----------------

The sections below document the underlying modules used by the namespace
API.  These are useful for advanced usage or for understanding parameter
details.

Reading and writing files
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.io.readers
   :members:
   :show-inheritance:
   :noindex:

.. automodule:: crispyx.io.backed
   :members:
   :show-inheritance:
   :noindex:

.. automodule:: crispyx.io.h5
   :members:
   :noindex:

.. automodule:: crispyx.io.subset
   :members:
   :noindex:

.. automodule:: crispyx.io.convert
   :members:
   :noindex:

Normalisation and metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.preprocessing.normalize
   :members:
   :noindex:

.. automodule:: crispyx.preprocessing.metadata
   :members:
   :noindex:

Disk-usage estimation
~~~~~~~~~~~~~~~~~~~~~

crispyx automatically warns -- without blocking the call -- when a
streaming write's disk footprint looks large relative to free space. To
check usage *before* committing to a run, call ``estimate_disk_usage`` with
the function you intend to run, its input file, and the same keyword
arguments you plan to pass. Also available as ``cx.tl.estimate_disk_usage``
(see the Tools namespace above). See :ref:`disk-space`
for the full explanation and a worked example.

.. autofunction:: crispyx.estimate_disk_usage

Returning freed memory
~~~~~~~~~~~~~~~~~~~~~~

crispyx's streaming passes hand the memory they free back to the system as
they run (:ref:`memory-model`). For memory freed outside them, e.g. by
figures closed in a loop over samples, call ``release_freed_memory``.

.. autofunction:: crispyx.release_freed_memory

Quality control
~~~~~~~~~~~~~~~

.. automodule:: crispyx.preprocessing.qc
   :members:
   :undoc-members:
   :show-inheritance:

Subsampling
~~~~~~~~~~~

.. automodule:: crispyx.preprocessing.sample
   :members:
   :undoc-members:
   :show-inheritance:

Pseudo-bulk aggregation
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.effects.pseudobulk
   :members:
   :undoc-members:
   :show-inheritance:

Generic batch statistics
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.effects.batch
   :members:
   :undoc-members:
   :show-inheritance:

Differential expression
~~~~~~~~~~~~~~~~~~~~~~~

The DE functions reload an existing output ``.h5ad`` instead of
rerunning when it was computed from the same input and arguments; pass
``force=True`` to recompute.  See :ref:`auto-reload`.

.. automodule:: crispyx.de.methods
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: crispyx.de.overlap
   :members:

Covariate-adjusted effects
~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~crispyx.effects.residual.residual_effects` fits each gene's ``log1p(CP10k)``
expression on covariates (lane, donor, depth, mitochondrial share, ...) over
the control cells and reports each perturbation's mean residual, in one
streaming pass over the counts.

.. automodule:: crispyx.effects.residual
   :members: residual_effects
   :show-inheritance:

GLM fitting
~~~~~~~~~~~

Batched IRLS for negative binomial and Poisson GLMs.
:class:`~crispyx.de.glm.NBGLMBatchFitter` fits an arbitrary dense design;
:class:`~crispyx.de.glm.StructuredGLMBatchFitter` exploits the block structure of
a ``[covariates | one-hot groups]`` design, which is the shape of every
perturbation screen and of any design carrying a many-level categorical
covariate.  :func:`~crispyx.de.glm.fit_nb_glm_batch_auto` chooses between them.
DESeq2's Wald test of one perturbation against the controls, as ``nb_glm_test``
runs it, is :func:`~crispyx.de.glm.fit_two_group_deseq2` (against a
:func:`~crispyx.de.glm.summarize_controls` summary) and
:func:`~crispyx.de.glm.fit_glm_deseq2` (any design, on the cells).

.. automodule:: crispyx.de.glm
   :members:
   :undoc-members:
   :show-inheritance:

Highly variable genes
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.preprocessing.hvg
   :members:
   :undoc-members:
   :show-inheritance:

Dimension reduction
~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.preprocessing.embedding
   :members:
   :undoc-members:
   :show-inheritance:

Gene-set scores
~~~~~~~~~~~~~~~

.. automodule:: crispyx.singlecell.score
   :members: score_genes, score_genes_cell_cycle, cell_cycle_genes
   :show-inheritance:

Cell-type annotation
~~~~~~~~~~~~~~~~~~~~

CellTypist's training and annotation (Domínguez Conde et al., Science 2022;
`github.com/Teichlab/celltypist <https://github.com/Teichlab/celltypist>`_),
reimplemented from CellTypist 1.7.1 and fitted on the sparse matrix in
parallel. crispyx is independent of the CellTypist authors and bundles none
of their models; it reads their published ``.pkl`` models without running the
pickle (:meth:`~crispyx.de.logistic.LogisticClassifier.from_celltypist`). Cell
types at several levels are annotated by a tree of classifiers, the coarse
call gating the fine one; a model is refitted on a few cells of a new study
from where it stands (:func:`~crispyx.singlecell.classify.refit`). Both are crispyx
additions (CellTypist trains one flat model per level, from scratch). The
:doc:`notebooks/cell_type_annotation` tutorial runs each of these.

.. automodule:: crispyx.singlecell.classify
   :members: celltypist, refit, HierarchicalClassifier
   :show-inheritance:

.. autoclass:: crispyx.de.logistic.LogisticClassifier
   :members:

Expression programmes
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: crispyx.singlecell.programs
   :members: nmf_programs, meta_programs
   :show-inheritance:

Copy number
~~~~~~~~~~~

.. automodule:: crispyx.singlecell.cnv
   :members: genomic_position_from_gtf, infercnv, cnv_summary, copykat
   :show-inheritance:

Plotting
~~~~~~~~

.. automodule:: crispyx.plotting
   :members:
   :undoc-members:
   :show-inheritance:

Profiling
~~~~~~~~~

.. automodule:: crispyx.profiling
   :members:
   :undoc-members:
   :show-inheritance:
