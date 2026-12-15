Quick start
===========

crispyx provides a Scanpy-style API for streaming CRISPR screen analysis.
Each operation reads data from disk so large ``.h5ad`` files can be processed
on commodity hardware without loading the full count matrix into memory.

The typical workflow, with the guide page for each step:

1. **Load** – open an ``.h5ad`` file on disk, or convert a MatrixMarket folder or a text
   table of counts to one (:doc:`data_preparation`)
2. **QC** – filter cells, perturbations, and genes (:doc:`quality_control`)
3. **Preprocess** – normalise and log-transform, streaming (:doc:`large_data`
   covers the storage formats each step prefers)
4. **HVG selection** – pick highly variable genes (:doc:`quality_control`)
5. **Dimension reduction** – PCA and KNN graph construction (:doc:`quality_control`)
6. **Pseudo-bulk** – aggregate per perturbation (:doc:`pseudobulk`)
7. **Differential expression** – t-test, Wilcoxon (:doc:`differential_expression`), or NB-GLM (:doc:`nb_glm`)
8. **Plot** – visualise results with Scanpy-style helpers (:doc:`differential_expression`)

Screens run in batches, donors or lines: :doc:`covariate_adjustment` compares
the ways crispyx adjusts for them. Three basic tutorials run the whole workflow on
a small dataset and name every function: :doc:`notebooks/basics_1_data`,
:doc:`notebooks/basics_2_qc_embedding` and :doc:`notebooks/basics_3_effects_tests`.


A first run
-----------

From a clone of the repository, on the small screen in ``data/`` (1,716
cells, two perturbations and their controls):

.. test: run

.. code-block:: python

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

   # Each perturbation's mean change in expression from the control cells
   effects = cx.pb.normalized_effects(
       counts, groupby="perturbation", reference="control", output_path="results/effects.h5ad",
   )

   # Normalise and log-transform, streaming, then test each perturbation
   log1p = cx.pp.normalize_total_log1p(counts, "results/log1p.h5ad")
   result = cx.tl.rank_genes_groups(
       log1p,
       groupby="perturbation",
       reference="control",
       method="wilcoxon",  # or "t-test"; method="nb_glm" takes the counts
       output_path="results/wilcoxon.h5ad",
   )
   table = cx.pl.rank_genes_groups_df(result, group="AARS", n_genes=20)

   # For Scanpy's plotting functions: the top genes in uns["rank_genes_groups"]
   for_scanpy = cx.pl.materialize_rank_genes_groups(result, n_genes=20)

Each step reads its input from disk a chunk at a time and writes its output
to the path given; without one, the output goes beside the input, named from
it. Scratch files go to the temporary directory (``$TMPDIR``) when it is on
disk with room, else beside the output, and are removed when the call ends
(:doc:`large_data`).
