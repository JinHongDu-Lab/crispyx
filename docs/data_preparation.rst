Loading and preparing data
==========================

Opening a dataset without loading its matrix, and the utilities that tidy its metadata before analysis.


Loading data
------------

Use :func:`crispyx.read_h5ad_ondisk` to open a dataset without
materialising the expression matrix and print the first few rows of metadata.
The examples below assume a dataset at ``data/demo_benchmark.h5ad``; substitute
the path to your own ``.h5ad`` file. The returned :class:`crispyx.AnnData` object keeps a
backed AnnData handle alive lazily and automatically closes it when the wrapper
is garbage collected. Explicitly call ``adata.close()`` to release the file as
soon as you finish the preview.

From a text table of counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a screen's counts are published as a CSV or other text table, convert
it with :func:`crispyx.read_csv` (or :func:`crispyx.read_text` for any
delimiter). They take the names, defaults and header rules of Scanpy's
``sc.read_csv`` and ``sc.read_text``, but stream the table into an h5ad file
instead of reading it into memory, so a table of a million cells converts
in the memory of one block. For a table with genes as rows, pass
``transpose=True`` in place of Scanpy's ``.T``:

.. code-block:: python

   counts = cx.read_csv(
       "data/counts.csv.gz",          # .gz and .bz2 are read as they are
       output_path="data/counts.h5ad",
       transpose=True,                # rows are genes, columns cells
   )

The output records the call that made it, so running the same call again
reuses it rather than converting again. Rename cells and genes or attach
metadata afterwards with :func:`crispyx.write_obs` and
:func:`crispyx.write_var` (below).

From a MatrixMarket file
~~~~~~~~~~~~~~~~~~~~~~~~

When the counts come as a ``matrix.mtx`` file with its barcodes and features
(the folder Cell Ranger and many other pipelines write), convert the folder
with :func:`crispyx.read_10x_mtx`. It takes the names and defaults of
Scanpy's ``sc.read_10x_mtx``, which reads the whole matrix into memory, and
streams it into an h5ad file instead:

.. code-block:: python

   counts = cx.read_10x_mtx(
       "data/filtered_feature_bc_matrix",   # matrix.mtx, barcodes.tsv, features.tsv; each plain or .gz
       output_path="data/counts.h5ad",
   )

It also reads folders Scanpy refuses: a feature table with only gene names
(one column) or without feature types (two). The matrix's entries may come in
any order. While it runs it keeps a scratch copy of the non-zeros, 12 bytes
each, in the temporary directory or beside the output.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - You have
     - Do
   * - Guide-capture or antibody rows in the same matrix
     - ``gex_only=False`` keeps them (the default drops them, as in Scanpy);
       ``var["feature_types"]`` tells them apart.
       :func:`crispyx.pp.assign_guides` calls guides from that file
       (``feature_type="CRISPR Guide Capture"``), and
       :func:`crispyx.write_filtered_subset` splits off the genes
   * - Files named ``<sample>_matrix.mtx.gz``, ...
     - ``prefix="<sample>_"``
   * - Gene symbols on several rows
     - They are made unique (``GENE``, ``GENE-1``) as in Scanpy; to sum the
       rows of one gene instead, use :func:`crispyx.pp.collapse_genes`
   * - Only the matrix file, or cells as its rows
     - :func:`crispyx.read_mtx` (``transpose=True`` when its rows are genes),
       then name the cells and genes with :func:`crispyx.write_obs` and
       :func:`crispyx.write_var`

From a 10x HDF5 file
~~~~~~~~~~~~~~~~~~~~

When Cell Ranger's counts come as an ``.h5`` file
(``filtered_feature_bc_matrix.h5``, or ``filtered_gene_bc_matrices_h5.h5``
from Cell Ranger 2), convert it with :func:`crispyx.read_10x_h5`. It takes the
names and defaults of Scanpy's ``sc.read_10x_h5``, which reads the whole
matrix into memory, and copies the file into an h5ad a band of cells at a
time instead. Cell Ranger stores each cell's counts together, so this is one
read of the file and no scratch copy:

.. code-block:: python

   counts = cx.read_10x_h5(
       "data/filtered_feature_bc_matrix.h5",
       output_path="data/counts.h5ad",
   )

``gex_only``, ``var_names`` and ``make_unique`` work as in
:func:`crispyx.read_10x_mtx`; ``genome`` keeps one genome's features.
``var`` also carries the file's other feature columns: ``genome``, and for
guides ``target_gene_id`` and ``target_gene_name`` from the feature
reference. To call guides and keep the genes from one library:

.. code-block:: python

   combined = cx.read_10x_h5("data/filtered_feature_bc_matrix.h5",
                             output_path="data/combined.h5ad", gex_only=False)
   guide = cx.pp.assign_guides(combined, feature_type="CRISPR Guide Capture")
   genes = (cx.load_var(combined.path)["feature_types"] == "Gene Expression").to_numpy()
   cx.write_filtered_subset(combined.path, cell_mask=np.ones(len(guide), bool),
                            gene_mask=genes, output_path="data/counts.h5ad")

Writing cells as they are made
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cells that arrive in batches -- generated by a model, simulated, or read
from a format crispyx does not convert -- can be written to an h5ad as they
come with :class:`crispyx.H5adWriter`, instead of stacking them in memory
for :meth:`anndata.AnnData.write_h5ad`:

.. code-block:: python

   gene_table = pd.DataFrame(index=gene_names)  # var: one row per gene
   with cx.H5adWriter("data/generated.h5ad", var=gene_table) as writer:
       for x, obs, counts in batches:  # cells x genes, dense or sparse
           writer.append(x, obs=obs, layers={"counts": counts})

Each block is stored as CSR, so memory holds one block, not the matrix. The
file appears when the ``with`` block ends without an error; an exception
leaves nothing at the path.

Data preparation utilities
--------------------------

Published screens arrive in different shapes: metadata columns named
differently, guide names instead of target genes, controls under several
names, counts replaced by normalised values. The utilities below bring a file
to the form the analysis functions expect, editing metadata without reading
``X`` and streaming ``X`` where it has to change. Run
:func:`crispyx.pp.check_data` afterwards (:doc:`quality_control`) to confirm
the result.

Editing backed metadata without loading X
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Load only the ``obs`` or ``var`` table from a backed file, edit it in Python,
and write it back — without ever reading the expression matrix:

.. code-block:: python

   # Load obs metadata (X is never read)
   obs = cx.load_obs("data/counts.h5ad")
   obs["batch"] = obs["batch"].str.upper()

   # Write back (must have the same number of rows)
   cx.write_obs("data/counts.h5ad", obs)

   # Same for var
   var = cx.load_var("data/counts.h5ad")
   var["gene_symbols"] = var["gene_symbols"].str.upper()
   cx.write_var("data/counts.h5ad", var)

``write_obs`` rewrites the whole table, and HDF5 does not reuse the space the
old table held, so each call grows the file by the table's size (on a file of
40 million cells, gigabytes per call). To add or change some columns, write
those alone; to rename categories, rewrite only the list of category names:

.. code-block:: python

   cx.write_obs_columns("data/counts.h5ad", {"cell_line": lines, "batch": batches})
   cx.write_var_columns("data/counts.h5ad", {"is_mito": is_mito})
   cx.rename_obs_categories("data/counts.h5ad", "cell_type", {"CM": "cardiomyocyte"})

The time and the growth then follow the columns written, not the table; a
category rename takes milliseconds at any size. A pandas Series must carry the
file's index, and a DataFrame of new columns can be passed as it is. A mapping
that gives two categories one name merges them, which rewrites that column's
codes. crispyx's own functions that add columns (``calculate_qc_metrics``,
``scrublet``, ``scrub_multiplets``, ``score_genes``, ``leiden``, ``copykat``)
write them this way.

Gene name standardisation
~~~~~~~~~~~~~~~~~~~~~~~~~

Normalise Ensembl version suffixes, mitochondrial prefixes, and optionally
map IDs to HGNC symbols via ``mygene`` (``pip install mygene``):

.. code-block:: python

   # Strip version suffix + mt normalisation (in-place)
   cx.standardise_gene_names(
       "data/counts.h5ad",
       column="ensembl_id",          # var column; None uses var_names
       strip_version=True,           # ENSG00000123.4 → ENSG00000123
       normalise_mt_prefix=True,     # mt-ND1 → MT-ND1
   )

   # Online Ensembl → symbol lookup (returns Series without modifying file)
   symbols = cx.standardise_gene_names(
       "data/counts.h5ad",
       column="ensembl_id",
       lookup_symbols=True,
       species="human",
       unmapped_action="warn",
       inplace=False,
   )

The lookup names each ID with today's annotation. For a screen annotated
against an older Ensembl release that can rename a gene, or give one symbol to
two IDs that were since merged; joining several screens on such symbols pairs
the wrong genes. Check the result with :func:`crispyx.pp.check_data`, and keep
the Ensembl IDs in ``var`` as the key for joins.

Perturbation label normalisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Strip guide prefixes/suffixes and unify diverse control labels:

.. code-block:: python

   cx.normalise_perturbation_labels(
       "data/counts.h5ad",
       column="perturbation",
       strip_prefixes=["sg-", "sg"],
       strip_suffixes=["_KO", "_KD", "_P1P2"],
       canonical_control="NTC",     # maps ctrl/scramble/NTC/non-targeting → NTC
   )

   # Or return normalised labels without writing
   labels = cx.normalise_perturbation_labels(
       "data/counts.h5ad",
       column="perturbation",
       inplace=False,
   )

When the column holds guide names, ``target_pattern`` takes the target gene
out of each name through one capture group. Write the pattern for the
library's grammar and anchor it on the part *after* the gene: splitting at the
first separator would turn ``NKX2-5`` into ``NKX2`` and merge ``HLA-A`` and
``HLA-B`` into one ``HLA`` target.

.. code-block:: python

   # hCRISPRi-v2 names: GENE_-_172659581.23-P1P2 ; controls: non-targeting_00006
   cx.normalise_perturbation_labels(
       "data/counts.h5ad",
       column="guide",
       strip_suffix_regex=r"_\d+$",           # non-targeting_00006 → non-targeting
       target_pattern=r"^(.+?)_[+-]_\d+",      # NKX2-5_-_172659581.23-P1P2 → NKX2-5
       canonical_control="control",
   )

   # GENE_spacer names: HLA_B_GTGGGAGCCTGGGGGTGAGG (the library writes '-' as '_')
   labels = cx.normalise_perturbation_labels(
       "data/counts.h5ad",
       column="guide",
       target_pattern=r"^(.+)_[ACGT]{18,25}$",
       inplace=False,
   ).str.replace("_", "-")

Recovering counts from normalised data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some screens are published only as ``log1p`` of total-count-normalised
values, while ``nb_glm_test``, pseudo-bulk count sums and
``downsample_counts`` need the counts. :func:`crispyx.pp.recover_counts`
undoes the transform cell by cell, streamed: ``expm1`` leaves each cell's
counts multiplied by one factor, which is recovered from the cell's recorded
total when an ``obs`` column has it (exact), or from its smallest non-zero
value otherwise (exact whenever the cell's smallest count is 1, which holds
for practically every real cell). A value that does not come out an integer
makes the call raise rather than round.

.. code-block:: python

   counts = cx.pp.recover_counts(
       "data/log1p_cp10k.h5ad",
       output_path="data/counts.h5ad",
       n_counts_column="n_counts",   # omit if the file carries no totals
   )

Collapsing the rows of one gene
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A published matrix often carries one gene on several rows: Ensembl IDs that
share a symbol, the ``_PAR_Y`` copy of a pseudo-autosomal gene beside its X
copy, ``GENE-1``/``GENE-2`` left by ``var_names_make_unique``, or the rows
of two annotation releases after a concatenation. A test then splits the
gene's counts between rows, and a join across screens pairs the wrong rows.
:func:`crispyx.pp.collapse_genes` sums the rows that share a key, streamed,
and drops the rows whose key is missing. The key is a ``var`` column or one
value per gene that you build, from the file itself or from your own
reference table; ``var`` columns that agree within every group are kept, and
``n_source_genes`` records how many rows each gene came from.
:func:`crispyx.pp.check_data` points out the rows that call for it.

.. code-block:: python

   # Ensembl IDs that share a symbol
   collapsed = cx.pp.collapse_genes(
       "data/counts.h5ad", output_path="data/by_symbol.h5ad", by="gene_symbol",
   )

   # _PAR_Y rows onto their X copies, keeping the IDs as var_names
   var = cx.load_var("data/counts.h5ad")
   collapsed = cx.pp.collapse_genes(
       "data/counts.h5ad",
       output_path="data/par_merged.h5ad",
       by=var.index.str.replace(r"_PAR_Y$", "", regex=True),
   )

A mapping that follows each ID through Ensembl's history to one gene of a
pinned release is planned for a later version.

Auto-detecting metadata columns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let crispyx infer which obs/var columns hold perturbation labels and gene
symbols:

.. code-block:: python

   # Detect individually
   pert_col = cx.detect_perturbation_column("data/counts.h5ad")
   gene_col  = cx.detect_gene_symbol_column("data/counts.h5ad")

   # Or in one call
   cols = cx.infer_columns("data/counts.h5ad")
   print(cols)
   # {"perturbation_column": "perturbation", "gene_name_column": "gene_symbols"}

   # Pass detected columns directly to downstream functions
   adata = cx.tl.rank_genes_groups(
       "data/counts.h5ad",
       perturbation_column=cols["perturbation_column"],
       gene_name_column=cols["gene_name_column"],
       method="wilcoxon",
   )

Overlap analysis
~~~~~~~~~~~~~~~~

Compare sets of genes or perturbations across datasets:

.. code-block:: python

   result = cx.tl.compute_overlap({
       "Adamson": set(adamson_genes),
       "Replogle": set(replogle_genes),
       "Nadig":    set(nadig_genes),
   })

   print(result.jaccard_matrix)
   print(result.count_matrix)
   print(result.set_sizes)

   # Plot as a heatmap
   ax = cx.pl.overlap_heatmap(result, metric="jaccard", cmap="Blues")
   ax = cx.pl.overlap_heatmap(result, metric="count", annot=True, fmt="d")
