Quality control and dimension reduction
=======================================

Filtering cells, perturbations and genes, selecting highly variable genes, embedding cells, scoring gene sets, finding expression programmes shared by samples and inferring copy number, all streamed from disk. Normalisation is part of these steps; :doc:`large_data` covers the storage formats they prefer.


Quality control
---------------

Call :func:`crispyx.pp.qc_summary` to filter cells, perturbations,
and genes. The function writes a filtered AnnData file to disk and returns a
new :class:`crispyx.AnnData` view pointing at the result so the next step can reuse
the same handle without reopening the path.
:func:`crispyx.quality_control_summary` takes the same arguments and returns
the masks and the per-cell and per-gene counts as well, which the QC plots
take. When ``control_label`` is omitted,
perturbations containing strings such as ``ctrl`` or ``nontarget`` are chosen
automatically and logged for reproducibility. Likewise, omitting
``gene_name_column`` falls back to ``adata.var_names`` with a helpful message.
Individual helpers such as :func:`crispyx.pp.filter_cells` are also
available for customised pipelines.

Plot the QC summary:

.. test: run

.. code-block:: python

   qc = cx.quality_control_summary(
       "data/Adamson_subset.h5ad",
       perturbation_column="perturbation",
       min_genes=1000,
       min_cells_per_perturbation=50,
       min_cells_per_gene=100,
       output_path="results/counts.h5ad",
   )
   cx.pl.qc_perturbation_counts(
       data="data/Adamson_subset.h5ad",
       perturbation_column="perturbation",
       cell_mask=qc.cell_mask,
   )
   cx.pl.qc_summary(qc, min_genes=1000, min_cells_per_gene=100)

Per-cell metrics, outliers and doublets
---------------------------------------

For a dataset with several samples and no perturbation column (a tumour
cohort, a tissue atlas), compute Scanpy's QC metrics, flag cells far from their
own sample's median, and score doublets one sample at a time:

.. code-block:: python

   var = cx.load_var("counts.h5ad")
   var["mt"] = var.index.str.startswith("MT-")
   cx.write_var("counts.h5ad", var)
   cx.pp.calculate_qc_metrics("counts.h5ad", qc_vars=["mt"])  # writes obs and var columns

   flags = cx.pp.mad_outliers(
       "counts.h5ad", ["log1p_total_counts", "log1p_n_genes_by_counts", "pct_counts_mt"],
       groupby="sample", nmads=5,
   )
   obs = cx.load_obs("counts.h5ad")
   bad = (
       flags["log1p_total_counts_low"] | flags["log1p_n_genes_by_counts_low"]
       | (flags["pct_counts_mt_high"] & (obs["pct_counts_mt"] > 10))
   )
   cx.pp.scrublet("counts.h5ad", batch_key="sample", cell_mask=~bad.to_numpy())
   cx.pl.violin("counts.h5ad", ["log1p_total_counts", "pct_counts_mt"], groupby="sample")

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Does
   * - :func:`crispyx.pp.calculate_qc_metrics`
     - Scanpy's ``n_genes_by_counts``, ``total_counts``,
       ``pct_counts_<set>`` (for each boolean ``var`` column in
       ``qc_vars``) and the per-gene metrics, in one pass over the matrix in
       its stored layout. Writes them to the file unless ``inplace=False``.
   * - :func:`crispyx.pp.mad_outliers`
     - ``<key>_low`` / ``<key>_high`` flags for values more than ``nmads``
       median absolute deviations from the median of the cell's ``groupby``
       group. Reads ``obs`` only.
   * - :func:`crispyx.pp.scrublet`
     - :func:`scanpy.pp.scrublet` on each ``batch_key`` group read from disk
       in turn, so memory holds one sample. Writes ``doublet_score`` and
       ``predicted_doublet``. Needs ``pip install 'crispyx[scrublet]'``.
       Scanpy holds a sample's selected genes densely, so a sample whose
       estimated peak exceeds ``memory_limit_gb`` raises ``MemoryError``
       before Scanpy runs; split such a sample by capture lane.
   * - :func:`crispyx.pl.violin`
     - :func:`scanpy.pl.violin` of ``obs`` columns or genes, reading only
       those from the file.

Fewer cells, fewer counts
-------------------------

Two functions reduce a dataset before normalisation, each streamed to a new
file:

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Function
     - Decides
     - Typical use
   * - :func:`crispyx.pp.subsample`
     - Which cells stay: ``n`` or ``frac`` drawn within each stratum of
       ``groupby``. With ``unit="batch"`` (any ``obs`` column) whole units
       are kept or dropped. A stratum smaller than ``n`` is dropped, or kept
       whole with ``drop_insufficient=False``.
     - The same number of cells for every perturbation
   * - :func:`crispyx.pp.downsample_counts`
     - How many counts stay in a cell: thinned to ``counts_per_cell``
       without replacement.
     - Equal sequencing depth across datasets

.. code-block:: python

   capped = cx.pp.subsample(
       "data/filtered.h5ad", n=200, groupby="perturbation", random_state=0,
       output_path="data/subsampled.h5ad",
   )

Assign guides to cells
----------------------

A screen that ships its guide-capture counts rather than per-cell calls needs
one rule to turn them into labels. :func:`crispyx.pp.assign_guides` gives each
cell its most abundant guide when that guide has at least ``min_umi`` UMIs
(default 3) and at least ``min_ratio`` times the runner-up's (default 2); any
other cell, with no guide, two guides at similar counts, or a multiplet, is
left ``NA``. Such a cell is not a control: whether the unassigned cells may
join the controls is the question :func:`crispyx.pp.compare_controls`
answers below.

.. code-block:: python

   # cells x guides UMI matrix: an array, an AnnData, or an h5ad streamed in blocks
   guide = cx.pp.assign_guides("data/guide_counts.h5ad", min_umi=3, min_ratio=2.0)
   obs = cx.load_obs("data/counts.h5ad")
   obs["guide"] = guide.reindex(obs.index)
   cx.write_obs("data/counts.h5ad", obs)
   # then map guide names to targets: normalise_perturbation_labels(target_pattern=...)

When the guide counts share a matrix with the genes, as in Cell Ranger's
output read with ``gex_only=False``, ``feature_type`` takes the guide columns
by ``var["feature_types"]``; the calls are indexed by the same cells:

.. code-block:: python

   guide = cx.pp.assign_guides("data/combined.h5ad", feature_type="CRISPR Guide Capture")

The rule runs on the sparse counts. A CSR file is streamed a block of cells
at a time; of a CSC file only the guide columns are read.

.. _barcode-multiplets:

Barcodes that hold the same RNA
-------------------------------

A doublet is two cells under one barcode. The reverse is a *barcode
multiplet*: one droplet or cell counted under several barcodes, as when a
droplet held two beads. Each barcode then looks like a cell of its own, and as
every test takes cells for independent, their guide's p-values come out too
small. :func:`crispyx.pp.scrub_multiplets` finds them in a file of raw counts
with guide calls:

.. code-block:: python

   cx.pp.scrub_multiplets("data/counts.h5ad", batch_key="lane", guide_column="guide")
   obs = cx.load_obs("data/counts.h5ad")
   keep = ~obs["predicted_multiplet"].to_numpy()       # the deepest barcode of each group stays
   # keep = (obs["multiplet_group"] == 0).to_numpy()   # or: leave whole groups out

Two words used below:

- **Capture lane.** One droplet run: one channel of a 10x chip, which Cell Ranger
  calls a GEM well. Only its barcodes can come from one droplet, so ``batch_key``
  names the ``obs`` column that tells the capture lanes apart. It is not a
  *sequencing* lane: a library is often sequenced on several, and its droplets would
  be split between them. Nor is it a day, a plate or a replicate, unless each was one
  droplet run. A column of capture lane and donor together does as well.
- **Marked.** ``obs["predicted_multiplet"]`` is ``True``: the barcode is probably a
  further copy of a droplet or cell that another barcode already stands for. Of
  three barcodes of one droplet with 9,000, 6,000 and 4,000 counts, the first is kept
  and the other two are marked. Nothing is removed from the file, and no count is
  changed.

Pass ``keep`` as ``cell_mask`` to ``cx.tl.nb_offset_test`` or
``cx.pb.aggregate``. For the other tests, write the kept cells to a file of their
own with ``cx.write_filtered_subset``.

**When to use it.** In a droplet-based CRISPR screen with guide calls, on all its
cells, perturbed and control, before any test on single cells:

- Where a few dozen perturbed cells are tested against thousands of controls, nearly
  all of the uncertainty comes from the perturbed ones. Copies among them make the
  p-values too small; copies among the pooled controls hardly matter.
- Where control guides are compared with each other, as in
  ``cx.tl.nb_offset_test(cluster=...)`` (:ref:`cluster-variance`), each is a small
  group too. Copies make their means vary more, so the test can miss effects.

Few screens need it, but only a check shows which: of the barcodes compared in 40 real
screens, about a tenth or more were marked in three, and less than 2 % in the others.

It is not for scRNA-seq without guides: any two cells of a capture lane could then be
one droplet, too many pairs for the real ones to stand out from those that match by
chance. Nor is it for plates with one cell to a well, which have no droplets. For two
cells under one barcode, in any droplet-based data, use :func:`crispyx.pp.scrublet`.

- **What is compared.** Each barcode with the deeper ones of its guide and
  capture lane, as only these can come from one droplet. Two match when their
  counts differ by no more than two samples of one pool of RNA. That is stricter
  than similar expression: cells of one perturbation, or sister cells that have
  grown apart, differ by more than sampling.
- **Which matches count.** Cells that differ little, or were sequenced
  shallowly, can match by chance. The file itself shows how often. Two guides of
  one capture lane share no droplet, so pairs of them show it at each depth. Nor
  do two capture lanes, so a guide's cells in another one show how much more often
  cells that share its effect match. And chance matches are mostly just close
  enough, while two samples of one pool are closer. The barcodes least likely to
  match by chance are marked, as many as keep those by chance to about a tenth. Not
  compared are barcodes of fewer than 1,500 counts in the 3,000 most expressed
  genes, and those with so many deeper cells of their guide that more than one
  would match by chance.
- **How sure a mark is.** ``obs["multiplet_score"]`` is ``-log10`` of the
  probability that a different cell is as close by chance, so 3 is one in a
  thousand. It is 0 for a barcode that matches none, and missing for one that was
  not compared. All barcodes above one score are marked. As chance is kept to a
  share of the marked ones, that score is lower, and more of the less certain
  matches are marked, in a file with more multiplets; which barcodes of one
  capture lane are marked thus depends on the others. And in a small file with a
  handful of multiplets, one match between capture lanes, which is by chance, can
  be enough for none to be marked.
- **Why a barcode has no score.** ``obs["multiplet_status"]`` is ``compared``,
  ``deepest`` (of its guide and capture lane, so it has none to match),
  ``too_shallow`` or ``too_many_by_chance``, and missing for a cell that was not
  tested. Counted for each guide, it says for how many of its cells a multiplet
  could be told.
- **What is done with a group.** The deepest barcode is kept and the others are
  marked. Their counts are not added up: a molecule may be counted under two
  barcodes, which only the reads show, and a droplet of two cells of one guide
  would become a cell of twice the depth. Where a group is itself suspect, with
  a high doublet score or far more counts together than one cell has, leave the
  whole group out.

Name each control guide: among the thousands of cells of a capture lane that share
one label such as ``non-targeting``, some match by chance, and the real multiplets
cannot be told from these. Label unassigned cells as missing, not as a guide of
their own. Leave columns that carry the guide itself, such as transgenes, out of
the counts, since they set pairs of two guides apart (captured guides are left
out by ``var["feature_types"]``).

Each value of ``batch_key`` has to be one whole capture lane, or one donor's cells of
it. If a capture lane is split under two values in another way, or a library is in the
file under two, barcodes of one droplet under different values are not compared, and
can hide other multiplets as their matches count as chance. A warning names the two
values between which cells of one guide match more than 10 times as often as those of
two guides, for at least five guides, and more closely than most do by chance. Capture
lanes whose cells of one guide are nearly all alike can give it too. In 32 real
screens with the right capture lanes none gave it: a whole file had 4.0 times at most,
and two capture lanes 11 times, with matches no closer than by chance. Each is
compared only with its one or two neighbours in the file, so without a warning
``batch_key`` can still be wrong.

The file is read once. The counts of the 3,000 genes take 12 kB a cell, so 54 GB for
4.5 million cells; what does not fit in two thirds of the memory limit goes to a
scratch file (:ref:`disk-space`).

``uns["scrub_multiplets"]`` holds a table of the capture lanes: the barcodes compared,
those that were not, as they are ``too_shallow`` or have
``too_many_by_chance``, those that match, how many would by chance, and those
marked. Few marks mean few multiplets only where most barcodes were compared; a
warning says how many cannot be told and why, or that too few guides have cells in
two capture lanes to compare. In eight screens:

.. list-table::
   :header-rows: 1
   :widths: 36 16 16 16 16

   * - Screen
     - Compared
     - Match
     - By chance
     - Marked
   * - Genome-wide, cell line A (controls)
     - 105,183
     - 22,727
     - 189
     - 22,727
   * - Genome-wide, cell line B (controls)
     - 90,286
     - 976
     - 42
     - 976
   * - Genome-wide, stem cells, first
     - 4,810
     - 478
     - 3
     - 478
   * - Genome-wide, stem cells, second
     - 6,326
     - 600
     - 40
     - 600
   * - Targeted, cell line
     - 49,421
     - 1,439
     - 451
     - 837
   * - Essential genes, cell line C
     - 217,551
     - 1,886
     - 1,233
     - 191
   * - Essential genes, cell line D
     - 147,010
     - 2,520
     - 1,461
     - 477
   * - Targeted, stem cells
     - 1,044,321
     - 48,463
     - 56,369
     - 0

In the first, leaving the marked barcodes out lowers the variance between the
control guides (``tau^2`` of ``nb_offset_test(cluster=...)``) by 41 %, and by
nothing when as many random cells are left out. In the last, chance explains the
matches and nothing is marked.

Two checks have a known answer:

- **No multiplets.** One random cell of each guide and capture lane, and up to eight
  capture lanes taken for one, so that no two cells of a guide share a droplet. In 20
  screens, drawn twice each, 7,763 barcodes matched, 8,791 were expected to, and
  one was marked.
- **Multiplets made on purpose.** One cell in 100 split at random into two
  barcodes. Of these, 70 to 94 % were found in eight screens, but 1 to 42 % in
  three whose cells are shallow. There, multiplets stay unmarked: their matches
  cannot be told from those by chance. Split from cells that had no multiplets
  among them, up to 7 % of the marked barcodes were wrong.

Sums over the cells of a perturbation and a capture lane (:func:`crispyx.pb.aggregate`)
count such a cell once whatever its number of barcodes, so a test on them is
not misled; it is the tests on cells that are.

Check the file before analysis
------------------------------

:func:`crispyx.pp.check_data` reads ``obs``, ``var`` and a few sampled blocks
of ``X`` and reports the mistakes that mislead an analysis without making it
fail. In any file: duplicate gene names, genes split over several rows
(``_PAR_Y`` copies, copies made unique with a ``-k``, ``_k`` or ``.k``
suffix, symbols on more than one row), no mitochondrial gene among the names
(a mitochondrial fraction would then be 0 everywhere), ``X`` that does not
hold counts, cells whose row sum exceeds their recorded total, and
inconsistent sparse pointers. With a ``perturbation_column``, its labels too:
a control synonym (``NTC``, ``non-targeting``, ``scramble``, ``GFP`` ...)
left as a perturbation beside the control label, labels that are still guide
names, labels that differ only by case, symbols truncated at a hyphen, and
targets that name no gene in ``var``. Each finding is an ``Issue`` with a
level; ``raise_on_errors`` stops a pipeline on the errors.

.. code-block:: python

   issues = cx.pp.check_data(
       "data/counts.h5ad",
       perturbation_column="perturbation",
       control_label="control",
   )
   cx.raise_on_errors(issues)   # ValueError listing the errors, if any

   cx.pp.check_data("data/cohort.h5ad")   # not a screen: the gene and count checks

.. _check-controls:

Check the control cells
-----------------------

Every effect is measured against the controls, so it pays to check that they
behave alike before testing. Two questions come up:

- **Do the control guides agree?** :func:`crispyx.pp.control_guide_correlation`
  sums each non-targeting guide's counts, takes each guide's deviation from
  the guides' average (``log1p`` counts per 10,000), and correlates the
  deviations; :func:`crispyx.pl.control_guide_correlation` draws the matrix,
  clustered. Guides that differ only by noise correlate near 0. A block of
  correlated guides shares variation -- a batch, an off-target effect -- that
  a test reads as signal when those guides are the controls. An isolated pair
  far above all others is likely an effect of the two guides: leave them out.
  Many correlated guides are not a reason to exclude any: see below.
- **May cells without a detected guide join the controls?** Screens with a
  low assignment rate often pool "unassigned" cells into the controls
  (Feng *et al.* 2026, *Cell Genomics*, use all of them).
  :func:`crispyx.pp.compare_controls` tests each non-targeting guide against
  the unassigned cells and, as a yardstick, against the other non-targeting
  guides (``nb_glm_test`` with any covariates and settings you pass). If the
  unassigned cells are like the guides, both comparisons give about as many
  hits.

.. code-block:: python

   guides = cx.load_obs(path)["guide"].astype(str)
   controls = sorted(g for g in guides.unique() if g.startswith("NonTarget"))

   corr = cx.pp.control_guide_correlation(path, guide_column="guide",
                                          controls=controls, reference="unassigned")
   cx.pl.control_guide_correlation(corr)

   table = cx.pp.compare_controls(path, guide_column="guide", controls=controls,
                                  reference="unassigned", work_dir="control_check")

**When many guides correlate.** Guides that lie unevenly over lanes or donors
correlate through these: pass the column as ``strata``, and the deviations are
taken from the controls of each guide's own strata. In a screen of 942 control
guides and 90 strata this left none of 49 guides with a partner above 0.5.
What remains can still be chance. Where one cell state moves many genes
together, guides of a few hundred cells hold it in unequal parts and correlate
either way. Shuffled guide labels show how much. Shuffle them in a file of the
control cells, as a column added to the counts file would make crispyx take
every result computed from it for out of date:

.. code-block:: python

   cx.write_filtered_subset(path, cell_mask=cx.load_obs(path)["guide"].isin(controls).to_numpy(),
                            gene_mask=np.ones(len(cx.load_var(path)), dtype=bool),
                            output_path="controls.h5ad")
   obs = cx.load_obs("controls.h5ad")
   shuffled = obs["guide"].astype(str).groupby(obs["lane"].astype(str)).transform(
       np.random.default_rng(0).permutation)
   cx.write_obs_columns("controls.h5ad", {"guide_shuffled": shuffled})
   chance = cx.pp.control_guide_correlation("controls.h5ad", guide_column="guide_shuffled",
                                            controls=controls, strata="lane")

In a mouse-brain screen they gave the same picture as the guides themselves
(172 and 159 of 396 guides with a partner above 0.5).

More than the shuffle gives is not yet an effect of the guides: shuffling also
parts barcodes that hold the same RNA, if a droplet or a cell was counted under
several. In a genome-wide screen whose guides correlated far beyond chance,
most of the strongest pairs came from these. Mark them first
(:ref:`barcode-multiplets`).

For single guides, which have no partner to correlate with, see
``uns["cluster_variance_controls"]`` of
:func:`~crispyx.nb_offset_test` with ``cluster`` (:doc:`nb_glm`).

Both work on single cells or on pseudo-bulk counts; on pseudo-bulk (units per
guide and batch from ``cx.pb.aggregate``, ``size_factor_method="deseq2"``, the
batch as a covariate) the comparison is calibrated and fast.

**Example** (:doc:`notebooks/control_checks`, with the correlation heatmap
and each guide's hits). The targeted screen of Feng *et al.* has 535,000
control cells, 98 % of them unassigned. In pseudo-bulk per guide and inlet,
with the inlet as a covariate:

.. list-table::
   :header-rows: 1

   * - Each non-targeting guide against
     - Genes differing
     - Genes with \|z\| > 3
   * - the unassigned cells
     - 132-438
     - 1.5-2.3 %
   * - the other non-targeting guides
     - 0-16
     - 0.13-0.39 %

- The guides agreed with one another (median r -0.02, at most 0.26).
- Pooled, 849 genes differed between guides and unassigned cells, including
  the CRISPRi construct (dCas9-KRAB-MeCP2, lower in unassigned cells),
  donor-line genes (XIST, MEG3) and the screen's own targets (lower in
  unassigned cells for 68 % of them, against 55 % of other genes).
- Many unassigned cells carry less CRISPRi machinery or an undetected guide.
- The differences are small. Re-estimated with the non-targeting controls
  alone, the screen's effects hardly change (r 0.97; knockdowns of the
  targets' own genes identical), except on the construct genes, which shift
  by up to 0.05; the smaller control set finds a quarter fewer hits
  (:doc:`notebooks/residual_effects_targeted_feng`, Part 4). Pooling the
  unassigned cells is acceptable here if effects on the construct genes are
  discounted.

The check finds differences, not their size. When it finds them, re-estimate
the effects of interest with each set of controls before choosing.

Highly variable genes
---------------------

Before PCA, select highly variable genes (HVGs) so the embedding is built
from the genes that actually carry signal rather than the full gene set:

.. code-block:: python

   # Raw-count file -> HVGs via the seurat_v3/vst method (default flavor)
   cx.pp.highly_variable_genes(
       adata_raw,
       perturbation_column="perturbation",
       n_top_genes=2000,
   )

   # Then normalize and run PCA -- it already restricts to var["highly_variable"]
   cx.pp.normalize_total_log1p(adata_raw, output_path="normalized.h5ad")
   cx.pp.pca(adata_norm, n_comps=50)

Two flavors are available via ``flavor=``:

* ``"seurat_v3"`` (default; Stuart et al. 2019): ranks genes by standardized
  variance fit with a LOESS smoother. Expects **raw counts** and requires
  ``n_top_genes``.
* ``"mean_dispersion"`` (Satija et al. 2015): bins genes by mean expression
  and z-normalizes dispersion within each bin. Expects **log1p-normalized
  data**; needs no extra dependency (``scikit-misc``, used only by
  ``"seurat_v3"``'s LOESS fit).

Both flavors stream the data a chunk at a time (rows × genes for CSR/dense,
cells × a few genes for CSC), dispatching on storage format the same way
the QC functions do, and write ``var["highly_variable"]``,
``var["means"]``, ``var["variances"]``, and ``var["variances_norm"]`` back
to the file.

**Control-cells-only default.** Unlike scanpy/Seurat, ``highly_variable_genes``
defaults to computing gene statistics from **control cells only**
(``cell_mask="control"``), resolved from ``perturbation_column`` and
``control_label`` the same way every other perturbation-aware crispyx
function resolves them. This is a CRISPR/Perturb-seq-specific choice: over
all cells, on-target perturbation effects are often the single largest
source of per-gene variance, so the top-N variable-gene list -- and the PCA
embedding built from it -- ends up structured around *which perturbation a
cell received* rather than baseline cell-state heterogeneity (cell cycle,
cell size, etc.). Selecting HVGs from control cells only avoids that
confound while still applying the resulting gene set to the full dataset
for PCA. The mask is resolved directly from ``obs`` (no ``.X`` access) and
threaded into the streaming pass as a boolean mask, so restricting to
control cells costs nothing beyond the pass that would run regardless of
which cells are included -- no subset is ever copied or materialized.

.. code-block:: python

   # Default: HVGs from control cells only
   cx.pp.highly_variable_genes(adata_raw, perturbation_column="perturbation")

   # Opt out explicitly to use every cell (the scanpy/Seurat default)
   cx.pp.highly_variable_genes(adata_raw, cell_mask=None, n_top_genes=2000)

   # Or restrict to a custom subset (e.g. one batch, a QC-pass mask)
   cx.pp.highly_variable_genes(adata_raw, cell_mask=my_boolean_mask, n_top_genes=2000)

``cell_mask="control"`` requires ``perturbation_column`` -- pass it
explicitly, or set ``cell_mask=None`` to use all cells without perturbation
metadata. If the resolved control label matches zero cells, the call raises
rather than silently proceeding with a degenerate (``n=0``) statistic.

**Several samples.** ``batch_key`` selects genes within each sample and
combines them as Scanpy does, so differences between samples (donors,
patients) do not fill the list. Both passes over the matrix accumulate every
sample at once, so the cost does not grow with the number of samples.

.. code-block:: python

   cx.pp.highly_variable_genes(
       "counts.h5ad", batch_key="sample", cell_mask=None, n_top_genes=2000,
       flavor="seurat_v3_paper",
   )

``var["highly_variable_nbatches"]`` counts the samples that select a gene. The
two ``seurat_v3`` flavors differ only in how they rank genes across samples:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``flavor``
     - Genes ranked by
   * - ``"seurat_v3"``
     - median rank among the samples that select the gene, then the number of samples
   * - ``"seurat_v3_paper"``
     - number of samples, then median rank (Seurat's ``SelectIntegrationFeatures``)

**Small samples.** A gene's mean over ``n`` cells is its total count over
``n``, so in a sample of a few hundred cells the means take few distinct
values, and many genes share the lowest ones (a single count in one cell).
A LOESS neighbourhood whose edge cuts such a tie gives it no weight, and the
fit at ``span=0.3`` can be near-singular: skmisc, which Scanpy and crispyx
use, raises there, where R's ``loess`` (Seurat's) warns and fits. crispyx
then refits that sample alone at ``span`` + 0.05, + 0.10, ... up to 1, keeps
the first fit, and warns with the sample and the span used. The other samples
keep ``span``, so wherever Scanpy succeeds the result is Scanpy's. A wider
span changes few genes: on simulated counts (3,000 genes, mostly lowly
expressed), a sample of 120 cells fits first at span 0.5, and in one of
2,000 cells the top 500 genes at spans 0.3 and 0.5 share 97%.

.. _quality-control-pca:

Dimension reduction
-------------------

For visualization and clustering, CRISPYx provides streaming PCA and KNN
graph construction that works with on-disk data:

.. code-block:: python

   # Streaming PCA (auto-selects optimal method based on gene count)
   cx.pp.pca(adata_norm, n_comps=50)
   
   # Build KNN graph from PCA embeddings
   cx.pp.neighbors(adata_norm, n_neighbors=15)

   # Leiden clusters of that graph, in obs["leiden"]
   cx.tl.leiden(adata_norm, resolution=1.0)

:func:`crispyx.tl.leiden` reads only the graph, never ``X``, and runs
:func:`scanpy.tl.leiden` with ``flavor="igraph"`` on it (``pip install
'crispyx[leiden]'``). Markers of the clusters: :ref:`one-vs-rest`; a dot plot
of them reads only the genes it draws (from ``raw`` when the file has one, as
Scanpy does; ``use_raw=False`` for ``X``):

.. code-block:: python

   cx.pl.dotplot(adata_norm, {"T cells": ["CD3E", "IL7R"], "B cells": ["MS4A1"]}, "leiden")

:func:`crispyx.tl.umap` lays the graph out on every CPU the process may use
(``n_jobs=None``), capped by its affinity mask and cgroup quota (a Slurm job's
CPUs) and by ``NUMBA_NUM_THREADS``:

.. code-block:: python

   cx.tl.umap(adata_norm)             # all available CPUs
   cx.tl.umap(adata_norm, n_jobs=1)   # one thread: the same embedding on every run

Threads update the layout concurrently, so two seeded runs on several threads
place the clusters differently, though they keep as much of the graph. For an
embedding that a rerun must reproduce, pass ``n_jobs=1``. A run on several
threads records their number in ``uns["umap"]["params"]["n_jobs"]``.

When samples or batches dominate the components, correct them with Harmony
and build a second graph on the result. ``key_added`` (Scanpy's names) keeps
the first graph, embedding and clusters in the file beside the new ones:

.. code-block:: python

   cx.pp.harmony_integrate(adata_norm, "sample_id")           # obsm["X_pca_harmony"]
   cx.pp.neighbors(adata_norm, use_rep="X_pca_harmony", key_added="harmony")
   cx.tl.umap(adata_norm, neighbors_key="harmony", key_added="X_umap_harmony")
   cx.tl.leiden(adata_norm, neighbors_key="harmony", key_added="leiden_harmony")
   cx.pl.umap(adata_norm, basis="X_umap_harmony", color="leiden_harmony")

:func:`crispyx.pp.harmony_integrate` reads only the stored components and
``obs`` and runs harmonypy on them (``pip install 'crispyx[harmony]'``), with
the arguments of :func:`scanpy.external.pp.harmony_integrate`. The graph is
stored as ``uns["harmony"]``, ``obsp["harmony_distances"]`` and
``obsp["harmony_connectivities"]``.

Plot the embedding:

.. code-block:: python

   # Plot variance explained per component
   cx.pl.pca_variance_ratio(adata_norm, n_pcs=20)

   # PCA scatter colored by perturbation
   cx.pl.pca(adata_norm, color='perturbation', components='1,2')

   # Gene loadings for top components
   cx.pl.pca_loadings(adata_norm, components=[1, 2, 3])

PCA streams the cells twice (fit, then project) with one of two methods:

* **Covariance** (``method='covariance'``): exact PCA from the gene × gene
  covariance, accumulated in place with BLAS, whose leading components are
  found by Lanczos iteration (ARPACK) without a full eigendecomposition: on
  19,568 genes 1.6 s rather than 95 s. It holds one ``8 × genes²``-byte
  matrix (32 MB for 2,000 HVGs, 2 GB for 16,000 genes, 8.7 GB for 33,000), so
  it suits HVGs. Forced when its peak (chiefly the matrix) exceeds the memory
  budget, it raises ``MemoryError`` before the passes.
* **IncrementalPCA** (``method='incremental'``): scikit-learn's approximate
  streaming PCA, memory linear in the genes, for gene sets whose covariance
  matrix does not fit. It is 2.5-7 times slower than covariance, and only its
  leading components are accurate (table below); later ones also change
  with ``chunk_size``.
* **Automatic selection** (``method='auto'``, default): covariance whenever
  its peak fits in half of ``memory_limit_gb`` (detected when not given), and
  incremental only when it does not. The chunk is 4,096 cells unless that does not fit
  in half the budget; ``uns['pca']`` records the method and chunk used.

On Replogle et al.'s genome-wide K562 screen (1,989,569 cells, log-normalised,
2,000 highly variable genes, 50 components; a Linux server, 16 BLAS threads):

.. list-table::
   :header-rows: 1

   * - Method
     - Time
     - Peak memory
     - Agreement with Scanpy (arpack)
   * - crispyx ``covariance``
     - 591 s
     - 0.71 GB
     - every component \|cos\| > 0.99999, explained variance within 1e-6
   * - crispyx ``incremental``
     - 1,489 s
     - 0.90 GB
     - first 10 components within 0.25° of covariance, first 20 within
       1.4°, first 30 within 7°; components 31-50 differ
   * - Scanpy ``sc.pp.pca`` (arpack), file loaded
     - 619-736 s
     - 101 GB
     - two seeds agree within 0.02°

Covariance on all 8,246 genes took 949 s and 1.6 GB.

Neither method is randomized: the same file, method and chunk give the same
result on every run. Covariance gives the same result at any chunk size and
thread count (scores within 1e-7), and matches an exact PCA to float32
precision. Components follow scikit-learn's sign convention (each one's
largest loading positive), and ``uns['pca']['variance']`` is the sample
variance, as in Scanpy.

Restrict PCA to highly variable genes (``cx.pp.highly_variable_genes`` first,
``use_highly_variable=True``, the default): without a ``highly_variable``
column it runs on every gene. The peak memory of each step is in
:ref:`memory-model`.

PCA results are stored in:

* ``adata.obsm['X_pca']``: Cell embeddings (n_cells × n_comps)
* ``adata.varm['PCs']``: Gene loadings (n_genes × n_comps)
* ``adata.var['pca_mean']``: Each gene's mean, what :ref:`ingest <ingest>`
  projects other cells with
* ``adata.uns['pca']``: Variance info and method metadata

KNN results are stored in:

* ``adata.obsp['distances']``: Sparse distance matrix
* ``adata.obsp['connectivities']``: UMAP's fuzzy simplicial set on those
  neighbours, Scanpy's connectivities for the same neighbours
* ``adata.uns['neighbors']``: Parameters dict

**Results go to the file**: on a file opened with ``cx.read_h5ad_ondisk()``,
or given as a path, PCA, neighbors and UMAP write their results into the h5ad
file. PCA writes ``X_pca`` a chunk at a time, so its memory grows with the
number of cells only by a CSR file's 8-byte row index. ``copy=True`` instead loads the whole file into memory
and returns it, as Scanpy's ``copy`` does.

.. _ingest:

Placing new cells on an existing embedding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When new cells should not move the axes (a query mapped onto an atlas or a
published embedding, generated cells beside measured ones, a new screen beside
an earlier one), place them on the reference's embedding instead of
recomputing it on the union. Call :func:`crispyx.tl.ingest` on a
reference with PCA, neighbors and UMAP, and a query normalised the same way:

.. code-block:: python

   cx.tl.ingest("query.h5ad", "reference.h5ad", obs="cell_type")

The query gets ``obsm['X_pca']`` (its cells projected onto the reference's
components with the reference's gene means), ``obsm['X_umap']`` and
``obs['cell_type']`` (the label most of each cell's nearest reference cells
carry). The query's genes are matched by name; a reference PCA gene the query
lacks is an error, since a gene filled with zeros would move its cells. The
query's matrix is read a chunk at a time and the reference's never; the
reference is not changed. Placement and labels are Scanpy's ``sc.tl.ingest``,
given the components the projection made, so a query is centred on the
reference's means, not its own.

Gene-set scores and cell-cycle phase
------------------------------------

:func:`crispyx.tl.score_genes` scores each cell on a gene set: its mean
expression of the set less its mean over reference genes of matched
expression, drawn from bins of the genes' means (Seurat's method, with
Scanpy's arguments, defaults and scores). :func:`crispyx.tl.score_genes_cell_cycle`
scores the S and G2/M genes the same way and assigns ``phase``; without
lists it scores the human ones crispyx ships, Tirosh et al.'s (2016) with
the symbols Seurat updated in 2019 (:func:`crispyx.cell_cycle_genes`; genes
not in ``var_names`` are left out with a warning; for another organism, pass
its own lists). Both read
the log-normalised file twice, whatever the number of sets: the genes'
means, then each cell's mean over the scored and reference genes (on CSC,
only the gene blocks that hold them).

.. code-block:: python

   cx.tl.score_genes("lognorm.h5ad", ["HBG1", "HBG2", "GATA1"], score_name="erythroid")
   cx.tl.score_genes_cell_cycle("lognorm.h5ad")  # cx.cell_cycle_genes(): {"S": [...], "G2M": [...]}
   # obs: erythroid, S_score, G2M_score, phase

The reference genes depend on how the genes rank by mean. crispyx sums in
float64; Scanpy sums float32 data in float32, so there a gene at a bin's
edge can fall in the next bin, and the reference genes drawn after it
differ.

In a screen, a perturbation that slows or speeds the cell cycle shifts the
expression of every cycling gene: compare ``phase`` across perturbations
(e.g. by pseudo-bulk of the scores) before reading such genes as its
targets.

Expression programmes shared by samples
---------------------------------------

Cells of one sample vary along a few programmes (cycling, stress, hypoxia,
an interferon response, a differentiation state), and the programmes that
recur across samples (patients, cell lines, screens) are the ones worth
naming. :func:`crispyx.tl.nmf_programs` factorises each sample's expression
with non-negative matrix factorisation (NMF) at several ranks, and
:func:`crispyx.tl.meta_programs` keeps the programmes that recur and
clusters them into meta-programmes, as Gavish et al. (Nature, 2023) did
across a thousand tumours:

.. code-block:: python

   programs = cx.tl.nmf_programs("lognorm.h5ad", batch_key="sample_id", cell_mask=malignant)
   genes, members = cx.tl.meta_programs(programs)
   for mp, g in genes.groupby("meta_program"):
       cx.tl.score_genes("lognorm.h5ad", g["gene"].tolist(), score_name=mp)

Per sample, its 7,000 genes of highest mean are centred on their means and
negative values set to 0, so only expression above a gene's mean is
factorised (Kinker et al., Nature Genetics, 2020), at ranks 4 to 9; each
component is a programme, summarised by its 50 genes of highest score.
A programme is kept when it recurs at another rank of its sample (35 of
50 genes), shares 10 genes with a programme of another sample, and is not
redundant with one kept before it; programmes are then clustered greedily
(a founder sharing 10 genes with more than 5 others, then the programme
sharing most genes with the meta-programme's 50 joins, and those genes are
updated), following the authors' published code (MIT licence).

Centring keeps the matrix sparse: a value at or below its gene's mean,
zeros included, becomes 0. crispyx factorises it without densifying it,
by its own NMF (hierarchical alternating least squares from an NNDSVDa
start, Frobenius loss, as scikit-learn's ``solver="cd"``, which reaches
the same solution from the same start), in numba kernels that run the
samples' fits in parallel threads. The matrix is read twice: the samples'
gene means, then as many samples at a time as ``memory_limit_gb`` holds
(8 bytes per value above its gene's mean), so memory follows the largest
samples, not the file. On a Linux server, 24,350 cells in 109 samples (an
HCT116 screen's batches, 130-286 cells each) at ranks 4-9 took 44 s, or
55 s within ``memory_limit_gb=1`` (peak 0.80 GB), where scikit-learn's NMF
on each sample of the file held in memory took 1,105 s (peak 1.39 GB);
their programmes share 50 of 50 top genes (median; 49 at the 10th
percentile). Gavish et al. used the R NMF package's ``snmf/r``
with 10 random starts, so programmes agree with theirs in kind, not gene
for gene; the meta-programmes of a programme table are those of the
authors' code (checked on simulated programmes: the same programmes kept,
the same meta-programmes, genes in the same order).

Copy-number profiles
--------------------

Tumour cells carry gains and losses of whole chromosome arms, which shift
the expression of every gene on them; in a Cas9 knockout screen, a cut can
lose the chromosome arm it is on in some cells. :func:`crispyx.tl.infercnv` estimates
each cell's profile along the genome as infercnvpy does: its expression
less normal reference cells', averaged over windows of 100 genes in genomic
order. It needs each gene's ``chromosome``, ``start`` and ``end`` in
``var``, which :func:`crispyx.pp.genomic_position_from_gtf` reads from the
GTF annotation of the genome the reads were aligned to: one with ``gene``
records (Ensembl, GENCODE or NCBI RefSeq; UCSC's GTF downloads list only
transcripts), with Ensembl, UCSC or human RefSeq chromosome names (genes off
chr1-22, X and Y are left unplaced):

.. code-block:: python

   cx.pp.genomic_position_from_gtf("lognorm.h5ad", "gencode.v44.annotation.gtf.gz")
   cx.tl.infercnv("lognorm.h5ad", reference_key="cell_type", reference_cat=["T cell", "B cell"],
                  batch_key="sample_id")
   # obsm["X_cnv"]: cells x windows (CSR); uns["cnv"]["chr_pos"]: each chromosome's first window;
   # uns["cnv"]["windows"]: each window's chromosome, first and last gene, start and end
   cx.tl.cnv_summary("lognorm.h5ad", "leiden", batch_key="sample_id")  # a row per sample and cluster
   cx.pl.chromosome_heatmap("lognorm.h5ad", "leiden", batch="S1", batch_key="sample_id")

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Step
     - What crispyx does
   * - Reference
     - The mean of each ``reference_cat`` group; a value between the lowest
       and highest group means counts as no change. Every cell's mean
       without ``reference_key``. With ``batch_key``, each batch's own
       reference cells (at least ``min_reference_cells``, 100), as if the
       batches were run one at a time. With ``holdout_key``, a reference
       cell's own group is left out of what it is compared with (below).
   * - Profile
     - The difference, clipped at ``lfc_clip``, averaged over windows of
       ``window_size`` genes with pyramid weights (every ``step``-th window,
       each ``chr*`` chromosome on its own, the sex chromosomes left out),
       then centred on the cell's median window.
   * - Noise
     - Values within ``dynamic_threshold`` standard deviations of 0 are set
       to 0. infercnvpy takes the standard deviation within each chunk of
       5,000 cells, so a sample of more cells gets two thresholds; crispyx
       takes it over all cells of a batch, so the two agree when every cell
       is in one infercnvpy chunk.

The matrix is read twice, a chunk of cells at a time: for the reference
means, then for the profiles, which go to a scratch file (4 bytes per cell
and window) while their standard deviation is taken and are thresholded as
they are read back. Memory holds a chunk densely over the placed genes,
sized from ``memory_limit_gb``. Read a CSR file: a CSC one is read whole
for every chunk. The sums run over the same blocks of
256 cells whatever the chunk size, so the profiles do not change with
``chunk_size`` or ``memory_limit_gb``.

:func:`crispyx.tl.cnv_summary` gives a group's cells, its CNV score (the
mean absolute value over its cells and windows, infercnvpy's
``tl.cnv_score``) and its mean on each chromosome: averaging a cluster's
cells removes most of the noise of single profiles. In a screen,
``groupby`` set to the perturbation column shows which guides' cells lost
or gained an arm.
:func:`crispyx.pl.chromosome_heatmap` draws infercnvpy's heatmap, cells by
group against windows by chromosome, reading only the rows it draws;
``max_cells`` subsamples each group, since Scanpy's heatmap holds them
densely.

How far may a group's mean stray before it counts as a change? The
reference groups cannot say as they are: a reference cell is part of the
mean it is compared with, so a cluster that makes up most of the reference
barely differs from it, whatever its cell type. With ``holdout_key`` each
reference cell is compared with its batch's reference cells of the other
``holdout_key`` groups instead (at least ``min_reference_cells`` of them),
and the reference groups' rows of the summary become a null: unchanged
groups left out of the reference, cell-type differences included.

.. code-block:: python

   cx.tl.infercnv("lognorm.h5ad", reference_key="cell_type", reference_cat=["T cell", "B cell"],
                  batch_key="sample_id", holdout_key="leiden")
   table = cx.tl.cnv_summary("lognorm.h5ad", "leiden", batch_key="sample_id", min_cells=100)
   chromosomes = table.columns[4:]
   normal = table["leiden"].isin(normal_clusters)                     # the reference's clusters
   limit = table.loc[normal, chromosomes].abs().quantile(0.99)        # per chromosome, over samples
   changed = table[chromosomes].abs() > limit                         # among the normal rows: the false-positive rate

The other cells are compared with the whole reference as before. In a
screen whose reference is the non-targeting cells, ``holdout_key`` set to
the guide column gives the same null per non-targeting guide. Memory also
holds a row of gene sums per held-out group.

A second method on the same file, from raw counts: :func:`crispyx.tl.copykat`
follows CopyKAT (Gao et al., 2021) with known normal cells. It gives
profiles that are constant between breakpoints, and calls each cell
``aneuploid`` or ``diploid``:

.. code-block:: python

   cx.tl.copykat("counts.h5ad", reference_key="cell_type", reference_cat=["T cell", "B cell"],
                 batch_key="sample_id", groupby="leiden")
   # obs["copykat_pred"]; obsm["X_copykat"]: cells x windows of 25 genes;
   # uns["copykat"]: windows, each sample's segments, the two clusters and their shares of reference cells,
   #   the check of each split (clusters["genome_share"], ["aneuploid_found"]), its reference_groups and cutoff
   cx.tl.cnv_summary("counts.h5ad", "leiden", batch_key="sample_id", use_rep="copykat")
   cx.pl.chromosome_heatmap("counts.h5ad", "leiden", batch="S1", batch_key="sample_id", use_rep="copykat")

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Step
     - What crispyx does
   * - Cells and genes
     - Cells with fewer than 200 detected genes, or fewer than 5 on a
       chromosome, are ``not defined``, with values of 0 (take them out of
       a grouping before ``cnv_summary``); genes detected in under 5% of
       the cells are left out (under 10% after smoothing).
   * - Transform and smooth
     - ``log(sqrt(x) + sqrt(x + 1))``, each cell centred on its mean, then
       smoothed along each chromosome by a first-order dynamic linear model.
   * - Baseline
     - The median of a batch's reference cells, gene by gene.
   * - Breakpoints
     - On the mean profile of each ``groupby`` group of a batch: adjacent
       windows of 25 genes whose Gamma posteriors (a Poisson-Gamma model of
       the window's mean ratio) are more than ``ks_cut`` apart in
       Kolmogorov-Smirnov distance.
   * - Values
     - Per cell and segment, the log posterior mean of the segment's genes,
       centred on the cell.
   * - Call
     - A batch's cells cut in two clusters (Ward linkage, Euclidean
       distance); the one richer in reference cells is ``diploid``.
   * - Check (crispyx's)
     - The aneuploid cluster must differ from the batch's reference cells
       over more of the genome than groups of reference cells differ from
       each other; otherwise every cell of the batch is ``diploid``.

It is written from the publication, not from the R package (whose GPL-2
licence does not allow its code in crispyx): where the paper gives no
value (the smoothing variances, the Gamma prior, how groups for the
breakpoints are formed), the docstring states crispyx's choice, and results
agree with CopyKAT's in kind, not to the digit. On simulated counts (1,500
cells, 12,000 genes; chromosomes and arms gained or lost in two subclones,
40% normal cells) CopyKAT 1.2.5 and crispyx 0.2.14 gave every cell the same call;
the tumour groups' mean profiles correlate at 0.98 with a slope of 1.04 to
1.07, a tumour cell's profile at 0.90 (median); CopyKAT took 238 s on four
cores, crispyx 0.8 s. Real tumours have not been compared. Two differences
are by
design: the posterior is used in closed form, so there is no sampling noise;
and the groups are yours (``groupby``) and the normal cells known, where
CopyKAT clusters every pair of cells, which does not scale. As in CopyKAT
there is one cut in two: a subclone far from the rest of a tumour can fall
on the diploid side, which a summary by cluster shows. The counts are read
twice; the smoothed values go to a scratch file (4 bytes per cell and kept
gene).

**Is the split copy number?** The cut in two is made whether or not a sample
has a tumour, and differences in expression between cell types survive the
smoothing, so in a sample without one (or with a tumour that differs little
from normal cells) the two clusters can be cell types, the reference cells
on both sides. A test on the reference cells' share of each cluster cannot
tell: the reference is itself a set of cell types, so a split along cell
type concentrates it too. crispyx checks the split against the reference
cells instead. The ``groupby`` groups of the reference cells (at least
``min_group_cells`` each, all samples pooled) measure how far normal cell
types differ: per window, the largest difference between a group's mean and
that of its sample's other reference cells is the limit (both share the
sample's baseline, so the difference does not depend on it), and the largest
share of the genome one group has beyond the other groups' limit is the
cut-off. A sample whose aneuploid cluster differs from its reference cells
beyond the limit over no more of the genome than that is called all
``diploid``, with a warning, as is one whose aneuploid cluster is smaller
than ``min_group_cells`` (its mean is noisier than any reference group's,
so the limit does not apply to it); ``uns["copykat"]["clusters"]`` has the share and
the verdict, ``reference_groups`` and ``cutoff`` the measure. With ``k``
groups, a cluster without a change that differs from the reference as a group
of reference cells does passes with probability about ``1 / (k + 1)``, so the
check needs 9 groups (10%) and is skipped below that, with a warning: cluster
the cells (``leiden``) rather than label cell types to have more. The cut-off
is the largest group's, so one group far from the rest (doublets, a distant
cell type) can raise it until tumours that change less of their genome are
called diploid: a cut-off above 0.25 is warned about, naming that group and
the next one's share, to leave it out of the reference if it does not
belong. On simulated
counts (nine normal cell types of 100 cells, all the reference, and 400 cells
of another type, each type with its own expression program) the other type
was called aneuploid in 6 of 6 draws with chromosome gains and losses
(genome share 0.33-0.40 against cut-offs of 0.14-0.20) and in none of 6
without (0-0.09), where the cut alone splits the cells by type.
