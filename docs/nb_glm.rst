.. _nb-glm:

NB-GLM: DESeq2 per comparison
=============================

``method="nb_glm"`` (or :func:`crispyx.nb_glm_test`) fits DESeq2's negative
binomial GLM. Give it raw counts: it raises on normalised or log-transformed
values.

.. code-block:: python

   adata_de = cx.tl.rank_genes_groups(
       adata_ro,
       perturbation_column="perturbation",
       method="nb_glm",
   )

.. _nb-glm-or-offset:

``nb_glm_test`` or ``nb_offset_test``?
--------------------------------------

Both test a perturbation on raw counts with the same negative binomial model,
and their results have the same layout. They differ in how they use the
controls:

* :func:`~crispyx.nb_glm_test` fits each perturbation together with the
  controls, as DESeq2 does. With ``covariates``, every fit runs over all the
  control cells again.
* :func:`~crispyx.tl.nb_offset_test` goes through the controls once, for each
  gene's expected count in every stratum (a lane, a donor). It then holds that
  baseline fixed and fits one number per gene, the fold change, to the
  perturbation's cells alone. A known quantity that enters a GLM like this is
  called an *offset*, hence the name.

.. list-table::
   :header-rows: 1
   :widths: 58 42

   * - Situation
     - Use
   * - No lanes, donors or other covariates to adjust for
     - ``nb_glm_test``: closest to DESeq2, and the controls are summarised
       once here too
   * - Covariates, with a modest number of controls or perturbations
     - ``nb_glm_test(covariates=...)``
   * - Many controls and perturbations, over many lanes or donors
     - ``nb_offset_test(strata=...)``
   * - Cells that share a guide, donor or clone are correlated, which
       inflates the z-scores of large perturbations
     - ``nb_offset_test(cluster=...)``
   * - Lanes or donors with very few controls
     - ``nb_glm_test(covariates=...)``: the perturbed cells help to estimate
       their effects

``nb_glm_test`` has no ``cluster``: on single cells it takes the cells as
independent, so its z-scores are inflated too where cells of one guide are
correlated (:ref:`cluster-variance`). Pseudo-bulk is the other way to account
for that (:ref:`cell-or-pseudobulk`).

Dispersions
-----------

Each perturbation is tested against the controls with DESeq2's steps, run on
that comparison's cells as PyDESeq2 does per perturbation: gene-wise Cox-Reid
dispersions, a mean-dispersion trend, maximum a posteriori dispersions (genes
far above the trend keep their gene-wise value), then the Wald test. Cook's
distance outlier replacement is not done (see :ref:`pydeseq2-parity`).

* **Without covariates**, the controls are summarised once, in one streaming
  pass, so a comparison costs only its own cells and any number of controls
  fits. All 18,293 perturbations of Huang-HCT116 (3.4 million cells, 166,000
  controls) take 6.3 h and 2.8 GB on 32 cores.
* **With covariates** (or ``lfc_shrinkage_type="apeglm"``, or
  ``targets_per_fit > 1``), each comparison is fitted on all its cells. The
  controls are held sparse and shared by the workers, which are the cores
  asked for, each with an equal share of ``memory_limit_gb``; a fit holds
  its genes dense a block at a time, the block sized to half that share, so
  memory grows with the cells times the block rather than times every gene.
  A one-hot covariate (strata, batches) costs the dispersion search little:
  its Cox-Reid term goes through the Schur complement of those columns, so
  hundreds of levels do not mean factorising a matrix of hundreds of columns
  at every step. The time still grows with the number of controls, and every fit refits
  them: the first fit's wall time and the number of fits are printed at
  ``verbose=1``, so a multi-day run is visible before it is committed to.
  Where the controls are many and the perturbations small,
  :ref:`nb_offset_test <nb-offset>` fits the controls once.
* ``dispersion=<value>`` fixes one dispersion for every gene;
  ``shrink_dispersion=False`` tests at the gene-wise estimates.

.. _targets-per-fit:

Several perturbations per model
-------------------------------

To reproduce a DESeq2 or PyDESeq2 analysis that puts many targets in one
model, set ``targets_per_fit=k``. The perturbations are fitted ``k`` at a time
with all the controls, one indicator column each. The dispersions are
estimated once per model, mostly from the controls, and each perturbation is
tested on its own column. The default, 1, is DESeq2 run per comparison.

With covariates and many control units this is much faster: about 0.3 s per
target with ``k=50`` against 20 s one at a time, on the genome-wide CD4+
T-cell pseudo-bulk of Zhu *et al.* (2026, *Cell*), who fitted 50 targets per
model (see :doc:`notebooks/residual_effects_genomewide_zhu`).

.. _nb-offset:

``nb_offset_test``: many small perturbations against a stratified control set
-----------------------------------------------------------------------------

A genome-wide screen pooled over many 10x lanes and donors can leave each
perturbation with 20-40 cells spread about one per stratum, so that no
pseudo-bulk unit of five cells can be formed and every perturbation falls
back to the cell level. There ``nb_glm_test(covariates=["stratum"])`` holds
every control cell in each fit and solves a design with one column per
stratum: with hundreds of thousands of controls and hundreds of strata, days
to weeks for thousands of perturbations.

:func:`crispyx.tl.nb_offset_test` fits the same model with the stratum
effects taken from the controls rather than estimated jointly. One pass over
the control cells gives each stratum's mean per gene (counts per unit size
factor) and, unless ``dispersion`` is given, a control-only dispersion per
gene (method of moments pooled over strata, each stratum's residuals about
its own mean corrected for the degree of freedom that mean costs, so strata
of two or three controls do not pull the estimate to the floor; the
parametric trend ``a0 + a1 / mean`` fitted above 0.5 counts per cell and used below it, flat when the genes above show no rise toward low means: below that mean the gene-wise moment estimates are too noisy, about half clipping at zero with a few thousand controls). Above 0.5 counts each gene is tested, by default, at DESeq2's maximum a posteriori dispersion toward the trend rescaled to the median of the estimates around it (in quantile bins of at least 200 genes; the parametric fit follows the mean, above the median by the estimates' skew), with the moment estimate's sampling distribution as the likelihood: near that mean its sampling SD is as large as the dispersion, so an unshrunk gene whose controls vary less than Poisson would be tested at the floor 1e-8, as Poisson (``shrink_dispersion=False`` does that). Each perturbation is then a one-parameter negative binomial
fit on its own cells, ``y_i ~ NB(s_i m_bg exp(beta), alpha_g)``, by Fisher
scoring; the cost is linear in the perturbed cells, however many controls
there are.

.. code-block:: python

   result = cx.tl.nb_offset_test(
       "data/counts.h5ad",
       perturbation_column="perturbation",
       control_label="control",
       strata="stratum",            # e.g. lane x donor, one string column
       dispersion=None,             # or a per-gene array from the controls
   )
   shrunk = cx.shrink_lfc(result.result_path)   # the result has nb_glm_test's layout

``strata`` is the closed form for one categorical column and builds no
design matrix. For any other design, such as pseudo-bulk units with a
stratum and the log cells per unit, ``covariates`` fits the controls' GLM
once, with DESeq2's dispersion steps on the controls alone, and takes each
unit's baseline from it; ``nb_glm_test`` with the same covariates refits the
whole control set in every fit of ``targets_per_fit`` perturbations, which
on a screen of 10,000 perturbations, 7,000 control units and 90 strata is
about 45 minutes per fit of 50.

.. code-block:: python

   result = cx.tl.nb_offset_test(
       "data/pseudobulk.h5ad",
       perturbation_column="perturbation",
       control_label="control",
       covariates=["stratum", "log10_n_cells"],
       size_factor_method="deseq2",
   )

When each stratum holds thousands of control cells against a perturbation's
handful, the controls dominate the stratum effects and the two fits agree.
On a targeted iPSC-derived cardiomyocyte screen with perturbations on the
cell fallback (50 perturbations, 21,674 controls in 28 strata), genes with a
control mean of at least 0.5 counts per cell gave ``beta`` correlation
0.9992, median \|Δbeta\| 0.0034 and a median standard error ratio of 0.995
(5th-95th percentile 0.94-1.09); over all tested genes the median ratio is
0.997 (0.87-1.07). A stratum's control mean weighs its cells as the
perturbations' fits weigh theirs (deep cells less, the more so the larger the
dispersion): with a plain ``sum y / sum s``, a gene whose counts are not
proportional to depth would show the same small fold change in any group of
cells, controls included, and its z-score would grow with the group. The mean
has a prior worth one count at the pooled control mean: a rare gene that
happens to have no count among a stratum's controls stays near the pooled
mean, so a single count among the perturbed cells does not send ``beta``
toward its upper bound (the joint fit's stratum coefficient diverges there),
while a gene that the controls' depth shows is absent from a stratum keeps a
small baseline there. With ``covariates``, each level of a categorical
covariate has the same prior in the controls' fit. Cells of a stratum or
level without any control carry no baseline and are left out, with a
warning. One whose controls are too few to tell most genes' level there (a
standard error above 0.4 in the log mean) is warned about when it holds 5% of
the perturbed cells or more: if it differs strongly from the others, part of
that difference passes for an effect. Leave its cells out, or use
``nb_glm_test`` with ``covariates``, whose joint fit takes the perturbed
cells into the batch effects.

The baseline is itself estimated, and its error moves every perturbation's
``beta`` alike. Its variance is about ``1/I_ctrl`` against the fit's
``1/I``, so leaving it out, as crispyx 0.2 did, understates the standard
error by a factor of about ``sqrt(1 + N_pert/N_ctrl)``:

.. list-table::
   :header-rows: 1

   * - Perturbed cells per control cell
     - 0.01
     - 0.1
     - 0.5
     - 1
     - 3
   * - Factor
     - 1.005
     - 1.05
     - 1.22
     - 1.41
     - 2

On a screen of 437 controls over four strata the z-scores of the largest
perturbations had a variance near 1.5. The standard error is
therefore ``sqrt(1/I + V_base)``, ``V_base`` the delta-method variance of
the baseline as the perturbation's cells weigh it: with ``strata``, each
stratum's control total enters through its own mean and, through the pooled
mean in the prior, every other stratum's, the derivatives taken at the
fitted totals, and the prior's one count as uncertain as an observed one;
with ``covariates``, ``xbar' (X0' W0 X0)^-1 xbar``, ``xbar``
the perturbation's information-weighted mean design row. Neither needs a
further pass over the controls. With 50-200 controls against 20-200 cells
per perturbation, the standard error is within a few percent of
``nb_glm_test``'s and the null z-scores have variance near 1, where without
``V_base`` they reached 5.

.. _cluster-variance:

Cells that share a guide, donor or clone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The model's standard error treats a perturbation's cells as independent. Cells
that share a guide also share its knockdown, so each guide's fold change
departs from the perturbation's by its own amount: a variance ``tau^2`` that
more cells do not average out, while the fit's variance ``1/I`` shrinks with
them. The larger the perturbation, the more its z-scores are inflated, which
one genomic-control factor for the whole screen cannot correct. ``cluster``
adds that variance:

.. code-block:: python

   result = cx.tl.nb_offset_test(
       "data/counts.h5ad",
       perturbation_column="perturbation",
       control_label="control",
       strata="stratum",
       cluster="guide",             # or "donor", "clone": one string column
   )

The standard error becomes ``sqrt(1/I + V_base + tau^2 sum_c (I_c/I)^2)``, ``I_c``
cluster ``c``'s share of the information: a perturbation with one guide gets
the whole ``tau^2``, one with four equal guides a quarter. ``beta`` is
unchanged; the result also holds ``standard_error_model`` (``sqrt(1/I +
V_base)``), ``clusters_effective`` and ``var["cluster_variance"]``.

``tau^2`` is estimated per gene by the method of moments, from one of two
sources, named in ``uns["cluster_variance_from"]``:

* **The control guides**, when the controls' clusters hold few other cells. They
  have no effect, so what they differ by is what a perturbation without an
  effect shows too, and a screen with one guide per target can use
  ``cluster``. They must be worth 10 guides of equal size, spread over the
  strata: a guide alone in its lane cannot be told from the lane. Each gene's
  estimate is shrunk toward the genes' mean by how noisy it is, which with 20
  or 30 control guides is most of the way; a gene far above the others keeps
  its own. Leave the cluster of a control without a known guide missing.
  A control guide that does change the cells is no control, and one or two can
  make ``tau^2`` too large for every perturbation.
  ``uns["cluster_variance_controls"]`` lists the control guides, those that
  raise it most first, with about the pooled ``tau^2`` without each (NaN where
  a stratum has too few control guides, worth fewer than five of equal size, to
  tell one from the others). Look at a
  guide far above the rest (:ref:`check-controls`) and, if it is no control,
  leave its cells out with ``cell_mask``. In a screen of 370 control guides,
  two that shifted the same genes held two thirds of ``tau^2``: the null
  z-scores had 0.95 of their proper spread with them, and 1.00 without. The
  estimate itself is not trimmed, as guides of true controls differ unequally
  too: with each guide's part capped, false positives rose in the tails of a
  screen whose control guides vary much.
* **The perturbations** with cells in two or more clusters otherwise, as for
  donors, which the controls share, or with ``covariates``; with guides, a
  warning says so. A perturbation
  with a clear effect on the gene (three standard errors, ``tau^2`` included)
  is left out: clusters carry unequal parts of an effect, a spread that
  perturbations without one do not have. A gene with fewer than 10
  perturbations left gets the estimate pooled over all genes.

Either way the baseline's own error is taken out of the clusters' scores
first, so that it is not counted as ``tau^2``. The standard error of a strong
effect does not include how unequally its guides carry it.

Name the largest unit whose cells are related, as clusters are taken to be
independent. That is the guide when it shifts genes alike in every donor.
Where cells of one guide are related only because they descend from a few
founders, which another donor does not share, the unit is the guide in one
donor (one column of ``guide + "|" + donor``). With that column a shift the
guide has in every donor counts as several independent ones, and the standard
errors are too small: use it only if the check below, run with both columns,
stays about 1 with it.

On 48 simulated null perturbations of 20-600 cells with 1, 2 or 4 guides,
each guide shifting every gene by ``N(0, 0.05)``, the model's z-scores of the
600-cell perturbations had a variance above 5; with ``cluster="guide"`` the
variance was 0.8-1.25 at every size, and the median estimated ``tau^2`` 0.035-0.065
(``tests/de/test_nb_offset_cluster.py``).

Checking the calibration on your controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Control guides have no effect, so testing some of them against the others
shows whether the z-scores are calibrated. Label a fifth of them as made-up
perturbations with as many guides each as the real ones, and fit them with the
whole screen, whose perturbations ``tau^2`` can come from. Work on a copy, as
a column added to the counts file would make crispyx take every result
computed from it for out of date:

.. code-block:: python

   shutil.copy("data/counts.h5ad", "null_check.h5ad")
   obs = cx.load_obs("null_check.h5ad")
   label, guide = obs["perturbation"].astype(object), obs["guide"].astype(object)
   guides = guide[label == "control"].dropna().unique()
   held_out = np.random.default_rng(0).permutation(guides)[: len(guides) // 5]
   fake = {g: f"null_{i // 3}" for i, g in enumerate(held_out)}      # three guides each
   null = guide.where(label == "control").map(fake)                  # other cells may share a guide's name
   cx.write_obs_columns("null_check.h5ad", {"null_check": null.fillna(label)})

   for cluster in (None, "guide"):
       result = cx.nb_offset_test("null_check.h5ad", perturbation_column="null_check", control_label="control",
                                  strata="stratum", cluster=cluster, output_path=f"null_{cluster}.h5ad").result
       nulls = np.isin(result.obs_names, list(fake.values()))
       expressed = result.var["pts_rest"].to_numpy() > 0.1
       z = result.layers["z_score"][:][np.ix_(nulls, expressed)]
       print(cluster, np.sqrt(np.nanmedian(z ** 2) / 0.455))         # 1 when calibrated

0.455 is the median of ``z ** 2`` without inflation. A value above 1 that
comes down to about 1 with ``cluster="guide"`` is variation between guides:
use ``cluster`` for the screen. One that stays above 1 has another cause, such
as a batch missing from ``strata``. One a few percent below 1 with ``cluster``
only can mean that some control guides are not controls (see above). One far
below 1 can occur when ``tau^2`` comes from the perturbations, whose guides may
differ over many genes (targeting different promoters, say) where the
controls' do not: leave ``cluster`` out. On simulated screens of 60 perturbations
with three guides each, the value is 1.44 without ``cluster`` and 0.90 with it
where every guide shifts every gene by ``N(0, 0.15)``, and 0.96 with and
without where guides differ only in that one of the three has a fifth of the
others' effect.

A subset of cells or genes
~~~~~~~~~~~~~~~~~~~~~~~~~~

``cell_mask`` and ``gene_mask`` (a boolean array, or obs or var names) run
the test on part of the file without writing the subset: the result is the
one the file :func:`~crispyx.write_filtered_subset` would write gives,
size factors and dispersions included (``"libsize"`` totals over the kept
genes, a panel-restricted normalisation; pass ``size_factors`` for factors
from all genes). The fits read the kept cells only, and the size-factor pass
skips stretches of cells outside the mask.

.. code-block:: python

   cm = cx.load_obs("data/counts.h5ad")["cell_type"].eq("cardiomyocyte").to_numpy()
   result = cx.tl.nb_offset_test("data/counts.h5ad", strata="stratum", cell_mask=cm,
                                 perturbation_column="perturbation", control_label="control")

Other options
-------------

* ``chunk_size``: cells read per block when computing size factors (2,048 by
  default).
* ``memory_limit_gb``: the memory the analysis may use, capped by what the
  job's cgroup still grants. On a Slurm job, set it to your ``--mem`` value.
  It sets the worker count for ``nb_glm_test``, the gene chunk width for
  ``wilcoxon_test``, and the cell chunk size for ``t_test``. Each perturbation's (or gene chunk's)
  results are written to the output file as they are computed, but
  ``t_test`` keeps its perturbations x genes sums in memory while it reads
  (:ref:`memory-model`).
* ``scanpy_format=True`` (``t_test``, ``wilcoxon_test``, ``nb_glm_test``)
  also writes the Scanpy ``uns["rank_genes_groups"]`` structure, for
  ``sc.get.rank_genes_groups_df()`` and similar utilities. Default ``False``.
* Shrink the fold changes afterwards with ``shrink_lfc()``; see
  `LFC shrinkage`_.

**Results are read from the output file.** A result matrix within 1 % of the
memory budget is read once and kept in memory. A larger one is read on access:
``result.pvalues[i]`` and ``result["KO1"]`` read one perturbation's row, and
``np.asarray(result.pvalues)`` reads the matrix. A result holds no open file
handle and follows the file at its path, so a later call that rewrites the same
``output_path`` changes what an earlier result returns. Copy the values
(``np.asarray``) first if you need both.

.. _cell-or-pseudobulk:

Cell level or pseudo-bulk?
--------------------------

Cells that share a guide, donor or lane are not independent replicates. That
is why pseudo-bulk analysis is the usual recommendation when replicate units
exist: sum counts per guide x batch or donor with
``cx.pb.aggregate(method="sum")``, then run ``nb_glm_test`` with
``size_factor_method="deseq2"``.

**What to do:**

1. Check the control cells (:ref:`check-controls`).
2. Run a fake-target check on your screen: relabel control guides as targets,
   as in :doc:`notebooks/residual_effects_genomewide_zhu`.
3. Use pseudo-bulk with the replicate unit as a covariate if cell level fails
   the check and the screen has replicate units with enough cells, or if a
   cell-level fit with covariates takes too long over many controls.
4. Otherwise use cell level, which is more powerful, and check that each hit
   holds across guides.

**The evidence.** We ran both levels on fake targets made of control guides
(no knockdown, but the guide and unit differences real targets have) in ten
screens. Null pairs are expected at \|z\| > 3 in 0.27 % and at p < 0.05 in
5 %. Cell-level NB-GLM:

.. list-table::
   :header-rows: 1

   * - Screens
     - \|z\| > 3
     - p < 0.05
     - Fake targets with hits
   * - Tian CRISPRi, CRISPRa
     - 0.16-0.17 %
     -
     -
   * - Replogle K562 genome-wide, K562 and RPE1 essential; Nadig Jurkat, HepG2
     - 0.31-0.40 %
     - 4.6-5.3 %
     - 40-55 %
   * - Nourreddine iPSC
     - 0.66 %
     - 6.5 %
     - 90 % (median 7 hits)
   * - Frangieh
     - 2 %
     - 10 %
     - all (median 204 hits)
   * - Feng *et al.* (targeted)
     - 2.5 %
     - 11 %
     - all

* Cell level counts guide-to-guide differences that are not the knockdown as
  signal; replicate units absorb them. Feng's controls are 98 % cells without
  a detected guide (see :ref:`check-controls`).
* Pseudo-bulk stayed close to calibrated where it could form units: 0.04-0.36 %
  at \|z\| > 3 (Nourreddine 0.52 %). With the replicate unit as a covariate,
  6-20 % of fake targets had any hit (Nourreddine 56 %).
* Pseudo-bulk needs enough cells per unit. On Nadig HepG2, whose cells spread
  thinly over many GEM groups, only 11 of 174 fake targets formed units of 5
  cells.
* Where both are calibrated, cell level finds more. On Tian, with 4 units per
  perturbation (2 guides x 2 batches), it found 118 genes for SPAST against 19
  for pseudo-bulk, with the same fold changes (r 0.97-0.99): few units widen
  the standard errors.
* With covariates, a cell-level fit holds every control cell in memory,
  sparse (about 50 GB for 535,000 controls), and densifies a block of genes
  at a time; use pseudo-bulk there, or, where no pseudo-bulk unit can be
  formed, :ref:`nb_offset_test <nb-offset>`.

.. _size-factors:

Size factors
------------

A size factor puts each cell's counts on a common scale: the model's mean
for gene *g* in cell *i* is ``s_i * exp(beta_g + effect)``, so a cell with
twice the factor is expected to show twice the counts of every gene. The
factors are computed once for all cells. Where a method needs a reference, the
reference is the **controls**, so a control's factor does not depend on which
perturbations are compared. Scaling all factors by a constant changes no test;
they are reported at geometric mean 1.

``size_factor_method`` chooses among three definitions:

``"libsize"`` (default)
    Each cell's total count. It measures sequencing depth precisely and needs
    no reference. It assumes a perturbation does not change the cell's total
    RNA: when a perturbation strongly changes a few highly expressed genes,
    the total moves with them and every other gene looks shifted the opposite
    way.

``"geomeans"``
    causarray's median of ratios (``comp_size_factor(method="geomeans")``)
    against the controls' geometric means of their non-zero counts, over the
    genes with a control mean of at least 2 that the cell counts. A median
    resists a minority of strongly changed genes. Keeping only well-counted
    genes lets it follow depth: a median of ratios of counts of 1 or 2
    captures only part of a depth difference.

``"deseq2"``
    DESeq2's median of ratios on the genes counted in every control cell
    (``estimateSizeFactors(geoMeans=...)`` with the controls as reference;
    DESeq2's default uses all samples). A perturbed cell uses the reference
    genes counted in every cell of its perturbation. This is the method for
    **pseudo-bulk and bulk** counts. Single cells rarely have more than a few
    dozen such genes (29 on Adamson, 6 on Huang-HCT116); with fewer than five
    it falls back to ``"geomeans"``.

Pass ``size_factors`` to use your own (scran's, or another tool's) instead.

**Which to use.** :doc:`notebooks/size_factor_comparison` compares the three
on semi-synthetic screens with known truth, in single cells and pseudo-bulk.
Library size follows depth best but fails under strong composition shifts (up
to 47 % of null pairs at p < 0.05, in single cells and pseudo-bulk alike). On
pseudo-bulk, ``"geomeans"`` and ``"deseq2"`` stay calibrated in every
scenario. In single cells, no method stays calibrated under a strong
composition shift.

* Single cells: keep the defaults (``"libsize"``, the floor chosen from the
  counts).
* Pseudo-bulk and bulk: use ``"geomeans"`` or ``"deseq2"``.
* Perturbations with large effects on highly expressed genes (strong
  activation, fitness genes): aggregate to pseudo-bulk units (several guides
  or donors per perturbation) and use ``"geomeans"``. At least compare such a
  perturbation's median log fold change over all genes across methods: a
  shift with ``"libsize"`` that ``"geomeans"`` does not show is a composition
  shift.

.. _mean-floor:

The mean floor
--------------

NB-GLM holds fitted means at least ``min_mu``, where DESeq2 does: while
fitting, in the means the gene-wise dispersions are fitted at, and in the
weights behind the Wald standard error.
DESeq2's 0.5 suits bulk counts. On sparse counts it is miscalibrated in both
directions: under weak perturbations too few null genes fall below p = 0.05
(1.4-1.9%), and when the groups differ in depth too many do (8-11%), with
genes of mean below one biased. 1e-6, DESeq2's single-cell setting, is
calibrated in both cases (numbers in :doc:`notebooks/size_factor_comparison`).

The default, ``min_mu=None``, chooses from the counts: **1e-6 when at least
half of the counts are zero, 0.5 otherwise**. The value used is in
``uns["min_mu"]``. The rule is about sparsity, not the kind of data: very
sparse pseudo-bulk units (Huang-HCT116's 25-cell units) still get 1e-6. Pass a
number to override it, e.g. 0.5 to match a default DESeq2 or PyDESeq2 run.

.. _pydeseq2-parity:

Matching PyDESeq2 or DESeq2
---------------------------

Given the same size factors and mean floor, crispyx's statistics agree with
PyDESeq2's: median difference in z 0.0004-0.004 on six screens (z correlation
0.997-0.9999; measured with crispyx 0.2.9 and PyDESeq2 before 0.7, see below),
about 0.001 on simulated data. With each tool's default floor (1e-6 here on
single cells, 0.5 in PyDESeq2) the median difference is 0.3-0.4. To compare
like with like:

1. Give both the same size factors (``dds.obs["size_factors"]`` in PyDESeq2,
   ``sizeFactors(dds) <- ...`` in DESeq2). A per-perturbation PyDESeq2 run
   otherwise recomputes them on each comparison's cells.
2. Give both the same floor (``min_mu`` / ``minmu``).
3. Set crispyx's expression filters to 0 (``min_pct_ctrl``, ``min_pct_pert``,
   ``min_mean_ctrl``, ``min_mean_pert``, ``min_cells_ctrl``,
   ``min_cells_pert``, ``min_total_count``) so the same genes are tested.
4. Compare p-values, not ``pvalue_adj``: crispyx applies Benjamini-Hochberg per
   perturbation without DESeq2's independent filtering.
5. Turn off Cook's outlier handling in PyDESeq2 (``refit_cooks=False``,
   ``cooks_filter=False``). crispyx does not replace outliers: on four Adamson
   perturbations PyDESeq2 replaced them in 4-15 of ~18,800 genes and changed
   the hits at q < 0.1 by 0-3.

Use PyDESeq2 0.7 or later for a comparison at a floor that binds, that is
with genes whose fitted mean is below ``min_mu`` in some cell. R DESeq2,
PyDESeq2 from 0.7 and crispyx from 0.2.10 build the Wald standard error from
the floored mean, and with covariates also the means the gene-wise
dispersions are fitted at. PyDESeq2 before 0.7, and crispyx before 0.2.10,
used the fitted mean itself, which gives a floored gene a larger standard
error. On simulated counts with a floor of 0.5, a quarter of the genes were
floored; between the two conventions their standard errors differed by 0.8%
at the median and at most 22% (z by up to 2.2), the calls at p < 0.05 were the
same, and the other genes agreed as above. At 1e-6 the floor holds only
shallow cells, for genes all but absent from their group: on 17 screens, at
most 0.06% of the tested entries, whose p-values differed by at most 1e-4
between the conventions, with the same calls at p < 0.05.

Gene-wise dispersions can still differ on sparse genes, most often in
pseudo-bulk: where the likelihood has a second mode at the lower bound
(1e-8), DESeq2's local search can stop there, while crispyx reports the
higher-likelihood dispersion. The tests hardly differ: on Tian CRISPRa
pseudo-bulk the median z difference was 0.001-0.015, the hits differed by a few
genes (crispyx found 13 for SPAST, PyDESeq2 16), and fake targets got the same
false hits.

LFC shrinkage
-------------

For more accurate log-fold change estimates, apply apeGLM shrinkage after
running the NB-GLM test. This two-step workflow matches DESeq2/PyDESeq2
best practices:

.. code-block:: python

   # Step 1: Run NB-GLM test
   result = cx.nb_glm_test(
       adata_ro,
       perturbation_column="perturbation",
   )

   # Step 2: Apply LFC shrinkage
   shrunk = cx.shrink_lfc(
       result.result_path,
       prior_scale_mode="global",  # or "per_comparison"
   )

The ``prior_scale_mode`` parameter controls how the shrinkage prior is estimated:

* ``"global"`` (default): Estimate a single prior scale from all comparisons.
  Recommended for CRISPR screens with many perturbations.
* ``"per_comparison"``: Estimate prior scale separately for each perturbation.
  May be more accurate when effect sizes vary substantially across perturbations.

You can also use ``cx.tl.shrink_lfc()`` for API consistency with other tools:

.. code-block:: python

   shrunk = cx.tl.shrink_lfc(
       result.result_path,
       prior_scale_mode="global",
   )

The default ``method="stats"`` takes each entry's posterior mode from its
MLE and standard error in closed form (``crispyx.de.glm.cauchy_map``: the
real roots of a cubic, the one with the lowest objective), so a result of a
hundred million entries shrinks in under a minute and every entry is at the
exact optimum.

For effects that did not come from one ``nb_glm_test`` file (several results
combined, a subset, another estimator's output with a standard error),
:func:`crispyx.tl.shrink_lfc_arrays` applies the same shrinkage to arrays
and returns the prior scale it used.

The prior scale is estimated from how much the fold changes vary beyond their
standard errors. Where few genes respond, that is a small difference between
two nearly equal numbers, and it moves strongly with the standard errors.
Simulated fold changes with a 1% larger standard error show it:

.. list-table::
   :header-rows: 1

   * - Entries with an effect
     - Prior scale
     - With 1% larger standard errors
     - Correlation of the shrunk fold changes
   * - 10%
     - 0.158
     - 0.157
     - 0.9998
   * - 1%
     - 0.048
     - 0.046
     - 0.986
   * - None
     - 0.001 (the bound)
     - 0.001
     - 1

A few entries then change by a lot, rather than all by a little. When two
versions of the same data are compared (two crispyx versions, two filters), pass
both the same ``prior_scale``. At the lower bound, 0.001, nearly every entry is
shrunk to the centre, and both functions warn.

Two arguments of ``shrink_lfc_arrays`` handle a case the prior
gets wrong: under a genome-wide prior scale (0.02 on a screen of thousands
of perturbations), apeGLM acts like a threshold, taking \|z\| of 3-5 to about
zero, and that also zeroes each perturbation's own knockdown, where a shift
is expected. ``exclude`` keeps those entries as given and leaves them out of
the prior estimate; ``floor`` raises a fold change at the fitted-mean floor
(every count zero in the perturbed cells: -7 on pseudo-bulk with
``min_mu=0.01``, -12 to -16 on cells) to a stated bound such as
``ln(0.5 / expected count)``, the strongest knockdown zero counts can show.

.. code-block:: python

   scale = np.log(2)                                        # 1.0 for a result with lfc_base="ln"
   ln_lfc = result.result.X[:] * scale                      # the MLE fold changes, unshrunk
   ln_se = result.result.layers["standard_error"][:] * scale
   own_target = np.zeros(ln_lfc.shape, dtype=bool)          # each row's target gene column
   shrunk = cx.tl.shrink_lfc_arrays(ln_lfc, ln_se, exclude=own_target)
   shrunk.lfc, shrunk.se, shrunk.prior_scale

On a screen where most perturbations move a gene the same way, a prior
centred on zero removes that shared response along with the noise.
``centre="pooled"`` treats the arrays as perturbations x genes and shrinks
each entry toward its gene's pooled fold change,
``ln(sum_p n_p exp(lfc_p) / sum_p n_p)`` with ``n_cells`` as the weights
``n_p``, and estimates the prior scale from the deviations. The weights must
not depend on the estimates: for a lowly expressed gene, a perturbation that
by chance has more reads has both a higher fold change and a smaller standard
error, so an inverse-variance mean of the fold changes is biased upward, and
on a real screen this made three quarters of the genes look up-regulated.
Two kinds of entry are left out of the centre: upward fold changes with a
standard error above 5 (where the dispersion is large, zero counts hardly
constrain a fit, and a single count lifts it far above the mean count it
reflects), and entries more than three standard errors from the centre,
found by iterating from the pool of every entry, so that a few strong
effects do not lift it while a response every perturbation shares stays in.
The pool also needs the perturbations with no count of a gene, at the
fitted-mean floor; the tests' default ``min_cells_pert=1`` leaves them NaN,
which keeps only the perturbations that happened to have a count of a rare
gene, so fit with ``min_cells_pert=0`` for a pooled centre. Those entries
are bounds, not estimates (about -7 to -16 on cells, standard error of 100
or more); the result's ``pts`` layer, the fraction of the perturbation's cells
expressing the gene, is 0 exactly there, so ``pts > 0`` tells them apart
without a threshold on the standard error.

.. code-block:: python

   labels = input_obs["perturbation"]                       # the counts file's obs
   cells = labels.value_counts().reindex(result.result.obs_names).to_numpy()
   shrunk = cx.tl.shrink_lfc_arrays(ln_lfc, ln_se, exclude=own_target,
                                    centre="pooled", n_cells=cells)
   shrunk.centre                                            # per gene
   estimable = np.isfinite(ln_lfc) & (result.result.layers["pts"][:] > 0)

:func:`crispyx.tl.shrink_lfc` takes the same ``exclude``, ``floor``,
``centre`` and ``n_cells`` on a result file (with the default
``method="stats"``), reading it a block of rows at a time; ``exclude`` may be
a scipy sparse matrix, and the pooled centre is written to
``var["shrinkage_centre"]``:

.. code-block:: python

   own_target = scipy.sparse.csr_matrix(own_target)        # one True per row
   shrunk = cx.tl.shrink_lfc(result.result_path, exclude=own_target,
                             centre="pooled", n_cells=cells)
