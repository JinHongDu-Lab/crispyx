Changelog
=========

Version 0.3.0
-------------

*Released 2027-01-01.* A breaking release: no compatibility with 0.2.x code paths or files.

**Breaking**

* Python 3.11-3.13. Python 3.10, whose support ended in October 2026, is no longer supported.
* Modules regrouped into subpackages, one per concern: ``crispyx.io`` (``files``, ``h5``, ``backed``, ``stream``, ``convert``, ``subset``, ``readers``, ``codec``), ``crispyx.preprocessing`` (``qc``, ``normalize``, ``metadata``, ``hvg``, ``embedding``, ``sample``), ``crispyx.de`` (a module per test: ``t_test``, ``wilcoxon``, ``nb_glm``, ``nb_offset``, ``logreg`` and ``shrink``, with ``result`` for their result class, ``driver`` for what they share and ``methods`` for ``rank_genes_groups``; ``overlap``, ``glm``, ``kernels``, ``statistics``, ``size_factors``, ``logistic``), ``crispyx.effects`` (``pseudobulk``, ``residual``, ``batch``) and ``crispyx.singlecell`` (``score``, ``programs``, ``cnv``, ``classify``). ``crispyx.data``, ``crispyx.qc``, ``crispyx.classify`` and the other flat modules are gone: import from ``crispyx`` (``cx.pp``, ``cx.pb``, ``cx.tl``, ``cx.pl`` and the top-level functions are unchanged), or from the new module.

  .. list-table::
     :header-rows: 1

     * - In 0.2
       - In 0.3.0
     * - ``cx.de.t_test``, ``wilcoxon_test``, ``nb_glm_test``, ``nb_offset_test``, ``shrink_lfc``
       - the same names in ``cx``: ``cx.t_test``, ... (``cx.de`` is now the subpackage, and ``cx.de.t_test`` the module that holds the test)
     * - ``cx.data.write_obs``, ``write_obs_columns``, ``write_filtered_subset``, ``convert_to_csr``, ``convert_to_csc``, ``read_backed``
       - the same names in ``cx``: ``cx.write_obs``, ...
     * - ``crispyx.classify.LogisticClassifier``, ``HierarchicalClassifier``
       - ``cx.LogisticClassifier``, ``cx.HierarchicalClassifier``
     * - ``crispyx.data`` (the rest)
       - ``crispyx.io``, ``crispyx.preprocessing.normalize``, ``crispyx.preprocessing.metadata``
     * - ``crispyx.glm``
       - ``crispyx.de.glm``
     * - ``crispyx.qc``, ``hvg``, ``sample``, ``dimred``
       - ``crispyx.preprocessing.qc``, ``hvg``, ``sample``, ``embedding``
     * - ``crispyx.pseudobulk``, ``residual``, ``batch``
       - ``crispyx.effects.pseudobulk``, ``residual``, ``batch``
     * - ``crispyx.score``, ``programs``, ``cnv``, ``classify``
       - ``crispyx.singlecell.score``, ``programs``, ``cnv``, ``classify``

* ``output_dir`` removed from every function but ``standardize_dataset``, whose cache it holds: ``output_path`` names the output, and without it the output is named from ``data_name`` (or the input) beside the input. ``cx.quality_control_summary`` writes its filtered file when given ``output_path`` or ``data_name``, and returns the masks only otherwise; ``shrink_lfc`` takes ``output_path``.
* Outputs and checkpoints of crispyx 0.2 are recomputed, never read: every output kind's schema is now the crispyx version that last changed it (``"0.3.0"``), and a 0.2 file carries an integer.
* DE results are 11-31% smaller. ``nb_glm_test`` and ``nb_offset_test`` no longer store ``logfoldchange_raw_ln`` and ``standard_error_ln``, which are ``X`` and ``standard_error`` times ln 2 (``shrink_lfc`` derives them), and the statistics that are only read are float32: z-scores, the Wilcoxon test's AUC, U and fold change, the logistic regression's scores, and the gene-wise and trend dispersions (``cx.pl.rank_genes_groups_df`` returns them as float64, as before). P-values, and the values a later step computes from, stay float64.
* ``shrink_lfc`` no longer takes ``batch_size``, which batched its apeGLM refits as joblib tasks: they run in one kernel, a gene per thread.
* Classifiers saved by crispyx 0.2 are refused by ``LogisticClassifier.load``, ``HierarchicalClassifier.load`` and ``celltypist(model=...)``: train them again. The training algorithm is unchanged, so the same cells, genes and settings give the same model. A saved model records its format.
* ``cx.pb.effects`` and ``cx.pb.normalized_effects`` on a file whose only group is the control raise, as the DE functions do, instead of writing an empty result; so does ``cx.pb.effects`` with ``perturbations`` naming only the control, as ``cx.pb.normalized_effects`` did. From cells, ``cx.pb.effects`` raises from ``obs``, before it reads the matrix.
* A ``data_name`` gets ``_cx_<suffix>`` appended unless it already ends with it: one ending in ``_<suffix>`` alone is no longer rewritten to end in ``_cx_<suffix>``, so ``qc_summary(data_name="screen_filtered")`` writes ``screen_filtered_cx_filtered.h5ad``, not ``screen_cx_filtered.h5ad``.
* ``calculate_adaptive_qc_thresholds`` (in ``crispyx.data`` in 0.2, never documented and called by nothing in crispyx) is removed: it sampled cells with NumPy's global random state, so two calls on a file of more cells than ``sample_size`` could give different thresholds. ``cx.pp.mad_outliers`` gives each sample's thresholds from its own cells.

**Added**

* ``cx.LogisticClassifier`` and ``cx.HierarchicalClassifier`` at the top level.
* With ``verbose=2``, ``nb_offset_test``, ``nb_glm_test`` (fitting on the cells), ``wilcoxon_test`` and ``t_test`` print their memory budget's ledger: what each step held, was given and freed.
* ``uns["cluster_variance_controls"]`` of ``nb_offset_test(cluster=...)``: each control guide's own ``tau^2`` and about the pooled one without it, those that raise it most first. One or two control guides that do change the cells can hold most of ``tau^2`` and make every perturbation's test conservative.
* ``cx.pp.scrub_multiplets`` marks barcode multiplets, the reverse of ``cx.pp.scrublet``'s doublets: barcodes of one guide and capture lane (droplet run) whose counts differ by no more than two samples of one pool of RNA, so one droplet or cell counted as several. It marks all but the deepest of each group in ``obs["predicted_multiplet"]`` where a match by chance is rare, which the file shows: pairs of two guides, and cells of one guide in two capture lanes, share no droplet. Where chance explains the matches, it marks none. ``obs["multiplet_score"]`` says how seldom a different cell would be as close, and ``obs["multiplet_status"]`` why a barcode was not compared. The file is read once whatever the memory limit.
* ``strata`` in ``pp.control_guide_correlation`` takes each guide's deviation from the controls of its own strata, so that guides that lie unevenly over lanes or donors no longer correlate through them. Strata of too few control guides to tell one from the others are left out, with a warning.

**Changed**

* Every scratch file comes from one helper, ``crispyx.io.files.scratch``: in the temporary directory when it is on disk and has room, else beside the output, named ``.cx_<function>_<pid>-<host>_*``. QC's chunk cache, the pseudo-bulk accumulators and copies, and the scratch files of ``infercnv``, ``copykat`` and ``celltypist`` used the temporary directory even when it was RAM-backed (``tmpfs``), where they counted against a job's memory, and the sweep after a killed run did not recognise them.
* ``cx.pb.aggregate`` keeps its profiles in memory when they fit in half the memory budget and sizes its chunks from what is left, as ``cx.pb.normalized_effects`` sizes its chunks from what its accumulators held in memory leave (``estimate_disk_usage`` gives the profiles' scratch file only when they do not fit); the profiles always went to a memory-mapped file, filled with zeros first, and ``cx.pb.normalized_effects`` sized its chunks from all of ``memory_limit_gb``.
* ``cx.pb.aggregate``, and ``cx.pb.effects`` from cells through it, read the matrix once: the check that its values are counts is made on each chunk as it is summed, where it took a pass of its own, a second read from disk for a file too large to stay in the page cache. ``method="mean_log1p"`` starts again from the first chunk when it meets a continuous value, which a log-normalised matrix shows in that chunk.
* Under a job's memory limit a file being read is evicted from the page cache only when it is larger than the memory the job has left (under ``memory.max``, and under ``memory.high`` where that is set as well); one that fits stays cached for the next pass. It was evicted whenever any limit was visible, however far off: ``nb_offset_test`` evicted its counts after every GB of its size-factor pass and again after its controls' pass, so it read a file from disk that was in memory before the call. Files being written are evicted as they go, as before. The memory a job has left no longer counts page cache read more than once as held.
* ``shrink_lfc`` and ``shrink_lfc_arrays`` warn when the prior scale they estimate from the whole result is at its lower bound, 0.001, where nearly every fold change is shrunk to the centre. The guide says how strongly the estimate moves with the standard errors when few genes respond, and advises one ``prior_scale`` for comparing two versions of the same data.
* ``estimate_disk_usage`` assesses a ``"tempdir"`` entry where the call would put its scratch file.
* ``estimate_disk_usage`` covers every function that warns about disk space but ``read_csv`` and ``read_text``, as a text table's non-zeros are known only once it is read: ``nb_offset_test``, ``qc_summary``, ``write_filtered_subset``, ``subsample``, ``downsample_counts``, ``recover_counts``, ``collapse_genes``, ``sort_by_perturbation``, ``compress_h5ad``, ``read_10x_h5``, ``infercnv``, ``copykat`` and ``nmf_programs`` join it (upper bounds where the size is known only once the data are read), and the DE estimates take ``groupby`` and ``reference``. No estimate counts the temporary copy a function streams an in-memory AnnData from, which ``estimate_disk_usage`` does not take. The estimates count the layers these calls write, and the temporary CSR copy of a CSC input.
* ``estimate_disk_usage`` covers ``pp.pca``, ``read_mtx`` and ``read_10x_mtx`` (sized from the file's header) and ``pp.concat_h5ad``, whose ``data`` is the list of its files.
* ``cx.pp.pca``'s covariance method finds its leading components by Lanczos (ARPACK's ``eigsh`` on the upper triangle) instead of LAPACK's full ``eigh``, with the same components to rounding: on Adamson's 65,282 cells and 19,568 genes the Lanczos solve takes 1.6 s instead of 95 s, and the PCA 57 s instead of 150 s. From one start vector Lanczos can miss a copy of a repeated eigenvalue and return a smaller one in its place, without an error, so its result is checked against the largest eigenvalue of the matrix deflated by the components it found, which adds 40-60% to the solve (60% at 19,568 genes); small matrices, a Lanczos run that does not converge and one that fails the check use ``eigh``.
* Without ``memory_limit_gb``, a call budgets the memory available less a reserve of a tenth of it (at least 1 GB) for the rest of the system, and a streaming pass that sees the system move more than 1 GB of memory to swap warns once a session.
* ``cx.pp.qc_summary`` without ``output_path`` or ``data_name`` writes the filtered file beside the input, named from it as every writer's output is, and returns it, instead of returning ``None``; ``cx.quality_control_summary`` still returns only the masks then.
* Each ``cx.pp``/``cx.pb``/``cx.tl``/``cx.pl`` entry is its function, so ``help()`` and the docs show its parameters, defaults and docstring, and a namespace call takes every argument the function takes. ``cx.pp.qc_summary`` takes every ``quality_control_summary`` argument with its defaults (``chunk_size`` is sized from the memory budget, was 2,048 cells); ``pca``, ``neighbors`` and ``umap`` take a path themselves, as the namespace entries did.
* The API reference lists each public function once, by namespace and topic, each on a page of its own with its signature and docstring, as Scanpy's does; the module dumps and private helpers leave it, and the guides' and docstrings' links point at those pages.
* Every public function and class documents each of its parameters, and every function what it returns; the most-used ones have examples, and a test runs every docstring example on the small screen in ``data/``.
* The README is an overview: what crispyx is, installation, the quick start and a table of what it does, each row linking its guide; the feature paragraphs and the cluster advice live in the docs.
* A page on disk use and drive wear: where crispyx writes, the steps that write most, swap, cluster storage and checking a drive; the memory model opens with how to choose ``memory_limit_gb``, and the differential expression guide with a table for choosing the method.
* The NB-GLM guide opens with how ``nb_glm_test`` and ``nb_offset_test`` differ and a table for choosing between them, and the covariate guide covers ``nb_offset_test``.
* ``nb_offset_test`` without ``covariates`` weighs the control cells of its baseline as it weighs a perturbation's. The baseline was ``sum y / sum s``, so a gene whose counts are not proportional to depth had a small fold change in any group of cells, controls included, and null z-scores grew with the group: on control cells of a T-cell screen split at random, their spread was 1.03, 1.10 and 1.20 in groups of 100, 300 and 1,000 cells, now 0.99, 1.01 and 1.03. Each gene's fold changes shift by one amount, nearly the same for every perturbation of a screen: below 0.05 (ln) for nearly all genes, but 0.1 to 0.9 for a few that follow a cell state that goes with depth, whose calls in many perturbations at once can disappear.
* ``nb_offset_test(cluster=...)`` estimates ``tau^2`` from the control guides (the controls' clusters, when few other cells are in them and they are worth 10 of equal size or more), so a screen with one guide per target can use it; where there are too few control guides, a warning says that it comes from the perturbations. The perturbations' guides, its only source before, also differ by unequal knockdown or by the promoter they target, which went into every standard error: in a screen with two-promoter targets the null z-scores had 0.43 of their proper spread, now 0.98.
* ``nb_offset_test(cluster=...)`` leaves perturbations with a clear effect on a gene (three standard errors) out of its ``tau^2`` where that still comes from the perturbations, as for donors or with ``covariates``.
* ``nb_offset_test``'s standard error includes the control baseline's own variance, ``sqrt(1/I + V_base)`` by the delta method (with ``strata`` through each stratum's control total and the pooled mean, with ``covariates`` through the controls' coefficient covariance); with ``cluster``, ``tau^2`` no longer takes the baseline's error for a cluster effect. The standard error rises by about ``sqrt(1 + N_pert/N_ctrl)``, a perturbation's cells over the control cells: under 1% with tens of thousands of controls, and twofold with three times as many perturbed cells as controls. The z-scores' variance was inflated by the square of that (up to 5 with 50 controls against 200 cells); they now match ``nb_glm_test``'s to a few percent. Fold changes do not change, and fewer genes pass a threshold where the ratio is not small, so refit before comparing with a 0.2 result. With ``covariates`` the controls' coefficient information (genes x columns², float64) is held for the run and counted in the memory budget; a ``MemoryError`` names it when it alone would take over 90%.
* apeGLM's refits (``nb_glm_test(lfc_shrinkage_type="apeglm")``, ``shrink_lfc(method="full")``) run in one numba kernel by Newton's method, a gene per thread, instead of SciPy's L-BFGS-B a gene at a time: on 20,500 cells, 3.4 ms a gene on one thread instead of 11.8, and 4,000 genes in 0.7 s on 32 cores. ``nb_glm_test`` with apeGLM on two perturbations of that screen takes 21 s instead of 116 s on 32 cores, and ``shrink_lfc(method="full")`` 1.8 s instead of 5.8 s.
* apeGLM's posterior standard errors (``standard_error`` after ``nb_glm_test(lfc_shrinkage_type="apeglm")`` or ``shrink_lfc(method="full")``) come from the observed information plus the priors' curvature, as PyDESeq2's ``lfc_shrink`` does, instead of the expected information. They match PyDESeq2's to 5e-5, where they were 0.2% apart at the median and up to 31%. On simulated screens they change by 0.1-0.2% at the median, by over 1% for 3-5% of genes, and by up to 40%. Where the information is weak, the Cauchy prior's negative curvature made the variance negative, and the standard error was reported as 1e-5 for a clear shrunk fold change (11 of 4,000 random genes; one perturbed cell with 1,544 counts gave a shrunk 3.3 with 1e-5, now 1.7). Where the Hessian is not positive definite the standard error is NaN (no unfloored refit of 16,000, 1 floored refit of 5,000).
* ``cx.tl.score_genes`` reads its next chunk while it sums the current one: 19% faster on 60,000 cells.
* ``wilcoxon_test`` converting a CSR file (``format_mismatch_policy="convert"``, or ``"auto"`` deciding to) reads it once into memory as CSC when that copy fits in half of what its budget leaves after a gene chunk, instead of writing a temporary CSC file and reading it back: 3.2 s instead of 4.4 s on 250 million non-zeros, and nothing written. The ledger lists the copy, and ``estimate_disk_usage`` gives no scratch entry for it.

**Fixed**

* ``wilcoxon_test``'s automatic gene chunk takes 15% of ``memory_limit_gb`` as given, within the job's allocation (a cgroup's limit, else Slurm's), so that a resumed run resolves the chunk its checkpoint was written in, as the memory guide says of a resumable run's chunks; only when what the job holds leaves less free than that chunk does it take 15% of what is free, and a checkpoint written in the other chunk is then discarded. The chunk is counted in the call's memory budget, with a 64 MB block of a CSR file read by gene, and a CSC copy of ``X`` is kept in memory only when it fits half of what they leave. Before, a limit above the job's allocation sized chunks for memory the job did not have.
* A partial output (``.<name>.<pid>-<host>.partial``) that a killed run left beside its file is removed by the next crispyx call that writes to that folder, once it has gone a day untouched and its process is gone, as its scratch files are; ``pp.pca``'s and ``infercnv``'s in-place partials carry the host as well.
* Messages name no host and no temporary path, so a notebook's saved output names no machine: the sweep of files that killed runs left reports their number and size, a scratch file in the temporary directory is said to be there, one beside an output in the folder as given (not the absolute path Python's ``tempfile`` makes of it), and an output refused as incomplete is named as itself, not as its partial file.
* The README's and the quick start's first run and the QC guide's example run as written, on the small screen in ``data/``; a test runs every example marked to run.
* A checkpoint is written only after the results it lists are on the disk (``fsync``); before, a resume after a power loss could read as zeros work its checkpoint listed as done.
* ``cx.tl.ingest`` on Scanpy 1.13, whose ``Ingest`` passes its neighbour index an ``rng``.
* ``t_test``, and ``wilcoxon_test`` with the rest as reference, no longer raise pandas 3's ``Pandas4Warning`` when a cell's label is not a tested group (an untested perturbation or an unlabelled cell), which pandas 4 will make an error: they find each cell's group with ``Index.get_indexer`` instead of a ``Categorical`` over the tested groups. The tests now fail on that warning from crispyx's own code.
* ``read_mtx`` and ``read_10x_mtx`` pass ``pandas.read_csv`` no ``float_precision`` on pandas 3.1 or later, which parses every float correctly rounded and deprecates the argument (``Pandas4Warning``) that pandas 4 removes; before 3.1 they still ask for the correctly rounded converter.
* ``cx.tl.ingest`` onto a UMAP with umap-learn 0.6.1, whose ``transform`` reads the reference's graph (``graph_``), which Scanpy's ``Ingest`` (to 1.13.1) does not set: it failed with an ``AttributeError``, as Scanpy's own ``sc.tl.ingest`` does. The reference's connectivities are now passed as that graph.
* ``cx.tl.rank_genes_groups`` passes every option of its method's function through; before, ``nb_glm``'s ``min_cells_ctrl``, ``min_cells_pert``, ``size_factors``, ``lfc_shrinkage_type``, ``lfc_base`` and ``profiling``, and every method's ``scanpy_format``, raised ``TypeError``.
* ``nb_glm_test`` on a file it sorts by perturbation, without ``output_path``, names its result after that file as documented, not after the sorted copy, and a repeated call reuses it; before, it fitted again every time.
* ``shrink_lfc`` on a result that ``nb_glm_test(lfc_shrinkage_type="apeglm")`` had shrunk started from its posterior standard errors, some 15% smaller than the MLE's it needs. A shrunk result now keeps the MLE's in ``standard_error_raw``, beside ``logfoldchange_raw``, so shrinking it again gives what shrinking the unshrunk result does. ``shrink_lfc`` refuses a result crispyx 0.2 shrank, which keeps them under another name.
* apeGLM's fold changes are each gene's posterior mode. Under a small prior scale the posterior can also have a lower mode near no effect, which a refit from the MLE alone missed (9 of 23,238 refits on a test screen kept fold changes of 0.5 to 1.6 where the mode is under 0.07), and L-BFGS-B stopped short of the mode in about half of the others, by under 0.01 (natural log). A refit without a floor that starts from an MLE fitted with one (``nb_glm_test(lfc_shrinkage_type="apeglm")`` and ``shrink_lfc(method="full")`` on counts whose ``min_mu`` is 0.5) also runs from the likelihood's own maximum when it ends near no effect: it could otherwise miss the mode further out, by up to 2.6 (log2) in simulated sparse counts. With a mean floor (``shrink_lfc(method="full", min_mu=...)``) the posterior can also have modes on the floor's kinks and between them, away from both the MLE and no effect, which L-BFGS-B missed in 6% of simulated knockdown refits, some by a fold change of 2: a floored refit also scans the shrunk fold change over at most 200 of the kinks and runs again from the scan's two lowest basins, then, where a run ended with a cell's mean near the floor, on the floor softened: from those basins, from the lowest end (once to polish it and once following the minimum as a wide softening narrows), and last from where the higher of its first two runs stopped, which replaces the result only where it ends lower still. With min_mu above every size factor, the floor holds every cell at no effect, where the likelihood is flat and a run that reaches it stays: a refit then also compares no effect and, where its result holds every cell at the floor, runs again from that plateau's edge and scans three lines out of it, each replacing the result only where it ends lower. On one thread, this makes simulated blocks' refits at min_mu 2 (log size factors of standard deviation 0.1), where a fifth to over a quarter of the genes end on the plateau, 25% to 52% slower, and at min_mu 5, where over half do, 84% to 163% slower. It reaches the mode in all of 6,000 simulated knockdown, knockout and bulk refits (min_mu 0.5, and 1e-6 for the knockouts), and can still miss a lower mode that only moving the intercept reaches, where a third or more of a gene's cells are at the floor and their size factors vary: 19 of 3,600 simulated refits of 20 to 56 control and 16 to 40 perturbed cells and 3 of 1,000 refits of simulated screens (min_mu 0.5), and 3 of 857 random two-group designs (min_mu 0.1 to 1), by up to 0.1 in the fold change; with one size factor, 2 of 23,200 refits missed (min_mu 0.1 to 1), by under 0.002 in the objective. With min_mu below the largest size factor, a refit of a gene of few counts can end at the edge of the plateau where the floor holds every cell, with a fold change near 0, and stays there when a lower mode lies off the plateau: 5 of 10,400 refits of simulated screens' genes of median mean 0.3 or 1 (min_mu 0.5), by up to 0.16 in the fold change, and at least 115 of 36,000 random refits of genes of few counts (min_mu 0.1 to 1), by up to 0.6. With min_mu 2 to 10, above every size factor, 31 of 23,095 simulated refits (log size factors of standard deviation 0 to 0.5) and 1 of 3,592 more with one size factor missed: 5 a mode beside the plateau, by under 0.05 in the objective, and 27 a mode a few kinks away, by up to 11 in the objective where 5 control cells are at the floor. Its cost grows linearly with the cells, mostly the perturbed ones: on one thread, about 6 microseconds a control and 13 a perturbed cell per gene at min_mu 0.5 (32 ms a gene with 2,000 of each, 270 ms with 20,500 perturbed cells; 12 and 116 ms at min_mu 1e-6), where an unfloored refit takes 0.5 and 2.6 ms.
* A sparse file read across its slow axis (a CSR file by gene: ``wilcoxon_test``, ``tl.batch_process``; a CSC file by cell: QC, normalisation, the cell-level tests) holds each chunk and a 64 MB block, not the whole matrix: anndata's slicing read all of its values and indices into memory for every chunk, so a call could exceed ``memory_limit_gb`` by the size of the matrix. ``wilcoxon_test``'s ledger lists the block.
* The cells that ``nb_glm_test``, ``nb_offset_test``, ``shrink_lfc(method="full")``, ``pb.aggregate``, ``pp.control_guide_correlation``, ``pp.scrublet``, ``tl.cnv_summary`` and ``pl.chromosome_heatmap`` read from a CSC file are gathered from blocks of its genes, holding those cells and a block, instead of the whole matrix for each group or chunk of cells.
* ``nb_offset_test`` raises when a control or a tested perturbation's cell has no ``strata`` or covariate value, as ``residual_effects`` does, instead of making the missing value a level named "nan" (pandas 2) or failing with an unrelated error (pandas 3); ``residual_effects`` reports a control's missing covariate on pandas 3 too.
* ``nb_offset_test(cluster=...)`` needs a cluster only for the cells it tests: a cell without a label, or of a perturbation left out of ``perturbations``, raised when it had none.
* ``wilcoxon_test(batch_column=...)`` warns about the controls and tested cells without a batch, not about cells without a label, which it leaves out anyway.
* A cell without a perturbation label belongs to no perturbation, on pandas 2 as on pandas 3: ``qc_summary`` and ``pp.filter_perturbations`` drop it, ``tl.batch_process`` makes no group of it and ``pl.qc_perturbation_counts`` no bar. Before, pandas 2 made such cells a group named "nan", and on pandas 3 inferring the control label and ``sort_by_perturbation`` (which ``nb_glm_test`` and ``nb_offset_test`` call on a large, scattered file) raised a ``TypeError``.
* ``tl.batch_process`` warns about missing batches among the cells its groups and reference use, as ``wilcoxon_test`` does.
* ``pp.subsample`` draws no cell without a value in ``groupby`` or ``unit``, as ``DataFrame.groupby`` leaves such a cell out, and warns how many there are; before, those cells made a stratum of their own, and on pandas 3 a missing ``unit`` raised a ``TypeError``.
* A gene without a symbol in ``gene_name_column`` is named by its ``var_name`` in results; pandas 2 named it "nan", and on pandas 3 the result could not be written.
* ``normalise_perturbation_labels`` leaves a missing label missing, as pandas 3 did; pandas 2 wrote it as the label "nan".
* ``pl.dotplot(dendrogram=True)`` on a file raises no ``FutureWarning`` on Scanpy 1.13, which renamed ``tl.dendrogram``'s ``use_rep`` to ``use``.
* ``cx.tl.leiden``, and ``cx.tl.celltypist``'s majority voting without ``over_clustering``, raise no ``FutureWarning`` on Scanpy 1.13, which deprecates ``tl.leiden``'s ``neighbors_key`` and ``key_added`` for ``use`` and ``out``; crispyx's own ``neighbors_key`` and ``key_added`` are unchanged.
* ``tl.rank_genes_groups(method="logreg")`` scores each group by its own coefficients. When the control did not sort last among the labels, or ``perturbations`` was not in sorted order, a group could take another class's; a control named in ``perturbations`` is left out, as the other tests do, instead of raising.
* ``tl.rank_genes_groups(method="logreg", reference="rest")`` raises on a group named "rest", as the Wilcoxon and t-tests do; it left that group's cells out of the model and the result.
* ``estimate_disk_usage`` and the disk warnings of ``t_test``, ``wilcoxon_test``, ``nb_glm_test`` and ``nb_offset_test`` count the result once, as the run fills its file in place, and Scanpy's copy with ``scanpy_format``; ``wilcoxon_test``'s matrices count up to the HDF5 chunks they are stored in, which are allocated whole at the edges too (400 groups x 4,097 genes in chunks of 4,096 genes take 2.08 times their values). They counted the result twice, as when partial results were kept beside the output, and left Scanpy's copy out: without ``scanpy_format`` the estimates were 2.0-2.6 times the file, so a call could warn of too little space, or of a write over 20 GB, for a result that fit or was smaller. ``nb_glm_test``'s estimate follows its ``lfc_shrinkage_type``, and ``nb_offset_test``'s its ``cluster``, ``cell_mask`` and ``gene_mask``.
* At the default floor of 1e-6, ``nb_glm_test`` floors some cells, contrary to the NB-GLM guide and the 0.2.10 entry: shallow cells, for genes all but absent from their group. On 17 screens, building the standard error from the floored mean (0.2.10) changed at most 0.06% of the tested entries, their p-values by at most 1e-4, and no call at p < 0.05. The guide says so now.
* ``t_test`` counts the sums it holds for the run, each group's sums, squares and expressing cells for every gene (20 bytes per group and gene: 6.6 GB for 10,000 perturbations of 33,000 genes), in its memory budget, sizes its cell chunk from what they leave, and raises ``MemoryError`` before the pass when they alone exceed the budget; it sized the chunk from ``memory_limit_gb`` alone.
* ``cx.pb.normalized_effects`` counts its result in the memory budget, ``perturbations x genes`` float64 for each of its matrices (the effect and the profile; the matched control's with ``batch_column``; two standard errors with ``"mean_log1p"``), and the blocks it finalises the result in: as many (perturbation, batch) pairs as the budget holds beside the result and the accumulators held in memory, 7 float64 temporaries per pair and gene (10 with ``"mean_log1p"``). It raises ``MemoryError`` before reading the matrix when the result and one perturbation's block exceed the budget, as ``residual_effects`` does, and so does its ``estimate_disk_usage``; it keeps its accumulators in memory only when they fit in half the budget and, beside the result and that block, in all of it. It allocated the result, uncounted, beside accumulators that could hold half the budget, and finalised it in blocks of 256 MB a temporary whatever the budget, so a call could pass ``memory_limit_gb`` by the size of the result and of up to ten such temporaries.
* ``estimate_disk_usage("residual_effects")`` raises the ``MemoryError`` the call raises when its arrays do not fit in the memory budget, from the same check on the design the call would fit (it takes ``covariates``, which it now needs as the call does, ``gene_name_column`` and ``n_jobs``), and its ``ValueError`` for a covariate listed twice; it gave the sizes of a call that refuses to run.
* A group named more than once in ``perturbations`` raises a ``ValueError`` that names it, in ``t_test``, ``wilcoxon_test``, ``nb_glm_test``, ``nb_offset_test``, ``tl.rank_genes_groups(method="logreg")``, ``pb.normalized_effects``, ``pb.effects`` and their disk estimates; pandas (an index that is not unique) or anndata (repeated obs names in the result) raised an unrelated error, and ``pb.effects`` dropped the repeat.
* ``cx.pb.effects`` raises on a requested perturbation the data lack, as ``cx.pb.aggregate`` and ``residual_effects`` do, instead of leaving it out without a word. ``cx.pb.aggregate``, ``cx.pb.effects`` and the logistic regression test tell two calls given iterators of ``perturbations`` apart by the names in them; a call could reuse the output of another selection.
* Quality control that streams the file, or returns only masks, counts each gene over the kept cells alone, as the in-memory path and Scanpy do. Cells that failed ``min_genes`` were counted too when no output or a streamed one was written, so a gene seen mostly in them could be kept. The in-memory path reports the counts of the genes it drops, instead of 0.
* ``cx.pl.pca`` and ``cx.pl.umap`` on a file colour by a gene, from ``raw``, ``X`` or a layer as Scanpy does, and use the file's stored colours; a gene named by an integer was drawn as zeros and any other raised. With the other PCA plots, they close the file they read, also when they fail.
* ``cx.pl.volcano`` and ``cx.pl.ma`` draw only ``group``'s rows of a ``de_df`` holding several groups. ``cx.pl.ma`` takes ``gene_name_column``, for a result whose genes are named by that ``var`` column, and leaves out genes whose name is repeated, with a warning, where it raised. The DE plots and ``cx.pl.rank_genes_groups_df`` take a ``RankGenesGroupsResult``.
* ``convert_to_csc``, ``convert_to_csr``, ``compress_h5ad`` and ``standardize_dataset`` copy a file anndata 0.7 wrote with a categorical column in ``raw.var`` or in a table of ``uns``; the copy could not be read, or ``compress_h5ad`` refused the file.
* Functions that write a subset, a sorted copy or a normalised file keep sparse matrices and DataFrames in ``obsm`` and ``varm`` as they are; sparse ones raised, and DataFrames lost their column names and types.
* ``nb_offset_test`` no longer reports a gene whose controls' mean lies below ``min_mu`` as up-regulated. Without ``covariates``, the perturbation's mean was held up to the floor and the controls' was not, so at ``min_mu`` 0.5 (the default when fewer than half the counts are zero, as in pseudo-bulk) a gene of mean 0.1 with no effect had a log2 fold change of 2 at p 1e-16. Such a gene's fold change is now its estimate, or 0 when that is negative.
* ``shrink_lfc`` refuses an ``output_path`` or ``data_name`` that names the counts its result was computed from, or the input they are a sorted copy of; it replaced them with the shrunk result without a word. ``nb_glm_test`` and ``nb_offset_test`` refuse one that names the sorted copy they read, ``cx.read_10x_mtx`` one that names its barcode or feature file, and ``cx.pb.effects`` a ``bulk_output_path`` equal to its ``output_path``.
* A CellTypist model trained with scikit-learn 1.10 at its default strength is read; its ``C``, now stored as ``'deprecated'``, raised.
* apeGLM's refit without a floor of a gene with no count in the perturbed cells (tested with ``min_cells_pert=0``) stops at its posterior mode; under a small prior scale it could step over it to a fold change near 0. In 4,200 simulated refits, half of them knockouts, it missed none, where it had missed 47.
* A ``chunk_size`` below 1 raises instead of writing an empty matrix or never ending. ``wilcoxon_test`` takes a NumPy integer.
* A view of a backed AnnData (``adata[cells]``) raises a ``ValueError``, where crispyx read its whole file; write the subset first, or pass ``view.to_memory()`` where the function takes an AnnData in memory. ``cx.pl.pca`` and ``cx.pl.umap`` draw a view's own cells.
* ``estimate_disk_usage("sort_by_perturbation")`` and the function's warning size the copy uncompressed, as it is written, and ``estimate_disk_usage("compress_h5ad")`` assesses the folder of ``dst``.
* ``tl.rank_genes_groups(method="logreg")`` against the rest with ``perturbations`` gives ``logfoldchanges`` and ``pts_rest`` against every other labelled cell, those of the groups left out too, as ``t_test`` does and its docstring says; they compared each group with the other selected groups only. The model is still fitted on the selected groups, as Scanpy's.
* ``nb_glm_test`` raises when a control or a tested perturbation's cell has no value of a covariate, as ``nb_offset_test`` does, instead of fitting the cell in a categorical covariate's reference level, or failing every perturbation with a linear-algebra error for a numeric covariate; a cell no fit reads may still lack one.
* ``nb_glm_test``'s worker processes get the input by its absolute path. Given a relative path, or an in-memory AnnData written beside a relative ``output_path``, a call after the working directory changed reached its file only from workers started there: those joblib keeps from an earlier call read nothing, and every perturbation they fitted came back NaN.
* ``sort_by_perturbation``, and the NB-GLM tests that sort a large scattered input first, reuse a sorted copy whether the control label is given or left to be found, refuse a control label that names no cell before writing anything, and announce once a control label they find: a copy made one way was written again, whole, the other, a mistyped label wrote it again, ordered by that label, before the test failed, and a label found was announced by each step that looked for it, up to three times.
* ``nb_offset_test`` with a ``cell_mask`` looks for the control label among the cells kept also on an input large and scattered enough to be sorted first, and refuses one that no kept cell carries before sorting: the sort looked for it among every cell, so a second control-like label outside the mask raised, and a label that only cells outside the mask carry wrote the sorted copy again, ordered by it, before the test failed.
* ``nb_glm_test`` and ``nb_offset_test`` no longer replace a file at the name of the sorted copy they write of a large scattered input (``<name>_sorted.h5ad``) that is not marked as such a copy (``uns["crispyx"]``), a dangling link included, which they replaced silently: they raise a ``FileExistsError`` naming it. The copy itself is crispyx's, written again when the input or the sort changes.
* ``write_filtered_subset``, and the files of ``pp.subsample``, ``pp.qc_summary``, ``pp.compare_controls``, ``pp.normalize_total_log1p``, ``pp.downsample_counts``, ``pp.recover_counts`` and ``pp.collapse_genes``, no longer carry their source's provenance stamp (``uns["crispyx"]``), as those of ``pp.concat_h5ad`` already did not: a file derived from a sorted copy passed for that copy, so an NB-GLM test could take a subset of it at the copy's name for the sorted copy of the whole input.
* A write whose output path is a link, to a file, a folder or nothing, checks the free space of the folder holding the link, where the output is written before it replaces the link, as ``estimate_disk_usage`` does, not that of the place the link points to. ``tl.batch_process``, which fills its output in place through such a link, checks that place, and so does ``estimate_disk_usage`` for its ``output_path``.
* An output written under a hidden ``.partial`` name whose final rename fails (onto a file another program holds open on Windows, say) removes that partial file, as a write that fails earlier does, instead of leaving it for the sweep a day later.
* ``tl.batch_process`` with ``resume=True`` whose checkpoint records progress but whose output is missing warns that it starts over, and no longer counts in ``obs["n_batches_used"]`` the batches the checkpoint records as used.
* ``tl.batch_process`` refuses, before it touches its checkpoint, an output path that is a link into a folder that does not exist (a volume not mounted, say), and with ``resume=True`` one that is a link to no file while the checkpoint records progress (a mount point left empty, or a loop of links): a resume deleted the checkpoint, then failed to write or started over where the link pointed.
* ``tl.batch_process`` with ``resume=True`` and ``force=True`` recomputes a finished output, which it "resumed" with nothing left to do, writing ``obs["n_batches_used"]`` as zeros; it continues an unfinished one at the gene-chunk width it was written with, as without ``force``, instead of starting it over under another ``memory_limit_gb``, and recomputes one it cannot read as an h5ad (truncated, missing its ``obs`` or ``var``, or holding a layer of another shape), which raised where a checkpoint or a finished chunk lay beside it. With or without ``force``, a resume starts over, saying why, an unfinished output that lacks ``X`` or a layer it fills, or holds an ``X`` that is not a dense array of the output's shape, where it raised, or kept a wider ``X``'s extra columns. A resume that starts over instead (its output finished, or killed before a gene chunk was recorded, say) is sized by the call's ``memory_limit_gb``, not by the gene-chunk width of the output it replaces. After recovering progress by scanning the output it advises ``force=True`` with ``resume=False`` for an exact recount, not ``force=True``, which a resume passed over; it advises ``resume=True`` only for an unfinished output from the same call, input and gene-chunk width, never to a call that passed it, and announces a resume only once it resumes.
* ``tl.batch_process`` with ``resume=True`` takes its progress from a checkpoint only when it was written for the output at its path, which each run now marks with the checkpoint's id: a checkpoint left beside a link by a run that wrote elsewhere (under an empty mount point, say) made a resume skip gene chunks the output never had and return it marked complete with them empty.
* With HDF5's file locking on, as it is by default, a call that would write over or remove a file another process holds open, or read one another process is writing, raises ``BlockingIOError`` naming the file and leaves it as it is. The reads that decide whether a ``tl.batch_process`` or DE resume can continue, and whether an existing output can be reused, took a file another process was writing for a damaged, unfinished or foreign one, so a resume started over, deleting its checkpoint and progress, and a reuse check recomputed the output. ``tl.batch_process`` wrote over an output another process held open, even to read it, which HDF5 truncates to nothing before it finds the file locked; and a DE call run twice on one output (a job submitted twice, say) discarded the first run's work folder, so the two runs mixed their rows into one result that later calls reused.
* ``tl.batch_process`` refuses, before it writes anything, a reducer whose ``channels`` is a string rather than a tuple of names, or whose channel names repeat, contain ``/`` or a NUL character, are empty or ``.`` after the first (which fills ``X``, so names no layer), or put one channel's values where another's weights go (a channel ``x`` beside one named ``x_weight_sum``): such a run failed after replacing its output, or wrote a channel over another's weights, or outside ``layers``, without a word.
* On Python 3.11 and 3.12, the free-space check of a write whose output path runs through a loop of links no longer raises a ``RuntimeError``; it never raises.
* ``nb_glm_test`` and ``nb_offset_test`` record their counts by a path relative to the result's folder (``uns["original_dataset_path"]``) and by their absolute path, with their size and modification time. ``shrink_lfc(method="full")`` looks for them from the folder of the file the result is and of each symlink on the way to it, then at their absolute path, and refuses a file of another size or modification time, before any work and again once it has the file open, as it refuses a result written before 0.3.0, which records neither; ``shrink_lfc`` names them again from its own output's folder, with the size and time it checked. The path was stored as the call was given it and read from ``shrink_lfc``'s working directory, so ``method="full"`` run from another one refitted on whatever file had that name there, or found none, and a sorted copy written again, sorted by another column, was refitted with the size factors of the old order. A resumed run records the counts it read last, such as a perturbation-sorted copy made again since the interruption.
* A result computed from an in-memory AnnData names no temporary file: its fingerprint (``uns["crispyx"]["fingerprint"]``) records the input as an in-memory AnnData, which, as the copy is new on every call, is never the input of another call's result, so such a result is never reused; and ``nb_glm_test`` and ``nb_offset_test`` leave out ``uns["original_dataset_path"]``. They named the temporary copy the call read, an absolute path that named the machine and was removed when the call returned, and ``shrink_lfc(method="full")`` then asked for that file to be moved back; it now says it needs a result computed from a file.
* ``shrink_lfc`` raises on an unknown ``method`` or ``prior_scale_mode``: ``method="Full"`` copied the result and then failed with a ``KeyError``, and ``prior_scale_mode="per-comparison"`` gave each comparison its own prior with ``method="stats"`` but the global one with ``"full"``.
* ``estimate_disk_usage("shrink_lfc")`` counts what ``shrink_lfc``'s own disk warning does, the copy of the result and the two float64 layers it adds: it counted every matrix of the result as float64, plus 10%, about 20% more than the warning on a large result.
* A run touches each scratch file and partial output it holds every hour until it lets it go, so a crispyx call on another machine that writes to the same folder no longer takes a file the run has only read for a day (the copy ``format_mismatch_policy="convert"`` makes, an in-memory input's copy) for a killed run's and removes it.
* ``compress_h5ad`` writing a ``standardize_dataset`` output to another folder links each matrix to the object its link reads, at the end of any chain of links (a standardized file of a standardized file) and in the file a symlink points to, named relative to that folder (an absolute link stays absolute, naming that file too), and ``verify`` compares the file and object each link reads rather than the link's text; the links were copied as written, naming the source from the original folder, so the copy's ``X`` and layers could not be opened.
* ``standardize_dataset`` writing into a folder reached through a symlink links its matrices to the source from where the folder really is: it named the source relative to the folder's name, but the operating system climbs a link's ``..`` from the folder's real place, so the file's ``X`` and layers could not be opened. A source that is itself a symlink is linked by the file it points to, so repointing the symlink to another version does not pair the file's metadata with that version's matrices.
* ``sort_by_perturbation`` of a CSC file reads fewer than ``chunk_size`` genes at a time where that many hold more non-zeros than the half of ``memory_limit_gb`` its row bands leave; it read ``chunk_size`` genes (4,096 by default) whatever they held, with an 8-byte output row for each non-zero, outside the budget.
* Where page cache counts against the memory limit (a Slurm job), ``convert_to_csr``, ``convert_to_csc``, ``format_mismatch_policy="convert"`` and ``sort_by_perturbation`` read each band they spilled back in pieces no larger than the band, dropping each before reading the next: they read 2**25 non-zeros at a time (0.4 to 0.5 GB), or the whole spill file of a band with fewer, larger than the band, and held the previous piece while reading the next, which went past ``memory_limit_gb`` at limits under about 2 GB and to nearly twice it below 1 GB.
* ``write_filtered_subset``, and ``qc_summary``, ``subsample`` and ``concat_h5ad`` writing through it, and ``downsample_counts`` check free disk against a ``float64`` or ``int64`` matrix at 8 bytes a value, and ``downsample_counts`` and ``recover_counts`` against an output of 2**31 non-zeros or more at 8 bytes an index; they counted 4 bytes for each.
* ``cx.AnnData(path).uns`` lists its keys from the file and reads only the key asked for, as ``obs`` and ``var`` read only their table; it read every ``uns`` entry and ``obsm``, ``varm``, ``obsp`` and ``varp`` into memory, and held them while the object lived.
* ``read_10x_mtx`` with ``gex_only=True`` on a folder whose features include no ``Gene Expression`` row raises, as ``read_10x_h5`` does, instead of writing a file of no genes.
* ``nb_glm_test`` and ``nb_offset_test``, reading a CSR or dense file's controls, and ``pb.effects``, reading CSR profiles, build the CSC copy's indices as int64 from the start when it has 2**31 non-zeros or more; scipy copied the int32 indices into int64 and held both, 4 bytes more per non-zero (8.6 GB at 2**31).
* ``estimate_disk_usage`` gives a ``"tempdir"`` entry for ``cx.pb.normalized_effects``' accumulators only when the call puts them on disk, when they do not fit in half the memory budget or, beside the result and the finalisation's smallest block, in all of it (it takes ``memory_limit_gb``); sizes ``cx.pb.aggregate``'s profiles from the cells in ``cell_mask`` and the genes in ``gene_mask``; and counts ``cx.pb.effects``' result as its ``"output"`` and its scratch files under ``"tempdir"``: a CSR pseudo-bulk's CSC copy when its values do not fit in memory and, from cells, the file of profiles it aggregates first, the profiles while it sums them when they do not fit in half the memory budget, and that file's CSC copy, in one scratch folder the call places with room for them all, as it places ``cx.pb.normalized_effects``' two accumulators. Profiles kept at ``bulk_output_path`` are a ``"bulk_output"`` entry, assessed at that path's folder. It always gave the accumulators, sized ``cx.pb.aggregate``'s profiles from every cell and gene, gave a pseudo-bulk file's effects under ``"tempdir"``, and from cells gave the profiles as the output, assessed at the output's folder, and not the effects.
* ``estimate_disk_usage`` for ``cx.pb.aggregate``, and for ``cx.pb.effects`` on cell-level input, names a grouping column the file does not have, with the columns it has, as the calls do; it raised pandas' ``KeyError`` (``"['lane'] not in index"``), which did not list them.
* ``cx.pl.ma`` on a result tested against the rest takes every other labelled cell as the reference, as the test did; it looked for a group named "rest" and raised "Group or reference has zero cells".
* ``qc_summary`` leaves no disk cache behind when building the cache fails (too many open files, or its disk warning raised as an error), the input cannot be opened for the gene filter's pass, or, with ``sort_by_perturbation=True``, putting the kept cells in order fails (out of memory, or interrupted); before, the cache's scratch folder stayed until a later call's sweep removed it a day on (in 0.2, until the system cleared the temporary directory).
* ``shrink_lfc`` on a result written with ``scanpy_format=True`` shrinks the fold changes in ``uns["rank_genes_groups"]`` too, so ``cx.pl.rank_genes_groups_df``, the volcano and MA plots and Scanpy show them; they showed the unshrunk ones.
* ``scanpy_format=True`` takes perturbation names outside ASCII (``TGFβ``); the test raised ``UnicodeEncodeError`` after computing everything.
* ``wilcoxon_test`` against a control raises when ``X`` holds negative values, which it ranked above the zeros. ``reference="rest"`` ranks them rightly and takes them.
* ``t_test``, ``wilcoxon_test`` against a control and ``logreg_test`` do not count a zero stored explicitly in a sparse ``X`` as a cell expressing the gene (``pts``, ``pts_rest`` and the low-expression filters).
* ``wilcoxon_test(reference="rest")`` sums each gene in float64: in float32, the fold change of a gene a large group expresses and the rest barely does was off in the third digit (by 0.006 of 100,000 cells).
* ``write_obs_columns`` and ``write_var_columns`` leave the file readable by anndata when it refuses a column (dates, numbers mixed with ``None``); an empty group they left at the file's root made ``ad.read_h5ad`` raise.
* ``write_obs`` and ``write_var`` with new names rename the rows of the DataFrames in ``obsm`` and ``varm`` as well, without which anndata 0.12 refuses the file.
* A subset that drops a category drops its colour from ``uns["<column>_colors"]``, as anndata does, so the others keep theirs. ``sort_by_perturbation`` keeps the unused categories of ``var``, as it does those of ``obs``.
* ``cx.tl.umap`` leaves the neighbour graph of an AnnData in memory as it is; it set the weakest edges to zero, with ``copy=True`` too.
* ``detect_perturbation_column`` and ``infer_columns`` recognise a text column stored as plain strings with pandas 3, as with pandas 2.
* ``nb_offset_test(covariates=...)`` no longer reports false effects for the genes that none of a batch's few controls express, whose baseline there the controls' fit took to zero: each level of a categorical covariate has the prior of a ``strata`` baseline, one count at the pooled control mean. In simulations with no real effect and 8 controls in one of three batches, 0.1 of 2,000 genes pass FDR 0.05 per perturbation, where 26 did; with real effects, as many are found. Genes whose controls' own fit did not converge are tested too. With ``strata``, the standard error counts the prior's own uncertainty, which matters only for a stratum with almost no counts.
* ``nb_offset_test`` warns of a stratum or a level of a covariate whose controls are too few to tell most genes' level there, naming it, its controls and its share of the perturbed cells: a strong batch difference can still pass for an effect there.
* ``cx.pb.effects`` raises when the control label is not in the data, or when no batch holds both a control and a perturbation, instead of saving an empty result, or failing with an unrelated error with ``aggregate_batches``.
* ``nb_glm_test`` refuses an ``lfc_shrinkage_type`` it does not know (``"apeGLM"`` returned unshrunk fold changes), and ``nb_glm_test`` and ``nb_offset_test`` an ``lfc_base`` (any but ``"log2"`` was the natural logarithm).
* ``standardize_dataset(gene_name_column=...)`` leaves a gene without a symbol its var_name, where the file it wrote could not be read by other functions, and renames the rows of DataFrames in ``varm``, which anndata 0.12 requires.
* ``cx.pl.top_genes_bar`` draws two genes of one name as two bars, not one over the other.
* A DE result object raises when another call has since written its file, as two calls on one input without ``output_path`` do: it, and the plots given it, read the later call's numbers under its own groups. It still follows a rerun of the same call on the same file.
* A result, or a ``cx.AnnData``, given by a relative path keeps reading its own file after the working directory changes, not one of the same name in the new folder.
* Writing what ``cx.read_backed`` returns (``write_h5ad``, ``copy(filename)``) reads its layers first. Into its own file, anndata deleted them and then failed; it does the same to ``raw``, so writing a file that has one into itself is refused.
* Ctrl-C during ``nb_glm_test`` with covariates always stops the run. One that arrived in compiled code was taken for a failed perturbation, and the finished result kept its row of NaN.
* ``cx.rename_obs_categories`` that merges categories keeps the first one's stored colour; the later categories took their neighbours'.
* ``cx.pl.rank_genes_groups_df`` and ``cx.pl.materialize_rank_genes_groups`` raise for a ``scanpy_format`` result whose genes were subset afterwards; they gave statistics under other genes' names.

Version 0.2.18
--------------

*Released 2026-12-13.* A standard error in ``nb_offset_test`` that accounts for cells sharing a guide, donor or clone. ``nb_offset_test`` and ``cx.pb.aggregate`` on part of a file without writing the subset, and aggregation of thinned counts without the thinned copy. Metadata columns written without rewriting, and growing, the whole ``obs`` table.

**Added**

* ``cluster`` in ``cx.tl.nb_offset_test``: an obs column (guide, donor, clone) whose units a perturbation's cells share. Each cluster's fold change departs from the perturbation's with a variance ``tau^2``, estimated per gene by the method of moments from the clusters' scores at the fitted ``beta`` and pooled over every perturbation with cells in two or more clusters (a gene with fewer than 10 such perturbations takes the estimate pooled over all genes); the standard error becomes ``sqrt(1/I + tau^2 sum_c (I_c/I)^2)``, so it no longer shrinks to zero as a perturbation's cells grow, and a one-guide perturbation gets the whole ``tau^2``. ``beta`` is unchanged. Also stored: ``standard_error_model`` (the Wald SE), ``clusters_effective``, ``var["cluster_variance"]``, ``obs["n_clusters"]`` and ``uns["cluster_variance_pooled"]``. On 48 simulated null perturbations of 20-600 cells with 1-4 guides (guide shifts ``N(0, 0.05)``), the variance of the Wald z-scores rose to above 5 at 600 cells; with ``cluster="guide"`` it was 0.8-1.25 at every size. The per-cluster scores and information equal statsmodels' per-cell GLM scores and expected information summed by cluster. An interrupted run resumes to the same result.
* ``cell_mask`` and ``gene_mask`` in ``cx.tl.nb_offset_test`` and ``cx.pb.aggregate``: a boolean array, or obs or var names. The result is the one the function gives on the file ``write_filtered_subset`` would write with those masks, without writing it: the controls, size factors (each of ``libsize``, ``geomeans``, ``deseq2``), dispersions, strata and covariate levels come from the kept cells and genes. The fits read the kept cells only, and the passes over the file skip stretches of cells outside the mask. Given ``size_factors`` and ``dispersion`` stay one per cell and per gene of the file. ``highly_variable_genes`` also takes obs names as ``cell_mask``.
* ``counts_per_cell`` in ``cx.pb.aggregate``: each cell thinned to at most that many counts before summing, by the draws ``cx.pp.downsample_counts`` makes for the same ``random_state``, so the result equals aggregating its output, without the full-size thinned file.
* ``cx.write_obs_columns``, ``cx.write_var_columns`` and ``cx.rename_obs_categories``: write the named columns alone, or rewrite only a categorical column's category names (its codes too when two categories merge), each swapped in by renames that the next crispyx read finishes after a kill. ``write_obs`` rewrites the whole table and HDF5 does not reuse the old table's space: on a file of 1M cells, three calls grew it from 61 to 232 MB, against a few bytes per cell for a column.

**Changed**

* ``calculate_qc_metrics``, ``scrublet``, ``score_genes``, ``score_genes_cell_cycle``, ``leiden``, ``copykat``, ``genomic_position_from_gtf`` and ``normalise_perturbation_labels`` write the columns they add rather than the whole ``obs`` or ``var`` table, so they no longer grow the file by the table's size on each call.
* ``load_obs`` and ``load_var`` finish an interrupted table or column swap before reading.

**Fixed**

* ``write_uns_dict_to_h5ad`` (and so ``uns`` of ``pca``, ``neighbors``, ``umap``, ``leiden`` and ``celltypist``) writes through anndata's encoder: its groups carried no encoding, and anndata warned ``OldFormatWarning`` on reading the file. Files written before are not rewritten.

Version 0.2.17
--------------

*Released 2026-12-07.* UMAP's layout on every available CPU, from a spectral start solved in a tenth of the time and an eighth of the memory. ``cx.pp.neighbors`` builds UMAP's own neighbour graph, Scanpy's for the same neighbours. CellTypist's cell-type annotation, trained on the sparse matrix in parallel, at several levels by a tree of classifiers, with CellTypist's published models read safely, and adapted to a new study from a few labelled cells.

**Added**

* ``cx.tl.celltypist``: CellTypist's cell-type annotation (Domínguez Conde et al., Science 2022; a reimplementation of its 1.7.1 training and annotation, independent of its authors), in one function. Given a labelled ``reference`` and its ``labels`` it trains a classifier; given a query it writes ``obs["predicted_labels"]``, ``obs["conf_score"]``, ``obsm["celltypist_probability"]`` and ``uns["celltypist"]`` (a later run with the same ``prefix`` removes the columns of the last that it does not write again, so none is left from another model). Gene names that repeat among a reference's kept genes, or among a query's model genes, are refused: genes are matched by name; it returns the model, which :meth:`~crispyx.LogisticClassifier.save` writes without pickle and ``model=`` takes back. CellTypist's defaults: genes without counts dropped, z-scores capped at 10, one-vs-rest L2 logistic regression with ``C=1``, its ``max_iter`` rule, ``best match`` and ``prob match``, majority voting over Leiden over-clusters at its resolutions. The z-scores are never formed: the scaling is folded into the coefficients and the centring into the intercepts, and each evaluation of the loss and gradient is one pass of a numba kernel over the sparse matrix on ``n_jobs`` threads, all classes in the same pass. A reference too large for memory is fitted from a scratch file. On the tutorial's K562 cells it gives CellTypist's labels for every cell (decision values within 6e-4). On CellTypist's own demonstration data (2,000 reference and 400 query cells of 10 immune and stromal types), and on that query with a fifth of the model's genes removed, every label is CellTypist's, in ``best match``, ``prob match`` and majority voting over the same clusters (decision values within 0.8 of a range of 58 at the default ``tol``, within 5e-3 at ``tol=1e-8``). On 100,000 synthetic cells x 15,000 genes and 10 types it trains in 1.2 s with 1.3 GB on 32 cores; CellTypist, which switches to SAG above 50,000 cells, took 37 minutes and 26 GB and stopped at its 500 iterations. Additions: ``multi_class="multinomial"``, ``sample_weight``, ``mask_var`` and ``scale_cells``. Not reproduced: CellTypist's SGD, mini-batch and GPU training. Without ``over_clustering``, majority voting clusters the query's own neighbour graph and refuses a query without one, where CellTypist builds a graph it keeps nowhere; the docstring gives crispyx's recipe for CellTypist's (on the demonstration query, 99.75% of CellTypist's majority labels).
* Hierarchical annotation in ``cx.tl.celltypist`` (a crispyx addition: CellTypist ships one flat model per level, such as ``Immune_All_High`` and ``Immune_All_Low``, and applies each to every cell on its own). ``labels=["level1", "level2", ...]``, the reference's label columns from coarse to fine, trains a :class:`~crispyx.singlecell.classify.HierarchicalClassifier`: a multinomial model of the top level, and one of the subtypes of every class split at a finer level, trained on that class's cells. A leaf's probability is the product along its path, so the leaves sum to 1, a class's subtypes sum to the class, and a confident leaf needs a confident parent. Annotation writes the leaf as ``predicted_labels`` and ``conf_score`` (``prob match`` with ``p_thres=0.99`` abstains below 0.99), every coarser level as ``predicted_labels_level{d}`` and ``conf_score_level{d}``, and the tree to ``uns["celltypist"]``. Models trained separately, each on its own reference, are put together with ``HierarchicalClassifier(root, {class: model})``. A subtype may share the name of the class it refines, as in CellTypist's encyclopedia ("B cells" among the subtypes of "B cells"). Every node's classes are the labels that occur, categorical columns included; the coarsest column may hold one class ("Immune"). ``multi_class`` defaults to ``None``: ``"ovr"``, or ``"multinomial"`` for a hierarchy.
* CellTypist's published models in ``cx.tl.celltypist``: ``model="Immune_All_Low.pkl"`` (or :meth:`~crispyx.LogisticClassifier.from_celltypist`) reads a CellTypist ``.pkl`` without running the pickle: scikit-learn's objects are read as their attributes, NumPy's arrays rebuilt, anything else refused, so a model from anywhere is safe to open. On the 2,638 PBMCs of Scanpy's ``pbmc3k``, ``Immune_All_Low`` (98 types) gives CellTypist's decision values within 6e-14 and every label and majority label of CellTypist's; a model ``celltypist.train`` wrote, within 1e-13.
* ``cx.tl.celltypist_refit`` (:func:`~crispyx.tl.celltypist_refit`): a trained model refitted on labelled cells from where it stands, its genes and scaling kept and new classes added. ``anchor=True`` centres the penalty on the model's coefficients, a prior that a few cells of a new study shift only where they disagree, and fits every class of the model, one without cells as a class these cells are not; ``anchor=False`` warm-starts the ordinary fit (the old reference with the new cells, in fewer iterations), a class without cells kept as it was. Refitted on 20 labelled cells of each of ``pbmc3k``'s 8 types (155 cells), CellTypist's demonstration model (10 tissue types) labels the other 2,483 cells as Scanpy's tutorial does for 90.1% (87.7% for a model trained on the 155 alone) and keeps 94.0% of held-out tissue cells (99.5% before).
* In ``cx.tl.celltypist``: ``l1_ratio``, scikit-learn's elastic net (1: the lasso, a short list of genes per class), fitted by L-BFGS-B on the coefficients' positive and negative parts, the optimum scikit-learn's SAGA reaches; CellTypist's ``feature_selection`` and ``top_genes`` (a fit, then a fit on each class's top genes); and ``extra_scores``, ``obs["conf_margin"]`` (the best class's lead over the next) and, for a hierarchy, ``obs["conf_score_conditional"]`` (the leaf given its parent). ``mask_var`` also takes a list of gene names.
* ``cx.tl.rank_genes_groups(method="logreg")`` (``crispyx.de.methods.logreg_test``): Scanpy's logistic-regression markers, each group's coefficients of one multinomial model as its scores, fitted by the CellTypist trainer on the sparse matrix in parallel (out of core when large); ``logfoldchanges`` and ``pts`` as for the t-test, no p-values (Scanpy gives none).
* ``cx.tl.celltypist`` on a query from another study: trained on CellTypist's demonstration reference (tissue immune and stromal cells), annotating ``pbmc3k`` (10x PBMCs), crispyx and CellTypist give the same label for 99.3% of cells and the same majority label for all (decision values within 0.30 of a range of 27). Fitting the identical problem on 150,000 synthetic cells x 14,746 genes (225M values, 14 classes, multinomial, ``tol=1e-4``) on a 32-core Mac, scikit-learn's ``LogisticRegression`` took 21.3 s and crispyx's trainer 3.1 s (every label the same); ``cx.tl.celltypist`` with CellTypist's scaling, 2.9 s. All genes stay the default, as in CellTypist: on the demonstration data, 2,000 or 5,000 HVGs (``mask_var``) or ``feature_selection`` fitted in a fifth to the same time with held-out accuracy 0.9975-1.0 against 0.995, and none annotated the other study better. On Linux with 240 cores, the 1.15M-cell hESC file (35,649 genes, its 11 batches as labels) trains 20 iterations in 449-455 s at 32 to 240 threads and 1,148 s at 4 (about 330 s of it reading and scaling the file; an iteration 5.7 s from 32 threads on, 41 s at 4), CellTypist's 200 iterations in 25 minutes, all in 39 GB; with ``memory_limit_gb=16``, from a scratch file in 2.5 GB at 5.6 times the time. Annotating all 1.15M cells takes 149 s (190 s on 4 threads) in 0.8 GB.
* ``n_jobs`` in ``cx.tl.umap`` (last, so Scanpy's arguments keep their positions): the layout runs on that many threads, by default every CPU the process may use (its affinity mask and cgroup quota, as for the DE tests, and at most ``NUMBA_NUM_THREADS``); Scanpy runs umap-learn's layout on one thread. On a Mac with 32 cores, the 65,282 cells of the Adamson screen (50 components, 15 neighbours, in memory) took 2.3-3.0 s, against 22-23 s on one thread, under 0.1 GB above the start either way. Threads update the layout concurrently, so seeded runs on several threads place clusters differently, but keep as much of the graph (on the same cells, 0.093 of each cell's 15 graph neighbours among its 15 nearest in the embedding and a correlation of 0.341 with the distances between cells in PCA space, against 0.094 and 0.343 on one thread, means of 3 seeds).

**Changed**

* ``cx.pp.neighbors`` stores UMAP's fuzzy simplicial set as ``obsp["connectivities"]``, built by umap-learn from the neighbours found as :func:`scanpy.pp.neighbors` builds it, so the same neighbours give Scanpy's connectivities. It stored ``exp(-d / s)`` with one bandwidth ``s`` for every cell (the mean distance to the k-th neighbour), each cell's edge to itself at weight 1, and the mean of the two directions; UMAP gives each cell its own bandwidth above its nearest neighbour's distance, no edge to itself, and joins the directions by the fuzzy union. On the Adamson screen, the embedding keeps as many graph neighbours (0.094 against 0.095) and more of the distances in PCA space (correlation 0.343 against 0.313). Leiden clusters, UMAP and anything else read from ``connectivities`` change: rerun ``cx.pp.neighbors`` on graphs of earlier versions. ``obsp["distances"]`` is unchanged.
* ``cx.tl.umap`` solves umap-learn's spectral start itself: the eigenvectors of the largest eigenvalues of the normalised adjacency, in float64 with ARPACK's default 20 Lanczos vectors, where umap-learn takes those of the smallest eigenvalues of the normalised Laplacian with one per square root of the cells. They are the same vectors (0.0001 degrees apart on the screen below), found in a fraction of the time and memory, and the start draws from ``random_state`` what umap-learn's draws, so the layout's random stream is Scanpy's. On a Linux server, 32 cores, the 1,154,040 cells of a genome-wide hESC screen (50 components, 15 neighbours): the start took 49 s at a peak of 1.3 GB, against 463-496 s at 10.4-11.7 GB for umap-learn's, and the whole ``cx.tl.umap`` 99 s at 2.0 GB, against 574 s at 11.4 GB. UMAP's layout amplifies the start's last digits, so ``n_jobs=1`` no longer gives Scanpy's embedding to the bit, but one as faithful to the graph (0.748 of each cell's 15 graph neighbours among its 15 nearest, against 0.749 for Scanpy, on 3,000 simulated cells along four branches; alike over 3 seeds). A graph in several pieces keeps umap-learn's own start, and Scanpy's embedding. A graph of ``n_components + 1`` cells or fewer starts at random, where umap-learn's start raises; a graph without edges (one cell) is refused with a message.
* By default ``cx.tl.umap`` runs on every available CPU (above), so a seeded embedding is no longer the same on every run; pass ``n_jobs=1`` for that. A run on several threads records their number in ``uns["umap"]["params"]["n_jobs"]``.
* ``cx.tl.umap`` calls umap-learn's layout directly, with the arguments :func:`scanpy.tl.umap` gives it, and stores what Scanpy stores; on a file it no longer reads ``obsp["distances"]``, which the layout does not use. It starts on the representation Scanpy would (``X`` for a graph Scanpy built with ``n_pcs=0``), and, as Scanpy, raises when that representation now has fewer columns than the graph was built on (PCA rerun with fewer components: rerun ``cx.pp.neighbors``). When the representation is no longer at hand (removed from ``obsm``, or ``X`` of a file, which is not read), the start is random, where Scanpy reads ``X`` or computes a PCA. umap-learn 0.5.6 or later, which Scanpy 1.11 already requires, is listed as a dependency.

**Fixed**

* ``write_uns_dict_to_h5ad`` writes an array or list of text as a string array; it raised on NumPy's fixed-width text
* No ``inplace=`` in pandas' ``DataFrame.drop`` and ``rename`` (``cx.tl.celltypist`` on an in-memory AnnData, ``standardize_dataset``): deprecated in pandas 3.1, it warned.

**Documentation**

* :doc:`quality_control`, "Dimension reduction": ``n_jobs`` and reproducibility in ``cx.tl.umap``; ``obsp["connectivities"]`` is UMAP's fuzzy simplicial set.
* :doc:`notebooks/basics_2_qc_embedding` rerun on the new graph (7 Leiden clusters where there were 8).
* :doc:`notebooks/cell_type_annotation`, a new tutorial: CellTypist's method on its demonstration data and on Scanpy's ``pbmc3k`` as a query from another study, with majority voting, the published ``Immune_All_Low`` model, a model refitted on 155 labelled blood cells, a hierarchy, sparse models and logistic-regression markers; it runs in under a minute after about 80 MB of downloads.
* :doc:`notebooks/basics_2_qc_embedding`: ``cx.tl.celltypist`` learns the reference's clusters and labels the downsampled cells. :doc:`api`: a "Cell-type annotation" section; :doc:`large_data`: its memory.

Version 0.2.16
--------------

*Released 2026-12-03.* Cell Ranger's HDF5 files streamed into an h5ad. Guides called from a matrix that also holds the genes, on sparse counts. Cells made in batches written to an h5ad block by block. The format converters and the perturbation sort keep every layer and slot. New cells placed on an existing embedding without recomputing it.

**Added**

* ``cx.read_10x_h5``: a 10x Genomics HDF5 matrix (Cell Ranger 3 and later, probe-barcode matrices included, and Cell Ranger 2) into an h5ad file, with the names and defaults of Scanpy's ``sc.read_10x_h5`` and the ``var_names`` and ``make_unique`` of ``cx.read_10x_mtx``. Cell Ranger stores each cell's counts together, so the file is copied a band of cells at a time within ``memory_limit_gb`` (about 25 bytes per non-zero), one read and one write with no scratch files, where Scanpy holds the whole matrix. ``var`` keeps every feature column of the file (``genome``; ``target_gene_id`` and ``target_gene_name`` for guides); a probe-barcode matrix's probes go to ``var["probe_ids"]`` and its ``filtered_barcodes`` to ``obs``. The output is reused by the same call on the same file. Unsorted or repeated entries are sorted and summed; a broken ``indptr``, an index outside the features or a shape that does not match the names is an error that leaves no output. On a Linux server, a Cell Ranger file of 19,269 cells (80 million non-zeros, gene expression) took 7-9 s at a peak of 2.3 GB, or 9-11 s at 0.73 GB within ``memory_limit_gb=1``, against 6 s at 2.3 GB for Scanpy, with the same matrix, ``obs`` and ``var``.
* ``cx.H5adWriter``: an h5ad written a block of cells at a time, for cells that arrive in batches (a model generating them, a simulation, a conversion from another format), where stacking them in memory for ``write_h5ad`` would not fit. ``append`` takes a dense or sparse block with its ``obs`` and layers, stores it as CSR with its zeros dropped, cast to ``dtype``; ``var`` and ``uns`` are written as it opens and ``obs`` on close, and the file appears only then: an exception inside the ``with`` block leaves nothing. Every block has the first block's layers and ``obs`` columns; text with missing values is stored as a categorical, as ``write_h5ad`` stores it. Memory: one block and its CSR copy, plus ``obs``. On a Linux server, 500,000 generated cells x 18,021 genes (9% non-zero) with a counts layer, in blocks of 10,000, took 285 s at a peak of 4.1 GB and gave a 13 GB file, against 190 s at 73 GB and a 72 GB file for stacking the dense blocks and calling ``write_h5ad``, with the same values and ``obs``.
* ``cx.tl.ingest``: the cells of a query placed on a reference's embedding without recomputing it, as Scanpy's ``sc.tl.ingest``, for cells that should not move the axes (a query mapped onto an atlas, generated cells beside measured ones). ``X_pca`` is the query projected onto the reference's components with the reference's gene means, its matrix read a chunk at a time within ``memory_limit_gb``, its genes matched by name (a PCA gene the query lacks is an error); ``X_umap`` and the labels of chosen ``obs`` columns are Scanpy's ``Ingest`` on those components, given the reference's ``X_pca``, ``X_umap`` and graph rather than its ``X``. The results are written to the query; the reference is not changed. Scanpy centres a query on its own means, which shifts a query unlike the reference.
* ``memory_limit_gb`` in ``cx.pp.concat_h5ad``: the cells read per block (``chunk_size``, now ``None`` by default) and any temporary CSR copy are sized from the call's budget instead of the memory the machine reports free: 4,096 cells, the former default, when the budget holds 64 bytes per gene for each (4.7 GB at 18,000 genes), else fewer, at least 512.
* ``feature_type`` in ``cx.pp.assign_guides``: the guide columns taken from a matrix that also holds other features, by ``var["feature_types"]`` (``"CRISPR Guide Capture"``), such as Cell Ranger's matrix read with ``gex_only=False``. A CSR or dense file is streamed a block of cells at a time and the guide columns sliced from each block; of a CSC file only the guide columns are read. The guide names default to the selected ``var_names``; a file without ``feature_types``, or without the type asked for, is an error naming what it has.

**Changed**

* ``cx.pp.assign_guides`` applies its rule to the sparse counts in one numba pass instead of densifying each block: on a Mac, a block of 4,096 cells x 8,588 guides took 0.02 ms instead of 64 ms (and 134 MiB), with the same calls. Repeated entries of a sparse input are summed first, as the dense matrix holds them. An in-memory CSC matrix is converted to CSR once (its guide columns only) instead of row-sliced a block at a time. On a Linux server, an atlas file of 1,026,821 cells and 8,588 guides among its features (5.3 billion non-zeros, CSR) took 76-83 s with ``feature_type`` (peak 1.13 GB), against 278 s for 0.2.15's route, the guide columns stacked from each block then the dense rule (peak 1.14 GB), with the same calls (529,886 cells assigned).
* ``cx.pp.pca`` stores each gene's mean in ``var["pca_mean"]`` (zero outside the genes used, as ``varm["PCs"]``; on the gene axis, so a subset of genes keeps it aligned), which ``cx.tl.ingest`` projects a query with; PCA of earlier versions is rerun to ingest onto it.
* ``cx.pp.convert_to_csr`` and ``cx.pp.convert_to_csc`` size their chunk of cells from ``memory_limit_gb`` rather than the memory the machine reports free.
* ``cx.pp.concat_h5ad``: what is not carried over (a layer or ``obsm`` key some files lack, ``uns`` keys that differ, ``obsp``, ``varm``, ``varp``, ``.raw``) is a warning, whatever ``verbose`` is, instead of a line printed at ``verbose >= 1``.
* ``cx.read_10x_mtx``'s ``make_unique`` also makes repeated gene IDs unique with ``var_names="gene_ids"``, as ``cx.read_10x_h5`` does (a probe-barcode matrix lists a gene once per probe); its outputs of earlier versions with ``var_names="gene_ids"`` are rewritten, the others still reused.

**Fixed**

* ``cx.shrink_lfc(method="full")`` refuses an ``nb_glm_test`` result fitted with ``covariates``: its refit is ``~ perturbation``, so beside fold changes and p-values adjusted for a confounded covariate it could give the shrunk fold change the opposite sign (on a simulated batch confounded with the perturbation, every one of 33 significant genes); ``nb_glm_test(..., lfc_shrinkage_type="apeglm")`` shrinks on the design with the covariates and keeps the sign. The same kind of mismatch as DESeq2's ``lfcShrink`` fitting other counts than its test (DESeq2 issue #136, where outlier counts replaced for the test are not replaced for the shrinkage); crispyx does not replace outliers, so that case does not arise. The default, ``method="stats"``, is not affected: it shrinks the stored fold change towards zero with its own standard error, and a fold change pulled towards zero cannot change sign (with ``centre="pooled"`` each is pulled toward its gene's pooled effect instead, so crossing zero there is by design). Results from the default, or from ``method="full"`` without covariates, need no rerun.
* ``cx.pp.convert_to_csr`` and ``cx.pp.convert_to_csc`` convert every layer along with ``X`` (each in turn, within ``memory_limit_gb``) and copy ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns`` (without crispyx's record of the call that made the source, which would let that call reuse the copy) and ``.raw`` unchanged (a link, such as the ``.raw`` of a ``standardize_dataset`` output, copied as the data it points to, which the low-disk warning counts); they wrote ``X``, ``obs`` and ``var`` alone, with no warning. A file whose ``X`` is already in the target layout but a layer is not is converted. The temporary copies other functions make for one call (``format_mismatch_policy="convert"``) still hold ``X`` alone. On a Linux server, 100,000 cells x 18,021 genes with a dense ``X`` and a dense counts layer (a 14 GB file) took 122 s at a peak of 1.16 GB, against 64-94 s for 0.2.15, which wrote ``X`` alone, at the same peak.
* ``cx.pp.sort_by_perturbation`` sorts every layer with ``X`` (dense kept dense, sparse written as CSR) and keeps ``obsm`` and ``obsp`` in the new cell order and ``varm``/``varp``; it kept ``uns`` alone. A source ``.raw`` is dropped with a warning, as in ``cx.write_filtered_subset``. Sorted copies written by earlier versions are rewritten.
* ``cx.write_filtered_subset`` with ``row_order`` no longer fails on a file with layers in a job whose memory limit charges page cache (Slurm), when the reordered rows spill to disk: the scratch folder was named after the layer, ``/`` included.
* The temporary copy that ``format_mismatch_policy="convert"`` makes checks free disk against ``X``'s data rather than the file's size: for a ``standardize_dataset`` output, whose ``X`` links to its source, it checked a few MB.

**Documentation**

* :doc:`data_preparation`, "Writing cells as they are made": ``H5adWriter``.
* :doc:`data_preparation`, "From a 10x HDF5 file": reading Cell Ranger's ``.h5``, and calling guides and keeping the genes of one library.
* :doc:`quality_control`, "Assign guides to cells": guides among other features with ``feature_type``.
* :doc:`large_data`, memory model: ``read_10x_h5``, ``assign_guides``, ``H5adWriter`` and ``ingest``; the converters keep every slot.
* :doc:`quality_control`, "Placing new cells on an existing embedding": ``cx.tl.ingest``.
* README, :doc:`comparison` and ``llms.txt`` list 10x HDF5 among the formats read; README and ``llms.txt`` list ``H5adWriter``.

Version 0.2.15
--------------

*Released 2026-12-01.* Expression programmes shared by samples: NMF per sample by crispyx's own sparse solver, and Gavish et al.'s meta-programmes. CopyKAT's split checked against the reference cells, with an outcome of no aneuploid cells. Cell-cycle genes shipped with crispyx. Highly variable genes of small samples: a near-singular LOESS fit is refitted at a wider span instead of failing.

**Added**

* ``cx.tl.nmf_programs``: non-negative matrix factorisation of each sample (``batch_key``) at several ranks (4-9), as Gavish et al. (Nature, 2023): its 7,000 genes of highest mean, centred on their means with negative values set to 0 (Kinker et al., Nature Genetics, 2020), each component a programme summarised by its 50 genes of highest score, returned as a table. crispyx's own NMF, not scikit-learn's: hierarchical alternating least squares on the Frobenius loss from an NNDSVDa start (the solution scikit-learn's ``solver="cd"`` reaches from the same start: the same loss within 1 part in a million and 49-50 of 50 top genes on a 1,716-cell sample, ranks 4-9), on the sparse matrix centring leaves (8 bytes per value above its gene's mean, never densified), a fit's iterations in one numba kernel without the GIL, so the samples' fits run in ``n_jobs`` threads. The matrix is read twice, the samples' gene means then as many samples at a time as ``memory_limit_gb`` holds (with the reading chunk and each thread's working memory counted, and fewer threads when it holds fewer fits); a CSC file through a CSR copy, as ``format_mismatch_policy`` decides. On a Linux server, 24,350 cells in 109 samples at ranks 4-9 took 44 s, or 55 s within ``memory_limit_gb=1`` (peak 0.80 GB), against 1,105 s (peak 1.39 GB) for scikit-learn's NMF on each sample of the file held in memory, with the same programmes (50 of 50 top genes, median). Gavish et al. used the R NMF package's ``snmf/r`` with 10 random starts: programmes agree in kind, not gene for gene. Fits that reach ``max_iter`` (typically ranks above a sample's structure, whose extra components fit noise) are named in one warning.
* ``cx.tl.meta_programs``: the programmes of ``nmf_programs`` that recur within their sample (35 of 50 genes at another rank), are shared with another sample (10 genes) and are not redundant, clustered greedily into meta-programmes of 50 genes, following the authors' published code (MIT licence) with its thresholds as defaults; returns each meta-programme's genes and each kept programme's meta-programme. On simulated programmes (14 samples), the same programmes kept, the same meta-programmes and their genes in the same order as the authors' code. Ties are broken by the programmes' order (the authors' code orders founders by a dendrogram) and a gene's score is taken from the programmes listing it. Score cells on a meta-programme with ``cx.tl.score_genes``.
* ``cx.cell_cycle_genes()``: the human cell-cycle genes of Tirosh et al. (2016) with the symbols Seurat updated in 2019 (``cc.genes.updated.2019``: 43 S and 54 G2/M genes), shipped with crispyx, from Seurat's MIT-licensed source (the file's header names the commit and its SHA-256). ``cx.tl.score_genes_cell_cycle`` scores them when ``s_genes`` or ``g2m_genes`` is not given; genes not in ``var_names`` are left out with a warning, as before, and a file with none of them (another organism, Ensembl IDs) is an error that says the defaults are human symbols.

**Changed**

* ``cx.tl.copykat`` checks that a batch's two clusters differ in copy number rather than in cell type, and calls every cell of the batch ``diploid`` when they do not: the cut in two is made whether or not the batch has a tumour, and expression differences between cell types survive the smoothing. The ``groupby`` groups of the reference cells (``min_group_cells`` each, beside as many other reference cells of their batch; all batches pooled) measure how far normal cell types differ: per window, the largest difference between a group's mean and the mean of its batch's other reference cells is the limit, and the largest share of the genome a group has beyond the other groups' limit is the cut-off; an aneuploid cluster that differs from its batch's reference cells beyond the limit over no more of the genome than that is no copy-number change, nor is one smaller than ``min_group_cells`` (its mean is noisier than any reference group's), with a warning naming the batch. With ``k`` groups a cluster without a change passes with probability about ``1 / (k + 1)``, so fewer than 9 groups (or no ``groupby``) leave the split unchecked, with a warning. A cut-off above 0.25 is warned about too, naming the reference group that sets it and the next group's share: one group far from the rest (doublets, a distant cell type) can set it, and tumours that change less of their genome are then called diploid. ``uns["copykat"]["clusters"]`` has ``genome_share`` and ``aneuploid_found`` per batch, ``uns["copykat"]["reference_groups"]`` and ``uns["copykat"]["cutoff"]`` the measure. On simulated counts (nine normal cell types of 100 cells as the reference, 400 cells of another type, each type with its own expression program) the other type was called aneuploid in 6 of 6 draws with chromosome gains and losses and in none of 6 without, where the cut alone splits the cells by type.
* ``threadpoolctl`` (already installed with scikit-learn) is a declared dependency: ``cx.tl.nmf_programs`` limits BLAS to one thread per fit with it.
* ``cx.tl.copykat`` no longer reports a Fisher test of the reference cells' enrichment in the diploid cluster (``pvalue``) or warns from it: the reference is itself a set of cell types, so a split along cell type passed it too, and with thousands of cells it was 0 whatever the split.

**Fixed**

* ``cx.pp.highly_variable_genes`` with a ``seurat_v3`` flavor no longer fails when the LOESS fit of variance on mean is near-singular, as it can be in a sample of a few hundred cells, whose means (counts over cells) take few distinct values and tie at the lowest ones: skmisc raised there (and Scanpy, which calls it the same way, still does) where R's ``loess`` warns and fits. That sample alone is refitted at ``span`` + 0.05, + 0.10, ... up to 1, the first fit is kept, and one warning names each such sample and its span; the other samples keep ``span``, so a call that succeeded gives the same result. A fit that fails at every span up to 1 is an error naming the sample, its cells and its non-constant genes. On simulated counts (3,000 genes, mostly lowly expressed) a sample of 120 cells fits first at span 0.5, and the top 500 genes of one of 2,000 cells at spans 0.3 and 0.5 share 97%.

**Documentation**

* :doc:`quality_control`, "Expression programmes shared by samples": NMF per sample, the meta-programmes and how crispyx factorises without densifying, with its speed and memory against scikit-learn.
* :doc:`quality_control`, "Copy-number profiles": whether CopyKAT's split is copy number, and the check against groups of reference cells.
* :doc:`quality_control`, "Highly variable genes": why small samples refit at a wider span.
* :doc:`quality_control`, "Gene-set scores and cell-cycle phase": the shipped cell-cycle genes.

Version 0.2.14
--------------

*Released 2026-11-30.* A null for copy-number summaries: reference groups held out of their own reference; CopyKAT's method with known normal cells. Harmony batch correction of the stored PCA, with a second graph, UMAP and clusters beside the first. Freed memory goes back to the system during every streaming pass, so several calls in one process no longer add up on macOS.

**Added**

* ``holdout_key`` in ``cx.tl.infercnv``: an ``obs`` column grouping the reference cells (clusters, or the guides of non-targeting cells), each group compared with its batch's reference cells of the other groups rather than with a mean it is part of, in the same two passes. A reference group's rows of ``cx.tl.cnv_summary`` are then those of an unchanged group left out of the reference, cell-type differences included, so they give the limit beyond which another group's mean is a change and that limit's false-positive rate; without it a reference group is pulled towards 0 by its share of the reference (a group that is 80% of it keeps a fifth of its difference from the rest). The other cells are compared with the whole reference as before, and change only through the threshold, taken over the batch's profiles as held out. A group that leaves fewer than ``min_reference_cells`` reference cells in its batch, or a missing value among the reference cells, is an error; a reference category a group empties is left out of that group's range; the groups' gene sums (8 bytes per gene, group, batch and reference category) count against ``memory_limit_gb``; not with ``reference``.
* ``cx.tl.copykat``: segmented copy-number profiles from raw counts and an ``aneuploid`` / ``diploid`` call per cell, by CopyKAT's method (Gao et al., 2021) with known normal cells (``reference_key``, ``reference_cat``; per sample with ``batch_key``), streamed: Freeman-Tukey transformation, each cell centred and smoothed along each chromosome by a first-order dynamic linear model (one banded solve for a chunk of cells), the median of a batch's reference cells as the baseline, breakpoints between windows of ``win_size`` genes whose Gamma posteriors are more than ``ks_cut`` apart on the mean profile of each ``groupby`` group, the log posterior mean per cell and segment, and the batch's cells cut in two by Ward's method, the cluster richer in reference cells being diploid. Written from the publication, not from the GPL-2 R package: choices the paper leaves open are stated in the docstring, the posterior is used in closed form (no sampling noise), and results agree with CopyKAT's in kind, not to the digit: on simulated counts (1,500 cells, 12,000 genes, two subclones with gained and lost chromosomes and arms) CopyKAT 1.2.5 and crispyx gave every cell the same call, the tumour groups' mean profiles correlate at 0.98 (slope 1.04 to 1.07) and a tumour cell's at 0.90 (median), in 0.8 s against 238 s on four cores; real tumours have not been compared. Its search for normal cells without a reference and its 220 kb bins are not implemented. The counts are read twice and the smoothed values go to a scratch file (4 bytes per cell and kept gene); values are stored by window in ``obsm["X_copykat"]``, the layout of ``cx.tl.infercnv``, so ``cx.tl.cnv_summary`` and ``cx.pl.chromosome_heatmap`` read them with ``use_rep="copykat"``. A matrix that does not hold counts, a ``reference_cat`` value no cell has, and duplicate ``var_names`` are errors; a chromosome with fewer than ``n_gene_chr`` kept genes is left out with a warning (no cell could pass there); memory holds a row of gene sums per group of a batch that occurs, counted against ``memory_limit_gb`` with the reference cells' rows and the copies their medians take, and a limit that the result, the groups' sums and the largest later step (a batch's reference cells, a block read back, the clustering's distances) or 256 cells of a chunk do not fit in is an error before the smoothing pass; cells left out are ``not defined`` with values of 0, to be taken out of a grouping before ``cx.tl.cnv_summary``.
* ``cx.pp.harmony_integrate``: Harmony's batch-corrected components from the stored PCA, with the arguments of :func:`scanpy.external.pp.harmony_integrate` (``key``, ``basis``, ``adjusted_basis``, and harmonypy's own). Only ``obsm[basis]`` and ``obs`` are read, never ``X``; the result goes to ``obsm["X_pca_harmony"]`` at the precision of the stored components, and a file that could not take it (read-only, open elsewhere) is an error before the run; other crispyx AnnData objects on the file are closed for the write. It calls harmonypy itself (``pip install 'crispyx[harmony]'``) and accepts the result in either orientation: harmonypy now returns cells x components, which Scanpy's wrapper still transposes.
* ``key_added`` in ``cx.pp.neighbors`` and ``cx.tl.umap``, with Scanpy's names: a graph in ``uns[key_added]``, ``obsp["<key_added>_distances"]`` and ``obsp["<key_added>_connectivities"]``, an embedding in ``obsm[key_added]`` with its parameters in ``uns[key_added]`` (a key, ``"umap"`` by default, that is the key of a neighbour graph, ``neighbors_key`` or another, is an error: the parameters would replace the graph's; so is a ``key_added`` that is the representation the graph was built on, in ``cx.tl.umap``, and one that is a graph's key in ``cx.tl.leiden``; ``key_added="neighbors"`` in ``cx.pp.neighbors`` is the default key), so a graph, embedding and clusters on corrected components sit beside the uncorrected ones in one file. ``cx.tl.umap`` reads the graph its ``neighbors_key`` names (it read ``obsp["connectivities"]`` whatever the key) and initialises from the representation that graph was built on; ``cx.pl.umap`` takes ``basis`` to draw another stored embedding.
* ``cx.release_freed_memory()``: collect garbage and hand the memory freed so far back to the system, for memory freed outside crispyx's passes (figures closed in a loop over samples, data another library loaded and dropped). ``cx.pl.chromosome_heatmap`` calls it before it reads: twenty heatmaps saved and closed in a loop took a process on a Mac from 1.1 to 5.1 GB, and take it to 2.0 GB now.

**Changed**

* Scanpy 1.11 or later is required (it was 1.10): ``cx.tl.umap`` passes ``key_added`` to :func:`scanpy.tl.umap`, which 1.10 does not take.

**Fixed**

* Several calls in one process held far more memory on macOS than each needs: its allocator keeps the arrays every chunk frees, so a pass's resident size grew past what it held, and the next call started on top of what the last one had freed. Every pass through the chunk iterator (the streaming functions' common reader) now hands freed memory back to the system as it starts, every 5 seconds and as it ends. Pseudo-bulk means, ``infercnv``, ``cnv_summary`` and three heatmaps in one process at ``memory_limit_gb=4`` (150,000 cells, 400 million non-zeros) peaked at 4.9 GB resident on a Mac and now at 3.0 GB, holding 1.8 GB rather than 4.9 GB at the end, for 3-4 s more on 53 s; on a Linux server, where glibc already returned the chunks, peak (1.7-2.3 GB) and time (about 265 s) are unchanged. Nothing was leaked: the memory Python holds after a call is what it held before it.
* The passes that read their chunks without the chunk iterator hand freed memory back in the same way: ``aggregate_pseudobulk``, the threshold pass of ``infercnv``, ``cnv_summary``, ``assign_guides``, ``control_guide_correlation``, the column-oriented QC passes on a CSC file, the controls' passes of the size factors and of the negative-binomial tests (on CSR and CSC files), and the dense writer. ``aggregate_pseudobulk`` also drops each chunk's dense block before it reads the next (it held two, and the last one until it returned): on the file above its peak falls from 2.5 to 2.0 GB on a Mac, and it leaves 1.0 GB resident rather than 2.0 GB.
* The differential-expression gene-chunk loops hand freed memory back on macOS too; they asked glibc alone.
* ``cx.tl.umap`` on a graph whose representation is no longer in ``obsm`` starts from random positions, on a file as its log line said and in memory; it failed in Scanpy's lookup of that representation.
* ``cx.pp.neighbors`` and ``cx.tl.umap`` close every crispyx AnnData on the file for the write and check that the file can be written before the search or the embedding: with the file open in another object, the result was computed and then lost to an ``OSError``. A ``key_added`` of ``cx.pp.neighbors`` whose ``uns`` entry is not a neighbour graph is an error (the graph's record would replace it); computing a graph again under its own key is not.
* ``cx.pp.neighbors``, ``cx.tl.umap`` and ``cx.pp.harmony_integrate`` take a sparse ``obsm`` entry (the profiles ``cx.tl.infercnv`` stores, say): they failed on its conversion to an array.
* ``cx.pl.umap`` closes the file it read: a call that failed (an embedding not there yet) kept it open, and the next write to it was refused.
* ``cx.pp.pca``, ``cx.pp.neighbors`` and ``cx.tl.umap`` called on a path close the file when they end: a call that raised (no graph yet, a wrong key) left it open read-only, and the next write to it failed until the object was collected.
* ``cx.pp.neighbors`` records the number of components it used: an ``n_pcs`` above the representation's width took them all but was stored as asked, and ``cx.tl.umap`` then failed on it.

**Documentation**

* :doc:`quality_control`, "Dimension reduction": Harmony and a second graph beside the first.
* :doc:`quality_control`, "Copy-number profiles": CopyKAT's method, step by step, and how it differs from the R package.
* :doc:`quality_control`, "Copy-number profiles": the null from held-out reference groups, with the limit per chromosome taken over samples.
* :ref:`memory-model`: what the allocator keeps, when crispyx hands it back, and the measured peaks on a Mac and a Linux server.

Version 0.2.13
--------------

*Released 2026-11-29.* The rest of what a 20-sample single-cell dataset asked of crispyx: gene-set and cell-cycle scores, copy-number profiles along the genome with per-group summaries and heatmaps, dot and violin plots that read only what they draw, and ``check_data`` without a perturbation column; an explicit ``memory_limit_gb`` now leaves out the memory crispyx and its libraries take, and ``scrublet`` takes one.

**Added**

* ``cx.tl.score_genes`` and ``cx.tl.score_genes_cell_cycle``: Scanpy's gene-set scores (Seurat's method: a set's mean less that of reference genes drawn from bins of matched expression) and cell-cycle phase, with Scanpy's arguments and defaults, in two passes over the file whatever the number of sets: the genes' means, then each cell's mean over the scored and reference genes (on CSC only the gene blocks that hold them), both leaving NaN values out as Scanpy's do. Equal to Scanpy's on float64 data; crispyx sums the genes' means in float64 where Scanpy sums float32 data in float32, so on float32 data a gene at a bin's edge can change bins and the reference genes drawn after it differ. The draw is seeded without touching NumPy's global state, a listed gene outside ``gene_pool`` raises ``ValueError`` (Scanpy raises ``KeyError``), and ``use_raw`` selects ``raw`` as in Scanpy (by default when the file has one). With the scores written to the file, a file that could not be written (open elsewhere, read-only) is an error before the passes.
* ``cx.tl.infercnv``: copy-number profiles of cells, infercnvpy's ``tl.infercnv`` with its arguments and defaults, streamed: the matrix (and nothing else of the file) is read twice a chunk of cells at a time (sized from ``memory_limit_gb``; a limit that cannot hold the 256 cells a block of the sums needs is an error), for the reference means and then the profiles, which go to a scratch file (4 bytes per cell and window) while their standard deviation is taken and are thresholded as they are read back, and the profiles go to ``obsm["X_<key_added>"]`` (CSR), each chromosome's first window to ``uns[key_added]["chr_pos"]`` and each window's chromosome, first and last gene and genomic span to ``uns[key_added]["windows"]``. The running means are one sparse product with a genes x windows weight matrix. infercnvpy zeroes values under ``dynamic_threshold`` standard deviations taken within each chunk of 5,000 cells, so a sample of more cells gets two thresholds; crispyx takes them over all cells (of a batch), and equals infercnvpy's when infercnvpy holds every cell in one chunk (on float32 data infercnvpy computes in float32: values agree to about 1e-6, and a value that close to the threshold can be zeroed by one and not the other; with infercnvpy's chunks of 5,000, about 0.7% of a 10,000-cell sample's values differ from its one-chunk run). The sums run over fixed blocks of 256 cells, so the profiles are the same to the bit for any ``chunk_size`` or ``memory_limit_gb``. ``batch_key`` (e.g. a sample) compares each batch with its own reference cells, with its own threshold, as a loop over the samples would, in the same two passes; a batch with fewer than ``min_reference_cells`` (100) reference cells is an error, as is ``reference_key`` without ``reference_cat`` or the reverse (infercnvpy then uses every cell), and a reference group a batch lacks is left out of its range. With the result written to the file, a file that could not be written (open elsewhere, read-only) is an error before the passes, as for PCA. Per-gene values (``calculate_gene_values``) are not computed.
* ``cx.pp.genomic_position_from_gtf``: each gene's ``chromosome``, ``start`` and ``end`` in ``var`` from a GTF file (plain or gzipped, read a block of lines at a time; a ``#`` inside an attribute is kept), matched on ``gene_name`` or ``gene_id`` as infercnvpy's ``io.genomic_position_from_gtf`` matches them, without its gtfparse dependency. The file needs ``gene`` records (Ensembl, GENCODE, NCBI RefSeq; UCSC's GTFs list only transcripts). Ensembl (``1``), UCSC (``chr1``) and human RefSeq (``NC_000001.11``) chromosome names all become ``chr1`` ... ``chr22``, ``chrX``, ``chrY``, and genes on other sequences (scaffolds, alternate loci, the mitochondrion) are left unplaced; RefSeq's ``gene`` attribute serves as ``gene_name``. Ensembl versions are ignored on both sides, and a key on several records takes the first, with their number reported (infercnvpy leaves them unplaced). Only the three columns are added.
* ``cx.tl.cnv_summary``: a table with a row per group (or per batch and group) of the profiles: its cells, its CNV score (the mean absolute value, infercnvpy's ``tl.cnv_score``) and its mean on each chromosome, read a block of cells at a time; a ``batch_key`` equal to ``groupby``, or a key named like one of the table's columns (``cells``, ``score``, a chromosome), is an error.
* ``cx.pl.chromosome_heatmap`` (``cx.plot_chromosome_heatmap``): infercnvpy's ``pl.chromosome_heatmap`` (Scanpy's heatmap of the profiles by group, chromosomes labelled and bounded), reading only the profiles' rows it draws, ``obs`` and ``uns``; ``batch`` (with ``batch_key``, given together) restricts it to one sample, ``max_cells`` subsamples each group, the colour range is symmetric about 0 by default (centred at 0 when a given range spans it; one bound alone is mirrored, or runs to the largest absolute value when on the far side of 0), cells without a group are left out, a group column of strings keeps its stored colours, and ``show`` / ``save`` come after the chromosome lines are drawn.
* ``cx.pl.dotplot`` and ``cx.pl.violin`` (``cx.plot_dotplot``, ``cx.plot_violin``): :func:`scanpy.pl.dotplot` and :func:`scanpy.pl.violin` on the listed genes and ``obs`` columns alone, read from the file (the genes' values for every cell on the matrix's fast axis), so every Scanpy option works and memory holds those genes, never ``X``. As in Scanpy, ``use_raw=None`` plots ``raw`` when the file has one; the file's group colours and stored dendrograms come along, and ``dendrogram=True`` without a stored one is computed as Scanpy would on the file (on ``X`` up to 50 genes, else ``X_pca``, read only then).
* ``memory_limit_gb`` in ``cx.pp.scrublet``: once each sample is loaded, Scanpy's peak for it is estimated and checked against what is left of the limit, and a sample over it raises ``MemoryError`` naming it rather than the job being killed part way. The part from the stored counts is checked first; the dense part needs Scrublet's own gene selection (its first steps, run on the sample: 0.7 s of a 32 s run at 10,000 cells), which holds less than the counts' part (26 bytes per stored count measured). On a CSR file every sample's counts are checked from ``indptr`` (at the file's dtypes) before any is scored, so a sample too large in its counts does not discard the earlier ones' runs; the dense part is checked as each sample is loaded, since it needs Scrublet's gene selection on it. Without ``memory_limit_gb`` the check runs only under a detected job limit (cgroup or Slurm), since a personal computer may still free or compress memory for Scanpy. The estimate, 0.5 GB + 60 bytes per non-zero + 40 bytes per entry of the selected genes for the cells and their simulated doublets, was fitted on samples of 2,000-20,000 cells, within 25% of the measured peak (4.6 GB estimated, 4.2-4.5 GB measured, at 10,000 cells and 1,933 selected genes).
* ``cx.pp.check_data`` without ``perturbation_column``: a file that is not a screen gets the gene and count checks alone (a ``control_label`` without one is a ``ValueError``). Every file is also checked for copies of a gene made unique with a ``_k`` or ``.k`` suffix (R's ``make.unique``; not an Ensembl ID's version) as well as ``-k``, and for no mitochondrial gene (``MT-`` or ``mt-``) among the names or the symbol column, so that a mitochondrial fraction would be 0 for every cell; the symbol column is detected when ``gene_name_column`` is not given, and genes without a symbol are not counted as repeats.

**Changed**

* An explicit ``memory_limit_gb`` is the process's limit, as the job's ``--mem`` it stands for: capped by the job's allocation (a limit above it gives what the allocation does; Slurm's record of the allocation, which stands in when a job cannot see its cgroup's limit, now has what the process holds taken off, as the cgroup's headroom does), the budgets crispyx sizes from it leave out what the process held once crispyx was imported (crispyx and the libraries it imports, Scanpy among them, which crispyx now imports with it at 0.3 s and 36 MB, also in every worker process, 0.4 GB, and anything loaded before), measured once so that a budget moves neither with what the session holds later (data loaded, or memory a call freed that the allocator keeps) nor with the order of the imports; data loaded before ``import crispyx`` is part of what is taken off, data loaded after is not; a limit within that footprint raises ``MemoryError`` naming the function (a budget of 0 would have sized a conversion to one gene per pass over the file). That covers format conversions, the MatrixMarket and text readers' blocks and bands, ``qc_summary``'s in-memory switch, the NB tests' worker counts and blocks, ``shrink_lfc``'s cache, pseudo-bulk, ``residual_effects``' check, ``batch_process``'s accumulators, ``scrublet`` and ``infercnv``. The limit was taken as the call's own budget, so a run peaked above it by what the process held: ``cx.read_10x_mtx`` at ``memory_limit_gb=1`` peaked at 1.33-1.39 GB on a Mac (40 million non-zeros) and now at 1.01-1.10 GB, the rest being pandas' parser buffers that macOS keeps resident. PCA's method and chunk take the limit as given, capped by the job's whole allocation rather than what it has free at the call (when data the job holds leaves less free, they are chosen again with the same headroom, half the limit less what is held: a lower chunk, and IncrementalPCA for ``auto`` when the covariance matrix no longer fits, with a warning for IncrementalPCA, whose result changes with its chunk; a method whose smallest chunk exceeds all that is free, the footprint taken off, raises ``MemoryError``, which says so when the scores returned in memory are what does not fit), and the cell and gene chunks of the t-test, the Wilcoxon test and pseudo-bulk (``calculate_optimal_chunk_size``, ``calculate_wilcoxon_chunk_size``, at most 15% of it) take it as given, since they identify the result or a resumable run; NB-GLM and apeGLM count each worker's own size as measured once per session in a fresh interpreter importing crispyx, as a worker does (0.4 GB; they were 0.5 and 0.2 GB; when it cannot run within a minute the footprint stands in for that call and the next call measures again), so data the caller loaded is not charged to every worker, and measured only when workers could run and before the controls are loaded, so the measuring process does not add to a job at its fullest (apeGLM's workers are then counted with the dense controls' size reserved, and a fit in the parent is not charged a worker's size); memory settings are otherwise not part of a run's identity, so runs resume as before.
* The Wilcoxon test keeps ``tie_correct=True`` by default; its docstring and :ref:`one-vs-rest` say to pass ``tie_correct=False`` for Scanpy's markers.

**Documentation**

* :doc:`quality_control` gains "Gene-set scores and cell-cycle phase" and "Copy-number profiles", and shows ``cx.pl.violin``, ``cx.pl.dotplot`` and ``check_data`` on a file without perturbations; :ref:`memory-model` gains the new functions, Scrublet's estimate, and what an explicit limit counts. ``basics_2_qc_embedding`` shows the new functions on the bundled screen.

Version 0.2.12
--------------

*Released 2026-11-27.* Fixes from running a 20-sample single-cell dataset through crispyx: Scrublet's memory no longer grows from sample to sample, one-vs-rest markers are ranked as Scanpy ranks them, and psutil is a dependency.

**Changed**

* ``reference="rest"`` results rank each group's genes by score, up-regulated first, as Scanpy ranks markers (``RankGenesGroupsResult.order``, Scanpy's ``uns["rank_genes_groups"]``, ``cx.pl.rank_genes_groups_df`` and the plots); they were ranked by the score's magnitude, which put down-regulated genes among a cluster's markers. Results against a control label are still ranked by magnitude, since a perturbation's effects either way matter; Scanpy ranks those by score too.
* DE results written by an earlier release are recomputed rather than reused (result layout 6), since a one-vs-rest result written with ``scanpy_format=True`` stores the old order.
* psutil is a dependency (it was in the ``test`` and ``benchmark`` extras): every function sized from the memory it detects needs it. Without it, crispyx warned and assumed 16 GB (64 GB in some functions); that fallback is removed.

**Fixed**

* ``cx.pp.scrublet`` held about twice one sample's memory over many samples: the C allocator kept each sample's freed arrays, and the next sample, whose arrays have other sizes, grew past them. It hands freed memory back to the system after each sample (``malloc_trim`` on Linux, ``malloc_zone_pressure_relief`` on macOS), so the peak is one sample's Scanpy run: on 10 samples of 10,000 cells on a Mac, 9.1 GB, where it was 14.5 GB and one sample alone takes 8.7 GB. Scanpy's own run is not streamed, so ``scrublet`` takes no ``memory_limit_gb``.
* ``cx.read_mtx`` and ``cx.read_10x_mtx`` drop each parsed block before the next and hand freed memory back after parsing and after each band (the last block was held while the bands were written), so resident memory no longer climbs from band to band (1.55 to 1.81 GB over five bands at ``memory_limit_gb=1`` on a Mac; 1.44 GB in each now). On macOS, pandas' parser buffers still stay resident until the system is short of memory, so a run there can exceed the budget; :ref:`memory-model` gives the measurements.
* ``cx.pl.top_genes_bar`` keeps ``de_df``'s ranking and plots only ``group``'s rows; it re-sorted by score, so against a control it showed no down-regulated genes, and a table of several groups mixed them.

**Documentation**

* :ref:`one-vs-rest` says how markers are ranked, and that crispyx's Wilcoxon test corrects for ties by default where Scanpy does not (``tie_correct=True`` in Scanpy for the same p-values), which with many zeros lifts genes few cells express.
* :ref:`memory-model` gains ``scrublet`` and how freed memory the allocator keeps shows in resident memory.

Version 0.2.11
--------------

*Released 2026-11-26.* A multi-sample single-cell dataset without perturbations goes from counts to QC flags, per-sample highly variable genes, clusters and cluster markers with crispyx alone: per-cell QC metrics, MAD outlier flags, per-sample Scrublet, ``batch_key`` for highly variable genes, Leiden clustering, one-vs-rest markers and zero-filled concatenation.

**Added**

* ``cx.pp.calculate_qc_metrics``: Scanpy's per-cell (``n_genes_by_counts``, ``total_counts``, ``total_counts_<set>``, ``pct_counts_<set>`` for each boolean ``var`` column in ``qc_vars``, and their ``log1p_`` columns) and per-gene metrics, in one pass over the matrix in its stored layout (CSR, CSC or dense). They are written to the file's ``obs`` and ``var`` by default; ``inplace=False`` returns them as Scanpy does. ``percent_top`` is not computed.
* ``cx.pp.mad_outliers``: ``<key>_low`` / ``<key>_high`` flags for ``obs`` values more than ``nmads`` (unscaled) median absolute deviations from the median of each ``groupby`` group, so samples sequenced at different depths each get their own thresholds. Reads ``obs`` only.
* ``cx.pp.scrublet``: :func:`scanpy.pp.scrublet` on each ``batch_key`` group (and ``cell_mask``) read from disk in turn, so memory holds one sample, never the file (a CSC file is read once per sample, a column block at a time); same scores as Scanpy's ``batch_key``. The automatic threshold needs scikit-image: ``pip install 'crispyx[scrublet]'``.
* ``batch_key`` in ``cx.pp.highly_variable_genes``: genes are selected within each batch and combined as Scanpy does (``highly_variable_nbatches``, ``highly_variable_rank`` or ``highly_variable_intersection``), for all flavors, with ``cell_mask`` applied within each batch. Both passes accumulate every batch at once, so the matrix is still read twice whatever the number of batches. ``flavor="seurat_v3_paper"`` (Scanpy's) ranks by the number of batches first, then median rank; without ``batch_key`` it equals ``"seurat_v3"``.
* ``cx.tl.leiden``: Leiden clusters of the neighbour graph that ``cx.pp.neighbors`` stored, in ``obs["leiden"]``, by :func:`scanpy.tl.leiden` with ``flavor="igraph"`` on the graph alone (``X`` is not read); needs ``pip install 'crispyx[leiden]'``.
* ``reference="rest"`` (or ``control_label="rest"``) in ``cx.tl.rank_genes_groups``, ``cx.wilcoxon_test`` and ``cx.t_test``: each group against every other labelled cell, Scanpy's one-vs-rest markers, with the same scores, p-values, fold changes and detection rates when every cell has a label (Scanpy puts unlabelled cells in the rest). The Wilcoxon test ranks all cells once per gene chunk, which gives every group's rank sum at once; the t-test takes the rest's moments from the totals of the pass it already makes. ``pts_rest`` is then a layer, since the rest differs by group. Resumable as the control comparison is; it needs two labelled groups and refuses a group named ``rest``, and NB-GLM, ``batch_column`` and ``distribution="hypergeometric"`` refuse it.
* ``join="outer"`` in ``cx.pp.concat_h5ad``: every file's genes, as zeros in the files that lack them (pipelines that list only the genes detected in each sample), each with the ``var`` values of the first file that has it (a column some file lacks becomes nullable, NA there; ``calculate_qc_metrics`` counts an NA flag as not in the set, and one with numbers in some files and text in others is stored as text, as in ``obs``); no extra pass over the matrices. A cell shared by two files is compared over all the output's genes.

**Changed**

* Scanpy 1.10 is the minimum (was 1.9.2), for ``sc.pp.scrublet`` and ``sc.tl.leiden(flavor="igraph")``.

**Fixed**

* ``cx.pp.highly_variable_genes`` squares integer counts in float64: with ``int32`` counts, a count above 46,340 overflowed and gave its gene a wrong variance.

**Documentation**

* :doc:`quality_control` gains "Per-cell metrics, outliers and doublets", HVGs over several samples and Leiden clustering; :doc:`differential_expression` gains "Markers: each group against the rest"; :doc:`large_data` describes ``join="outer"``.

Version 0.2.10
--------------

*Released 2026-11-25.* MatrixMarket count matrices convert to h5ad without being read into memory, three basic tutorials run or name every public function, and NB-GLM applies its mean floor where DESeq2 does, which changes results at a floor of 0.5 (pseudo-bulk, bulk) and none at the single-cell default.

**Added**

* ``cx.read_10x_mtx`` and ``cx.read_mtx``: a MatrixMarket matrix (gzipped files read as they are; ``read_mtx`` also takes ``.bz2``), with or without its barcode and feature tables, streamed into an h5ad file with the names and defaults of Scanpy's ``sc.read_10x_mtx`` / ``sc.read_mtx``, which hold the whole matrix in memory several times over. The entries are parsed a block at a time, appended to one scratch file per band of cells (12 bytes per non-zero, in the temporary directory when it is on disk and has room, else beside the output) and written band by band, each sized to ``memory_limit_gb``, so they may come sorted by barcode, sorted by gene or unsorted; a band that holds more than its share (cells ordered by size) is built in parts. ``read_10x_mtx`` also reads what Scanpy refuses in this layout: a feature table with one column (gene names) or two (no feature types), and plain or gzipped files under either ``features.tsv`` or ``genes.tsv``; names are taken as written, so a gene called ``NA`` keeps its name, and a table whose lines differ in their number of fields is refused rather than padded. A file that is truncated (fewer entries than its header declares), has an index outside its shape, a line that is not three numbers or a value the requested ``dtype`` cannot hold (an integer out of range, a real one that overflows, duplicate entries whose sum does either), or is not an ``integer`` or ``real`` ``general`` coordinate matrix raises and leaves no output; so does a size line with a negative number. Duplicate entries are summed, and a sum of zero is not stored. A ``real`` matrix is parsed with correctly rounded decimal conversion, so float64 output equals ``scipy.io.mmread``'s; a ``dtype`` scipy.sparse cannot store is refused before the file is read. The output is reused by the same call on unchanged files (``force=True`` converts again).

**Changed**

* ``cx.tl.rank_genes_groups`` takes ``output_path`` in place of ``output_dir``, as the three test functions behind it do (they mark ``output_dir`` as deprecated); ``data_name`` still names the result beside the input when no path is given.
* DE results written by an earlier release are recomputed rather than reused (result layout 5): the NB-GLM change below alters the standard errors, statistics and p-values a call writes.
* NB-GLM applies the mean floor ``min_mu`` where DESeq2 applies it: the Wald standard error is built from the fitted mean held at the floor, and with covariates so are the means the gene-wise dispersions are fitted at. Since 0.1.5 crispyx had built both from the fitted mean itself, as PyDESeq2 did until 0.7.0 (released 2026-11-25) moved to R DESeq2's convention; the reason given then, that DESeq2 keeps the floor out, held for PyDESeq2 only. Results at the default floor for sparse counts (1e-6) do not change: no cell is floored (on the bundled dataset every statistic is identical). At 0.5, the default when fewer than half of the counts are zero (pseudo-bulk, bulk), genes with a fitted mean under the floor in some cell get a smaller standard error: on simulated counts z moved by up to 0.3 on a quarter of the genes without covariates and by up to 0.07 with one, with the same calls at p < 0.05. On the pseudo-bulk of the CD4+ T-cell tutorial (floor 0.5) the median per-target correlation with the authors' estimates, made with a PyDESeq2 of the earlier convention, goes from 0.9999 to 0.9995, hits per target from 39.32 to 39.29 and false hits per fake target from 8.0 to 7.8. ``cx.pp.compare_controls`` runs the same test. The default rule for the floor is unchanged, and :doc:`notebooks/size_factor_comparison`, re-run, still supports it: on pseudo-bulk 3.1-3.9% of null genes fall below p = 0.05 at 0.5 (3.0-3.8% before), while 0.5 forced on single cells now gives 8-11% when the groups differ in depth (4.0-4.9% before) and 1e-6 is unchanged.

**Fixed**

* ``cx.detect_gene_symbol_column`` (and so ``cx.infer_columns`` and the hint in ``cx.pp.check_data``) took any ``var`` column that did not look like Ensembl IDs for the gene symbols: on a file from ``cx.read_10x_mtx`` it returned ``feature_types``, or ``gene_ids`` when the identifiers were not Ensembl's, and a count or a flag (``n_cells``, ``highly_variable``) qualified as well. A candidate is now a text column that is named for symbols (``gene_symbols``, ``symbol``, ...) or whose values, missing ones aside, are mostly distinct, and never one named for identifiers (``gene_ids``, ``feature_id``, ...).
* ``cx.write_obs`` and ``cx.write_var`` failed with HDF5's ``file is already open for read-only`` when a ``cx.AnnData`` object in the same process had the file open (any ``.shape`` or ``.obs`` access opens it), also when given its path: they now close crispyx's own handles on the file first (also one that opened the file, or showed a table of it, by a relative path before the working directory changed), and each reopens on its next access. Every ``cx.AnnData`` on the file also drops the ``obs`` and ``var`` it had shown, so it reads the new table, after these two and after the functions that update a file in place (``cx.pp.highly_variable_genes``, ``cx.normalise_perturbation_labels``, ``cx.standardise_gene_names``). A handle crispyx does not own (an h5py file, a backed anndata object) gives an error that says so.
* The progress bars of ``cx.pp.highly_variable_genes`` and ``cx.pp.pca`` ignored ``TQDM_DISABLE``, which silences every other crispyx bar: they are drawn through the same helper now, as plain tqdm bars where they were notebook widgets. ``TQDM_DISABLE`` needs tqdm 4.66, which is now the minimum (was 4.50).

**Documentation**

* :doc:`data_preparation` gains "From a MatrixMarket file"; the comparison page no longer says crispyx does not read MatrixMarket or CSV.
* The single basic tutorial is replaced by three, each run on the bundled dataset in under a minute and ending with a table of its area's functions: reading and preparing data (the MatrixMarket and CSV readers, guide assignment, label and gene-name helpers, ``check_data``, ``collapse_genes``, ``recover_counts``, ``concat_h5ad``, layout conversion and compression), QC, normalisation and embedding, and effects and differential expression (pseudo-bulk, the three tests, ``nb_offset_test``, fold-change shrinkage, plots, overlap, profiling). 30 public names that no notebook showed are now run or named; ``tests/test_tutorial_coverage.py`` fails when a namespace method, or a top-level name that is not a function one of them wraps, is in none of the three. The ``crispyx_tutorial`` page is removed.
* :doc:`quality_control` documents ``cx.pp.subsample``, which was on no guide page; the README no longer says crispyx starts from an ``.h5ad`` file only.

Version 0.2.9
-------------

*Released 2026-11-23.* PCA holds one gene x gene matrix instead of about 3.4, sizes itself from ``memory_limit_gb``, and writes its scores to the file as it goes; the docs gain a memory model for every streaming function.

**Changed**

* ``cx.pp.pca(method="covariance")``, renamed from ``"sparse_cov"`` (it densified each chunk; nothing about it was sparse), accumulates ``XᵀX`` in place with BLAS ``syrk`` in float64, centres it in column blocks and hands it to ``eigh`` to overwrite, so it holds one ``8 × genes²``-byte matrix where the old code held about 3.4 (the matrix, ``XᵀX / n``, the mean outer product and ``eigh``'s copy): on 20,000 cells x 4,000 genes the peak falls from 429 MB to 292 MB, and at 33,000 genes the gene x gene matrices it holds fall from about 30 GB to 8.7 GB. The covariance was summed in the input's float32 as ``E[x²] - E[x]²`` before, which loses precision for a gene whose mean dwarfs its spread (0.5% in the explained variance with five genes shifted by 1e7); it is summed in float64 around the first chunk's means now, and matches an exact PCA within 2e-14 in the explained variance on 200,000 cells.
* ``cx.pp.pca`` takes ``memory_limit_gb`` like the rest of crispyx and picks its method and chunk size from a stated peak (``8 g² + 16 c g`` bytes plus 64 MB for covariance, ``50 (c + k) g + 32 (c + k)²`` plus 64 MB for incremental, at most 6% below the peaks measured on a Linux server at 512- and 2,048-cell chunks, plus three full-width input rows per cell of the chunk when PCA uses a gene subset, fitted to a 2-million-cell screen): covariance whenever its peak fits in half the budget, IncrementalPCA (approximate beyond its leading components, and 2.5-7 times slower) only when it does not, and a chunk of 4,096 cells unless that does not fit in half, so the same file gets the same chunk, and so the same IncrementalPCA result, on any machine with the memory. ``uns['pca']`` records the method and the chunk. Forcing ``method="covariance"`` when its peak at the smallest chunk (chiefly the matrix) exceeds the budget raises ``MemoryError`` before the passes (with ``copy=True``, after loading the file), naming the size and the alternatives, instead of the job being killed partway. Without psutil, PCA assumes 16 GB (capped by the job's grant) and warns, where the shared fallback is 64 GB.
* On a crispyx backed file ``cx.pp.pca`` writes the scores a chunk at a time, to a hidden scratch file beside the output that is copied into ``obsm["X_pca"]`` once complete, so its memory grows with the number of cells only by a CSR file's 8-byte row index, and a run killed during its passes leaves the file as it was (a kill can leave a hidden ``.<name>.X_pca.<pid>.partial`` beside it to delete); ``X_pca``, ``varm['PCs']`` and ``uns['pca']`` are then written together in one session. It reads ``.X`` through h5py rather than opening the file as a backed AnnData, which loads ``obsm``, ``obsp``, ``varm`` and ``uns`` (a previous embedding or neighbour graph) into memory, and so reads a standardized file's linked ``X`` read-only. On a CSC file each row chunk still reads the whole matrix; convert it to CSR first.
* ``cx.pp.pca(method="incremental")`` joins a final chunk shorter than ``n_comps`` to the one before it; it was left out of the fit.
* ``cx.pp.pca`` components follow scikit-learn's sign convention (each one's largest loading is positive), so ``X_pca`` no longer flips with the BLAS library or thread count; ``uns['pca']['variance']`` of the covariance method is the sample variance (divided by n - 1), as IncrementalPCA, scikit-learn and Scanpy report, where it was divided by n.
* ``cx.pp.pca`` projects a sparse chunk without densifying it (``x @ Vᵀ - mean @ Vᵀ``), densifies only the non-zeros' cast for the fit, and passes each chunk to IncrementalPCA without a further copy. It opens the file read-only for its passes and for writing only to store the results; it checks first that it can, and stops before the passes with a clear error when another handle holds the file (another process's, with HDF5 file locking on), the file is not writable, or its directory does not take the scratch file. A handle opened on the file during the passes makes the final write fail with the same error.

**Fixed**

* ``cx.pp.pca``, ``cx.pp.neighbors`` and ``cx.tl.umap`` given a path opened it as anndata's backed object and stored their results in its memory, where they were lost: they now open it as a crispyx backed file and write the results into it.
* ``cx.pp.highly_variable_genes``, ``standardise_gene_names`` and ``normalise_perturbation_labels`` given a crispyx backed file whose read handle was open (any ``.shape`` or ``.obs`` access opens it) failed to write in place with ``OSError: file is already open for read-only``: they close the object's handle just before writing, and it reopens on its next access. Given a backed anndata object, ``cx.pp.highly_variable_genes`` with ``inplace=True`` says to pass the path instead, before computing. ``cx.pp.highly_variable_genes`` passes the object, not its path, so the namespace call gets the fix too.

**Removed**

* ``crispyx.data.calculate_pca_chunk_size``; PCA's sizing lives in ``crispyx.preprocessing.embedding``.

**Documentation**

* :ref:`memory-model` lists, for each streaming function, what its peak memory grows with and whether ``memory_limit_gb`` bounds it, including the terms that still grow with the screen. The installation, NB-GLM, QC and README pages no longer claim memory independent of the dataset where the code does not bound it.

Version 0.2.8
-------------

*Released 2026-11-21.* The offset test's control dispersion is shrunk toward the trend, so no gene is tested as Poisson by chance, and text count tables convert to h5ad without being read into memory.

**Added**

* ``cx.read_csv`` and ``cx.read_text``: a text table of counts (``.gz`` and ``.bz2`` read as they are) streamed into an h5ad file, with the names, defaults and header rules of Scanpy's ``sc.read_csv`` / ``sc.read_text`` (``anndata.io``), which read the whole table into memory: a 1.2-million-cell table converts in the memory of one block of non-zeros. ``transpose=True`` takes the rows as genes, in place of Scanpy's ``.T``. The output carries crispyx's provenance, so the same call on the same file reuses it.

**Changed**

* ``cx.tl.nb_offset_test`` without ``covariates`` (with ``strata`` or without, one stratum) tests each gene at DESeq2's maximum a posteriori dispersion toward the mean-dispersion trend by default (new ``shrink_dispersion=True``, the name and default of ``nb_glm_test``), instead of at its method-of-moments estimate. Near 0.5 counts per cell the estimate's sampling SD is as large as typical dispersions, so a gene whose controls happened to vary less than Poisson was tested at the floor 1e-8, as Poisson, with too small a standard error: with 400 controls and every gene at dispersion 0.05, a quarter of the genes sat at the floor (17 of 300 with 3,000 controls), and none does now. The likelihood is the moment estimate's sampling distribution (the delta-method variance in the sample variance and the sample mean), so the controls are still read once. From 0.5 counts up the prior is centred on the parametric trend rescaled to the median of the estimates around it, in quantile bins of log mean (``crispyx.de.glm.median_scaled_trend``, the ``dispersion_trend`` layer there): the parametric fit follows the mean dispersion, which on a genome-wide screen's controls sat 1.6 times above the median of precise estimates and would have pulled floored genes 1.7 times too high; rescaled, they sit 1.25 times too high and their error is half to three fifths lower. Genes below 0.5 counts keep the unscaled trend, which on those controls was within 25% above their dispersions, where the rescaled one fell 20-35% below. ``dispersion_raw`` keeps the moment estimates, ``uns["dispersion_prior_var"]`` records the prior variance, and ``shrink_dispersion=False`` restores the unshrunk test. With ``covariates`` the parameter switches the MAP step of the controls' DESeq2 fit, which was always on.

Version 0.2.7
-------------

*Released 2026-11-18.* Perturbation-sorted files that open and sort faster, and a much faster t-test, above all on unsorted files and on a subset of perturbations.

**Changed**

* A file sorted by perturbation (``sort_by_perturbation``, ``cx.pp.qc_summary(sort_by_perturbation=True)``) no longer stores each perturbation's row range in ``uns["sorting_metadata"]``, which now holds only ``sorted_by``, ``control_label``, ``original_path`` and ``timestamp``: h5ad wrote the ranges as one HDF5 dataset per perturbation, which every backed open read (1.3 s per open at 18,000 perturbations). ``nb_glm_test`` and ``nb_offset_test`` find each perturbation's contiguous rows from ``obs`` instead, so a stale range can no longer send them the wrong cells, and a perturbation that is contiguous in an otherwise unsorted file is read as one slice too. On a 300k-cell, 5,000-perturbation screen the sorted file opens in 0.08 s instead of 0.44 s and sorts in 0.6 s instead of 2.0 s. Sorted copies written by an earlier release are rewritten when next used (sorted layout 2).
* ``cx.tl.t_test`` sums each group's moments in one numba pass over a chunk's stored entries instead of one mask and row selection per group, in float64 throughout: on the screen above a full run takes 2.8 s instead of 22 s unsorted and 2.7 s instead of 3.6 s sorted. Statistics change only by float32 rounding of the per-chunk sums (relative 1e-6), and are the same whether or not the file is sorted.
* ``cx.tl.t_test(perturbations=...)`` does not read stretches of rows that hold none of the tested perturbations or controls: on a file sorted by perturbation it reads only their own row ranges (0.17 s instead of 0.56 s for 20 of the 5,000). Chunks streamed with a row selection (``t_test``, ``residual_effects``, filtered copies) start at the first selected row the previous chunk left uncovered rather than on a fixed grid, which never takes more chunks than the grid.

**Removed**

* ``crispyx.data.get_perturbation_slice``, which nothing called; ``crispyx._core.grouping.contiguous_ranges`` gives every contiguous label's rows at once.

Version 0.2.6
-------------

*Released 2026-11-01.* Faster sorting and offset fits on genome-wide screens, long DE runs that resume by default, shrinkage toward each gene's shared response, and a Wilcoxon null that holds for genes few cells express.

**Added**

* ``cx.tl.shrink_lfc_arrays(centre="pooled", n_cells=)``: shrinks each perturbation's fold change toward its gene's pooled fold change across the perturbations, ``ln(sum_p n_p exp(lfc_p) / sum_p n_p)``, rather than toward zero, so noise goes to the response the perturbations share instead of removing it. The cell-count weights keep the centre unbiased for lowly expressed genes, where a precision-weighted mean drifts upward; upward fold changes with a standard error above 5 are left out, and a mean shift pools only the entries within three standard errors of the centre, so a few strong effects do not lift it while a shared response stays in. The result's ``centre`` holds it.

* ``cx.pp.qc_summary(sort_by_perturbation=True)`` writes the filtered file with its cells in perturbation order, the controls first, with ``uns["sorting_metadata"]`` as ``sort_by_perturbation`` writes it, so ``nb_glm_test`` and ``nb_offset_test`` read it without a separate sort. The kept rows of ``X`` and every layer are placed from the same passes over the source (in row bands within half of ``memory_limit_gb``), and ``obs``, ``obsm`` and ``obsp`` follow. ``cx.pp.qc_summary`` also takes ``memory_limit_gb``.
* ``cx.tl.shrink_lfc`` on a result file takes ``exclude``, ``floor``, ``centre`` and ``n_cells`` as ``shrink_lfc_arrays`` does, a block of rows at a time (``method="stats"``, with the global or a per-comparison prior); ``exclude`` may be any scipy sparse matrix, and the pooled centre goes to ``var["shrinkage_centre"]`` (dropped when a pooled result is re-shrunk toward zero). ``method="stats"`` now computes the same closed form as ``shrink_lfc_arrays``: the same fold changes and SEs as before, except that an entry with a non-finite fold change or SE is NaN rather than passed through, and the hybrid-fallback log line is gone.
* ``cx.tl.wilcoxon_test(distribution="hypergeometric")``: a rank-sum null that keeps the group's count of expressing cells hypergeometric in each stratum, with the rank sum given that count normal. For genes that few cells express, the default normal approximation gives p-values orders of magnitude too small (one expressing cell of 60 against 3 of 3,000 controls: 9e-4 against a permutation p of 0.08), which made groups of control cells as significant as real perturbations; the new null comes within about 1.5x of the permutation p-value, pooled or batch-stratified. The default stays ``"normal"`` (Scanpy's); ``z_score`` and the AUC are the same under both, and ``uns["distribution"]`` records the choice.

**Changed**

* ``cx.tl.t_test``, ``cx.tl.wilcoxon_test``, ``cx.tl.nb_glm_test`` and ``cx.tl.nb_offset_test`` resume an interrupted run by default (``resume=True``; ``nb_offset_test`` gains ``resume`` and ``checkpoint_interval``, saving the perturbations it has finished): rerunning a killed call continues from its checkpoint. A checkpoint is used only when it comes from the same crispyx version, input file and result-affecting arguments (``n_jobs`` and ``memory_limit_gb`` may differ); ``resume=False`` or ``force=True`` starts over. An in-memory AnnData does not resume unless asked, and ``rank_genes_groups`` passes ``resume`` through to the method. ``batch_process`` keeps ``resume=False``.
* ``sort_by_perturbation`` reads its source in order and copies each row to its place, rather than gathering each output chunk's rows from across the file: a scattered 400k-cell gzip file sorts in 1.5 s instead of 84 s, with identical output. When the sorted matrix does not fit half of the new ``memory_limit_gb`` it is written in row bands, one sequential pass over the source each or, where page cache counts against the memory limit (a Slurm job), one pass spilling the later bands to disk, as the format converters do; a CSC source is read by columns, and a dense one in order like a sparse one. The sort shows a progress bar, and ``nb_glm_test`` and ``nb_offset_test`` pass their memory limit to it.
* ``cx.tl.nb_offset_test`` with ``strata``: a stratum's control mean has a prior worth one count at the pooled control mean, ``m (sum y + 1) / (m sum s + 1)``, instead of one cell. A rare gene that happens to have no count among a stratum's controls stays near the pooled mean rather than hundreds of times below it, which with the large dispersion of such genes let a single count among the perturbed cells raise the fold change by 6-10 (ln) with a standard error above 5; a gene the controls' depth shows to be absent from a stratum still gets a small baseline there.
* ``cx.tl.nb_glm_test`` with covariates takes the Cox-Reid adjustment of its dispersion search through the Schur complement of the design's one-hot block (strata, batches) instead of factorising the whole ``XᵀWX`` at every grid point of every gene: the search costs the strata times the other columns squared rather than the columns cubed, about 30 times faster at 600 strata, with the same dispersions to the search's tolerance.
* ``cx.tl.nb_offset_test`` iterates only the tested genes that have not converged, instead of every gene of the matrix until the slowest converges: about twice as fast when the filters keep half the genes, with results unchanged to 1e-7.

**Fixed**

* A file filtered from one sorted by perturbation (``cx.pp.qc_summary`` without ``sort_by_perturbation``, a subsample or another cell filter) kept the source's ``uns["sorting_metadata"]`` row ranges, so ``nb_glm_test`` and ``nb_offset_test`` read each perturbation's cells from the source's row positions and fitted the wrong cells without warning. The ranges are now rebuilt from the kept cells, and dropped if they are no longer contiguous.
* DE results written by an earlier release are recomputed rather than reused (result layout 4): ``nb_offset_test``'s stratum baselines and the saturated-fit convergence below change their values.
* The NB IRLS fits judged convergence on the deviance change relative to the deviance floored at 1e-8, so a saturated fit (deviance near zero, e.g. ``nb_offset_test``'s controls with one unit per covariate level) never converged on rounding noise and its genes came back NaN; the change is now relative to ``|deviance| + 0.1``, DESeq2's ratio.
* ``cx.tl.nb_offset_test`` raises when the controls leave no residual degrees of freedom for their dispersion (as many control units as design columns, or no stratum with two controls) and ``dispersion`` is not given, instead of returning dispersions at the search's bound.
* ``cx.pp.qc_summary`` passed ``cache_mode="memmap"`` by default, which no QC path recognises, so the row-oriented path ran without its chunk cache and read the source again to write the filtered file. It now defaults to ``"disk"`` as ``quality_control_summary`` does, and an unknown ``cache_mode`` raises.

Version 0.2.5
-------------

*Released 2026-10-31.* Utilities for preparing a published screen for analysis
(recovering counts, assigning guides, collapsing split genes, checking the
file), a fixed-offset NB test for many small perturbations against a large,
stratified control set, and exact apeGLM shrinkage.

**Added**

* ``cx.pp.recover_counts``: the integer counts behind a matrix published as
  ``log1p(normalize_total(counts))``, streamed. Each cell's scale factor is
  its recorded total over its ``expm1`` sum (``n_counts_column``), or one
  over its smallest non-zero value; a value that does not come out an integer
  makes the call raise rather than round.
* ``cx.pp.assign_guides``: the guide that dominates each cell's guide-capture
  counts (at least ``min_umi`` UMIs and ``min_ratio`` times the runner-up),
  ``NA`` otherwise, from an array, an AnnData or an h5ad streamed in blocks.
* ``cx.pp.collapse_genes``: sums the rows of ``var`` that are one gene under
  a caller-supplied key (a ``var`` column, a Series indexed by ``var_names``,
  or one key per gene in ``var`` order), streamed,
  dropping rows whose key is missing: Ensembl IDs that share a symbol,
  ``_PAR_Y`` copies beside their X copies, ``var_names_make_unique`` suffixes,
  rows of two annotation releases after a concatenation. ``var`` columns that
  agree within every group are kept; ``n_source_genes`` records the rows per
  gene.
* ``cx.pp.check_data`` (``crispyx.preprocessing.qc.check_perturbation_data``): checks a
  screen's file for the mistakes that mislead an analysis without failing it
  (control synonyms left as perturbations, labels that are still guide names,
  labels differing only by case, truncated hyphenated symbols, targets absent
  from ``var``, duplicate gene names, genes split over several rows,
  non-integer counts, row sums above the recorded totals, inconsistent
  sparse pointers) and returns a list of ``Issue`` with a level;
  ``raise_on_errors`` stops a pipeline on an error.
* ``normalise_perturbation_labels(target_pattern=...)``: a regex with one
  capture group that takes the target gene out of a guide name without
  truncating hyphenated symbols such as ``NKX2-5`` or ``HLA-B``.
* ``cx.tl.nb_offset_test``: the cell-level NB-GLM with a stratum covariate,
  with the stratum effects fixed from one pass over the controls instead of
  estimated jointly. Each perturbation is a one-parameter NB fit on its own
  cells against the controls' per-stratum means (one pseudo-cell at the
  pooled mean keeps a stratum's baseline above zero), at a control-only
  dispersion or one given per gene; the cost is linear in the perturbed
  cells, so a genome-wide screen whose perturbations have 20-40 cells spread
  over hundreds of lane x donor strata, where the joint fit takes days, runs
  in minutes. The result has ``nb_glm_test``'s layout and ``shrink_lfc``
  accepts it (:ref:`nb-offset`). With ``covariates`` instead of ``strata``
  the controls' GLM on any design (one-hot levels and continuous terms such
  as the log cells per pseudo-bulk unit) is fitted once, with DESeq2's
  dispersion steps on the controls alone, and each unit's baseline is its
  fitted control mean: the pseudo-bulk analogue, where ``nb_glm_test`` with
  the same covariates refits the control set in every fit.
* ``cx.tl.shrink_lfc_arrays``: apeGLM shrinkage of fold changes given as
  arrays, with ``exclude`` (entries kept as given and left out of the prior,
  such as each perturbation's own target) and ``floor`` (a lower bound on a
  fold change at the fitted-mean floor); returns the prior scale too.
  ``crispyx.de.glm.cauchy_map`` is the posterior mode itself.
* ``nb_glm_test``, ``nb_offset_test``, ``t_test`` and ``wilcoxon_test`` with
  ``perturbations=[]`` write an empty result (0 x genes) instead of raising,
  so a caller that splits perturbations between estimators needs no guard.
  A file with no non-control group and no selection still raises, and so
  does a selection that names only the control label (a mistake that would
  otherwise write, and cache, an empty result).

**Changed**

* ``nb_glm_test`` with covariates sizes its worker pool from the cores asked
  for, each with an equal share of ``memory_limit_gb``, and its dense gene
  block from half that share (measured at 3-8 dense arrays of cells x
  genes per fit, not the 16 assumed). The block was sized to a tenth of the
  budget and then counted against every worker, which capped the pool at a
  handful of workers however many cores and gigabytes there were. At
  ``verbose=1`` the number of fits, and after the first fit its wall time
  and the time remaining at that rate, are printed.
* ``pb.aggregate`` writes ``X`` as CSR when at most half of its values are
  non-zero (summed units of a few cells over tens of thousands of genes)
  and dense otherwise; a genome-wide screen's pseudo-bulk of 170,000 units
  was 47 GB dense and read in every fit. ``pb.effects`` takes such profiles
  by column: read into memory as CSC when they fit half of
  ``memory_limit_gb``, else through a temporary CSC copy, since a column
  slice of a CSR file reads it whole.
* ``nb_offset_test`` sizes each thread's dense cell block from its share of
  a tenth of ``memory_limit_gb`` rather than giving every thread the whole
  tenth, which committed ``n_jobs`` times the intended memory on a many-core
  machine; and on a perturbation-sorted file it reads each perturbation's
  cells, and the controls, as one slice of the matrix rather than row by
  row (two or three HDF5 reads per cell, minutes over a million cells).
  ``nb_glm_test``'s control pass and ``read_rows_csc`` read consecutive
  rows the same way.
* ``cx.pp.check_data`` samples a CSC file (``pp.convert_to_csc``) a window
  of genes at a time: a window of rows read the whole matrix, eight times
  over. The row-sum check against the recorded totals is skipped for such a
  file, with a warning that says so.
* ``shrink_lfc(method="stats")`` takes each entry's apeGLM posterior mode in
  closed form (the real roots of a cubic) instead of iterating damped Newton
  steps until the slowest entry of a block converges: every entry is at the
  exact optimum, and a result of 150 million entries shrinks in about half a
  minute rather than ten. Values move by less than 1e-6 from the iterated
  ones.

**Fixed**

* ``nb_offset_test``'s control-only dispersion is unbiased over small
  strata. The method-of-moments estimate takes each stratum's residuals
  about the stratum's own baseline, which costs a degree of freedom per
  stratum, but subtracted the full Poisson term; over hundreds of strata of
  two to five controls the raw estimate fell to the floor (0.04 for a true
  0.3 with two controls per stratum), the trend was fitted through it, and
  every z-score was inflated. The expectation now carries the per-stratum
  correction (the ``(n-1)/n`` of a sample variance, with size factors), and
  a stratum of one control contributes nothing.
* ``pb.effects`` failed on the CSR profiles ``pb.aggregate`` now writes for
  mostly-zero units (``ValueError: setting an array element with a
  sequence``), whether aggregated in the same call or given as a saved file.
* The Scanpy-style readers (``pl.rank_genes_groups_df``,
  ``pl.materialize_rank_genes_groups`` and the plots on them) left
  ``logfoldchanges`` out of an ``nb_offset_test`` result, whose fold changes
  are stored as ``X`` like ``nb_glm_test``'s.
* Every function that writes an ``.h5ad`` output now writes it beside the
  final name as a hidden partial file (``.<name>.<pid>-<host>.partial``) and
  renames it into place only once the write is complete and its sparse
  ``X`` pointers are consistent. A run that fails or is killed midway
  (``normalize_total_log1p``, ``downsample_counts``, ``qc_summary``,
  ``pb.normalized_effects`` used to fill their output in place) leaves the
  previous output untouched instead of a truncated file a later call could
  reuse, and two jobs writing the same output no longer rename each other's
  half-written file into place. ``cx.data.check_sparse_layout`` performs the
  pointer check on any file.

**Documentation**

* The README, :doc:`index`, :doc:`comparison`, :doc:`faq`, :doc:`installation`
  and ``llms.txt`` state what crispyx does in the same terms, and stale
  claims are gone: the NB-GLM is no longer described as a simplified model
  without covariates, its agreement with PyDESeq2 is quoted from
  :doc:`nb_glm` (z correlation 0.997-0.9999) rather than as an LFC
  correlation of 0.97, the "2x faster" figure is replaced by a measured
  time, memory is described as set by ``memory_limit_gb`` rather than by
  dataset size, and a version that never existed is no longer cited in
  :doc:`data_preparation`.

Version 0.2.4
-------------

*Released 2026-10-30.* NB-GLM with covariates, apeGLM or several perturbations
per fit no longer needs the control cells dense in memory, and is faster;
results move only within the fits' tolerances.

**Changed**

* NB-GLM with covariates, ``lfc_shrinkage_type="apeglm"`` or
  ``targets_per_fit > 1`` no longer needs the control cells dense in memory:
  they are held sparse and each fit takes the genes a block at a time, the
  block sized from ``memory_limit_gb``. Such a run no longer raises
  ``MemoryError`` for many controls. Results agree with the single-block fit
  within the tolerances of the dispersion search and IRLS.
* ``glm.fit_glm_deseq2`` takes sparse counts, a list of row blocks (the
  controls are passed to every fit without a copy) and ``block_genes``.
* The IRLS of those fits runs in one compiled kernel, a gene per core, about
  5-11x faster at 536,000 cells, and gives the same result on any number of
  cores. With a categorical covariate of many levels (batch, lane, inlet)
  results are unchanged to rounding; with other designs the kernel starts
  each gene from its mean rather than from a Poisson fit, which moves results
  within the fit's tolerances (z by up to about 1e-5 on 535,000 cells, with
  no change in which genes are called).
* The controls are read into memory as CSC in two passes over their rows,
  peaking at the result plus a chunk (50 GB rather than 96 GB for 535,000
  cells). Keep the input CSR (:doc:`faq`).
* The dispersion search forms the likelihood's lgamma terms once per count
  value rather than per cell (20% faster); apeGLM refits a fit's genes on
  its threads when the fit has 100,000 cells or more (about 5x).
* With covariates, apeGLM or ``targets_per_fit > 1``, one perturbation
  against 535,000 control cells and 147 coefficients takes 33 minutes on 32
  cores (89 before this release, which also needed the controls dense).

**Removed**

* ``max_dense_fraction`` (``nb_glm_test``): nothing is held dense in full.

**Fixed**

* NB-GLM without covariates no longer reports a gene as converged when its
  fit is held at the bound on the log mean; such a gene is reported as not
  tested. No gene of a Feng *et al.* targeted-screen subset changes.
* ``batch_process`` resuming or reusing an existing output, ``pca`` /
  ``neighbors`` / ``umap`` given a path, and standardization no longer read
  every layer of the file into memory.

**Documentation**

* The notes that controls must fit in memory for a fit with covariates are
  gone (:doc:`nb_glm`, :doc:`covariate_adjustment`, ``compare_controls``); the
  :doc:`faq` says to keep the file CSR for ``nb_glm_test``.
* The tutorials are re-executed on 0.2.4.

Version 0.2.3
-------------

*Released 2026-10-26.* NB-GLM results change: the default size factors,
dispersions and mean floor are all new. See :ref:`nb-glm` and
:ref:`size-factors`.

**Added**

* ``size_factor_method="geomeans"``: causarray's median of ratios against the
  controls' geometric means (:ref:`size-factors`).
* ``targets_per_fit=k`` fits ``k`` perturbations in one model with all the
  controls, as a pseudo-bulk DESeq2 analysis with many targets per model does
  (:ref:`targets-per-fit`).
* ``cx.pp.compare_controls``, ``cx.pp.control_guide_correlation`` and
  ``cx.pl.control_guide_correlation`` check the control cells before testing
  (:ref:`check-controls`).
* ``cx.tl.rank_genes_groups(method="nb_glm")`` passes on
  ``size_factor_method``, ``targets_per_fit``, ``min_mu`` and
  ``shrink_dispersion``.
* :doc:`notebooks/size_factor_comparison` compares the size factors and mean
  floors on screens with known truth.

**Changed**

* ``nb_glm_test`` raises if the input is not raw counts.
* ``size_factor_method`` defaults to ``"libsize"`` (each cell's total count).
  ``"deseq2"`` takes the controls as its reference and falls back to
  ``"geomeans"`` with fewer than five reference genes.
* Dispersions are estimated per comparison, as DESeq2 does, and scale to
  genome-wide screens (:ref:`nb-glm`). For agreement with PyDESeq2, see
  :ref:`pydeseq2-parity`.
* ``min_mu`` defaults to ``None``: 1e-6 when at least half of the counts are
  zero, else 0.5. Pass ``min_mu=0.5`` for the previous single-cell behaviour
  (:ref:`mean-floor`).
* Results store the dispersions as the layers ``dispersion``,
  ``dispersion_raw`` and ``dispersion_trend``, replacing ``var["dispersion"]``
  and the ``iterations`` layer. ``max_iter`` and ``tol`` default to 100 and 1e-8.
* A perturbation confounded with a covariate fails on its own, with the reason
  logged, instead of failing the run.
* When the parametric dispersion trend fails, it falls back to the trimmed mean
  of the gene-wise dispersions, as in PyDESeq2.

**Removed**

* ``size_factor_method="sparse"``, ``size_factor_scope`` and
  ``scale_size_factors``.
* The global dispersion and its parameters: ``dispersion_scope``,
  ``dispersion_method``, ``use_map_dispersion``, ``freeze_control``,
  ``use_control_cache``, ``se_method``, ``optimization_method``,
  ``irls_batch_size`` and ``cook_filter``; also ``glm.NBGLMFitter``.
* ``calculate_nb_glm_chunk_size``. In ``nb_glm_test``, ``chunk_size`` now sets
  the cells read per block for the size factors (2,048 by default).

**Fixed**

* ``nb_glm_test`` reorders user-supplied ``size_factors`` when it sorts a
  large input by perturbation; they were misaligned with the cells.
* ``cx.pb.aggregate`` with a ``gene_name_column`` that differs from
  ``var_names`` (e.g. Ensembl IDs with a symbol column) failed to write its
  result.
* NB-GLM counts a stored zero in the controls as a cell not expressing the
  gene, as it already did in the perturbed cells (``pts_rest`` and the
  expression filters).
* With covariates, the starting dispersions use the same upper bound as the
  search (``max(max_disp, n)``, as PyDESeq2), and a fit no longer keeps a
  second dense copy of each perturbation's cells.
* An invalid ``size_factor_method`` or ``perturbation_column`` is reported
  before the input is read or sorted.
* ``shrink_lfc`` says to re-run ``nb_glm_test`` when given an NB-GLM result
  from before 0.2.3, which lacks the ``dispersion`` layer.

**Documentation**

* NB-GLM has its own page (:doc:`nb_glm`): dispersions, size factors, the mean
  floor, cell level or pseudo-bulk, and matching PyDESeq2.
* The notebooks are listed together under Tutorials; the new
  :doc:`notebooks/control_checks` runs the control checks on the targeted
  screen of Feng *et al.*
* The two ``residual_effects`` notebooks are renamed for their screens:
  :doc:`notebooks/residual_effects_genomewide_zhu` (genome-wide CD4+ T cells,
  Zhu *et al.*) and :doc:`notebooks/residual_effects_targeted_feng` (targeted
  iPSC screen, Feng *et al.*).
* :doc:`notebooks/residual_effects_targeted_feng` re-run on 0.2.3, with a Part 4
  that repeats the effects with the non-targeting cells alone as controls.

Version 0.2.2
-------------

*Released 2026-10-25.*

* **``aggregate_pseudobulk`` and ``compute_pseudobulk_effects`` no longer
  load their result into memory to write it.** Both accumulated into
  temporary memory-mapped files and then read them whole to write the
  output. Profiles are now copied into the output a block of rows at a
  time, and effects are written a block of 512 genes at a time straight
  into the output (HDF5-chunked by gene block), with no temporary files.
  Values are bit-identical.
* **``convert_to_csc`` and ``convert_to_csr`` are 5-8x faster.** Each
  chunk's non-zeros were placed by a stable sort; one linear pass in
  source order places them the same way. On 300,000 FengTS cells
  (1.5 billion non-zeros, local SSD) the CSC conversion takes 14.5 s
  instead of 122 s, and 19 s instead of 119 s in four column bands; files
  are byte-identical. Most of a Wilcoxon run on a large screen was this
  conversion (78-86% on Huang).
* **Under a memory limit, a conversion in several bands reads its source
  once.** When the output buffers exceed half of ``memory_limit_gb`` the
  converters work in bands, and each band re-read the source. Where page
  cache counts against the limit (a Slurm or cgroup job) those re-reads
  come from storage. There the first band is now built in memory while the
  other bands' non-zeros are spilled to one file per band in the temporary
  directory (about 12 bytes each for float32 data), then read back band by
  band. A RAM-backed temporary directory (``tmpfs``) is skipped, since the
  spill would count against the same limit; the output's directory is used
  instead when it has room and, on the source's filesystem, only where the
  spill's write and read cost less than the re-reads; otherwise the
  re-reads stay. The soft open-file limit is raised toward the hard one
  when the bands need it. On a Slurm-based HPC cluster (source on Lustre,
  spill on node-local ``/tmp``), a 17.6 GB, 429,000-cell file converts in 5 bands in 330-400 s,
  against 600-720 s re-reading and 711 s for 0.2.1, and in 1 band in
  ~240 s. The full Huang-HCT116 screen (206 GB, 3.4 million cells, 3 bands,
  110 GB spilled) converts in 8,144-8,350 s, against 21,542 s for 0.2.1.
  Off such a limit a re-read is served from page cache and spilling was
  slower (Mac SSD, 4 bands: 26.5 s against 20.8 s), so nothing changes
  there. Files are byte-identical either way.
* **In-memory AnnData is accepted** by ``t_test``, ``wilcoxon_test``,
  ``nb_glm_test``, the QC filters and ``quality_control_summary``, the
  three pseudobulk functions, ``residual_effects``, ``subsample``,
  ``normalize_total_log1p`` and ``downsample_counts`` (and their ``cx.pp`` /
  ``cx.pb`` / ``cx.tl`` forms). The object is written to a scratch file in
  the temporary directory when it is on disk and has room (else beside the
  output), streamed like any input, and removed when the call returns or
  fails; a later run removes one a killed run left. ``output_path``, by
  keyword or position, is required with such input (except by
  ``quality_control_summary``, which then returns its masks only) and
  ``resume`` is refused, since both are defined by the input file. Large
  objects are still better saved once and passed as a path.
* **The GLM's linear algebra goes through factorisations.** No coefficient
  or standard error is computed from an explicit inverse or pseudo-inverse
  any more: two-column fits solve their 2x2 systems by an ``LDL'``
  factorisation (replacing Cramer's rule with its determinant clamped at
  1e-12), standard errors come from Cholesky solves, a singular
  weighted least-squares fit falls back to an SVD of the weighted design,
  and ``check_full_rank`` reads dependent columns off one QR. On Adamson
  this moves results by rounding only (1e-10 relative; the per-comparison
  MAP dispersion, refined to a 1e-4 tolerance, by up to 5e-6).
* **``crispyx.__version__`` is the running code's version.** It was read
  from the installed distribution's metadata, so a source checkout run with
  another crispyx installed reported -- and stamped into its outputs'
  provenance -- the installed version. The version is now set once, in
  ``crispyx/_version.py``, which the package and its build metadata both
  read.
* **Warnings point at the line that called crispyx.** Each warning named a
  fixed number of frames up, which a helper or the in-memory wrapper made
  land inside crispyx (with an absolute path to its source). Warnings are
  now attributed to the first frame outside the package.
* **Fixed: ``nb_glm_test``'s MAP dispersion is Cox-Reid adjusted.** The
  gene-wise dispersions were Cox-Reid adjusted but the MAP step that shrinks
  them toward the trend maximised the plain likelihood, which biases a
  dispersion low by about (n - p) / n for a design of p columns on n
  samples. With a categorical covariate of many levels on few samples (two
  control and two knockdown replicates per batch, 30 or 100 batches) the
  dispersions came out at 0.44-0.50x the truth and null z-scores had a
  robust sd of 1.30-1.36; they are now 1.01x and 1.00, as PyDESeq2's are.
  The prior variance also uses the design's residual degrees of freedom
  rather than assuming two columns. Results change only where the MAP step
  runs: with ``covariates`` and ``dispersion_scope="global"``, and with
  ``dispersion_scope="per_comparison"``. The default (no covariates, global
  dispersion) agrees to rounding (1e-10 relative). On Adamson with ``dispersion_scope=
  "per_comparison"``, dispersions rise by a median 2.4% and agree slightly
  better with PyDESeq2.
* **``nb_glm_test`` names a confounded covariate.** A comparison whose
  design is rank-deficient (every sample of a knockdown in a batch with no
  controls) used to be fitted as a singular system; it now fails with the
  offending column named, is NaN in the result, and is listed in the
  run's warning while the other comparisons go on. A categorical covariate
  level absent from a comparison's cells no longer adds an all-zero column.
  The ``covariates`` docstring says numeric columns are continuous, so a
  batch must be given as strings or a categorical.
* **``convert_to_csc`` and ``convert_to_csr`` evict the file they write.**
  The converted copy, often as large as the source, was written without
  eviction, so under a memory limit that charges page cache (a SLURM job)
  its pages stayed charged to the job into the step that reads it, a
  Wilcoxon test on the CSC copy. Each band is now written in 1 GB slices,
  evicted as they go, as the documentation already said. Nothing changes on
  a personal machine; files are byte-identical.

Version 0.2.1
-------------

*Released 2026-10-23.*

* **Differential expression stays inside ``memory_limit_gb``.** ``t_test``,
  ``nb_glm_test``, ``wilcoxon_test`` and ``shrink_lfc`` no longer hold, or map,
  a perturbations × genes result: each perturbation's row (or gene chunk's
  columns) is written into the result file as it is computed, a file
  allocated up front beside the output that becomes the output when the run
  finishes. Under a memory limit, each checkpoint evicts its pages, so they
  are not charged to a SLURM job's memory. Results are bit-identical to
  0.2.0's.
* **Changed: ``RankGenesGroupsResult`` reads its result file.** A matrix
  within 1% of the memory budget is read once and kept (as fast as before);
  a larger one is read on access (``result.pvalues[i]`` reads one row,
  ``np.asarray(result.pvalues)`` the matrix, ``order`` is computed per row),
  so returning a large result no longer costs its size in memory, and
  ``result["KO1"]`` works however large the result is (the lazy result
  ``wilcoxon_test`` returned for large outputs raised ``IndexError`` there).
  A later call that rewrites the same ``output_path`` changes what an earlier
  result object reads. ``u_statistics`` is ``None`` outside ``wilcoxon_test``
  (it was a matrix of zeros), and so is Scanpy's ``u_stat`` for ``t_test``
  and ``nb_glm_test``; ``t_test``'s Scanpy ``order`` now ranks untested genes
  last, like the other methods.
* **``wilcoxon_test`` writes its results in column blocks.** Each gene chunk
  of results was one small write per perturbation into a row-major file,
  each needing a page read before the write; on a network filesystem that
  is a round trip per perturbation per chunk (on Lustre: 219 s a gene
  chunk with the pages cached, 918 s when evicted, against 22 s now on the
  same node and load). The result's layers are HDF5-chunked as
  (rows, gene chunk width), ~1 MiB each, on every machine (on a local disk
  the two layouts write alike); values are unchanged. On a 1,500-perturbation
  Nourreddine subset writing to Lustre the test now takes 796 s, against
  1,089 s for 0.1.8. Both Wilcoxon paths print a read / compute / write
  split of their gene-chunk loop.
* **Removed: ``wilcoxon_test``'s group-batch streaming path.** With the
  results on disk, the single-pass path's memory is one gene chunk, whose
  width now accounts for every perturbation's results.
* **Faster, smaller ``nb_glm_test`` workers.** Each comparison's worker gets
  its own rows rather than every cell's label (pickled once per comparison,
  ~3.4 million strings on Huang-HCT116), checks that every perturbation has
  cells in one pass instead of one per perturbation, and results are written
  as they finish rather than in submission order. Requires ``joblib>=1.4``. ``uns["pvalue_correction"]`` is now
  recorded, as for the other methods.
* **QC's row-streaming cache is plain files** (``cache_mode="disk"``, was
  ``"memmap"``) in ``$TMPDIR``, read and written sequentially and evicted
  every GB, as are the outputs of the subset, concatenation, sort,
  normalisation and downsampling writers.
* **Fixed: QC read its whole output back into memory** to look up one
  ``obs`` column (a lazy ``obs``/``var``/``uns`` accessor materialised the
  AnnData, ``X`` included): 151 GB for Huang-HCT116, where QC peaked at
  134 GB and was killed on HEK293T after writing its output. The accessors
  now read only their element, and ``perturbation_keep`` counts labels once
  instead of comparing every label against every cell (8 min on
  Replogle-GW-k562).
* **``standardize_dataset`` no longer copies the dataset.** Only the
  metadata changes, so only the metadata is written: the standardized
  file's ``X``, layers and ``raw.X`` are HDF5 external links into the
  source (relative to the cache directory), read transparently by anndata
  and crispyx. Standardizing a 350 GB screen on Lustre took ~12 hours of
  copying, and the copy had come back short without raising three times;
  it is now seconds. The source must stay where it is.
* **Fixed: control inference picked a gene.** A control label is inferred
  only when exactly one label looks like one; several (Huang et al.'s
  ``Non-Targeting`` beside the chymotrypsin-like gene ``CTRL``) raise and ask
  for ``control_label``. An exact ``NTC`` now counts as control-like.
* **Streaming reads evict as they go, under a memory limit.**
  ``iter_matrix_chunks`` drops the pages it has read from the page cache every
  GB, so one pass over a file larger than the job no longer fills its cgroup
  with cache (QC on Huang-HCT116: 117 GB of it). Like every eviction in
  crispyx, it happens only when a cgroup memory limit is visible or the
  process runs in a Slurm job; elsewhere the kernel keeps the cache.
* **When the cgroup limit is not visible** (a job inside a container),
  the memory budget falls back to Slurm's ``SLURM_MEM_PER_NODE`` /
  ``SLURM_MEM_PER_CPU``, and asks for ``memory_limit_gb`` when under Slurm
  without either.
* **One memory budget.** ``quality_control_summary``, ``nb_glm_test``'s
  worker and dense-matrix sizing and ``shrink_lfc``'s worker count read
  ``memory_limit_gb`` capped by the cgroup's headroom (the memory available
  when ``None``), instead of each detecting memory its own way.

Version 0.2.0
-------------

*Released 2026-10-15.*

* **Docs reorganised.** The usage guide is split into task pages under a new
  *User guide* section (loading and preparing data; quality control and
  dimension reduction; pseudo-bulk and effect sizes; differential expression;
  covariate adjustment; custom batch statistics; working with large data), and
  a *Quick start* page opens *Getting started*. The covariate-adjustment
  tutorials are listed under the page comparing the approaches, retitled after
  the method each one illustrates; *Reference* keeps the API, the comparison
  with other tools and the FAQ. ``usage.html`` no longer exists.
* **New: standard errors from ``pb.normalized_effects``** for
  ``method="mean_log1p"``, after Liu et al. (2026,
  `doi:10.64898/2026.10.05.756839 <https://doi.org/10.64898/2026.10.05.756839>`_):
  ``layers["standard_error"]`` (cells independent within a batch, one
  within-batch variance per arm pooled over batches with two or more cells)
  and ``layers["standard_error_robust"]`` (from the spread of the per-batch
  effects; NaN with fewer than two batches). Without ``batch_column`` the
  data is one batch, so the effect and its standard error are the plain
  two-sample ones; that path now streams through the same code, one pass
  however many perturbations there are.
  Its per-(perturbation, batch) sums stay in memory when they fit half the
  memory budget, and go to temporary files otherwise (they always went to
  disk); the results are then finished a block of perturbations at a time,
  so nothing of the size of the output is held beside it;
  ``perturbation_column`` and ``batch_column`` may be ``pd.Series``
  indexed by cell, as in ``wilcoxon_test`` and ``residual_effects``. Checked
  against the effects and standard errors Liu et al. published for the Feng
  et al. targeted screen: they agree to float32 precision. New tutorial,
  *Batch-corrected effects and Wilcoxon tests*, on that screen.
* **Fixed: ``t_test`` with a one-cell group.** A perturbation (or control)
  with a single cell has no variance estimate; it was treated as zero, so
  the test used the other side's standard error alone and reported nearly
  every gene as significant. Such comparisons are now left untested (NaN),
  as in scanpy.
* **Fixed: an ``output_path`` equal to the input file destroyed it.**
  ``pp.subsample`` (and the QC filter) wrote the empty output skeleton over
  the source and then failed reading it; DE functions replaced the input with
  their result; ``normalize_total_log1p``, ``convert_to_csc``/``convert_to_csr``
  and ``sort_by_perturbation`` overwrote it too. Every writer now raises
  ``ValueError`` instead, also when a default output name (from
  ``data_name``) is the input's. Subset
  writes also go to a partial file renamed on success, so an interrupted
  ``subsample`` or QC filter leaves no half-written output.
* **Fixed: cells with a missing perturbation label** were tested as a group
  named ``"nan"`` by ``t_test``, ``wilcoxon_test`` and ``nb_glm_test``. They
  are now in no comparison, as in ``residual_effects``. A labels Series with
  ``NaN`` for some cells is accepted on the same terms.
* **Fixed: ``residual_effects`` z-scores were too large with few controls.**
  Every perturbation's effect shares the error of the control fit, which
  neither null counted: with 50 controls against 200 cells per target, 41%
  of null tests had p < 0.05. ``null="model"`` now divides by
  ``sigma_g * sqrt(1/n_t + h_t)``, with ``h_t`` the control fit's leverage at
  the perturbation's mean design (small with many controls: in the Feng et
  al. tutorial, 10.5% of target x gene pairs are significant instead of
  10.6%); ``null="robust"`` centres on the median
  over perturbations. ``obs["leverage"]`` and ``var["robust_center"]`` are
  written so either z can be recomputed.
* **Fixed: ``residual_effects`` could drop a covariate silently.** The rank
  cutoff ran on ``X^T X``, squaring its condition number, so a covariate of
  large magnitude but modest spread was projected out and effects came out
  wrong. Covariates are now centred and scaled over the controls first.
* **Fixed: ``nb_glm_test`` with controls too large for memory** returned
  all-NaN results whenever covariates, per-comparison size factors or
  per-comparison dispersion were used: only the control cache streams the
  controls from disk, and every other path received no control matrix. It
  now raises ``MemoryError`` with the alternatives up front, and any
  perturbation that fails raises a ``UserWarning`` instead of only a log line.
* **Fixed: ``nb_glm_test``'s fallback from ``size_factor_scope="per_comparison"``**
  on data too large to load used unit size factors (no normalisation at
  all) rather than the global ones its message promised. It now computes
  global size factors, warns, and records ``"global"`` in
  ``uns["size_factor_scope"]``. The per-comparison MAP step also used the
  global offsets instead of the comparison's.
* **Fixed: ``nb_glm_test``'s control-cache fit** estimated its coefficients
  at a per-comparison moments dispersion and reported their SE at the global
  one; it now fits at the global dispersion, matching the uncached fit (log2
  fold changes move by up to ~0.01). A fixed ``dispersion=`` with
  ``shrink_dispersion=False`` was ignored on this path and is now used.
* **Fixed: ``nb_glm_test`` with covariates and ``dispersion_scope="global"``**
  gave a gene almost absent among the controls (one a perturbation switches
  on) a huge dispersion extrapolated from the trend, costing it its test.
  Genes with fewer than 10 control counts now have their dispersion estimated
  within each comparison; ``layers["dispersion"]`` is written instead of
  ``var["dispersion"]`` when any gene needs it.
* **Fixed: ``pb.aggregate`` with nullable covariates.** A donor-level
  ``boolean``/``Int64`` column with missing values, as ``concat_h5ad`` makes
  for a column only some files have, was carried over as an object array
  anndata could not write. Dtypes are now kept. Finding the constant columns
  no longer runs a grouped ``nunique`` over every obs column (one sort, then
  a comparison per column), and a column of unhashable values counts as
  varying instead of raising. Integer columns are compared exactly (64-bit
  IDs above 2**53 are distinct).
* **Fixed: ``concat_h5ad`` and subset writes loaded every layer into
  memory**, once per file for every pass: they opened each file as a backed
  AnnData, which anndata fills with every layer, ``obsm`` and ``obsp``. They
  now read metadata and stream each matrix through h5py, so no layer is ever
  held in memory, as documented.
* **Changed: ``cx.read_backed`` (and ``cx.AnnData.backed``) leave the layers
  on disk.** ``anndata.read_h5ad(backed="r")`` keeps ``X`` on disk but reads
  every layer into memory, each as large as ``X``; every crispyx function
  opens its input this way, so a file with a ``counts`` layer cost that
  layer's size in memory before any work began (124 MB held vs 3 MB on a
  20,000 x 500 test file with two layers). Layers are now sparse datasets
  or HDF5 datasets read as they are sliced, like ``X``; the other slots are
  read as before, and ``to_memory()`` loads everything. A CSC layer streamed
  by rows is now re-read per chunk, as a CSC ``X`` already was.
  ``read_backed`` also takes ``mode="r+"``.
* **Fixed: CSC inputs to ``concat_h5ad`` and ``write_filtered_subset``**
  (``pp.subsample``, the QC filter) were streamed by rows, re-reading the
  whole matrix for every chunk. Both take ``format_mismatch_policy``
  (default ``"auto"``) and stream a CSC ``X`` from a temporary CSR copy
  beside the output, like the other streaming functions. ``concat_h5ad``
  checks the shared cells by reading a CSC ``X`` by columns, with no copy,
  and makes each file's copy only while writing that file's cells, so the
  scratch space needed is that of the largest file, not of all of them.
* **Fixed: ``concat_h5ad`` with an obs column of numbers in one file and text
  in another** failed to write, after a full pass over every matrix. Such
  columns, categorical or not, are now stored as text, and obs is merged
  before any matrix is read. Categorical columns keep their categories' order and ``ordered``
  flag when every file agrees (they were re-sorted and unordered), and
  otherwise take the categories in order of first appearance.
* **Fixed: a run killed while rewriting ``obs`` could not be resumed.** The
  streaming Wilcoxon test deleted its work file's ``obs`` before copying the
  new one in; killed in between, every resume failed with ``KeyError``.
  ``write_obs``/``write_var`` (now also used there) write the new table
  beside the old and swap it in by renames; a swap cut short is finished by
  the next crispyx read or write of the file (``cx.AnnData``,
  ``read_backed``, ``load_obs``, ...), after which anndata reads it too. They encode with anndata's ``write_elem``
  instead of a hand-written encoder that turned missing text into ``""``,
  could not store nullable columns and overflowed past 32,767 categories.
* **Changed: raw-count checks accept float rounding noise** (``2.0000001``)
  and ``downsample_counts`` rounds such values instead of truncating them.
  The noise allowed is absolute (``1e-6``, or two units in the last place of
  the value's dtype), so a large value with a fractional part such as
  ``612345.4`` is still refused.
* **Changed: crispyx requires anndata 0.11 or later** (``anndata.io``).
* **Changed: ``residual_effects`` leaves out perturbed cells in a covariate
  level no control shares**, instead of refusing the whole run; infinite
  numeric covariates raise, and so do missing ones in the cells used (a
  missing value is not a level of its own). ``perturbations`` given as a generator no longer
  prevents reuse of an existing result (also for the DE functions).

Version 0.1.10
--------------

*Released 2026-10-15.*

* **New: ``cx.tl.residual_effects``** (also ``cx.residual_effects``), the
  covariate-adjusted effects of Feng et al. (2026, `doi:10.1016/j.xgen.2025.101076
  <https://doi.org/10.1016/j.xgen.2025.101076>`_). Each gene is fitted to
  the covariates over the control cells, and a perturbation's effect is its
  cells' mean residual. z-scores use the control fit's noise
  (``null="model"``) or the spread across perturbations (``null="robust"``).
  ``covariates`` is required: ``obs`` columns, plus ``log_total_counts`` and
  ``mito_fraction`` computed from the counts. Adjust for donor, lane or
  batch; many perturbations change depth and mitochondrial share, so
  adjusting for those removes part of the effect.
  One pass over the raw counts on disk; cells with a missing label are not
  used. Every chunk is checked for raw counts, and collinear covariates raise
  when they would make a perturbation's effect arbitrary.
  ``format_mismatch_policy`` and ``cx.estimate_disk_usage`` cover the
  temporary CSR copy of a CSC source. On 7.4 million CD4+ T cells (27.6
  billion non-zeros) one call takes under 2 minutes on 32 cores with the file
  in the page cache. New tutorial on that screen: ``residual_effects`` and
  the authors' own model (``nb_glm_test`` on guide x donor pseudo-bulk,
  which reproduces their estimates) against the authors' estimates, and a
  calibration check on fake targets made of non-targeting guides. A second
  tutorial reproduces Feng et al.'s published effects and significance calls
  for their targeted iPSC screen (1.16 million cells), per target and per
  target in each cell line, and compares crispyx's Wilcoxon test.
* **Fixed: ``nb_glm_test`` with covariates** crashed with ``TypeError``
  (missing ``min_mu``) whenever four or more perturbations were fitted on
  worker processes.
* **Faster: ``nb_glm_test`` with covariates** estimates each gene's
  dispersion once, on the control cells with the covariates (DESeq2's MAP
  step), and fits every comparison at that dispersion, as
  ``dispersion_scope="global"`` (the default) already did without
  covariates; before, the option was ignored and every comparison re-ran the
  dispersion search. About twice as fast on the tutorial's pseudo-bulk, and
  slightly closer to the authors' DESeq2 estimates. The dispersion is stored
  once in ``var``. ``dispersion_scope="per_comparison"`` keeps the old fit.
* **Fixed: ``nb_glm_test(dispersion=...)``** was accepted but never used; a
  fixed dispersion now applies to every gene and comparison.
* **Removed: ``nb_glm_test(share_dispersion=...)``**, which was accepted but
  never used; ``dispersion_scope="global"`` is that option.
* **Faster: streaming a sparse matrix along its fast axis** slices
  uncompressed files directly instead of through anndata (about twice as
  fast), and ``write_filtered_subset`` / ``concat_h5ad`` no longer read row
  chunks they do not keep or read rows just to count them.
  ``iter_matrix_chunks`` takes ``selected`` (skip chunks without a selected
  row) and ``read_ahead`` (read the next chunk on a background thread).

Version 0.1.9
-------------

*Released 2026-10-11.*

Follow-ups from using crispyx in the causarray preprocessing. Several
changes alter what results contain, so DE and pseudo-bulk results written by
0.1.8 are recomputed once.

* **Changed: each DE effect quantity is named for what it is.**
  ``effect_size`` is gone from ``RankGenesGroupsResult`` and from the
  per-group ``result[label]``. It meant ``AUC - 0.5`` for ``wilcoxon_test``,
  the difference of means for ``t_test`` and the log fold change for
  ``nb_glm_test``, and ``to_rank_genes_groups_dict()`` exported all three as
  ``"auc"``. Now ``logfoldchanges`` is on every result (including
  ``result[label].logfoldchanges``); ``auc`` (``wilcoxon_test``) and
  ``mean_difference`` (``t_test``) are ``None`` for the other methods, and
  ``"auc"`` is written to the Scanpy structure only for Wilcoxon.
* **Changed: a Wilcoxon result's** ``X`` **is the AUC**, ``U / (n_pert *
  n_ctrl)`` on ``[0, 1]`` with 0.5 for no shift, instead of ``AUC - 0.5``.
  Layer names are unchanged.
* **Changed: ``aggregate_pseudobulk`` requires** ``method``, names each
  profile by its group key (``"donor1|L2/3 IT"`` instead of
  ``pseudobulk_00000000``) and carries every ``obs`` column that is constant
  within a profile (donor sex, age, disease, ...); columns that vary within
  one are listed at ``verbose=1``. ``method="sum"`` is what count models
  need; the old ``"mean_log1p"`` default was silently wrong for them. The
  usage guide shows how ``n_cells`` forms the donor x cell-type composition
  table, a check before pooling cell types.
* **New: ``cx.pp.concat_h5ad``** concatenates h5ad files on disk and keeps
  one copy of the cells they share (checked to be the same cell by their
  expression; differing ``obs`` values are warned about), or refuses any
  overlap with ``shared_cells="error"``. It keeps the genes every file has,
  ``X`` and the common layers, the union of ``obs``, the common ``obsm``
  entries (arrays, sparse matrices and DataFrames), and can label each
  cell's source file. Each file's matrix is read twice: once to size the
  output and check the shared cells, once to write it.
* **Fixed: a DE run interrupted under an older result layout restarts**
  instead of resuming, so a 0.1.8 Wilcoxon checkpoint is not finished with
  0.1.9's AUC values next to its ``AUC - 0.5`` ones.
* **New: ``wilcoxon_test`` accepts the labels as a ``pd.Series``** indexed by
  cell, so a label-permutation null needs no relabelled copy of the data.
  Each Series (its values and name) is its own call: a fixed ``output_path``
  is recomputed for a new shuffle and reused for the same one.
* **New: ``obs["n_genes_tested"]``** in every DE result counts the genes each
  perturbation was tested on after the low-expression filters, and the
  ``wilcoxon_test`` docstring explains how those filters differ from
  ``scanpy.tl.rank_genes_groups``.
* **Fixed: ``PseudobulkMethod`` listed** ``"log_mean"``, which
  ``aggregate_pseudobulk`` rejects (it belongs to
  ``compute_normalized_effects``). Each function now validates against its
  own ``Literal``.
* An in-memory ``AnnData`` is rejected with the line that fixes it
  (``adata.write_h5ad(...)``), and the ``data`` docstrings say a backed one.
* ``shrink_lfc(method="full")`` no longer strips a ``/workspace/`` prefix or
  searches ``.cache`` directories for a missing original dataset; it says
  which path is missing.

Version 0.1.8
-------------

*Released 2026-10-05.*

* **Changed: tied genes are untested in ``wilcoxon_test``.** A gene whose
  values are all tied across control and perturbation (e.g. zero in every
  cell, which only reaches the test with the low-expression filters off)
  used to be reported as ``score=0``, ``pvalue=1``, ``logfoldchanges=0``, as
  in Scanpy. The rank test is undefined there, so it is now ``NaN`` in every
  derived column, matching ``t_test``, ``nb_glm_test`` and every other
  untested gene -- with or without ``tie_correct`` and with or without
  ``batch_column`` (where a gene tied within every batch is untested). DE
  results written by 0.1.7 are therefore recomputed once.
* **Removed: ``min_pct_both``** from ``t_test``, ``wilcoxon_test`` and
  ``nb_glm_test``. It was deprecated in favour of ``min_pct_ctrl`` and
  ``min_pct_pert``, but the DE functions accepted it without a warning.
  Pass ``min_pct_ctrl`` and ``min_pct_pert`` instead.
* **Fixed: ``shrink_lfc(method="full")`` ignored ``memory_limit_gb``.** The
  parameter was documented to cap the parallel workers but was never read.
  The worker count is now capped so the workers fit in the budget (or in the
  memory available, when it is ``None``); ``method="stats"`` is unaffected.
* An argument left at ``None`` no longer counts when deciding whether an
  existing result or a checkpoint can be reused, so adding or removing an
  optional parameter in a release does not force every cached result to be
  recomputed or throw away an interrupted run. A ``resume=True`` call that
  cannot use the checkpoint it finds now warns and says why before starting
  over.
* **Fixed: aliases and** ``cx.tl.rank_genes_groups`` **did not share
  results.** ``groupby``/``reference`` and ``perturbation_column``/
  ``control_label`` now name the same call, and ``rank_genes_groups`` reuses
  (and is reused by) a direct DE call on the same file. ``wilcoxon_test``
  also checks for a reusable result before reading the input's labels.
* **Fixed: ``wilcoxon_test(scanpy_format=True)``** skipped
  ``uns["rank_genes_groups"]`` when the result was too large to load, while
  recording that it had been written. It is now written from the file, a
  block of groups at a time, at any size. The result's provenance is also
  written with it, so a run killed while the result is read back is reused
  rather than recomputed.
* ``nb_glm_test`` records whether it fitted with frozen control statistics
  in ``uns["frozen_control"]``. With ``freeze_control=None`` (chosen from the
  memory available), an existing result is reused whichever mode it used.
* ``shrink_lfc(method="full")`` also budgets the batches joblib queues for
  each worker, and sizes the workers once rather than per perturbation.

Version 0.1.7
-------------

*Released 2026-10-03.*

* **Fixed: stale results.** The DE functions, ``batch_process``, the
  pseudo-bulk functions, ``sort_by_perturbation`` and ``standardize_dataset``
  could return an existing output after its input or a result-shaping
  argument (e.g. ``perturbations``) had changed. Each output now records
  the input file, every result-shaping argument, the crispyx version and its
  layout in ``uns["crispyx"]``, and is reused only when these match; the
  notice says why one is recomputed. Execution-only arguments
  (``chunk_size``, ``memory_limit_gb``, ``n_jobs``, ...) do not invalidate a
  result.
* Outputs from 0.1.6 or earlier carry no such record and are recomputed once
  after upgrading.

Version 0.1.6
-------------

*Released 2026-09-26.*

This release makes crispyx outputs smaller without changing any computed
value: every number the DE functions stored before is stored now, bit for
bit, just not more than once. The on-disk layout of the DE results changes,
so code that reads the layers below directly needs updating; results loaded
through crispyx (``RankGenesGroupsResult``, ``cx.pl``, ``shrink_lfc``) are
unaffected.

* **New: ``cx.compress_h5ad(src, dst)``** losslessly re-encodes any
  ``.h5ad`` with HDF5's built-in gzip + shuffle filters, verifies it byte for
  byte, and only then puts it in place (``dst=src`` replaces the source).
  Chunks are compressed on every core, memory stays bounded, and the result
  opens in any HDF5 reader without plugins. Single-cell matrices shrink to
  ~15-30 % of their size and dense DE matrices to ~55-75 %. See
  :ref:`compress-h5ad`.
* **Compressed inputs stream several times faster.** When a backed matrix is
  stored with gzip (with or without shuffle) and streamed along its fast axis,
  crispyx now reads the compressed chunks directly and inflates them on a
  thread pool instead of on the calling thread: 8-10x faster than before on
  the files measured, with identical blocks. Uncompressed files take the same
  path as before.
* **``nb_glm_test`` output is ~40 % smaller** (about half with
  ``lfc_base="ln"``), with a matching drop in write time and peak memory:

  - ``layers['logfoldchanges']`` is gone -- it was always identical to
    ``X``. ``layers['logfoldchange_raw']`` is written only when ``X`` is
    shrunk (``lfc_shrinkage_type="apeglm"`` or after ``shrink_lfc``);
    otherwise the MLE fold change *is* ``X``.
  - With ``lfc_base="ln"``, ``logfoldchange_raw_ln`` / ``standard_error_ln``
    are no longer written, since the main layers are already on the ln
    scale.
  - A global dispersion (the default ``dispersion_scope="global"``) is one
    value per gene, now stored once as ``var['dispersion']`` and
    ``var['dispersion_trend']`` instead of three identical-row matrices
    (``dispersion_raw`` was a third copy). A per-comparison dispersion keeps
    its three layers.
  - ``converged`` is stored as ``bool`` and ``iterations`` as the narrowest
    integer type that holds its largest value (both were float32).
* **``pts_rest`` is a ``var`` column in every DE output.** It is the control
  arm's detection rate -- one value per gene -- and was repeated for every
  perturbation in ``t_test``, ``wilcoxon_test`` (all three paths) and
  ``nb_glm_test``. ``RankGenesGroupsResult.pts_rest`` still has one row per
  perturbation, and ``scanpy_format=True`` still writes scanpy's per-group
  array.
* **``shrink_lfc``** no longer duplicates ``X`` as ``layers['logfoldchanges']``.
  It writes the MLE fold change to ``logfoldchange_raw`` (and, with an ln
  base, the MLE standard error to ``standard_error_ln``) before replacing
  ``X`` and ``standard_error`` with their shrunk values.
* **``batch_process`` with ``channels``** no longer writes the first channel
  twice: it is ``X``, and later channels are ``layers[name]``.
* **``resume=True`` now resumes interrupted DE runs, in every method and
  path.** Partial results used to live in a temporary directory that an
  interrupted run took with it, so ``nb_glm_test`` returned an all-``NaN``
  row for every perturbation its checkpoint marked as done (``t_test`` the
  same with zeros), and ``wilcoxon_test`` refused to resume at all. The
  partial arrays now live beside the output in a hidden
  ``.<output name>.resume`` directory, removed on success, and the
  checkpoint records a fingerprint of the call (input file, perturbations and
  result-affecting parameters). A run resumes only from its own checkpoint --
  anything else is discarded and the run starts over -- and a resumed run's
  output is bit-identical to an uninterrupted one. Memory and chunking
  settings (``memory_limit_gb``, ``max_dense_fraction``, ``cell_chunk_size``,
  ``chunk_size``, ``irls_batch_size``) are not part of the fingerprint, so a
  run killed for memory resumes with a lower limit; a different chunk size
  sums cells in a different order, so the rows fitted after such a resume
  can differ in the last bits. Every ``wilcoxon_test`` path writes its
  file under a partial name and renames it into place, so a file at the
  output path is always complete: an interrupted run used to leave a
  half-filled output that the next call loaded as a finished result. Disk estimates for
  the DE functions are now reported under ``"output"`` instead of
  ``"tempdir"``.
* **``t_test`` reports ``NaN`` for a perturbation it could not test** (e.g.
  one named in ``perturbations`` with no cells), as ``nb_glm_test`` does. It
  used to report ``pvalue = 0`` for every gene of it. ``t_test`` also
  rejects an unknown ``corr_method`` before reading the data, not after a
  full pass over it.
* **``n_jobs`` follows joblib in ``t_test`` and ``nb_glm_test``**, capped at
  the CPUs the process may use (affinity mask and cgroup quota): ``None``
  and ``-1`` use them all, ``-2`` all but one, and ``0`` is an error.
* **``cx.tl.rank_genes_groups(method="t-test")`` returns ``t_test``'s own
  result**, like the other methods. It used to rebuild the result, storing
  the mean difference as ``logfoldchanges``, zeroing ``pts`` and
  ``pts_rest``, and rewriting the file with per-group arrays several times
  its size. ``t_test`` gains ``corr_method`` (``"benjamini-hochberg"`` or
  ``"bonferroni"``) for it to pass through.
* **Reloading an existing ``t_test`` result keeps its effect size.** The
  reloaded ``effect_size`` was the fold change.
* **Wilcoxon results store their ``uns`` metadata where anndata reads it.**
  It was written as HDF5 attributes, so ``adata.uns`` came back empty and
  ``cx.pl.materialize_rank_genes_groups`` lost the method, groupby and
  reference.
* **``t_test`` no longer writes result matrices it then throws away.** It
  wrote eight ``uns/rank_genes_groups/full`` matrices during the run that the
  final write truncated.
* **Streaming ``wilcoxon_test``** no longer builds an
  ``n_perturbations x n_genes`` placeholder matrix in memory before writing
  its output.
* **Temporary files no longer leak on failure.** The QC gene-filter cache in
  ``$TMPDIR`` (about the size of the kept cells' matrix) was removed only
  after gene filtering succeeded, and ``sort_by_perturbation`` left its
  ``.meta.h5ad`` file behind on error.

Version 0.1.5
-------------

This release reworks the GLM solver. Estimates change for lowly-expressed
genes -- toward, not away from, the reference implementations -- so results
from 0.1.4 on covariate-adjusted or low-count genes will not reproduce
exactly. ``nb_glm_test`` keeps its own ``min_mu`` default of 0.5, so the
DESeq2-compatible path is unchanged.

* **A filtered gene is now reported the same way everywhere: untested.**
  ``nb_glm_test`` already reported an excluded (gene, perturbation) pair as
  ``NaN`` throughout; ``t_test`` and ``wilcoxon_test`` did not. Depending on
  which of the three Wilcoxon paths ran, a gene dropped by
  ``min_cells_expressed`` came back with ``p = 1.0`` and a fold change of
  exactly 0.0 -- "tested, no change", asserted about a gene nobody tested --
  or with a ``NaN`` p-value beside that same 0.0, and ``t_test`` returned a
  ``NaN`` p-value beside a finite fold change and effect size. Worse, a gene
  excluded for one perturbation but tested for another picked up that other
  perturbation's default ``p = 1.0``, so a result row depended on which
  perturbations happened to be in the same run. All three Wilcoxon paths and
  ``t_test`` now write ``NaN`` to every column derived from the comparison --
  ``score``, ``pvalue``, ``pvalue_adj``, ``u_statistic``, ``logfoldchanges``,
  ``effect_size`` -- for every gene they did not test, and nothing is spelled
  as 0.0 or 1.0 to mean "untested". Because a ``NaN`` p-value does not enter
  the Benjamini-Hochberg denominator, adjusted p-values on the genes that
  *were* tested get slightly smaller; that is the correct denominator.
  ``nb_glm_test`` had one such number left of its own: with
  ``lfc_shrinkage_type="apeglm"``, an untested gene's standard error was
  reported as the literal 1.0 that the per-gene shrinkage falls back to. It is
  ``NaN`` there now as well.
* **``pts`` and ``pts_rest`` survive the filters.** The Wilcoxon paths zeroed
  the fractions of expressing cells for excluded genes, which is exactly the
  information needed to see that a gene absent from one arm was excluded at
  all. They are descriptions of the data, not of the comparison, and are now
  reported for every gene, as ``t_test`` and ``nb_glm_test`` already did.
* **``t_test`` no longer folds untested cells into the last perturbation.**
  With an explicit ``perturbations=`` subset, every cell belonging to a
  perturbation outside that subset was accumulated into the last tested
  group's sums, means, variances and cell count, because the unselected
  labels code to ``-1`` and ``-1`` indexes the last row. Testing one
  perturbation out of three therefore compared control against that
  perturbation *plus both untested ones*. Only ``t_test`` was affected;
  ``wilcoxon_test`` and ``nb_glm_test`` select cells by label.
* **Negative-binomial estimates are no longer biased on lowly-expressed
  genes.** ``min_mu`` was being applied not only as the floor on the fitted
  mean that DESeq2 defines, but also as a clamp on the IRLS weights, on the
  variance, and on several division guards. Clamping the weights inflates the
  leverage of every cell whose fitted mean falls below the floor: at
  ``mu = 0.1, alpha = 1`` the correct weight is 0.091 and the clamp made it
  0.5. The clamped fit did not merely differ from the right answer, it solved
  a different estimating equation: on genes below one count per cell it left a
  score of 50-100 where the maximum likelihood estimate has a score of zero,
  and roughly 40-100 units of excess deviance. The same fits now leave a score
  of ~1e-6. (The score equation is used here rather than agreement with
  another implementation because it needs no second implementation, and
  cross-solver agreement is a poor instrument on sparse count data.)
  ``min_mu`` now floors the fitted mean and nothing else, and its default on
  ``NBGLMBatchFitter`` and ``NBGLMFitter`` is 0. ``nb_glm_test`` keeps its own
  default of 0.5, so the DESeq2-compatible path is unchanged.
* **(gene, perturbation) pairs with no counts in one arm are no longer given
  an effect estimate.** A log-link GLM estimates the effect as a difference of
  log means, so a pair absent from one arm has no finite effect: the
  likelihood has no interior maximum and the coefficient runs to the boundary.
  What was reported there came from wherever the fitter stopped, not from the
  data -- on one such gene the effect was -18.9 with ``min_mu=0`` and -5.1 with
  ``min_mu=0.5``, and the Wald statistic moved from 0.08 to 32.6 on identical
  counts, that is from "no evidence" to "wildly significant" purely as an
  artefact of the mean floor. (The collapse at ``min_mu=0`` is the
  Hauck-Donner effect: as the coefficient diverges its standard error grows
  faster still, so the Wald test loses power on the strongest possible
  signal.) These pairs are now reported as untested -- ``NaN`` effect,
  statistic and p-value -- exactly as genes with no counts anywhere already
  were, and are excluded from the multiple-testing correction rather than
  entering it with artefactual p-values. They are *not* reported as an effect
  of zero, which would describe a completely silenced gene as unchanged; the
  observation remains visible in ``pts`` and ``pts_rest``. Shrinkage does not
  reach them either -- an excluded pair is dropped before any fit, so it stays
  ``NaN`` under ``lfc_shrinkage_type="apeglm"`` too. Controlled by the new
  ``nb_glm_test`` parameters ``min_cells_ctrl`` and ``min_cells_pert``, both
  defaulting to 1 -- symmetric, and the exact boundary between an effect that
  exists and one that does not. They are separate because the informative
  direction depends on the screen;
  ``crispyx.de.statistics._nonestimable_glm_mask`` documents which asymmetry
  suits CRISPRi and which suits CRISPRa. Set either to 0 to disable that side.
* **Two standard-error bugs from the same cause.** ``NBGLMFitter`` floored
  standard errors at ``sqrt(min_mu)``, forcing every reported standard error
  to at least 0.707 at the old default, and floored the Cook's-distance
  leverage denominator at ``min_mu``.
* **Wide designs are two orders of magnitude faster.** The per-gene Hessian
  was formed with a three-operand ``numpy.einsum``, which stops routing
  through BLAS once its intermediate exceeds an internal budget and falls back
  to a nested loop. Formed with a chunked ``gemm`` instead, ``fit_batch`` on
  1,000 cells and 500 genes went from 16.05 s to 0.15 s at design width 41 and
  from 35.38 s to 0.23 s at width 61; below width 21 there is no material
  difference. Results agree to 7e-12.
* **New:** ``StructuredGLMBatchFitter``, ``fit_glm_onehot`` and
  ``detect_onehot_block`` for designs of the form ``[covariates | one-hot
  groups]`` -- a perturbation screen, or any design with a many-level
  categorical covariate. The disjoint group supports make the per-gene Hessian
  arrowhead-structured, so each Newton step goes through the Schur complement
  of the diagonal block: exact (verified against a dense per-gene solve to
  1.4e-15) and much cheaper. Measured against the dense fitter at 1,200 cells
  and 800 genes: 14.2x at 31 covariates and 200 groups, 6.2x at 12 and 100,
  3.3x at 2 and 50, 2.5x at 12 and 20. It also converges where the dense path
  does not -- 744 of 800 genes against 31 of 800 on the widest design --
  because a group carrying no counts has an unbounded coefficient that the
  group ridge and clip make finite and defined.
* **New:** ``family="poisson"`` on ``NBGLMBatchFitter``, and
  ``fixed_dispersion`` on ``fit_batch``. A Poisson fit is now a genuine
  Poisson fit rather than a negative-binomial fit with a small estimated
  dispersion.
* **``nb_glm_test`` with a many-level categorical covariate takes the
  structured path.** A ``batch``, ``donor`` or ``lane`` covariate is one-hot
  encoded into the design, so this is the common case rather than an exotic
  one. Routing is on the measured advantage -- the group columns must
  outnumber the remaining covariates -- and the intercept and the
  perturbation column are held out of the group block so that the coefficient
  under test is never subject to the group clip. Log-fold-changes agree with
  the dense path to 1e-3.
* **The IRLS loop itself is sturdier.** Newton steps that increase a gene's
  deviance are shortened rather than accepted (see below); converged genes are
  frozen and dropped from later iterations; the dispersion is estimated around
  the IRLS rather than re-estimated inside every iteration, and the model is
  refitted with it so the returned coefficients and dispersion describe the
  same model; and the normal equations are solved in a unit-root-mean-square
  column basis. Convergence now requires both the relative deviance change and
  the largest coefficient change to fall below ``tol``.
* **Step shortening does what it says, and the convergence flag means what it
  says.** Each retry interpolates between the current iterate and the full
  Newton point, halving the distance, and a shortened step is taken only if it
  improves on the deviance the iteration started from. Interpolating towards
  the previously shortened point instead compounds the shortening -- the third
  retry lands at ``2^-6`` of the step rather than ``2^-3`` -- so a gene needing
  repeated damping stops moving and is then reported as converged *because*
  nothing moved, at a point that is not a stationary point of the deviance;
  ``de.py`` gates on that flag. A gene for which no step in the range improves
  the deviance is now left where it was and reported as not converged, rather
  than being moved uphill. The exception is a gene resting on the ``min_mu``
  floor: the floored cells' means no longer move with the coefficients, so
  they carry no gradient while the normal equations still count them, and the
  line search finding nothing to take describes the floor rather than the fit.
  Such a gene is still reported. A gene that reaches the ``eta`` divergence
  clips is not exempted, because there "not converged" is the useful answer.
* **The Numba path for the intercept-plus-perturbation design fits at the
  dispersion it reports.** The kernel holds the dispersion fixed, and it was
  being given a placeholder of 0.1 while the dispersion reported beside the
  result came from a separate estimate made afterwards. On that design the
  coefficients are the two group means whatever the dispersion is, but the
  standard errors are not: measured on an overdispersed fixture the reported
  standard errors were up to 3.9x too small, so every Wald statistic built on
  them was up to 3.9x too large. The kernel is now run twice, as the
  NumPy path already was -- once at the dispersion the warm-start means imply,
  then at the dispersion the fitted means imply -- and its standard errors now
  match a fit at the reported dispersion to 5e-15.
* **The negative-binomial deviance no longer loses its value to
  cancellation.** It was formed as the difference of ``(y + r) log(y + r)``
  and ``(y + r) log(mu + r)``, each of order ``r n log r``. At the ``alpha``
  clip floor ``r`` is 1e8, so for a near-Poisson gene the answer was the small
  difference of two very large sums: the absolute error was 0.1 at 3,000 cells
  and 182 at 100,000, against a deviance of ~1e5. That is far above the
  ``1e-6`` relative tolerance the convergence test uses, so such a gene could
  never converge and its damping was triggered by noise. Evaluated as
  ``(y + r) log1p((mu - y) / (y + r))`` the same quantities are accurate to
  7e-7 at 100,000 cells.
* **``ridge_penalty`` means the same thing whatever the design's column
  scales.** The normal equations are solved in a preconditioned basis, where a
  ridge of ``r`` penalises the caller's coefficient ``j`` by
  ``r * scale_j**2``. The penalty is now divided by the column scale, so a
  caller who sets ``ridge_penalty`` deliberately gets the penalty they asked
  for. No effect at the 1e-6 default.
* **``StructuredGLMBatchFitter.fit_batch`` fits genes in batches**, with a
  ``gene_batch_size`` argument that matches ``NBGLMBatchFitter``'s and
  defaults to sizing the ``(n_samples, batch)`` work arrays for ~100 MB. A
  Newton step holds a dozen of them, which at 3,000 cells and 8,563 genes was
  around 2 GB. Batching changes nothing numerically beyond the summation order
  BLAS chooses. The starting point also no longer depends on the design having
  an exact column of ones: the constant column carries the starting predictor
  and ``eta`` is derived from the coefficients, so a design with no such
  column starts from a point its coefficients describe.
* **Less discarded work in the structured solver.** The negative-binomial path
  ran a full Poisson fit and an intermediate NB fit only for their fitted
  means, and computed -- then threw away -- the per-gene standard errors of
  both; neither now forms them. ``schur_solve`` re-formed the two
  ``(n_genes, n_features, n_groups)`` arrays that ``schur_complement`` had
  just built, and the IRLS loops copied the counts of the active gene set
  twice per iteration, including on the first iteration where the active set
  is every gene.
* **Where the ``min_mu`` floor binds, IRLS is run as the fixed-point iteration
  it is.** A cell held at the fitted-mean floor has ``d mu / d beta = 0``: it
  contributes nothing to the gradient of the deviance while still contributing
  its full weight to ``X'WX``, so the Newton step solves one model while the
  deviance measures another and can point uphill at a good fit. The line
  search above is the wrong instrument for those genes, and no step length
  repairs the direction. They now take the full Newton step and are judged by
  DESeq2's own criterion, ``|dev - dev_old| / (|dev| + 0.1) < tol``, paired
  with the usual coefficient-change test -- which is what DESeq2, and
  crispyx's own Numba kernel, have always done. A gene with floored cells that
  is descending normally keeps the strict test; the floor only decides what a
  *failed* step means. Measured against PyDESeq2, coefficients on
  floor-binding genes go from 2.8e-02 away to under 1e-06, every gene
  converges where one to four used to fall short, the 200-iteration cap stops
  being reached, and ``min_mu=0.5`` is no longer slower than ``min_mu=0``.
  On a covariate-adjusted run of a real screen (Adamson, 9,496 genes) this
  returns 103 genes per perturbation that were being reported as ``NaN``, at
  3.4 s against 5.7 s. They are not marginal genes -- their median ``pts``
  in the control arm is 0.69 against 0.30 for the genes already reported, and
  44 of them reach ``padj < 0.05``, taking that comparison's hit list from
  2,094 to 2,150. A gene that did not converge was previously given no result
  at all -- ``NaN`` effect, statistic, p-value, log-fold-change and standard
  error -- and was left out of the multiple-testing correction, so this is a
  change to what is tested, not only to what is estimated. Genes reported
  before are unchanged to within 2e-05 in log-fold-change, and their adjusted
  p-values move by a median of -0.3% from the larger correction.
* **``min_mu`` no longer reaches the reported standard errors.** The floor
  steadies the iteration; it is not part of the model whose uncertainty is
  reported, and DESeq2 keeps it out -- ``irls_solver`` returns an
  unthresholded ``mu`` and ``wald_test`` rebuilds the weights from it.
  crispyx built them from the floored mean, which overstates how much a
  floored cell knows: against PyDESeq2's ``wald_test`` on identical
  coefficients the standard errors on floor-binding genes were a median of
  24% and at worst 35% too small, and the Wald statistics correspondingly too
  large. Rebuilt from the unfloored mean they agree to 0.00%. The weights
  inside the iteration and the leverage behind Cook's distance keep the floor,
  as DESeq2 does. This affects ``nb_glm_test`` with covariates, the structured
  solver and the fitter API; a two-group comparison without covariates already
  recomputed its standard errors without the floor and is unchanged.

  End to end through ``nb_glm_test`` the effect is much smaller than those
  figures suggest, because the dispersion is re-estimated after the fit and
  absorbs most of the change: on the Adamson run above, p-values for genes
  reported both before and after moved by a median factor of 1.0000 (10th to
  90th percentile 0.97 to 1.02), 7 genes lost significance and 19 gained it.
  The larger figures are what you see with the dispersion held fixed, which is
  the right way to size the defect but not the change a user sees.

* **``pts`` and ``pts_rest`` are reported for every gene**, not only for the
  genes an effect was estimated for. They are descriptions of the data rather
  than inferences from a fit, and they are what makes a pair whose effect is
  not estimable -- a complete knockdown, expressed in 95% of control cells and
  none of the perturbed ones -- visible in the output, which the filtering
  documentation already said they were.

Version 0.1.4
-------------

*Released 2026-09-14.*

* **``batch_process`` no longer reads the whole weight layer into memory to
  finish a run.** The last step of a run reduced an ``(n_groups, n_genes)``
  layer -- 5 GB on a screen with ~18k perturbations and ~35k genes -- to one
  boolean per group, by materialising it in a single allocation, at the point
  in a long run where memory is least available. The reduction now streams
  the layer in gene-chunk slices (following the HDF5 chunking the
  output is already created with), so the peak is one chunk rather than the
  whole layer. The reported groups are unchanged.
* **``batch_process`` resumes on the gene-chunk width its output was written
  with**, when ``chunk_size`` was auto-selected. That width is derived from
  the memory budget, so resuming the same run under a different ``--mem``
  used to pick different chunk boundaries, fail the metadata match, and
  overwrite the partial output the call was asked to continue. An
  *explicitly* passed ``chunk_size`` that differs from the stored one still
  restarts with a warning, as before -- only the auto-selected case follows
  the file.
* **The per-``(group, batch)`` combine loop is roughly 2.5x faster.** A
  scalar ``BatchStatistic.weight`` -- what every reducer in the docs, the
  tests and practice returns -- was broadcast to one value per gene, then
  validated and boolean-masked per pair per channel: hundreds of thousands of
  redundant array allocations per gene chunk. Scalar weights now stay scalar
  through validation and accumulation, which is bit-identical to the masked
  path for a positive weight. Two further per-run scans were removed: the
  cell-to-group mapping is built from the distinct labels rather than with a
  dict lookup per cell, and the "perturbation contains no cells" check uses a
  set instead of scanning a list once per group (quadratic in the group
  count). On a synthetic 18,000-group profile the ``batch_process`` call goes
  15.5 s -> 7.0 s (600 genes) and 12.3 s -> 4.6 s (1800 genes); results are
  unchanged.
* A resumed ``batch_process`` progress bar starts at the chunk it resumes
  from, instead of printing a ``0/total`` line and then jumping. In a log
  file the old form read as a run that had restarted from nothing and then
  skipped ahead.
* **Memory budgets respect a cgroup ceiling.** Every auto-sizing path --
  gene and cell chunk sizes, the CSR<->CSC conversion buffers, the DE and QC
  budgets -- sized itself from ``psutil.virtual_memory().available``, which
  reports the *host's* memory. Under Slurm, Docker or Kubernetes a job
  allocated 200 GB on a shared node sees a machine with far more than that
  free, so an auto-sized run could budget past its allocation and be
  OOM-killed with every crispyx budget still apparently satisfied. All of
  these now read through one accessor that resolves the process's own cgroup
  from ``/proc/self/cgroup`` -- a Slurm job's ceiling sits several levels
  below the hierarchy root, which publishes none at all, so reading the root
  would have found a container's limit and never a job's -- and caps the
  reading by the tightest cgroup v2 (``memory.max``) or v1
  (``memory.limit_in_bytes``) ceiling on that path, less the memory the
  cgroup already holds (reclaimable page cache excluded, so streaming a large
  h5ad does not shrink the next chunk). An explicit ``memory_limit_gb``
  larger than what remains is capped the same way, so passing
  ``memory_limit_gb=400`` to a 200 GB job no longer sizes buffers for
  400 GB. Nothing changes off a cgroup.
* **A resumable run is warned when it is about to convert.** The temporary
  fast-axis copy lives for one call, so a computation that needs several
  restarts -- which is what ``resume=True`` is for -- rebuilds the whole copy
  on every one of them, before any new work starts. A job under a walltime
  shorter than its computation is guaranteed to hit this. ``batch_process``
  now emits one ``UserWarning`` when a resumable call converts, pointing at
  ``cx.pp.convert_to_csc``; ``docs/faq.rst`` gains a section on converting
  once for resumable or multi-step work. ``wilcoxon_test`` does not warn,
  because it refuses to resume from a checkpoint at all. The copy's per-call
  lifetime is deliberately unchanged.
* **Resume checkpoints shrink by ~75x.** ``batch_process`` stored its
  ``batches_used`` grid as a JSON coordinate list: at 17,978 groups x 4
  batches that is 913 KB of pretty-printed JSON, rewritten after every gene
  chunk (the interval is 1 below 100 chunks). Packed as a bitmap it is
  12 KB. **A checkpoint written by an earlier version keeps its gene-chunk
  progress but loses its batch record.** A run resumed across the upgrade
  still restarts on the first unfinished gene chunk, so nothing completed is
  recomputed -- but ``obs['n_batches_used']`` then counts only the batches
  seen after the resume, and a ``UserWarning`` says so. It cannot be
  reconstructed afterwards, because the weight layer is summed across
  batches. Finish an in-flight resumable run on the version
  that started it, or pass ``force=True`` for an exact recount.

Version 0.1.3
-------------

*Released 2026-09-10.*

* **Gene-streaming functions no longer re-read a CSR source once per gene
  chunk.** ``wilcoxon_test`` (all three paths: standard, group-batch
  streaming, batch-stratified) and ``batch_process`` stream ``X`` by gene
  (column) chunks. On a CSR-stored file -- what every crispyx writer
  produces -- anndata serves a column slice by reading the *whole*
  ``data``/``indices`` arrays into memory and filtering, so each of the
  ``n_gene_chunks`` chunks paid a full read of the file (tens of minutes
  per chunk on a network filesystem for a multi-million-cell screen, and
  the matrix's full size in transient RAM). Both functions now take
  ``format_mismatch_policy`` -- new on ``wilcoxon_test`` -- and all three
  functions that take it (with ``normalize_total_log1p``) default to a new
  value, ``"auto"``: the source is converted once to a temporary fast-axis
  copy *beside the output file* (not ``$TMPDIR``), and removed before
  returning, **when that is measurably cheaper than streaming off the fast
  axis**. Converting costs one full read plus one full write while streaming
  costs one full read per chunk, so which wins is a property of the
  filesystem rather than of the data: ``"auto"`` times a bounded 64 MB prefix
  read of the source, projects ``(n_gene_chunks - 1) ×`` the implied
  full-read time, and converts only when that exceeds 60 s and there are at
  least 4 chunks (fewer cannot repay the extra write however slow the
  filesystem is). On a 500 MB file on local disk, where a full re-read costs
  ~0.1 s, this streams as-is and saves the ~5 s an unconditional conversion
  spent; on the multi-million-cell network-filesystem case it still converts.
  ``"convert"`` keeps its meaning of *always* convert, and the chosen branch
  and the numbers behind it are printed at ``verbose>=1``. ``"warn"`` now
  emits a ``UserWarning`` that quantifies the cost (matrix size × chunk
  count) instead of only a logger line; ``"off"`` is unchanged. The three
  hand-rolled copies of this logic
  (``normalize_total_log1p``, ``batch_process``, and none for
  ``wilcoxon_test``) are replaced by one ``crispyx.io.convert.stream_on_fast_axis``
  helper. ``estimate_disk_usage`` reports the temporary copy under a new
  ``"scratch"`` location and assesses it (and ``"output"``) where the file
  will actually be written -- it resolves ``output_path`` / ``output_dir`` /
  ``data_name`` exactly as the target function does, and under ``"auto"`` it
  runs the same convert-or-stream decision (including its 64 MB probe read,
  the one case where the query touches ``X`` at all), so the ``"scratch"``
  entry appears when the real call would make a copy. Because that decision
  is a measurement, the measurement is cached per file for the life of the
  process: the query and the run it describes see one number rather than two,
  and the probe is paid once. Pass ``chunk_size`` / ``memory_limit_gb`` to
  the query if you will pass them to the call -- they set the chunk count,
  which is what the decision turns on. When the free space
  beside the output cannot hold the temporary copy, ``"convert"`` falls back
  to ``"warn"`` behaviour (one warning naming the shortfall, then streaming
  from the source) instead of failing with ``ENOSPC`` partway through the
  conversion. ``format_mismatch_policy`` is validated up front by every
  entry point (``wilcoxon_test`` previously checked it only after the
  cached-result return; the disk-usage resolvers silently ignored a typo),
  and the ``"off"`` policy no longer mutes the process-wide slow-axis
  logger warning for unrelated later calls -- callers that resolved the
  format decision pass ``iter_matrix_chunks(..., warn_slow_axis=False)``
  instead. ``normalize_total_log1p(format_mismatch_policy="convert")`` on a
  CSC source now copies ``uns`` / ``layers`` / ``obsm`` / ``varm`` / ``obsp``
  / ``varp`` from the source file rather than from the X-only temporary
  copy, where they were silently dropped. A run killed outright cannot delete
  its temporary copy -- ``SIGKILL`` skips the ``finally`` that would, and
  ``atexit`` would not fire either -- so every call that sees a mismatched
  source first sweeps the abandoned copies in its scratch directory (not only
  the calls that convert: under ``"auto"`` a directory may be swept by runs
  that never convert again). Otherwise an out-of-memory-killed job left a
  hidden file the size of its matrix next to the output, forever. A copy is
  abandoned only once it has gone a day untouched -- a conversion in progress
  rewrites its copy continuously -- and, for copies this machine wrote, once
  its owning process is gone. Both the PID and a tag for the host are part of
  the ``.cx_<function>_<pid>-<host>_*`` name: the scratch directory is the
  output directory, which a cluster job array shares across nodes, and a PID
  read on the wrong node says nothing about whether that copy is live.
* **``batch_process`` no longer returns a killed run's output as a cached
  result.** The output file is created -- with complete ``uns`` metadata and
  a NaN fill -- before the first gene chunk is processed, and a run that died
  before its first checkpoint left exactly that file behind. The next
  identical call matched its metadata and returned it: an all-NaN result, in
  milliseconds, with no indication anything was wrong (the behaviour is
  present in 0.1.2 as well). A completion marker is now written after the
  last gene chunk and required by the cache check, so an unfinished output is
  recomputed (or resumed, with ``resume=True``) instead. Outputs written by
  earlier versions carry no marker and are recomputed once. A recompute fills
  the output file in place -- that is what lets a killed run resume -- so it
  replaces the existing file before it has a result to put there; if that
  rerun is killed too, neither result survives. It now says so in a warning
  naming the file, which also covers the more familiar case of rerunning with
  changed parameters. ``force=True`` is the user asking for the rerun and
  stays silent.
* **Sizes are reported in a unit that suits them.** Every user-facing disk
  and slow-axis message went through a fixed ``GB`` format, so the
  quantified slow-axis warning read ``0.0 GB of data+indices, ~0 GB in
  total`` for anything under a gigabyte -- exactly the messages meant to
  explain a cost. One ``crispyx._core.messages.format_bytes`` now scales the unit
  (``49.3 MB``, ``40.0 GB``) across ``DiskEstimate``, the disk-space
  warnings, the ``verbose`` disk line, and the slow-axis messages.
* **``convert_to_csc`` / ``convert_to_csr`` are memory-bounded and
  dtype-preserving.** Previously the whole converted matrix
  (``total_nnz × 8`` bytes) was buffered in RAM before a single write, which
  made the automatic conversion above unsafe for files near the node's
  memory. Both converters gain ``memory_limit_gb``: the output buffers use
  at most half of it, and a matrix that does not fit is converted in
  contiguous column (CSC) or row (CSR) *bands*, each costing one extra
  streaming pass over the source -- ``K`` bands for a matrix ``K`` times the
  budget instead of an OOM. A dense-to-CSR conversion now writes chunk by
  chunk with no whole-matrix buffer at all. The converters also stop
  silently casting values to ``float32``: the output keeps the source's
  value dtype, so a format change never changes results (the old cast made
  a converted float64 matrix disagree with its source at the 1e-7 level).
  Because the output is now pre-sized and filled band by band, it is
  written to a ``.<name>.partial`` file beside ``output_path`` and renamed
  into place only on completion; an interrupted conversion (Ctrl-C, OOM,
  ``ENOSPC``) leaves no output file instead of a structurally valid one
  with zero-filled bands. ``cx.pp.convert_to_csc`` / ``cx.pp.convert_to_csr``
  accept and forward ``memory_limit_gb`` like the top-level functions.
* **``batch_process`` inner loop is ``O(n_pairs)`` per gene chunk instead of
  ``O(n_cells)``.** Cells are sorted by ``(group, batch)`` once; each gene
  chunk is then row-permuted once and the reducer's ``update`` is called
  once per contiguous ``(group, batch)`` segment (per densified slab),
  replacing a mask scan plus a scipy fancy-index per pair per 4096-cell
  chunk -- which, with tens of thousands of groups, amounted to one call per
  cell. Combined statistics are written as one ``(n_groups, width)`` block
  per layer per gene chunk into output datasets whose HDF5 chunks are
  aligned to the gene chunks, instead of ``n_groups × n_layers`` strided
  7 KB row writes per chunk. Results are unchanged (the ``BatchReducer``
  contract is untouched; existing reducers need no change); a synthetic
  4000-group × 6-batch × 120k-cell run went from 25 s to 5.5 s of pure
  compute. One consequence is worth knowing about: a reducer now receives
  the cells of a ``(group, batch)`` pair in fewer, larger blocks, and a
  reducer that accumulates in the block's own dtype is *less* accurate on a
  ``float32`` file for it (summing thousands of float32 rows at once rather
  than hundreds -- ~3e-6 instead of ~4e-7 against a float64 reference on a
  17k-cell file). Block sizes were never part of the contract; the
  ``BatchReducer`` docstring now says so explicitly and shows the
  ``np.asarray(block, dtype=np.float64)`` that makes a reducer independent of
  them (and accurate to 1e-14). Peak memory stays bounded: rows are gathered
  per densified slab
  (never a second full copy of the gene-chunk block), the combined values
  are divided in place, and the automatic ``chunk_size`` is additionally
  capped so the ``(n_groups, chunk_size)`` accumulators fit the per-chunk
  budget. The weight layer the resume fallback scan keys off is written
  last for each gene chunk, so a chunk the scan reports complete has all
  of its datasets written.
* **``wilcoxon_test`` drops ``n_jobs``.** It was accepted but never read on
  any Wilcoxon path (parallelism comes from the numba ``prange`` rank
  kernels, which already use every CPU the process is allowed to run on).
  Also removed from ``rank_genes_groups(method="wilcoxon")``'s accepted
  keywords. The one-time per-group row lookup in all three Wilcoxon paths
  is now a single factorize/argsort instead of ``n_groups`` full scans of
  the label array (minutes at 18k groups × 2M cells).
* **``normalize_total_log1p(format_mismatch_policy="convert")`` names its
  output correctly.** The default output name was derived from the
  temporary CSR copy's random filename instead of the source's.
* ``cx.tl.batch_process`` now forwards ``resume``, ``checkpoint_interval``
  and ``format_mismatch_policy`` (previously only reachable via
  ``cx.batch_process``).

Version 0.1.2
-------------

*Released 2026-08-25.*

* **New: ``cx.pp.highly_variable_genes``** – streaming, disk-backed highly
  variable gene (HVG) selection, the producer half of the
  ``var["highly_variable"]`` contract ``cx.pp.pca`` already consumed. Two
  flavors, both dispatching on storage format the same way the QC functions
  do (row-chunked for CSR/dense, column-chunked for CSC), in ``O(n_genes)``
  memory:

  * ``"seurat_v3"`` (default; Stuart et al. 2019) -- ranks genes by
    standardized variance fit via a degree-2 LOESS smoother (the new
    ``scikit-misc`` runtime dependency). Expects raw counts; requires
    ``n_top_genes``. Two data passes are inherent to the method (the clip
    threshold used in pass 2 depends on every gene's pass-1 moments).
    Selection uses an exact rank (matching scanpy's own tie-breaking), so
    ``n_top_genes`` is always honored exactly even when several genes tie
    at the cutoff -- a real occurrence on production data, where multiple
    low-count genes can share an identical normalized variance.
  * ``"mean_dispersion"`` (Satija et al. 2015) -- bins genes by mean
    expression and z-normalizes dispersion within each bin. Expects
    log1p-normalized data; needs no extra dependency. Single data pass.

  Defaults to computing gene statistics from **control cells only**
  (``cell_mask="control"``, resolved from ``perturbation_column``/
  ``control_label``) rather than all cells -- a CRISPR/Perturb-seq-specific
  choice, since over all cells, on-target perturbation effects can dominate
  the variable-gene list and structure downstream PCA around *which
  perturbation a cell received* rather than baseline cell-state
  heterogeneity. Pass ``cell_mask=None`` for the scanpy/Seurat all-cells
  default, or an explicit boolean array for a custom subset; the mask is
  resolved from ``obs`` alone and threaded into the streaming pass at no
  extra cost. Writes ``var["highly_variable"]``, ``var["means"]``,
  ``var["variances"]``, and ``var["variances_norm"]``. Verified against
  scanpy on real datasets (including outlier/edge-case genes) with an exact
  match of both the selected gene set and the normalized-variance values.

Version 0.1.1
-------------

*Released 2026-08-17.*

* **``cx.tl.batch_process`` now streams gene-major in a single pass** via
  the same ``iter_matrix_chunks(axis=1, ...)`` access pattern
  ``wilcoxon_test`` already uses, instead of re-reading the full cell axis
  once per gene chunk. This is a strict speed improvement with no memory
  regression, and native/cheap for a CSC-stored source. A new
  ``format_mismatch_policy`` parameter (``"warn"`` / ``"convert"`` /
  ``"off"``, matching ``normalize_total_log1p``) controls what happens when
  the source is CSR instead.
* **``cx.tl.batch_process`` gains ``resume``/``checkpoint_interval``**,
  extending the same atomic-checkpoint, corruption-safe-read infrastructure
  ``t_test``/``wilcoxon_test``/``nb_glm_test`` already use to the generic
  streaming-statistics API. The unit of resumable progress is a gene chunk;
  results are written directly into the (pre-sized) output file as each
  chunk finishes, and a missing/corrupted checkpoint falls back to scanning
  that output file for the last completed chunk.
* **``BatchReducer`` supports multiple named channels from one pass.**
  Setting ``channels=(...)`` lets ``finalize``/``compare`` return a dict of
  related statistics computed from the same streaming state -- for example
  a mean difference and its standard error, so a caller can form
  ``t = mean_diff / se`` without a second pass over the data. Each channel
  is combined across batches independently and written to its own
  ``layers[name]``; the first channel is also copied into ``X``. Existing
  reducers returning a single ``BatchStatistic``/array are unaffected.

Version 0.1.0
-------------

*Released 2026-08-13.*

* **New: ``cx.pp.subsample``** – streaming, stratified/cluster subsampling.
  The mask is computed entirely from ``.obs`` metadata (no matrix pass
  needed to decide which cells survive), then streamed out via the same
  writer every other filtering function uses. ``groupby`` stratifies (one
  column, several columns, or ``None`` for a single global stratum);
  ``unit="cell"`` (default) draws individual cells, while passing an
  ``obs`` column name instead (e.g. ``unit="batch"``) switches to cluster
  sampling, where a chosen unit's cells are kept in full and an unchosen
  unit's are dropped in full. ``n`` (exact count) or ``frac`` (proportion)
  is drawn independently per stratum, matching
  ``pandas.DataFrameGroupBy.sample(n=, frac=)`` semantics.
  ``drop_insufficient`` controls what happens to a stratum smaller than the
  requested count (drop it entirely by default, or keep it in full), and
  every affected stratum is reported via a warning regardless of
  ``verbose``. Sampling is deterministic for a fixed ``random_state`` and
  independent of ``chunk_size``.
* **New: ``cx.pp.downsample_counts``** – streaming, dependency-free
  equivalent of ``scanpy.pp.downsample_counts(..., replace=False)``: thins
  every cell's total count down to a target via exact sampling without
  replacement (a cell already at or below the target is left unchanged).
  Complements ``subsample`` on the orthogonal axis — ``subsample`` decides
  *which cells* survive, ``downsample_counts`` decides *how many counts*
  survive within a surviving cell. A single streaming pass with a
  resizable HDF5 output avoids a separate counting pass over the source.
* **Fix: filtered/subsampled/normalized outputs now keep every AnnData slot.**
  ``write_filtered_subset`` — the shared streaming writer behind
  ``cx.pp.filter_cells``, ``cx.pp.filter_genes``, ``cx.pp.filter_perturbations``,
  ``cx.pp.qc_summary``, and the new ``cx.pp.subsample`` — previously wrote
  only ``X``, ``obs``, and ``var``, silently dropping ``layers``, ``obsm``,
  ``varm``, ``obsp``, ``varp``, and ``uns`` from every filtered output. It now
  streams ``layers`` the same way as ``X`` and carries
  ``obsm``/``varm``/``obsp``/``varp``/``uns`` through (subset on whichever axis
  applies); a source ``.raw`` is not copied, and a warning says so instead of
  the data silently disappearing. ``cx.pp.downsample_counts`` and
  ``cx.pp.normalize_total_log1p`` carry the same slots through unchanged, with
  the same ``.raw`` warning — including for an all-empty ``X``, which
  previously skipped the slot copy-through entirely.
* **Fix: ``cx.pp.downsample_counts`` per-cell thinning seed collisions.**
  The per-row RNG seed was truncated to 32 bits, which collides often enough
  at the "hundreds of thousands to millions of cells" scale this function
  targets that distinct cells could draw bit-identical thinning outcomes.
  Seeds now use the full 64-bit range, and the thinning kernel itself now
  draws via ``numpy.random.Generator.multivariate_hypergeometric`` in one
  call per row instead of a hand-rolled cumsum/choice/searchsorted/bincount
  sequence.
* **Fix: ``cx.pp.downsample_counts`` on dense-stored input.** A dense-stored
  ``X`` was previously always cast to ``float32`` regardless of its actual
  on-disk dtype (e.g. ``int32``); it's now read and preserved like the sparse
  path already did. ``X`` must hold non-negative integer counts — non-count
  (e.g. already-normalized) input now raises instead of being silently
  truncated and mostly no-op'd.
* **``write_filtered_subset`` is now exported at the top level**
  (``crispyx.write_filtered_subset``), reflecting that it is already relied
  on directly by real pipelines, not just an internal implementation
  detail of the filtering functions above.
* **Removed: ``compute_average_log_expression`` and
  ``compute_pseudobulk_expression``** (and the ``cx.pb.average_log_expression`` /
  ``cx.pb.pseudobulk`` namespace methods), deprecated in 0.0.9 with an explicit
  promise to remove them in 0.1.0. Use ``compute_normalized_effects`` /
  ``cx.pb.normalized_effects`` with ``method="mean_log1p"`` or
  ``method="log_mean"`` respectively instead.

Version 0.0.10
--------------

*Released 2026-08-08.*

* **Disk-space awareness** – crispyx now estimates the disk space a
  streaming call is about to need and warns -- without blocking the call --
  when free space on the relevant filesystem looks tight or the write is
  unusually large. This covers the disk-backed intermediate accumulators
  behind ``cx.pb.normalized_effects`` (batch-corrected path),
  ``cx.pb.aggregate``, ``cx.pb.effects``, ``cx.tl.t_test``,
  ``cx.tl.wilcoxon_test``, ``cx.tl.nb_glm_test``, ``cx.tl.batch_process``, and
  quality-control filtering, plus the ~2x transient disk requirement of
  whole-file CSR/CSC conversion (:func:`crispyx.pp.convert_to_csc`,
  :func:`crispyx.pp.convert_to_csr`, and
  ``normalize_total_log1p(..., format_mismatch_policy="convert")``). The
  check is automatic and has no configurable budget analogous to
  ``memory_limit_gb``: it always reads real free space via
  ``shutil.disk_usage`` and exists purely as a feasibility heads-up, not a
  resource allocator.
* **New: ``crispyx.estimate_disk_usage``** – an on-demand, standalone query
  to check disk usage *before* committing to a run:
  ``cx.estimate_disk_usage(func, data, **kwargs)`` accepts a function name
  (e.g. ``"compute_normalized_effects"``, ``"t_test"``,
  ``"convert_to_csc"``) or the function object itself, plus the same
  arguments the real call would take, and returns the estimated bytes
  required versus free space at each filesystem location involved (e.g.
  ``$TMPDIR`` for intermediate accumulators, the output directory for the
  final result). It reads only cheap ``obs``/``uns`` metadata in backed
  mode and never touches the expression matrix. Also available as
  ``cx.tl.estimate_disk_usage`` for Scanpy-style namespace discovery (the
  same pattern already used for ``compute_overlap``). See :ref:`disk-space`
  in the usage guide.
* **Cross-platform robustness** – disk-space checks now degrade gracefully
  instead of raising when free space cannot be determined at all (an
  unreachable network mount, a permission error on a Windows junction, a
  drive ejected mid-check): the affected ``DiskEstimate`` reports
  ``free_bytes=None`` and ``sufficient=True`` (fail open) rather than
  crashing the caller's real computation. The "large write" heads-up still
  fires in this case since it doesn't depend on free space.
* Documentation now notes that the memory/speed figures throughout the
  README, docs, and tutorial assume adequate free scratch disk for
  streaming intermediates and output files.
* **``verbose`` now defaults to ``True``** across the package (was ``False``
  on most differential-expression and pseudo-bulk functions). A first-time
  call already reports what it did -- what file is being read, what was
  inferred, what was written -- without passing ``verbose=`` explicitly.
  Pass ``verbose=False`` (or ``0``) for the previous silent behaviour. This
  is a behavioural default change, not a signature change: no parameter was
  removed or renamed.
* **Filtering feedback** – :func:`crispyx.pp.filter_cells`,
  :func:`crispyx.pp.filter_genes`, :func:`crispyx.pp.filter_perturbations`,
  and :func:`crispyx.pp.qc_summary` now report kept/total counts and warn
  when a filter removes more than half the data (cells, genes, or
  perturbations), a common sign of a misconfigured threshold.
* **Progress bars** extended beyond differential expression to CSC/CSR
  conversion, ``cx.pb.aggregate``, ``cx.tl.batch_process``, and the QC
  streaming passes. They use ``tqdm`` when available and degrade to a
  no-op otherwise, gated on the same ``verbose`` as everything else.
* **Chunk-size and streaming-strategy reporting** – functions that
  auto-select a chunk size, or choose between a single-pass and a
  streaming strategy internally, now say so at the default verbosity
  (e.g. ``chunk_size=4096 (auto)``, ``Strategy — column-streaming``).
* **Disk-usage confirmation** – every ``warn_if_disk_space_low`` call site
  now also prints a ``verbose``-gated confirmation of the estimate
  computed (required GB vs. free GB), shown whether or not the
  unconditional warning fired.
* Fixed a naming regression in :func:`crispyx.pp.qc_summary`'s verbose
  output (it printed ``qc.quality_control:`` instead of
  ``pp.qc_summary:``, left over from before the function was renamed).
* Warnings for missing batch/grouping values and untestable groups in
  ``cx.tl.batch_process``, ``cx.pb.aggregate``, ``cx.pb.effects``, and
  ``cx.tl.wilcoxon_test`` (batch-stratified) are now prefixed with their
  originating function, matching the convention already used by the
  disk-space warnings.
* See the new :ref:`Messaging and verbosity <messaging-and-verbosity>`
  section in the usage guide for the full picture of what prints, what
  warns, and what stays at logger level.

Version 0.0.9
-------------

*Released 2026-07-30.*

* **License change** – crispyx 0.0.9 and later is distributed under a Modified
  MIT License, which adds two attribution conditions for commercial use. All MIT
  freedoms are retained and no fee or royalty is imposed. Versions up to and
  including 0.0.8 remain under the unmodified MIT License; that grant is
  perpetual and is not withdrawn. See ``LICENSE`` for the terms.
* **Unified normalized effects** – ``compute_normalized_effects`` /
  ``cx.pb.normalized_effects`` replaces the two earlier one-command estimators with a
  single function selected by ``method``. ``method="mean_log1p"`` averages per-cell
  ``log1p`` values (mean of logs); ``method="log_mean"`` averages normalised counts and
  then applies ``log1p(baseline_count * mean)`` (log of mean). Both normalise library
  size themselves, and both return the effect in ``X`` with
  ``layers['perturbation_profile']``, plus
  ``layers['control_profile_matched']`` when ``batch_column`` is given, so that
  ``X == perturbation_profile - control_profile_matched`` exactly. Supplying
  ``batch_column`` is itself the request for batch correction; there is no flag.

  ``compute_average_log_expression`` and ``compute_pseudobulk_expression`` remain as
  deprecated aliases with their original layer and ``uns`` names, and now emit a
  ``DeprecationWarning``. They will be removed in 0.1.0.

  Note that ``cx.pb.effects`` deliberately does **not** normalise: it computes a contrast
  on whatever scale its input already carries. Normalise beforehand with
  ``cx.pp.normalize_total_log1p``, or use ``cx.pb.normalized_effects`` to have it done in
  one pass.
* **Generic streaming batch statistics** – ``batch_process`` /
  ``cx.tl.batch_process`` applies a user-supplied mergeable reducer within
  experimental batches without loading the complete cell-by-gene matrix. A
  ``BatchReducer`` provides ``initialize`` / ``update`` / ``finalize`` callbacks
  for per-group statistics, plus an optional ``compare`` callback for
  group-versus-reference contrasts in ``mode="comparison"``. Finalized batch
  statistics are combined as ``sum(weight * values) / sum(weight)``, and only
  batches containing both the group and the reference contribute to a contrast.
  Argument names follow the differential-expression API (``groupby`` aliases
  ``perturbation_column``; ``reference`` aliases ``control_label``). Cached
  results are keyed on the input path and modification time, so regenerating a
  source file invalidates its cached statistic; ``force=True`` remains necessary
  when a reducer's implementation changes without changing ``statistic_name``.
* **Batch-level absolute pseudo-bulk profiles** – ``aggregate_pseudobulk`` /
  ``cx.pb.aggregate`` groups by one or more observation columns and retains one
  profile for every observed combination. It supports strict raw-count sums,
  mean log1p expression, a five-cell default threshold, deterministic
  one-resample bootstrapping, source-layer selection, and versioned provenance
  metadata. ``perturbations`` keeps a profile when any of its grouping values
  matches, so it selects on whichever column holds the labels regardless of its
  position in ``groupby`` and preserves every combination of the others.
* **Explicit pseudo-bulk effects** – ``compute_pseudobulk_effects`` /
  ``cx.pb.effects`` consumes a saved crispyx pseudo-bulk artifact directly or
  aggregates cell-level input first. It returns within-batch target-minus-
  reference effects by default and can explicitly combine batches using the
  existing harmonic-count weighting.
* Tuple-level differential-expression results were intentionally not added;
  ``wilcoxon_test(batch_column=...)`` remains the batch-stratified test over all
  cells and batches.

Version 0.0.8
-------------

*Released 2026-07-14.*

* **Fix ``write_obs`` / ``write_var`` row-count check under the
  ``nullable-string-array`` encoding** – the shape guard read ``len()`` of the
  index element, which for the group encoding used by anndata >= 0.13 /
  pandas >= 3.0 counts the group's ``values`` / ``mask`` members (always 2)
  rather than the number of rows.  This made valid writes raise
  ``ValueError: DataFrame has N rows but the file has 2 cells`` (or ``genes``)
  and caused genuine shape mismatches to go undetected.  The check now resolves
  the index element correctly for both flat-dataset and group encodings, and
  honours the ``_index`` attribute for renamed indices.  ``standardise_gene_names``
  with ``inplace=True`` is fixed as a consequence.

Version 0.0.7
-------------

*Released 2026-07-14.*

* **Compatibility with anndata >= 0.13 / pandas >= 3.0** – the lightweight
  HDF5 metadata readers used by ``load_obs`` / ``load_var`` /
  ``standardise_gene_names`` / ``normalise_perturbation_labels`` /
  ``detect_perturbation_column`` / ``detect_gene_symbol_column`` /
  ``infer_columns`` and by the automatic DE-result reload path now understand
  the ``nullable-string-array`` group encoding.  With pandas >= 3.0, string
  index and columns default to the nullable ``StringDtype``, which anndata
  >= 0.13 writes to ``.h5ad`` as a group (``values`` + ``mask``) rather than a
  flat dataset; the readers previously assumed a flat dataset and raised
  ``TypeError: Accessing a group is done with bytes or str``.  Nullable
  integer/boolean columns and categorical categories stored in this encoding
  are handled as well.  Files written by older anndata / pandas versions
  continue to read unchanged.

Version 0.0.6
-------------

*Released 2026-07-13.*

* **Batch-corrected pseudo-bulk effect sizes** –
  ``compute_average_log_expression`` / ``cx.pb.average_log_expression`` and
  ``compute_pseudobulk_expression`` / ``cx.pb.pseudobulk`` now accept a
  ``batch_column`` parameter.  When provided, effects are computed *within
  each batch* and combined across batches with harmonic-count weights
  (``w_b = n_pert_b * n_ctrl_b / (n_pert_b + n_ctrl_b)``), removing
  batch-driven confounding when a perturbation and the control are unevenly
  represented across batches.  Batches where a perturbation has no cells (or no
  control cells) are skipped; a perturbation that shares no batch with the
  control raises ``ValueError``.  The batch column name and encountered batch
  labels are recorded in ``uns['batch_column']`` and ``uns['batch_ids']``.
  When ``batch_column`` is ``None`` (default), behaviour is unchanged.

* **Batch-corrected per-perturbation mean layers** – when ``batch_column`` is
  set, ``layers['perturbation_mean']`` / ``layers['perturbation_bulk']`` hold
  the **batch-corrected** per-perturbation expression (harmonic-weighted average
  of the within-batch means) instead of the pooled mean, and a new
  ``layers['control_mean_matched']`` / ``layers['control_bulk_matched']`` holds
  the per-perturbation weight-matched control reference, so
  ``X = perturbation_mean − control_mean_matched`` holds exactly.
  ``uns['control_mean']`` / ``uns['control_bulk']`` still carry the pooled
  control reference.  When ``batch_column`` is ``None`` (default), the pooled
  ``perturbation_mean`` is kept and no ``*_matched`` layer is written.

* **Bounded-memory batch path** – the per-``(perturbation, batch)`` sum
  accumulator -- the only quantity that grows with the number of batches -- is
  spilled to a disk-backed ``np.memmap`` and the streaming scatter-add is
  vectorised, so peak RAM stays ``O(chunk x n_genes + n_batches x n_genes +
  n_perturbations x n_genes)`` regardless of the number of gem-groups.

* **Memory budget for pseudo-bulk estimators** – ``cx.pb.average_log_expression``
  and ``cx.pb.pseudobulk`` now accept a ``memory_limit_gb`` argument and their
  namespace ``chunk_size`` default is ``None`` (auto-selected), matching the
  differential-expression functions.  The cell chunk size is auto-determined
  from the dataset shape and ``min(system memory, memory_limit_gb)``; passing an
  explicit ``chunk_size`` overrides it.  Only performance / peak memory is
  affected — computed values are identical regardless of the chunk size.

Version 0.0.5
-------------

*Released 2026-07-03.*

* **Batch-stratified (van Elteren) Wilcoxon test** – ``wilcoxon_test`` now
  accepts a ``batch_column`` parameter.  When provided, cells are ranked
  *within each batch* separately and the per-stratum U statistics are combined
  with unit weights (equivalent to a van Elteren test), removing rank
  inflation caused by batch effects.  Low-expression filtering, log-fold
  changes, and ``pts`` remain pooled across all cells; only the rank test is
  stratified.  Perturbations that share no batch with any control cell are
  marked untestable (NaN p-values).  Diagnostic metadata
  (``stratified_n_batches``, ``stratified_n_control_batches``,
  ``stratified_n_untestable_perturbations``, etc.) are stored in
  ``adata.uns``.

* **``output_path`` parameter for pseudo-bulk functions** –
  ``compute_average_log_expression`` and ``compute_pseudobulk_expression``
  now accept an explicit ``output_path`` argument, consistent with all other
  crispyx functions.  The old ``output_dir`` kwarg is retained for backward
  compatibility but is deprecated and will be removed in the next major
  version.

* **Format-aware masks-only QC (CSC fix)** – ``quality_control_summary`` with
  ``output_dir=None`` (masks only) now routes CSC inputs through a
  column-oriented counting path instead of row-slicing a backed CSC matrix,
  which was ``O(total_nnz)`` per chunk (~100x slower at genome scale). Output
  masks and statistics are byte-identical to the CSR path.

* **``normalize_total_log1p`` gains ``format_mismatch_policy``** – controls how a
  CSC source (slow for cell-streaming) is handled: ``"warn"`` (default, one
  actionable log message), ``"convert"`` (transparently stream via a
  bounded-memory temporary CSR copy, removed before returning), or ``"off"``.

* **Slow-axis guardrail** – ``iter_matrix_chunks`` now emits a single warning
  when a backed matrix is streamed against its slow axis (CSC by rows or CSR by
  columns), pointing to ``convert_to_csr`` / ``convert_to_csc``.

Version 0.0.4
-------------

*Released 2026-05-14.*

* **Scanpy-compatible ``groupby`` / ``reference`` parameter aliases** –
  ``t_test``, ``wilcoxon_test``, ``nb_glm_test``, and
  ``cx.tl.rank_genes_groups`` now accept ``groupby`` as an alias for
  ``perturbation_column`` and ``reference`` as an alias for
  ``control_label``, matching the parameter names used by Scanpy's
  ``sc.tl.rank_genes_groups``.  The original names remain the canonical
  names and are not deprecated.  Passing both a canonical name and its
  alias raises ``TypeError``.

* **Internal DRY refactor** – four private helpers (``_resolve_de_aliases``,
  ``_try_load_existing_de_result``, ``_print_de_summary``,
  ``_print_de_perturbation_verbose``) consolidate previously triplicated
  boilerplate across the three DE functions.  No behaviour change for
  existing callers.

* **Verbose improvements** – all three DE test functions accept
  ``verbose: int | bool``.  ``verbose=1`` prints a per-run summary
  (perturbations completed, mean genes tested).  ``verbose=2`` additionally
  prints per-perturbation gene-count lines.

* **Decoupled per-condition pct thresholds** – ``min_pct_both`` is complemented
  by independent ``min_pct_ctrl`` (default ``0.01``) and ``min_pct_pert``
  (default ``0.002``) parameters across all three DE test functions
  (``t_test``, ``wilcoxon_test``, ``nb_glm_test``) and the internal
  ``_low_expr_in_both_mask`` helper.  The lower ``min_pct_pert`` default
  prevents over-filtering genes induced from near-zero baseline
  (e.g. transcription-factor target genes).  The old ``min_pct_both``
  kwarg is retained as a convenience alias that silently sets both
  ``min_pct_ctrl`` and ``min_pct_pert`` to the same value.

* **Dual-condition pert filter with enabled ``min_mean_pert``** – The
  perturbed-side filter now always applies a dual condition:
  ``(pct_p < min_pct_pert) AND (mean_p < min_mean_pert)``.  The default
  ``min_mean_pert`` is raised from ``0.0`` (v0.0.3) to ``0.005`` so that
  genes with very few but high-count expressing cells (possible doublets or
  ambient RNA) are correctly excluded.  Existing code can restore the
  v0.0.3 behaviour by passing ``min_mean_pert=0.0``.

* **NaN initialisation for filtered-gene p-values (Wilcoxon)** – The
  standard single-pass Wilcoxon path previously initialised the chunk
  p-value array with ``np.ones`` (p=1.0) rather than ``np.nan``, causing
  filtered genes to appear as nominally non-significant rather than missing.
  The array is now initialised with ``np.full(..., np.nan)``, consistent
  with the streaming path and with ``t_test`` / ``nb_glm_test``.

Version 0.0.3
-------------

*Released 2026-05-13.*

* **Auto-reload for DE results** – ``wilcoxon_test``, ``t_test``, and
  ``nb_glm_test`` now accept a ``force: bool = False`` parameter.  When
  ``False`` (default) and the expected output ``.h5ad`` file already exists on
  disk, the functions load and return the saved result instead of rerunning the
  analysis.  Set ``force=True`` to rerun unconditionally and overwrite the
  existing file.  Combined with ``verbose=True``, a notice is printed to
  stdout identifying the reloaded file path.

* **Fixed ``RecursionError`` when pickling DE results** – ``AnnData.__getattr__``
  now guards against access before ``__init__`` has run (e.g. during
  ``pickle.load``), eliminating infinite recursion.  ``AnnData`` gains
  ``__getstate__`` / ``__setstate__`` so only the file path and access mode are
  serialised; the HDF5 handle is reopened lazily after unpickling.
  ``RankGenesGroupsResult`` and ``DifferentialExpressionResult`` likewise gain
  ``__getstate__`` / ``__setstate__`` that exclude the ``AnnData`` handle and
  group cache from the pickle payload, allowing round-trip serialisation with
  ``pickle.dumps`` / ``pickle.loads``.

* **Asymmetric low-expression filter** – DE tests (t-test, Wilcoxon, NB-GLM)
  now accept a ``min_mean_pert`` parameter (default ``0.0``). With the
  default, the mean-expression check is applied only to the *control* group;
  the perturbed group is filtered on fraction-of-expressing-cells
  (``min_pct_both``) alone. This prevents the filter from discarding genes
  that are induced from near-zero baseline expression, which is common in
  unbalanced CRISPR-screen comparisons. To reproduce the v0.0.2 behaviour
  pass ``min_mean_pert=min_mean_ctrl`` (e.g. ``min_mean_pert=0.05``).

Version 0.0.2
-------------

*Released 2026-04-28.*

* **Per-condition low-expression filter for DE tests** – t-test, Wilcoxon, and
  NB-GLM now accept ``min_pct_both`` (default ``0.01``) and ``min_mean_both``
  (default ``0.05``) parameters. A gene is excluded from a perturbation
  comparison (reported as NaN in ``pvalue`` / ``effect`` / ``logfoldchanges``)
  when the fraction of expressing cells *and* the mean expression are both
  below the respective thresholds in *both* the perturbation and control
  groups. Setting both thresholds to ``0.0`` recovers the 0.0.1 behaviour
  exactly. ``pts`` and mean expression values are always retained.

Version 0.0.1
-------------

*Initial release.*

* Streaming QC and preprocessing (filter cells, perturbations, genes;
  normalize and log-transform without loading the full matrix)
* Pseudo-bulk aggregation: average log expression and pseudo-bulk count
  matrices
* Differential expression: t-test, Wilcoxon rank-sum, NB-GLM with apeGLM
  LFC shrinkage, multi-core support, and adaptive memory management
* Dimension reduction: memory-efficient PCA and KNN graph construction on
  backed data
* Scanpy-compatible API and plotting: ``cx.pp``, ``cx.pb``, ``cx.tl``,
  ``cx.pl`` namespaces; rank genes plots, volcano, MA, PCA, UMAP, QC
  summaries, and overlap heatmaps
* Data preparation utilities: edit backed metadata, standardise gene names,
  normalise perturbation labels, auto-detect metadata columns
* HPC support: resume/checkpoint for long-running jobs, configurable
  ``memory_limit_gb``, Docker and Singularity support
* Benchmarking suite across 12 CRISPR screen datasets
