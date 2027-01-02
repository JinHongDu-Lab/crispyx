Working with large data
=======================

Storage formats, memory, disk space, messages, and re-running or resuming long jobs. Most of crispyx streams from disk; these pages say what that costs and how to control it.


CSC preprocessing for Wilcoxon
------------------------------

For large datasets, convert the preprocessed CSR file to CSC format before
running Wilcoxon DE. CSR storage forces a full scan of all ``data`` and
``indices`` arrays for each gene chunk (O(total_nnz) per chunk); CSC storage
makes each chunk access O(nnz_in_chunk), so total I/O drops from
``n_chunks × file_size`` to ``file_size``. This gives approximately 18×
speedup on large screens (Feng-gwsf: 3.35 h → ~11 min):

.. code-block:: python

   # Convert normalized CSR file to CSC (streaming, no full-matrix load)
   adata_csc = cx.pp.convert_to_csc(
       adata_norm,
       output_path="results/screen_csc.h5ad",
   )
   # adata_csc is returned immediately and unchanged if input is already CSC.
   # Use adata_csc as input to rank_genes_groups() for fast Wilcoxon.

Given a CSR file, ``wilcoxon_test`` decides for itself
(``format_mismatch_policy``). Under ``"auto"`` it converts only when reading
the file once per gene chunk would cost more than a conversion. A conversion
reads the file once into memory as CSC when that copy fits in half of what
the memory budget leaves after a gene chunk (8 bytes per non-zero of float32
data, 12 above 2.1 billion non-zeros), and into a temporary CSC file beside
the output otherwise. Read by gene instead, the CSR file is read a 64 MB block
at a time for each chunk. ``memory_limit_gb`` bounds the call whatever the
layout: the layout decides only how often the file is read and whether a copy
goes to disk, and ``verbose=2`` prints the budget's ledger with what was
chosen.

When ``X`` and every layer are already CSC, the function returns the source
unchanged with no I/O. Every layer is converted along with ``X``, and
``obsm``, ``varm``, ``obsp``, ``varp``, ``uns`` and ``.raw`` are copied, so
the output is the whole file in the other layout. In the benchmark pipeline, CSC conversion is
bundled inside ``crispyx_de_wilcoxon`` (via ``run_wilcoxon_with_csc``) so
that the reported wall-time includes both conversion and DE — giving a single
honest total cost rather than a split accounting that would make Wilcoxon
appear faster than it is. Benchmark results include sub-columns
``csc_conversion_seconds``, ``wilcoxon_seconds``, and ``was_already_csc``
for fine-grained breakdown.

.. _csc-disk-note:

.. note::

   For small datasets (files < ~12.5 GB), the CSC conversion overhead is
   negligible (< 1 s on fast NVMe) and the total wilcoxon time is dominated
   by process startup (2–3 s). For a large screen the conversion itself
   takes seconds per GB on a local SSD (300,000 Feng-ts cells, a 12 GB file
   of 1.5 billion non-zeros: 15 s) and eliminates the ~18× repeated
   full-file scans that CSR imposes.

   ``memory_limit_gb`` bounds the conversion's output buffers at half of it.
   An output larger than that is built in bands of columns. In a Slurm or
   cgroup job, the source is read once and the later bands are spilled to
   the temporary directory (``$TMPDIR``; about 12 bytes per non-zero for
   float32 data), so put ``$TMPDIR`` on node-local disk. A RAM-backed
   ``$TMPDIR`` (``tmpfs``) is skipped, as the spill would count against the
   job's memory. Elsewhere, each band reads the source again from page cache.

   Because the source and destination coexist during conversion, this
   temporarily requires roughly 2× the source file's size in free disk space
   (e.g. ~54 GB for a 27 GB screen). crispyx warns automatically if the
   output filesystem looks too tight; check up front with
   ``cx.estimate_disk_usage("convert_to_csc", path)`` (see :ref:`disk-space`).

CSR preprocessing for NB-GLM
-----------------------------

NB-GLM operations (size factors, control matrix loading, per-perturbation
slicing) are all row-wise. CSC or dense storage makes each row access
O(total_nnz) per slice, causing severe slowdowns or hangs. Convert to CSR
before running NB-GLM:

.. code-block:: python

   # Convert standardised file to CSR (streaming, no full-matrix load)
   adata_csr = cx.pp.convert_to_csr(
       adata,
       output_path="results/screen_csr.h5ad",
   )
   # Returns immediately if already CSR.

   # NB-GLM on CSR file
   result = cx.nb_glm_test(
       adata_csr,
       perturbation_column="perturbation",
   )

The function uses format-aware streaming: CSC sources are read in
column-chunks (axis=1) and scattered into CSR buffers; dense sources are
read in row-chunks (axis=0).

.. _large-data-sorting:

Sorting by perturbation
-----------------------

A CSR file reads a perturbation's cells quickly only when they sit together.
When they are scattered through the file, each row is its own read, and a
compressed file decompresses every HDF5 chunk a row touches, so a fit that
needs a few gigabytes can read the whole file many times over. For that
reason ``nb_glm_test`` and ``nb_offset_test`` check the input before reading
it and, when it is large (360,000 cells and 100 perturbations or more) and
scattered (under half of a perturbation's cells contiguous), write a copy
sorted by perturbation next to the input (``<name>_sorted.h5ad``, the
controls first) in one streaming pass, and run on that. The step is printed
when ``verbose`` is on; the copy is reused by later runs on the same input,
and passing it as the input skips the check. The copy is crispyx's: it is
written again when the input or the sort changes, so keep any edits in a
file of another name. Anything else at that name, without crispyx's mark of
a sorted copy (``uns["crispyx"]``), is not replaced: the test raises a
``FileExistsError`` naming it, to be moved or renamed. Sort once up front with
``crispyx.io.subset.sort_by_perturbation`` for a file under those thresholds that is
still slow (a smaller screen on a network filesystem), or for a script of
your own that reads the cells of each perturbation. When the file goes
through QC first, ``cx.pp.qc_summary(..., sort_by_perturbation=True)`` writes
the filtered file in that order directly, from the same passes over the
source, so no separate sort is needed.

NB-GLM then streams the CSR file:

* Size factors are computed in blocks of ``chunk_size`` rows (2,048 by
  default), never holding the matrix. ``"deseq2"`` holds only a
  perturbations × reference-genes count table.
* Without covariates, the control cells are summarised in one pass, 4,096 at
  a time (each gene's count histogram and size-factor-binned moments), and
  every comparison is fitted against that summary. Peak memory is
  O(chunk_size × n_genes) plus the largest perturbation's cells, not
  O(n_control × n_genes).
* With covariates, the control cells are held in memory.

In a job with a memory limit (a cgroup, as Slurm and containers set), pages in
the kernel's page cache count toward the limit. crispyx keeps a file it reads
cached when the file fits in the memory the job has left, so a second pass over
it reads from memory; a larger one it evicts every gigabyte and after each
streaming phase. A file being written -- a DE result as it is filled, QC's chunk
cache and its filtered output, sorted and converted copies -- is evicted every
gigabyte or checkpoint whatever its size. In a Slurm job that cannot see its
limit every file is evicted. On a personal machine nothing is.

``nb_offset_test`` and ``nb_glm_test`` read the whole file once for the library
sizes and again for the fits. For a file too large to stay cached, save the
first read by passing each cell's total count over the file's genes:
``size_factors=cx.load_obs(path)["total_counts"]`` after
``cx.pp.calculate_qc_metrics``. The result is the same.

To see what a call read from disk rather than from the cache on Linux, compare
``read_bytes`` in ``/proc/self/io`` before and after it.

.. note::

   If ``nb_glm_test()`` detects CSC storage, it emits a ``UserWarning``
   advising conversion to CSR. In the benchmark pipeline, CSR conversion
   is handled automatically via the ``crispyx_standardize_csr`` step.

.. _memory-model:

Memory model
------------

crispyx aims for memory you can predict before a run: each step holds a chunk
of cells or genes rather than the matrix, and where it takes
``memory_limit_gb`` it sizes that chunk from it.

.. _choose-memory-limit:

Choosing ``memory_limit_gb``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Where it runs
     - ``memory_limit_gb``
     - Why
   * - A laptop
     - Below the free memory, for example 70% of RAM less what other
       programs hold
     - Other programs grow during a long run, and what does not fit goes to
       swap on the boot drive (:doc:`disk_use`).
   * - A workstation running little else
     - Unset
     - The call budgets the memory available, less a reserve.
   * - A Slurm job, or another scheduler's
     - The job's ``--mem``
     - The limit is the job's, for the whole process.

What the limit covers:

* **Unset**, a call budgets the memory available to the process (on a job,
  what the job still grants) less a reserve for the rest of the system: a
  tenth of it, at least 1 GB. A pass that sees the system move more than
  1 GB of memory to swap warns, once a session.
* **The whole process.** What the process held once crispyx was imported
  (crispyx and the libraries it imports, Scanpy among them, 0.4 GB, and
  anything loaded before) is taken off the limit, measured once, so that a
  budget moves neither with the session nor with the order of the imports.
  Data you load after importing crispyx is not counted: leave room for it.
  A limit within what the process held at the import raises
  ``MemoryError`` naming the function; one above the job's allocation counts
  as the allocation.
* **Sizes that identify a result take the limit as given**: PCA's method and
  chunk, and a resumable run's chunks, so the same limit gives the same
  result on any machine. Both are capped by the job's whole allocation. When
  data the job holds leaves less free, PCA's are chosen again with the same
  headroom (a lower chunk, or IncrementalPCA for ``method="auto"``, which
  warns that its result changes), and a method whose smallest chunk does not
  fit in what is free raises ``MemoryError`` before the passes;
  ``wilcoxon_test``'s gene chunk is chosen again from what is free only when
  it no longer fits there, and a checkpoint written in the other chunk is
  then discarded.

Peak memory by function
~~~~~~~~~~~~~~~~~~~~~~~

Some terms still grow with the screen. The table says, for each streaming
function, what its peak grows with beyond the chunk, so a run can be sized
from the file's shape.

Notation: n cells, g genes, c cells (or genes) per chunk, P perturbations,
B batches or strata, k principal components.

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Function
     - Peak beyond the chunk
     - Sized from ``memory_limit_gb``
   * - ``qc_summary``
     - Reads the whole file into memory when its estimate is below
       ``min(0.6 × budget, 50 GB)``; streams otherwise. On CSC, chunks are
       n × c.
     - In-memory switch, chunk size
   * - ``filter_cells`` / ``filter_genes``, ``downsample_counts``
     - O(n) per-cell arrays. A CSC file is re-read whole for every row
       chunk; convert it to CSR first.
     - No
   * - ``normalize_total_log1p``, ``collapse_genes``
     - O(n) per-cell arrays.
     - No (a CSC conversion uses half the detected memory)
   * - ``highly_variable_genes``
     - Two g-length accumulators; on CSC, chunks are n × c.
     - No
   * - ``sort_by_perturbation``, ``convert_to_csc`` / ``convert_to_csr``
     - Output bands of at most half the budget, ``X`` then each layer;
       O(n) indices (``sort_by_perturbation`` also holds ``obsm``/``obsp``).
     - Band size
   * - ``read_csv`` / ``read_text``
     - One parsed block; O(n) row names.
     - Block size
   * - ``read_mtx`` / ``read_10x_mtx``
     - One parsed block of entries, then one band of cells, held twice as
       12-byte records; O(n + g) names. The non-zeros are also written once
       to scratch files on disk.
     - Block size, band size
   * - ``read_10x_h5``
     - One band of cells, about 25 bytes per non-zero; O(n + g) names. No
       scratch files.
     - Band size
   * - ``assign_guides``
     - O(n) calls. CSR: one chunk of all features. CSC: the guide columns,
       about 24 bytes per guide non-zero.
     - No
   * - ``H5adWriter``
     - The block appended and its CSR copy (and its layers'); O(n) ``obs``.
     - The caller's blocks
   * - ``scrublet``
     - One sample's cells, run through :func:`scanpy.pp.scrublet` in memory,
       which copies them and scales a dense matrix for PCA: Scanpy's peak for
       that sample, whatever the number of samples. About 0.5 GB + 60 bytes
       per non-zero + 40 bytes per entry of the selected genes for the cells
       and their simulated doublets (fitted on 2,000-20,000 cells, within
       25%: 4.5 GB at 10,000 cells and 1,900 selected genes).
     - The check: a sample over the budget raises ``MemoryError`` before
       Scanpy runs
   * - ``scrub_multiplets``
     - O(n) ``obs``, the counts of 3,000 genes, 12 kB a cell, in up to two
       thirds of the budget, and in the last third the rows being read, up to
       20,000 cells. Above that the counts go to a scratch file on disk, sorted by
       batch, of which two batches are held whatever the budget. One pass over a
       CSR file; a CSC file is read once per 5,000 cells, or fewer under a
       small budget.
     - Memory or scratch file
   * - ``score_genes``, ``score_genes_cell_cycle``
     - O(n + g) arrays.
     - No
   * - ``celltypist`` (training)
     - The labelled cells' kept genes, capped, as float32 values and int32
       indices (8 bytes per stored value), one float64 genes x classes
       gradient per thread, L-BFGS's history (10 pairs of genes x classes),
       and O(n) labels and weights. Above 80% of the budget the copy goes to a scratch file in the temporary directory
       (else beside the input), read back a GB at a time each L-BFGS
       evaluation and dropped from the page cache under a cgroup limit; a
       CSC file is first read into memory as CSR. A hierarchy trains one
       model at a time, each on its class's cells, reading the reference
       twice per model. Measured on 1.15M cells x 35,649 genes and 11
       classes: 39 GB in memory; 2.5 GB with ``memory_limit_gb=16``, at 5.6
       times the time.
     - Memory or scratch file; threads, when the gradients would take over a
       quarter of the budget
   * - ``celltypist`` (annotation)
     - One chunk of cells; the decision values and probabilities, 8 + 4
       bytes per cell and class (for a hierarchy, every class of every
       level). Measured: 0.8 GB for 1.15M cells and 11 classes.
     - No
   * - ``infercnv``
     - A chunk of cells dense over the placed genes (about 32 bytes per
       cell and gene); a sparse genes x windows weight matrix; with
       ``holdout_key``, 8 bytes per gene for each held-out group. On disk,
       the profiles before the threshold (4 bytes per cell and window).
     - Chunk size
   * - ``copykat``
     - A chunk of cells dense over the kept genes (about 40 bytes per cell
       and gene); one batch's reference cells over them (4 bytes each) for
       the median; the cells x windows result. On disk, the smoothed values
       (4 bytes per cell and kept gene).
     - Chunk size
   * - ``pl.dotplot``, ``pl.violin``
     - The plotted genes for every cell, sparse; the ``obs`` columns drawn.
     - No
   * - ``cnv_summary``
     - 2,048 cells of the profiles at a time; groups x windows sums.
     - No
   * - ``pl.chromosome_heatmap``
     - The plotted cells x windows, dense (Scanpy's heatmap).
     - ``max_cells``, ``batch``
   * - ``aggregate_pseudobulk``
     - P × g sums, in memory when they fit in half the budget, else in a
       memory-mapped scratch file.
     - Chunk size, sums in memory or on disk
   * - ``compute_normalized_effects``
     - Up to five P × g float64 result arrays in memory, written at the end,
       counted in the budget with the blocks they are finalised in (as many
       (perturbation, batch) pairs as the budget leaves, 7 float64
       temporaries per pair and gene, 10 with ``"mean_log1p"``); raises
       ``MemoryError`` up front when the result and one perturbation's
       block do not fit. The pair sums stay in memory when they fit in half
       the budget and, beside those, in all of it.
     - Chunk size, pair sums in memory or on disk, finalisation block, the
       check
   * - ``t_test``
     - P × g sums, sums of squares and counts (20 bytes per entry:
       12.6 GB at 18,000 perturbations × 35,000 genes), counted in the
       budget; raises ``MemoryError`` up front when they do not fit.
     - Cell chunk size, the check
   * - ``wilcoxon_test``
     - A dense n × c block of genes and two copies; c is at least 32, so at
       least 32 × n × 12 bytes whatever the budget. On a CSR file, also a
       64 MB block when it is read by gene, or a CSC copy of ``X`` when that
       fits half of what the chunk leaves and the call converts.
     - Gene chunk width, CSC copy in memory or on disk
   * - ``nb_glm_test``
     - Without covariates: a summary of the controls plus the largest
       perturbation's cells. With covariates, apeGLM or
       ``targets_per_fit > 1``: the control cells, sparse, and a dense
       block of at least 64 genes per fit.
     - Worker count, gene block
   * - ``nb_offset_test``
     - Without covariates: B × g baselines, with 48 bytes more for each
       while they are formed. With covariates: the control
       cells, sparse, an n × covariates design and the controls'
       information, g × columns² float64, held for the run (raises
       ``MemoryError`` up front when it alone would pass 90% of the budget).
     - Gene and cell blocks
   * - ``residual_effects``
     - Three P × g float64 arrays; raises ``MemoryError`` up front when they
       do not fit.
     - Chunk size, the check
   * - ``shrink_lfc``
     - ``method="stats"``: P × g estimates, cached when they fit in a
       quarter of the budget. ``method="full"``: every control cell and one
       perturbation's, dense ((controls + cells) × g).
     - ``"stats"``: the cache; ``"full"``: nothing
   * - ``batch_process``
     - One reducer state per (group, batch) pair for a c-gene chunk.
     - Gene chunk width (pair states not counted)
   * - ``pca``
     - ``method="covariance"``: one g × g float64 matrix, ``8 g²`` bytes
       (32 MB at 2,000 genes, 8.7 GB at 33,000). ``"incremental"``: none.
       The scores go to the file a chunk at a time on a crispyx backed file;
       for any other object they are held in memory (``4 n k`` bytes). With
       a gene subset (HVGs), about three full-width input rows per cell of
       the chunk. A CSR file's row index, 8 bytes per cell. A CSC file is
       re-read whole for every row chunk; convert it to CSR first.
     - Method and chunk size; ``"covariance"`` raises ``MemoryError`` when
       its peak at the smallest chunk cannot fit
   * - ``neighbors``, ``umap``
     - The embedding and the k-NN graph, in memory: about 6-8 KB per cell
       for ``neighbors`` and 6 KB for ``umap`` (50 components, 15
       neighbors; measured).
     - No
   * - ``ingest``
     - One chunk of the query's cells and the query's components; the
       reference's components, ``X_umap``, graph and neighbour index, as
       ``neighbors`` holds them. Neither ``X`` is held.
     - Query chunk size
   * - Any function with ``copy=True``
     - The whole file, as Scanpy's ``copy`` does.
     - No

PCA's peak, measured on a Linux server (synthetic log-normalised data,
10% non-zero, peak resident memory above the process's size before the call,
16 BLAS threads), against the formula ``pca`` sizes itself with
(``8 g² + 16 c g`` bytes for covariance, ``50 (c + k) g + 32 (c + k)²`` for
incremental, each plus 64 MB of fixed overhead; k = 50):

.. list-table::
   :header-rows: 1

   * - Genes
     - Method
     - Chunk
     - 50,000 cells
     - 200,000 cells
     - Formula
   * - 2,000
     - covariance
     - 512
     - 91 MB
     - 96 MB
     - 112 MB
   * - 2,000
     - covariance
     - 2,048
     - 146 MB
     - 157 MB
     - 162 MB
   * - 2,000
     - incremental
     - 512
     - 90 MB
     - 105 MB
     - 130 MB
   * - 2,000
     - incremental
     - 2,048
     - 403 MB
     - 439 MB
     - 415 MB
   * - 5,000
     - covariance
     - 512
     - 289 MB
     - 298 MB
     - 305 MB
   * - 5,000
     - covariance
     - 2,048
     - 372 MB
     - 395 MB
     - 428 MB
   * - 5,000
     - incremental
     - 512
     - 197 MB
     - 215 MB
     - 215 MB
   * - 5,000
     - incremental
     - 2,048
     - 664 MB
     - 676 MB
     - 729 MB
   * - 10,000
     - covariance
     - 512
     - 891 MB
     - 921 MB
     - 946 MB
   * - 10,000
     - covariance
     - 2,048
     - 969 MB
     - 1,053 MB
     - 1,192 MB
   * - 10,000
     - incremental
     - 512
     - 323 MB
     - 343 MB
     - 355 MB
   * - 10,000
     - incremental
     - 2,048
     - 1,165 MB
     - 1,197 MB
     - 1,254 MB

The peak does not grow with the cells: 50,000 and 200,000 cells agree within
a few percent. The formula is at most 6% below a measurement and up to 45%
above it, most at 2,000 genes with 512-cell chunks, where the fixed overhead
dominates. These runs use every gene; with HVGs, the full-width rows read
before the subset add the term above, which predicts 0.69 GB for the
2-million-cell screen in :ref:`the QC page <quality-control-pca>`
(measured 0.71 GB).
``neighbors`` measured 0.41 GB at 50,000 cells and 1.26 GB at 200,000;
``umap`` 0.27 GB and 1.17 GB.

The peaks above are what crispyx allocates. The C allocator keeps memory a
process frees for reuse, so resident memory can stay above them, on macOS
most of all: the arrays each chunk frees stay resident there, and a call
starts on top of what the last one freed. Every streaming pass therefore
hands freed memory back to the system as it starts, every 5 seconds and as
it ends; ``scrublet`` and the MatrixMarket readers do after each sample or
band, since each allocates arrays of a new size. Four calls in one process
(pseudo-bulk means, ``infercnv``, ``cnv_summary`` and three heatmaps at
``memory_limit_gb=4``; 150,000 cells, 400 million non-zeros), resident
memory of the whole process:

.. list-table::
   :header-rows: 1

   * - Freed memory
     - Mac: peak
     - Mac: held at the end
     - Mac: time
     - Linux server: peak
     - Linux server: time
   * - kept by the allocator (0.2.13)
     - 4.9 GB
     - 4.9 GB
     - 53 s
     - 1.7-2.3 GB
     - 259-268 s
   * - handed back
     - 3.0 GB
     - 1.8 GB
     - 56-57 s
     - 2.3 GB
     - 263-264 s

Each hand-back takes about 35 ms, and the memory returned is paged in again
by the next chunks, hence an interval rather than every chunk.

Memory freed outside crispyx's passes stays with the allocator in the same
way: figures closed in a loop over samples, or data another library loaded
and dropped. Call :func:`crispyx.release_freed_memory` after each round
(after ``plt.close(fig)``); :func:`crispyx.pl.chromosome_heatmap` does so
before it reads, so a loop of heatmaps needs nothing more than closing each
figure. Twenty heatmaps saved and closed in a loop took the Mac process
above from 1.1 to 5.1 GB, and take it to 2.0 GB now. On macOS
about 0.4 GB of small freed blocks stays resident after a large pass (the
allocator does not return them), and pandas' parser buffers (about 0.2 GB)
stay resident until the system is short of memory, so a run there can
exceed a small limit. Peak resident memory of the whole process converting
40 million non-zeros:

.. list-table::
   :header-rows: 1

   * - ``memory_limit_gb``
     - Linux server (``read_mtx``, 0.2.10)
     - Mac (``read_10x_mtx``)
   * - 1
     - 0.82 GB
     - 1.01-1.10 GB
   * - 1.5
     - --
     - 1.39-1.48 GB
   * - 2
     - --
     - 1.38-1.50 GB

.. _disk-space:

Disk space
----------

crispyx's memory savings come from streaming, but several operations trade
RAM for **disk**: the per-``(perturbation, batch)`` accumulator described
above, the result file of ``cx.t_test`` / ``cx.wilcoxon_test`` /
``cx.nb_glm_test`` as it is filled, QC's chunk cache, and whole-file
CSR↔CSC conversions. The DE functions fill their result file beside the output
(in a hidden ``.<output name>.resume`` directory, moved to the output on
success) rather than in ``$TMPDIR``, so an interrupted run continues where it
stopped; their ``"output"`` estimate covers that file.
``cx.tl.batch_process`` writes results directly into its output file as each
gene chunk finishes, so its ``"output"`` estimate likewise accounts for the
full footprint (see ``resume`` below for what that also enables). Every other
output is written as a hidden partial file beside its final name and renamed
into place when complete, so an interrupted run leaves any previous output
untouched (:doc:`faq`). crispyx warns
automatically -- without
blocking the call -- if free space on the relevant filesystem looks tight or
the write is unusually large. There is no configurable disk budget analogous
to ``memory_limit_gb``: the check is a feasibility heads-up, not a resource
allocator, so it always reads the real filesystem via ``shutil.disk_usage``.

To check disk usage *before* committing to a run, call
``cx.estimate_disk_usage`` (also available as ``cx.tl.estimate_disk_usage``,
same function, for Scanpy-style namespace discovery) with the function you
intend to run, its input file, and the same keyword arguments you plan to
pass:

.. code-block:: python

   import crispyx as cx

   cx.estimate_disk_usage(
       "compute_normalized_effects", "screen.h5ad",
       perturbation_column="guide_target", batch_column="gem_group",
       memory_limit_gb=4, output_path="results/effects.h5ad",
   )
   # {'tempdir': 4.1 GB required, 812.3 GB free at /tmp [OK],
   #  'output': 300.0 MB required, 2.4 TB free at results [OK]}

The result is keyed by filesystem location: ``"tempdir"`` for scratch files
(accumulators too large for the memory budget; intermediate files such as
``cx.pb.effects``' profiles, CSC copies and QC's chunk cache) in ``$TMPDIR``
when it is on disk with room, else beside the output, the files a call places
together in one scratch folder counted as one; ``"output"`` for the final
result file; ``"bulk_output"`` for the profiles ``cx.pb.effects`` keeps at
``bulk_output_path``, assessed at that path's folder; and ``"scratch"`` for
the temporary fast-axis copy that a converting ``format_mismatch_policy``
writes *beside the output file*. ``"output"`` and ``"scratch"`` are assessed
where the call will write: pass the ``output_path`` you will pass to it
(without one, the input file's folder). Under the default
``"auto"`` policy the ``"scratch"`` entry appears when the real call would
convert, which the estimate decides exactly as the call does -- including the
bounded 64 MB probe read that decision needs, the one case where the query
reads ``X`` at all. The measurement is cached per file, so the call that
follows reuses it rather than re-measuring a file the query just pulled into
the page cache. Pass ``chunk_size`` and ``memory_limit_gb`` here if you will
pass them to the call: they set how many chunks it streams, which is what the
convert-or-stream decision turns on.

Every function that warns about disk space has an estimate, and so do
``pca`` (its scores, written to a scratch file beside the input before they
are copied in), ``read_mtx`` and ``read_10x_mtx`` (from the file's header: the
entries spilled to scratch, then the matrix) and ``concat_h5ad``, which takes
the list of its files. Where the size is known only once the call has read the
data (the cells QC keeps, a subset, thinned or recovered counts, the genes
``copykat`` keeps, the cells ``concat_h5ad`` finds shared), the estimate is an
upper bound: the input's values. ``read_csv`` and ``read_text`` have none, as
a text table's non-zeros are known only once it is read (the call warns then),
and no estimate counts the temporary copy a function makes of an in-memory
``AnnData``, which ``estimate_disk_usage`` does not take.

Every scratch file goes to the temporary directory (``$TMPDIR``) when that is
on disk and has room for it, else beside the output; a RAM-backed ``$TMPDIR``
(``tmpfs``) is skipped, since a file there counts against the job's memory.
Point ``$TMPDIR`` at node-local disk on a cluster, or at a larger volume when
the default is too small. A scratch file is named
``.cx_<function>_<pid>-<host>_*`` and a partial output
``.<name>.<pid>-<host>.partial``: a run removes its own when it ends or fails,
and the next crispyx call that writes to the same folder removes those a
killed run left once they have gone a day untouched (a run touches what it
holds every hour). Whole-file conversions (:func:`crispyx.pp.convert_to_csc`,
:func:`crispyx.pp.convert_to_csr`, and a converting ``format_mismatch_policy`` in
``batch_process``, or in ``wilcoxon_test`` when the copy does not fit in
memory, on a CSR source) temporarily need roughly 2× the source file's size,
since the source and destination coexist until the caller deletes the source
-- see :ref:`the CSC conversion note below <csc-disk-note>`.

Combining files that share cells
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A screen delivered as several files often repeats the same control cells in
each. :func:`crispyx.pp.concat_h5ad` concatenates the files on disk and keeps
one copy of every shared cell:

.. code-block:: python

   cx.pp.concat_h5ad(
       ["pilot_a.h5ad", "pilot_b.h5ad"], output_path="pilot.h5ad", label="source",
   )

Cells are matched by ``obs_names``. A barcode in more than one file must be
the same cell there -- the same expression over the output's genes -- or the
call raises; ``obs`` values that differ between the copies (such as QC
metrics computed per file) are warned about and the first file's are kept.
Pass ``shared_cells="error"`` to refuse any overlap instead of dropping it.
The result keeps the genes every file has (in the first file's order), ``X``
and the layers present in every file, the union of the ``obs`` columns, and
the ``obsm`` entries every file has in the same form (array, sparse or
DataFrame); ``label`` records each cell's source file (its stem, or its path
if two files share a stem).
Cell-cell graphs (``obsp``), ``varm``/``varp`` and ``.raw`` describe one file
and are not carried over; a warning lists what was dropped.

Some pipelines list only the genes detected in each sample. ``join="outer"``
keeps every file's genes instead, as zeros in the files that lack them (in
the order first seen, each with the ``var`` values of the first file that has
it); it costs no extra pass, since zeros are not stored.

.. _compress-h5ad:

Compressing results
~~~~~~~~~~~~~~~~~~~

crispyx writes every ``.h5ad`` uncompressed, so the next step can stream it
at full speed. To shrink a file you are keeping -- for archiving, sharing, or
a data deposit -- re-encode it losslessly with :func:`crispyx.compress_h5ad`:

.. code-block:: python

   cx.compress_h5ad("screen_normalized.h5ad", "screen_normalized.gz.h5ad")
   cx.compress_h5ad(path, path, overwrite=True)  # in place, after verification

Every large numeric dataset (``X`` in any layout, layers, obsm/varm/obsp,
dataframe columns, ``uns`` arrays) is rewritten with HDF5's built-in gzip and
shuffle filters; groups, dtypes, shapes, sparse layout and attributes are
unchanged, and ``verify=True`` (the default) compares every byte before the
destination is put in place. Any HDF5 reader opens the result without plugins
(anndata/scanpy, R, ``h5ls``). The copy is independent of AnnData, so it
applies to any ``.h5ad``, including ones not written by crispyx. Chunks are
compressed on ``n_jobs`` threads (every core by default), and memory stays
bounded regardless of file size.

Typical ratios are ~0.15-0.3 for single-cell matrices (counts or
log-normalized) and ~0.55-0.75 for dense effect and DE matrices, whose
mantissas are close to random. crispyx streams a compressed input with its
chunks inflated on a thread pool, several times faster than h5py's own
single-threaded decoding, but still slower than an uncompressed read from
the page cache: keep the files you are about to stream repeatedly
uncompressed on fast local disks, and compress what you archive or ship. On
HDD or network storage the smaller file often reads faster.

.. _messaging-and-verbosity:

Messaging and verbosity
-----------------------

``verbose`` defaults to ``True`` (equivalent to ``1``) across crispyx, so a
first-time call already reports what it did without any extra argument.
Pass ``verbose=False`` (or ``0``) to silence it completely. A handful of
differential-expression functions (``cx.t_test``, ``cx.nb_glm_test``,
``cx.wilcoxon_test``) additionally accept ``verbose=2`` for a per-
perturbation progress line; every other function currently stops at level 1.

crispyx separates feedback into three channels with different visibility
rules:

- **Prints** (``[cx] {name}: {message}``) -- gated on ``verbose``, this is
  what most calls produce: what file is being read, what was inferred
  (control label, an auto-picked chunk size, the QC in-memory/streaming
  strategy), how many rows survived filtering, and what was written.
- **Warnings** (``warnings.warn``, prefixed ``"{context}: "``) -- always
  visible regardless of ``verbose``, since they flag something worth a
  second look: low disk space, an unusually large write, filtering that
  dropped most of the data, missing grouping/batch values, or groups with
  no usable statistics. Silence them the standard Python way
  (``warnings.filterwarnings``) if needed, not via ``verbose``.
- **Logger messages** (``logger.debug``/``logger.info``) -- invisible
  unless you configure logging yourself; this is where lower-level,
  developer-oriented detail goes (e.g. the exact QC strategy heuristic
  inputs), duplicating what the ``verbose`` print already told you in
  plainer language.

A run with the defaults touches most of this in one pass, for example
:func:`crispyx.pb.aggregate`:

.. code-block:: text

   [cx] pb.aggregate: chunk_size=4096 (auto)
   [cx] pb.aggregate: estimated disk usage: 0.8 GB (812.3 GB free)
   [cx] pb.aggregate: 18 perturbations × 2000 genes
   [cx] pb.aggregate: Saving → screen_cx_pseudobulk_mean_log1p.h5ad

Coverage added beyond the basic Reading/Saving/Done triad:

.. list-table::
   :header-rows: 1

   * - Feedback
     - Where
   * - Filtering counts + aggressive-filter warning (kept/total, warns
       below 50% retained)
     - :func:`crispyx.pp.filter_cells`, :func:`crispyx.pp.filter_genes`,
       :func:`crispyx.pp.filter_perturbations`, :func:`crispyx.pp.qc_summary`
   * - Progress bars (``tqdm``, degrade to a no-op without it)
     - CSC/CSR conversion, ``cx.pb.aggregate``, ``cx.tl.batch_process``, QC
       streaming passes, plus the pre-existing DE loops
   * - Auto-picked chunk size / strategy
     - Every function that calls ``calculate_optimal_chunk_size`` (and
       siblings) internally
   * - Disk-usage confirmation alongside the unconditional warning
     - Every ``warn_if_disk_space_low`` call site with a ``verbose``
       parameter in scope

.. _auto-reload:

Auto-reload and re-run control
------------------------------

The DE functions, ``batch_process`` and the pseudo-bulk functions write their
results to an ``.h5ad`` file. A later call that would compute the same result
**loads and returns the saved file instead of rerunning the analysis**, making
notebook and script reruns instant:

.. code-block:: python

   # First call — runs the full analysis and writes data_cx_wilcoxon.h5ad
   result = cx.wilcoxon_test(
       "data.h5ad",
       perturbation_column="perturbation",
       verbose=True,
   )

   # Second call — reloads from disk in milliseconds
   result = cx.wilcoxon_test(
       "data.h5ad",
       perturbation_column="perturbation",
       verbose=True,
   )
   # [cx] Loading existing result: data_cx_wilcoxon.h5ad
   # [cx] Pass force=True to rerun the analysis.

Each output records in ``uns['crispyx']`` the input file (path, size and
modification time) and every argument that shapes the result. The file is
reused only when these match the call; otherwise it is recomputed and the
notice says why. Arguments that only change how a run is carried out
(``chunk_size``, ``memory_limit_gb``, ``n_jobs``, ``verbose``, ...) do not
invalidate it. Pass ``force=True`` to recompute regardless.

Resume and checkpointing
------------------------

``cx.t_test``, ``cx.wilcoxon_test``, ``cx.nb_glm_test`` and
``cx.tl.nb_offset_test`` resume an interrupted run by default: rerun the same call and the perturbations (or gene
chunks) it had finished are skipped. A checkpoint is used only when it comes
from the same crispyx version, input file and result-affecting arguments;
``n_jobs``, ``memory_limit_gb`` and other operational arguments may change, so a
run killed for memory can restart with a lower limit or more workers. Any other
checkpoint is discarded with a warning. ``resume=False`` or ``force=True``
starts over.

.. code-block:: python

   result = cx.nb_glm_test(
       "screen.h5ad",
       perturbation_column="perturbation",
       checkpoint_interval=10,  # save progress every 10 perturbations
   )

The checkpoint file ``<output>.progress.json`` is written atomically to prevent
corruption, and only after the results it lists are on the disk (``fsync``),
so a resume after a power loss, not only after a killed process, reads no
work that was lost.

``cx.tl.batch_process`` takes the same ``resume``/``checkpoint_interval``
parameters, with ``resume=False`` by default. Its unit of resumable progress is a *gene chunk* rather than a
perturbation, since a chunk's result depends on every group and batch having
been swept once, not on one group alone; if the checkpoint file is itself
missing, unreadable or written for another output (a run marks its output
and its checkpoints with one id), it falls back to scanning the (already
partially written) output file to detect the last completed chunk. Unlike
the DE tests, ``force=True`` with ``resume=True`` still continues an
unfinished output (it passes over a finished one only), so after changing a
reducer, start over with ``force=True`` and ``resume=False``.
