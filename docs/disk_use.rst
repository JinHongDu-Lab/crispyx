.. _disk-use:

Disk use and drive wear
=======================

crispyx reads and writes files; it cannot damage a drive. On an SSD, writing
wears the flash a little, and that is the only physical effect; reading wears
it negligibly. A normal analysis uses a tiny share of a drive's rated
endurance: consumer NVMe drives are commonly rated for about 600 TB written
per TB of capacity, so writing 500 GB of outputs uses about 0.01% of an 8 TB
drive's rating. What adds up is sustained swapping, which can write tens of
GB an hour, and rebuilding large files again and again. Five habits keep
wear, and a full disk, out of the way:

1. **On a laptop, pass** ``memory_limit_gb`` **below the free memory**, for
   example 70% of RAM less what other programs hold; on a cluster, the job's
   ``--mem`` (:ref:`choose-memory-limit`).
2. **Keep data, outputs and** ``$TMPDIR`` **out of cloud-synced folders**
   (OneDrive, Dropbox, iCloud Drive). They upload every rewrite of a file and
   may lock one while crispyx writes it. A link from the synced project to a
   folder outside it keeps the project's paths.
3. **Point** ``$TMPDIR`` **at the drive that should take scratch writes**:
   node-local disk on a cluster, a large or external drive on a laptop.
   crispyx skips a RAM-backed ``tmpfs``, whose files count as memory.
4. **Keep 10–15% of the boot volume free.** macOS needs it for swap and
   snapshots, and a disk that fills fails a run part way through.
5. **Check a large run first**: :func:`crispyx.estimate_disk_usage` says how
   much a call will write, and where (:ref:`disk-space`).

Where crispyx writes
--------------------

Outputs
   To ``output_path``; without one, beside the input, named from it. A call
   whose output already exists, from the same input and parameters, reuses it
   rather than writing it again; ``force=True`` writes it anew.
Partial outputs
   An output is written under a hidden name beside its final one
   (``.<name>.<pid>-<host>.partial``, or a ``.<name>.resume`` folder for a
   DE result, which a resumed run continues) and renamed into place when
   complete, so a killed run never leaves half a file under the final name.
Scratch files
   ``.cx_<function>_<pid>-<host>_*`` in the temporary directory (``$TMPDIR``)
   when it is on disk with room, else beside the output; removed when the call
   ends, or fails.
What a killed run leaves
   A run killed outright (out of memory, a job's time limit) cannot remove its
   partial and scratch files. The next crispyx call that writes to the same
   folder removes them once they have gone a day untouched (a run touches
   what it holds every hour) and their process is gone, and says how many it
   removed and their size.

The steps that write most:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Step
     - Writes
   * - ``normalize_total_log1p``, ``qc_summary``
     - A matrix about the size of the input's (QC's, what it keeps).
   * - ``convert_to_csc`` / ``convert_to_csr``, ``sort_by_perturbation``
     - A copy of the whole file. Until you delete the source, the two need
       twice its size.
   * - ``wilcoxon_test`` and ``batch_process`` on a CSR file
     - A temporary CSC copy of ``X`` when re-reading the source would cost
       more (``format_mismatch_policy``), removed when the call ends.
   * - ``nb_glm_test`` and ``nb_offset_test`` on a large file whose
       perturbations are scattered
     - A copy sorted by perturbation beside the input
       (``<name>_sorted.h5ad``), which later runs reuse
       (:ref:`sorting <large-data-sorting>`).
   * - ``t_test``, ``wilcoxon_test``, ``nb_glm_test``
     - Perturbations × genes for each statistic they report: about 32
       bytes per perturbation and gene for ``t_test``, 36 for
       ``wilcoxon_test`` and 65 for ``nb_glm_test`` (81 with apeGLM), so
       13 GB for 10,000 perturbations × 20,000 genes. ``scanpy_format=True``
       adds 40-48 bytes for Scanpy's copy.

Swap
----

When the programs running need more memory than the machine has, the
operating system moves some of it to disk: swap, files on the boot SSD on
macOS. Sustained, it is the main way an analysis wears a laptop's drive, and
it slows everything down. Without ``memory_limit_gb`` a call budgets the
memory available less a reserve (a tenth of it, at least 1 GB), but other
programs can still grow during a long run. A pass that sees the system move
more than 1 GB of memory to swap warns, once a session: pass a lower
``memory_limit_gb``, or close what else is running.

On a cluster
------------

crispyx reads its data from disk instead of loading it into memory, so where
the files live matters as much as cores or memory. Clusters usually offer
several kinds of storage:

* **A parallel filesystem** (Lustre, GPFS, BeeGFS): large and fast for big
  sequential reads, slow for small random ones.
* **Node-local disk** (``$TMPDIR`` or ``/tmp`` on the compute node): fast for
  random access, but visible to one node only and usually wiped when the job
  ends.
* **Home and project directories**: often small, and not meant for heavy I/O.

Steps that stream a file chunk by chunk, such as QC, normalisation,
``residual_effects`` and pseudo-bulk, run well on a parallel filesystem.
Steps that read or write cells and genes in scattered order do not: sorting
cells (``sort_by_perturbation``), converting between CSR and CSC,
``nb_glm_test`` on a file not sorted by perturbation, and streaming a matrix
along the axis it is not stored by. For those, copy the input to node-local
disk, write outputs and temporary files there too (``output_path``,
``TMPDIR``), and copy the results back before the job ends:

.. code-block:: bash

   cp /parallel-fs/project/screen.h5ad "$TMPDIR"/
   python analysis.py --input "$TMPDIR/screen.h5ad" --output "$TMPDIR/results"
   cp -r "$TMPDIR/results" /parallel-fs/project/

Checking a drive's wear
-----------------------

A drive's SMART data says how much it has written and how much of its rated
endurance that is. With smartmontools installed (``brew install
smartmontools`` on macOS; packaged by most Linux distributions):

.. code-block:: bash

   smartctl -a disk0              # macOS
   sudo smartctl -a /dev/nvme0    # Linux; or: sudo nvme smart-log /dev/nvme0

Read ``Percentage Used`` (of the rated endurance) and ``Data Units Written``
(in units of 512,000 bytes).
