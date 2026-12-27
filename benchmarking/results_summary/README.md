# Benchmark result summaries (2026-12-27)

Summary files of the benchmark runs, one folder per dataset (17 datasets). Full outputs (DE tables,
QC-filtered and preprocessed files) are not in git; they live on a Slurm-based HPC cluster and a Linux server.

- Timing: every method on an exclusive AMD EPYC 7542 node (32 cores), one method at a time, within the
  dataset's limits (128 GB of memory; 1, 6, 9 or 24 h per method, by dataset size). crispyx 0.3.0 for all
  seven steps (QC, preprocessing, the two pseudo-bulk steps, t-test, Wilcoxon and NB-GLM; NB-GLM on the
  perturbation-sorted QC-filtered counts). The reference methods (Scanpy, PyDESeq2, edgeR) run on the full
  data and are given the job's 32 cores, as crispyx is; they are the performance rows.
- Files: each method reads and writes on the node's local SSD, except where its files do not fit there:
  Huang-HCT116's QC and Huang-HEK293T's six steps before NB-GLM ran on the cluster's shared file system.
- A method that exceeded a limit keeps that run's status (timeout, memory_limit) and time. Where R or Python
  failed to allocate memory before the limit was reached (edgeR; PyDESeq2 on Roohani-hESC), the status is
  error. Scanpy's QC on Feng-ts and Replogle-GW-k562 reads "memory_limit (rerun: no limits)": the extra
  columns give the time and peak memory of an untimed rerun on a large-memory node (EPYC 7742, 16 cores),
  whose output the QC comparison uses.
- Accuracy: every method on the same 50 seeded perturbations per dataset. Datasets with more than
  20,000 control cells are scored on 20,000 seeded controls for every method (`_subset_ctrl` runs);
  smaller controls are used in full. NB-GLM references share crispyx's library-size size factors and
  mean floor. Each accuracy row records its control (full / capped) and role (primary / supplementary).
  In top-k overlaps, genes tied at rank k are taken by larger |effect size| (p-value overlaps), then by
  gene name.

Files per dataset: `benchmark_report.md` (report), `benchmark_performance.csv`, `benchmark_accuracy.csv`,
`benchmark_accuracy_reruns.csv`, overlap heatmaps, `results.md` / `results.csv` / `summary.json`
(run summary), `.accuracy_subset.json` and `.accuracy_perturbations.json` (the accuracy subset).
