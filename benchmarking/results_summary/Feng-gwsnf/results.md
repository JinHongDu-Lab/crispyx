## Benchmark summary

- **Methods executed:** 20
- **Succeeded:** 17 (85.0% success rate)
- **Did not succeed:** 3
  - Timeouts: 1
  - Memory limit exceeded: 1
  - Errors: 1
- **Average runtime:** 4197.502s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 21600 seconds
    - MemoryError: Unable to allocate 16.8 GiB for an array with shape (2260821654,) and data type int64
    - Worker process crashed (exitcode=-6)

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 300.494 | 12331.465 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 138.783 | 7280.852 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 265.292 | 1570.5 | 393465.0 | 32373.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 113.154 | 104235.602 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 2857.004 | 805.06 | 4516.0 | 32373.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 90.448 | 873.11 | 50.0 | 32373.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 125.508 | 4340.641 | 4516.0 | 32373.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 150.015 | 3057.059 | 50.0 | 32373.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 471.906 | 20277.184 | 4516.0 | 32373.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 163.904 | 3067.574 | 50.0 | 32373.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | error | 45.744 | 90466.184 |
| edger_de_glm_subset_ctrl | success | 38474.815 | 592.332 |
| pertpy_de_pydeseq2 | memory_limit | 145.531 | 121844.59 |
| pertpy_de_pydeseq2_subset_ctrl | success | 12451.124 | 142717.09 |
| scanpy_de_t_test | success | 1178.624 | 54246.012 |
| scanpy_de_t_test_subset_ctrl | success | 21.218 | 2650.246 |
| scanpy_de_wilcoxon | timeout | 21605.104 |  |
| scanpy_de_wilcoxon_subset_ctrl | success | 5172.969 | 2729.445 |

