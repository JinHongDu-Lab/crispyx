## Benchmark summary

- **Methods executed:** 20
- **Succeeded:** 17 (85.0% success rate)
- **Did not succeed:** 3
  - Timeouts: 1
  - Memory limit exceeded: 2
- **Average runtime:** 6142.193s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 86400 seconds
    - MemoryError: Unable to allocate 46.9 GiB for an array with shape (6289447209,) and data type int64
    - MemoryError: Unable to allocate 61.1 GiB for an array with shape (8248, 1989578) and data type float32

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 539.153 | 7058.203 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 258.971 | 4490.453 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 750.106 | 2675.238 | 1971608.0 | 8248.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | memory_limit | 79.537 | 126826.984 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 3671.795 | 1414.41 | 9326.0 | 8248.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 118.465 | 828.82 | 50.0 | 8248.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 206.686 | 2590.996 | 9326.0 | 8248.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 951.581 | 3077.727 | 50.0 | 8248.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 1032.422 | 48699.234 | 9326.0 | 8248.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 1001.663 | 3091.332 | 50.0 | 8248.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | memory_limit | 33.247 | 97050.531 |
| edger_de_glm_subset_ctrl | success | 3019.34 | 335.824 |
| pertpy_de_pydeseq2_subset_ctrl | success | 3094.155 | 39434.25 |
| scanpy_de_t_test | success | 1129.871 | 119405.773 |
| scanpy_de_t_test_subset_ctrl | success | 10.72 | 2131.312 |
| scanpy_de_wilcoxon | timeout | 86405.155 |  |
| scanpy_de_wilcoxon_subset | success | 18635.235 | 5474.047 |
| scanpy_de_wilcoxon_subset_ctrl | success | 1409.135 | 2220.199 |

