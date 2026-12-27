## Benchmark summary

- **Methods executed:** 21
- **Succeeded:** 16 (76.2% success rate)
- **Did not succeed:** 5
  - Timeouts: 1
  - Memory limit exceeded: 3
  - Errors: 1
- **Average runtime:** 7403.815s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 86400 seconds
    - MemoryError: Unable to allocate 158. GiB for an array with shape (36518, 1161864) and data type float32
    - MemoryError: Unable to allocate 44.5 GiB for an array with shape (5977580088,) and data type int64
    - MemoryError: Unable to allocate 66.4 GiB for an array with shape (537132, 33165) and data type float32
    - Worker process crashed (exitcode=2)

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 707.172 | 5156.766 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 306.83 | 3769.375 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 605.095 | 1541.434 | 1161864.0 | 33165.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | memory_limit | 66.844 | 120103.426 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 1159.329 | 931.16 | 444.0 | 33165.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 315.873 | 2360.93 | 50.0 | 33165.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 159.837 | 1330.824 | 444.0 | 33165.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 457.83 | 10870.25 | 50.0 | 33165.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 1074.631 | 46729.906 | 444.0 | 33165.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 718.026 | 10753.867 | 50.0 | 33165.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | memory_limit | 27.943 | 91719.594 |
| edger_de_glm_subset | error | 706.109 | 124203.965 |
| edger_de_glm_subset_ctrl | success | 43300.822 | 624.465 |
| pertpy_de_pydeseq2 | memory_limit | 333.207 | 123465.105 |
| pertpy_de_pydeseq2_subset_ctrl | success | 12864.041 | 148166.875 |
| scanpy_de_t_test | success | 358.173 | 101379.816 |
| scanpy_de_t_test_subset_ctrl | success | 30.067 | 8910.805 |
| scanpy_de_wilcoxon | timeout | 86405.044 |  |
| scanpy_de_wilcoxon_subset_ctrl | success | 5420.033 | 8907.91 |

