## Benchmark summary

- **Methods executed:** 22
- **Succeeded:** 17 (77.3% success rate)
- **Did not succeed:** 5
  - Memory limit exceeded: 3
  - Errors: 2
- **Average runtime:** 10969.708s
- **Notable issues:**
  - Other errors recorded:
    - Error: cannot allocate vector of size 40.3 Gb

    - MemoryError: Unable to allocate 128. GiB for an array with shape (17152914017,) and data type int64
    - MemoryError: Unable to allocate 130. GiB for an array with shape (17414414157,) and data type int64
    - PyDESeq2 failed for all 50 perturbations; first error: ABCB9: MemoryError: Unable to allocate 43.4 GiB for an array with shape (165942, 35117) and data type float64

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 3432.684 | 36480.582 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 1787.972 | 19219.859 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 5859.124 | 2856.211 | 3359635.0 | 36326.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | memory_limit | 132.452 | 67312.234 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 13920.821 | 1747.0 | 16482.0 | 36326.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 181.02 | 1254.38 | 50.0 | 36326.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 624.499 | 12960.375 | 16482.0 | 36326.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 1262.98 | 4198.547 | 50.0 | 36326.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 4283.467 | 65709.254 | 16482.0 | 36326.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 1804.822 | 4264.348 | 50.0 | 36326.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm_subset | error | 3385.04 | 217660.973 |
| edger_de_glm_subset_ctrl | success | 76614.829 | 1117.699 |
| pertpy_de_pydeseq2_subset | error | 36621.653 | 473265.941 |
| pertpy_de_pydeseq2_subset_ctrl | success | 10343.238 | 147133.398 |
| scanpy_de_t_test | memory_limit | 37.152 | 66049.781 |
| scanpy_de_t_test_subset | success | 3677.889 | 21562.742 |
| scanpy_de_t_test_subset_ctrl | success | 20.737 | 3200.137 |
| scanpy_de_wilcoxon | memory_limit | 128.475 | 66044.207 |
| scanpy_de_wilcoxon_subset | success | 70574.233 | 21382.883 |
| scanpy_de_wilcoxon_subset_ctrl | success | 5286.545 | 3161.957 |

