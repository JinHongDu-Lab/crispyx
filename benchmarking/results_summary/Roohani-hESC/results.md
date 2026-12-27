## Benchmark summary

- **Methods executed:** 21
- **Succeeded:** 16 (76.2% success rate)
- **Did not succeed:** 5
  - Timeouts: 1
  - Memory limit exceeded: 2
  - Errors: 2
- **Average runtime:** 10381.689s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 86400 seconds
    - MemoryError: Unable to allocate 3.79 GiB for an array with shape (1017527740,) and data type float32
    - MemoryError: Unable to allocate 32.0 GiB for an array with shape (4288967098,) and data type int64
    - PyDESeq2 failed for all 298 perturbations; first error: CHMP3: MemoryError: Unable to allocate 15.4 GiB for an array with shape (115694, 17851) and data type float64
    - Worker process crashed (exitcode=-6)

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 275.835 | 2547.156 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 152.558 | 1913.559 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 616.247 | 1933.93 | 490966.0 | 18055.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | memory_limit | 162.216 | 119281.742 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 1111.033 | 634.86 | 298.0 | 18055.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 496.666 | 3107.16 | 50.0 | 18055.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 109.726 | 1396.066 | 298.0 | 18055.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 737.368 | 16950.082 | 50.0 | 18055.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 631.367 | 34231.055 | 298.0 | 18055.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 890.288 | 17144.34 | 50.0 | 18055.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | error | 50.583 | 83731.469 |
| edger_de_glm_subset_ctrl | success | 21980.253 | 346.93 |
| pertpy_de_pydeseq2 | error | 37964.463 | 123127.715 |
| pertpy_de_pydeseq2_subset | memory_limit | 3214.889 | 240061.871 |
| pertpy_de_pydeseq2_subset_ctrl | success | 8034.406 | 93705.582 |
| scanpy_de_t_test | success | 222.486 | 70165.684 |
| scanpy_de_t_test_subset_ctrl | success | 39.678 | 14187.695 |
| scanpy_de_wilcoxon | timeout | 86405.105 |  |
| scanpy_de_wilcoxon_subset | success | 50274.969 | 36026.426 |
| scanpy_de_wilcoxon_subset_ctrl | success | 4302.996 | 14015.98 |

