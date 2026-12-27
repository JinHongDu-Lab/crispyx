## Benchmark summary

- **Methods executed:** 15
- **Succeeded:** 14 (93.3% success rate)
- **Did not succeed:** 1
  - Timeouts: 1
- **Average runtime:** 409.199s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 3600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 19.43 | 4157.512 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 10.265 | 2999.496 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 4.285 | 3551.055 | 32255.0 | 23451.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 8.04 | 4350.426 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 85.825 | 607.04 | 183.0 | 23451.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 8.713 | 770.914 | 183.0 | 23451.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 23.155 | 1927.637 | 183.0 | 23451.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | timeout | 3605.105 |  |
| edger_de_glm_subset | success | 124.572 | 521.273 |
| pertpy_de_pydeseq2 | success | 1657.716 | 4469.68 |
| pertpy_de_pydeseq2_subset | success | 499.979 | 4109.695 |
| scanpy_de_t_test | success | 31.677 | 2187.164 |
| scanpy_de_wilcoxon | success | 46.334 | 2224.59 |

