## Benchmark summary

- **Methods executed:** 15
- **Succeeded:** 14 (93.3% success rate)
- **Did not succeed:** 1
  - Timeouts: 1
- **Average runtime:** 2017.255s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 21600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 35.177 | 3988.527 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 16.562 | 2919.914 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 6.151 | 5765.477 | 65282.0 | 19568.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 10.783 | 7018.188 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 82.755 | 634.44 | 88.0 | 19568.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 9.045 | 674.996 | 88.0 | 19568.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 35.01 | 3318.266 | 88.0 | 19568.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | timeout | 21605.116 |  |
| edger_de_glm_subset | success | 2301.717 | 486.547 |
| pertpy_de_pydeseq2 | success | 4056.618 | 34516.152 |
| pertpy_de_pydeseq2_subset | success | 1812.622 | 38107.945 |
| scanpy_de_t_test | success | 21.451 | 3119.699 |
| scanpy_de_wilcoxon | success | 245.98 | 3126.516 |

