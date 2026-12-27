## Benchmark summary

- **Methods executed:** 16
- **Succeeded:** 14 (87.5% success rate)
- **Did not succeed:** 2
  - Timeouts: 1
  - Errors: 1
- **Average runtime:** 2120.163s
- **Notable issues:**
  - Other errors recorded:
    - Error: cannot allocate vector of size 8.7 Gb

    - Exceeded time limit of 21600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 69.566 | 2762.094 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 34.799 | 1748.41 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 18.668 | 21211.223 | 259086.0 | 8882.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 27.608 | 28202.875 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 748.135 | 688.25 | 2168.0 | 8882.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 30.237 | 1020.883 | 2168.0 | 8882.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 145.655 | 16239.469 | 2168.0 | 8882.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | error | 2389.351 | 118033.781 |
| edger_de_glm_subset | success | 1276.208 | 408.562 |
| pertpy_de_pydeseq2 | timeout | 21605.024 |  |
| pertpy_de_pydeseq2_subset | success | 1634.851 | 26216.391 |
| scanpy_de_t_test | success | 162.608 | 12138.242 |
| scanpy_de_wilcoxon | success | 4960.361 | 12165.824 |
| scanpy_de_wilcoxon_subset | success | 744.107 | 1689.445 |

