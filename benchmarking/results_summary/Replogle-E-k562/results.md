## Benchmark summary

- **Methods executed:** 16
- **Succeeded:** 14 (87.5% success rate)
- **Did not succeed:** 2
  - Timeouts: 1
  - Errors: 1
- **Average runtime:** 2007.132s
- **Notable issues:**
  - Other errors recorded:
    - Error: cannot allocate vector of size 4.8 Gb

    - Exceeded time limit of 21600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 81.615 | 2765.887 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 40.035 | 1865.355 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 22.355 | 25840.762 | 304114.0 | 8563.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 32.605 | 33611.891 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 591.876 | 858.97 | 1853.0 | 8563.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 31.059 | 989.648 | 1853.0 | 8563.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 159.053 | 19332.262 | 1853.0 | 8563.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | error | 2461.321 | 124182.953 |
| edger_de_glm_subset | success | 1015.456 | 410.672 |
| pertpy_de_pydeseq2 | timeout | 21605.105 |  |
| pertpy_de_pydeseq2_subset | success | 1440.51 | 22523.797 |
| scanpy_de_t_test | success | 146.094 | 14470.289 |
| scanpy_de_wilcoxon | success | 3715.224 | 14435.785 |
| scanpy_de_wilcoxon_subset | success | 677.255 | 1654.363 |

