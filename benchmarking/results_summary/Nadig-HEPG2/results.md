## Benchmark summary

- **Methods executed:** 15
- **Succeeded:** 13 (86.7% success rate)
- **Did not succeed:** 2
  - Timeouts: 2
- **Average runtime:** 3181.056s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 21600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 44.871 | 3169.844 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 24.352 | 2024.711 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 12.364 | 13952.473 | 142281.0 | 9624.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 19.502 | 18503.422 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 664.104 | 756.36 | 2160.0 | 9624.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 25.584 | 1075.547 | 2160.0 | 9624.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 92.011 | 9807.254 | 2160.0 | 9624.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | timeout | 21605.253 |  |
| edger_de_glm_subset | success | 495.953 | 413.555 |
| pertpy_de_pydeseq2 | timeout | 21605.104 |  |
| pertpy_de_pydeseq2_subset | success | 965.793 | 12025.531 |
| scanpy_de_t_test | success | 169.594 | 8724.422 |
| scanpy_de_wilcoxon | success | 1940.49 | 8731.887 |

