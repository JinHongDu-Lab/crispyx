## Benchmark summary

- **Methods executed:** 15
- **Succeeded:** 14 (93.3% success rate)
- **Did not succeed:** 1
  - Timeouts: 1
- **Average runtime:** 346.335s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 3600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 12.477 | 4065.738 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 5.507 | 2965.887 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 2.924 | 1977.168 | 21071.0 | 22040.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 7.46 | 2272.836 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 45.411 | 639.14 | 97.0 | 22040.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 5.915 | 681.859 | 97.0 | 22040.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 11.131 | 1334.129 | 97.0 | 22040.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | timeout | 3605.105 |  |
| edger_de_glm_subset | success | 145.634 | 513.891 |
| pertpy_de_pydeseq2 | success | 860.949 | 4614.113 |
| pertpy_de_pydeseq2_subset | success | 439.571 | 4368.148 |
| scanpy_de_t_test | success | 21.941 | 1333.941 |
| scanpy_de_wilcoxon | success | 26.167 | 1342.457 |

