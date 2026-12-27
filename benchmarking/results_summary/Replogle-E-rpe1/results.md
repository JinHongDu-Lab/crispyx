## Benchmark summary

- **Methods executed:** 16
- **Succeeded:** 14 (87.5% success rate)
- **Did not succeed:** 2
  - Timeouts: 2
- **Average runtime:** 3283.897s
- **Notable issues:**
  - Other errors recorded:
    - Exceeded time limit of 21600 seconds

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 65.724 | 2964.812 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 32.722 | 1931.926 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 17.104 | 20134.836 | 244412.0 | 8749.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 27.055 | 26050.219 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 685.934 | 770.0 | 2155.0 | 8749.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 29.48 | 1030.418 | 2155.0 | 8749.0 | de/de_cx_t_test.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 136.246 | 15534.141 | 2155.0 | 8749.0 | de/de_cx_wilcoxon.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | timeout | 21605.104 |  |
| edger_de_glm_subset | success | 1107.111 | 409.852 |
| pertpy_de_pydeseq2 | timeout | 21605.104 |  |
| pertpy_de_pydeseq2_subset | success | 1668.72 | 24312.562 |
| scanpy_de_t_test | success | 163.805 | 11536.727 |
| scanpy_de_wilcoxon | success | 4588.338 | 11367.758 |
| scanpy_de_wilcoxon_subset | success | 735.512 | 1513.992 |

