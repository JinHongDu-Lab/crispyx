## Benchmark summary

- **Methods executed:** 21
- **Succeeded:** 17 (81.0% success rate)
- **Did not succeed:** 4
  - Timeouts: 1
  - Memory limit exceeded: 1
  - Errors: 2
- **Average runtime:** 4495.558s
- **Notable issues:**
  - Other errors recorded:
    - Error: cannot allocate vector of size 52.4 Gb

    - Exceeded time limit of 32400 seconds
    - MemoryError: Unable to allocate 4.90 GiB for an array with shape (1315451992,) and data type int32
    - Worker process crashed (exitcode=-6)

## Preprocessing

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | cells_kept | genes_kept | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_pb_avg_log | Average log-normalised expression per perturbation | success | 241.304 | 7381.879 |  |  | preprocessing/pb_avg_log_cx_normalized_effects.h5ad |
| crispyx_pb_pseudobulk | Pseudo-bulk log fold-change per perturbation | success | 111.68 | 4796.211 |  |  | preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad |
| crispyx_qc_filtered | Streaming quality control filters | success | 224.343 | 1420.543 | 320706.0 | 31772.0 | preprocessing/crispyx_qc_filtered.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| scanpy_qc_filtered | success | 65.315 | 59244.172 |


## Differential Expression

### crispyx Methods

| method | description | status | runtime_seconds | peak_memory_mb | groups | genes | result_path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| crispyx_de_nb_glm | NB-GLM base fitting (no shrinkage) | success | 1222.958 | 770.3 | 2031.0 | 31772.0 | de/crispyx_de_nb_glm.h5ad |
| crispyx_de_nb_glm_subset_ctrl | NB-GLM base fitting (no shrinkage) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 142.408 | 877.98 | 50.0 | 31772.0 | de/crispyx_de_nb_glm_subset_ctrl.h5ad |
| crispyx_de_t_test | t-test differential expression test | success | 80.769 | 2168.809 | 2031.0 | 31772.0 | de/de_cx_t_test.h5ad |
| crispyx_de_t_test_subset_ctrl | t-test differential expression test [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 63.928 | 2624.574 | 50.0 | 31772.0 | de/de_cx_t_test_subset_ctrl.h5ad |
| crispyx_de_wilcoxon | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) | success | 353.554 | 18164.227 | 2031.0 | 31772.0 | de/de_cx_wilcoxon.h5ad |
| crispyx_de_wilcoxon_subset_ctrl | Wilcoxon DE with CSR→CSC conversion (conversion + DE timed together) [accuracy rerun: 50 seeded perturbations, 20,000 control cells] | success | 126.319 | 2862.211 | 50.0 | 31772.0 | de/de_cx_wilcoxon_subset_ctrl.h5ad |


### Reference Comparisons

| method | status | runtime_seconds | peak_memory_mb |
| --- | --- | --- | --- |
| edger_de_glm | error | 36.364 | 60276.789 |
| edger_de_glm_subset | error | 3044.489 | 230258.285 |
| edger_de_glm_subset_ctrl | success | 38982.814 | 472.156 |
| pertpy_de_pydeseq2 | memory_limit | 130.113 | 124429.211 |
| pertpy_de_pydeseq2_subset_ctrl | success | 11234.13 | 140820.984 |
| scanpy_de_t_test | success | 516.829 | 26949.125 |
| scanpy_de_t_test_subset_ctrl | success | 37.851 | 2946.773 |
| scanpy_de_wilcoxon | timeout | 32405.017 |  |
| scanpy_de_wilcoxon_subset_ctrl | success | 5250.688 | 2983.426 |

