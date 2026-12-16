"""Compile crispyx's numba kernels before a timed benchmark run.

Runs the timed crispyx steps, built by ``create_benchmark_suite`` exactly as
for a real dataset, on a small synthetic screen in a temporary directory.
Every kernel those steps use is then compiled and cached beside crispyx's
source (numba ``cache=True``), so the timed run loads it instead of
compiling. Run it single-threaded (``NUMBA_NUM_THREADS=1``): compiling then
needs the least memory.

Usage (inside the benchmark container, from the repo root):
    NUMBA_NUM_THREADS=1 python -m benchmarking.tools.numba_warmup
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmarking.tools.generate_demo_dataset import write_demo_dataset
from benchmarking.tools.run_benchmarks import QCParams, create_benchmark_suite

# The crispyx steps slurm_retime_crispyx.sh times, in dependency order.
TIMED_STEPS = (
    "crispyx_qc_filtered",
    "crispyx_preprocess",
    "crispyx_pb_avg_log",
    "crispyx_pb_pseudobulk",
    "crispyx_de_t_test",
    "crispyx_de_wilcoxon",
    "crispyx_de_nb_glm",
)


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cx_numba_warmup_") as tmp:
        tmp = Path(tmp)
        data = write_demo_dataset(tmp / "warmup.h5ad", n_cells=2000, n_genes=300, perturbations=4)
        methods = create_benchmark_suite(
            data, tmp / "out", control_label="ctrl", qc_params=QCParams(), n_cores=1,
        )
        for name in TIMED_STEPS:
            methods[name].function(**methods[name].kwargs)
    print(f"Numba kernels of the timed crispyx steps compiled and cached ({time.perf_counter() - t0:.0f} s).")


if __name__ == "__main__":
    main()
