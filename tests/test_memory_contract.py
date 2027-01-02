"""The memory model as tests: each streaming function, run in a process of
its own with a budget of 200 MB on a screen whose counts take 320 MB dense,
grows by no more than the budget (5% over for the allocator's rounding).

Measured as the peak resident size less the size before the call, after a
first call on a small file has compiled the kernels, with the allocator
returning freed blocks to the system at once: macOS's default keeps them
resident for reuse (100 MB or more here), in its zone for blocks of 32 KB
to 8 MB whatever else is asked of it, as many as the timing of the frees
happens to leave, and glibc's moves its mmap threshold up after a free, so
either would add memory the call no longer holds. The peak is the probe's own: on Linux ``VmHWM``, restarted just
before the call, as ``ru_maxrss`` there also holds the peak of the pytest
process that started the probe; on macOS ``ru_maxrss``, the probe's
lifetime peak. Slow: deselect with ``-m "not slow"``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

pytestmark = pytest.mark.slow

PROBE = Path(__file__).with_name("_memory_probe.py")
BUDGET = 200e6


def _screen(path: Path, *, n_control: int, n_perturbations: int, cells: int, n_genes: int, log: bool, seed: int):
    """Counts (or their log-normalised values), CSR float32, cells sorted by
    perturbation; obs: perturbation, a two-level lane, a guide of 10 and a run
    of 40 that take turns in the file, and 32 plates one after the other."""
    rng = np.random.default_rng(seed)
    labels = np.array(["control"] * n_control + [f"P{i}" for i in range(n_perturbations) for _ in range(cells)])
    matrix = sp.random(labels.size, n_genes, density=0.1, format="csr", dtype=np.float32, random_state=rng)
    matrix.data = np.ceil(matrix.data * 6)
    if log:
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        matrix = sp.diags((1e4 / np.maximum(totals, 1)).astype(np.float32)) @ matrix
        matrix.data = np.log1p(matrix.data)
    obs = pd.DataFrame({"perturbation": labels, "lane": np.resize(["L1", "L2"], labels.size),
                        "guide": np.resize([f"g{i}" for i in range(10)], labels.size),
                        "run": np.resize([f"R{i}" for i in range(40)], labels.size),
                        "plate": [f"T{i * 32 // labels.size}" for i in range(labels.size)]},
                       index=[f"c{i}" for i in range(labels.size)])
    ad.AnnData(matrix.tocsr(), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])).write(path)
    return path


@pytest.fixture(scope="module")
def screens(tmp_path_factory):
    root = tmp_path_factory.mktemp("contract")
    files = {}
    for log in (False, True):
        kind = "norm" if log else "counts"
        files[kind] = _screen(root / f"{kind}.h5ad", n_control=10_000, n_perturbations=60, cells=500,
                              n_genes=2_000, log=log, seed=1)
        files[f"small_{kind}"] = _screen(root / f"small_{kind}.h5ad", n_control=200, n_perturbations=3, cells=50,
                                         n_genes=50, log=log, seed=2)
    return files


COMMON = dict(perturbation_column="perturbation", control_label="control")
CASES = {
    "wilcoxon_test": ("norm", "wilcoxon_test", dict(COMMON, chunk_size=None)),
    "t_test": ("norm", "t_test", dict(COMMON, n_jobs=1)),
    "nb_offset_test, strata": ("counts", "tl.nb_offset_test", dict(COMMON, strata="lane", n_jobs=1)),
    "nb_offset_test, covariates": ("counts", "tl.nb_offset_test", dict(COMMON, covariates=["lane"], n_jobs=1)),
    # one perturbation: the budget leaves 64-gene blocks, so each fit is slow
    "nb_glm_test, covariates": ("counts", "nb_glm_test",
                                dict(COMMON, covariates=["lane"], n_jobs=1, perturbations=["P0"])),
    "pb.aggregate": ("counts", "pb.aggregate", dict(groupby="perturbation", method="sum")),
    "convert_to_csc": ("counts", "pp.convert_to_csc", {}),
    # the counts go through a scratch file, sorted by batch: as in the file already, or not
    "scrub_multiplets, sorted": ("counts", "pp.scrub_multiplets", dict(batch_key="plate", guide_column="guide", inplace=False)),
    "scrub_multiplets, mixed": ("counts", "pp.scrub_multiplets", dict(batch_key="run", guide_column="perturbation", inplace=False)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_call_grows_by_no_more_than_its_budget(screens, tmp_path, case):
    kind, function, kwargs = CASES[case]
    args = dict(function=function, kwargs=kwargs, data=str(screens[kind]), warmup=str(screens[f"small_{kind}"]),
                output=str(tmp_path / "out.h5ad"), budget_bytes=BUDGET)
    env = dict(os.environ, MallocSpaceEfficient="1", MallocMediumZone="0",  # macOS
               MALLOC_MMAP_THRESHOLD_="131072", MALLOC_TRIM_THRESHOLD_="131072")  # glibc
    run = subprocess.run([sys.executable, str(PROBE), json.dumps(args)], capture_output=True, text=True, env=env,
                         timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    measured = json.loads(run.stdout.strip().splitlines()[-1])
    grown = measured["peak"] - measured["before"]
    print(f"{case}: grew {grown / 1e6:.0f} MB within a budget of {measured['budget'] / 1e6:.0f} MB")
    assert grown <= 1.05 * measured["budget"], \
        f"{case} grew {grown / 1e6:.0f} MB, from {measured['before'] / 1e6:.0f} MB to {measured['peak'] / 1e6:.0f} MB"
