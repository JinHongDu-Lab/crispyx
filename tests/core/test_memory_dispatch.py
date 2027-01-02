"""Memory-driven sizing: chunk widths and ``memory_limit_gb``.

The heuristics are checked against their documented contract plus one table
of the benchmark datasets they were tuned on; the end-to-end test checks that
whatever chunking ``memory_limit_gb`` selects, the DE result is the same.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx._core.budget import _resolve_memory_limit_bytes
from crispyx.io.stream import calculate_optimal_gene_chunk_size, calculate_wilcoxon_chunk_size

# Benchmark dataset shapes: (name, n_groups, n_genes, n_cells)
DATASETS = [
    ("Adamson_subset",         2,  11_630,     1_716),
    ("Adamson",               91,  32_738,    65_337),
    ("Frangieh",             248,  23_712,   218_331),
    ("Tian-crispra",         100,  33_538,    21_193),
    ("Tian-crispri",         184,  33_538,    32_300),
    ("Feng-gwsf",          2_254,  36_518,   322_746),
    ("Feng-gwsnf",         4_955,  36_518,   396_458),
    ("Feng-ts",              444,  36_518, 1_161_864),
    ("Huang-HCT116",      18_293,  36_601, 3_409_169),
    ("Huang-HEK293T",     18_311,  38_606, 4_534_299),
]
_IDS = [d[0] for d in DATASETS]


@pytest.mark.parametrize("limit_gb", [0.5, 128])
def test_explicit_memory_limit_is_used_as_given(limit_gb):
    """Less what the process holds, here nothing (conftest; see test_cgroup_memory_budget)."""
    assert _resolve_memory_limit_bytes(limit_gb) == limit_gb * 1e9


def test_detected_memory_limit_is_positive():
    assert _resolve_memory_limit_bytes(None) > 0


@pytest.mark.parametrize("available_gb, budget_gb", [(100.0, 90.0), (5.0, 4.0), (1.5, 0.75)])
def test_the_default_budget_leaves_a_reserve(monkeypatch, available_gb, budget_gb):
    """Without memory_limit_gb a call takes the detected memory less a tenth
    of it, at least 1 GB but never more than half, for everything else."""
    from crispyx._core import budget

    monkeypatch.setattr(budget, "_detected_available_bytes", lambda: available_gb * 1e9)
    assert _resolve_memory_limit_bytes(None) == pytest.approx(budget_gb * 1e9)
    assert budget._given_limit_bytes(None) == pytest.approx(budget_gb * 1e9)


@pytest.mark.parametrize("name, n_groups, n_genes, n_cells", DATASETS, ids=_IDS)
def test_gene_chunk_size_is_bounded_and_capped_by_cell_count(name, n_groups, n_genes, n_cells):
    """Hard caps by cell count apply below 32 GB; at 128 GB the memory formula
    decides, and never gives a smaller chunk than the capped one."""
    low = calculate_optimal_gene_chunk_size(n_cells, n_genes, n_groups=n_groups, available_memory_gb=16)
    high = calculate_optimal_gene_chunk_size(n_cells, n_genes, n_groups=n_groups, available_memory_gb=128)
    cap = 32 if n_cells > 1_000_000 else 64 if n_cells > 500_000 else 128 if n_cells > 300_000 else 512
    assert 32 <= low <= cap
    assert 32 <= high <= 512
    if n_groups > 2000:
        assert high <= 384
    if n_cells > 300_000:
        assert high >= low


@pytest.mark.parametrize(
    "n_obs, n_vars, n_groups, expected",
    [(10_000, 5_000, 50, 512), (1_161_864, 33_165, 444, range(32, 512))],
    ids=["small-hits-max", "Feng-ts-budget-capped"],
)
def test_gene_chunk_size_per_chunk_budget(n_obs, n_vars, n_groups, expected):
    chunk = calculate_optimal_gene_chunk_size(n_obs, n_vars, n_groups=n_groups, available_memory_gb=128.0)
    assert chunk == expected if isinstance(expected, int) else chunk in expected


@pytest.mark.parametrize(
    "n_obs, n_vars, memory_gb, low, high",
    [
        (21_071, 22_040, 128, 4096, 4096),       # small: hits max_chunk
        (393_465, 32_373, 128, 3001, 4096),      # Feng-gwsnf
        (1_161_864, 33_165, 128, 1001, 4096),    # Feng-ts
        (1_970_000, 8_248, 128, 701, 4096),      # Replogle-GW
        (393_465, 32_373, 16, 32, 999),          # Feng-gwsnf on a small node
    ],
    ids=["small", "Feng-gwsnf", "Feng-ts", "Replogle-GW", "Feng-gwsnf-16GB"],
)
def test_wilcoxon_chunk_size(n_obs, n_vars, memory_gb, low, high):
    assert low <= calculate_wilcoxon_chunk_size(n_obs, n_vars, available_memory_gb=memory_gb) <= high


@pytest.mark.parametrize("name, n_groups, n_genes, n_cells", DATASETS, ids=_IDS)
def test_wilcoxon_chunk_fits_its_budget_with_every_group(name, n_groups, n_genes, n_cells):
    """One chunk -- its cells and every group's results for its genes -- fits
    15% of the budget, however many groups there are."""
    chunk = calculate_wilcoxon_chunk_size(n_cells, n_genes, n_groups=n_groups, available_memory_gb=128)
    assert chunk == 32 or chunk * (n_cells * 12 + n_groups * 128) <= 0.15 * 128e9


def test_wilcoxon_auto_chunk_takes_the_limit_as_given(monkeypatch):
    """The gene chunk is part of a Wilcoxon checkpoint's identity: under an
    explicit limit it moves neither with what the process held once crispyx
    was imported nor with what the job holds, so a resubmitted job resolves
    the chunk its checkpoint counts in. The job's whole allocation caps it."""
    from crispyx._core import budget
    from crispyx.de.wilcoxon import _wilcoxon_budget

    def auto_chunk(footprint: float, cgroups: list) -> int:
        monkeypatch.setattr(budget, "_baseline_bytes", lambda: footprint)
        monkeypatch.setattr(budget, "_cgroup_limits", lambda: iter(cgroups))  # (ceiling, working set)
        return _wilcoxon_budget(1_161_864, 33_165, 2_268, chunk_size=None, memory_limit_gb=128, name="wilcoxon_test")[1]

    def sized_from(memory_gb: float) -> int:
        return calculate_wilcoxon_chunk_size(1_161_864, 33_165, n_groups=2_268, available_memory_gb=memory_gb)

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert auto_chunk(0, []) == sized_from(128) == 1349
    assert auto_chunk(0.4e9, []) == 1349  # was 1344
    assert auto_chunk(0, [(200e9, 100e9)]) == 1349  # a job holding 100 of its 200 GB; was 1053
    assert auto_chunk(0, [(64e9, 0)]) == sized_from(64)


def test_wilcoxon_auto_chunk_is_chosen_again_when_the_job_holds_too_much(monkeypatch):
    """A job holding so much of its allocation that the chunk the limit
    gives would not fit: the chunk is chosen again from what is free, as
    PCA's is, down to the smallest."""
    from crispyx._core import budget
    from crispyx.de.wilcoxon import _wilcoxon_budget
    from crispyx.io.stream import wilcoxon_gene_bytes

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(budget, "_baseline_bytes", lambda: 0.5e9)
    monkeypatch.setattr(budget, "_cgroup_limits", lambda: iter([(200e9, 190e9)]))  # 10 GB free
    held, chunk = _wilcoxon_budget(1_161_864, 33_165, 2_268, chunk_size=None, memory_limit_gb=128,
                                   name="wilcoxon_test")
    assert chunk == calculate_wilcoxon_chunk_size(1_161_864, 33_165, n_groups=2_268, available_memory_gb=10)
    assert chunk * wilcoxon_gene_bytes(1_161_864, 2_268) <= 10e9 and held.left >= 0
    monkeypatch.setattr(budget, "_cgroup_limits", lambda: iter([(200e9, 200e9 - 0.1e9)]))  # 100 MB free
    assert _wilcoxon_budget(1_161_864, 33_165, 2_268, chunk_size=None, memory_limit_gb=128,
                            name="wilcoxon_test")[1] == 32


@pytest.fixture(scope="module")
def log_screen(tmp_path_factory):
    rng = np.random.default_rng(42)
    labels = ["control"] * 30 + [f"pert_{i}" for i in range(3) for _ in range(10)]
    counts = rng.poisson(2, size=(len(labels), 20)).astype(np.float32)
    X = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 1e4)
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(len(labels))])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(20)])
    path = tmp_path_factory.mktemp("memory") / "norm.h5ad"
    ad.AnnData(sp.csr_matrix(X), obs=obs, var=var).write(path)
    return path


@pytest.mark.parametrize("fn", [cx.wilcoxon_test, cx.t_test], ids=["wilcoxon", "t_test"])
def test_memory_limit_does_not_change_the_result(log_screen, tmp_path, fn):
    """A tiny limit (10 KB, room for t_test's 1.6 KB of sums) forces the
    smallest chunks; the numbers must not move."""
    results = [
        fn(log_screen, perturbation_column="perturbation", control_label="control",
           output_path=tmp_path / f"{i}.h5ad", memory_limit_gb=limit, verbose=False)
        for i, limit in enumerate([128, None, 1e-5])
    ]
    for other in results[1:]:
        assert other.groups == results[0].groups
        for field in ("statistics", "pvalues", "pvalues_adj", "logfoldchanges", "auc", "mean_difference"):
            if getattr(results[0], field) is None:
                assert getattr(other, field) is None
                continue
            np.testing.assert_allclose(getattr(other, field), getattr(results[0], field), atol=1e-10, err_msg=field)


def test_t_test_sizes_its_cell_chunk_from_what_its_sums_leave(log_screen, tmp_path, monkeypatch):
    """t_test holds each group's sums, squares and expressing cells (20 bytes
    a group and gene) for the run: its cell chunk is sized from what they
    leave of the budget, and sums the budget cannot hold raise before any
    is allocated."""
    import crispyx.de.t_test as cxm_de_t_test
    from crispyx._core import budget

    monkeypatch.setattr(budget, "_cgroup_limits", lambda: iter([]))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    sized_from = []
    chunk_size = cxm_de_t_test.calculate_optimal_chunk_size

    def sized(*args, available_memory_gb):
        sized_from.append(available_memory_gb * 1e9)
        return chunk_size(*args, available_memory_gb=available_memory_gb)

    monkeypatch.setattr(cxm_de_t_test, "calculate_optimal_chunk_size", sized)
    kwargs = dict(perturbation_column="perturbation", control_label="control", verbose=False)
    cx.t_test(log_screen, output_path=tmp_path / "fits.h5ad", memory_limit_gb=1e-5, **kwargs)
    assert sized_from == [pytest.approx(1e4 - 20 * 4 * 20)]  # the control and three perturbations, 20 genes
    with pytest.raises(MemoryError, match=r"t_test: the sums of 4 groups x 20 genes, held for the run, need "
                                          r"1\.6 KB, more than the memory budget of 1\.0 KB: raise memory_limit_gb"):
        cx.t_test(log_screen, output_path=tmp_path / "over.h5ad", memory_limit_gb=1e-6, **kwargs)


def test_numba_threads_are_set_and_restored():
    """``_numba_threads`` runs numba on the CPUs ``n_jobs`` asks for, at most
    ``NUMBA_NUM_THREADS``, and restores the count, also after an error."""
    import numba

    from crispyx._core.budget import _numba_threads, _resolve_n_jobs

    before = numba.get_num_threads()
    with _numba_threads(1) as threads:
        assert threads == 1 == numba.get_num_threads()
    assert numba.get_num_threads() == before
    with pytest.raises(RuntimeError, match="inside"):
        with _numba_threads(10**6) as threads:
            assert threads == min(_resolve_n_jobs(None), numba.config.NUMBA_NUM_THREADS) == numba.get_num_threads()
            raise RuntimeError("inside")
    assert numba.get_num_threads() == before
