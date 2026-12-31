"""Interrupted DE runs resume from their checkpoint and match an uninterrupted run."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx._core.checkpoint as cxm__core_checkpoint
import crispyx.de.driver as cxm_de_driver
import crispyx.de.glm as cxm_de_glm
import crispyx.de.nb_glm as cxm_de_nb_glm
import crispyx.de.nb_offset as cxm_de_nb_offset
import crispyx.de.result as cxm_de_result
import crispyx.de.t_test as cxm_de_t_test
import crispyx.de.wilcoxon as cxm_de_wilcoxon
import crispyx.plotting as cxm_plotting
from crispyx._core.checkpoint import ResumableRun


class Interrupted(Exception):
    """Stands in for the process being killed."""


@pytest.fixture(scope="module")
def screen(tmp_path_factory):
    """Counts and log-normalized copies of a small synthetic screen."""
    root = tmp_path_factory.mktemp("screen")
    rng = np.random.default_rng(0)
    n_genes = 60
    labels = np.array(["control"] * 200 + [f"P{i}" for i in range(6) for _ in range(60)])
    batch = rng.choice(["b1", "b2"], labels.size)
    mu = rng.gamma(0.8, 2.0, n_genes)
    effect = np.ones((7, n_genes))
    effect[1:, :20] = rng.lognormal(0, 0.8, (6, 20))
    group = np.array([0 if lab == "control" else int(lab[1:]) + 1 for lab in labels])
    counts = rng.negative_binomial(2, 2 / (2 + mu[None] * effect[group])).astype(np.float32)
    guide = [f"{lab}_{i % 3}" for i, lab in enumerate(labels)]
    obs = pd.DataFrame({"perturbation": labels, "batch": batch, "guide": guide},
                       index=[f"c{i}" for i in range(labels.size)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write(root / "counts.h5ad")
    norm = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4).astype(np.float32)
    ad.AnnData(sp.csr_matrix(norm), obs=obs, var=var).write(root / "norm.h5ad")
    return root


@pytest.fixture(scope="module")
def reference_of(screen, tmp_path_factory):
    """The uninterrupted result of each method, run once and read by every
    test that compares against it."""
    root = tmp_path_factory.mktemp("reference")
    done: dict[str, Path] = {}

    def get(method: str) -> Path:
        if method not in done:
            _run(method, screen, root / f"{method}.h5ad")
            done[method] = root / f"{method}.h5ad"
        return done[method]

    return get


@pytest.fixture(autouse=True)
def _no_garbage_collection(monkeypatch):
    """The Wilcoxon test collects garbage after each gene chunk, which is
    most of a run's time at this size and changes no value
    (``test_release_freed_memory.py`` covers the call itself)."""
    monkeypatch.setattr(cxm_de_wilcoxon, "release_freed_memory", lambda: None)


def _run(method, screen, out: Path, **kw):
    reference = "rest" if method.endswith("_rest") else "control"
    method = method.removesuffix("_rest")
    common = dict(perturbation_column="perturbation", control_label=reference, verbose=False, output_path=out)
    if method == "t_test":
        return cxm_de_t_test.t_test(screen / "norm.h5ad", n_jobs=1, checkpoint_interval=1, **common, **kw)
    if method == "nb_glm":
        return cxm_de_nb_glm.nb_glm_test(screen / "counts.h5ad", n_jobs=1, checkpoint_interval=1, **common, **kw)
    if method in ("nb_offset", "nb_offset_cluster"):
        cluster = {"cluster": "guide"} if method == "nb_offset_cluster" else {}
        return cxm_de_nb_offset.nb_offset_test(
            screen / "counts.h5ad", strata="batch", n_jobs=1, checkpoint_interval=1, **cluster, **common, **kw,
        )
    extra = {"batch_column": "batch"} if method == "wilcoxon_stratified" else {}
    return cxm_de_wilcoxon.wilcoxon_test(
        screen / "norm.h5ad", chunk_size=25, checkpoint_interval=1, **common, **extra, **kw,
    )


def _interrupt_after(monkeypatch, n_saves: int) -> None:
    """Kill the run right after its ``n_saves``-th checkpoint is on disk."""
    real_save = ResumableRun.save
    calls = {"n": 0}

    def save(self, **progress):
        real_save(self, **progress)
        calls["n"] += 1
        if calls["n"] == n_saves:
            raise Interrupted

    monkeypatch.setattr(ResumableRun, "save", save)


def _record_runs(monkeypatch) -> list[ResumableRun]:
    runs: list[ResumableRun] = []
    real_init = ResumableRun.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        runs.append(self)

    monkeypatch.setattr(ResumableRun, "__init__", init)
    return runs


def _dataset_keys(f: h5py.File, key: str) -> list[str]:
    """``key`` itself, or every dataset under it when it is a group.

    With pandas 3, AnnData writes string columns as ``nullable-string-array``
    groups (``values`` + ``mask``) rather than a single dataset.
    """
    if isinstance(f[key], h5py.Dataset):
        return [key]
    found: list[str] = []

    def collect(name: str, obj) -> None:
        if isinstance(obj, h5py.Dataset):
            found.append(f"{key}/{name}")

    f[key].visititems(collect)
    return found


def _assert_same_result(expected: Path, actual: Path) -> None:
    """Every stored value of the two DE results is bit-identical."""
    with h5py.File(expected, "r") as a, h5py.File(actual, "r") as b:
        tops = ["X"] + [f"layers/{k}" for k in a["layers"]] + [f"var/{k}" for k in a["var"]]
        keys = [key for top in tops for key in _dataset_keys(a, top)]
        assert sorted(a["layers"]) == sorted(b["layers"])
        for key in keys:
            x, y = a[key][()], b[key][()]
            assert x.dtype == y.dtype and x.shape == y.shape, key
            if x.dtype.kind == "O":  # variable-length strings
                assert x.tolist() == y.tolist(), key
            else:
                assert np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes(), key


def _resume_dir(out: Path) -> Path:
    return out.with_name(f".{out.name}.resume")


CASES = ["t_test", "nb_glm", "nb_offset", "nb_offset_cluster", "wilcoxon", "wilcoxon_stratified"]


@pytest.mark.parametrize("method", CASES + ["wilcoxon_rest", "t_test_rest"])
def test_interrupted_run_resumes_to_the_uninterrupted_result(screen, reference_of, tmp_path, monkeypatch, method):
    reference = reference_of(method)

    out = tmp_path / "result.h5ad"
    checkpoint = out.with_suffix(".progress.json")
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run(method, screen, out)
    # Nothing at the output path until the run is complete, so a later call
    # cannot mistake the partial result for a finished one.
    assert not out.exists()
    assert checkpoint.exists() and _resume_dir(out).is_dir()

    runs = _record_runs(monkeypatch)
    result = _run(method, screen, out)  # resume=True is the default
    assert runs[-1].resumed, "the run started over instead of resuming"
    _assert_same_result(reference, out)
    assert result.result_path == out
    assert not checkpoint.exists() and not _resume_dir(out).exists()


@pytest.mark.parametrize("method", ["nb_glm", "nb_offset"])
def test_a_resumed_result_records_the_sorted_copy_it_read_last(screen, tmp_path, monkeypatch, method):
    """The copy of a scattered input may be deleted and made again before the
    resume: ``shrink_lfc(method="full")`` finds the counts by the last one's
    size and modification time, and refused the first one's."""
    counts = tmp_path / "counts.h5ad"
    source = ad.read_h5ad(screen / "counts.h5ad")
    source[np.random.default_rng(1).permutation(source.n_obs)].write_h5ad(counts)
    monkeypatch.setattr(cxm_de_nb_glm, "needs_sorting_for_nbglm", lambda *args, **kwargs: True)
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run(method, tmp_path, out)
    (first,) = tmp_path.glob("*sorted*.h5ad")
    first.unlink()

    runs = _record_runs(monkeypatch)
    _run(method, tmp_path, out)
    assert runs[-1].resumed
    (copy,) = tmp_path.glob("*sorted*.h5ad")
    with h5py.File(out, "r") as f:
        assert cxm_de_result._recorded_counts_identity(f["uns"]) == cxm_de_result._size_and_mtime(copy)
        assert cxm_de_result._recorded_counts_path(f["uns"], out).samefile(copy)


@pytest.mark.parametrize("method", CASES)
def test_killed_while_finishing_leaves_no_output_and_resumes(screen, reference_of, tmp_path, monkeypatch, method):
    reference = reference_of(method)
    out = tmp_path / "result.h5ad"

    def failing_stamp(*args, **kwargs):
        raise Interrupted

    with monkeypatch.context() as m:
        m.setattr(cxm_de_driver, "write_stamp", failing_stamp)
        with pytest.raises(Interrupted):
            _run(method, screen, out)
    # A file with matching uns but missing values would be loaded as done.
    assert not out.exists()

    runs = _record_runs(monkeypatch)
    _run(method, screen, out, resume=True)
    assert runs[-1].resumed
    if method in ("t_test", "nb_glm"):
        assert len(runs[-1].progress["completed"]) == 6
    _assert_same_result(reference, out)


def test_changed_parameters_start_fresh(screen, tmp_path, monkeypatch):
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("t_test", screen, out)
    runs = _record_runs(monkeypatch)
    with pytest.warns(UserWarning, match="Not resuming .*argument 'min_pct_ctrl' differs"):
        _run("t_test", screen, out, resume=True, min_pct_ctrl=0.2)
    assert not runs[-1].resumed

    reference = tmp_path / "reference.h5ad"
    _run("t_test", screen, reference, min_pct_ctrl=0.2)
    _assert_same_result(reference, out)


def test_checkpoint_listing_an_argument_left_at_none_resumes(screen, tmp_path, monkeypatch, recwarn):
    """A checkpoint saved by a version with a since-removed ``None``-default
    argument (0.1.7's ``min_pct_both``) is the same call and resumes."""
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("t_test", screen, out)
    checkpoint = out.with_suffix(".progress.json")
    saved = json.loads(checkpoint.read_text())
    saved["fingerprint"]["params"]["min_pct_both"] = None
    checkpoint.write_text(json.dumps(saved))
    runs = _record_runs(monkeypatch)
    _run("t_test", screen, out, resume=True)
    assert runs[-1].resumed
    assert not [w for w in recwarn if "Not resuming" in str(w.message)]


@pytest.mark.parametrize("start_over", [{"resume": False}, {"force": True}])
def test_resume_false_or_force_discards_a_checkpoint(screen, tmp_path, monkeypatch, start_over):
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("wilcoxon", screen, out)
    runs = _record_runs(monkeypatch)
    _run("wilcoxon", screen, out, **start_over)
    assert not runs[-1].resumed
    assert not out.with_suffix(".progress.json").exists() and not _resume_dir(out).exists()


@pytest.mark.parametrize("call", [{}, {"resume": False}, {"force": True}], ids=["resume", "resume=False", "force"])
def test_a_work_file_another_process_holds_is_neither_resumed_into_nor_discarded(
    screen, tmp_path, monkeypatch, held_by_another_process, call,
):
    """A second run of a call on one output (a job submitted twice, say)
    raises while the first holds its work file, rather than discarding the
    first's work or resuming into it: either mixed the two runs' rows."""
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("wilcoxon", screen, out)
    checkpoint = out.with_suffix(".progress.json").read_bytes()
    work = _resume_dir(out) / "result.h5ad"
    with held_by_another_process(work), pytest.raises(BlockingIOError, match=r"result\.h5ad is held open by another"):
        _run("wilcoxon", screen, out, **call)
    assert out.with_suffix(".progress.json").read_bytes() == checkpoint and not out.exists()
    runs = _record_runs(monkeypatch)
    _run("wilcoxon", screen, out)
    assert runs[-1].resumed  # released, the first run's work is all there


def test_a_checkpoint_from_another_crispyx_version_starts_over(screen, tmp_path, monkeypatch):
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("t_test", screen, out)
    checkpoint = out.with_suffix(".progress.json")
    saved = json.loads(checkpoint.read_text())
    saved["fingerprint"]["crispyx"] = "0.0.1"
    checkpoint.write_text(json.dumps(saved))
    runs = _record_runs(monkeypatch)
    with pytest.warns(UserWarning, match="written by crispyx 0.0.1"):
        _run("t_test", screen, out)
    assert not runs[-1].resumed


def test_memory_and_chunking_changes_still_resume(screen, reference_of, tmp_path, monkeypatch):
    # Rerunning with a lower memory limit is the natural response to an OOM
    # kill; it must not throw the finished work away.
    reference = reference_of("t_test")
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run("t_test", screen, out)
    runs = _record_runs(monkeypatch)
    _run("t_test", screen, out, memory_limit_gb=1.0, cell_chunk_size=64)
    assert runs[-1].resumed
    # A different cell chunk sums in a different order, so rows fitted after
    # the resume may differ from the reference in the last bit.
    with h5py.File(reference, "r") as a, h5py.File(out, "r") as b:
        for key in ["X"] + [f"layers/{k}" for k in a["layers"]]:
            np.testing.assert_allclose(a[key][()], b[key][()], rtol=1e-5, atol=1e-5, err_msg=key)


@pytest.mark.parametrize("method", CASES)
def test_killed_after_writing_is_reused(screen, tmp_path, monkeypatch, method):
    """The output is stamped before it takes the output's name, so a kill
    while the result is being returned loses no work: the next call reuses
    the file, with its Scanpy structure."""
    out = tmp_path / "result.h5ad"

    def killed(*args, **kwargs):
        raise Interrupted

    with monkeypatch.context() as m:
        for module in (cxm_de_driver, cxm_de_t_test, cxm_de_wilcoxon, cxm_de_nb_glm, cxm_de_nb_offset):
            m.setattr(module, "RankGenesGroupsResult", killed)
        with pytest.raises(Interrupted):
            _run(method, screen, out, scanpy_format=True)
    assert not out.with_suffix(".progress.json").exists()
    runs = _record_runs(monkeypatch)
    result = _run(method, screen, out, scanpy_format=True)
    assert not runs, "the finished output was recomputed"
    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(f["uns/rank_genes_groups/full/scores"][()], np.asarray(result.statistics))


@pytest.mark.parametrize("method", CASES)
def test_resume_restarts_when_the_work_file_is_unreadable(screen, reference_of, tmp_path, monkeypatch, method):
    reference = reference_of(method)
    out = tmp_path / "result.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 1)
        with pytest.raises(Interrupted):
            _run(method, screen, out)
    (_resume_dir(out) / "result.h5ad").write_bytes(b"killed mid-write")
    runs = _record_runs(monkeypatch)
    _run(method, screen, out, resume=True)
    assert not runs[-1].resumed
    _assert_same_result(reference, out)


def test_a_checkpoint_follows_the_work_files_sync(screen, tmp_path, monkeypatch):
    """After a power loss a checkpoint must list only work on the disk:
    each save syncs the work file before writing the checkpoint."""
    from crispyx._core import checkpoint

    events: list[str] = []
    real_write = checkpoint._write_checkpoint_atomic
    monkeypatch.setattr(checkpoint.os, "fsync", lambda fd: events.append("sync"))
    monkeypatch.setattr(checkpoint, "_write_checkpoint_atomic",
                        lambda *args: (events.append("checkpoint"), real_write(*args)))
    _run("t_test", screen, tmp_path / "result.h5ad", resume=True)
    assert events and events == ["sync", "checkpoint"] * (len(events) // 2)


def test_t_test_checkpoints_once_a_batch_crosses_the_interval(screen, tmp_path, monkeypatch):
    # Batches of 4 never land on a multiple of 3 before the last one.
    saved: list[int] = []
    real_save = ResumableRun.save

    def save(self, **progress):
        saved.append(len(progress["completed"]))
        real_save(self, **progress)

    monkeypatch.setattr(ResumableRun, "save", save)
    monkeypatch.setattr(cxm_de_t_test, "_resolve_n_jobs", lambda n_jobs: 4)
    cxm_de_t_test.t_test(
        screen / "norm.h5ad", perturbation_column="perturbation", control_label="control",
        verbose=False, output_path=tmp_path / "result.h5ad", checkpoint_interval=3,
    )
    assert saved[0] == 4


def test_t_test_failed_perturbation_is_nan_not_significant(screen, tmp_path):
    out = tmp_path / "result.h5ad"
    result = _run("t_test", screen, out, perturbations=["P0", "absent"])
    row = result.groups.index("absent")
    assert np.isnan(result.pvalues[row]).all() and np.isnan(result.pvalues_adj[row]).all()
    assert np.isfinite(result.pvalues[1 - row]).any()


@pytest.mark.parametrize("method", ["t_test", "nb_glm", "wilcoxon"])
def test_result_reads_its_rows_from_the_output_file(screen, tmp_path, method):
    out = tmp_path / "result.h5ad"
    result = _run(method, screen, out)
    with h5py.File(out, "r") as f:
        z = f["layers/z_score"][()]
    np.testing.assert_array_equal(result.statistics[2], z[2])
    np.testing.assert_array_equal(np.asarray(result.statistics), z)
    np.testing.assert_array_equal(result.order[2], np.argsort(-np.where(np.isfinite(z[2]), np.abs(z[2]), -np.inf), kind="mergesort"))
    label = result.groups[2]
    np.testing.assert_array_equal(result[label].statistic, z[2])
    assert (result.u_statistics is None) is (method != "wilcoxon")


def test_t_test_rejects_a_bad_corr_method_before_reading(screen, tmp_path, monkeypatch):
    def read_backed(*args, **kwargs):
        raise AssertionError("read the data before validating corr_method")

    monkeypatch.setattr(cxm_de_t_test, "read_backed", read_backed)
    with pytest.raises(ValueError, match="corr_method"):
        _run("t_test", screen, tmp_path / "result.h5ad", corr_method="bh")


def test_fingerprint_tells_array_arguments_apart(screen):
    from crispyx._core.checkpoint import run_fingerprint

    sf = pd.Series(np.linspace(0.5, 2.0, 1000))
    nudged = sf.copy()
    nudged.iloc[500] += 1e-9  # hidden by a truncated, rounded repr
    fp = lambda v: run_fingerprint(screen / "norm.h5ad", size_factors=v)
    assert fp(sf) == fp(sf.copy())
    assert fp(sf) != fp(nudged)
    assert fp(sf.to_numpy()) != fp(nudged.to_numpy())
    assert len(str(fp(np.ones(2_000_000)))) < 1000  # a digest, not the vector


@pytest.mark.parametrize(
    "n_perturbations, requested, expected",
    [(50, None, 1), (500, None, 10), (5000, None, 50), (500, 3, 3), (500, 0, 1)],
)
def test_checkpoint_interval(n_perturbations, requested, expected):
    from crispyx._core.checkpoint import _get_checkpoint_interval

    assert _get_checkpoint_interval(n_perturbations, requested) == expected


@pytest.mark.parametrize("in_memory", [True, False], ids=["small-in-memory", "large-from-file"])
def test_result_reads_a_replaced_output_afresh(screen, tmp_path, monkeypatch, in_memory):
    """Whether a result keeps its matrices in memory (small) or reads the
    file per access (large), it reads what the same call wrote again, and
    raises where another call's result took the file: its groups are not
    that one's."""
    monkeypatch.setattr(cxm_de_result, "_IN_MEMORY_LAYER_FRACTION", 1.0 if in_memory else 0.0)
    out = tmp_path / "result.h5ad"
    first = _run("t_test", screen, out)
    before = first.pvalues[0]
    _run("t_test", screen, out, force=True)
    with h5py.File(out, "r+") as f:
        f["layers/pvalue"][0] = 0.5
    np.testing.assert_array_equal(first.pvalues[0], np.full(before.shape, 0.5))
    second = _run("t_test", screen, out, perturbations=["P3", "P4"])  # rewrites out, another row 0
    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(second.pvalues[0], f["layers/pvalue"][0])
    for read in (lambda: first.pvalues[0], lambda: np.asarray(first.pvalues), lambda: first[first.groups[0]],
                 lambda: cxm_plotting.rank_genes_groups_df(first, "P3")):
        with pytest.raises(RuntimeError, match="now holds the result of another call"):
            read()


def test_a_result_reads_its_own_file_after_the_working_directory_changes(screen, tmp_path, monkeypatch):
    """With another project's file of the same name in the new folder; and
    its path keeps the caller's shape where that names the file."""
    results = {}
    for project, perturbation in (("a", "P1"), ("b", "P3")):
        (tmp_path / project).mkdir()
        monkeypatch.chdir(tmp_path / project)
        results[project] = _run("t_test", screen, "out.h5ad", perturbations=[perturbation])
    assert results["b"].path == results["b"].result.path == Path("out.h5ad")
    first, held = results["a"], pickle.loads(pickle.dumps(results["a"]))
    truth = ad.read_h5ad(tmp_path / "a" / "out.h5ad")
    for result in (first, held):
        assert result.path == tmp_path / "a" / "out.h5ad"
        np.testing.assert_array_equal(result.pvalues[0], truth.layers["pvalue"][0])
    assert list(first.result.obs_names) == list(first.result.to_memory().obs_names) == ["P1"]


@pytest.mark.parametrize("in_memory", [True, False], ids=["small-in-memory", "large-from-file"])
def test_a_used_result_leaves_its_file_writable(screen, tmp_path, monkeypatch, in_memory):
    """A result holds no handle on its file between reads, so the file can
    be opened for writing (HDF5 refuses while the process holds it open)."""
    monkeypatch.setattr(cxm_de_result, "_IN_MEMORY_LAYER_FRACTION", 1.0 if in_memory else 0.0)
    out = tmp_path / "result.h5ad"
    result = _run("t_test", screen, out)
    _ = result.pvalues[0], result[result.groups[1]].statistic, np.asarray(result.order)
    with h5py.File(out, "r+") as f:
        f["uns"].attrs["note"] = "edited"


@pytest.mark.parametrize("module, step, method, options", [
    (cxm_de_glm, "_structured_nb_irls", "nb_glm", {"covariates": ["batch"]}),
    (cxm_de_nb_offset, "_fit_offset_group", "nb_offset", {}),
])
def test_an_interrupt_in_compiled_code_stops_the_run(screen, tmp_path, monkeypatch, module, step, method, options):
    """Ctrl-C there comes out as a SystemError it caused: no failed
    perturbation, whose row of NaN a finished result would keep."""
    def interrupted(*args, **kwargs):
        raise SystemError("returned a result with an exception set") from KeyboardInterrupt()

    with monkeypatch.context() as m:
        m.setattr(module, step, interrupted)
        with pytest.raises(KeyboardInterrupt):
            _run(method, screen, tmp_path / "out.h5ad", **options)
    assert not (tmp_path / "out.h5ad").exists()
    result = _run(method, screen, tmp_path / "out.h5ad", **options)
    assert np.isfinite(result.pvalues[0]).any()


@pytest.mark.parametrize("method", ["wilcoxon", "wilcoxon_stratified"])
def test_wilcoxon_writes_column_blocks_and_resumes_in_them(screen, reference_of, tmp_path, monkeypatch, method):
    """The result is chunked in column blocks matching the gene-chunk writes,
    with and without page eviction; the values do not depend on the chunk
    shape, and a run resumes in the same layout."""
    reference = reference_of(method)
    with h5py.File(reference, "r") as f:
        assert f["X"].chunks[1] == 25  # the gene chunk width _run passes

    from crispyx._core import budget as _memory
    from crispyx._core import checkpoint as _checkpoint

    monkeypatch.setattr(_memory, "_exceeds_job_headroom", lambda nbytes: True)  # evict, as in a Slurm job
    monkeypatch.setattr(_checkpoint, "_COLUMN_BLOCK_CHUNK_BYTES", 25 * 8 * 4)  # 4 rows x 25 genes
    out = tmp_path / "small_chunks.h5ad"
    with monkeypatch.context() as m:
        _interrupt_after(m, 2)
        with pytest.raises(Interrupted):
            _run(method, screen, out)
    runs = _record_runs(monkeypatch)
    _run(method, screen, out, resume=True)
    assert runs[-1].resumed
    with h5py.File(out, "r") as f:
        assert f["X"].chunks == (4, 25) and f["layers/pvalue"].chunks == (4, 25)
    _assert_same_result(reference, out)


def test_row_blocks_cover_whole_chunk_bands():
    blocks = list(cxm__core_checkpoint._row_blocks(1000, 1 << 18, chunk_rows=7))  # 16 rows a block before rounding
    assert all(b.start % 7 == 0 for b in blocks)
    assert blocks[0].stop - blocks[0].start == 14
    assert blocks[-1].stop == 1000 and sum(b.stop - b.start for b in blocks) == 1000
