"""Tests for the generic streaming batch-statistics API."""

from __future__ import annotations

import errno
import json
import os
import warnings
from dataclasses import replace
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.effects.batch as cxm_effects_batch
import crispyx.io.backed as cxm_io_backed
import crispyx.io.convert as cxm_io_convert
import crispyx.io.stream as cxm_io_stream
from crispyx._core.checkpoint import (
    _find_last_completed_gene_chunk,
    _has_datasets,
    _pack_bool_matrix,
    _unpack_bool_matrix,
    read_stamp,
)
from crispyx.io.convert import convert_to_csc

#: What a call says of an output another process holds open.
HELD = r"out\.h5ad is held open by another process"


def _write_data(tmp_path: Path, *, sparse: bool = True) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    batches: list[str] = []
    for batch_index, batch in enumerate(("b1", "b2", "b3")):
        for group_index, group in enumerate(("ctrl", "A", "B")):
            n = 5 + batch_index + group_index
            values = rng.normal(
                loc=3 * batch_index + group_index,
                scale=0.5 + batch_index + 0.25 * group_index,
                size=(n, 7),
            )
            rows.extend(values)
            labels.extend([group] * n)
            batches.extend([batch] * n)
    X = np.asarray(rows, dtype=np.float64)
    matrix = sp.csr_matrix(X) if sparse else X
    obs = pd.DataFrame(
        {"perturbation": labels, "batch": batches},
        index=[f"cell_{i}" for i in range(X.shape[0])],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(X.shape[1])])
    path = tmp_path / ("sparse.h5ad" if sparse else "dense.h5ad")
    ad.AnnData(matrix, obs=obs, var=var).write(path)
    return path, X, np.asarray(labels), np.asarray(batches)


def _moment_reducer() -> cx.BatchReducer:
    def initialize(width):
        return {"n": 0, "mean": np.zeros(width), "m2": np.zeros(width)}

    def update(state, block):
        # Blocks arrive in the stored matrix's dtype and their shape is an
        # implementation detail, so accumulate in float64 -- see BatchReducer.
        block = np.asarray(block, dtype=np.float64)
        n_b = block.shape[0]
        if n_b == 0:
            return None
        mean_b = block.mean(axis=0)
        m2_b = np.square(block - mean_b).sum(axis=0)
        if state["n"] == 0:
            state["n"] = n_b
            state["mean"][:] = mean_b
            state["m2"][:] = m2_b
            return None
        total = state["n"] + n_b
        delta = mean_b - state["mean"]
        state["m2"] += m2_b + delta * delta * state["n"] * n_b / total
        state["mean"] += delta * n_b / total
        state["n"] = total

    def finalize(state):
        return cx.BatchStatistic(
            np.sqrt(state["m2"] / (state["n"] - 1)),
            state["n"],
        )

    def compare(group_state, reference_state):
        n_g, n_r = group_state["n"], reference_state["n"]
        weight = n_g * n_r / (n_g + n_r)
        return cx.BatchStatistic(
            group_state["mean"] - reference_state["mean"],
            weight,
        )

    return cx.BatchReducer(initialize, update, finalize, compare)


def _read_result(result: cx.AnnData) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    backed = result.backed
    return (
        np.asarray(backed.X[:]),
        np.asarray(backed.layers["weight_sum"][:]),
        backed.obs.copy(),
        dict(backed.uns),
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_weighted_batch_std_matches_reference_and_streams(tmp_path, sparse):
    path, X, labels, batches = _write_data(tmp_path, sparse=sparse)
    result = cx.tl.batch_process(
        path,
        _moment_reducer(),
        groupby="perturbation",
        batch_column="batch",
        mode="group",
        statistic_name="std",
        chunk_size=2,
        cell_chunk_size=3,
        output_path=tmp_path / f"std_{sparse}.h5ad",
        force=True,
    )
    actual, weights, obs, uns = _read_result(result)

    expected = []
    expected_weight = []
    for group in ("ctrl", "A", "B"):
        values = []
        counts = []
        for batch in ("b1", "b2", "b3"):
            subset = X[(labels == group) & (batches == batch)]
            values.append(subset.std(axis=0, ddof=1))
            counts.append(subset.shape[0])
        expected.append(np.average(values, axis=0, weights=counts))
        expected_weight.append(np.full(X.shape[1], sum(counts)))

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weights, expected_weight)
    assert obs["n_batches_used"].tolist() == [3, 3, 3]
    assert uns["statistic_name"] == "std"
    assert uns["perturbation_column"] == "perturbation"
    assert uns["stratified_n_batches"] == 3


def test_comparison_mode_infers_reference_and_uses_custom_weight(tmp_path):
    path, X, labels, batches = _write_data(tmp_path)
    result = cx.batch_process(
        path,
        _moment_reducer(),
        perturbation_column="perturbation",
        batch_column="batch",
        mode="comparison",
        statistic_name="mean_difference",
        perturbations=["B", "A"],
        chunk_size=3,
        cell_chunk_size=4,
        output_path=tmp_path / "comparison.h5ad",
        force=True,
    )
    actual, weights, obs, uns = _read_result(result)
    expected = []
    expected_weights = []
    for group in ("B", "A"):
        contrasts, harmonic = [], []
        for batch in ("b1", "b2", "b3"):
            group_values = X[(labels == group) & (batches == batch)]
            ctrl_values = X[(labels == "ctrl") & (batches == batch)]
            contrasts.append(group_values.mean(0) - ctrl_values.mean(0))
            harmonic.append(
                group_values.shape[0] * ctrl_values.shape[0]
                / (group_values.shape[0] + ctrl_values.shape[0])
            )
        expected.append(np.average(contrasts, axis=0, weights=harmonic))
        expected_weights.append(np.full(X.shape[1], sum(harmonic)))

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weights, expected_weights)
    assert obs.index.tolist() == ["B", "A"]
    assert uns["control_label"] == "ctrl"


def test_alias_conflicts_match_de_conventions(tmp_path):
    path, *_ = _write_data(tmp_path)
    reducer = _moment_reducer()
    with pytest.raises(TypeError, match="perturbation_column.*groupby"):
        cx.batch_process(
            path,
            reducer,
            perturbation_column="perturbation",
            groupby="perturbation",
            batch_column="batch",
            statistic_name="std",
        )
    with pytest.raises(TypeError, match="control_label.*reference"):
        cx.batch_process(
            path,
            reducer,
            groupby="perturbation",
            control_label="ctrl",
            reference="ctrl",
            batch_column="batch",
            mode="comparison",
            statistic_name="difference",
        )


def test_no_shared_batch_is_nan_with_diagnostics(tmp_path):
    X = np.arange(24, dtype=float).reshape(6, 4)
    obs = pd.DataFrame(
        {
            "perturbation": ["ctrl"] * 3 + ["A"] * 3,
            "batch": ["b1"] * 3 + ["b2"] * 3,
        },
        index=[f"c{i}" for i in range(6)],
    )
    path = tmp_path / "unshared.h5ad"
    ad.AnnData(X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(4)])).write(path)
    with pytest.warns(UserWarning, match="no usable batch statistics"):
        result = cx.tl.batch_process(
            path,
            _moment_reducer(),
            groupby="perturbation",
            reference="ctrl",
            batch_column="batch",
            mode="comparison",
            statistic_name="difference",
            chunk_size=2,
            cell_chunk_size=2,
            output_path=tmp_path / "unshared_result.h5ad",
            force=True,
        )
    values, weights, obs_result, uns = _read_result(result)
    assert np.isnan(values).all()
    assert np.equal(weights, 0).all()
    assert obs_result["n_batches_used"].tolist() == [0]
    assert uns["stratified_n_untestable_perturbations"] == 1


def test_gene_wise_weights_and_bare_vector(tmp_path):
    path, *_ = _write_data(tmp_path)

    def initialize(width):
        return np.zeros(width), 0

    def update(state, block):
        total, count = state
        return total + block.sum(0), count + block.shape[0]

    def finalize(state):
        total, count = state
        means = total / count
        weights = np.arange(1, means.size + 1, dtype=float)
        return cx.BatchStatistic(means, weights)

    weighted = cx.BatchReducer(initialize, update, finalize)
    result = cx.batch_process(
        path,
        weighted,
        groupby="perturbation",
        perturbations=["A"],
        batch_column="batch",
        statistic_name="weighted_mean",
        chunk_size=7,
        cell_chunk_size=5,
        output_path=tmp_path / "weighted.h5ad",
        force=True,
    )
    _, weights, _, _ = _read_result(result)
    np.testing.assert_allclose(weights[0], 3 * np.arange(1, 8))

    bare = cx.BatchReducer(initialize, update, lambda state: state[0] / state[1])
    result = cx.batch_process(
        path,
        bare,
        groupby="perturbation",
        perturbations=["A"],
        batch_column="batch",
        statistic_name="equal_mean",
        output_path=tmp_path / "bare.h5ad",
        chunk_size=7,
        cell_chunk_size=5,
        force=True,
    )
    _, weights, _, _ = _read_result(result)
    np.testing.assert_allclose(weights, 3)


def test_invalid_reducer_output_and_weights(tmp_path):
    path, *_ = _write_data(tmp_path)

    bad_shape = cx.BatchReducer(lambda width: None, lambda state, block: None, lambda state: [1])
    with pytest.raises(ValueError, match="must have shape"):
        cx.batch_process(
            path,
            bad_shape,
            groupby="perturbation",
            perturbations=["A"],
            batch_column="batch",
            statistic_name="bad",
            chunk_size=2,
            output_path=tmp_path / "bad_shape.h5ad",
            force=True,
        )

    bad_weight = cx.BatchReducer(
        lambda width: width,
        lambda state, block: None,
        lambda width: cx.BatchStatistic(np.zeros(width), -1),
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        cx.batch_process(
            path,
            bad_weight,
            groupby="perturbation",
            perturbations=["A"],
            batch_column="batch",
            statistic_name="bad_weight",
            chunk_size=2,
            output_path=tmp_path / "bad_weight.h5ad",
            force=True,
        )


def test_missing_batch_labels_are_excluded_and_callback_errors_have_context(tmp_path):
    path, *_ = _write_data(tmp_path)
    adata = ad.read_h5ad(path)
    adata.obs["batch"] = adata.obs["batch"].astype(object)
    # A cell of A, which the call uses (a cell outside the groups is not reported).
    adata.obs.iloc[5, adata.obs.columns.get_loc("batch")] = None
    adata.write(path)
    with pytest.warns(UserWarning, match="1 cells have a missing 'batch'"):
        result = cx.batch_process(
            path,
            _moment_reducer(),
            groupby="perturbation",
            perturbations=["A"],
            batch_column="batch",
            statistic_name="std_missing",
            output_path=tmp_path / "missing.h5ad",
            force=True,
        )
    result.close()

    failing = cx.BatchReducer(
        lambda width: np.zeros(width),
        lambda state, block: (_ for _ in ()).throw(RuntimeError("boom")),
        lambda state: state,
    )
    with pytest.warns(UserWarning, match="missing 'batch'"):
        with pytest.raises(RuntimeError, match="group 'A', batch 'b1'"):
            cx.batch_process(
                path,
                failing,
                groupby="perturbation",
                perturbations=["A"],
                batch_column="batch",
                statistic_name="failing",
                output_path=tmp_path / "failing.h5ad",
                force=True,
            )


@pytest.mark.parametrize("mode", ["group", "comparison"])
def test_non_reducer_raises_type_error_in_both_modes(tmp_path, mode):
    path, *_ = _write_data(tmp_path)
    with pytest.raises(TypeError, match="reducer must be a BatchReducer instance"):
        cx.batch_process(
            path,
            object(),
            groupby="perturbation",
            batch_column="batch",
            mode=mode,
            statistic_name="std",
            output_path=tmp_path / "not_a_reducer.h5ad",
        )


def test_warns_when_disk_space_low(tmp_path, monkeypatch):
    """A near-full disk should warn but not block batch_process from completing."""
    import shutil
    import types

    path, *_ = _write_data(tmp_path)
    monkeypatch.setattr(
        shutil, "disk_usage",
        lambda p: types.SimpleNamespace(total=1000, used=999, free=1),
    )
    with pytest.warns(UserWarning, match="tl.batch_process"):
        result = cx.batch_process(
            path,
            _moment_reducer(),
            groupby="perturbation",
            batch_column="batch",
            statistic_name="std_low_disk",
            output_path=tmp_path / "low_disk.h5ad",
        )
    assert result.backed.n_obs > 0


def _crashing_reducer(crash_after_updates: int) -> cx.BatchReducer:
    """A moment reducer whose update() raises after a fixed call count.

    With cell_chunk_size larger than any (group, batch) cell count, each
    (group, batch) pair triggers exactly one update() call per gene chunk --
    so this deterministically fails partway through a specific gene chunk.
    """
    base = _moment_reducer()
    counter = {"n": 0}

    def update(state, block):
        counter["n"] += 1
        if counter["n"] > crash_after_updates:
            raise RuntimeError("simulated crash")
        return base.update(state, block)

    return replace(base, update=update)


def test_resume_after_interruption_matches_uninterrupted_run(tmp_path):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(
        groupby="perturbation",
        batch_column="batch",
        statistic_name="std",
        chunk_size=2,         # 7 genes -> 4 gene chunks (2, 2, 2, 1)
        cell_chunk_size=100,  # >= total n_obs (63): one cell chunk, one update() per pair
        force=True,
    )

    reference = cx.batch_process(
        path, _moment_reducer(), output_path=tmp_path / "reference.h5ad", **kwargs,
    )
    reference_values = np.asarray(reference.backed.X[:]).copy()
    reference.close()

    output_path = tmp_path / "resumable.h5ad"
    # 3 groups x 3 batches = 9 update() calls per gene chunk; crash partway
    # through the 3rd gene chunk (after chunks 0 and 1 fully complete).
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, **kwargs,
        )
    checkpoint_path = output_path.with_suffix(".progress.json")
    assert checkpoint_path.exists()
    checkpoint = json.loads(checkpoint_path.read_text())
    assert checkpoint["last_gene_chunk"] == 1

    resumed = cx.batch_process(
        path, _moment_reducer(), output_path=output_path, resume=True, **kwargs,
    )
    resumed_values = np.asarray(resumed.backed.X[:]).copy()
    resumed.close()

    np.testing.assert_allclose(resumed_values, reference_values)
    assert not checkpoint_path.exists()  # cleaned up on successful completion


def test_resume_and_reuse_checks_leave_output_layers_on_disk(tmp_path, monkeypatch):
    """The checks on an existing output read its uns and shape only: anndata's
    backed mode would load every layer, each as large as the result."""
    path, *_ = _write_data(tmp_path)
    output_path = tmp_path / "resumable.h5ad"
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std",
                  cell_chunk_size=100)
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, chunk_size=2, force=True, **kwargs,
        )

    read_h5ad = ad.read_h5ad

    def no_backed_read(filename, backed=None, **kw):
        assert not backed, f"anndata backed read of {filename}"
        return read_h5ad(filename, backed=backed, **kw)

    monkeypatch.setattr(ad, "read_h5ad", no_backed_read)
    # The stored chunk width, the completion marker and the resume match.
    cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True, **kwargs).close()
    # A finished output, reused.
    cx.batch_process(path, _moment_reducer(), output_path=output_path, **kwargs).close()


def test_resume_falls_back_to_scanning_output_when_checkpoint_corrupted(tmp_path):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(
        groupby="perturbation",
        batch_column="batch",
        statistic_name="std",
        chunk_size=2,
        cell_chunk_size=100,
        force=True,
    )
    reference = cx.batch_process(
        path, _moment_reducer(), output_path=tmp_path / "reference2.h5ad", **kwargs,
    )
    reference_values = np.asarray(reference.backed.X[:]).copy()
    reference.close()

    output_path = tmp_path / "resumable_corrupt.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, **kwargs,
        )
    checkpoint_path = output_path.with_suffix(".progress.json")
    assert checkpoint_path.exists()
    checkpoint_path.write_text("{not valid json")  # simulate corruption

    with pytest.warns(UserWarning, match="rerun with force=True and resume=False for an exact recount"):
        resumed = cx.batch_process(
            path, _moment_reducer(), output_path=output_path, resume=True, **kwargs,
        )
    resumed_values = np.asarray(resumed.backed.X[:]).copy()
    resumed.close()

    np.testing.assert_allclose(resumed_values, reference_values)


def test_resume_skips_already_completed_gene_chunks(tmp_path):
    """A resume must not redo work for chunks the checkpoint says are done.

    Regression test for a bug where `_read_checkpoint` required DE's
    "completed"/"total" schema keys, which `batch_process`'s checkpoint
    never has -- every resume silently fell through to a full restart. A
    full run of this dataset calls update() 9 (group, batch) pairs x 4 gene
    chunks = 36 times; only the last 2 chunks (18 calls) should remain
    after chunks 0-1 are already checkpointed as complete.
    """
    path, *_ = _write_data(tmp_path)
    kwargs = dict(
        groupby="perturbation",
        batch_column="batch",
        statistic_name="std",
        chunk_size=2,
        cell_chunk_size=100,
        force=True,
    )
    output_path = tmp_path / "resumable_count.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, **kwargs,
        )
    checkpoint_path = output_path.with_suffix(".progress.json")
    checkpoint = json.loads(checkpoint_path.read_text())
    assert checkpoint["last_gene_chunk"] == 1

    base = _moment_reducer()
    counter = {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    cx.batch_process(
        path, replace(base, update=counting_update),
        output_path=output_path, resume=True, **kwargs,
    )
    assert counter["n"] == 9 * 2


@pytest.mark.parametrize("target", ["a file", "nothing"])
def test_a_link_at_the_output_is_filled_through_and_measured_there(tmp_path, monkeypatch, target):
    """The run fills its output in place, so that a killed one can resume,
    through a link at its path; its disk check, and the estimate, measure
    where the link points."""
    import shutil

    path, *_ = _write_data(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    named = elsewhere / "out.h5ad"
    if target == "a file":
        named.write_bytes(path.read_bytes())  # no result of this call
    link = tmp_path / "out.h5ad"
    try:
        link.symlink_to(named)
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")
    measured = []
    real_disk_usage = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda place: (measured.append(Path(place).resolve()), real_disk_usage(place))[1])
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cx.batch_process(path, _moment_reducer(), output_path=link, **kwargs).close()
    overwritten = [w for w in caught if "exists but cannot be reused" in str(w.message)]
    assert len(overwritten) == (target == "a file")  # the file the link names is overwritten, and it says so
    assert link.is_symlink() and "n_batches_used" in ad.read_h5ad(named).obs
    assert any(elsewhere.resolve() in (place, *place.parents) for place in measured)
    measured.clear()
    estimate = cx.estimate_disk_usage("batch_process", path, perturbation_column="perturbation",
                                      batch_column="batch", output_path=link)["output"]
    assert estimate.free_bytes is not None and estimate.path == tmp_path  # shown as the folder, as every output
    assert measured and all(elsewhere.resolve() in (place, *place.parents) for place in measured)


def test_a_moved_output_linked_back_resumes_through_the_link(tmp_path):
    """An unfinished output moved to another volume and linked back is
    resumed exactly through the link, with the checkpoint beside it; while
    that volume is not there (its folder gone, or left empty as a mount
    point is) the run is refused, with nothing written and the checkpoint
    kept."""
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std",
                  chunk_size=2, cell_chunk_size=100)
    reference = cx.batch_process(path, _moment_reducer(), output_path=tmp_path / "reference.h5ad", **kwargs)
    expected = np.asarray(reference.backed.X[:]).copy(), np.asarray(reference.backed.obs["n_batches_used"])
    reference.close()
    output_path = tmp_path / "out.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), output_path=output_path, **kwargs)
    (tmp_path / "big").mkdir()
    os.replace(output_path, tmp_path / "big" / "out.h5ad")
    try:
        output_path.symlink_to(Path("big") / "out.h5ad")
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")
    checkpoint_path = output_path.with_suffix(".progress.json")
    before = checkpoint_path.read_bytes()
    os.replace(tmp_path / "big", tmp_path / "unmounted")
    with pytest.raises(FileNotFoundError, match=r"is a link \(to big"):  # as the link reads
        cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True, **kwargs)
    (tmp_path / "big").mkdir()  # the mount point, left empty
    with pytest.raises(FileNotFoundError, match=r"is a link \(to big.out\.h5ad\) to no file"):
        cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True, **kwargs)
    assert checkpoint_path.read_bytes() == before and not any((tmp_path / "big").iterdir())
    (tmp_path / "big").rmdir()
    os.replace(tmp_path / "unmounted", tmp_path / "big")
    base, counter = _moment_reducer(), {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    resumed = cx.batch_process(path, replace(base, update=counting_update), output_path=output_path,
                               resume=True, **kwargs)
    np.testing.assert_allclose(np.asarray(resumed.backed.X[:]), expected[0])
    np.testing.assert_array_equal(np.asarray(resumed.backed.obs["n_batches_used"]), expected[1])
    resumed.close()
    assert counter["n"] == 9 * 2 and output_path.is_symlink() and not checkpoint_path.exists()


def test_resume_refuses_a_loop_of_links_at_its_output(tmp_path):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std",
                  chunk_size=2, cell_chunk_size=100)
    output_path = tmp_path / "out.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), output_path=output_path, **kwargs)
    output_path.unlink()
    try:
        output_path.symlink_to("loop.h5ad")
        (tmp_path / "loop.h5ad").symlink_to("out.h5ad")
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")
    checkpoint_path = output_path.with_suffix(".progress.json")
    before = checkpoint_path.read_bytes()
    with pytest.raises(FileNotFoundError, match=r"is a link \(to loop\.h5ad\) to no file"):
        cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True, **kwargs)
    assert checkpoint_path.read_bytes() == before


def _move_mtime(path):
    """Mark *path* as changed since a run read it."""
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))


def _stored_chunk_size(output_path):
    with h5py.File(output_path, "r") as f:
        return int(np.asarray(f["uns/chunk_size"][()]).item())


@pytest.mark.parametrize("left", ["killed in its first chunk", "finished from an input since changed"])
def test_a_resume_that_starts_over_is_sized_by_its_own_budget(tmp_path, left):
    """Only a resume keeps to the width of the output it continues: one that
    starts over takes the width this call's memory budget gives."""
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100)
    output_path = tmp_path / "out.h5ad"
    if left == "killed in its first chunk":
        with pytest.raises(RuntimeError, match="Reducer failed"):
            cx.batch_process(path, _crashing_reducer(crash_after_updates=3), output_path=output_path,
                             chunk_size=2, **common)
    else:
        cx.batch_process(path, _moment_reducer(), output_path=output_path, chunk_size=2, **common).close()
        _move_mtime(path)
    assert _stored_chunk_size(output_path) == 2
    reference = cx.batch_process(path, _moment_reducer(), output_path=tmp_path / "reference.h5ad",
                                 memory_limit_gb=8.0, **common)
    expected = np.asarray(reference.backed.X[:]).copy()
    reference.close()
    width = _stored_chunk_size(tmp_path / "reference.h5ad")
    assert width != 2
    with pytest.warns(UserWarning, match="restarting from scratch|none of it can be resumed"):
        rerun = cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True,
                                 memory_limit_gb=8.0, **common)
    np.testing.assert_allclose(np.asarray(rerun.backed.X[:]), expected)
    rerun.close()
    assert _stored_chunk_size(output_path) == width


def test_resume_ignores_a_checkpoint_written_for_another_output(tmp_path):
    """A checkpoint beside the output that another run wrote (one that started
    over through a link into an empty mount point, say) records chunks this
    output never had: the output is scanned instead, so none is skipped."""
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100)
    reference = cx.batch_process(path, _moment_reducer(), output_path=tmp_path / "reference.h5ad", **kwargs)
    expected = np.asarray(reference.backed.X[:]).copy()
    reference.close()
    output_path, other = tmp_path / "out.h5ad", tmp_path / "other.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=3), output_path=output_path, **kwargs)
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), output_path=other, **kwargs)
    os.replace(other.with_suffix(".progress.json"), output_path.with_suffix(".progress.json"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it starts over, and says so
        resumed = cx.batch_process(path, _moment_reducer(), output_path=output_path, resume=True, **kwargs)
    np.testing.assert_allclose(np.asarray(resumed.backed.X[:]), expected)
    resumed.close()


def test_resume_with_force_keeps_the_width_of_the_output_it_continues(tmp_path):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100,
                  output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), chunk_size=2, **common)
    base, counter = _moment_reducer(), {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # resumed, not overwritten
        cx.batch_process(path, replace(base, update=counting_update), resume=True, force=True, memory_limit_gb=8.0,
                         **common).close()
    assert counter["n"] == 9 * 2 and _stored_chunk_size(tmp_path / "out.h5ad") == 2


LOST = {"its var lost": "var", "its X lost": "X", "its layers lost": "layers",
        "its weight layer lost": "layers/weight_sum"}


@pytest.mark.parametrize("damage", ["truncated", *LOST])
def test_force_recomputes_a_damaged_output_beside_its_checkpoint(tmp_path, damage):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **common)
    assert (tmp_path / "out.progress.json").exists()
    if damage == "truncated":
        (tmp_path / "out.h5ad").write_bytes(b"\x89HDF\r\n\x1a\n truncated")
    else:  # it still opens, and its checkpoint is still its own
        with h5py.File(tmp_path / "out.h5ad", "r+") as f:
            del f[LOST[damage]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cx.batch_process(path, _moment_reducer(), resume=True, force=True, **common)
    assert np.isfinite(np.asarray(result.backed.X[:])).all()
    result.close()
    messages = [str(w.message) for w in caught]
    assert sum("cannot be read as an h5ad (ValueError: " in m for m in messages) == (damage == "its var lost")
    assert sum("the form a resume writes into" in m for m in messages) == (
        damage not in ("truncated", "its var lost"))


@pytest.mark.parametrize("damage", ["deleted", "of another width"])
def test_resume_starts_over_an_output_whose_x_it_cannot_fill(tmp_path, damage):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **common)
    with h5py.File(tmp_path / "out.h5ad", "r+") as f:
        del f["X"]
        if damage == "of another width":
            f.create_dataset("X", data=np.zeros((3, 5)))
    with pytest.warns(UserWarning, match=r"lacks X as a dense 3 x 7 array, the form a resume writes into; restarting"):
        result = cx.batch_process(path, _moment_reducer(), resume=True, **common)
    assert np.isfinite(np.asarray(result.backed.X[:])).all()
    result.close()


def _two_channel(reducer: cx.BatchReducer, names: tuple[str, str] = ("sd", "mean")) -> cx.BatchReducer:
    """*reducer* with a second channel, the running mean, beside its SD,
    under *names*."""
    sd, mean = names

    def finalize(state):
        return {sd: reducer.finalize(state), mean: cx.BatchStatistic(state["mean"].copy(), state["n"])}

    return replace(reducer, finalize=finalize, channels=names)


@pytest.mark.parametrize("lost", [None, "layers/mean", "layers/mean_weight_sum", "layers/sd_weight_sum"])
def test_a_multi_channel_output_resumes_unless_it_lacks_a_dataset_of_its_own(tmp_path, lost):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _two_channel(_crashing_reducer(crash_after_updates=9 * 2 + 3)), **kwargs)
    if lost:
        with h5py.File(tmp_path / "out.h5ad", "r+") as f:
            del f[lost]
    base, counter = _moment_reducer(), {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cx.batch_process(path, _two_channel(replace(base, update=counting_update)), resume=True, **kwargs).close()
    assert counter["n"] == (9 * 2 if lost is None else 9 * 4)  # a resume, or a run from scratch
    assert sum(f"lacks {lost} as a dense 3 x 7 array" in str(w.message) for w in caught) == (lost is not None)


@pytest.mark.parametrize(("channels", "error", "match"), [
    (("mean", "mean_weight_sum"), ValueError,
     r"one channel's values and another channel's weights both to layers/mean_weight_sum; rename"),
    (("a", "a"), ValueError, r"repeats 'a'; name each channel once"),
    (("a", "/b"), ValueError, r"each channel name must be .*; got '/b'"),
    (("a", ""), ValueError, r"each channel name must be .*; got ''"),
    (("a", "."), ValueError, r"each channel name must be .*; got '\.'"),
    (("a", "b\x00"), ValueError, r"each channel name must be .*; got 'b\\x00'"),
    ("mean", TypeError, r"not the string 'mean' \(a tuple of one name needs a trailing comma"),
], ids=["another's weights", "repeated", "a slash", "empty", "a dot", "a NUL", "a string"])
def test_channel_names_that_cannot_each_have_their_own_layers_are_refused(tmp_path, channels, error, match):
    path, *_ = _write_data(tmp_path)
    reducer = replace(_moment_reducer(), finalize=lambda state: dict.fromkeys(channels), channels=channels)
    with pytest.raises(error, match=match):
        cx.batch_process(path, reducer, groupby="perturbation", batch_column="batch", statistic_name="std",
                         output_path=tmp_path / "out.h5ad")
    assert not (tmp_path / "out.h5ad").exists()


@pytest.mark.parametrize("names", [
    ("x_weight_sum", "x"), ("mean", "weight_sum"), ("se", "X"), ("..", "a b"), (".", "b"), ("", "b"),
], ids=["a weight-sum name", "weight_sum", "X", "dots and a space", "a dot first", "empty first"])
def test_unusual_channel_names_keep_layers_of_their_own(tmp_path, names):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2)
    plain = cx.batch_process(path, _two_channel(_moment_reducer()), output_path=tmp_path / "plain.h5ad", **kwargs)
    named = cx.batch_process(path, _two_channel(_moment_reducer(), names), output_path=tmp_path / "named.h5ad",
                             **kwargs)
    plain.close()
    named.close()
    first, second = names
    with h5py.File(tmp_path / "named.h5ad", "r") as mine, h5py.File(tmp_path / "plain.h5ad", "r") as theirs:
        assert set(mine["layers"]) == {second, f"{first}_weight_sum", f"{second}_weight_sum"}
        for name, plain_name in [("X", "X"), (f"layers/{second}", "layers/mean"),
                                 (f"layers/{first}_weight_sum", "layers/sd_weight_sum"),
                                 (f"layers/{second}_weight_sum", "layers/mean_weight_sum")]:
            np.testing.assert_array_equal(mine[name][()], theirs[plain_name][()])


@pytest.mark.parametrize("mode", ["r", "r+"], ids=["read", "written"])
@pytest.mark.parametrize("force", [False, True])
def test_resume_raises_while_another_process_holds_its_output(tmp_path, held_by_another_process, force, mode):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **kwargs)
    checkpoint = (tmp_path / "out.progress.json").read_bytes()
    with held_by_another_process(tmp_path / "out.h5ad", mode), pytest.raises(BlockingIOError, match=HELD):
        cx.batch_process(path, _moment_reducer(), resume=True, force=force, **kwargs)
    assert (tmp_path / "out.progress.json").read_bytes() == checkpoint
    base, counter = _moment_reducer(), {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    cx.batch_process(path, replace(base, update=counting_update), resume=True, force=force, **kwargs).close()
    assert counter["n"] == 9 * 2  # released, it resumes where the killed run stopped


def test_resume_with_force_raises_when_its_output_is_held_as_it_reads_it(tmp_path, monkeypatch):
    path, *_ = _write_data(tmp_path)
    output = tmp_path / "out.h5ad"
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=output)
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **kwargs)
    checkpoint = (tmp_path / "out.progress.json").read_bytes()
    read_backed = cxm_effects_batch.read_backed

    def held(source, *args, **kwargs):  # another process takes the output between the earlier reads and this one
        if Path(source) == output:
            raise BlockingIOError(errno.EAGAIN, "Unable to synchronously open file (unable to lock file)")
        return read_backed(source, *args, **kwargs)

    monkeypatch.setattr(cxm_effects_batch, "read_backed", held)
    with pytest.raises(BlockingIOError, match=HELD):
        cx.batch_process(path, _moment_reducer(), resume=True, force=True, **kwargs)
    assert (tmp_path / "out.progress.json").read_bytes() == checkpoint


@pytest.mark.parametrize("mode", ["r", "r+"], ids=["read", "written"])
@pytest.mark.parametrize("call", [dict(force=True), dict(resume=True, force=True), dict(statistic_name="var")],
                         ids=["force", "resume and force", "other parameters"])
def test_an_output_another_process_holds_open_is_not_written_over(tmp_path, held_by_another_process, call, mode):
    """HDF5 truncates a file it creates before it finds it locked: a session
    reading a finished output, or a run writing one, must not lose it to a
    call that would replace it."""
    path, *_ = _write_data(tmp_path)
    output = tmp_path / "out.h5ad"
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=output)
    cx.batch_process(path, _moment_reducer(), **kwargs).close()

    def stored():
        with h5py.File(output, "r") as f:
            return {name: f[name][()] for name in ["X", "layers/weight_sum"]}

    before = stored()
    with held_by_another_process(output, mode), pytest.raises(BlockingIOError, match=HELD):
        cx.batch_process(path, _moment_reducer(), **{**kwargs, **call})
    after = stored()
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values)


@pytest.mark.parametrize("read", [
    lambda path: cxm_effects_batch._uns_scalar(path, "chunk_size"),
    lambda path: cxm_effects_batch._missing_datasets(path, ["X"], (3, 7)),
    lambda path: _find_last_completed_gene_chunk(path, 4, 2, 7),
    lambda path: _has_datasets(path, {"X": ((3, 7), np.float64)}),
    lambda path: read_stamp(path),
], ids=["a stored scalar", "its datasets", "the scan", "a DE work file's datasets", "its stamp"])
def test_a_file_another_process_holds_open_is_not_read_as_damaged(tmp_path, held_by_another_process, read):
    with h5py.File(tmp_path / "out.h5ad", "w") as f:
        f.create_dataset("X", data=np.zeros((3, 7)))
    with held_by_another_process(tmp_path / "out.h5ad"), pytest.raises(BlockingIOError, match=HELD):
        read(tmp_path / "out.h5ad")


@pytest.mark.parametrize("stored", [0, -3, 2.5])
def test_force_with_resume_overwrites_an_h5ad_whose_stored_width_is_not_a_positive_integer(tmp_path, stored):
    path, *_ = _write_data(tmp_path)
    ad.AnnData(np.zeros((3, 7)), uns={"chunk_size": stored}).write(tmp_path / "out.h5ad")
    result = cx.batch_process(path, _moment_reducer(), groupby="perturbation", batch_column="batch",
                              statistic_name="std", cell_chunk_size=100, output_path=tmp_path / "out.h5ad",
                              resume=True, force=True)  # chunk_size omitted
    assert np.isfinite(np.asarray(result.backed.X[:])).all()
    result.close()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_force_with_resume_overwrites_an_hdf5_file_that_is_not_an_h5ad(tmp_path, checkpoint):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100,
                  output_path=tmp_path / "out.h5ad")
    if checkpoint:
        with pytest.raises(RuntimeError, match="Reducer failed"):
            cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), chunk_size=2, **common)
    with h5py.File(tmp_path / "out.h5ad", "w") as f:
        f.create_dataset("matrix", data=np.zeros(3))
    result = cx.batch_process(path, _moment_reducer(), resume=True, force=True, **common)  # chunk_size omitted
    assert np.isfinite(np.asarray(result.backed.X[:])).all()
    result.close()


def test_resume_starts_over_an_output_whose_run_id_is_not_a_string(tmp_path):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **common)
    ad.AnnData(np.zeros((3, 7)), uns={"run_id": {"tool": "other", "n": 1}}).write(tmp_path / "out.h5ad")
    with pytest.warns(UserWarning, match="exists but cannot be reused"):
        result = cx.batch_process(path, _moment_reducer(), resume=True, **common)
    assert np.isfinite(np.asarray(result.backed.X[:])).all()
    result.close()


def test_stored_run_id_reads_only_a_string_and_never_raises(tmp_path):
    def stored(build):
        target = tmp_path / f"case{len(list(tmp_path.iterdir()))}.h5"
        with h5py.File(target, "w") as f:
            build(f)
        return cxm_effects_batch._stored_run_id(target)

    assert stored(lambda f: f.create_dataset("uns/run_id", data="abc")) == "abc"
    assert isinstance(stored(lambda f: f.create_dataset("uns/run_id", data=np.bytes_(b"\xff\xfe"))), str)
    assert stored(lambda f: f.create_group("uns/run_id")) is None
    assert stored(lambda f: f.create_dataset("uns/run_id", data=[1, 2])) is None
    assert stored(lambda f: f.create_dataset("uns", data=1)) is None
    assert stored(lambda f: None) is None
    (tmp_path / "text.h5ad").write_text("not an HDF5 file")
    assert cxm_effects_batch._stored_run_id(tmp_path / "text.h5ad") is None
    assert cxm_effects_batch._stored_run_id(tmp_path / "missing.h5ad") is None


def test_a_resumed_run_keeps_its_outputs_run_id_in_its_checkpoints(tmp_path):
    """A run interrupted twice resumes from its checkpoint both times."""
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 + 3), **kwargs)
    run_id = cxm_effects_batch._stored_run_id(tmp_path / "out.h5ad")
    assert run_id
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 + 3), resume=True, **kwargs)
    record = json.loads((tmp_path / "out.progress.json").read_text())
    assert (record["run_id"], record["last_gene_chunk"]) == (run_id, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # from its checkpoint, not a scan
        cx.batch_process(path, _moment_reducer(), resume=True, **kwargs).close()
    assert cxm_effects_batch._stored_run_id(tmp_path / "out.h5ad") == run_id


@pytest.mark.parametrize("changed", ["nothing", "the input", "the chunk width"])
def test_overwriting_an_unfinished_output_advises_a_resume_only_for_the_same_call_input_and_width(tmp_path, changed):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), **kwargs)
    if changed == "the input":
        _move_mtime(path)
    rerun = {**kwargs, "chunk_size": 3} if changed == "the chunk width" else kwargs
    with pytest.warns(UserWarning, match="exists but cannot be reused") as caught:
        cx.batch_process(path, _moment_reducer(), **rerun).close()
    advice = [w for w in caught if "exists but cannot be reused" in str(w.message)]
    assert ["pass resume=True" in str(w.message) for w in advice] == [changed == "nothing"]


def test_verbose_announces_a_resume_only_once_it_resumes(tmp_path, capsys):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100)
    scanned, restarted = tmp_path / "scanned.h5ad", tmp_path / "restarted.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), output_path=scanned, chunk_size=2,
                         **common)
    scanned.with_suffix(".progress.json").write_text("{not valid json")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=3), output_path=restarted, chunk_size=2, **common)
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the scan's undercount, the restart's overwrite
        cx.batch_process(path, _moment_reducer(), output_path=scanned, resume=True, memory_limit_gb=8.0, verbose=1,
                         **common).close()
        lines = capsys.readouterr().out.splitlines()
        cx.batch_process(path, _moment_reducer(), output_path=restarted, resume=True, memory_limit_gb=8.0,
                         verbose=1, **common).close()
        out = capsys.readouterr().out
    resuming = [line for line in lines if "resuming from" in line]
    assert len(resuming) == 1 and "gene chunk_size=2 as scanned.h5ad was written" in resuming[0]
    assert "progress recovered by scanning scanned.h5ad" in resuming[0]
    assert sum("scanning" in line for line in lines) == 1  # no line of its own
    assert "resuming from" not in out and "scanning" not in out
    assert f"gene chunk_size={_stored_chunk_size(restarted)} (auto)" in out and _stored_chunk_size(restarted) != 2


def test_a_run_that_starts_over_checkpoints_at_its_own_width(tmp_path, monkeypatch):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100,
                  output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=3), chunk_size=2, **common)
    monkeypatch.setattr(cxm_effects_batch, "_auto_gene_chunk_size", lambda *args, **kwargs: 3)
    # Every (chunks - 1) chunks: every 2nd of 3, where the discarded width's 4 would give every 3rd.
    monkeypatch.setattr(cxm_effects_batch, "_get_checkpoint_interval", lambda n_chunks, interval: max(n_chunks - 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it starts over, and says so
        with pytest.raises(RuntimeError, match="Reducer failed"):
            cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), resume=True, **common)
    record = json.loads((tmp_path / "out.progress.json").read_text())
    assert (record["total_gene_chunks"], record["last_gene_chunk"]) == (3, 1)
    assert _stored_chunk_size(tmp_path / "out.h5ad") == 3


def test_resume_with_force_warns_before_overwriting_an_unfinished_output_it_cannot_continue(tmp_path):
    path, *_ = _write_data(tmp_path)
    common = dict(groupby="perturbation", batch_column="batch", statistic_name="std", cell_chunk_size=100,
                  output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=9 * 2 + 3), chunk_size=2, **common)
    with pytest.warns(UserWarning, match="does not match this call's parameters or source"):
        cx.batch_process(path, _moment_reducer(), chunk_size=3, resume=True, force=True, **common).close()


def test_overwriting_a_finished_output_does_not_advise_a_resume(tmp_path):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  output_path=tmp_path / "out.h5ad")
    cx.batch_process(path, _moment_reducer(), **kwargs).close()
    _move_mtime(path)
    with pytest.warns(UserWarning, match=r"parameters or source\), so it is overwritten.*if you still need it\.$"):
        cx.batch_process(path, _moment_reducer(), **kwargs).close()


def test_resume_with_force_recomputes_a_finished_output(tmp_path):
    """A finished output has nothing to resume: force=True recomputes it,
    rather than rewriting obs["n_batches_used"] from an empty record."""
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std", chunk_size=2,
                  output_path=tmp_path / "out.h5ad")
    first = cx.batch_process(path, _moment_reducer(), **kwargs)
    expected = np.asarray(first.backed.obs["n_batches_used"]).copy()
    first.close()
    assert expected.any()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        again = cx.batch_process(path, _moment_reducer(), resume=True, force=True, **kwargs)
    np.testing.assert_array_equal(np.asarray(again.backed.obs["n_batches_used"]), expected)
    again.close()
    assert not [w for w in caught if "tl.batch_process" in str(w.message)]


def test_resume_over_an_output_with_no_finished_chunk_says_none_of_it_can_be_resumed(tmp_path):
    path, *_ = _write_data(tmp_path)
    kwargs = dict(groupby="perturbation", batch_column="batch", statistic_name="std",
                  chunk_size=2, cell_chunk_size=100, output_path=tmp_path / "out.h5ad")
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(path, _crashing_reducer(crash_after_updates=3), **kwargs)
    with pytest.warns(UserWarning, match="none of it can be resumed") as caught:
        cx.batch_process(path, _moment_reducer(), resume=True, **kwargs).close()
    assert not [w for w in caught if "pass resume=True" in str(w.message)]


def test_resume_with_its_output_missing_starts_over_without_the_checkpoints_record(tmp_path, capsys):
    """A checkpoint whose output is gone (deleted, say) records batches the
    new run never used: three groups, each in one batch, are counted once."""
    rng = np.random.default_rng(5)
    obs = pd.DataFrame({"perturbation": np.repeat(["A", "B", "C"], 6), "batch": np.repeat(["b1", "b2", "b3"], 6)},
                       index=[f"c{i}" for i in range(18)])
    path = tmp_path / "data.h5ad"
    ad.AnnData(sp.csr_matrix(rng.normal(size=(18, 7))), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(7)])
               ).write(path)
    output_path = tmp_path / "out.h5ad"
    output_path.with_suffix(".progress.json").write_text(json.dumps({
        "total_gene_chunks": 4, "last_gene_chunk": 1, "batches_used": _pack_bool_matrix(np.ones((3, 3), dtype=bool)),
    }))
    with pytest.warns(UserWarning, match="is missing; restarting from scratch"):
        result = cx.batch_process(path, _moment_reducer(), groupby="perturbation", batch_column="batch",
                                  statistic_name="std", chunk_size=2, cell_chunk_size=100, output_path=output_path,
                                  resume=True, verbose=1)
    assert list(np.asarray(result.backed.obs["n_batches_used"])) == [1, 1, 1]
    result.close()
    assert "resuming from" not in capsys.readouterr().out  # nothing was resumed


def test_find_last_completed_gene_chunk_requires_all_groups_written(tmp_path):
    """A chunk is only "complete" once every group's row was written.

    Regression test: the scan previously used np.any() over the whole
    (group, gene) block, so a crash mid-way through the per-group write
    loop for a chunk (some groups written, some not) was misclassified as
    a fully-completed chunk.
    """
    h5ad_path = tmp_path / "partial.h5ad"
    n_groups, n_genes, chunk_size = 5, 8, 2
    with h5py.File(h5ad_path, "w") as f:
        ds = f.create_dataset(
            "layers/weight_sum", shape=(n_groups, n_genes), dtype="float64", fillvalue=0.0,
        )
        ds[:, 0:4] = 1.0  # chunks 0 and 1: every group written
        ds[0:3, 4:6] = 1.0  # chunk 2: only groups 0-2 written, 3-4 still zero

    last = _find_last_completed_gene_chunk(
        h5ad_path, n_gene_chunks=4, chunk_size=chunk_size, n_genes=n_genes,
    )
    assert last == 1


def test_resume_with_different_chunk_size_restarts_instead_of_dropping_genes(tmp_path):
    """A chunk_size change across a resume must be detected, not silently
    misalign gene-chunk boundaries against what's already on disk.

    Regression test: `expected_metadata` previously omitted chunk_size, so
    resuming with a different chunk_size than the interrupted run went
    undetected and could permanently leave genes as NaN.
    """
    path, *_ = _write_data(tmp_path)
    common = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        cell_chunk_size=100, force=True,
    )
    reference = cx.batch_process(
        path, _moment_reducer(), output_path=tmp_path / "reference_cs.h5ad",
        chunk_size=3, **common,
    )
    reference_values = np.asarray(reference.backed.X[:]).copy()
    reference.close()

    output_path = tmp_path / "resumable_chunksize.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, chunk_size=2, **common,
        )
    checkpoint_path = output_path.with_suffix(".progress.json")
    assert checkpoint_path.exists()

    with pytest.warns(UserWarning, match="does not match this call's parameters"):
        resumed = cx.batch_process(
            path, _moment_reducer(), output_path=output_path, resume=True,
            chunk_size=3, **{**common, "force": False},
        )
    resumed_values = np.asarray(resumed.backed.X[:]).copy()
    resumed.close()
    np.testing.assert_allclose(resumed_values, reference_values)


def test_resume_with_nothing_left_preserves_n_batches_used(tmp_path):
    """Resuming a run that's already fully complete must not zero out
    obs['n_batches_used'].

    Regression test: `batches_used` was always reinitialized to all-False
    and only set inside the per-chunk loop, which resume skips entirely
    for already-completed chunks -- a resume that finds nothing left to
    process silently overwrote correct historical counts with zeros.
    """
    path, *_ = _write_data(tmp_path)
    kwargs = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        chunk_size=2, cell_chunk_size=100,
    )
    output_path = tmp_path / "resumable_done.h5ad"
    result = cx.batch_process(path, _moment_reducer(), output_path=output_path, **kwargs)
    original_n_batches_used = np.asarray(result.backed.obs["n_batches_used"]).copy()
    result.close()
    assert (original_n_batches_used > 0).all()
    # Killed after its last checkpoint, before it marked its output complete.
    with h5py.File(output_path, "r+") as f:
        del f[f"uns/{cxm_effects_batch._COMPLETE_KEY}"]

    checkpoint_path = output_path.with_suffix(".progress.json")
    checkpoint_path.write_text(json.dumps({
        "total_gene_chunks": 4,
        "last_gene_chunk": 3,
        "batches_used": _pack_bool_matrix(np.ones((3, 3), dtype=bool)),
        "method": "batch_process",
        "statistic_name": "std",
        "mode": "group",
        "run_id": cxm_effects_batch._stored_run_id(output_path),  # a checkpoint of this output
    }))

    base, counter = _moment_reducer(), {"n": 0}

    def counting_update(state, block):
        counter["n"] += 1
        return base.update(state, block)

    resumed = cx.batch_process(path, replace(base, update=counting_update), output_path=output_path, resume=True,
                               **kwargs)
    resumed_n_batches_used = np.asarray(resumed.backed.obs["n_batches_used"]).copy()
    resumed.close()
    assert counter["n"] == 0  # resumed, with nothing left to compute
    np.testing.assert_array_equal(resumed_n_batches_used, original_n_batches_used)


def test_multi_channel_output_populates_layers_and_x(tmp_path):
    path, X, labels, batches = _write_data(tmp_path)

    def initialize(width):
        return {"n": 0, "sum": np.zeros(width), "sumsq": np.zeros(width)}

    def update(state, block):
        state["n"] += block.shape[0]
        state["sum"] += block.sum(axis=0)
        state["sumsq"] += np.square(block).sum(axis=0)

    def compare(group_state, reference_state):
        def _mean_var(state):
            mean = state["sum"] / state["n"]
            var = state["sumsq"] / state["n"] - mean ** 2
            return mean, np.clip(var, 0, None)

        g_mean, g_var = _mean_var(group_state)
        r_mean, r_var = _mean_var(reference_state)
        n_g, n_r = group_state["n"], reference_state["n"]
        weight = n_g * n_r / (n_g + n_r)
        se = np.sqrt(g_var / n_g + r_var / n_r)
        return {
            "mean_diff": cx.BatchStatistic(g_mean - r_mean, weight=weight),
            "se": cx.BatchStatistic(se, weight=weight),
        }

    reducer = cx.BatchReducer(
        initialize, update, finalize=lambda state: state, compare=compare,
        channels=("mean_diff", "se"),
    )
    result = cx.batch_process(
        path, reducer,
        groupby="perturbation", reference="ctrl", batch_column="batch",
        mode="comparison", statistic_name="mean_se",
        perturbations=["A"], chunk_size=3, cell_chunk_size=20,
        output_path=tmp_path / "multi_channel.h5ad", force=True,
    )
    backed = result.backed
    # The first channel is X; it is not duplicated as a layer. AnnData 0.13
    # exposes X itself as layers[None], so only named layers are compared.
    layer_keys = {key for key in backed.layers.keys() if key is not None}
    assert layer_keys == {"se", "mean_diff_weight_sum", "se_weight_sum"}
    assert backed.uns["channels"].tolist() == ["mean_diff", "se"]
    assert np.all(np.asarray(backed.layers["se"][:]) >= 0)
    result.close()


def test_channels_mismatch_raises(tmp_path):
    path, *_ = _write_data(tmp_path)

    # finalize() returns a dict but the reducer never declared `channels`.
    undeclared = cx.BatchReducer(
        lambda w: np.zeros(w), lambda s, b: None, lambda s: {"a": s},
    )
    with pytest.raises(TypeError, match="channels was not set"):
        cx.batch_process(
            path, undeclared, groupby="perturbation", perturbations=["A"],
            batch_column="batch", statistic_name="undeclared", chunk_size=2,
            output_path=tmp_path / "undeclared.h5ad", force=True,
        )

    # `channels` is declared but finalize() returns the wrong keys.
    wrong_keys = cx.BatchReducer(
        lambda w: np.zeros(w), lambda s, b: None, lambda s: {"wrong": s},
        channels=("mean", "se"),
    )
    with pytest.raises(ValueError, match="must have exactly the keys"):
        cx.batch_process(
            path, wrong_keys, groupby="perturbation", perturbations=["A"],
            batch_column="batch", statistic_name="wrong_keys", chunk_size=2,
            output_path=tmp_path / "wrong_keys.h5ad", force=True,
        )


def test_csr_source_warns_under_warn_policy_but_csc_does_not(tmp_path, caplog):
    import logging


    path, *_ = _write_data(tmp_path, sparse=True)  # written as CSR by default
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"), pytest.warns(
        UserWarning, match=r"tl\.batch_process: X is stored as CSR.*re-reads the whole matrix"
    ):
        result = cx.batch_process(
            path, _moment_reducer(),
            groupby="perturbation", batch_column="batch", statistic_name="std_csr",
            chunk_size=2, cell_chunk_size=20, format_mismatch_policy="warn",
            output_path=tmp_path / "csr_result.h5ad", force=True,
        )
    result.close()
    assert len([r for r in caplog.records if "slower" in r.getMessage()]) == 1

    caplog.clear()
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    csc_result = convert_to_csc(path, output_path=tmp_path / "csc_source.h5ad", verbose=False)
    csc_result.close()
    with caplog.at_level(logging.WARNING, logger="crispyx"), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cx.batch_process(
            tmp_path / "csc_source.h5ad", _moment_reducer(),
            groupby="perturbation", batch_column="batch", statistic_name="std_csc",
            chunk_size=2, cell_chunk_size=20, format_mismatch_policy="warn",
            output_path=tmp_path / "csc_result.h5ad", force=True,
        )
    result.close()
    assert not any("slower" in r.getMessage() for r in caplog.records)


def test_convert_policy_converts_csr_source_and_removes_scratch_copy(tmp_path, caplog):
    import logging


    path, *_ = _write_data(tmp_path, sparse=True)  # CSR
    out_dir = tmp_path / "out"
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="crispyx"), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cx.batch_process(
            path, _moment_reducer(),
            groupby="perturbation", batch_column="batch", statistic_name="std",
            chunk_size=2, cell_chunk_size=20, format_mismatch_policy="convert",
            output_path=out_dir / "result.h5ad", force=True,
        )
    result.close()
    # No slow-axis access happened, and the temporary CSC copy beside the
    # output is gone again.
    assert not any("slower" in r.getMessage() for r in caplog.records)
    assert sorted(p.name for p in out_dir.iterdir()) == ["result.h5ad"]


def test_default_auto_policy_streams_a_small_csr_source_without_converting(
    tmp_path, monkeypatch
):
    """On a file this small the re-reads cost microseconds, so "auto" must not
    pay for a conversion -- and must not warn about a cost that isn't there."""

    path, *_ = _write_data(tmp_path, sparse=True)  # CSR
    out_dir = tmp_path / "out"
    calls: list[object] = []
    real_convert = cxm_io_convert.convert_to_csc
    monkeypatch.setattr(
        cxm_io_convert, "convert_to_csc",
        lambda *a, **k: (calls.append(a), real_convert(*a, **k))[1],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cx.batch_process(
            path, _moment_reducer(),
            groupby="perturbation", batch_column="batch", statistic_name="std",
            chunk_size=2, cell_chunk_size=20,
            output_path=out_dir / "result.h5ad", force=True,
        )
    result.close()
    assert calls == []
    assert sorted(p.name for p in out_dir.iterdir()) == ["result.h5ad"]


def test_format_mismatch_policy_convert_matches_native_csc(tmp_path):
    path, *_ = _write_data(tmp_path, sparse=True)
    kwargs = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        chunk_size=2, cell_chunk_size=20, force=True,
    )
    converted = cx.batch_process(
        path, _moment_reducer(), format_mismatch_policy="convert",
        output_path=tmp_path / "via_convert.h5ad", **kwargs,
    )
    converted_values = np.asarray(converted.backed.X[:]).copy()
    converted.close()

    native = cx.batch_process(
        path, _moment_reducer(), format_mismatch_policy="off",
        output_path=tmp_path / "native.h5ad", **kwargs,
    )
    native_values = np.asarray(native.backed.X[:]).copy()
    native.close()

    np.testing.assert_allclose(converted_values, native_values)


def test_cell_order_and_slab_boundaries_do_not_change_results(tmp_path):
    """Cells are sorted by (group, batch) internally, so a shuffled source and a
    cell_chunk_size that splits segments across slabs must give the same
    statistics, weights and n_batches_used as the grouped source."""
    path, X, labels, batches = _write_data(tmp_path, sparse=True)
    rng = np.random.default_rng(5)
    perm = rng.permutation(X.shape[0])
    shuffled = tmp_path / "shuffled.h5ad"
    ad.AnnData(
        sp.csr_matrix(X[perm]),
        obs=pd.DataFrame(
            {"perturbation": labels[perm], "batch": batches[perm]},
            index=[f"cell_{i}" for i in perm],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(X.shape[1])]),
    ).write(shuffled)

    def run(src, name, cell_chunk_size):
        result = cx.batch_process(
            src, _moment_reducer(), groupby="perturbation", reference="ctrl",
            batch_column="batch", mode="comparison", statistic_name="delta",
            chunk_size=3, cell_chunk_size=cell_chunk_size,
            output_path=tmp_path / f"{name}_result.h5ad", force=True,
        )
        values, weights, obs, _ = _read_result(result)
        result.close()
        return values, weights, obs["n_batches_used"].tolist()

    grouped = run(path, "grouped", cell_chunk_size=1000)
    split = run(path, "split", cell_chunk_size=4)
    shuffled_split = run(shuffled, "shuffled", cell_chunk_size=5)
    for other in (split, shuffled_split):
        np.testing.assert_allclose(other[0], grouped[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(other[1], grouped[1])
        assert other[2] == grouped[2]

    # Reference check against a direct computation.
    expected = []
    for group in ("A", "B"):
        num = np.zeros(X.shape[1])
        den = np.zeros(X.shape[1])
        for batch in ("b1", "b2", "b3"):
            g = X[(labels == group) & (batches == batch)]
            r = X[(labels == "ctrl") & (batches == batch)]
            w = g.shape[0] * r.shape[0] / (g.shape[0] + r.shape[0])
            num += w * (g.mean(axis=0) - r.mean(axis=0))
            den += w
        expected.append(num / den)
    np.testing.assert_allclose(grouped[0], expected, rtol=1e-12, atol=1e-12)


def test_output_datasets_are_chunked_along_gene_chunks(tmp_path):
    path, X, *_ = _write_data(tmp_path, sparse=True)
    result = cx.batch_process(
        path, _moment_reducer(), groupby="perturbation", batch_column="batch",
        statistic_name="std", chunk_size=3, output_path=tmp_path / "chunked.h5ad", force=True,
    )
    result.close()
    with h5py.File(tmp_path / "chunked.h5ad", "r") as f:
        for name in ("X", "layers/weight_sum"):
            assert f[name].chunks is not None
            assert f[name].chunks[1] == 3


def test_scanned_weight_layer_is_written_last_per_gene_chunk(tmp_path, monkeypatch):
    """The resume fallback scan keys off the first channel's weight layer, so
    that dataset must be the last one written for every gene chunk."""
    import h5py as _h5py

    writes: list[str] = []
    original = _h5py.Dataset.__setitem__

    def recording_setitem(self, key, value):
        if self.file.filename.endswith("order.h5ad"):
            writes.append(self.name)
        return original(self, key, value)

    monkeypatch.setattr(_h5py.Dataset, "__setitem__", recording_setitem)
    path, *_ = _write_data(tmp_path, sparse=True)
    reducer = cx.BatchReducer(
        lambda w: {"n": 0, "s": np.zeros(w)},
        lambda s, b: s.update(n=s["n"] + b.shape[0], s=s["s"] + b.sum(axis=0)),
        lambda s: {
            "mean": cx.BatchStatistic(s["s"] / s["n"], weight=s["n"]),
            "n": np.full(s["s"].shape, float(s["n"])),
        },
        channels=("mean", "n"),
    )
    result = cx.batch_process(
        path, reducer, groupby="perturbation", batch_column="batch",
        statistic_name="ordered", chunk_size=3, output_path=tmp_path / "order.h5ad",
        force=True, format_mismatch_policy="off",
    )
    result.close()
    chunk_writes = [w for w in writes if w in ("/X", "/layers/n",
                                               "/layers/mean_weight_sum", "/layers/n_weight_sum")]
    n_chunks = 3  # 7 genes, chunk_size 3
    assert len(chunk_writes) == 4 * n_chunks
    for i in range(n_chunks):
        per_chunk = chunk_writes[4 * i:4 * (i + 1)]
        assert per_chunk[-1] == "/layers/mean_weight_sum"
        assert set(per_chunk) == {"/X", "/layers/n",
                                  "/layers/mean_weight_sum", "/layers/n_weight_sum"}


def test_auto_chunk_size_is_capped_by_group_accumulators(tmp_path, monkeypatch):
    """With n_groups groups the per-chunk accumulators are (n_groups, width)
    float64 arrays; the auto chunk_size must keep them within the budget."""
    path, *_ = _write_data(tmp_path, sparse=True)
    result = cx.batch_process(
        path, _moment_reducer(), groupby="perturbation", batch_column="batch",
        statistic_name="capped", memory_limit_gb=1e-6, cell_chunk_size=20,
        output_path=tmp_path / "capped.h5ad", force=True, format_mismatch_policy="off",
    )
    # 0.15 * 1e3 bytes // (2 arrays * 1 layer * 3 groups * 8 B) == 3 genes.
    assert int(result.backed.uns["chunk_size"]) == 3
    result.close()


def test_off_policy_does_not_silence_slow_axis_warning_for_other_callers(tmp_path, caplog):
    import logging


    path, *_ = _write_data(tmp_path, sparse=True)  # CSR
    cxm_io_stream._SLOW_AXIS_WARNED.clear()
    result = cx.batch_process(
        path, _moment_reducer(), groupby="perturbation", batch_column="batch",
        statistic_name="off", chunk_size=2, format_mismatch_policy="off",
        output_path=tmp_path / "off.h5ad", force=True,
    )
    result.close()
    backed = cxm_io_backed.read_backed(path)
    try:
        with caplog.at_level(logging.WARNING, logger="crispyx"):
            for _ in cxm_io_stream.iter_matrix_chunks(backed, axis=1, chunk_size=2, convert_to_dense=False):
                pass
    finally:
        backed.file.close()
    assert len([r for r in caplog.records if "slower" in r.getMessage()]) == 1


def test_convert_policy_falls_back_to_warn_when_scratch_disk_is_short(tmp_path, monkeypatch):
    from crispyx._core.budget import DiskEstimate

    path, *_ = _write_data(tmp_path, sparse=True)  # CSR
    monkeypatch.setattr(
        cxm_io_convert, "assess_bytes",
        lambda required, p: DiskEstimate(required_bytes=required, free_bytes=1.0, path=Path(p)),
    )
    out_dir = tmp_path / "short"
    with pytest.warns(UserWarning, match=r"streaming from the CSR source instead"):
        result = cx.batch_process(
            path, _moment_reducer(), groupby="perturbation", batch_column="batch",
            statistic_name="fallback", chunk_size=2, cell_chunk_size=20,
            format_mismatch_policy="convert",
            output_path=out_dir / "result.h5ad", force=True,
        )
    values = np.asarray(result.backed.X[:]).copy()
    result.close()
    assert np.isfinite(values).all()
    assert sorted(p.name for p in out_dir.iterdir()) == ["result.h5ad"]


def test_partial_output_of_a_killed_run_is_not_reused_as_a_cached_result(tmp_path):
    """The output file is created, with complete metadata and a NaN fill,
    before the first gene chunk runs. Only the completion marker distinguishes
    a finished result from one whose run was killed -- without that check a
    crashed run's all-NaN file comes back instantly as a "cached result"."""
    path, X, labels, batches = _write_data(tmp_path, sparse=True)
    out = tmp_path / "result.h5ad"
    common = dict(
        groupby="perturbation", batch_column="batch", mode="group",
        statistic_name="std", chunk_size=2, cell_chunk_size=20,
        output_path=out, format_mismatch_policy="off",
    )
    expected, *_ = _read_result(cx.batch_process(path, _moment_reducer(), force=True, **common))

    # Simulate the file a killed run leaves: metadata written, marker absent.
    with h5py.File(out, "r+") as f:
        del f["uns"]["crispyx_run_complete"]
        f["X"][:] = np.nan

    recomputed, *_ = _read_result(cx.batch_process(path, _moment_reducer(), **common))
    assert np.isfinite(recomputed).all()
    np.testing.assert_allclose(recomputed, expected, rtol=1e-12, atol=1e-12)


def test_an_unusable_existing_output_is_overwritten_with_a_warning(tmp_path):
    """A recompute fills the output in place, so it replaces what is there
    before it has a result to put in its place -- and if this run is killed
    too, neither survives. That has to be said out loud: the file may be a
    perfectly good result from a version before the completion marker."""
    path, *_ = _write_data(tmp_path, sparse=True)
    out = tmp_path / "result.h5ad"
    common = dict(
        groupby="perturbation", batch_column="batch", mode="group",
        statistic_name="std", chunk_size=2, cell_chunk_size=20,
        output_path=out, format_mismatch_policy="off",
    )
    cx.batch_process(path, _moment_reducer(), force=True, **common)
    # What an earlier version left behind: a complete result, no marker.
    with h5py.File(out, "r+") as f:
        del f["uns"]["crispyx_run_complete"]

    with pytest.warns(UserWarning, match="overwritten"):
        cx.batch_process(path, _moment_reducer(), **common)

    # force=True is the user asking for the rerun, so it says nothing.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cx.batch_process(path, _moment_reducer(), force=True, **common)


def test_completed_run_is_still_reused_without_recomputing(tmp_path):
    path, *_ = _write_data(tmp_path, sparse=True)
    out = tmp_path / "cached.h5ad"
    common = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        chunk_size=2, cell_chunk_size=20, output_path=out,
        format_mismatch_policy="off",
    )
    first, *_ = _read_result(cx.batch_process(path, _moment_reducer(), force=True, **common))

    def _explode(state, block):  # pragma: no cover - must never be called
        raise AssertionError("recomputed a complete cached result")

    reducer = replace(_moment_reducer(), update=_explode)
    cached, *_ = _read_result(cx.batch_process(path, reducer, **common))
    np.testing.assert_array_equal(cached, first)


def test_float32_source_matches_a_float64_reference(tmp_path):
    """The library must not itself lose precision on a float32 file: with a
    reducer that accumulates in float64 (the documented contract), the result
    matches an in-memory float64 computation whatever the chunking."""
    rng = np.random.default_rng(5)
    n_cells, n_genes = 300, 40
    X = rng.lognormal(size=(n_cells, n_genes)).astype(np.float32)
    labels = np.array(["ctrl", "A", "B"])[rng.integers(0, 3, n_cells)]
    batches = np.array(["b1", "b2"])[rng.integers(0, 2, n_cells)]
    path = tmp_path / "float32.h5ad"
    ad.AnnData(
        sp.csr_matrix(X),
        obs=pd.DataFrame(
            {"perturbation": labels, "batch": batches},
            index=[f"cell_{i}" for i in range(n_cells)],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)]),
    ).write(path)

    result = cx.batch_process(
        path, _moment_reducer(), groupby="perturbation", batch_column="batch",
        statistic_name="std", chunk_size=7, cell_chunk_size=13,
        output_path=tmp_path / "std.h5ad", force=True, format_mismatch_policy="off",
    )
    actual, _, obs, _ = _read_result(result)

    X64 = X.astype(np.float64)
    expected = []
    for group in obs.index.astype(str):
        values, counts = [], []
        for batch in ("b1", "b2"):
            subset = X64[(labels == group) & (batches == batch)]
            values.append(subset.std(axis=0, ddof=1))
            counts.append(subset.shape[0])
        expected.append(np.average(values, axis=0, weights=counts))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def _sum_reducer(weight_maker) -> cx.BatchReducer:
    """Per-(group, batch) mean, with the weight built by ``weight_maker(n, width)``."""

    def initialize(width):
        return {"sum": np.zeros(width), "n": 0}

    def update(state, block):
        block = np.asarray(block, dtype=np.float64)
        state["sum"] += block.sum(axis=0)
        state["n"] += block.shape[0]

    def finalize(state):
        return cx.BatchStatistic(
            state["sum"] / state["n"], weight_maker(state["n"], state["sum"].size)
        )

    return cx.BatchReducer(initialize, update, finalize)


def test_scalar_weight_matches_the_same_weight_broadcast_per_gene(tmp_path):
    """The scalar-weight fast path must be bit-identical to the masked path.

    A scalar weight used to be broadcast to ``(width,)`` and then validated
    and boolean-masked per (group, batch) pair per channel; it is now kept
    scalar and applied unmasked. For a positive weight the mask was
    uniformly true, so the two must agree exactly, not merely closely.
    """
    path, *_ = _write_data(tmp_path)
    common = dict(
        groupby="perturbation", batch_column="batch", chunk_size=3,
        cell_chunk_size=4, force=True,
    )
    scalar = cx.batch_process(
        path, _sum_reducer(lambda n, width: float(n)),
        statistic_name="scalar_w", output_path=tmp_path / "scalar_w.h5ad", **common,
    )
    scalar_values, scalar_weights, scalar_obs, _ = _read_result(scalar)
    scalar.close()

    broadcast = cx.batch_process(
        path, _sum_reducer(lambda n, width: np.full(width, float(n))),
        statistic_name="array_w", output_path=tmp_path / "array_w.h5ad", **common,
    )
    broadcast_values, broadcast_weights, broadcast_obs, _ = _read_result(broadcast)
    broadcast.close()

    np.testing.assert_array_equal(scalar_values, broadcast_values)
    np.testing.assert_array_equal(scalar_weights, broadcast_weights)
    np.testing.assert_array_equal(
        scalar_obs["n_batches_used"].to_numpy(), broadcast_obs["n_batches_used"].to_numpy()
    )


def test_zero_scalar_weight_drops_the_batch_like_an_all_zero_vector(tmp_path):
    """Weight 0 must drop the (group, batch) pair on both weight paths."""
    path, *_ = _write_data(tmp_path)
    common = dict(
        groupby="perturbation", perturbations=["A"], batch_column="batch",
        chunk_size=3, cell_chunk_size=4, force=True,
    )
    # Only batch "b2" carries weight; the other two contribute nothing.
    def scalar_weight(n, width):
        return float(n) if n == 6 else 0.0

    def vector_weight(n, width):
        return np.full(width, float(n) if n == 6 else 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scalar = cx.batch_process(
            path, _sum_reducer(scalar_weight),
            statistic_name="zero_scalar", output_path=tmp_path / "zero_scalar.h5ad", **common,
        )
        scalar_values, scalar_weights, scalar_obs, _ = _read_result(scalar)
        scalar.close()
        vector = cx.batch_process(
            path, _sum_reducer(vector_weight),
            statistic_name="zero_vector", output_path=tmp_path / "zero_vector.h5ad", **common,
        )
        vector_values, vector_weights, vector_obs, _ = _read_result(vector)
        vector.close()

    np.testing.assert_array_equal(scalar_values, vector_values)
    np.testing.assert_array_equal(scalar_weights, vector_weights)
    # One batch of "A" has 6 cells, so exactly one batch is counted as used.
    assert scalar_obs["n_batches_used"].tolist() == [1]
    assert vector_obs["n_batches_used"].tolist() == [1]


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1.0])
def test_non_finite_or_negative_scalar_weights_are_rejected(tmp_path, bad):
    """The scalar path must reject the same weights the vector path does."""
    path, *_ = _write_data(tmp_path)
    for label, weight_maker in (
        ("scalar", lambda n, width: float(bad)),
        ("vector", lambda n, width: np.full(width, float(bad))),
    ):
        with pytest.raises(ValueError, match="finite and non-negative"):
            cx.batch_process(
                path, _sum_reducer(weight_maker),
                groupby="perturbation", perturbations=["A"], batch_column="batch",
                statistic_name=f"bad_{label}", chunk_size=3,
                output_path=tmp_path / f"bad_{label}.h5ad", force=True,
            )


def test_perturbation_subset_maps_cells_of_excluded_labels_to_no_group(tmp_path):
    """Cells whose label is not in ``perturbations`` must not join any group.

    The cell-to-group mapping is built from the distinct labels rather than
    per cell; a label missing from the requested subset has to keep coding
    as "unusable", the way the per-cell ``dict.get(label, -1)`` did.
    """
    path, X, labels, batches = _write_data(tmp_path)
    subset = cx.batch_process(
        path, _moment_reducer(), groupby="perturbation", perturbations=["A"],
        batch_column="batch", statistic_name="subset", chunk_size=3,
        cell_chunk_size=4, output_path=tmp_path / "subset.h5ad", force=True,
    )
    subset_values, _, subset_obs, _ = _read_result(subset)
    subset.close()
    assert subset_obs.index.tolist() == ["A"]

    # A file holding only the "A" cells must give the same row: if any "ctrl"
    # or "B" cell had leaked into group A, these would differ.
    keep = labels == "A"
    only_a = tmp_path / "only_a.h5ad"
    ad.AnnData(
        sp.csr_matrix(X[keep]),
        obs=pd.DataFrame(
            {"perturbation": labels[keep], "batch": batches[keep]},
            index=[f"cell_{i}" for i in np.flatnonzero(keep)],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(X.shape[1])]),
    ).write(only_a)
    isolated = cx.batch_process(
        only_a, _moment_reducer(), groupby="perturbation", batch_column="batch",
        statistic_name="isolated", chunk_size=3, cell_chunk_size=4,
        output_path=tmp_path / "isolated.h5ad", force=True,
    )
    isolated_values, _, _, _ = _read_result(isolated)
    isolated.close()
    np.testing.assert_allclose(subset_values, isolated_values)


def test_packed_batches_used_round_trips(tmp_path):
    """The checkpoint's packed bitmap must survive JSON unchanged."""
    rng = np.random.default_rng(3)
    matrix = rng.random((37, 5)) < 0.4
    payload = json.loads(json.dumps(_pack_bool_matrix(matrix)))
    np.testing.assert_array_equal(_unpack_bool_matrix(payload, (37, 5)), matrix)
    # A payload that does not describe this run's grid is refused, not guessed.
    assert _unpack_bool_matrix(payload, (37, 4)) is None
    assert _unpack_bool_matrix(np.argwhere(matrix).tolist(), (37, 5)) is None


def test_untestable_groups_are_found_across_several_weight_slices(tmp_path):
    """The end-of-run weight reduction reads the layer in gene-chunk slices.

    It must report exactly the groups the whole-layer reduction did, with a
    chunk_size small enough that several slices are needed and an untestable
    group sitting alongside testable ones.
    """
    X = np.arange(90, dtype=float).reshape(9, 10)
    obs = pd.DataFrame(
        {
            # "B" shares no batch with the control, so it is untestable;
            # "A" does, so it must survive the same reduction.
            "perturbation": ["ctrl"] * 3 + ["A"] * 3 + ["B"] * 3,
            "batch": ["b1"] * 3 + ["b1"] * 3 + ["b2"] * 3,
        },
        index=[f"c{i}" for i in range(9)],
    )
    path = tmp_path / "mixed.h5ad"
    ad.AnnData(
        X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(10)])
    ).write(path)

    with pytest.warns(UserWarning, match="no usable batch statistics"):
        result = cx.batch_process(
            path, _moment_reducer(), groupby="perturbation", reference="ctrl",
            batch_column="batch", mode="comparison", statistic_name="mixed",
            chunk_size=3, cell_chunk_size=2,
            output_path=tmp_path / "mixed_result.h5ad", force=True,
        )
    values, weights, obs_result, uns = _read_result(result)
    result.close()

    assert uns["stratified_n_untestable_perturbations"] == 1
    row = {label: i for i, label in enumerate(obs_result.index)}
    assert np.isnan(values[row["B"]]).all()
    assert np.equal(weights[row["B"]], 0).all()
    assert not np.isnan(values[row["A"]]).any()
    assert obs_result["n_batches_used"].tolist() == [1, 0]


def test_resume_keeps_the_stored_chunk_size_when_it_was_auto_selected(tmp_path):
    """An auto chunk_size must follow the output being resumed, not the budget.

    ``chunk_size`` is auto-selected from ``memory_limit_gb``, so resuming
    under a different memory allocation would pick different gene-chunk
    boundaries, fail the metadata match, and overwrite the partial output
    the call was asked to continue.
    """
    path, *_ = _write_data(tmp_path)
    common = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        cell_chunk_size=100,
    )
    output_path = tmp_path / "resume_auto_cs.h5ad"
    with pytest.raises(RuntimeError, match="Reducer failed"):
        cx.batch_process(
            path, _crashing_reducer(crash_after_updates=9 * 2 + 3),
            output_path=output_path, chunk_size=2, force=True, **common,
        )
    with h5py.File(output_path, "r") as f:
        assert int(np.asarray(f["uns/chunk_size"][()]).item()) == 2

    # Auto chunk_size under a memory budget that would pick a different
    # width: the run must adopt 2 and continue, with no overwrite warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        resumed = cx.batch_process(
            path, _moment_reducer(), output_path=output_path, resume=True,
            memory_limit_gb=8.0, **common,
        )
    resumed_values = np.asarray(resumed.backed.X[:]).copy()
    resumed_uns = dict(resumed.backed.uns)
    resumed.close()
    assert int(np.asarray(resumed_uns["chunk_size"]).item()) == 2

    reference = cx.batch_process(
        path, _moment_reducer(), output_path=tmp_path / "resume_auto_ref.h5ad",
        chunk_size=2, force=True, **common,
    )
    reference_values = np.asarray(reference.backed.X[:]).copy()
    reference.close()
    np.testing.assert_allclose(resumed_values, reference_values)


def test_resumable_run_warns_that_the_converted_copy_is_rebuilt_each_restart(tmp_path):
    """resume=True plus a converting policy is a per-restart cost, so it warns.

    The temporary fast-axis copy lives only for one call, so a run that needs
    several restarts -- which is what resume exists for -- pays the whole
    conversion again before any new chunk starts.
    """
    path, *_ = _write_data(tmp_path, sparse=True)  # CSR
    common = dict(
        groupby="perturbation", batch_column="batch", chunk_size=2,
        cell_chunk_size=20, format_mismatch_policy="convert",
    )
    with pytest.warns(UserWarning, match="rebuilt from scratch on every resume"):
        result = cx.batch_process(
            path, _moment_reducer(), statistic_name="resumable_csr", resume=True,
            output_path=tmp_path / "resumable_csr.h5ad", **common,
        )
    result.close()

    # Not a resumable run: converting is a one-off, so no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cx.batch_process(
            path, _moment_reducer(), statistic_name="oneshot_csr", force=True,
            output_path=tmp_path / "oneshot_csr.h5ad", **common,
        )
    result.close()

    # A source already on its fast axis converts nothing, so resume is free.
    convert_to_csc(path, output_path=tmp_path / "csc_src.h5ad", verbose=False).close()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = cx.batch_process(
            tmp_path / "csc_src.h5ad", _moment_reducer(),
            statistic_name="resumable_csc", resume=True,
            output_path=tmp_path / "resumable_csc.h5ad", **common,
        )
    result.close()


def _write_one_batch_per_group(tmp_path: Path) -> Path:
    """Three groups, three batches, each group present in exactly one batch."""
    rng = np.random.default_rng(5)
    labels: list[str] = []
    batches: list[str] = []
    rows: list[np.ndarray] = []
    for index, (group, batch) in enumerate((("A", "b1"), ("B", "b2"), ("C", "b3"))):
        rows.extend(rng.normal(loc=index, scale=0.5, size=(6, 7)))
        labels.extend([group] * 6)
        batches.extend([batch] * 6)
    X = np.asarray(rows, dtype=np.float64)
    obs = pd.DataFrame(
        {"perturbation": labels, "batch": batches},
        index=[f"cell_{i}" for i in range(X.shape[0])],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(X.shape[1])])
    path = tmp_path / "one_batch_per_group.h5ad"
    ad.AnnData(sp.csr_matrix(X), obs=obs, var=var).write(path)
    return path


def test_restart_from_scratch_does_not_inherit_the_stale_batches_used_grid(tmp_path):
    """A resume that restarts from scratch must recount batches, not adopt
    the discarded run's grid.

    Regression test: the checkpoint was read before the metadata check and
    never cleared, so the branch that deletes the checkpoint and recreates
    the output still restored `batches_used` from it -- seeding the fresh
    run with another run's counts and re-persisting them. The grid's shape
    check cannot catch this: it passes whenever the groups and batches are
    unchanged, which is exactly the common mismatch case (a regenerated
    source, or a different chunk_size).
    """
    path = _write_one_batch_per_group(tmp_path)
    common = dict(
        groupby="perturbation", batch_column="batch", statistic_name="std",
        cell_chunk_size=100,
    )
    reference = cx.batch_process(
        path, _moment_reducer(), output_path=tmp_path / "reference_grid.h5ad",
        chunk_size=3, force=True, **common,
    )
    truth = np.asarray(reference.backed.obs["n_batches_used"]).copy()
    reference.close()
    assert truth.tolist() == [1, 1, 1]  # each group is in one batch only

    # An earlier run under a different chunk_size, whose checkpoint claims
    # every group used every batch. The source is then touched: a finished
    # output is reused across chunk widths, so only a changed source sends
    # this call down the resume path to the mismatch it is testing.
    output_path = tmp_path / "stale_grid.h5ad"
    first = cx.batch_process(
        path, _moment_reducer(), output_path=output_path,
        chunk_size=2, force=True, **common,
    )
    first.close()
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    output_path.with_suffix(".progress.json").write_text(json.dumps({
        "total_gene_chunks": 4,
        "last_gene_chunk": 1,
        "batches_used": _pack_bool_matrix(np.ones((3, 3), dtype=bool)),
        "method": "batch_process",
        "statistic_name": "std",
        "mode": "group",
        "run_id": cxm_effects_batch._stored_run_id(output_path),  # a checkpoint of this output
    }))

    with pytest.warns(UserWarning, match="does not match this call's parameters"):
        resumed = cx.batch_process(
            path, _moment_reducer(), output_path=output_path,
            chunk_size=3, resume=True, **common,
        )
    restarted = np.asarray(resumed.backed.obs["n_batches_used"]).copy()
    resumed.close()
    np.testing.assert_array_equal(restarted, truth)

    # ... and the count it writes back into the new checkpoint is the real one.
    reopened = cx.batch_process(
        path, _moment_reducer(), output_path=output_path,
        chunk_size=3, resume=True, **common,
    )
    np.testing.assert_array_equal(
        np.asarray(reopened.backed.obs["n_batches_used"]), truth
    )
    reopened.close()


def test_force_overwrites_an_unreadable_output_instead_of_raising(tmp_path):
    """force=True must not be blocked by the output it is about to replace.

    Regression test: the auto chunk_size path learned to read the stored
    chunk_size out of an existing output whenever resume=True, before the
    force check, so force=True on a truncated file (a run killed during the
    placeholder write) raised out of batch_process instead of overwriting.
    """
    path, *_ = _write_data(tmp_path)
    output_path = tmp_path / "truncated.h5ad"
    output_path.write_bytes(b"\x89HDF\r\n\x1a\n truncated")

    result = cx.batch_process(
        path, _moment_reducer(), output_path=output_path,
        groupby="perturbation", batch_column="batch", statistic_name="std",
        cell_chunk_size=100, force=True, resume=True,
    )
    values = np.asarray(result.backed.X[:]).copy()
    result.close()
    assert np.isfinite(values).all()
