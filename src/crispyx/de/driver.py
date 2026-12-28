"""What every DE test shares: its fingerprint and the reuse of an existing result, the resumable
result file it fills, and the finish (adjusted p-values, Scanpy's format, the summary)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import write_elem

from .._core.budget import estimate_bytes
from .._core.checkpoint import (
    SCHEMAS,
    ResumableRun,
    _chunk_rows,
    _create_unfilled_array,
    _row_blocks,
    call_fingerprint,
    reusable,
    stamp,
    write_stamp,
)
from .._core.grouping import REST, UNLABELLED, canonical_call_args
from .._version import __version__
from ..io.backed import resolve_data_path, resolve_output_path
from ..io.h5 import write_obs
from .result import RankGenesGroupsResult, _scanpy_itemsize, _write_scanpy_rank_genes_groups
from .statistics import _adjust_pvalue_matrix


def _group_row_indices(labels: np.ndarray, groups: Iterable[str]) -> dict[str, np.ndarray]:
    """Ascending row indices of every label in ``groups``, in one pass.

    Equivalent to ``{g: np.where(labels == g)[0] for g in groups}`` but
    ``O(n_cells log n_cells)`` instead of ``O(n_cells * n_groups)`` string
    comparisons -- minutes versus seconds for ~18k groups over ~2M cells.
    """
    codes, uniques = pd.factorize(labels)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    bounds = np.arange(len(uniques) + 1)
    starts = np.searchsorted(sorted_codes, bounds[:-1], side="left")
    ends = np.searchsorted(sorted_codes, bounds[1:], side="left")
    position = {str(label): i for i, label in enumerate(uniques)}
    empty = np.empty(0, dtype=np.intp)
    out: dict[str, np.ndarray] = {}
    for group in groups:
        i = position.get(str(group))
        out[group] = order[starts[i]:ends[i]] if i is not None else empty
    return out


#: Arguments that change how a DE call runs but not what it writes; a
#: finished result or a checkpoint from a call differing only in these is
#: still reused. The memory and chunking knobs belong here because rerunning
#: with a lower ``memory_limit_gb`` is the natural response to an OOM kill.
#: ``data`` is identified by the fingerprint's source path, size and mtime.
_OPERATIONAL_ARGS = frozenset({
    "data", "verbose", "resume", "checkpoint_interval", "n_jobs",
    "profiling", "force", "output_path", "data_name",
    "format_mismatch_policy", "memory_limit_gb",
    "cell_chunk_size", "chunk_size",
})


def _start(
    data, call_args: dict, *, method: str, data_name: str | None, output_path: str | Path | None,
    perturbation_column: str, control_label: str | None, force: bool, verbose: int | bool,
    suffix: str | None = None,
) -> tuple[Path, Path, dict, RankGenesGroupsResult | None]:
    """The start every DE test shares, before it reads any data.

    Returns the input's path; the output's (``output_path``, or named from
    ``data_name`` or the input and ``suffix``, by default ``method``); the
    call's identity, stamped into its result (see
    :func:`~crispyx._core.checkpoint.call_fingerprint`), with the grouping
    column and control as resolved from their aliases; and the result already
    at the output when a call with this identity wrote it and ``force`` is
    off, else ``None``.
    """
    path = resolve_data_path(data)
    output_path = resolve_output_path(path, suffix=suffix or method, data_name=data_name, output_path=output_path)
    call_args = canonical_call_args(
        call_args, perturbation_column=perturbation_column, control_label=control_label,
    )
    fingerprint = call_fingerprint(path, call_args, _OPERATIONAL_ARGS, method=method)
    if force or not reusable(output_path, "de_result", fingerprint, verbose):
        return path, output_path, fingerprint, None
    return path, output_path, fingerprint, RankGenesGroupsResult(output_path)


def _checkpoint_fingerprint(fingerprint: dict, **extra) -> dict:
    """A checkpoint's identity: the result ``fingerprint`` without
    ``scanpy_format``, which only changes the final write, plus the result
    schema the saved values are in and the crispyx version that computed
    them (a run interrupted under an older layout or release is restarted,
    not finished by this one), and ``extra``, what the saved progress also
    depends on (e.g. the gene chunk width it is counted in)."""
    params = {k: v for k, v in fingerprint["params"].items() if k != "scanpy_format"}
    return {**fingerprint, "params": params, "schema": SCHEMAS["de_result"], "crispyx": __version__, **extra}


def _resumable_result(
    output_path: Path,
    checkpoint_path: Path,
    *,
    fingerprint: dict,
    resume: bool,
    obs: pd.DataFrame,
    var: pd.DataFrame,
    uns: dict,
    matrices: Mapping[str, "np.typing.DTypeLike"],
    chunks: tuple[int, int] | None = None,
) -> ResumableRun:
    """The :class:`ResumableRun` of a DE result: an h5ad with ``obs``,
    ``var`` and ``uns`` and its unfilled ``matrices`` (``X`` and the layers,
    by key, with their dtypes), one row per ``obs`` row and one column per
    ``var`` row, filled in place as the run computes them; contiguous, or in
    HDF5 ``chunks``."""
    shape = (len(obs), len(var))
    datasets = {key: (shape, dtype) for key, dtype in matrices.items()}

    def scaffold(path: Path) -> None:
        ad.AnnData(obs=obs, var=var, uns=uns).write(path)
        with h5py.File(path, "r+") as handle:
            for key, (shape_, dtype) in datasets.items():
                _create_unfilled_array(handle, key, shape_, dtype, chunks)

    return ResumableRun(
        output_path, checkpoint_path, fingerprint=fingerprint, resume=resume,
        scaffold=scaffold, datasets=datasets,
    )


def _result_disk_bytes(
    n_groups: int, n_genes: int, matrices: Mapping[str, "np.typing.DTypeLike"], *, method: str, scanpy_format: bool,
    chunks: tuple[int, int] | None = None,
) -> float:
    """Disk a DE run needs: its result file, filled in place and renamed to
    the output when the run finishes. Its ``matrices``, one row per
    perturbation and one column per gene, are nearly all of it, as is
    Scanpy's copy of them with ``scanpy_format``. Matrices stored in HDF5
    ``chunks`` (:func:`_resumable_result`) take every chunk whole, the edge
    chunks too, so their rows and columns count up to the chunk grid;
    Scanpy's copy is contiguous. The run's low-disk warning and
    ``estimate_disk_usage`` both use this."""
    rows, columns = (n_groups, n_genes) if chunks is None else (
        -(-n_groups // chunks[0]) * chunks[0], -(-n_genes // chunks[1]) * chunks[1]
    )
    nbytes = estimate_bytes(rows, columns, itemsize=sum(np.dtype(dtype).itemsize for dtype in matrices.values()))
    if scanpy_format:
        nbytes += estimate_bytes(n_groups, n_genes, itemsize=_scanpy_itemsize(method, matrices))
    return nbytes


def _adjust_pvalues_in_file(handle: h5py.File, corr_method: str) -> None:
    """Fill ``layers/pvalue_adj`` from ``layers/pvalue``, a block of rows at
    a time (the correction is per row)."""
    pvalues, adjusted = handle["layers/pvalue"], handle["layers/pvalue_adj"]
    for sl in _row_blocks(*pvalues.shape, _chunk_rows(pvalues)):
        adjusted[sl] = _adjust_pvalue_matrix(pvalues[sl], corr_method)


def _finish_result(
    run: ResumableRun,
    output_path: Path,
    *,
    obs: pd.DataFrame,
    method: str,
    corr_method: str,
    scanpy_format: bool,
    fingerprint: dict,
    uns: dict | None = None,
) -> RankGenesGroupsResult:
    """Complete the run's result file and move it to ``output_path``: the
    adjusted p-values, ``obs["n_genes_tested"]``, any late ``uns`` entries,
    Scanpy's ``rank_genes_groups`` when asked for, and the provenance stamp,
    which goes last so the file only reads as reusable once it is whole."""
    _adjust_pvalues_in_file(run.file, corr_method)
    run.close()
    work = run.work_path
    with h5py.File(work, "r") as handle:
        obs = obs.assign(n_genes_tested=_count_tested(handle["layers/pvalue"]))
    write_obs(work, obs)
    if uns:
        with h5py.File(work, "r+") as handle:
            for key, value in uns.items():
                if key in handle["uns"]:
                    del handle["uns"][key]
                write_elem(handle["uns"], key, value)
    if scanpy_format:
        _write_scanpy_rank_genes_groups(work, method=method)
    write_stamp(work, stamp("de_result", fingerprint))
    run.finish(output_path)
    return RankGenesGroupsResult(output_path)


def _count_tested(pvalues) -> np.ndarray:
    """Genes tested per perturbation: the finite p-values of each row of
    ``pvalues`` (an array or h5py dataset), read a block of rows at a time so
    a large result is never held whole."""
    n_rows, n_genes = pvalues.shape
    counts = np.empty(n_rows, dtype=np.int64)
    for sl in _row_blocks(n_rows, n_genes, _chunk_rows(pvalues)):
        counts[sl] = np.isfinite(np.asarray(pvalues[sl])).sum(axis=1)
    return counts


def _print_de_summary(
    verbose: int | bool,
    method_name: str,
    n_completed: int,
    n_groups: int,
    n_tested_list: "list[int]",
    n_genes: int,
) -> None:
    """Print verbose ≥ 1 summary for a DE run (t-test / NB-GLM)."""
    if int(verbose) >= 1 and n_tested_list:
        _mean = int(sum(n_tested_list) / len(n_tested_list))
        _pct = 100.0 * _mean / n_genes if n_genes else 0
        print(
            f"[cx] {method_name}: {n_completed}/{n_groups} perturbations "
            f"complete, mean {_mean}/{n_genes} genes tested ({_pct:.0f}%)"
        )


def _print_de_perturbation_verbose(
    verbose: int | bool,
    label: str,
    n_tested: int,
    n_genes: int,
) -> None:
    """Print verbose ≥ 2 per-perturbation gene-count line."""
    if int(verbose) >= 2:
        _pct = 100.0 * n_tested / n_genes if n_genes else 0
        print(
            f"[cx] {label}: {n_tested}/{n_genes} genes tested "
            f"({_pct:.0f}%), {n_genes - n_tested} filtered"
        )


def _result_obs(candidates: list[str], perturbation_column: str) -> pd.DataFrame:
    """The ``obs`` of a DE result: one row per perturbation, the label as the
    index and as the ``perturbation_column`` column. The column is the index
    itself, so the two agree in values and dtype even when empty (anndata
    refuses the shared name otherwise; a list or array would type an empty
    column differently)."""
    obs_index = pd.Index(candidates, name="perturbation").astype(str)
    obs = pd.DataFrame(index=obs_index)
    obs[perturbation_column] = obs_index.copy()
    return obs


def _check_rest_labels(labels: np.ndarray) -> None:
    """Raise unless ``reference="rest"`` is unambiguous and leaves every group
    a rest: no group is named "rest", and at least two are labelled."""
    if (labels == REST).any():
        raise ValueError(
            "reference='rest' compares each group with all other cells, but a group is named 'rest': "
            "rename it to compare each group with all others, or to use it as the control"
        )
    if pd.unique(labels[labels != UNLABELLED]).size < 2:
        raise ValueError("reference='rest' needs at least two labelled groups: with one, the rest is empty")
