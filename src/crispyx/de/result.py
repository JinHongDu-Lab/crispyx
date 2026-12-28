"""A DE result file read as an object: its per-perturbation x per-gene layers, their rank
order, and Scanpy's ``rank_genes_groups`` dict."""

from __future__ import annotations

import dataclasses
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Mapping

import h5py
import numpy as np
import pandas as pd
from anndata.io import write_elem

from .._core.budget import _resolve_memory_limit_bytes
from .._core.checkpoint import KEY, _chunk_rows, _row_blocks
from ..io.backed import AnnData, _FileAt
from ..io.h5 import _read_h5_1d
from .statistics import _rank_order


def _result_keys(*, effect: str, u_statistics: bool = False) -> dict[str, str | None]:
    """Where each field of a DE result lives in its h5ad: the test's own
    effect size (the field ``effect``) in ``X``, the others in layers;
    ``None`` marks a field the test does not have."""
    keys: dict[str, str | None] = {
        "statistics": "layers/z_score",
        "pvalues": "layers/pvalue",
        "pvalues_adj": "layers/pvalue_adj",
        "logfoldchanges": "layers/logfoldchanges",
        "pts": "layers/pts",
        "u_statistics": "layers/u_statistic" if u_statistics else None,
        "auc": None,
        "mean_difference": None,
    }
    keys[effect] = "X"
    return keys


def _keys_of(method: str) -> Mapping[str, str | None]:
    """The result keys of the test that wrote a result, by its stored name."""
    from .methods import METHODS  # the table names the tests, which import this module

    return METHODS[method].keys


def _is_row_key(key) -> bool:
    """Whether ``key`` is an index h5py reads directly: integers and slices
    (with a step of 1), alone or as a tuple."""
    parts = key if isinstance(key, tuple) else (key,)
    return all(
        isinstance(part, (int, np.integer))
        or (isinstance(part, slice) and part.step in (None, 1))
        for part in parts
    )


#: A result matrix this small a share of the memory budget is read into
#: memory on first use and indexed there (as fast as the arrays results used
#: to hold); a larger one is read from the file a block of rows at a time.
_IN_MEMORY_LAYER_FRACTION = 0.01


class _ResultLayer(_FileAt, np.lib.mixins.NDArrayOperatorsMixin):
    """One ``(n_groups, n_genes)`` matrix of a DE result file.

    A matrix within :data:`_IN_MEMORY_LAYER_FRACTION` of the memory budget
    -- any result on a personal machine, short of a genome-wide screen --
    is read whole on first use and kept, re-read if the same call has
    written the file again; the result of another call there raises.
    A larger one is read on access: indexing by rows or slices reads only
    what it selects, so ``result.pvalues[i]`` costs one row however large
    the result is; any other use (``np.asarray``, arithmetic, fancy
    indexing) reads the whole matrix, as an explicit request for all of it.
    """

    def __init__(self, path: Path, key: str) -> None:
        self._name_file(path)
        self.key = key
        with h5py.File(self.path, "r") as handle:
            self._call = _uns_value(handle["uns"], f"{KEY}/fingerprint")
            self.shape = tuple(handle[key].shape)
            self.dtype = handle[key].dtype
        nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self._in_memory = nbytes <= _IN_MEMORY_LAYER_FRACTION * _resolve_memory_limit_bytes(None)
        self._values: np.ndarray | None = None
        self._identity: tuple | None = None

    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(np.prod(self.shape)))

    def __len__(self) -> int:
        return self.shape[0]

    @contextmanager
    def _open(self):
        """The file, if it still holds the result this object is of: its
        groups and genes were read when it was made."""
        with h5py.File(self.path, "r") as handle:
            if _uns_value(handle["uns"], f"{KEY}/fingerprint") != self._call:
                raise RuntimeError(
                    f"{self.path} now holds the result of another call, which replaced the one this object was "
                    "returned for: give each call its own output_path to keep both"
                )
            yield handle

    def _loaded(self) -> np.ndarray | None:
        """The whole matrix, when it is small enough to keep: read once and
        again only if the file has been replaced or rewritten since."""
        if not self._in_memory:
            return None
        stat = os.stat(self.path)
        identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self._values is None or identity != self._identity:
            with self._open() as handle:
                self._values = handle[self.key][()]
            self._identity = identity
        return self._values

    def __getitem__(self, key) -> np.ndarray:
        values = self._loaded()
        if values is not None:
            return values[key].copy() if isinstance(values[key], np.ndarray) else values[key]
        with self._open() as handle:
            dataset = handle[self.key]
            if _is_row_key(key):
                return dataset[key]
            return dataset[()][key]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        values = self._loaded()
        if values is not None:
            values = values.copy()
        else:
            with self._open() as handle:
                values = handle[self.key][()]
        return values if dtype is None else values.astype(dtype, copy=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = tuple(np.asarray(x) if isinstance(x, _ResultLayer) else x for x in inputs)
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getattr__(self, name: str):
        # Any other ndarray attribute (``.ravel()``, ``.mean()``, ``.T``)
        # works on the whole matrix, read for it.
        if name.startswith("_") or name in ("path", "key", "shape", "dtype"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.key} {self.shape} {self.dtype} of {self.path}>"


class _RankOrder(_ResultLayer):
    """Each group's genes in ranked order (:func:`_rank_order` of the
    statistics: by score against the rest, as Scanpy ranks, by magnitude
    against a control, where Scanpy still ranks by score), computed for the
    rows asked for rather than stored."""

    def __init__(self, statistics: _ResultLayer, reference: str | None) -> None:
        self._name_file(statistics.path)
        self.key = statistics.key
        self.shape, self.dtype = statistics.shape, np.dtype(np.intp)
        self._statistics = statistics
        self._reference = reference

    def __getitem__(self, key) -> np.ndarray:
        rows, columns = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if not _is_row_key(rows):
            return np.asarray(self)[key]
        order = _rank_order(self._statistics[rows], reference=self._reference)
        return order[(Ellipsis, *columns)] if columns else order

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        n_rows, n_genes = self.shape
        out = np.empty(self.shape, dtype=np.intp)
        with h5py.File(self.path, "r") as handle:
            chunk_rows = _chunk_rows(handle[self.key])
        for sl in _row_blocks(n_rows, n_genes, chunk_rows):
            out[sl] = self[sl]
        return out if dtype is None else out.astype(dtype, copy=False)


@dataclass
class DifferentialExpressionResult:
    """One perturbation's per-gene results; see :class:`~crispyx.RankGenesGroupsResult`
    for what each field holds."""

    genes: pd.Index
    logfoldchanges: np.ndarray
    statistic: np.ndarray
    pvalue: np.ndarray
    method: str
    perturbation: str
    pvalue_adj: np.ndarray | None = None
    auc: np.ndarray | None = None
    mean_difference: np.ndarray | None = None
    result: AnnData | None = field(default=None, repr=False)

    @property
    def result_path(self) -> Path:
        """Path to the on-disk result file.

        Returns
        -------
        Path
            Absolute path to the ``.h5ad`` file backing the result.

        Raises
        ------
        AttributeError
            If the result AnnData has not been initialised.
        """
        if self.result is None:
            raise AttributeError("Result AnnData has not been initialised.")
        return self.result.path

    def __getstate__(self) -> dict:
        """Exclude the AnnData file handle from the pickle payload."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name != "result"
        }

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle; ``result`` is set to ``None`` (no open file handle)."""
        for key, value in state.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "result", None)


class RankGenesGroupsResult(_FileAt, Mapping[str, DifferentialExpressionResult]):
    """Per-perturbation x per-gene DE results, backed by the result file.

    Rows follow ``groups``. The matrices are read from the file on access
    (see ``_ResultLayer``): ``result.pvalues[i]`` and ``result[label]``
    read one perturbation's row, and ``np.asarray(result.pvalues)`` reads
    the whole matrix. ``order`` ranks each row's genes by ``|statistics|``,
    or by ``statistics`` (up-regulated first, as Scanpy's markers) when the
    reference is ``"rest"``, computed for the rows read.

    ``logfoldchanges`` is the log2 fold change of mean expression for every
    method: for ``wilcoxon_test`` and ``t_test``,
    ``log2((expm1(mean_pert) + 1e-9) / (expm1(mean_ctrl) + 1e-9))`` on the
    log1p input (Scanpy's convention); for ``nb_glm_test``, the fitted
    perturbation coefficient on the log2 scale (``lfc_base="ln"``: natural
    log). The method-specific effect sizes are ``auc`` (``wilcoxon_test``:
    ``U / (n_pert * n_ctrl)``, the probability that a perturbed cell
    exceeds a control cell, 0.5 for no shift), ``u_statistics``
    (``wilcoxon_test``: the Mann-Whitney U) and ``mean_difference``
    (``t_test``: the difference of means on the input's own scale); each is
    ``None`` for the other methods.

    Parameters
    ----------
    path
        A result file a test wrote; the tests return this object for it.
    """

    def __init__(self, path: Path) -> None:
        self._name_file(path)
        with h5py.File(self.path, "r") as handle:
            self.groups = [str(g) for g in _h5_index(handle["obs"])]
            self.genes = pd.Index([str(g) for g in _h5_index(handle["var"])])
            uns = handle["uns"]
            self.method = _uns_value(uns, "method", "wilcoxon")
            self.control_label = _uns_value(uns, "control_label")
            self.groupby = _uns_value(uns, "perturbation_column")
            self.pvalue_correction = _uns_value(uns, "pvalue_correction", "benjamini-hochberg")
            self.tie_correct = bool(_uns_value(uns, "tie_correct", self.method == "wilcoxon"))
            per_group = "pts_rest" in handle["layers"]
            if not per_group:
                pts_rest = np.asarray(handle["var/pts_rest"][()], dtype=np.float32)
        for name, key in _keys_of(self.method).items():
            setattr(self, name, None if key is None else _ResultLayer(self.path, key))
        self.pts_rest = (
            _ResultLayer(self.path, "layers/pts_rest") if per_group
            else np.broadcast_to(pts_rest, (len(self.groups), len(self.genes)))
        )
        self.order = _RankOrder(self.statistics, self.control_label)
        self.result: AnnData | None = AnnData(self.path)

    @property
    def result_path(self) -> Path:
        return self.path

    def check_file(self) -> None:
        """Raise if another call's result has replaced this one's file."""
        with self.statistics._open():
            pass

    def __getstate__(self) -> dict:
        """Exclude the AnnData file handle from the pickle payload."""
        return {k: v for k, v in super().__getstate__().items() if k != "result"}

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle; ``result`` is ``None`` (no open file handle)."""
        super().__setstate__(state)
        self.result = None

    def __getitem__(self, key: str) -> DifferentialExpressionResult:
        """Return per-gene DE results for a single perturbation group, read
        from the file.

        Parameters
        ----------
        key : str
            Perturbation group name.

        Returns
        -------
        DifferentialExpressionResult
            Results for the requested group.
        """
        try:
            row = self.groups.index(str(key))
        except ValueError:
            raise KeyError(key) from None
        return DifferentialExpressionResult(
            genes=self.genes,
            logfoldchanges=self.logfoldchanges[row],
            statistic=self.statistics[row],
            pvalue=self.pvalues[row],
            method=self.method,
            perturbation=self.groups[row],
            pvalue_adj=self.pvalues_adj[row],
            auc=None if self.auc is None else self.auc[row],
            mean_difference=None if self.mean_difference is None else self.mean_difference[row],
            result=self.result,
        )

    def __iter__(self):  # type: ignore[override]
        """Iterate over perturbation group names."""
        return iter(self.groups)

    def __len__(self) -> int:
        """Return the number of perturbation groups."""
        return len(self.groups)

    def to_rank_genes_groups_dict(self) -> dict:
        """Convert results to Scanpy-compatible ``rank_genes_groups`` dict.

        Reads every matrix into memory.

        Returns
        -------
        dict
            Dictionary with keys ``'params'``, ``'names'``, ``'scores'``,
            ``'logfoldchanges'``, ``'pvals'``, ``'pvals_adj'``, ``'pts'``,
            ``'pts_rest'``, ``'full'``, and ``'u_stat'`` and ``'auc'`` when
            the method has them (``wilcoxon_test``).
            Each value (except ``'params'`` and ``'full'``) is a NumPy
            record array sorted by descending absolute score, or by
            descending score when the reference is ``"rest"``.
        """
        full = self.to_full_order_dict()
        order = np.asarray(self.order)

        def to_recarray(matrix: np.ndarray) -> np.recarray:
            arrays = [matrix[idx] for idx in range(matrix.shape[0])]
            return np.rec.fromarrays(arrays, names=self.groups)

        rank_genes_groups = {
            "params": {
                "groupby": self.groupby,
                "method": self.method,
                "reference": self.control_label,
                "tie_correct": self.tie_correct,
                "corr_method": self.pvalue_correction,
            },
            "names": to_recarray(self.genes.to_numpy()[order].astype(object)),
        }
        for name, values in full.items():
            rank_genes_groups[name] = to_recarray(np.take_along_axis(values, order, axis=1))
        rank_genes_groups["full"] = full
        return rank_genes_groups

    def to_full_order_dict(self) -> dict:
        """Return unsorted matrices keyed by statistic name.

        Unlike :meth:`to_rank_genes_groups_dict`, values are in the
        original gene order (not sorted by score). Reads every matrix into
        memory.

        Returns
        -------
        dict
            Keys: ``'scores'``, ``'pvals'``, ``'pvals_adj'``,
            ``'logfoldchanges'``, ``'pts'``, ``'pts_rest'``, and ``'u_stat'``
            and ``'auc'`` when the method has them.  Each value is a 2-D
            ``(n_groups, n_genes)`` NumPy array.
        """
        full = {
            "scores": np.asarray(self.statistics),
            "pvals": np.asarray(self.pvalues),
            "pvals_adj": np.asarray(self.pvalues_adj),
            "logfoldchanges": np.asarray(self.logfoldchanges),
            "pts": np.asarray(self.pts),
            "pts_rest": np.array(self.pts_rest),
        }
        if self.u_statistics is not None:
            full["u_stat"] = np.asarray(self.u_statistics)
        if self.auc is not None:
            full["auc"] = np.asarray(self.auc)
        return full


def _h5_index(group: h5py.Group) -> np.ndarray:
    """The index of an anndata dataframe group (``obs`` / ``var``)."""
    key = group.attrs.get("_index", "_index")
    if isinstance(key, (bytes, np.bytes_)):
        key = key.decode()
    return np.array([v.decode() if isinstance(v, bytes) else v for v in _read_h5_1d(group[key])])


def _uns_value(uns: h5py.Group, key: str, default=None):
    """A scalar ``uns`` entry, as anndata writes it (a scalar dataset) or as
    an attribute."""
    if key in uns.attrs:
        value = uns.attrs[key]
    elif key in uns:
        value = uns[key][()]
    else:
        return default
    if hasattr(value, "item"):
        value = value.item()
    return value.decode() if isinstance(value, bytes) else value


def _counts_path_entry(counts: str | Path, result: str | Path) -> str:
    """``uns["original_dataset_path"]`` of the result at ``result``: the
    counts it was computed from, named relative to the result's folder, so
    any working directory reaches them (:func:`_recorded_counts_path`), and
    with ``/`` on every platform; absolute where no relative name exists
    (across Windows drives). Both have their symlinks resolved: the system
    climbs ``..`` from where a folder really is, and counts reached through a
    symlink stay the file it pointed to."""
    target = os.path.realpath(counts)
    try:
        name = os.path.relpath(target, os.path.realpath(Path(result).parent))
    except ValueError:  # different drives on Windows: no relative name exists
        name = target
    return PurePath(name).as_posix()


def _counts_path_entries(counts: str | Path, result: str | Path) -> dict[str, str]:
    """The ``uns`` entries of the result at ``result`` that name the counts
    it was computed from: their path relative to the result's folder
    (:func:`_counts_path_entry`) and their absolute path, each tried in turn
    (:func:`_recorded_counts_path`)."""
    return {
        "original_dataset_path": _counts_path_entry(counts, result),
        "original_dataset_absolute_path": PurePath(os.path.realpath(counts)).as_posix(),
    }


def _counts_entries(counts: str | Path, result: str | Path) -> dict[str, str | int]:
    """The ``uns`` entries of the result at ``result`` that record the counts
    it was computed from, for :func:`~crispyx.tl.shrink_lfc`'s refit: their
    paths (:func:`_counts_path_entries`), and their size and modification
    time, which identify them as crispyx identifies any input it reuses
    (:func:`_size_and_mtime`)."""
    stat = os.stat(counts)
    return {
        **_counts_path_entries(counts, result),
        "original_dataset_size": stat.st_size,
        "original_dataset_mtime_ns": stat.st_mtime_ns,
    }


def _size_and_mtime(path: str | Path) -> tuple[int, int] | None:
    """The size and modification time of the file at ``path``, which tell
    the counts a result was computed from from any other file; ``None`` when
    there is none."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _recorded_counts_identity(uns: h5py.Group) -> tuple[int, int] | None:
    """The size and modification time ``uns`` of a result records of its
    counts (:func:`_counts_entries`); ``None`` for a result written before
    crispyx 0.3.0, which names its counts by path alone."""
    size = _uns_value(uns, "original_dataset_size")
    mtime_ns = _uns_value(uns, "original_dataset_mtime_ns")
    return None if size is None or mtime_ns is None else (size, mtime_ns)


#: Symlinks followed from a result to the file it is, as Linux follows them.
_MAX_LINKS = 40


def _result_folders(result: Path) -> list[Path]:
    """The folders the counts of the result at ``result`` may be named
    relative to (:func:`_counts_path_entry`): that of the file it is, any
    symlink to it resolved, then of each link on the way there, from
    ``result`` on -- where the result was written, if it has since been
    linked from elsewhere or moved into a store, such as git-annex's, that
    leaves a link in its place."""
    folders = [Path(os.path.realpath(result)).parent]
    link = result
    for _ in range(_MAX_LINKS):
        folders.append(Path(os.path.realpath(link.parent)))
        if not link.is_symlink():
            break
        link = link.parent / os.readlink(link)  # an absolute target replaces the folder
    return list(dict.fromkeys(folders))


def _named_counts_paths(uns: h5py.Group, result: str | Path) -> list[Path]:
    """Where ``uns`` of the result at ``result`` says its counts are: their
    relative path read against each folder of :func:`_result_folders`, then
    their absolute path."""
    entry = _uns_value(uns, "original_dataset_path")
    absolute = _uns_value(uns, "original_dataset_absolute_path")
    named = [] if entry is None else [folder / entry for folder in _result_folders(Path(result))]
    return named if absolute is None else [*named, Path(absolute)]


def _input_paths(uns: h5py.Group, result: str | Path) -> list[Path]:
    """Every file the result at ``result`` may have been computed from: the
    counts it names (:func:`_named_counts_paths`), and the test's own input,
    which its provenance names, as those are a sorted copy of it when the
    test made one: beside the input, so looked for there too, for a project
    moved whole."""
    named = _named_counts_paths(uns, result)
    source = json.loads(_uns_value(uns, f"{KEY}/fingerprint", "{}")).get("source")
    return named if source is None else [*named, Path(source), *(path.parent / Path(source).name for path in named)]


def _recorded_counts_path(uns: h5py.Group, result: str | Path) -> Path | None:
    """The counts :func:`_counts_entries` recorded in ``uns`` of the result
    at ``result``: the first of :func:`_named_counts_paths` that holds
    a file of their size and modification time -- so a project moved whole,
    or a result moved away from counts that stayed, still finds them.
    ``None`` when none does (moved, copied or written again since), or when
    the result records no size and time (written before crispyx 0.3.0)."""
    identity = _recorded_counts_identity(uns)
    if identity is None:
        return None
    return next((path for path in _named_counts_paths(uns, result) if _size_and_mtime(path) == identity), None)


def _scanpy_fields(method: str) -> dict[str, str]:
    """The matrices of a ``method`` result that Scanpy's ``rank_genes_groups``
    copies, by key, under its name for each."""
    keys = _keys_of(method)
    fields = {
        "scores": keys["statistics"], "pvals": keys["pvalues"], "pvals_adj": keys["pvalues_adj"],
        "logfoldchanges": keys["logfoldchanges"], "pts": keys["pts"],
        "u_stat": keys["u_statistics"], "auc": keys["auc"],
    }
    return {name: key for name, key in fields.items() if key is not None}


def _scanpy_itemsize(method: str, matrices: Mapping[str, "np.typing.DTypeLike"]) -> int:
    """Bytes per perturbation and gene that :func:`_write_scanpy_rank_genes_groups`
    adds to a ``method`` result with these ``matrices`` (by key, with their
    dtypes): a copy of each of :func:`_scanpy_fields`, ``pts_rest`` (a layer,
    or else the float32 column of ``var``) and the rank order."""
    copied = sum(np.dtype(matrices[key]).itemsize for key in _scanpy_fields(method).values())
    return copied + np.dtype(matrices.get("layers/pts_rest", np.float32)).itemsize + np.dtype(np.intp).itemsize


def _write_scanpy_rank_genes_groups(path: Path, *, method: str) -> None:
    """Write Scanpy's ``uns/rank_genes_groups`` into the DE result at
    ``path`` from its own layers, a block of groups at a time, so it is
    written however large the result is.

    Arrays are in full matrix order (groups x genes) under
    ``uns/rank_genes_groups/full``, with their :func:`_rank_order` beside them. This
    avoids the recarray format, which hits HDF5 header size limits at ~2000+
    groups.
    """
    fields = _scanpy_fields(method)
    with h5py.File(path, "r+") as handle:
        groups = [str(g) for g in _h5_index(handle["obs"])]
        uns = handle["uns"]
        params = {
            "groupby": _uns_value(uns, "perturbation_column"),
            "method": method,
            "reference": _uns_value(uns, "control_label"),
            "tie_correct": bool(_uns_value(uns, "tie_correct", method == "wilcoxon")),
            "corr_method": _uns_value(uns, "pvalue_correction", "benjamini-hochberg"),
        }
        if "pts_rest" in handle["layers"]:
            fields["pts_rest"] = "layers/pts_rest"
        else:
            pts_rest = np.asarray(handle["var/pts_rest"][()], dtype=np.float32)
        n_groups, n_genes = handle["X"].shape
        if "rank_genes_groups" in uns:
            del uns["rank_genes_groups"]
        rgg = uns.create_group("rank_genes_groups")
        full = rgg.create_group("full")
        for sl in _row_blocks(n_groups, n_genes, _chunk_rows(handle["X"])):
            block = {name: handle[key][sl] for name, key in fields.items()}
            if "pts_rest" not in block:
                block["pts_rest"] = np.broadcast_to(pts_rest, block["pts"].shape)
            block["order"] = _rank_order(block["scores"], reference=params["reference"])
            for name, values in block.items():
                target = rgg if name == "order" else full
                if name not in target:
                    target.create_dataset(name, shape=(n_groups, n_genes), dtype=values.dtype)
                target[name][sl] = values
        write_elem(rgg, "names", np.array(groups, dtype=object))
        params_group = rgg.create_group("params")
        for key, value in params.items():
            params_group.attrs[key] = value
