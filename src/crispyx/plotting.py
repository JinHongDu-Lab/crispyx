"""Plotting utilities for crispyx with Scanpy-style helpers.

These functions are designed to work with on-disk AnnData objects and
avoid loading full count matrices into memory.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from ._core.grouping import REST, UNLABELLED, label_strings
from .de.result import RankGenesGroupsResult
from .de.statistics import _rank_order
from .io.backed import AnnData, ensure_gene_symbol_column, read_backed, resolve_data_path
from .io.h5 import load_obs, load_var
from .io.stream import _expression_source, _open_matrix, _selected_columns, iter_matrix_chunks, read_matrix_rows
from .preprocessing.normalize import normalize_total_block
from .preprocessing.qc import QualityControlResult

logger = logging.getLogger(__name__)

PlotInput = str | Path | AnnData | ad.AnnData | RankGenesGroupsResult


# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------


def _decode_strings(values: Iterable) -> list[str]:
    decoded: list[str] = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            decoded.append(value.decode("utf-8"))
        else:
            decoded.append(str(value))
    return decoded


def _decode_scalar(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return _decode_scalar(value.item())
        if value.size == 1:
            return _decode_scalar(value.reshape(-1)[0])
    return value


def _resolve_path(data: PlotInput) -> Path:
    if isinstance(data, RankGenesGroupsResult):
        data.check_file()
        return data.path
    return resolve_data_path(data)


@contextmanager
def _opened(data: PlotInput) -> Iterator[ad.AnnData]:
    """``data`` itself when it is an AnnData, which may hold more than its
    file, or its file open while the block runs: left open, by a call that
    failed say, it would refuse the next write to it."""
    if isinstance(data, ad.AnnData):
        yield data
        return
    backed = read_backed(_resolve_path(data))
    try:
        yield backed
    finally:
        backed.file.close()


def _rows_of_group(de_df: pd.DataFrame, group: str) -> pd.DataFrame:
    """The rows of ``de_df`` for ``group``, when it says whose each row is."""
    if "group" not in de_df.columns:
        return de_df
    rows = de_df[de_df["group"].astype(str) == str(group)]
    if rows.empty and not de_df.empty:
        raise KeyError(f"group {group!r} not found in de_df")
    return rows


def _read_uns_scalar(path: Path, key: str):
    try:
        with h5py.File(path, "r") as handle:
            if "uns" not in handle or key not in handle["uns"]:
                return None
            dataset = handle["uns"][key]
            if not isinstance(dataset, h5py.Dataset):
                return None
            return _decode_scalar(dataset[()])
    except Exception:
        return None


def _read_group_names(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as handle:
        rgg_path = f"uns/{key}"
        if rgg_path in handle:
            rgg = handle[rgg_path]
            if "names" in rgg:
                names_ds = rgg["names"]
                if names_ds.dtype.names is not None:
                    return [str(name) for name in names_ds.dtype.names]
                if names_ds.shape:
                    return _decode_strings(names_ds[()])
    backed = read_backed(path)
    try:
        return backed.obs_names.astype(str).tolist()
    finally:
        backed.file.close()


def _read_gene_names(path: Path) -> np.ndarray:
    backed = read_backed(path)
    try:
        if "genes" in backed.uns:
            genes = np.asarray(backed.uns["genes"]).astype(str)
        else:
            genes = backed.var_names.astype(str).to_numpy()
    finally:
        backed.file.close()
    return genes


def _read_var_column(path: Path, column: str) -> pd.Series | None:
    backed = read_backed(path)
    try:
        if column not in backed.var.columns:
            return None
        return backed.var[column].copy()
    finally:
        backed.file.close()


def _infer_rgg_params(path: Path, key: str) -> dict:
    params: dict[str, object] = {}
    with h5py.File(path, "r") as handle:
        rgg_path = f"uns/{key}"
        if rgg_path in handle:
            rgg = handle[rgg_path]
            if "params" in rgg:
                attrs = rgg["params"].attrs
                for attr in ("groupby", "method", "reference", "tie_correct", "corr_method", "use_raw"):
                    if attr in attrs:
                        params[attr] = _decode_scalar(attrs[attr])
    params.setdefault("groupby", _read_uns_scalar(path, "perturbation_column") or "group")
    params.setdefault("reference", _read_uns_scalar(path, "control_label") or "reference")
    params.setdefault("corr_method", _read_uns_scalar(path, "pvalue_correction") or "benjamini-hochberg")
    params.setdefault("method", _read_uns_scalar(path, "method") or "unknown")
    params.setdefault("tie_correct", False)
    params.setdefault("use_raw", False)
    return params


def _to_recarray(arrays: list[np.ndarray], names: Sequence[str]) -> np.recarray:
    return np.rec.fromarrays(arrays, names=[str(name) for name in names])


def _check_ranked_genes(full: h5py.Group, genes: np.ndarray) -> None:
    """Raise where the rankings are of other genes than the file's, as in a
    copy of a result whose genes were subset: ``uns`` is not."""
    for metric in full:
        if full[metric].shape[1] != len(genes):
            raise ValueError(
                f"uns['rank_genes_groups'] ranks {full[metric].shape[1]:,} genes and the file has {len(genes):,}: its "
                "genes were subset after the test. Delete that entry to read the layers, which were subset with them."
            )


def _build_rgg_from_full(
    rgg: h5py.Group,
    groups: list[str],
    group_indices: list[int],
    genes: np.ndarray,
    n_genes: int | None,
) -> dict:
    full = rgg["full"]
    if "scores" not in full:
        raise KeyError("rank_genes_groups/full is missing required 'scores' dataset")
    _check_ranked_genes(full, genes)

    order_ds = rgg.get("order")
    metrics = [
        key
        for key in (
            "scores",
            "logfoldchanges",
            "pvals",
            "pvals_adj",
            "pts",
            "pts_rest",
            "auc",
            "u_stat",
        )
        if key in full
    ]

    arrays_by_metric: dict[str, list[np.ndarray]] = {metric: [] for metric in metrics}
    name_arrays: list[np.ndarray] = []

    for idx, _group in zip(group_indices, groups):
        if order_ds is not None:
            order = order_ds[idx]
        else:
            order = np.arange(len(genes), dtype=int)
        if n_genes is not None:
            order = order[:n_genes]
        name_arrays.append(genes[order].astype(str))
        for metric in metrics:
            row = full[metric][idx]
            arrays_by_metric[metric].append(np.take(row, order))

    rgg_dict = {
        "names": _to_recarray(name_arrays, groups),
    }
    for metric, arrays in arrays_by_metric.items():
        rgg_dict[metric] = _to_recarray(arrays, groups)
    return rgg_dict


def _build_rgg_from_recarray(
    rgg: h5py.Group,
    groups: list[str],
    n_genes: int | None,
) -> dict:
    names_ds = rgg["names"]
    names_arr = names_ds[()]
    available = list(names_arr.dtype.names or [])
    if not available:
        raise KeyError("rank_genes_groups names dataset is not structured")

    for group in groups:
        if group not in available:
            raise KeyError(f"Group '{group}' not found in rank_genes_groups names")

    limit = n_genes or names_arr.shape[0]

    name_arrays = []
    for group in groups:
        raw = names_arr[group][:limit]
        name_arrays.append(np.asarray(_decode_strings(raw), dtype=object))

    rgg_dict = {
        "names": _to_recarray(name_arrays, groups),
    }

    for key in (
        "scores",
        "logfoldchanges",
        "pvals",
        "pvals_adj",
        "pts",
        "pts_rest",
        "auc",
        "u_stat",
    ):
        if key not in rgg:
            continue
        metric_arr = rgg[key][()]
        rgg_dict[key] = _to_recarray([metric_arr[group][:limit] for group in groups], groups)

    return rgg_dict


def _materialize_rank_genes_groups_uns(
    path: Path,
    *,
    key: str,
    groups: list[str],
    n_genes: int | None,
) -> dict:
    genes = _read_gene_names(path)
    params = _infer_rgg_params(path, key)
    all_groups = _read_group_names(path, key)
    group_indices = [all_groups.index(group) for group in groups]

    with h5py.File(path, "r") as handle:
        rgg_path = f"uns/{key}"
        if rgg_path not in handle:
            return _materialize_rank_genes_groups_from_layers(
                path,
                groups=groups,
                genes=genes,
                n_genes=n_genes,
                params=params,
            )
        rgg = handle[rgg_path]
        if "full" in rgg:
            rgg_dict = _build_rgg_from_full(rgg, groups, group_indices, genes, n_genes)
        else:
            rgg_dict = _build_rgg_from_recarray(rgg, groups, n_genes)

    rgg_dict["params"] = params
    return rgg_dict


def _materialize_rank_genes_groups_from_layers(
    path: Path,
    *,
    groups: list[str],
    genes: np.ndarray,
    n_genes: int | None,
    params: dict,
) -> dict:
    backed = read_backed(path)
    try:
        obs_names = backed.obs_names.astype(str).tolist()
        group_indices = [obs_names.index(group) for group in groups]

        def pick_layer(options: Sequence[str]) -> str | None:
            for name in options:
                if name in backed.layers:
                    return name
            return None

        score_layer = pick_layer(["z_score", "u_statistic", "u_stat", "scores"])
        logreg = backed.uns.get("method") == "logreg"  # its scores are the coefficients, X (de.methods.METHODS)
        if score_layer is None and not logreg:
            raise KeyError("No score layer found for rank_genes_groups materialization")

        # Each metric is a per-group row: a layer, X (NB-GLM stores the LFC
        # only as X), or a per-gene var column shared by every group
        # (pts_rest of a control arm; one-vs-rest stores it as a layer).
        def layer_row(name: str):
            return lambda idx: np.asarray(backed.layers[name][idx]).ravel()

        def x_row(idx: int) -> np.ndarray:
            return np.asarray(backed.X[idx]).ravel()

        rows: dict[str, Callable[[int], np.ndarray]] = {
            "scores": x_row if score_layer is None else layer_row(score_layer)
        }
        lfc_layer = pick_layer(["logfoldchange", "logfoldchanges"])
        if lfc_layer is not None:
            rows["logfoldchanges"] = layer_row(lfc_layer)
        elif backed.uns.get("method") in ("nb_glm", "nb_offset"):
            # the NB tests store the log fold change as X (de.methods.METHODS)
            rows["logfoldchanges"] = x_row
        for metric, options in (
            ("pvals", ["pvalue", "pvals"]), ("pvals_adj", ["pvalue_adj", "pvals_adj"]),
            ("pts", ["pts"]), ("pts_rest", ["pts_rest"]),  # a layer when the reference is the rest
        ):
            name = pick_layer(options)
            if name is not None:
                rows[metric] = layer_row(name)
        if "pts_rest" not in rows and "pts_rest" in backed.var:
            pts_rest = backed.var["pts_rest"].to_numpy()
            rows["pts_rest"] = lambda idx: pts_rest

        arrays_by_metric: dict[str, list[np.ndarray]] = {key: [] for key in rows}
        name_arrays: list[np.ndarray] = []

        for idx in group_indices:
            scores = rows["scores"](idx)
            order = _rank_order(scores, reference=params.get("reference"))
            if n_genes is not None:
                order = order[:n_genes]
            name_arrays.append(genes[order].astype(str))
            for metric, row in rows.items():
                arrays_by_metric[metric].append(np.take(row(idx), order))
    finally:
        backed.file.close()

    rgg_dict = {"names": _to_recarray(name_arrays, groups)}
    for metric, arrays in arrays_by_metric.items():
        rgg_dict[metric] = _to_recarray(arrays, groups)
    rgg_dict["params"] = params
    return rgg_dict


# -----------------------------------------------------------------------------
# Public helpers
# -----------------------------------------------------------------------------


def materialize_rank_genes_groups(
    data: PlotInput,
    *,
    key: str = "rank_genes_groups",
    groups: Sequence[str] | None = None,
    n_genes: int | None = None,
    gene_symbols: str | None = None,
) -> ad.AnnData:
    """An in-memory AnnData holding a DE result as Scanpy's
    ``uns['rank_genes_groups']``, for Scanpy's plots.

    The expression matrix is never read: the AnnData has one empty row per
    group, and ``uns[key]`` the ranked genes and their statistics, read
    from the result file one group's row at a time.

    Parameters
    ----------
    data
        A DE result: its path, or what a test returned.
    key
        ``uns`` key to write the results under.
    groups
        The groups to include; every group when ``None``. A group not in the
        result raises :class:`KeyError`.
    n_genes
        The top genes of each group, by rank; every gene when ``None``.
    gene_symbols
        A ``var`` column of gene symbols to carry over, for Scanpy's
        ``gene_symbols``.

    Returns
    -------
    anndata.AnnData
        One row per group, ``obs[groupby]`` naming it, and the results in
        ``uns[key]``.
    """
    path = _resolve_path(data)
    all_groups = _read_group_names(path, key)
    if groups is None:
        selected_groups = all_groups
    else:
        selected_groups = [str(group) for group in groups]
        missing = [group for group in selected_groups if group not in all_groups]
        if missing:
            raise KeyError(f"Groups not found in rank_genes_groups: {missing}")

    genes = _read_gene_names(path)
    rgg = _materialize_rank_genes_groups_uns(
        path,
        key=key,
        groups=selected_groups,
        n_genes=n_genes,
    )

    obs = pd.DataFrame(index=pd.Index(selected_groups, name="group"))
    groupby = rgg.get("params", {}).get("groupby")
    if groupby:
        obs[str(groupby)] = selected_groups

    var = pd.DataFrame(index=pd.Index(genes, name="gene"))
    if gene_symbols is not None:
        var_col = _read_var_column(path, gene_symbols)
        if var_col is not None:
            var[gene_symbols] = var_col.to_numpy()
        else:
            logger.warning("gene_symbols column '%s' not found in var", gene_symbols)

    X = sp.csr_matrix((len(selected_groups), len(genes)), dtype=np.float32)
    adata = ad.AnnData(X, obs=obs, var=var)
    adata.uns[key] = rgg
    return adata


def rank_genes_groups(
    data: PlotInput,
    groups: Sequence[str] | None = None,
    *,
    n_genes: int = 20,
    gene_symbols: str | None = None,
    key: str = "rank_genes_groups",
    **kwargs,
):
    """Each group's top genes by score, as :func:`scanpy.pl.rank_genes_groups`
    draws them, from a DE result on disk.

    Parameters
    ----------
    data
        A DE result: its path, or what a test returned.
    groups
        The groups to plot; every group when ``None``.
    n_genes
        Genes shown per group.
    gene_symbols
        A ``var`` column of gene symbols to label the genes with.
    key
        The result's ``uns`` key, as Scanpy names it.
    **kwargs
        Passed to :func:`scanpy.pl.rank_genes_groups`.

    Returns
    -------
    What :func:`scanpy.pl.rank_genes_groups` returns: ``None`` when it shows
    the figure.
    """
    try:
        import scanpy as sc
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise ImportError("scanpy is required for rank_genes_groups plotting") from exc

    adata = materialize_rank_genes_groups(
        data,
        key=key,
        groups=groups,
        n_genes=n_genes,
        gene_symbols=gene_symbols,
    )
    return sc.pl.rank_genes_groups(
        adata,
        groups=groups,
        n_genes=n_genes,
        gene_symbols=gene_symbols,
        key=key,
        **kwargs,
    )


def _float64_statistics(table: pd.DataFrame) -> pd.DataFrame:
    """A table's float32 statistics as float64: a result stores them as
    float32, and a rounded float32 prints its rounding error (-17.276 as
    -17.275999)."""
    return table.astype(dict.fromkeys(table.select_dtypes(np.float32).columns, np.float64))


def rank_genes_groups_df(
    data: PlotInput,
    group: str | Sequence[str],
    *,
    key: str = "rank_genes_groups",
    n_genes: int | None = None,
) -> pd.DataFrame:
    """A DE result's ranked genes as a table, one row per gene and group,
    read from the file one group at a time.

    Parameters
    ----------
    data
        A DE result: its path, or what a test returned.
    group
        A group, or several.
    key
        The result's ``uns`` key, as Scanpy names it.
    n_genes
        The top genes of each group, by rank; every gene when ``None``.

    Returns
    -------
    pandas.DataFrame
        Columns ``names`` and ``group``, and those of ``scores``,
        ``logfoldchanges``, ``pvals``, ``pvals_adj``, ``pts``, ``pts_rest``,
        ``auc`` and ``u_stat`` the result holds, as float64; each group's
        genes in rank order.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.t_test("normalized.h5ad", perturbation_column="perturbation", output_path="t_test.h5ad")
    >>> cx.pl.rank_genes_groups_df("t_test.h5ad", group="AARS", n_genes=10)
    """
    path = _resolve_path(data)
    genes = _read_gene_names(path)

    groups = [str(group)] if isinstance(group, str) else [str(g) for g in group]
    group_names = _read_group_names(path, key)

    dfs: list[pd.DataFrame] = []
    with h5py.File(path, "r") as handle:
        rgg_path = f"uns/{key}"
        if rgg_path not in handle:
            rgg = _materialize_rank_genes_groups_uns(
                path,
                key=key,
                groups=groups,
                n_genes=n_genes,
            )
            for group_name in groups:
                df = pd.DataFrame({"names": rgg["names"][group_name]})
                for key_name in (
                    "scores",
                    "logfoldchanges",
                    "pvals",
                    "pvals_adj",
                    "pts",
                    "pts_rest",
                    "auc",
                    "u_stat",
                ):
                    if key_name in rgg:
                        df[key_name] = rgg[key_name][group_name]
                df["group"] = group_name
                dfs.append(df)
            return _float64_statistics(pd.concat(dfs, ignore_index=True))
        rgg = handle[rgg_path]
        if "full" in rgg:
            full = rgg["full"]
            _check_ranked_genes(full, genes)
            order_ds = rgg.get("order")
            for group_name in groups:
                if group_name not in group_names:
                    raise KeyError(f"Group '{group_name}' not found in rank_genes_groups")
                idx = group_names.index(group_name)
                if order_ds is not None:
                    order = order_ds[idx]
                else:
                    order = np.arange(len(genes), dtype=int)
                if n_genes is not None:
                    order = order[:n_genes]

                df = pd.DataFrame({"names": genes[order].astype(str)})
                for key_name in (
                    "scores",
                    "logfoldchanges",
                    "pvals",
                    "pvals_adj",
                    "pts",
                    "pts_rest",
                    "auc",
                    "u_stat",
                ):
                    if key_name in full:
                        row = np.take(full[key_name][idx], order)
                        df[key_name] = row
                df["group"] = group_name
                dfs.append(df)
        else:
            names_ds = rgg["names"]
            names_arr = names_ds[()]
            available = list(names_arr.dtype.names or [])
            if not available:
                raise KeyError("rank_genes_groups names dataset is not structured")
            limit = n_genes or names_arr.shape[0]
            for group_name in groups:
                if group_name not in available:
                    raise KeyError(f"Group '{group_name}' not found in rank_genes_groups")
                names = pd.Series(names_arr[group_name][:limit]).astype(str).to_numpy()
                df = pd.DataFrame({"names": names})
                for key_name in (
                    "scores",
                    "logfoldchanges",
                    "pvals",
                    "pvals_adj",
                    "pts",
                    "pts_rest",
                    "auc",
                    "u_stat",
                ):
                    if key_name in rgg:
                        metric_arr = rgg[key_name][()]
                        df[key_name] = metric_arr[group_name][:limit]
                df["group"] = group_name
                dfs.append(df)

    return _float64_statistics(pd.concat(dfs, ignore_index=True))


# -----------------------------------------------------------------------------
# Differential expression plots
# -----------------------------------------------------------------------------


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; cannot create plot")
        return None
    return plt


def plot_volcano(
    *,
    data: PlotInput | None = None,
    group: str | None = None,
    de_df: pd.DataFrame | None = None,
    key: str = "rank_genes_groups",
    p_cut: float = 0.05,
    lfc_cut: float = 1.0,
    ax=None,
    show: bool | None = None,
    savepath: str | Path | None = None,
):
    """Volcano plot of one group: log2 fold change against ``-log10`` of the
    adjusted p-value (the p-value when the table has no adjusted one).

    Parameters
    ----------
    data, group
        A DE result (path or AnnData) and the group to plot, read with
        :func:`~crispyx.pl.rank_genes_groups_df`. Give these or ``de_df``.
    de_df
        A table as :func:`~crispyx.pl.rank_genes_groups_df` returns it.
    key
        The result's ``uns`` key.
    p_cut, lfc_cut
        Genes with a p-value below ``p_cut`` and an absolute log2 fold change
        of at least ``lfc_cut`` are drawn as up or down; dashed lines mark
        both cuts.
    ax
        Axes to draw on; a new figure when ``None``.
    show
        Show the figure (and return ``None``).
    savepath
        Save the figure there, at 300 dpi.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when shown, or when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    if de_df is None:
        if data is None or group is None:
            raise ValueError("Provide either de_df or both data and group")
        de_df = rank_genes_groups_df(data, group=group, key=key)
    if group is None:
        if "group" in de_df.columns and not de_df["group"].empty:
            group = str(de_df["group"].iloc[0])
        else:
            group = ""
    de_df = _rows_of_group(de_df, group)

    if "pvals_adj" in de_df.columns:
        pvals = de_df["pvals_adj"].to_numpy()
    elif "pvals" in de_df.columns:
        pvals = de_df["pvals"].to_numpy()
    else:
        raise KeyError("p-values not found in de_df (expected pvals or pvals_adj)")

    if "logfoldchanges" not in de_df.columns:
        raise KeyError("logfoldchanges not found in de_df")

    df = de_df.copy()
    df["neglog10_p"] = -np.log10(np.clip(pvals, 1e-300, None))
    lfc = df["logfoldchanges"].to_numpy()
    sig = (pvals < p_cut) & (np.abs(lfc) >= lfc_cut)
    up = sig & (lfc > 0)
    down = sig & (lfc < 0)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(df.loc[~sig, "logfoldchanges"], df.loc[~sig, "neglog10_p"], s=6, alpha=0.4)
    ax.scatter(df.loc[down, "logfoldchanges"], df.loc[down, "neglog10_p"], s=8, alpha=0.9)
    ax.scatter(df.loc[up, "logfoldchanges"], df.loc[up, "neglog10_p"], s=8, alpha=0.9)

    ax.axhline(-np.log10(p_cut), linestyle="--", linewidth=1)
    ax.axvline(-lfc_cut, linestyle="--", linewidth=1)
    ax.axvline(lfc_cut, linestyle="--", linewidth=1)

    ax.set_title(f"Volcano: {group}")
    ax.set_xlabel("log2FC")
    ax.set_ylabel("-log10(adj p)")

    if savepath:
        ax.figure.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
        return None
    return ax


def plot_top_genes_bar(
    *,
    data: PlotInput | None = None,
    group: str | None = None,
    de_df: pd.DataFrame | None = None,
    key: str = "rank_genes_groups",
    topn: int = 15,
    ax=None,
    show: bool | None = None,
    savepath: str | Path | None = None,
):
    """Horizontal bar plot of a group's first ``topn`` genes in ``de_df``'s
    order, by score: ``de_df`` must already be ranked, as
    :func:`~crispyx.pl.rank_genes_groups_df` ranks it. Bars are red for an
    up-regulated gene and blue for a down-regulated one.

    Parameters
    ----------
    data, group
        A DE result (path or AnnData) and the group to plot. Give these or
        ``de_df``.
    de_df
        A table as :func:`~crispyx.pl.rank_genes_groups_df` returns it.
    key
        The result's ``uns`` key.
    topn
        Genes shown.
    ax
        Axes to draw on; a new figure when ``None``.
    show
        Show the figure (and return ``None``).
    savepath
        Save the figure there, at 300 dpi.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when shown, or when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    if de_df is None:
        if data is None or group is None:
            raise ValueError("Provide either de_df or both data and group")
        de_df = rank_genes_groups_df(data, group=group, key=key)
    if group is None:
        if "group" in de_df.columns and not de_df["group"].empty:
            group = str(de_df["group"].iloc[0])
        else:
            group = ""

    if "scores" not in de_df.columns:
        raise KeyError("scores not found in de_df")

    df = _rows_of_group(de_df, group).head(topn).iloc[::-1]
    if "logfoldchanges" in df.columns:
        colors = np.where(df["logfoldchanges"].to_numpy() > 0, "tab:red", "tab:blue")
    else:
        colors = "tab:gray"

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    rows = np.arange(len(df))  # not the names: two genes of one name are two bars
    ax.barh(rows, df["scores"], color=colors)
    ax.set_yticks(rows, df["names"])
    ax.set_title(f"Top {topn} genes: {group}")
    ax.set_xlabel("score")

    if savepath:
        ax.figure.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
        return None
    return ax


def _compute_library_sizes(adata: ad.AnnData, chunk_size: int) -> np.ndarray:
    n_obs = adata.n_obs
    library_size = np.zeros(n_obs, dtype=np.float64)
    for slc, block in iter_matrix_chunks(adata, axis=0, chunk_size=chunk_size, convert_to_dense=False):
        if sp.issparse(block):
            sums = np.asarray(block.sum(axis=1)).ravel()
        else:
            sums = np.asarray(block).sum(axis=1)
        library_size[slc] = sums
    return library_size


def _mean_expression_by_group(
    adata: ad.AnnData,
    gene_indices: np.ndarray,
    group_mask: np.ndarray,
    ref_mask: np.ndarray,
    *,
    chunk_size: int,
    mean_mode: str,
    target_sum: float,
) -> tuple[np.ndarray, np.ndarray]:
    subset = adata[:, gene_indices]
    n_genes = len(gene_indices)
    group_sum = np.zeros(n_genes, dtype=np.float64)
    ref_sum = np.zeros(n_genes, dtype=np.float64)

    if mean_mode == "log1p":
        library_size = _compute_library_sizes(adata, chunk_size=chunk_size)
    else:
        library_size = None

    for slc, block in iter_matrix_chunks(subset, axis=0, chunk_size=chunk_size, convert_to_dense=False):
        if mean_mode == "log1p":
            block, _ = normalize_total_block(
                block,
                library_size=library_size[slc],
                target_sum=target_sum,
            )
            block = np.log1p(block)
        else:
            if sp.issparse(block):
                block = block.toarray()
            else:
                block = np.asarray(block)

        if group_mask[slc].any():
            group_sum += block[group_mask[slc]].sum(axis=0)
        if ref_mask[slc].any():
            ref_sum += block[ref_mask[slc]].sum(axis=0)

    n_group = int(group_mask.sum())
    n_ref = int(ref_mask.sum())
    if n_group == 0 or n_ref == 0:
        raise ValueError("Group or reference has zero cells")

    return group_sum / n_group, ref_sum / n_ref


def plot_ma(
    *,
    data: PlotInput,
    de_result: PlotInput | None = None,
    group: str,
    reference: str | None = None,
    perturbation_column: str | None = None,
    key: str = "rank_genes_groups",
    de_df: pd.DataFrame | None = None,
    gene_name_column: str | None = None,
    mean_mode: str = "raw",
    target_sum: float = 1e4,
    n_genes: int | None = None,
    p_cut: float = 0.05,
    lfc_cut: float = 1.0,
    chunk_size: int = 1024,
    ax=None,
    show: bool | None = None,
    savepath: str | Path | None = None,
):
    """MA plot of one group: log2 fold change against mean expression, the
    means streamed from the counts for the DE result's genes only.

    Parameters
    ----------
    data
        Path or AnnData holding the counts.
    de_result
        The DE result (path or AnnData); ``data`` when ``None``.
    group
        The group to plot.
    reference, perturbation_column
        The reference group and the ``obs`` column of labels; the result's
        own when ``None``. With ``"rest"`` (a result tested against the
        rest), the reference is every other labelled cell.
    key
        The result's ``uns`` key.
    de_df
        A table as :func:`~crispyx.pl.rank_genes_groups_df` returns it, read
        from ``de_result`` when ``None``.
    gene_name_column
        The ``var`` column of ``data`` the test took its gene names from;
        ``var_names`` when ``None``.
    mean_mode
        ``"raw"``: ``log1p`` of the mean count; ``"log1p"``: the mean of
        ``log1p`` counts normalised to ``target_sum``.
    target_sum
        Counts per cell after normalisation, for ``"log1p"``.
    n_genes
        The top genes by rank; every gene when ``None``.
    p_cut, lfc_cut
        Genes with an adjusted p-value below ``p_cut`` and an absolute log2
        fold change of at least ``lfc_cut`` are highlighted.
    chunk_size
        Cells per chunk read.
    ax
        Axes to draw on; a new figure when ``None``.
    show
        Show the figure (and return ``None``).
    savepath
        Save the figure there, at 300 dpi.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when shown, or when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    if mean_mode not in {"raw", "log1p"}:
        raise ValueError("mean_mode must be 'raw' or 'log1p'")

    if de_result is None:
        de_result = data

    if de_df is None:
        de_df = rank_genes_groups_df(de_result, group=group, key=key, n_genes=n_genes)
    de_df = _rows_of_group(de_df, group)

    if "logfoldchanges" not in de_df.columns:
        raise KeyError("logfoldchanges not found in de_df")

    path = _resolve_path(data)
    backed = read_backed(path)
    try:
        var_names = (
            backed.var_names if gene_name_column is None else ensure_gene_symbol_column(backed, gene_name_column)
        ).astype(str)
        if perturbation_column is None:
            params = _infer_rgg_params(_resolve_path(de_result), key)
            perturbation_column = str(params.get("groupby", "group"))
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' not found in adata.obs"
            )
        labels = label_strings(backed.obs[perturbation_column])
        if reference is None:
            params = _infer_rgg_params(_resolve_path(de_result), key)
            reference = str(params.get("reference", "reference"))
    finally:
        backed.file.close()

    genes = de_df["names"].astype(str).to_numpy()
    repeated = var_names.duplicated(keep=False)
    if repeated.any():
        warnings.warn(
            f"pl.ma: {len(var_names[repeated].unique())} gene names are repeated in the data, so their fold changes "
            "cannot be paired with a mean; those genes are left out.", stacklevel=2,
        )
    kept = np.flatnonzero(~repeated)
    found = var_names[kept].get_indexer(genes)
    gene_indexer = np.full(len(genes), -1)
    gene_indexer[found >= 0] = kept[found[found >= 0]]
    valid_mask = gene_indexer >= 0

    if not np.any(valid_mask):
        raise ValueError(
            "None of the DE genes were found in the data "
            + ("var_names; if the test took a gene_name_column, pass it here too" if gene_name_column is None
               else f"var[{gene_name_column!r}]")
        )

    genes = genes[valid_mask]
    gene_indexer = gene_indexer[valid_mask]
    lfc = de_df.iloc[valid_mask, :].loc[:, "logfoldchanges"].to_numpy()
    pvals_adj = (
        de_df.iloc[valid_mask, :].loc[:, "pvals_adj"].to_numpy()
        if "pvals_adj" in de_df.columns
        else None
    )

    backed = read_backed(path)
    try:
        group_mask = labels == group
        # Against the rest, the test compared the group with every other labelled cell.
        ref_mask = (~group_mask & (labels != UNLABELLED)) if reference == REST else labels == reference

        mean_group, mean_ref = _mean_expression_by_group(
            backed,
            gene_indexer,
            group_mask,
            ref_mask,
            chunk_size=chunk_size,
            mean_mode=mean_mode,
            target_sum=target_sum,
        )
    finally:
        backed.file.close()

    if mean_mode == "raw":
        A = np.log1p((mean_group + mean_ref) / 2.0)
    else:
        A = (mean_group + mean_ref) / 2.0

    sig = None
    if pvals_adj is not None:
        sig = (pvals_adj < p_cut) & (np.abs(lfc) >= lfc_cut)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    if sig is None:
        ax.scatter(A, lfc, s=6, alpha=0.6)
    else:
        ax.scatter(A[~sig], lfc[~sig], s=6, alpha=0.4)
        ax.scatter(A[sig], lfc[sig], s=8, alpha=0.9)

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.axhline(lfc_cut, linestyle="--", linewidth=1)
    ax.axhline(-lfc_cut, linestyle="--", linewidth=1)

    ax.set_title(f"MA plot: {group} vs {reference}")
    ax.set_xlabel("log1p(mean expression)" if mean_mode == "raw" else "mean log1p expression")
    ax.set_ylabel("log2FC")

    if savepath:
        ax.figure.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
        return None
    return ax


# -----------------------------------------------------------------------------
# QC plots
# -----------------------------------------------------------------------------


def plot_qc_perturbation_counts(
    *,
    data: PlotInput,
    perturbation_column: str,
    cell_mask: np.ndarray | None = None,
    top_n: int | None = None,
    ax=None,
    show: bool | None = None,
    savepath: str | Path | None = None,
):
    """Bar plot of each perturbation's number of cells, largest first.

    Parameters
    ----------
    data
        Path or AnnData.
    perturbation_column
        The ``obs`` column of perturbation labels.
    cell_mask
        Count only these cells, e.g. ``QualityControlResult.cell_mask``.
    top_n
        The ``top_n`` largest perturbations; every one when ``None``.
    ax
        Axes to draw on; a new figure when ``None``.
    show
        Show the figure (and return ``None``).
    savepath
        Save the figure there, at 300 dpi.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when shown, or when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    path = _resolve_path(data)
    backed = read_backed(path)
    try:
        if perturbation_column not in backed.obs.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' not found in adata.obs"
            )
        labels = label_strings(backed.obs[perturbation_column])
    finally:
        backed.file.close()

    if cell_mask is not None:
        labels = labels[cell_mask]

    counts = pd.Series(labels[labels != UNLABELLED]).value_counts()  # a cell without a label: no perturbation
    if top_n is not None:
        counts = counts.head(top_n)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    ax.bar(counts.index.astype(str), counts.to_numpy())
    ax.set_ylabel("Cells")
    ax.set_xlabel("Perturbation")
    ax.set_title("Perturbation composition")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")

    if savepath:
        ax.figure.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
        return None
    return ax


def plot_qc_summary(
    qc_result: QualityControlResult,
    *,
    bins: int = 50,
    min_genes: int | None = None,
    min_cells_per_gene: int | None = None,
    ax=None,
    show: bool | None = None,
    savepath: str | Path | None = None,
):
    """Histograms of genes per cell and cells per gene, from
    :func:`~crispyx.quality_control_summary`'s result.

    Parameters
    ----------
    qc_result
        :func:`~crispyx.quality_control_summary`'s result.
    bins
        Histogram bins.
    min_genes, min_cells_per_gene
        Thresholds to mark with a dashed line.
    ax
        Two axes to draw on; a new figure when ``None``.
    show
        Show the figure (and return ``None``).
    savepath
        Save the figure there, at 300 dpi.

    Returns
    -------
    sequence of matplotlib.axes.Axes, or None
        ``None`` when shown, or when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    else:
        if isinstance(ax, (list, tuple, np.ndarray)) and len(ax) == 2:
            axes = ax
            fig = ax[0].figure
        else:
            raise ValueError("ax must be a sequence of two matplotlib axes")

    axes[0].hist(qc_result.cell_gene_counts, bins=bins, color="tab:blue", alpha=0.7)
    axes[0].set_title("Genes per cell")
    axes[0].set_xlabel("genes")
    axes[0].set_ylabel("cells")
    if min_genes is not None:
        axes[0].axvline(min_genes, linestyle="--", color="black")

    axes[1].hist(qc_result.gene_cell_counts, bins=bins, color="tab:green", alpha=0.7)
    axes[1].set_title("Cells per gene")
    axes[1].set_xlabel("cells")
    axes[1].set_ylabel("genes")
    if min_cells_per_gene is not None:
        axes[1].axvline(min_cells_per_gene, linestyle="--", color="black")

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
        return None
    return axes


# -----------------------------------------------------------------------------
# PCA Plotting Functions
# -----------------------------------------------------------------------------


def plot_pca(
    data: PlotInput,
    *,
    color: str | Sequence[str] | None = None,
    use_raw: bool | None = None,
    layer: str | None = None,
    sort_order: bool = True,
    groups: str | Sequence[str] | None = None,
    projection: str = "2d",
    components: str | Sequence[str] | None = None,
    palette=None,
    na_color: str = "lightgray",
    na_in_legend: bool = True,
    size: float | None = None,
    frameon: bool | None = None,
    legend_fontsize: int | float | str | None = None,
    legend_fontweight: int | str | None = None,
    legend_loc: str = "right margin",
    legend_fontoutline: int | None = None,
    colorbar_loc: str | None = "right",
    ncols: int = 4,
    wspace: float | None = None,
    hspace: float = 0.25,
    title: str | Sequence[str] | None = None,
    show: bool | None = None,
    save: str | bool | None = None,
    ax=None,
    return_fig: bool | None = None,
    **kwargs,
):
    """Plot PCA scatter from on-disk crispyx/backed AnnData or in-memory AnnData.
    
    Wrapper around scanpy.pl.pca that works with backed and in-memory AnnData.
    Loads only the PCA embeddings and specified color columns.
    
    Parameters
    ----------
    data
        Path to h5ad, crispyx.AnnData, or backed anndata.AnnData with X_pca computed.
    color
        Keys for annotations of observations in .obs or variables in .var.
    components
        e.g. '1,2' or ['1,2', '3,4']. Default first 2 components.
    projection
        '2d' or '3d'.
    palette
        Color palette for categorical annotations.
    size
        Point size.
    use_raw, layer, sort_order, groups, na_color, na_in_legend, frameon, legend_fontsize, legend_fontweight, legend_loc, legend_fontoutline, colorbar_loc, ncols, wspace, hspace, title, ax, return_fig
        As in :func:`scanpy.pl.embedding`, which draws the plot.
    show
        Show the figure.
    save
        Save the figure.
    **kwargs
        Passed to scanpy.pl.pca.
    
    Returns
    -------
    matplotlib.axes.Axes or list of Axes, or None if show=True.
    """
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("scanpy is required for PCA plotting") from exc

    adata = _embedding_adata(
        data, color, basis="X_pca", key="pca", step="cx.pp.pca()", use_raw=use_raw, layer=layer,
        gene_symbols=kwargs.get("gene_symbols"),
    )
    return sc.pl.pca(
        adata,
        color=color,
        sort_order=sort_order,
        groups=groups,
        projection=projection,
        components=components,
        palette=palette,
        na_color=na_color,
        na_in_legend=na_in_legend,
        size=size,
        frameon=frameon,
        legend_fontsize=legend_fontsize,
        legend_fontweight=legend_fontweight,
        legend_loc=legend_loc,
        legend_fontoutline=legend_fontoutline,
        colorbar_loc=colorbar_loc,
        ncols=ncols,
        wspace=wspace,
        hspace=hspace,
        title=title,
        show=show,
        save=save,
        ax=ax,
        return_fig=return_fig,
        **kwargs,
    )


def plot_pca_variance_ratio(
    data: PlotInput,
    *,
    n_pcs: int | None = None,
    log: bool = False,
    show: bool | None = None,
    save: str | bool | None = None,
):
    """Plot variance ratio explained by each PC.
    
    Wrapper around scanpy.pl.pca_variance_ratio that works with backed AnnData.
    
    Parameters
    ----------
    data
        Path to h5ad, crispyx.AnnData, or backed anndata.AnnData with PCA computed.
    n_pcs
        Number of PCs to show. Default shows all computed.
    log
        Plot on log scale.
    show
        Show the figure.
    save
        Save the figure.
    
    Returns
    -------
    matplotlib.axes.Axes or None if show=True.
    """
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("scanpy is required for PCA plotting") from exc

    adata_plot = ad.AnnData(sp.csr_matrix((1, 1), dtype=np.float32))
    with _opened(data) as adata:
        if "pca" not in adata.uns or "variance_ratio" not in adata.uns["pca"]:
            raise ValueError(
                "PCA variance info not found. Run cx.pp.pca() first."
            )
        adata_plot.uns["pca"] = dict(adata.uns["pca"])
    
    # Only pass n_pcs if specified, otherwise let scanpy use its default
    kwargs = {"log": log, "show": show, "save": save}
    if n_pcs is not None:
        kwargs["n_pcs"] = n_pcs
    
    return sc.pl.pca_variance_ratio(adata_plot, **kwargs)


def plot_pca_loadings(
    data: PlotInput,
    *,
    components: str | Sequence[int] | None = None,
    include_lowest: bool = True,
    show: bool | None = None,
    save: str | bool | None = None,
):
    """Plot gene loadings for principal components.
    
    Wrapper around scanpy.pl.pca_loadings that works with backed and in-memory AnnData.
    
    Parameters
    ----------
    data
        Path to h5ad, crispyx.AnnData, or backed anndata.AnnData with PCA computed.
    components
        Which PCs to plot loadings for, two or more (Scanpy draws no single
        one): e.g. [1, 2, 3] or '1,2,3'.
        Default shows first few components.
    include_lowest
        Show genes with lowest loadings (most negative) as well.
    show
        Show the figure.
    save
        Save the figure.
    
    Returns
    -------
    matplotlib.axes.Axes or None if show=True.
    """
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("scanpy is required for PCA plotting") from exc

    with _opened(data) as adata:
        if "PCs" not in adata.varm:
            raise ValueError(
                "PCA loadings (varm['PCs']) not found. Run cx.pp.pca() first."
            )
        adata_plot = ad.AnnData(sp.csr_matrix((1, adata.n_vars), dtype=np.float32), var=adata.var.copy())
        adata_plot.varm["PCs"] = np.asarray(adata.varm["PCs"])
        if "pca" in adata.uns:
            adata_plot.uns["pca"] = dict(adata.uns["pca"])

    return sc.pl.pca_loadings(
        adata_plot,
        components=components,
        include_lowest=include_lowest,
        show=show,
        save=save,
    )


# -----------------------------------------------------------------------------
# UMAP Plotting Functions
# -----------------------------------------------------------------------------


def plot_umap(
    data: PlotInput,
    *,
    color: str | Sequence[str] | None = None,
    use_raw: bool | None = None,
    layer: str | None = None,
    sort_order: bool = True,
    groups: str | Sequence[str] | None = None,
    components: str | Sequence[int] | None = None,
    palette=None,
    na_color: str = "lightgray",
    na_in_legend: bool = True,
    size: float | None = None,
    frameon: bool | None = None,
    legend_fontsize: int | float | str | None = None,
    legend_fontweight: int | str | None = None,
    legend_loc: str = "right margin",
    legend_fontoutline: int | None = None,
    colorbar_loc: str | None = "right",
    ncols: int = 4,
    wspace: float | None = None,
    hspace: float = 0.25,
    title: str | Sequence[str] | None = None,
    show: bool | None = None,
    save: str | bool | None = None,
    ax=None,
    return_fig: bool | None = None,
    basis: str = "X_umap",
    **kwargs,
):
    """Plot UMAP embedding from on-disk crispyx/backed AnnData or in-memory AnnData.
    
    Wrapper around scanpy.pl.umap that works with backed and in-memory AnnData.
    Loads only the UMAP embeddings and specified color columns.
    
    Parameters
    ----------
    data
        Path to h5ad, crispyx.AnnData, or backed anndata.AnnData with X_umap computed.
    basis
        ``obsm`` key of the embedding to plot (``key_added`` of
        :func:`crispyx.tl.umap`, e.g. one on batch-corrected components).
    color
        Keys for annotations of observations in .obs or variables in .var.
    components
        Which dimensions to use (e.g. [0, 1] for first two). Default first 2.
    palette
        Color palette for categorical annotations.
    size
        Point size.
    use_raw, layer, sort_order, groups, na_color, na_in_legend, frameon, legend_fontsize, legend_fontweight, legend_loc, legend_fontoutline, colorbar_loc, ncols, wspace, hspace, title, ax, return_fig
        As in :func:`scanpy.pl.embedding`, which draws the plot.
    show
        Show the figure.
    save
        Save the figure.
    **kwargs
        Passed to scanpy.pl.umap.
    
    Returns
    -------
    matplotlib.axes.Axes or list of Axes, or None if show=True.
    
    See Also
    --------
    crispyx.tl.umap : Compute UMAP embedding.
    crispyx.pp.neighbors : Compute neighbor graph (required for UMAP).

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.pp.pca("normalized.h5ad")
    >>> cx.pp.neighbors("normalized.h5ad")
    >>> cx.tl.umap("normalized.h5ad")
    >>> cx.pl.umap("normalized.h5ad", color="perturbation")
    """
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("scanpy is required for UMAP plotting") from exc

    adata = _embedding_adata(
        data, color, basis=basis, key="umap", step="cx.tl.umap()", use_raw=use_raw, layer=layer,
        gene_symbols=kwargs.get("gene_symbols"),
    )
    return sc.pl.umap(
        adata,
        color=color,
        sort_order=sort_order,
        groups=groups,
        components=components,
        palette=palette,
        na_color=na_color,
        na_in_legend=na_in_legend,
        size=size,
        frameon=frameon,
        legend_fontsize=legend_fontsize,
        legend_fontweight=legend_fontweight,
        legend_loc=legend_loc,
        legend_fontoutline=legend_fontoutline,
        colorbar_loc=colorbar_loc,
        ncols=ncols,
        wspace=wspace,
        hspace=hspace,
        title=title,
        show=show,
        save=save,
        ax=ax,
        return_fig=return_fig,
        **kwargs,
    )


def _embedding_adata(
    data: PlotInput, color: str | Sequence[str | None] | None, *, basis: str, key: str, step: str,
    use_raw: bool | None, layer: str | None, gene_symbols: str | None,
) -> ad.AnnData:
    """What Scanpy draws ``obsm[basis]`` from as ``X_<key>``: ``obs``, the
    embedding, ``uns[key]``, the stored colours, and as ``X`` the genes
    ``color`` names, from the matrix Scanpy would colour by (``raw`` when
    there is one, unless ``use_raw=False`` or ``layer``). An AnnData gives
    what it holds, a view its own cells, and is left as it is; a file's
    genes are read on its fast axis (:func:`_plot_adata`)."""
    colors = [] if color is None else [color] if isinstance(color, str) else list(color)
    with _opened(data) as source:
        if basis not in source.obsm:
            raise ValueError(f"{basis} not found in adata.obsm. Run {step} first.")
        embedding = np.asarray(source.obsm[basis])
        obs, var = source.obs.copy(), source.var
        entries = [key, *(f"{c}_colors" for c in colors if c in obs.columns)]
        uns = {entry: source.uns[entry] for entry in entries if entry in source.uns}
        genes = []
        for gene in colors:
            if gene is None or gene in obs.columns:
                continue
            if gene_symbols is not None and gene not in var.index:  # a symbol: its first gene, as Scanpy takes
                named = var.index[(var[gene_symbols] == gene).to_numpy()]
                if not len(named):
                    raise KeyError(f"not in var_names or var[{gene_symbols!r}]: {gene}")
                gene = named[0]
            genes.append(gene)
        genes = list(dict.fromkeys(genes))
        if not genes:
            X = sp.csr_matrix((len(obs), 0), dtype=np.float32)
        elif isinstance(data, ad.AnnData):
            raw = layer is None and data.raw is not None if use_raw is None else use_raw
            if raw and layer is not None:
                raise ValueError(f"pl.{key}: pass use_raw=True or layer, not both")
            if raw and data.raw is None:
                raise ValueError(f"pl.{key}: use_raw=True, but the AnnData has no raw")
            held = data.raw if raw else data
            first = np.flatnonzero(~held.var_names.duplicated())
            found = held.var_names[first].get_indexer(genes)
            if (found < 0).any():
                raise KeyError(f"not in var_names: {', '.join(g for g in genes if g not in held.var_names)}")
            positions = np.sort(first[found])  # increasing, as h5py takes them
            genes = list(held.var_names[positions])
            if data.isbacked and not data.is_view and layer is None:  # anndata would read all of a CSR matrix
                with _open_matrix(_resolve_path(data), "raw/X" if raw else "X") as matrix:
                    X = _selected_columns(matrix, positions)
            else:
                X = (held.X if layer is None else held.layers[layer])[:, positions]
        else:
            X = _plot_adata(data, genes, [], use_raw=use_raw, layer=layer, gene_symbols=None, dendrogram=None,
                            name=f"pl.{key}").X
        named = var.loc[~var.index.duplicated()]
        order = np.argsort(named.index.get_indexer(genes))  # as in var: Scanpy takes a repeated symbol's first gene
        columns = named.reindex(genes).iloc[order]  # a gene only raw has: no annotations
    return ad.AnnData(X[:, order], obs=obs, var=columns, obsm={f"X_{key}": embedding}, uns=uns)


def _plot_adata(
    data: PlotInput, genes: Sequence[str], obs_keys: Sequence[str], *, use_raw: bool | None, layer: str | None,
    gene_symbols: str | None, dendrogram: Sequence[str] | None, name: str,
) -> ad.AnnData:
    """An in-memory AnnData of ``genes`` (``var_names``, or values of
    ``var[gene_symbols]``) and the ``obs_keys`` columns alone, read from the
    file: what a Scanpy plot of them reads, the rest of ``X`` left on disk.
    The genes come from the matrix Scanpy would plot (``raw`` when the file
    has one, unless ``use_raw=False`` or ``layer``), and the file's colours
    of ``obs_keys`` and stored dendrograms come along, so Scanpy draws what
    it would draw from the file. ``dendrogram`` (the groupby columns): the
    groups' dendrogram is computed as Scanpy would on the file when none is
    stored, since on the listed genes alone it would differ."""
    path = _resolve_path(data)
    obs = load_obs(path)
    key, var = _expression_source(path, use_raw=use_raw, layer=layer, name=name)
    names = pd.Index((var[gene_symbols] if gene_symbols else var.index).astype(str))
    genes = pd.Index(dict.fromkeys(map(str, genes)), dtype=object)
    missing = genes.difference(names, sort=False)
    if len(missing):
        where = f"var[{gene_symbols!r}]" if gene_symbols else "var_names"
        raise KeyError(f"not in {where}: {', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''}")
    absent = [k for k in obs_keys if k not in obs.columns]
    if absent:
        raise KeyError(f"obs has no column {', '.join(map(repr, absent))}")
    first = ~names.duplicated()  # a repeated symbol: its first row, as Scanpy takes
    columns = pd.Series(np.flatnonzero(first), index=names[first])[genes].to_numpy()
    if len(columns):
        with _open_matrix(path, key) as matrix:
            X = _selected_columns(matrix, columns)
    else:
        X = sp.csr_matrix((len(obs), 0), dtype=np.float32)
    adata = ad.AnnData(X, obs=obs[list(dict.fromkeys(obs_keys))], var=var.iloc[columns])
    with h5py.File(path, "r") as handle:
        uns = handle.get("uns", {})
        for entry in [f"{k}_colors" for k in obs_keys] + [k for k in uns if k.startswith("dendrogram_")]:
            if entry in uns:
                adata.uns[entry] = read_elem(uns[entry])
    if dendrogram:
        _file_dendrogram(path, adata, list(dendrogram), name)
    return adata


def _file_dendrogram(path: Path, adata: ad.AnnData, groupby: list[str], name: str) -> None:
    """``uns["dendrogram_<groupby>"]`` as :func:`scanpy.tl.dendrogram` with
    its defaults computes it on the file (as Scanpy's plots do when none is
    stored): on ``X`` for up to 50 genes, else on ``X_pca``, each read only
    then."""
    import scanpy as sc

    key = f"dendrogram_{'_'.join(groupby)}"
    if key in adata.uns:
        return
    n_vars = load_var(path).shape[0]
    if n_vars <= sc.settings.N_PCS:
        with _open_matrix(path, "X") as matrix:
            helper = ad.AnnData(_selected_columns(matrix, np.arange(n_vars)).toarray(), obs=adata.obs[groupby])
        sc.tl.dendrogram(helper, groupby, key_added=key)
    else:
        with h5py.File(path, "r") as handle:
            if "obsm/X_pca" not in handle:
                raise ValueError(f"{name}: dendrogram=True needs the file's obsm['X_pca'] (pp.pca) or a stored "
                                 f"uns[{key!r}] (sc.tl.dendrogram)")
            pca = np.asarray(read_elem(handle["obsm/X_pca"]))
        helper = ad.AnnData(obs=adata.obs[groupby], obsm={"X_pca": pca})
        # Scanpy 1.13 names the representation use="obsm.X_pca" and warns on
        # use_rep, the only name 1.11 and 1.12 know.
        rep = {"use": "obsm.X_pca"} if "use" in inspect.signature(sc.tl.dendrogram).parameters else {"use_rep": "X_pca"}
        sc.tl.dendrogram(helper, groupby, **rep, key_added=key)
    adata.uns[key] = helper.uns[key]


def _in_memory(data: PlotInput) -> bool:
    return isinstance(data, ad.AnnData) and not data.isbacked


def plot_dotplot(
    data: PlotInput,
    var_names: str | Sequence[str] | Mapping[str, str | Sequence[str]],
    groupby: str | Sequence[str],
    *,
    use_raw: bool | None = None,
    layer: str | None = None,
    gene_symbols: str | None = None,
    **kwargs,
):
    """Dot plot of ``var_names`` by ``groupby`` (:func:`scanpy.pl.dotplot`),
    reading only those genes and ``obs`` columns from disk.

    A dot's size is the fraction of a group's cells that express the gene,
    its colour their mean expression. The genes' values for every cell are
    read on the matrix's fast axis (on CSC, only the gene blocks that hold
    them), so memory holds those genes, never ``X``.

    Parameters
    ----------
    data
        Path to an h5ad file, a crispyx AnnData or a backed anndata.AnnData
        (an in-memory AnnData is passed to Scanpy as it is).
    var_names
        Genes, or ``{label: genes}`` to bracket groups of genes, as in Scanpy.
    groupby
        ``obs`` column(s) of the groups.
    use_raw
        Plot ``raw``; ``None`` (Scanpy's default) plots it when the file has
        one and no ``layer`` is given.
    layer
        Plot ``layers[layer]`` instead of ``X``.
    gene_symbols
        ``var`` column whose values ``var_names`` are, as in Scanpy.
    **kwargs
        Passed to :func:`scanpy.pl.dotplot` (``standard_scale``,
        ``expression_cutoff``, ``show``, ``return_fig`` ...).

    Returns
    -------
    What :func:`scanpy.pl.dotplot` returns.
    """
    import scanpy as sc

    if _in_memory(data):
        return sc.pl.dotplot(data, var_names, groupby, use_raw=use_raw, layer=layer, gene_symbols=gene_symbols,
                             **kwargs)
    if isinstance(var_names, Mapping):
        genes = [g for group in var_names.values() for g in ([group] if isinstance(group, str) else group)]
    else:
        genes = [var_names] if isinstance(var_names, str) else list(var_names)
    keys = [groupby] if isinstance(groupby, str) else list(groupby)
    adata = _plot_adata(data, genes, keys, use_raw=use_raw, layer=layer, gene_symbols=gene_symbols,
                        dendrogram=keys if kwargs.get("dendrogram") is True else None, name="pl.dotplot")
    return sc.pl.dotplot(adata, var_names, groupby, gene_symbols=gene_symbols, **kwargs)


def plot_violin(
    data: PlotInput,
    keys: str | Sequence[str],
    groupby: str | None = None,
    *,
    use_raw: bool | None = None,
    layer: str | None = None,
    **kwargs,
):
    """Violin plots of genes or ``obs`` columns (:func:`scanpy.pl.violin`),
    reading only those genes and columns from disk.

    Parameters
    ----------
    data
        Path to an h5ad file, a crispyx AnnData or a backed anndata.AnnData
        (an in-memory AnnData is passed to Scanpy as it is).
    keys
        ``obs`` columns (e.g. ``n_genes_by_counts``, ``pct_counts_mt``) or
        genes in ``var_names``; an ``obs`` column wins over a gene of the
        same name.
    groupby
        ``obs`` column to split the violins by.
    use_raw
        Plot genes from ``raw``; ``None`` (Scanpy's default) does when the
        file has one and no ``layer`` is given.
    layer
        Plot ``layers[layer]`` instead of ``X`` for genes.
    **kwargs
        Passed to :func:`scanpy.pl.violin` (``stripplot``, ``multi_panel``,
        ``rotation``, ``show`` ...).

    Returns
    -------
    What :func:`scanpy.pl.violin` returns.
    """
    import scanpy as sc

    if _in_memory(data):
        return sc.pl.violin(data, keys, groupby, use_raw=use_raw, layer=layer, **kwargs)
    keys = [keys] if isinstance(keys, str) else list(keys)
    obs_columns = load_obs(_resolve_path(data)).columns
    genes = [key for key in keys if key not in obs_columns]
    obs_keys = [key for key in keys if key in obs_columns] + ([groupby] if groupby is not None else [])
    adata = _plot_adata(data, genes, obs_keys, use_raw=use_raw, layer=layer, gene_symbols=None, dendrogram=None,
                        name="pl.violin")
    return sc.pl.violin(adata, keys, groupby, **kwargs)


def plot_chromosome_heatmap(
    data: PlotInput,
    groupby: str,
    *,
    batch=None,
    batch_key: str | None = None,
    use_rep: str = "cnv",
    max_cells: int | None = None,
    random_state: int = 0,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "bwr",
    figsize: tuple[float, float] = (16, 10),
    show: bool = False,
    save: str | Path | None = None,
    **kwargs,
):
    """Heatmap of copy-number profiles (:func:`crispyx.tl.infercnv`) by
    group, as :func:`infercnvpy.pl.chromosome_heatmap` draws it.

    Rows are cells sorted by group, with a bar of the groups' colours;
    columns are windows in genomic order, with each chromosome labelled and
    bounded by a line. Cells without a group (NA) are left out. Only ``obsm["X_<use_rep>"]`` (the rows plotted),
    ``uns`` and ``obs`` are read from the file. Scanpy's heatmap holds the
    plotted rows densely: plot one batch, or pass ``max_cells``, for a large
    cohort. In a loop over samples, close each figure once saved: a call
    first returns to the system what closed figures have freed
    (:func:`crispyx.release_freed_memory`), which the allocator otherwise
    keeps, figure after figure.

    Parameters
    ----------
    data
        Path to an h5ad file, a crispyx AnnData or an anndata.AnnData with
        the profiles.
    groupby
        ``obs`` column of the groups (e.g. ``"leiden"``).
    batch, batch_key
        Plot only the cells whose ``obs[batch_key]`` is ``batch`` (e.g. one
        sample).
    use_rep
        The profiles' key (``key_added`` of :func:`crispyx.tl.infercnv`).
    max_cells
        At most this many cells per group, drawn at random; every cell when
        ``None``.
    random_state
        Seed of that draw.
    vmin, vmax
        Colour range, centred at 0 when it spans 0; symmetric about 0 by
        default (the largest absolute value plotted). One alone is mirrored
        about 0, or, on the far side of 0 (``vmin=0.1``), runs to the
        largest absolute value plotted.
    cmap
        Diverging colour map.
    figsize
        Figure size.
    show
        Show the figure and return ``None``.
    save
        Write the figure to this file.
    **kwargs
        Passed to :func:`scanpy.pl.heatmap` (``dendrogram``,
        ``swap_axes`` ...).

    Returns
    -------
    dict of matplotlib Axes or None
        What :func:`scanpy.pl.heatmap` returns (``"heatmap_ax"`` ...), unless
        ``show``.
    """
    import matplotlib.pyplot as plt
    import scanpy as sc
    from matplotlib.colors import Normalize, TwoSlopeNorm

    from ._core.budget import release_freed_memory
    from .singlecell.cnv import _stored_profiles

    release_freed_memory()
    with _stored_profiles(data, use_rep) as (obs, uns, matrix):
        if groupby not in obs.columns:
            raise KeyError(f"pl.chromosome_heatmap: obs has no column {groupby!r}")
        rows = np.arange(len(obs))
        if (batch is None) != (batch_key is None):
            raise ValueError("pl.chromosome_heatmap: pass batch and batch_key together")
        if batch is not None:
            if batch_key not in obs.columns:
                raise KeyError(f"pl.chromosome_heatmap: obs has no column {batch_key!r}")
            rows = rows[(obs[batch_key] == batch).to_numpy()]
            if not len(rows):
                raise ValueError(f"pl.chromosome_heatmap: obs[{batch_key!r}] has no {batch!r}")
        rows = rows[obs[groupby].notna().to_numpy()[rows]]
        if max_cells is not None:
            rng = np.random.default_rng(random_state)
            members = pd.Series(rows).groupby(obs[groupby].to_numpy()[rows], observed=True).indices.values()
            rows = rows[np.sort(np.concatenate([
                rng.choice(m, max_cells, replace=False) if len(m) > max_cells else m for m in members
            ]))]
        X = read_matrix_rows(matrix, rows) if len(rows) < matrix.shape[0] else matrix[:]
    X = sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X)
    labels = obs[groupby].astype("category").iloc[rows]  # the categories the stored colours follow
    adata = ad.AnnData(X, obs=pd.DataFrame({groupby: labels.cat.remove_unused_categories()}))
    colors = _group_colors(data, groupby)
    if colors is not None and len(colors) == len(labels.cat.categories):
        used = labels.cat.categories.isin(adata.obs[groupby].cat.categories)
        adata.uns[f"{groupby}_colors"] = list(np.asarray(colors)[used])

    values = X.data if sp.issparse(X) else X
    largest = float(np.nanmax(np.abs(values))) if values.size else 0.0
    # A bound left out mirrors the other about 0, or, when the other is on
    # the far side of 0 (vmin=0.1), is the largest absolute value plotted.
    if vmax is None:
        vmax = -vmin if vmin is not None and vmin < 0 else (largest or 1.0)
    if vmin is None:
        vmin = -vmax if vmax > 0 else -(largest or 1.0)
    if vmin >= vmax:
        raise ValueError(f"pl.chromosome_heatmap: vmin={vmin:g} is not below vmax={vmax:g}")
    # Centred at 0 when the range spans it (gains and losses); a range on one
    # side of 0 (gains only) is drawn as it is.
    norm = TwoSlopeNorm(0, vmin=vmin, vmax=vmax) if vmin < 0 < vmax else Normalize(vmin=vmin, vmax=vmax)
    starts = sorted(((chromosome, int(first)) for chromosome, first in uns["chr_pos"].items()), key=lambda t: t[1])
    positions = [first for _, first in starts]
    # Scanpy shows or saves inside its call, before the chromosome lines are
    # drawn: both are done here, after them.
    axes = sc.pl.heatmap(
        adata, var_names=adata.var_names, groupby=groupby, figsize=figsize, cmap=cmap, show_gene_labels=False,
        var_group_positions=list(zip(positions, positions[1:] + [adata.n_vars])),
        var_group_labels=[chromosome for chromosome, _ in starts], norm=norm,
        show=False, **kwargs,
    )
    if kwargs.get("swap_axes"):  # windows on y, cells on x
        axes["heatmap_ax"].hlines(positions[1:], lw=0.6, xmin=0, xmax=adata.n_obs)
    else:
        axes["heatmap_ax"].vlines(positions[1:], lw=0.6, ymin=0, ymax=adata.n_obs)
    figure = axes["heatmap_ax"].figure
    if save is not None:
        figure.savefig(save, bbox_inches="tight")
    if show:
        plt.show()
        return None
    return axes


def _group_colors(data: PlotInput, groupby: str):
    """``uns["<groupby>_colors"]``, or ``None``."""
    key = f"{groupby}_colors"
    if isinstance(data, ad.AnnData) and not data.isbacked:
        return data.uns.get(key)
    with h5py.File(_resolve_path(data), "r") as handle:
        return _decode_strings(handle["uns"][key][()]) if f"uns/{key}" in handle else None


# =============================================================================
# Overlap heatmap
# =============================================================================

def plot_overlap_heatmap(
    result,
    *,
    metric="jaccard",
    ax=None,
    cmap="Blues",
    annot=True,
    fmt=None,
    title=None,
):
    """Heatmap of pairwise overlap statistics.

    Parameters
    ----------
    result
        :class:`~crispyx.de.overlap.OverlapResult` from
        :func:`~crispyx.tl.compute_overlap`.
    metric
        ``"jaccard"`` (default) or ``"count"``.
    ax
        Existing :class:`matplotlib.axes.Axes`; a new figure is created if
        ``None``.
    cmap
        Matplotlib colormap name.
    annot
        Annotate each cell with the numeric value.
    fmt
        Number format. Defaults to ``".2f"`` for Jaccard and ``"d"`` for
        counts.
    title
        Figure title. Defaults to ``"Jaccard similarity"`` or
        ``"Overlap counts"``.

    Returns
    -------
    matplotlib.axes.Axes or None
    """
    plt = _require_matplotlib()
    if plt is None:
        return None

    data = result.jaccard_matrix if metric == "jaccard" else result.count_matrix
    default_fmt = ".2f" if metric == "jaccard" else "d"
    fmt = fmt or default_fmt
    title = title or (
        "Jaccard similarity" if metric == "jaccard" else "Overlap counts"
    )
    n = len(data)

    try:
        import seaborn as sns  # type: ignore[import]
        if ax is None:
            _, ax = plt.subplots(figsize=(max(4, n * 0.8), max(3, n * 0.7)))
        sns.heatmap(
            data,
            ax=ax,
            cmap=cmap,
            annot=annot,
            fmt=fmt,
            linewidths=0.5,
            square=True,
            vmin=0,
            vmax=1.0 if metric == "jaccard" else None,
            cbar_kws={"shrink": 0.6},
        )
        ax.set_title(title)
    except ImportError:
        if ax is None:
            _, ax = plt.subplots(figsize=(max(4, n * 0.8), max(3, n * 0.7)))
        arr = data.to_numpy(dtype=float)
        vmax = 1.0 if metric == "jaccard" else None
        im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_xticklabels(data.columns, rotation=45, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(data.index)
        if annot:
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    ax.text(
                        j, i, f"{arr[i, j]:{fmt}}",
                        ha="center", va="center", fontsize=8,
                    )
        ax.figure.colorbar(im, ax=ax, shrink=0.6)
        ax.set_title(title)

    return ax


def plot_control_guide_correlation(
    corr: pd.DataFrame,
    *,
    cluster: bool = True,
    ax=None,
    cmap: str = "RdBu_r",
    title: str | None = "Control guides: correlation of expression deviations",
):
    """Heatmap of :func:`crispyx.pp.control_guide_correlation`.

    Guides are ordered by hierarchical clustering (average linkage on
    1 - correlation) when ``cluster``, so guides that share variation sit
    together; labels carry each profile's number of cells. Colours run from
    -1 to 1.

    Parameters
    ----------
    corr
        :func:`crispyx.pp.control_guide_correlation`'s result.
    cluster
        Order the guides by hierarchical clustering; else as given.
    ax
        Axes to draw on; a new figure when ``None``.
    cmap
        Colour map.
    title
        Axes title; none when ``None``.

    Returns
    -------
    matplotlib.axes.Axes or None
        ``None`` when matplotlib is not installed.
    """
    plt = _require_matplotlib()
    if plt is None:
        return None
    order = list(corr.index)
    if cluster and len(order) > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        distance = np.clip(1.0 - corr.to_numpy(dtype=float), 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)
        order = [order[i] for i in leaves_list(linkage(squareform(distance, checks=False), "average"))]
    matrix = corr.loc[order, order]
    n_cells = corr.attrs.get("n_cells", {})
    labels = [f"{name} ({n_cells[name]:,})" if name in n_cells else name for name in order]
    n = len(order)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, 0.32 * n + 3), max(3.5, 0.32 * n + 2)))
    image = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=7)
    ax.figure.colorbar(image, ax=ax, shrink=0.6, label="Pearson r")
    if title:
        ax.set_title(title, fontsize=10)
    return ax
