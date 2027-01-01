"""Barcode multiplets: barcodes of one droplet or cell counted as several cells."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.isotonic import IsotonicRegression

from .._core import messages as _messages
from .._core.budget import _releasing, _resolve_memory_limit_bytes
from .._core.grouping import label_strings
from ..io.backed import AnnData, resolve_data_path, resolve_path_to_update
from ..io.h5 import load_obs, load_var, write_obs_columns, write_uns_dict_to_h5ad
from ..io.stream import (
    _contiguous_bands,
    _ensure_csr,
    _matrix_shape_and_nbytes,
    _open_matrix,
    _validate_counts_chunk,
    read_matrix_rows,
)

# Barcodes sampled to choose the genes, and at most read at a time.
_READ_CELLS = 5_000
# The most expressed genes, which hold most of a cell's counts and with them what the test can see.
_N_GENES = 3_000
# Two samples of one pool of RNA lie within this many standard deviations: 99 % of them, at any depth. Within 3 come 99.9 %,
# and in real screens twice the matches by chance, among which fewer multiplets can be told.
_SAME_Z = 2.5
# The share of the marked barcodes that may be different cells, and the most matches by chance a marked one may have had.
_FDR = 0.1
# Pairs of two guides compared in each batch: five times as many as of one guide, within these numbers.
_NULL_PAIRS = 50_000, 1_000_000
# Barcodes of fewer counts are not compared: different cells then match by chance, those of one guide the most.
_MIN_COUNTS = 1_500
# The fewest barcodes outside a batch's largest guide that they are drawn from, where the batch has them.
_NULL_CELLS = 200


@nb.njit(cache=True, nogil=True, fastmath={"reassoc", "contract", "arcp"})
def _pool_z(a: np.ndarray, b: np.ndarray, depth_a: float, depth_b: float) -> float:
    """How far two cells' counts are from two samples of one pool of RNA, in
    standard deviations.

    Of a gene's ``t`` counts in the two, one pool gives the first cell a
    binomial share with ``q = depth_a / (depth_a + depth_b)``. The sum over
    genes of ``sqrt(t) ((a - q t)^2 / (t q (1 - q)) - 1)`` then has mean 0 and
    the variance ``sum t (2 + (1 - 6 q (1 - q)) / (t q (1 - q)))``, a little
    less where few genes hold much of the depths, which are their sums; genes
    that differ beyond sampling add to it. A gene of one count tells
    nothing."""
    if depth_a <= 0 or depth_b <= 0:
        return np.inf
    q = depth_a / (depth_a + depth_b)
    per_v = 1.0 / (q * (1.0 - q))
    total = variance = 0.0
    for g in range(a.size):
        t = float(a[g] + b[g])
        tells = 1.0 if t >= 2.0 else 0.0  # a factor and no branch, so that the loop is vectorised
        away = a[g] - q * t
        total += tells * np.sqrt(t) * (away * away * per_v / max(t, 1.0) - 1.0)
        variance += tells * (2.0 * t + per_v - 6.0)
    return total / np.sqrt(variance) if variance > 0 else np.inf


@nb.vectorize(cache=True)
def _shared_depth(depth_a, depth_b):
    """The depth at which a pair's differences show: that of two cells of
    equal depth is half of it, that of a shallow and a deep one the shallow's."""
    return depth_a * depth_b / max(depth_a + depth_b, 1.0)


@nb.njit(parallel=True, cache=True)
def _closest_deeper(counts: np.ndarray, depth: np.ndarray, first: np.ndarray, at_depth: np.ndarray, rate: np.ndarray, known: np.ndarray,
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each barcode how many of the deeper ones of its group, which are
    rows ``first[j]`` to ``j - 1``, would match it by chance, from the ``rate``
    of pairs ``at_depth``; how far the closest is; and which it is.

    ``inf`` matches, and none is looked for, for a barcode below
    ``_MIN_COUNTS`` and where they could be over ``_FDR``: at the rate, and
    with one match more among the two-guide pairs as shallow as each of its
    own, as that none was seen does not show that there are none. ``known``
    holds the sorted depths of those pairs; shallower ones match the more, so
    they bound the rate."""
    chance, z, closest = np.zeros(first.size), np.full(first.size, np.inf), np.arange(first.size)
    for j in nb.prange(first.size):
        unseen = np.inf if depth[j] < _MIN_COUNTS and j > first[j] else 0.0
        for i in range(first[j], j):
            shared = _shared_depth(depth[i], depth[j])
            as_shallow = np.searchsorted(known, shared, side="right")
            chance[j] += np.interp(shared, at_depth, rate)
            unseen += 1.0 / as_shallow if as_shallow else np.inf
        if chance[j] + unseen > _FDR:
            chance[j] = np.inf
            continue
        for i in range(first[j], j):
            far = _pool_z(counts[i], counts[j], depth[i], depth[j])
            if far < z[j]:
                z[j], closest[j] = far, i
    return chance, z, closest


@nb.njit(parallel=True, cache=True)
def _pairs_z(counts: np.ndarray, depth: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    z = np.empty(left.size)
    for k in nb.prange(left.size):
        i, j = left[k], right[k]
        z[k] = _pool_z(counts[i], counts[j], depth[i], depth[j])
    return z


def _row_parts(matrix, rows: np.ndarray, n_read: int) -> Iterator[tuple[slice, sp.csr_matrix]]:
    """The sorted ``rows``, ``n_read`` at a time, with up to four times as many
    read at once."""
    for start in range(0, rows.size, n_read):
        part = rows[start:start + n_read]
        low, high = int(part[0]), int(part[-1]) + 1
        if high - low <= 4 * part.size:  # one read of the stretch is faster than one for each row
            yield slice(start, start + n_read), _ensure_csr(read_matrix_rows(matrix, slice(low, high))[part - low])
        else:
            yield slice(start, start + n_read), _ensure_csr(read_matrix_rows(matrix, part))


def _read_counts(matrix, rows: np.ndarray, n_read: int, genes: np.ndarray, is_gene: np.ndarray, *, name: str,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The counts of the sorted ``rows`` at ``genes``, dense, and each row's
    count over the columns where ``is_gene``."""
    counts, total = np.empty((rows.size, genes.size), dtype=np.int32), np.empty(rows.size)
    for at, part in _row_parts(matrix, rows, n_read):
        _validate_counts_chunk(part, context=name)
        counts[at] = np.rint(part[:, genes].toarray())
        total[at] = part @ is_gene.astype(np.float64)
    return counts, total


def _compare_batch(counts: np.ndarray, guide: np.ndarray, rng: np.random.Generator,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """A batch's barcodes, sorted by guide and the deepest of each first.

    Returns for each barcode the most matches by chance among the deeper ones
    of its guide (``nan`` for the deepest, ``inf`` where not compared), whether
    one matches, the row of the closest, how many there are, and the batch's
    row of the table."""
    depth = counts.sum(axis=1, dtype=np.float64)
    _, first, which, size = np.unique(guide, return_index=True, return_inverse=True, return_counts=True)
    first, size = first[which], size[which]
    deeper = np.arange(guide.size) - first
    # A random barcode with a random one of another guide, each pair once.
    left = rng.integers(0, guide.size, int(np.clip(5 * deeper.sum(), *_NULL_PAIRS)))
    left = left[size[left] < guide.size]
    right = rng.integers(0, guide.size - size[left])
    right += np.where(right >= first[left], size[left], 0)
    left, right = np.divmod(np.unique(np.minimum(left, right) * guide.size + np.maximum(left, right)), guide.size)
    match = _pairs_z(counts, depth, left, right) < _SAME_Z
    shared = _shared_depth(depth[left], depth[right])
    at_depth, rate = np.zeros(1), np.zeros(1)
    if match.size:
        # The deeper a pair, the rarer a match by chance.
        fit = IsotonicRegression(increasing=False).fit(shared, match)
        at_depth, rate = fit.X_thresholds_.astype(np.float64), fit.y_thresholds_.astype(np.float64)
    chance, z, closest = _closest_deeper(counts, depth, first, at_depth, rate, np.sort(shared))
    compared = (deeper > 0) & np.isfinite(chance)
    at_most = np.where(deeper > 0, chance + deeper / max(match.size, 1), np.nan)
    return at_most, z < _SAME_Z, closest, deeper, {
        "compared": int(compared.sum()), "not_compared": int((deeper > 0).sum() - compared.sum()), "matching": int((z < _SAME_Z).sum()),
        "by_chance": float(chance[compared].sum()), "two_guide_pairs": match.size,
        "two_guide_rate": float(match.mean()) if match.size else np.nan}


def _marked(chance: np.ndarray, matching: np.ndarray) -> np.ndarray:
    """The matching barcodes among those with the fewest matches by chance,
    as many as keep the sum of these within ``_FDR`` of the matching ones."""
    order = np.flatnonzero(chance <= _FDR)
    order = order[np.argsort(chance[order], kind="stable")]
    within = np.cumsum(chance[order]) <= _FDR * np.cumsum(matching[order])
    within[:-1] &= np.diff(chance[order]) > 0  # equal ones all or none
    return matching & (chance <= chance[order[within]].max(initial=-1.0))


def scrub_multiplets(
    data: str | Path | AnnData | ad.AnnData,
    *,
    batch_key: str,
    guide_column: str,
    cell_mask: np.ndarray | None = None,
    layer: str | None = None,
    memory_limit_gb: float | None = None,
    inplace: bool = True,
    verbose: int | bool = True,
) -> pd.DataFrame | None:
    """Barcode multiplets: barcodes of one guide and batch that hold the same RNA.

    The reverse of a doublet (:func:`crispyx.pp.scrublet`), which is two cells
    under one barcode: here one droplet or cell was counted under several
    barcodes, as when it held several beads. Every test takes them for
    independent cells, so its p-values come out too small. Nothing is removed:
    pass ``cell_mask=~obs["predicted_multiplet"].to_numpy()`` to
    :func:`crispyx.tl.nb_offset_test` or :func:`crispyx.pb.aggregate`, or to
    :func:`crispyx.write_filtered_subset` for a file that any test takes.

    Each barcode is compared with the deeper ones of its guide and batch, and
    matches one when their counts differ by no more than two samples of one
    pool of RNA do: given a gene's counts in both, the first has a binomial
    share of them. Different cells vary beyond that, also those of one
    perturbation, if they were sequenced deeply enough for it to show. Whether
    they were is measured in each batch: two guides share no droplet, so pairs
    of them show how often different cells match, which falls with their depth.
    Summed over the barcodes one is compared with, that is how many matches it
    would have by chance. The matching barcodes with the fewest are marked, as
    many as keep those by chance within 10 % of them. Barcodes of fewer than
    1,500 counts in the 3,000 most expressed genes are not compared, as cells of one guide, which share its
    effect, then match more often than those of two. Where the effects are
    strong deeper ones do too, 2 to 3 times as often in two screens of
    essential genes, so that more of the marked ones are different cells.

    Of each group the deepest barcode is kept, as Cell Ranger keeps it for
    ATAC. Their counts are not added up: a molecule can be counted under two
    barcodes, which only the reads show, and a droplet of two cells of one
    guide would become a cell of twice the depth.

    Parameters
    ----------
    data
        Path to an h5ad file of raw UMI counts, or a crispyx AnnData / backed
        anndata.AnnData.
    batch_key
        ``obs`` column of the droplet runs (capture lanes), whose barcodes
        alone can share a droplet. Lane and donor in one column does too.
    guide_column
        ``obs`` column naming each cell's guide, or its guides in one label
        where cells carry several. Cells without one (missing) are not tested.
        Give each control guide its own name: among thousands of cells under
        one label some match by chance, so real multiplets do not stand out.
        The counts must not hold the guides themselves, which set two guides
        apart: columns whose ``var["feature_types"]`` is not "Gene Expression"
        are left out.
    cell_mask
        Boolean array of the cells to test (e.g. those passing QC); others
        are in no group.
    layer
        Use ``layers[layer]`` instead of ``X``.
    memory_limit_gb
        Memory limit of the process, half of which may hold counts, 12 kB a
        barcode, and half the rows being read. The more batches fit, the faster the file is read; one batch
        is held, twice, whatever the limit. ``None`` detects the memory available.
    inplace
        Write the two columns to the file's ``obs``, and the table of batches
        to ``uns["scrub_multiplets"]``, and return ``None``; ``False`` returns
        the columns, with the table as a dictionary of lists in ``attrs``.
    verbose
        Print progress.

    Returns
    -------
    pd.DataFrame or None
        Indexed like ``obs``: ``multiplet_group``, a number shared by the
        barcodes of a group and 0 for all others, and ``predicted_multiplet``,
        true for a group's barcodes but the deepest. The table has a row per
        batch: ``compared``, the barcodes with a deeper one of their guide;
        ``not_compared``, those of them too shallow, or with too many deeper
        ones, for a match to tell; ``matching``, the compared ones that match;
        ``by_chance``, how many would if all were different cells; ``marked``;
        and ``two_guide_pairs`` with ``two_guide_rate``, the share of them that
        match.
    """
    name = "pp.scrub_multiplets"
    path = resolve_path_to_update(data, "obs") if inplace else resolve_data_path(data)
    _messages.print_reading(verbose, name, path)
    obs = load_obs(path)
    used = np.ones(len(obs), dtype=bool) if cell_mask is None else np.asarray(cell_mask, dtype=bool)
    if used.shape != (len(obs),):
        raise ValueError(f"cell_mask must be a boolean array of length n_obs ({len(obs)})")
    used = used & obs[guide_column].notna().to_numpy()
    if obs[batch_key].isna().to_numpy()[used].any():
        raise ValueError(f"obs[{batch_key!r}] has missing values")
    rows = np.flatnonzero(used)
    batch, batches = pd.factorize(label_strings(obs[batch_key])[rows])
    guide = pd.factorize(label_strings(obs[guide_column])[rows])[0]
    group = pd.factorize(batch * (guide.max(initial=0) + 1) + guide)[0]
    alone = np.bincount(group)[group] == 1

    # The barcodes of each batch that share their guide, and others until _NULL_CELLS are not of its largest guide.
    order = np.lexsort((alone, batch))
    place = np.arange(rows.size) - np.searchsorted(batch[order], batch[order])
    n_shared = np.bincount(batch, weights=~alone, minlength=len(batches)).astype(np.int64)
    largest = pd.Series(np.bincount(group)[group]).groupby(batch).max().to_numpy() if rows.size else n_shared
    read = order[place < np.where(n_shared > 0, n_shared + np.maximum(_NULL_CELLS - (n_shared - largest), 0), 0)[batch[order]]]
    edges = np.searchsorted(batch[read], np.arange(len(batches) + 1))

    var = load_var(path)
    is_gene = (var["feature_types"] == "Gene Expression").to_numpy() if "feature_types" in var else np.ones(len(var), dtype=bool)
    if not is_gene.any():
        raise ValueError(f"{name}: no column of the matrix is a gene: var['feature_types'] holds "
                         f"{sorted(var['feature_types'].astype(str).unique())} and not 'Gene Expression'")
    genes = np.flatnonzero(is_gene)

    rng = np.random.default_rng(0)
    chance, matching = np.full(len(obs), np.nan), np.zeros(len(obs), dtype=bool)
    closest, deeper = np.arange(len(obs)), np.zeros(len(obs), dtype=np.int64)
    table = []
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    bands = _contiguous_bands(np.diff(edges), per_item_bytes=4 * _N_GENES, budget_bytes=budget / 2) if read.size else []
    key = "X" if layer is None else f"layers/{layer}"
    (n_rows, _), n_bytes = _matrix_shape_and_nbytes(path, key)
    # The other half of the budget holds the rows read at once, four parts, and the copies of one, as sparse up to three times a dense one.
    n_read = int(np.clip(budget / 2 / (8 * max(n_bytes / max(n_rows, 1), 1)), 1, _READ_CELLS))
    with _open_matrix(path, key) as matrix:
        if read.size:
            sample = np.sort(rng.choice(rows[read], min(read.size, _READ_CELLS), replace=False))
            level = sum(np.asarray(part.sum(axis=0, dtype=np.float64)).ravel() for _, part in _row_parts(matrix, sample, n_read))[genes]
            genes = np.sort(genes[np.argsort(-level, kind="stable")[:_N_GENES]])

        for start, stop in _releasing(bands):
            held = np.sort(read[edges[start]:edges[stop]])
            band, total = _read_counts(matrix, rows[held], n_read, genes, is_gene, name=name)
            for b in range(start, stop):
                at = np.searchsorted(held, np.sort(read[edges[b]:edges[b + 1]]))
                if at.size:
                    at = at[np.lexsort((-total[at], guide[held[at]]))]
                    cells = rows[held[at]]
                    chance[cells], matching[cells], match, deeper[cells], row = _compare_batch(band[at], guide[held[at]], rng)
                    closest[cells] = cells[match]
                    table.append({"batch": b, **row})
            del band

    table = pd.DataFrame(table, columns=["batch", "compared", "not_compared", "matching", "by_chance", "two_guide_pairs",
                                         "two_guide_rate"])
    minor = _marked(chance, matching)
    marked, label = np.flatnonzero(minor), np.arange(len(obs))
    for i in marked[np.argsort(deeper[marked], kind="stable")]:  # the deeper ones first, whose group is then known
        label[i] = label[closest[i]]
    together = np.isin(label, label[marked])
    group = np.zeros(len(obs), dtype=np.int64)
    group[together] = pd.factorize(label[together])[0] + 1

    table.insert(5, "marked", np.bincount(batch[np.searchsorted(rows, marked)], minlength=len(batches))[table["batch"]])
    table = table.assign(batch=np.asarray(batches, dtype=object)[table["batch"]].astype(str))
    n_compared, skipped, n_matching = (int(table[column].sum()) for column in ("compared", "not_compared", "matching"))
    found = (f"{n_matching:,} of {n_compared:,} barcodes match a deeper one of their guide and batch, {table['by_chance'].sum():,.0f} "
             f"would by chance, and {marked.size:,} are marked")
    if n_matching - marked.size + skipped > 0.01 * (n_compared + skipped):
        _messages.warn(name, f"{found}. {n_matching - marked.size + skipped:,} more may be multiplets but cannot be told from different "
                             f"cells: they have fewer than {_MIN_COUNTS:,} counts in the {_N_GENES:,} most expressed genes, so many "
                             "deeper cells of their guide that one could match by chance, or too few pairs of two guides of the batch "
                             "as shallow as they are to show how often one would")
    _messages.print_done(verbose, name, found)
    result = pd.DataFrame({"multiplet_group": group, "predicted_multiplet": minor}, index=obs.index)
    if not inplace:
        result.attrs["batches"] = table.to_dict("list")
        return result
    write_obs_columns(path, {column: values.to_numpy() for column, values in result.items()})
    write_uns_dict_to_h5ad(path, "scrub_multiplets", table.to_dict("list"))
    return None
