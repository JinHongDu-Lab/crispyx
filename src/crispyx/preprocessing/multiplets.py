"""Barcode multiplets: barcodes of one droplet or cell counted as several cells."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import anndata as ad
import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression

from .._core import messages as _messages
from .._core.budget import _EvictEvery, _releasing, _resolve_memory_limit_bytes, warn_if_disk_space_low
from .._core.grouping import label_strings
from ..io.backed import AnnData, resolve_data_path, resolve_path_to_update
from ..io.files import scratch
from ..io.h5 import load_obs, load_var, write_obs_columns, write_uns_dict_to_h5ad
from ..io.stream import (
    _ensure_csr,
    _matrix_shape_and_nbytes,
    _open_matrix,
    _validate_counts_chunk,
    read_matrix_rows,
)

# Barcodes sampled to choose the genes, and at most read at a time.
_READ_CELLS = 5_000
# The share of the memory budget that the counts may take, the rest being for the rows read.
_COUNTS_SHARE = 2 / 3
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
# Nor are those with so many deeper cells of their guide that more than this would match by chance: hardly any match is then close
# enough to tell, and a guide's many cells would all be compared with each other.
_MOST_BY_CHANCE = 1.0
# Barcodes of a batch compared with the cells their guide has in another.
_ACROSS = 5_000
# Two batches seem to share droplets where cells of one guide match between them more times as often as those of two guides, and do so
# for no fewer guides, as one cell like another by chance matches all barcodes of its droplet, and half of the matches lie within so
# many standard deviations: where few match by chance these are mostly just close enough, the median at 2.
_LARGE_FACTOR, _FEW_GUIDES, _CLOSE_Z = 10, 5, 1.75
# The fewest barcodes outside a batch's largest guide that they are drawn from, where the batch has them.
_NULL_CELLS = 200
_STATUS = ["compared", "deepest", "too_shallow", "too_many_by_chance"]


# A check for a division by 0, which Python's rules ask for, would keep the loop from being vectorised.
@nb.njit(cache=True, nogil=True, error_model="numpy", fastmath={"reassoc", "contract", "arcp"})
def _pool_z(a: np.ndarray, b: np.ndarray, depth_a: float, depth_b: float, level: np.ndarray) -> float:
    """How far two cells' counts are from two samples of one pool of RNA, in
    standard deviations, where the first's batch counts each gene ``level``
    times as often as the second's.

    Of a gene's ``t`` counts in the two, one pool gives the first cell a
    binomial share with ``q = depth_a level / (depth_a level + depth_b)``. The
    sum over genes of ``sqrt(t) ((a - q t)^2 / (t q (1 - q)) - 1)`` then has
    mean 0 and the variance ``sum t (2 + (1 - 6 q (1 - q)) / (t q (1 - q)))``,
    a little less where few genes hold much of the depths, which are their
    sums; genes that differ beyond sampling add to it. A gene of one count
    tells nothing."""
    if depth_a <= 0 or depth_b <= 0:
        return np.inf
    of_a = np.float32(depth_a / depth_b)
    one = np.float32(1)
    total = variance = np.float32(0)
    for g in range(a.size):
        x, y = np.float32(a[g]), np.float32(b[g])
        t = x + y
        tells = np.float32(t > one)  # a factor and no branch, so that the loop is vectorised
        odds = of_a * level[g]  # q / (1 - q)
        root = np.sqrt(max(t, one))
        per = one / (odds * root)  # the only division
        away = x - y * odds  # a - q t, times 1 + odds
        total += tells * (away * away * per - root)
        variance += tells * (np.float32(2) * t + per * root + odds - np.float32(4))
    return total / np.sqrt(variance) if variance > 0 else np.inf


@nb.vectorize(cache=True)
def _shared_depth(depth_a, depth_b):
    """The depth at which a pair's differences show: that of two cells of
    equal depth is half of it, that of a shallow and a deep one the shallow's."""
    return depth_a * depth_b / max(depth_a + depth_b, 1.0)


class _Batch(NamedTuple):
    """A batch's barcodes, sorted by guide and the deepest of each first."""

    counts: np.ndarray  # also of others
    row: np.ndarray  # their rows of it
    depth: np.ndarray  # their counts in it
    total: np.ndarray  # and in all genes, by which they are sorted
    guide: np.ndarray
    profile: np.ndarray  # the share of the batch's counts that each gene has

    def take(self, which: np.ndarray) -> _Batch:
        return self._replace(row=self.row[which], depth=self.depth[which], total=self.total[which], guide=self.guide[which])


@nb.njit(parallel=True, cache=True)
def _closest_deeper(counts: np.ndarray, row: np.ndarray, depth: np.ndarray, first: np.ndarray, last: np.ndarray, others: np.ndarray,
                    others_row: np.ndarray, others_depth: np.ndarray, level: np.ndarray, at_depth: np.ndarray, rate: np.ndarray,
                    known: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each barcode how many of the deeper ones of its guide, which are the
    ``others`` from ``first`` to before ``last``, would match it by chance,
    from the ``rate`` of pairs ``at_depth``; how far the closest is; and which
    it is.

    ``inf`` matches, and none is looked for, for a barcode below
    ``_MIN_COUNTS``, one of over ``_MOST_BY_CHANCE``, and where the rate is
    not known: where one match more among the two-guide pairs as shallow as
    each of its own would add over ``_FDR``, as that none was seen does not
    show that there are none. ``known`` holds the sorted depths of those
    pairs; shallower ones match the more, so they bound the rate."""
    chance, z, closest = np.zeros(row.size), np.full(row.size, np.inf), np.zeros(row.size, dtype=np.int64)
    for j in nb.prange(row.size):
        unseen = np.inf if depth[j] < _MIN_COUNTS and last[j] > first[j] else 0.0
        for i in range(first[j], last[j]):
            shared = _shared_depth(others_depth[i], depth[j])
            as_shallow = np.searchsorted(known, shared, side="right")
            chance[j] += np.interp(shared, at_depth, rate)
            unseen += 1.0 / as_shallow if as_shallow else np.inf
        if chance[j] > _MOST_BY_CHANCE or unseen > _FDR:
            chance[j] = np.inf
            continue
        for i in range(first[j], last[j]):
            far = _pool_z(counts[row[j]], others[others_row[i]], depth[j], others_depth[i], level)
            if far < z[j]:
                z[j], closest[j] = far, i
    return chance, z, closest


@nb.njit(parallel=True, cache=True)
def _pairs_z(counts: np.ndarray, row: np.ndarray, depth: np.ndarray, others: np.ndarray, others_row: np.ndarray, others_depth: np.ndarray,
             level: np.ndarray) -> np.ndarray:
    z = np.empty(row.size)
    for k in nb.prange(row.size):
        z[k] = _pool_z(counts[row[k]], others[others_row[k]], depth[k], others_depth[k], level)
    return z


@nb.njit(cache=True)
def _sum_rows(counts: np.ndarray, row: np.ndarray) -> np.ndarray:
    total = np.zeros(counts.shape[1])
    for i in row:
        for g in range(total.size):
            total[g] += counts[i, g]
    return total


def _row_parts(matrix, rows: np.ndarray, n_read: int, evict: Callable[[int], None]) -> Iterator[tuple[slice, sp.csr_matrix]]:
    """The sorted ``rows``, ``n_read`` at a time, with up to four times as many
    read at once. ``evict`` is told how many rows they lie among, of which
    HDF5 reads whole chunks, whatever it is asked for."""
    for start in range(0, rows.size, n_read):
        part = rows[start:start + n_read]
        low, high = int(part[0]), int(part[-1]) + 1
        whole = high - low <= 4 * part.size  # one read of the stretch is faster than one for each row
        block = read_matrix_rows(matrix, slice(low, high) if whole else part)
        evict(high - low)
        if whole:
            block = block[part - low]  # the stretch is not held while its rows are used, and the next is read
        yield slice(start, start + n_read), _ensure_csr(block)


def _read_counts(matrix, rows: np.ndarray, n_read: int, genes: np.ndarray, is_gene: np.ndarray, evict: Callable[[int], None], *,
                 name: str,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The counts of the sorted ``rows`` at ``genes``, dense, and each row's
    sum of these and over the columns where ``is_gene``."""
    counts, sizes = np.empty((rows.size, genes.size), dtype=np.int32), np.empty((rows.size, 2))
    for at, part in _row_parts(matrix, rows, n_read, evict):
        _validate_counts_chunk(part, context=name)
        counts[at] = np.rint(part[:, genes].toarray())
        sizes[at, 0], sizes[at, 1] = counts[at].sum(axis=1), part @ is_gene.astype(np.float64)
    return counts, sizes


@contextmanager
def _counts_by_batch(matrix, rows: np.ndarray, edges: np.ndarray, n_held: int, n_read: int, genes: np.ndarray, is_gene: np.ndarray,
                     evict: Callable[[int], None], *, near: Path, name: str, verbose: int | bool,
                     ) -> Iterator[tuple[np.ndarray, Callable[[int], tuple[np.ndarray, np.ndarray]]]]:
    """The counts (:func:`_read_counts`) of the ``rows``, which are sorted by
    batch, batch ``b`` from ``edges[b]``, and in each as in the file: the
    rows' sums, and a function that gives the counts of a batch, as an array
    and the batch's rows of it.

    The file is read once, in its order, whatever that of the batches. Of more
    than ``n_held`` rows the counts go to a scratch file, sorted by batch,
    ``n_held`` rows at a time, and a batch is read back from it."""
    in_file = np.argsort(rows)
    if rows.size <= n_held:
        counts, sums = _read_counts(matrix, rows[in_file], n_read, genes, is_gene, evict, name=name)
        at = np.argsort(in_file)
        yield sums[at], lambda b: (counts, at[edges[b]:edges[b + 1]])
        return
    sums, row_bytes = np.empty((rows.size, 2)), 4 * genes.size
    with (scratch(name, near, nbytes=row_bytes * rows.size, suffix=".bin", verbose=verbose) as stored,
          open(stored, "w+b") as file):
        warn_if_disk_space_low(row_bytes * rows.size, stored, context=f"{name} counts")
        evict_stored = _EvictEvery(stored)
        for start in _releasing(range(0, rows.size, n_held)):
            part = in_file[start:start + n_held]
            counts, sums[part] = _read_counts(matrix, rows[part], n_read, genes, is_gene, evict, name=name)
            to = np.argsort(part)
            ends = (np.diff(part[to]) > 1) | (np.arange(1, part.size) % n_read == 0)  # a write copies its rows
            for run in np.split(to, np.flatnonzero(ends) + 1):
                file.seek(row_bytes * int(part[run[0]]))
                file.write(counts[run])
                evict_stored(row_bytes * run.size)
            counts = None

        def of_batch(b: int) -> tuple[np.ndarray, np.ndarray]:
            n = int(edges[b + 1] - edges[b])
            file.seek(row_bytes * int(edges[b]))
            counts = np.fromfile(file, dtype=np.int32, count=n * genes.size).reshape(n, genes.size)
            evict_stored(counts.nbytes)
            return counts, np.arange(n)

        yield sums, of_batch


def _compare(batch: _Batch, others: _Batch, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A batch's barcodes with the deeper ones of their guide among the
    ``others``, which are the same batch or another.

    Returns for each barcode the matches by chance, were its guide's cells as
    unlike as those of two guides (``inf`` where not compared), how far the
    closest is, which it is, and how many were deeper; and how far apart pairs
    of two guides are, one of the batch and one of the others, from which the
    chance is estimated."""
    first, end = (np.searchsorted(others.guide, batch.guide, side=side) for side in ("left", "right"))
    if others is batch:
        last = np.arange(batch.guide.size)
    else:
        order = np.lexsort((-np.r_[others.total, batch.total], np.r_[others.guide, batch.guide]))
        last = np.empty_like(order)
        last[order] = np.cumsum(order < others.guide.size)
        last = last[others.guide.size:]
    # A random barcode with a random one of another guide, each pair once.
    n, size = others.guide.size, end - first
    left = rng.integers(0, batch.guide.size, int(np.clip(5 * (last - first).sum(), *_NULL_PAIRS)))
    left = left[size[left] < n]
    right = rng.integers(0, n - size[left])
    right += np.where(right >= first[left], size[left], 0)
    if others is batch:
        left, right = np.minimum(left, right), np.maximum(left, right)
    left, right = np.divmod(np.unique(left * n + right), n)
    level = (batch.profile / others.profile).astype(np.float32)
    apart = _pairs_z(batch.counts, batch.row[left], batch.depth[left], others.counts, others.row[right], others.depth[right], level)
    shared = _shared_depth(batch.depth[left], others.depth[right])
    # The deeper a pair, the rarer a match by chance. As if a deeper one still had matched: that none of a few does is not a rate of 0.
    fit = IsotonicRegression(increasing=False).fit(np.r_[shared, shared.max(initial=0) + 1], np.r_[apart < _SAME_Z, True])
    chance, z, closest = _closest_deeper(
        batch.counts, batch.row, batch.depth, first, last, others.counts, others.row, others.depth, level,
        fit.X_thresholds_.astype(np.float64), fit.y_thresholds_.astype(np.float64), np.sort(shared))
    return chance, z, closest, last - first, apart


def _by_shared_guides(batch: np.ndarray, guide: np.ndarray, n_batches: int) -> np.ndarray:
    """An order of the batches in which each comes after one that shares its
    guides, as where the lanes of two guide libraries take turns in the file:
    the first left of those that have at least half as many guides in common
    with the one before as any. That is the order in the file where all have
    the same guides."""
    has = sp.csr_matrix((np.ones(batch.size, dtype=np.int64), (batch, guide)), shape=(n_batches, guide.max(initial=0) + 1))
    has.data[:] = 1
    common, left, order = (has @ has.T).tocsr(), np.ones(n_batches, dtype=bool), [0]
    for _ in range(1, n_batches):
        left[order[-1]] = False
        shared = common[order[-1]].toarray().ravel() * left
        order.append(int(np.argmax(left & (2 * shared >= shared.max()))))
    return np.array(order)


def _matches_across(batch: _Batch, others: _Batch, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of some of a batch's barcodes, as many as are compared with the deeper
    ones their guide has in another batch, how many matches each would have by
    chance were they of two guides, how far the closest is, and their guides.
    None are of one droplet."""
    some = batch.take(np.sort(rng.choice(batch.row.size, min(batch.row.size, _ACROSS), replace=False)))
    chance, z, _, deeper, _ = _compare(some, others, rng)
    compared = (deeper > 0) & np.isfinite(chance)
    return chance[compared], z[compared], some.guide[compared]


def _guide_factor(chance: np.ndarray, z: np.ndarray) -> tuple[float, np.ndarray]:
    """How many times the ``chance`` of barcodes that share no droplet with
    the ones they are compared with has to be for as many to match as do, by
    how far the closest is, ``z``, which a barcode does by chance with the
    probability ``1 - exp(-chance)``; never below 1. Guides differ in how
    alike their cells are, and a barcode likely to match anyway tells little
    of it: those of the least chance are used, at least half of them. Also
    returns which of these match."""
    few = chance <= max(_FDR, np.median(chance))
    near, chance = few & (z < _SAME_Z), chance[few]
    n = min(near.sum(), chance.size - 0.5)  # no factor is large enough for all to match

    def too_many(factor: float) -> float:
        return -np.expm1(-factor * chance).sum() - n

    return 1.0 if too_many(1.0) >= 0 else brentq(too_many, 1.0, np.log(4 * chance.size) / chance.min()), near


def _times_as_if_shared(chance: np.ndarray, z: np.ndarray, guide: np.ndarray) -> float:
    """How many times as often barcodes match those of their guide in another
    batch (:func:`_matches_across`) as those of two guides, where that looks as
    if the two held the same droplets, and 0 where it does not."""
    if not chance.size:
        return 0.0
    times, near = _guide_factor(chance, z)
    seems = times > _LARGE_FACTOR and np.unique(guide[near]).size >= _FEW_GUIDES and np.median(z[near]) < _CLOSE_Z
    return times if seems else 0.0


def _by_chance_as_close(chance: np.ndarray, z: np.ndarray, apart: np.ndarray) -> np.ndarray:
    """Of each barcode's ``chance`` matches by chance, how many would be as
    close as its own, ``z``: the share of the matches among barcodes that share
    no droplet that are, of which ``apart`` holds the distances. ``inf`` for
    one without a match."""
    near = np.sort(apart[apart < _SAME_Z])
    share = (np.searchsorted(near, z, side="right") + 1) / (near.size + 1)
    return np.where(z < _SAME_Z, chance, np.inf) * share


def _marked(as_close: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """The barcodes that would least often match ``as_close`` by chance, as
    many as keep those that do within ``_FDR`` of them. At a limit on
    ``as_close`` a barcode is marked by chance as often as the limit says, or
    as it matches at all."""
    limit, at_all = np.sort(as_close[np.isfinite(as_close)]), np.sort(chance[np.isfinite(chance)])
    n_below = np.searchsorted(at_all, limit)
    by_chance = np.r_[0.0, np.cumsum(at_all)][n_below] + limit * (at_all.size - n_below)
    within = by_chance <= _FDR * np.searchsorted(limit, limit, side="right")
    return as_close <= limit[within].max(initial=-1.0)


def _cells_to_read(obs: pd.DataFrame, batch_key: str, guide_column: str, cell_mask: np.ndarray | None,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The rows of the cells tested, their batch and guide as numbers and the
    names of the batches; which of them are read, sorted by batch; and where
    each batch starts among these."""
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
    if rows.size:  # by the cells that are compared, which have another of their guide in the batch
        by_guides = _by_shared_guides(batch[~alone], guide[~alone], len(batches))
        batch, batches = np.argsort(by_guides)[batch], np.asarray(batches, dtype=object)[by_guides]

    # The barcodes of each batch that share their guide, and others until _NULL_CELLS are not of its largest guide.
    order = np.lexsort((alone, batch))
    place = np.arange(rows.size) - np.searchsorted(batch[order], batch[order])
    n_shared = np.bincount(batch, weights=~alone, minlength=len(batches)).astype(np.int64)
    largest = pd.Series(np.bincount(group)[group]).groupby(batch).max().to_numpy() if rows.size else n_shared
    read = order[place < np.where(n_shared > 0, n_shared + np.maximum(_NULL_CELLS - (n_shared - largest), 0), 0)[batch[order]]]
    return rows, batch, batches, guide, read, np.searchsorted(batch[read], np.arange(len(batches) + 1))


def _n_held(budget: float) -> int:
    """The barcodes whose counts may be in memory at once."""
    return max(int(_COUNTS_SHARE * budget / (4 * _N_GENES)), 1)


def _estimate_shape_for_scrub_multiplets(
    path: Path, *, batch_key: str, guide_column: str, cell_mask: np.ndarray | None = None, memory_limit_gb: float | None = None,
    **_ignored,
) -> dict[str, float]:
    """The counts of up to 3,000 genes in int32, in a scratch file when they
    do not fit in their share of the memory budget (``"tempdir"``)."""
    n_read = _cells_to_read(load_obs(path), batch_key, guide_column, cell_mask)[4].size
    if n_read <= _n_held(_resolve_memory_limit_bytes(memory_limit_gb, "pp.scrub_multiplets")):
        return {}
    var = load_var(path)
    n_genes = (var["feature_types"] == "Gene Expression").sum() if "feature_types" in var else len(var)
    return {"tempdir": 4.0 * min(int(n_genes), _N_GENES) * n_read}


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
    independent cells, so its p-values come out too small. All barcodes of
    such a group but the deepest are marked, ``True`` in
    ``obs["predicted_multiplet"]``. Nothing is removed: pass
    ``cell_mask=~obs["predicted_multiplet"].to_numpy()`` to
    :func:`crispyx.tl.nb_offset_test` or :func:`crispyx.pb.aggregate`, or to
    :func:`crispyx.write_filtered_subset` for a file that any test takes.

    Each barcode is compared with the deeper ones of its guide and batch, and
    matches one when their counts differ by no more than two samples of one
    pool of RNA do: given a gene's counts in both, the first has a binomial
    share of them. Different cells vary beyond that, also those of one
    perturbation, if they were sequenced deeply enough for it to show. How
    often they match all the same is measured in the file:

    - Two guides share no droplet, so pairs of them show how often different
      cells match at each depth, in each batch. Summed over the barcodes one
      is compared with, that is how many matches it would have by chance.
    - Two batches share none either, so the cells a guide has in another batch
      show how many times more often those of one guide match, as they share its
      effect (batches are brought to the same average first).
    - The matches in both show how close those by chance are. Two samples of
      one pool are closer.

    Of the barcodes that match, those are marked that would least often match
    as closely by chance, as many as keep the ones by chance within 10 % of
    them. Where different cells match as often as barcodes of one guide and
    batch do, none is marked. Not compared are barcodes of fewer than 1,500
    counts in the 3,000 most expressed genes, and those with so many deeper
    cells of their guide that more than one would match by chance.

    As the limit is a share of the marked ones, more multiplets in some batches
    let more of the less certain matches of the others be marked.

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
        ``obs`` column of the capture lanes, a batch here: one droplet run each
        (a channel of a 10x chip, or GEM well), whose barcodes alone can share a
        droplet. Not the sequencing lanes, which split a library's droplets, nor
        a day or plate of several runs. Capture lane and donor in one column does
        too. Two batches with droplets in common hide the multiplets; a warning
        says when it looks so, which it does not always.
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
        Memory limit of the process, two thirds of which may hold counts, 12 kB
        a barcode, and a third the rows being read. The counts of more barcodes
        go to a scratch file, of which two batches are held whatever the limit:
        in the temporary directory when it is on disk with room, else beside the
        input (:func:`crispyx.estimate_disk_usage` tells its size). Either way
        the file is read once (one stored as CSC once per 5,000 cells, or
        fewer). ``None`` detects the memory available.
    inplace
        Write the columns to the file's ``obs``, and the table of batches
        to ``uns["scrub_multiplets"]``, and return ``None``; ``False`` returns
        the columns, with the table as a dictionary of lists in ``attrs``.
    verbose
        Print progress.

    Returns
    -------
    pd.DataFrame or None
        Indexed like ``obs``: ``multiplet_group``, a number shared by the
        barcodes of a group and 0 for all others; ``multiplet_score``, by which
        barcodes are marked, ``-log10`` of the probability that a different cell
        is as close by chance (3 is one in a thousand): 0 for a barcode that
        matches none, missing for one that was not compared;
        ``multiplet_status``, which says why: ``"compared"`` with the deeper
        barcodes of its guide and batch, or not, as it is the ``"deepest"`` (or
        only) one of them, ``"too_shallow"``, of too few counts, or
        ``"too_many_by_chance"``, with so many deeper ones that more than one
        could match by chance (or where too few pairs of two guides are as
        shallow to show how often), and missing for a cell that was not tested;
        and ``predicted_multiplet``, true for a group's barcodes but the
        deepest. The table has a row per batch: how many barcodes are
        ``compared``, ``too_shallow`` and ``too_many_by_chance``;
        ``matching``, the compared ones that match;
        ``by_chance``, how many would if all were different cells; ``marked``;
        ``two_guide_pairs`` with ``two_guide_rate``, the share of them that
        match; and ``guide_factor``, one for the file, how many times more often
        different cells of one guide match, which ``by_chance`` includes
        (``nan``, and taken as 1, where too few guides have cells in two
        batches: the scores are then too high).
    """
    name = "pp.scrub_multiplets"
    path = resolve_path_to_update(data, "obs") if inplace else resolve_data_path(data)
    _messages.print_reading(verbose, name, path)
    obs = load_obs(path)
    rows, batch, batches, guide, read, edges = _cells_to_read(obs, batch_key, guide_column, cell_mask)

    var = load_var(path)
    is_gene = (var["feature_types"] == "Gene Expression").to_numpy() if "feature_types" in var else np.ones(len(var), dtype=bool)
    if not is_gene.any():
        raise ValueError(f"{name}: no column of the matrix is a gene: var['feature_types'] holds "
                         f"{sorted(var['feature_types'].astype(str).unique())} and not 'Gene Expression'")
    genes = np.flatnonzero(is_gene)

    rng = np.random.default_rng(0)
    chance, z = np.full(len(obs), np.nan), np.full(len(obs), np.inf)
    closest, deeper, shallow = np.arange(len(obs)), np.zeros(len(obs), dtype=np.int64), np.zeros(len(obs), dtype=bool)
    table, across, last, near = [], [], None, []
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    key = "X" if layer is None else f"layers/{layer}"
    (n_rows, _), n_bytes = _matrix_shape_and_nbytes(path, key)
    # Of the rest of the budget for the rows read at once: four parts, and the copies of one, as sparse up to three times a dense one.
    row_bytes = max(n_bytes / max(n_rows, 1), 1)
    n_read = int(np.clip((1 - _COUNTS_SHARE) * budget / (8 * row_bytes), 1, _READ_CELLS))
    with _open_matrix(path, key) as matrix:
        evict_read = _EvictEvery(read=[getattr(matrix, "group", matrix).file.filename])  # a standardized file links to its source's

        def evict(n: int) -> None:
            evict_read(n * row_bytes)

        if read.size:
            sample = np.sort(rng.choice(rows[read], min(read.size, _READ_CELLS), replace=False))
            level = sum(np.asarray(part.sum(axis=0, dtype=np.float64)).ravel() for _, part in _row_parts(matrix, sample, n_read, evict))[genes]
            genes = np.sort(genes[np.argsort(-level, kind="stable")[:_N_GENES]])
        read = read[np.lexsort((read, batch[read]))]  # in each batch as in the file

        with _counts_by_batch(matrix, rows[read], edges, _n_held(budget), n_read, genes, is_gene, evict, near=path.parent,
                              name=name, verbose=verbose) as (sums, counts_of):
            for b in _releasing(np.flatnonzero(np.diff(edges))):
                own, (counts, at) = slice(edges[b], edges[b + 1]), counts_of(b)
                by = np.lexsort((-sums[own, 1], guide[read[own]]))
                cells, at, (depth, total) = rows[read[own]][by], at[by], sums[own][by].T
                profile = _sum_rows(counts, at) + 1.0  # no gene at 0
                this = _Batch(counts, at, depth, total, guide[read[own]][by], profile / profile.sum())
                chance[cells], z[cells], match, deeper[cells], apart = _compare(this, this, rng)
                closest[cells], shallow[cells] = cells[match], depth < _MIN_COUNTS
                near.append(apart[apart < _SAME_Z])
                table.append({"batch": b, "two_guide_pairs": apart.size, "two_guide_rate": near[-1].size / apart.size if apart.size else np.nan})
                if last:  # both ways: a deeper batch's barcodes have few deeper ones in a shallower one
                    ways = _matches_across(this, last, rng), _matches_across(last, this, rng)
                    across.append([np.concatenate(each) for each in zip(*ways)])
                last = this
            counts = counts_of = this = last = None

    # Cells of one guide share its effect, and match by chance more often than those of two: between batches, so many times.
    chance[deeper == 0] = np.inf  # a guide's deepest has none to match
    all_across = [np.concatenate(each) for each in zip(*across)] if across else [np.zeros(0)] * 3
    chance_across, z_across, _ = all_across
    measured = chance_across.size > 0.2 * min(np.isfinite(chance).sum(), 10_000)  # a few, compared both ways, do not show it
    factor = _guide_factor(chance_across, z_across)[0] if measured else 1.0
    chance *= factor
    chance[chance > _MOST_BY_CHANCE] = np.inf
    compared = np.isfinite(chance)
    matching = compared & (z < _SAME_Z)
    # With those between batches of which more than one match is by chance, which are closer: without them the scores are too high.
    as_close = _by_chance_as_close(chance, z, np.concatenate([*near, z_across]))
    minor = _marked(as_close, chance)
    score = np.where(compared, 0.0, np.nan)
    score[matching] = -np.log10(-np.expm1(-as_close[matching]))
    marked, label = np.flatnonzero(minor), np.arange(len(obs))
    for i in marked[np.argsort(deeper[marked], kind="stable")]:  # the deeper ones first, whose group is then known
        label[i] = label[closest[i]]
    together = np.isin(label, label[marked])
    group = np.zeros(len(obs), dtype=np.int64)
    group[together] = pd.factorize(label[together])[0] + 1

    def per_batch(values: np.ndarray) -> np.ndarray:
        return np.bincount(batch, weights=values[rows], minlength=len(batches))[table["batch"]]

    table = pd.DataFrame(table, columns=["batch", "two_guide_pairs", "two_guide_rate"])
    tested = np.zeros(len(obs), dtype=bool)
    tested[rows] = True
    status = pd.Categorical.from_codes(np.select([~tested, compared, deeper == 0, shallow], [-1, 0, 1, 2], 3), _STATUS)
    counts = {**{why: status == why for why in ("compared", "too_shallow", "too_many_by_chance")}, "matching": matching, "marked": minor}
    for column, which in counts.items():
        table[column] = per_batch(which).astype(np.int64)
    table["by_chance"] = per_batch(np.where(compared, -np.expm1(-chance), 0.0))
    table["guide_factor"] = factor if measured else np.nan
    table = table.assign(batch=np.asarray(batches, dtype=object)[table["batch"]].astype(str))
    n_shallow, n_by_chance, n_unmarked = table["too_shallow"].sum(), table["too_many_by_chance"].sum(), matching.sum() - marked.size
    found = (f"{matching.sum():,} of {compared.sum():,} barcodes match a deeper one of their guide and batch, "
             f"{table['by_chance'].sum():,.0f} would by chance, and {marked.size:,} are marked")
    # Each two batches compared, as one pair among many does not show in all together; and all, as each pair may have few matches.
    pairs = zip(map(_times_as_if_shared, *zip(*across)) if across else [], table["batch"], table["batch"][1:])
    shared = sorted((pair for pair in pairs if pair[0]), reverse=True)
    times, which = (shared[0][0], f" {shared[0][1]!r} and {shared[0][2]!r}") if shared else (_times_as_if_shared(*all_across), "")
    if times:
        most = f" (the most of {len(shared):,} such pairs)" if len(shared) > 1 else ""
        _messages.warn(name, f"cells of one guide match between batches{which} {times:,.0f} times as often as cells of two guides{most}, "
                             "and more closely than most do by chance, as when batches hold the same droplets, whose barcodes are then not "
                             f"compared and can hide other multiplets: check that each {batch_key!r} is a whole capture lane (one droplet "
                             "run, not a sequencing lane), and that no library is in the file twice. Cells of one guide that are nearly "
                             "all alike match as often")
    untold = n_shallow + n_by_chance + n_unmarked
    if untold > 0.01 * (deeper > 0).sum():
        _messages.warn(name, f"{found}. {untold:,} more may be multiplets but cannot be told from different cells: {n_shallow:,} have "
                             f"fewer than {_MIN_COUNTS:,} counts in the {_N_GENES:,} most expressed genes; {n_by_chance:,} have so many "
                             "deeper cells of their guide that more than one could match by chance, or too few pairs of two guides of "
                             f"the batch are as shallow to show how often; and {n_unmarked:,} match no closer than different cells do")
    if marked.size and not measured:
        _messages.warn(name, "too few guides have cells in two batches, which would show how much more often cells of one guide match "
                             "by chance than those of two, so more of the marked barcodes may be different cells")
    _messages.print_done(verbose, name, found)
    result = pd.DataFrame({"multiplet_group": group, "multiplet_score": score, "multiplet_status": status,
                           "predicted_multiplet": minor}, index=obs.index)
    if not inplace:
        result.attrs["batches"] = table.to_dict("list")
        return result
    write_obs_columns(path, {column: values.array for column, values in result.items()})
    write_uns_dict_to_h5ad(path, "scrub_multiplets", table.to_dict("list"))
    return None
