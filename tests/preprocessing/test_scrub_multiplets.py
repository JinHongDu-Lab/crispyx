"""pp.scrub_multiplets: barcodes that hold the RNA of one droplet, counted as several cells."""

from __future__ import annotations

import weakref
from contextlib import contextmanager

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.io.stream import _open_matrix
from crispyx.preprocessing import multiplets
from crispyx.preprocessing.multiplets import _pool_z

GENES = 1200


def _cells(rng, n, *, base, spread=0.3):
    """The expression of ``n`` cells, each gene varying between them by a gamma of variance ``spread``."""
    pool = base * rng.gamma(1 / spread, spread, (n, base.size))
    return pool / pool.sum(axis=1, keepdims=True)


def _screen(path, *, depth=12_000, n_guides=30, per_group=5, lanes=3, groups=((0, 0, (1.0, 0.6)), (1, 2, (0.7, 1.0, 0.8))),
            seed=0, encode=sp.csr_matrix, effect=None, lane_effect=None, cell_depth=lambda guide: 1.0, spread=0.3):
    """``per_group`` cells of each guide (or the cells of each in a list) in
    each lane, that vary by ``spread``, sequenced to ``depth`` (or the lanes'
    in a list), in a random order, with the barcodes of ``groups`` (guide, lane, each barcode's share of
    the depth) sampling one cell. Returns the planted group of each barcode and
    its depth."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(0, 1.2, GENES)
    per_group, depth = np.broadcast_to(per_group, n_guides), np.broadcast_to(depth, lanes)
    rows = []
    for guide in range(n_guides):
        for lane in range(lanes):
            mean = base * (1 if effect is None else effect[guide]) * (1 if lane_effect is None else lane_effect[lane])
            for cell in _cells(rng, per_group[guide], base=mean, spread=spread):
                rows.append((guide, lane, 0, cell, depth[lane] * cell_depth(guide) * rng.lognormal(0, 0.2)))
    for k, (guide, lane, shares) in enumerate(groups, start=1):
        pool = _cells(rng, 1, base=base)[0]
        rows += [(guide, lane, k, pool, depth[lane] * share) for share in shares]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    counts = np.array([rng.poisson(pool * size) for *_, pool, size in rows], dtype=np.float32)
    obs = pd.DataFrame({"guide": [f"g{guide}" for guide, *_ in rows], "lane": [f"L{lane}" for _, lane, *_ in rows]},
                       index=[f"c{i}" for i in range(len(rows))])
    ad.AnnData(encode(counts), obs=obs, var=pd.DataFrame(index=[f"gene{i}" for i in range(GENES)])).write(path)
    return np.array([row[2] for row in rows]), counts.sum(axis=1)


KW = dict(batch_key="lane", guide_column="guide", verbose=False)


def _left(table):
    """Of each batch the barcodes with a deeper one of their guide that were not compared."""
    return table["too_shallow"] + table["too_many_by_chance"]


@pytest.mark.parametrize("depths", [(500, 500), (3_000, 3_000), (20_000, 20_000), (16_000, 1_000)])
def test_two_samples_of_one_pool_are_a_standard_normal_apart(depths):
    """At any depth, also where one barcode took most of the RNA; two cells are further apart the deeper they are."""
    rng = np.random.default_rng(1)
    base, same = rng.lognormal(0, 1.2, GENES), np.ones(GENES, dtype=np.float32)
    one, two = [], []
    for _ in range(600):
        pools = _cells(rng, 2, base=base)
        a, b, c = (rng.poisson(pool * size).astype(np.int32) for pool, size in zip(pools[[0, 0, 1]], (*depths, depths[1])))
        one.append(_pool_z(a, b, a.sum(), b.sum(), same))
        two.append(_pool_z(a, c, a.sum(), c.sum(), same))
    assert abs(np.mean(one)) < 0.15 and 0.8 < np.std(one) < 1.1  # under 1 where a gene holds much of the depth
    assert np.mean(np.array(one) < 3) > 0.99
    assert np.mean(two) > np.mean(one) + 0.5
    if min(depths) >= 20_000:
        assert np.min(two) > 10


@pytest.mark.parametrize("encode", [sp.csr_matrix, sp.csc_matrix, np.asarray], ids=["csr", "csc", "dense"])
def test_the_barcodes_of_a_droplet_are_grouped_and_the_deepest_kept(tmp_path, encode):
    planted, depth = _screen(tmp_path / "s.h5ad", encode=encode)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    group, minor = got["multiplet_group"].to_numpy(), got["predicted_multiplet"].to_numpy()
    np.testing.assert_array_equal(group > 0, planted > 0)
    for k in (1, 2):
        cells = np.flatnonzero(planted == k)
        assert len(set(group[cells])) == 1
        assert list(cells[~minor[cells]]) == [cells[np.argmax(depth[cells])]]
    assert len(set(group)) == 3 and minor.sum() == 3
    # Neither the deepest of a guide and lane nor the one or two not compared have a score; those that match none have 0.
    score = got["multiplet_score"].to_numpy()
    assert score[minor].min() > 2 and 90 <= np.isnan(score).sum() <= 93 and np.nansum(score[~minor]) == 0
    status = got["multiplet_status"]
    assert (status == "deepest").sum() == 90 and status[minor].eq("compared").all() and status.notna().all()
    np.testing.assert_array_equal(status == "compared", ~np.isnan(score))
    table = pd.DataFrame(got.attrs["batches"]).set_index("batch")
    assert table.loc[["L0", "L1", "L2"], "marked"].tolist() == [1, 0, 2] == table.loc[["L0", "L1", "L2"], "matching"].tolist()
    # Of each guide's 5 cells in a lane all but the deepest are compared, and the planted ones with them.
    assert (table["compared"] + _left(table)).loc[["L0", "L1", "L2"]].tolist() == [122, 120, 123]
    assert _left(table).max() <= 1  # the shallowest of a lane
    assert (table["two_guide_rate"] == 0).all() and table["by_chance"].between(0, 0.05, inclusive="neither").all()


def test_the_columns_and_rates_are_written_to_the_file(tmp_path):
    _screen(tmp_path / "s.h5ad")
    expected = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert cx.pp.scrub_multiplets(tmp_path / "s.h5ad", **KW) is None
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    pd.testing.assert_frame_equal(adata.obs[list(expected)], expected, check_index_type=False)
    assert adata.obs["predicted_multiplet"].dtype == bool
    pd.testing.assert_frame_equal(pd.DataFrame(adata.uns["scrub_multiplets"])[list(expected.attrs["batches"])],
                                  pd.DataFrame(expected.attrs["batches"]), check_dtype=False)


def test_the_memory_limit_decides_neither_the_result_nor_how_often_the_file_is_read(tmp_path, monkeypatch):
    """The counts of more barcodes than fit go through a scratch file, by batch, though the batches take turns in the file."""
    _screen(tmp_path / "s.h5ad", depth=3_000, spread=0.05, effect=np.random.default_rng(9).choice([1.0, 3.0], (30, GENES), p=[0.7, 0.3]))
    parts_read, written = [], []
    read, scratch = multiplets._read_counts, multiplets.scratch

    @contextmanager
    def spied(name, near, *, nbytes, **kwargs):
        with scratch(name, near, nbytes=nbytes, **kwargs) as stored:
            yield stored
            written.append((stored, nbytes, stored.stat().st_size))

    monkeypatch.setattr(multiplets, "scratch", spied)
    monkeypatch.setattr(multiplets, "_read_counts", lambda matrix, rows, *a, **k: parts_read.append(rows) or read(matrix, rows, *a, **k))
    monkeypatch.setattr(multiplets, "_READ_CELLS", 50)
    monkeypatch.setattr(multiplets, "_resolve_memory_limit_bytes", lambda limit, name: {None: 1e9, 2: 1.5 * 12_000 * 155.5}[limit])
    whole = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert [rows.size for rows in parts_read] == [455] and not written
    parts_read.clear()
    parts = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", memory_limit_gb=2, inplace=False, **KW)
    assert [rows.size for rows in parts_read] == [155, 155, 145] and (np.diff(np.concatenate(parts_read)) == 1).all()
    (stored, asked, size), = written
    assert asked == size == 4 * 455 * GENES and not stored.exists()
    assert cx.estimate_disk_usage("scrub_multiplets", tmp_path / "s.h5ad", memory_limit_gb=2, **KW)["tempdir"].required_bytes == size
    assert cx.estimate_disk_usage("scrub_multiplets", tmp_path / "s.h5ad", **KW) == {}
    pd.testing.assert_frame_equal(whole, parts)
    assert whole.attrs["batches"] == parts.attrs["batches"] and whole.attrs["batches"]["guide_factor"][0] > 2
    with pytest.raises(MemoryError, match="^pp.scrub_multiplets: memory_limit_gb=0.001"):
        monkeypatch.undo()
        cx.pp.scrub_multiplets(tmp_path / "s.h5ad", memory_limit_gb=0.001, inplace=False, **KW)


@pytest.mark.parametrize("encode", [sp.csr_matrix, np.asarray], ids=["csr", "dense"])
def test_the_rows_read_at_once_fit_the_budget(tmp_path, monkeypatch, encode):
    """With half the cells left out, a part is taken from a longer stretch of the file."""
    _screen(tmp_path / "s.h5ad", encode=encode)
    kw = KW | dict(cell_mask=np.arange(455) % 2 == 0, inplace=False)
    whole = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", **kw)
    held, still, read, budget = [], [], multiplets.read_matrix_rows, 1.5e6

    def spied(matrix, rows):
        still.append(sum(block() is not None for block in blocks))
        block = read(matrix, rows)
        held.append(block.data.nbytes + block.indices.nbytes if sp.issparse(block) else block.nbytes)
        blocks.append(weakref.ref(block))
        return block

    blocks = []
    monkeypatch.setattr(multiplets, "read_matrix_rows", spied)
    monkeypatch.setattr(multiplets, "_resolve_memory_limit_bytes", lambda limit, name: budget)
    pd.testing.assert_frame_equal(whole, cx.pp.scrub_multiplets(tmp_path / "s.h5ad", **kw))
    assert len(held) > 4 and budget / 20 < max(held) < budget / 5
    assert not any(still)  # no stretch is held once its rows are taken, and the next is read


def test_the_pages_of_scattered_rows_are_counted_with_those_between(tmp_path):
    """HDF5 reads the whole chunks the rows lie in: of every tenth row the bytes of ten times as many, and of a few far apart more."""
    _screen(tmp_path / "s.h5ad")
    for step, n_read, told in [(1, 50, [50] * 9 + [5]), (10, 20, [191, 191, 51]), (400, 20, [401])]:
        got = []
        with _open_matrix(tmp_path / "s.h5ad", "X") as matrix:
            for _ in multiplets._row_parts(matrix, np.arange(0, 455, step), n_read, got.append):
                pass
        assert got == told


def test_the_counts_are_freed_before_the_marks_are_chosen(tmp_path, monkeypatch):
    """Two thirds of the memory limit were held until the columns were written."""
    _screen(tmp_path / "s.h5ad")
    held, left, read, marked = [], [], multiplets._read_counts, multiplets._marked

    def spied(*args, **kwargs):
        counts, sums = read(*args, **kwargs)
        held.append(weakref.ref(counts))
        return counts, sums

    monkeypatch.setattr(multiplets, "_read_counts", spied)
    monkeypatch.setattr(multiplets, "_marked", lambda *a: left.extend(block() is not None for block in held) or marked(*a))
    for budget in (1e9, 1.5 * 12_000 * 155.5):
        monkeypatch.setattr(multiplets, "_resolve_memory_limit_bytes", lambda limit, name, budget=budget: budget)
        cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert left == [False] * 5  # held at once, and three parts


def test_cells_alike_through_a_strong_effect_are_not_called(tmp_path):
    """Guide 0 changes a third of the genes up to eight-fold: its cells are alike, and still differ beyond sampling."""
    effect = np.ones((30, GENES))
    effect[0, ::3] = 8.0
    _screen(tmp_path / "s.h5ad", groups=(), effect=effect, per_group=12)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert not got["predicted_multiplet"].any() and not got["multiplet_group"].any()
    assert not any(got.attrs["batches"]["matching"])


@pytest.mark.parametrize("lanes, per_group", [(4, 15), (1, 60), (1, 5)])
@pytest.mark.parametrize("depth", [700, 2_000])
def test_cells_alike_through_their_guides_effect_are_not_marked(tmp_path, depth, lanes, per_group):
    """Each guide changes a third of the genes, by more or less in each lane. Of few counts, a guide's cells then match where
    pairs of two guides do not, so they are not compared; of more, they do not match."""
    rng = np.random.default_rng(9)
    _screen(tmp_path / "s.h5ad", depth=depth, per_group=per_group, lanes=lanes, groups=(),
            effect=rng.choice([1.0, 3.0], (30, GENES), p=[0.7, 0.3]), lane_effect=rng.lognormal(0, 0.4, (lanes, GENES)))
    with pytest.warns(UserWarning, match="cannot be told from different cells"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    table = pd.DataFrame(got.attrs["batches"])
    assert not got["predicted_multiplet"].any()
    share = table["compared"].sum() / (table["compared"] + _left(table)).sum()
    assert (share == 0 and table["too_many_by_chance"].sum() == 0) if depth == 700 else share > 0.8


def test_a_few_multiplets_among_many_cells_are_enough(tmp_path):
    planted, _ = _screen(tmp_path / "s.h5ad", per_group=50, lanes=1, groups=[(g, 0, (1.0, 0.8)) for g in range(3)])
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"] > 0, planted > 0)


def test_a_lane_of_controls_and_guides_of_one_cell_has_pairs_to_judge_by(tmp_path):
    planted, _ = _screen(tmp_path / "s.h5ad", n_guides=301, per_group=[300] + [1] * 300, lanes=1, groups=[(0, 0, (1.0, 0.8))] * 10)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"] > 0, planted > 0)
    assert got.attrs["batches"]["two_guide_pairs"][0] > 20_000


def test_lanes_of_a_few_cells_are_not_judged_by_the_pairs_of_others(tmp_path):
    """Two pairs of two guides do not show that different cells never match, whatever the other lanes have."""
    _screen(tmp_path / "s.h5ad", depth=2_500, spread=0.08, n_guides=2, per_group=[2, 1], lanes=100, groups=())
    with pytest.warns(UserWarning, match="100 more may be multiplets"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert not got["predicted_multiplet"].any()


def test_the_closer_a_match_the_sooner_it_is_marked():
    """Of 20,000 barcodes 200 match by chance, most just so, as pairs of two guides do, and 150 as they are of one pool."""
    rng = np.random.default_rng(2)
    just_so = 2.5 * rng.power(4, 3_000)  # the matches of two guides
    one_pool = rng.standard_normal(150)
    chance = np.full(20_000, 0.01)
    z = np.r_[one_pool, 2.5 * rng.power(4, 200), np.full(19_650, 5.0)]

    def mark(chance, z):
        return multiplets._marked(multiplets._by_chance_as_close(chance, z, just_so), chance)

    marked = mark(chance, z)
    assert marked[:150].sum() > 90 and 1 <= marked[150:].sum() <= 0.15 * marked.sum()
    assert marked[150:350].sum() < 0.1 * 200 and not marked[350:].any()
    assert not mark(chance, np.r_[z[150:], np.full(150, 5.0)]).any()  # without those of one pool
    assert mark(chance * 1e-4, z)[:150].sum() > 145  # where chance is rare any match is


def test_nothing_to_compare_marks_nothing():
    none = np.full(5, np.inf)
    assert not multiplets._marked(multiplets._by_chance_as_close(none, none, np.zeros(0)), none).any()


@pytest.mark.parametrize("seed", range(2))
def test_a_close_match_is_marked_where_one_by_chance_is_likely(tmp_path, seed):
    """With 60 cells of each guide in a lane most barcodes may match a different cell, but rarely as closely as one of their pool."""
    planted, _ = _screen(tmp_path / "s.h5ad", depth=4_000, spread=0.05, per_group=60, seed=seed,
                         groups=[(g, lane, (1.0, 0.9)) for g in range(30) for lane in range(3)])
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    marked, score = got["predicted_multiplet"].to_numpy(), got["multiplet_score"].to_numpy()
    table = pd.DataFrame(got.attrs["batches"])
    assert table["by_chance"].sum() > 0.1 * table["compared"].sum() and table["matching"].sum() > 400
    assert marked[planted > 0].sum() > 55 and marked[planted == 0].sum() <= 0.15 * marked.sum()
    # The score decides, whatever the batch.
    assert score[marked].min() > np.nanmax(score[~marked])


def test_where_different_cells_match_few_are_marked_and_the_warning_says_why(tmp_path):
    planted, _ = _screen(tmp_path / "s.h5ad", depth=2_500, spread=0.05, groups=[(g, lane, (1.0, 1.0)) for g in range(30) for lane in range(3)])
    with pytest.warns(UserWarning, match="more may be multiplets but cannot be told from different cells"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    table = pd.DataFrame(got.attrs["batches"])
    assert (table["two_guide_rate"] > 0.05).all() and _left(table).sum() > 0
    marked = got["predicted_multiplet"].to_numpy()
    assert marked[planted == 0].sum() <= 0.1 * marked.sum()


@pytest.mark.parametrize("spread, groups", [(0.05, ()), (0.1, [(g, lane, (1.0, 0.9)) for g in range(0, 30, 2) for lane in range(4)])])
def test_cells_as_alike_as_their_guides_cells_of_another_lane_are_not_marked(tmp_path, spread, groups):
    """Each guide changes a third of the genes and its cells vary little: they match, and those of two guides never do, which its
    cells in the other lanes show, though the lanes differ too. Where cells vary more, the same leaves the multiplets."""
    rng = np.random.default_rng(9)
    planted, _ = _screen(tmp_path / "s.h5ad", depth=3_000, spread=spread, per_group=15, lanes=4, groups=groups,
                         effect=rng.choice([1.0, 3.0], (30, GENES), p=[0.7, 0.3]), lane_effect=rng.lognormal(0, 0.3, (4, GENES)))
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    table, marked = pd.DataFrame(got.attrs["batches"]), got["predicted_multiplet"].to_numpy()
    assert (table["two_guide_rate"] == 0).all() and marked[planted == 0].sum() <= 2
    if groups:
        assert marked.sum() >= 58 and table["guide_factor"][0] < 10
    else:
        assert table["matching"].sum() > 100 and table["guide_factor"][0] > 50


@pytest.mark.parametrize("shallow_first", [True, False])
def test_the_order_of_the_lanes_does_not_decide_what_is_marked(tmp_path, shallow_first):
    """A deeper lane's cells have few deeper ones in a shallower one before it, which would not show how alike a guide's cells are."""
    effect = np.random.default_rng(9).choice([1.0, 1.5], (30, GENES), p=[0.7, 0.3])
    _screen(tmp_path / "s.h5ad", depth=(2_600, 8_000, 8_000, 8_000), lanes=4, spread=0.05, per_group=60, groups=(), effect=effect)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    order = np.argsort(adata.obs["lane"].to_numpy(), kind="stable")
    adata[order if shallow_first else order[::-1]].copy().write(tmp_path / "sorted.h5ad")
    with pytest.warns(UserWarning, match="cannot be told from different cells"):
        got = cx.pp.scrub_multiplets(tmp_path / "sorted.h5ad", inplace=False, **KW)
    assert got.attrs["batches"]["guide_factor"][0] > 20 and not got["predicted_multiplet"].any()


def test_lanes_are_compared_with_those_that_share_their_guides(tmp_path):
    """Two libraries take turns in the file, with the controls in both: a lane's neighbours do not show how alike a guide's cells
    are, nor does one with a single cell of each guide, L1."""
    effect = np.random.default_rng(9).choice([1.0, 1.5], (30, GENES), p=[0.7, 0.3])
    _screen(tmp_path / "s.h5ad", depth=2_500, lanes=5, spread=0.05, per_group=60, groups=(), effect=effect)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata = adata[np.argsort(adata.obs["lane"].to_numpy(), kind="stable")]
    guide, lane = (adata.obs[c].str[1:].astype(int).to_numpy() for c in ("guide", "lane"))
    first = ~adata.obs.duplicated(["guide", "lane"]).to_numpy()
    library = np.array([0, -1, 1, 0, 1])[lane]
    adata[(guide % 2 == library) | (guide < 2) & (lane != 1) | (lane == 1) & first].copy().write(tmp_path / "two.h5ad")
    with pytest.warns(UserWarning, match="cannot be told from different cells"):
        got = cx.pp.scrub_multiplets(tmp_path / "two.h5ad", inplace=False, **KW)
    assert got.attrs["batches"]["batch"] == ["L0", "L3", "L2", "L4"]
    assert got.attrs["batches"]["guide_factor"][0] > 100 and not got["predicted_multiplet"].any()


@pytest.mark.parametrize("guides, order", [([[0, 1], [0, 1], [0, 1]], [0, 1, 2]), ([[0, 1], [2, 3], [0, 1], [2, 3]], [0, 2, 1, 3]),
                                           ([[0, 1, 2], [0, 4, 5], [0, 1, 2], [0, 4, 5]], [0, 2, 1, 3]), ([[0], [1], [2]], [0, 1, 2]),
                                           ([[3]], [0])])
def test_the_order_of_the_batches_is_that_of_the_file_where_they_share_their_guides(guides, order):
    batch = np.repeat(np.arange(len(guides)), [2 * len(own) for own in guides])
    assert multiplets._by_shared_guides(batch, np.concatenate([own * 2 for own in guides]), len(guides)).tolist() == order


def test_few_are_marked_where_most_cells_match_one_of_their_guide(tmp_path):
    """Then more matches by chance do not show as more barcodes that match, and nearly none can be told from different cells."""
    effect = np.random.default_rng(9).choice([1.0, 1.5], (30, GENES), p=[0.7, 0.3])
    _screen(tmp_path / "s.h5ad", depth=3_000, spread=0.05, per_group=60, groups=(), effect=effect)
    with pytest.warns(UserWarning, match="more than one could match by chance"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    table = pd.DataFrame(got.attrs["batches"])
    assert table["guide_factor"][0] > 100 and not got["predicted_multiplet"].any()
    # Nor are their scores those of multiplets: one in a hundred is above 2, as if each were a different cell.
    assert (got["multiplet_score"] > 2).sum() < 0.015 * table["compared"].sum()
    # None is compared that would match over one by chance, as often as cells of one guide do.
    assert (table["by_chance"] < (1 - np.exp(-1)) * table["compared"]).all() and table["too_many_by_chance"].sum() > 1_000


@pytest.mark.parametrize("seed", range(3))
def test_cells_as_alike_as_their_guides_are_not_marked_in_a_small_screen(tmp_path, seed):
    """Of two lanes, where no pair of two guides matches: the 30 to 40 matches between the lanes are then over a hundred times
    those expected, and explain as many within them."""
    effect = np.random.default_rng(seed + 9).choice([1.0, 3.0], (30, GENES), p=[0.7, 0.3])
    _screen(tmp_path / "s.h5ad", depth=3_000, spread=0.05, per_group=10, lanes=2, groups=(), effect=effect, seed=seed)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    table = pd.DataFrame(got.attrs["batches"])
    assert table["matching"].sum() > 30 and not got["predicted_multiplet"].any()
    assert 0.5 < table["by_chance"].sum() / table["matching"].sum() < 3


@pytest.mark.parametrize("chance, factor", [(0.001, 30), (0.1, 30), (0.5, 3), (0.5, 1)])
def test_the_guide_factor_is_measured_where_most_barcodes_match(chance, factor):
    """Also among some for which a match by chance is likely, and that match as it may be for another reason."""
    rng = np.random.default_rng(3)
    chance = np.r_[chance * rng.uniform(0.5, 1.5, 20_000), np.ones(5_000)]
    matches = rng.random(chance.size) < np.r_[-np.expm1(-factor * chance[:20_000]), np.zeros(5_000)]
    assert multiplets._guide_factor(chance, np.where(matches, 2.0, 9.0))[0] == pytest.approx(factor, rel=0.1)


@pytest.mark.parametrize("split, lanes, cells", [(True, 1, {}), (False, 2, dict(depth=3_000, spread=0.05, per_group=10))])
def test_a_lane_split_in_two_is_warned_about(tmp_path, recwarn, split, lanes, cells):
    """Barcodes of a droplet are then in two batches, where they count as matches by chance. Cells so alike that many match between
    two whole lanes, no more often than those of two guides, are no sign of it."""
    _screen(tmp_path / "s.h5ad", lanes=lanes, **cells, groups=[(g, lane, (1.0, 0.9)) for g in range(30) for lane in range(lanes)])
    obs = cx.load_obs(tmp_path / "s.h5ad")
    half = obs["lane"].astype(str) + np.random.default_rng(0).choice(["a", "b"] if split else [""], len(obs))
    cx.write_obs_columns(tmp_path / "s.h5ad", {"half": half})
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW | {"batch_key": "half"})
    assert any("check that each 'half' is a whole capture lane" in str(w.message) for w in recwarn) == split
    assert (got.attrs["batches"]["guide_factor"][0] > 10) == split and (got["predicted_multiplet"].sum() < 20) == split


def test_two_lanes_that_share_droplets_are_named_among_many(tmp_path):
    """Six droplets in both of two lanes of eight: taken together the lanes match 4 times as often, and none is marked."""
    planted, _ = _screen(tmp_path / "s.h5ad", n_guides=6, lanes=8, per_group=10, groups=[(g, 0, (1.0, 0.8)) for g in range(6)])
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    lane = adata.obs["lane"].astype(str).to_numpy(dtype=object)
    for k in range(1, 7):
        lane[np.flatnonzero(planted == k)[1]] = "L1"
    adata.obs["lane"] = lane.astype(str)
    adata[np.argsort(lane, kind="stable")].copy().write(tmp_path / "sorted.h5ad")
    with pytest.warns(UserWarning, match=r"match between batches 'L0' and 'L1' \d+ times as often as cells of two guides, and more closely"):
        got = cx.pp.scrub_multiplets(tmp_path / "sorted.h5ad", inplace=False, **KW)
    assert got.attrs["batches"]["guide_factor"][0] < 10 and not got["predicted_multiplet"].any()


def test_cells_compared_between_lanes_come_with_their_guides(tmp_path, monkeypatch):
    """Lane L1 has three of the thirty guides, and only cells of these have any to compare with in the other lane."""
    _screen(tmp_path / "s.h5ad", lanes=2, groups=())
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    shared = adata.obs["guide"].astype(str).isin(sorted(adata.obs["guide"].astype(str).unique())[-3:]).to_numpy()
    adata = adata[shared | (adata.obs["lane"] == "L0").to_numpy()].copy()
    adata.write(tmp_path / "few.h5ad")
    calls, across = [], multiplets._matches_across
    monkeypatch.setattr(multiplets, "_matches_across", lambda *a: calls.append(across(*a)) or calls[-1])
    cx.pp.scrub_multiplets(tmp_path / "few.h5ad", inplace=False, **KW)
    one, other = (np.unique(guide) for _, _, guide in calls)
    assert one.size == 3 and one.tolist() == other.tolist()


@pytest.mark.parametrize("n, z, n_guides, seen", [
    (19, 0.5, 19, True), (19, 1.7, 5, True), (14, 0.5, 14, False), (19, 1.8, 19, False), (19, 0.5, 4, False), (19, 0.5, 1, False),
])
def test_batches_seem_to_share_droplets_by_close_matches_of_several_guides(n, z, n_guides, seen):
    """In a real screen 19 of 4,117 cells matched between two lanes, 11 times as many as of two guides, mostly just close enough, as by
    chance. And a cell like another by chance matches all barcodes of its droplet, which are of one guide."""
    chance, z = np.full(4_117, 1.5 / 4_117), np.r_[np.full(n, z), np.full(4_117 - n, 9.0)]
    times = multiplets._times_as_if_shared(chance, z, np.arange(4_117) % n_guides)
    assert times == pytest.approx(19 / 1.5, rel=0.01) if seen else times == 0


def test_batches_with_nothing_to_compare_do_not_seem_to_share_droplets(recwarn):
    assert multiplets._times_as_if_shared(*[np.zeros(0)] * 3) == 0 and not recwarn


@pytest.mark.parametrize("flagged, said", [
    ([0, 20, 0], "between batches 'L1' and 'L2' 20 times as often as cells of two guides, and"),
    ([30, 20, 40], r"between batches 'L2' and 'L3' 40 times as often as cells of two guides \(the most of 3 such pairs\), and"),
    ([0, 0, 0], "between batches 50 times as often as cells of two guides, and"),
])
def test_the_warning_names_the_pair_that_matches_most_often(tmp_path, monkeypatch, flagged, said):
    """And none where only all pairs together show it, though they may do so more than any."""
    _screen(tmp_path / "s.h5ad", lanes=4)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata[np.argsort(adata.obs["lane"].to_numpy(), kind="stable")].copy().write(tmp_path / "sorted.h5ad")
    found = iter([*flagged, 50])
    monkeypatch.setattr(multiplets, "_times_as_if_shared", lambda *a: next(found))
    with pytest.warns(UserWarning, match=said):
        cx.pp.scrub_multiplets(tmp_path / "sorted.h5ad", inplace=False, **KW)


def test_one_match_between_lanes_is_no_sign_of_a_shared_droplet(tmp_path, recwarn):
    """Where hardly any is expected by chance, one alone is many times more."""
    planted, _ = _screen(tmp_path / "s.h5ad", lanes=2, groups=[(0, 0, (1.0, 0.9))])
    obs = cx.load_obs(tmp_path / "s.h5ad")
    obs["lane"] = np.where(planted == 0, obs["lane"].astype(str), np.where(np.cumsum(planted) == 1, "L0", "L1"))
    cx.write_obs(tmp_path / "s.h5ad", obs)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert got.attrs["batches"]["guide_factor"][0] > 10 and not any("whole capture lane" in str(w.message) for w in recwarn)


def test_the_status_says_why_a_barcode_has_no_score(tmp_path):
    """Those of a shallow lane are not compared, nor are a guide's many alike cells, for two reasons."""
    _screen(tmp_path / "s.h5ad", depth=(12_000, 1_000, 3_000), groups=(), per_group=[300] + [5] * 29, spread=0.05)
    with pytest.warns(UserWarning, match="more may be multiplets but cannot be told"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    obs, status = cx.load_obs(tmp_path / "s.h5ad"), got["multiplet_status"]
    n = pd.crosstab(obs["lane"], status)
    assert n["deepest"].tolist() == [30, 30, 30] and status.notna().all()  # one of each guide and lane
    assert n.loc["L1", "too_shallow"] > 400 and n.loc["L0", "compared"] > 400 and n.loc[["L0", "L2"], "too_shallow"].max() <= 1
    assert (status[(obs["lane"] == "L2") & (obs["guide"] == "g0")] == "too_many_by_chance").sum() > 200
    table, columns = pd.DataFrame(got.attrs["batches"]).set_index("batch"), ["compared", "too_shallow", "too_many_by_chance"]
    np.testing.assert_array_equal(table.loc[n.index, columns], n[columns])


def test_the_guide_factor_of_none_and_of_all():
    chance = np.full(100, 0.01)
    factor, near = multiplets._guide_factor(chance, np.full(100, 9.0))
    assert factor == 1 and not near.any()
    factor, near = multiplets._guide_factor(chance, np.ones(100))
    assert 400 < factor < 700 and near.all()  # finite


def test_the_guide_factor_comes_with_the_matches_it_is_measured_by():
    """One match that is hardly expected, and 13 of 50 barcodes as likely to match: the factor is that of the one."""
    chance = np.r_[np.full(100, 1e-4), np.full(50, 0.3)]
    z = np.r_[0.5, np.full(99, 9.0), np.full(13, 2.0), np.full(37, 9.0)]
    factor, near = multiplets._guide_factor(chance, z)
    assert factor > 90 and np.flatnonzero(near).tolist() == [0]


@pytest.mark.parametrize("n_shared, n_cells", [(0, 0), (1, 2), (2, 20)])
def test_guides_of_one_lane_each_are_warned_about(tmp_path, n_shared, n_cells):
    """Nothing shows how much more often cells of one guide match by chance, nor do a few cells in a second lane, or two guides of
    thirty."""
    planted, _ = _screen(tmp_path / "s.h5ad", lanes=2, per_group=20, groups=[(g, g % 2, (1.0, 0.8)) for g in range(12)])
    obs = cx.load_obs(tmp_path / "s.h5ad")
    guide, lane = (obs[c].str[1:].astype(int).to_numpy() for c in ("guide", "lane"))
    nth = obs.groupby(["guide", "lane"], observed=True).cumcount().to_numpy()
    keep = (guide % 2 == lane) | (guide < n_shared) & (nth < n_cells)
    with pytest.warns(UserWarning, match="too few guides have cells in two batches"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", cell_mask=keep, inplace=False, **KW)
    assert 11 <= got["predicted_multiplet"].sum() <= 12 and np.isnan(got.attrs["batches"]["guide_factor"]).all()


@pytest.mark.parametrize("n_shallow", [4, 1])
def test_a_guide_of_shallow_cells_is_judged_at_its_own_depth(tmp_path, n_shallow):
    """Cells that lost RNA to their perturbation match each other by chance, which pairs of the batch's deep cells do not show,
    nor, where they are the only such guide, pairs of a shallow cell with a deep one."""
    planted, _ = _screen(tmp_path / "s.h5ad", n_guides=60, per_group=8, groups=[(g, 0, (1.0, 0.8)) for g in range(20, 50)], lanes=3,
                         depth=60_000, spread=0.05, cell_depth=lambda guide: 0.04 if guide < n_shallow else 1.0)
    guide = cx.load_obs(tmp_path / "s.h5ad")["guide"].to_numpy()
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    shallow = np.isin(guide, [f"g{i}" for i in range(n_shallow)])
    marked = got["predicted_multiplet"].to_numpy()
    if n_shallow == 1:
        assert sum(got.attrs["batches"]["too_many_by_chance"]) > 0.7 * 21
    assert marked[planted > 0].sum() >= 27 and not marked[(planted == 0) & ~shallow].any()
    assert marked[shallow].sum() <= (0 if n_shallow == 1 else 3)  # a tenth, where there are pairs to judge them by


def test_multiplets_are_found_among_many_cells_of_a_guide(tmp_path):
    """Each barcode is compared with up to 200; where different cells never match, that takes nothing from a match."""
    planted, _ = _screen(tmp_path / "s.h5ad", n_guides=10, per_group=200, lanes=1, groups=[(g, 0, (1.0, 0.8)) for g in range(10)] * 2)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"] > 0, planted > 0)


def test_captured_guides_are_not_compared(tmp_path):
    """Their counts would set every pair of two guides apart, and no match would look like chance."""
    _screen(tmp_path / "s.h5ad", depth=2_500, spread=0.05, groups=())
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    capture = pd.get_dummies(adata.obs["guide"]).to_numpy(dtype=np.float32) * 400
    var = pd.DataFrame({"feature_types": ["Gene Expression"] * GENES + ["CRISPR Guide Capture"] * capture.shape[1]},
                       index=[*adata.var_names, *(f"sg{i}" for i in range(capture.shape[1]))])
    ad.AnnData(sp.hstack([adata.X, capture], format="csr"), obs=adata.obs, var=var).write(tmp_path / "both.h5ad")
    genes, both = (cx.pp.scrub_multiplets(tmp_path / f, inplace=False, **KW) for f in ("s.h5ad", "both.h5ad"))
    assert min(genes.attrs["batches"]["two_guide_rate"]) > 0
    pd.testing.assert_frame_equal(genes, both)


def test_a_shallow_lane_does_not_decide_for_the_others(tmp_path):
    """Its different cells match each other, and none is marked; the other lanes' barcodes are all the same."""
    planted, _ = _screen(tmp_path / "s.h5ad", depth=(60_000, 2_400, 60_000), spread=0.05,
                         groups=[(g, lane, (1.0, 0.8)) for g in range(8) for lane in (0, 2)])
    lane = cx.load_obs(tmp_path / "s.h5ad")["lane"].to_numpy()
    with pytest.warns(UserWarning, match="more may be multiplets but cannot be told"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"][lane != "L1"] > 0, planted[lane != "L1"] > 0)
    assert got["predicted_multiplet"][lane == "L1"].sum() <= 2


def test_many_cells_of_one_guide_are_not_chained_together(tmp_path):
    """Of 400 controls under one label many match another by chance. Most are not judged by that, none pull others into a large
    group, and the planted barcodes are marked, with about a tenth of the marked ones wrong."""
    n_marked = n_wrong = 0
    for seed in range(5):
        planted, _ = _screen(tmp_path / "s.h5ad", depth=2_400, spread=0.1, n_guides=40, per_group=[400] + [4] * 39, lanes=1, seed=seed,
                             groups=[(g, 0, (1.3, 1.3)) for g in range(1, 40)])
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
        assert got.attrs["batches"]["by_chance"][0] > 1
        marked = got["predicted_multiplet"].to_numpy()
        assert got["multiplet_group"].value_counts().drop(0).max() <= 5 and marked[planted > 0].sum() >= 35
        n_marked, n_wrong = n_marked + marked.sum(), n_wrong + marked[planted == 0].sum()
    assert n_wrong <= 0.2 * n_marked


def test_controls_under_one_label_do_not_hide_the_multiplets_of_the_others(tmp_path):
    """The pairs of two guides are drawn whatever the sizes, where most cells are of one guide."""
    planted, _ = _screen(tmp_path / "s.h5ad", n_guides=11, per_group=[600] + [3] * 10, lanes=1, groups=[(g, 0, (1.0, 0.7)) for g in (3, 7)])
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"] > 0, planted > 0)
    assert got.attrs["batches"]["two_guide_pairs"][0] > 10_000


def test_only_cells_of_a_guide_and_of_the_mask_are_tested(tmp_path):
    """Barcodes of one pool without a guide, in two lanes or outside the mask are in no group. A match between lanes is one by
    chance, as may then be one within them, of the 28 there."""
    planted, _ = _screen(tmp_path / "s.h5ad", groups=[(0, 0, (1.0, 0.6)), (1, 1, (1.0, 0.6))] + [(g, 2, (1.0, 0.6)) for g in range(2, 30)])
    obs = cx.load_obs(tmp_path / "s.h5ad")
    obs.loc[planted == 1, "guide"] = np.nan
    obs.loc[obs.index[np.flatnonzero(planted == 2)[0]], "lane"] = "L0"
    cx.write_obs(tmp_path / "s.h5ad", obs)
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    np.testing.assert_array_equal(got["multiplet_group"] > 0, planted > 2)
    np.testing.assert_array_equal(got["multiplet_status"].isna(), planted == 1)
    masked = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", cell_mask=planted < 3, inplace=False, **KW)
    assert not masked["multiplet_group"].any()
    np.testing.assert_array_equal(masked["multiplet_status"].isna(), (planted == 1) | (planted > 2))


def test_nothing_is_marked_without_two_guides_to_compare(tmp_path):
    _screen(tmp_path / "s.h5ad", n_guides=1, groups=[(0, 0, (1.0, 0.6))])
    with pytest.warns(UserWarning, match="14 more may be multiplets but .* too few pairs of two guides of the batch"):
        got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", inplace=False, **KW)
    assert not got["predicted_multiplet"].any() and got.attrs["batches"]["two_guide_pairs"] == [0, 0, 0]


def test_a_file_without_two_cells_of_a_guide_and_batch(tmp_path):
    _screen(tmp_path / "s.h5ad", per_group=1, groups=())
    got = cx.pp.scrub_multiplets(tmp_path / "s.h5ad", **KW)
    assert got is None and not cx.load_obs(tmp_path / "s.h5ad")["predicted_multiplet"].any()


def test_input_that_cannot_be_tested_is_refused(tmp_path):
    _screen(tmp_path / "s.h5ad", per_group=2)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata.var["feature_types"] = "Gene"
    adata.write(tmp_path / "types.h5ad")
    with pytest.raises(ValueError, match=r"holds \['Gene'\] and not 'Gene Expression'"):
        cx.pp.scrub_multiplets(tmp_path / "types.h5ad", **KW)
    with pytest.raises(ValueError, match="boolean array of length"):
        cx.pp.scrub_multiplets(tmp_path / "s.h5ad", cell_mask=np.ones(3, bool), **KW)
    obs = cx.load_obs(tmp_path / "s.h5ad")
    cx.write_obs(tmp_path / "s.h5ad", obs.assign(lane=obs["lane"].where(np.arange(len(obs)) > 0)))
    with pytest.raises(ValueError, match="'lane'.* has missing values"):
        cx.pp.scrub_multiplets(tmp_path / "s.h5ad", **KW)
    adata = ad.read_h5ad(tmp_path / "s.h5ad")
    adata.obs["lane"] = "L0"
    adata.X = np.log1p(adata.X)
    adata.write(tmp_path / "log.h5ad")
    with pytest.raises(ValueError, match="needs raw counts"):
        cx.pp.scrub_multiplets(tmp_path / "log.h5ad", **KW)
