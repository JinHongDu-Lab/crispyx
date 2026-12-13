"""pp.assign_guides: the dominant guide per cell, or NA."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx

GUIDES = ["sgA", "sgB", "sgC"]
#            A   B   C
UMIS = np.array([
    [10, 0, 0],   # clear
    [10, 5, 0],   # exactly 2x: assigned
    [10, 6, 0],   # under 2x: ambiguous
    [2, 0, 0],    # below min_umi
    [0, 0, 0],    # no guide
    [4, 4, 0],    # tie
    [0, 0, 3],    # exactly min_umi
], dtype=np.float32)
EXPECTED = ["sgA", "sgA", pd.NA, pd.NA, pd.NA, pd.NA, "sgC"]


def _check(series):
    assert list(series.index) == list(range(len(UMIS))) or len(series) == len(UMIS)
    got = [v if v is pd.NA else str(v) for v in series.to_numpy()]
    assert got == EXPECTED


def test_dense_and_sparse_arrays_agree():
    _check(cx.pp.assign_guides(UMIS, GUIDES, verbose=False))
    _check(cx.pp.assign_guides(sp.csr_matrix(UMIS), GUIDES, verbose=False))


def test_anndata_in_memory_and_on_disk(tmp_path):
    a = ad.AnnData(sp.csr_matrix(UMIS), obs=pd.DataFrame(index=[f"c{i}" for i in range(len(UMIS))]),
                   var=pd.DataFrame(index=GUIDES))
    got = cx.pp.assign_guides(a, verbose=False)
    assert list(got.index) == list(a.obs_names)
    _check(got)
    a.write(tmp_path / "guides.h5ad")
    streamed = cx.pp.assign_guides(tmp_path / "guides.h5ad", chunk_size=2, verbose=False)
    assert list(streamed.index) == list(a.obs_names)
    _check(streamed)


def test_thresholds_and_single_guide_library():
    one = cx.pp.assign_guides(UMIS[:, :1], ["sgA"], min_umi=3, verbose=False)
    assert one.tolist()[:4] == ["sgA", "sgA", "sgA", pd.NA]
    relaxed = cx.pp.assign_guides(UMIS, GUIDES, min_umi=1, min_ratio=1.0, verbose=False)
    assert relaxed.iloc[2] == "sgA" and relaxed.iloc[3] == "sgA"
    assert relaxed.iloc[5] is pd.NA  # a tie never dominates


def test_arguments_are_validated():
    with pytest.raises(ValueError, match="guide_names is required"):
        cx.pp.assign_guides(UMIS, verbose=False)
    with pytest.raises(ValueError, match="guide names for"):
        cx.pp.assign_guides(UMIS, ["a", "b"], verbose=False)
    with pytest.raises(ValueError, match="min_umi"):
        cx.pp.assign_guides(UMIS, GUIDES, min_umi=0, verbose=False)
    with pytest.raises(ValueError, match="min_ratio"):
        cx.pp.assign_guides(UMIS, GUIDES, min_ratio=0.5, verbose=False)


def test_summary_is_printed(capsys):
    cx.pp.assign_guides(UMIS, GUIDES)
    out = capsys.readouterr().out
    assert "3/7 cells assigned" in out and "4 unassigned" in out


def test_names_and_columns_are_checked_before_any_cell_is_read(tmp_path, monkeypatch):
    import crispyx.preprocessing.qc

    path = tmp_path / "guides.h5ad"
    ad.AnnData(sp.csr_matrix(UMIS), var=pd.DataFrame(index=GUIDES)).write(path)

    def no_cells(*args, **kwargs):
        raise AssertionError("a block of cells was read before the names were checked")

    monkeypatch.setattr(crispyx.preprocessing.qc, "_dominant_guide_csr", no_cells)
    with pytest.raises(ValueError, match="2 guide names for 3 columns"):
        cx.pp.assign_guides(path, ["a", "b"], verbose=False)
    with pytest.raises(ValueError, match="no guide columns"):
        cx.pp.assign_guides(UMIS[:, :0], [], verbose=False)


# --- the sparse rule against the dense one --------------------------------------


def _dense_rule(counts, *, min_umi, min_ratio):
    """The rule on a dense block, as crispyx computed it before 0.2.16."""
    counts = np.asarray(counts)
    if counts.shape[1] == 1:
        top, second, idx = counts[:, 0], np.zeros(len(counts), counts.dtype), np.zeros(len(counts), np.int64)
    else:
        part = np.partition(counts, counts.shape[1] - 2, axis=1)
        top, second, idx = part[:, -1], part[:, -2], counts.argmax(axis=1)
    ok = (top >= min_umi) & (top >= min_ratio * second) & (top > second)
    return np.where(ok, idx, -1)


def _random_umis(rng, n, g, density, dtype):
    x = sp.random(n, g, density=density, format="csr", random_state=rng,
                  data_rvs=lambda k: rng.integers(1, 8, k)).astype(dtype)
    return x


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("g", [1, 2, 7, 60])
def test_sparse_rule_matches_the_dense_rule(dtype, g):
    from crispyx.preprocessing.qc import _guide_calls

    rng = np.random.default_rng(g)
    for density in (0.0, 0.05, 0.3, 1.0):  # rows with no, one and many non-zeros; ties at top and second
        x = _random_umis(rng, 300, g, density, dtype)
        for min_umi, min_ratio in ((1, 1.0), (3, 2.0), (2, 1.5)):
            want = _dense_rule(x.toarray(), min_umi=min_umi, min_ratio=min_ratio)
            assert np.array_equal(_guide_calls(x, min_umi=min_umi, min_ratio=min_ratio), want)
            assert np.array_equal(_guide_calls(x.toarray(), min_umi=min_umi, min_ratio=min_ratio), want)


def test_sparse_rule_sums_duplicates_and_ignores_stored_zeros():
    from crispyx.preprocessing.qc import _guide_calls

    # row 0: sgA stored twice (3 + 3 = 6) against sgB 4; row 1: an explicit 0 and sgC 5
    x = sp.csr_matrix((np.array([3, 4, 3, 0, 5], np.float32), np.array([0, 1, 0, 0, 2]), np.array([0, 3, 5])),
                      shape=(2, 3))
    assert not x.has_canonical_format
    data_before = x.data.copy()
    assert _guide_calls(x, min_umi=3, min_ratio=1.5).tolist() == [0, 2]
    assert np.array_equal(x.data, data_before)  # the caller's matrix is untouched


# --- guides among other features (feature_type) ---------------------------------

GENES = ["G1", "G2", "G3", "G4"]


def _combined():
    """GENES then GUIDES interleaved with a gene, as a combined var."""
    rng = np.random.default_rng(0)
    genes = rng.poisson(2, (len(UMIS), len(GENES))).astype(np.float32)
    # columns: G1 sgA G2 G3 sgB G4 sgC
    order = ["G1", "sgA", "G2", "G3", "sgB", "G4", "sgC"]
    values = {**{g: genes[:, i] for i, g in enumerate(GENES)}, **{s: UMIS[:, i] for i, s in enumerate(GUIDES)}}
    x = np.column_stack([values[c] for c in order])
    var = pd.DataFrame({"feature_types": ["CRISPR Guide Capture" if c.startswith("sg") else "Gene Expression"
                                          for c in order]}, index=order)
    return ad.AnnData(x, obs=pd.DataFrame(index=[f"c{i}" for i in range(len(UMIS))]), var=var)


@pytest.mark.parametrize("storage", ["csr", "csc", "dense"])
@pytest.mark.parametrize("chunk_size", [1, 3, 100])
def test_feature_type_on_a_combined_file(tmp_path, storage, chunk_size):
    a = _combined()
    if storage != "dense":
        a.X = sp.csr_matrix(a.X) if storage == "csr" else sp.csc_matrix(a.X)
    path = tmp_path / f"combined_{storage}.h5ad"
    a.write(path)
    got = cx.pp.assign_guides(path, feature_type="CRISPR Guide Capture", chunk_size=chunk_size, verbose=False)
    assert list(got.index) == list(a.obs_names)
    _check(got)
    _check(cx.pp.assign_guides(a, feature_type="CRISPR Guide Capture", chunk_size=chunk_size, verbose=False))
    renamed = cx.pp.assign_guides(path, ["x", "y", "z"], feature_type="CRISPR Guide Capture", verbose=False)
    assert renamed.iloc[0] == "x" and renamed.iloc[-1] == "z"


def test_feature_type_errors(tmp_path):
    a = _combined()
    with pytest.raises(ValueError, match="present: 'Gene Expression', 'CRISPR Guide Capture'"):
        cx.pp.assign_guides(a, feature_type="Antibody Capture", verbose=False)
    with pytest.raises(ValueError, match="2 guide names for 3 columns"):
        cx.pp.assign_guides(a, ["a", "b"], feature_type="CRISPR Guide Capture", verbose=False)
    with pytest.raises(ValueError, match="a bare array has no var"):
        cx.pp.assign_guides(UMIS, GUIDES, feature_type="CRISPR Guide Capture", verbose=False)
    path = tmp_path / "no_types.h5ad"
    ad.AnnData(sp.csr_matrix(UMIS), var=pd.DataFrame(index=GUIDES)).write(path)
    with pytest.raises(ValueError, match="cx.write_var"):
        cx.pp.assign_guides(path, feature_type="CRISPR Guide Capture", verbose=False)


def test_columns_of_a_csc_file_come_in_the_order_asked(tmp_path):
    from crispyx.io.stream import _selected_columns
    from crispyx.io.backed import read_backed

    x = sp.random(40, 12, density=0.3, format="csc", random_state=0, dtype=np.float32)
    path = tmp_path / "c.h5ad"
    ad.AnnData(x).write(path)
    backed = read_backed(path)
    try:
        for columns in (np.arange(12), np.array([7, 2, 9, 2])):
            got = _selected_columns(backed.X, columns)
            assert got.format == "csr" and np.array_equal(got.toarray(), x.toarray()[:, columns])
    finally:
        backed.file.close()


def test_dense_float16_counts():
    """scipy.sparse has no float16: dense float16 counts are read as float32."""
    counts = np.array([[5, 0, 1], [0, 0, 0], [3, 3, 0]])
    names = ["a", "b", "c"]
    pd.testing.assert_series_equal(
        cx.pp.assign_guides(counts.astype(np.float16), names, verbose=False),
        cx.pp.assign_guides(counts.astype(np.float32), names, verbose=False),
    )
