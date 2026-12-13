"""cx.read_10x_h5: 10x Genomics HDF5 matrices streamed into h5ad, read as
Scanpy reads them in memory."""

from __future__ import annotations

import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

import crispyx as cx
import crispyx.io.convert as cxm_io_convert
import crispyx.io.readers as cxm_io_readers
import crispyx.io.subset as cxm_io_subset

# Gene symbols repeated on purpose, compared with make_unique=False.
pytestmark = pytest.mark.filterwarnings("ignore:Variable names are not unique")

N_GENES, N_GUIDES, N_CELLS = 30, 5, 23


def _counts(seed=0, n_features=N_GENES + N_GUIDES, n_cells=N_CELLS):
    """Features x cells counts with an all-zero feature and all-zero last cells."""
    counts = np.random.default_rng(seed).poisson(0.8, (n_features, n_cells))
    counts[4], counts[:, -2:] = 0, 0
    return sp.csc_matrix(counts.astype(np.int32))


def _strings(values):
    return np.array([str(v).encode() for v in values])


def _features():
    """Genes 3 and 7 share a symbol; the last N_GUIDES rows are guide capture
    with Cell Ranger's guide columns; the genes are split over two genomes."""
    n = N_GENES + N_GUIDES
    guide = np.arange(n) >= N_GENES
    return {
        "id": [f"ENSG{g:04d}" if not guide[g] else f"sg{g}" for g in range(n)],
        "name": ["DUP" if g in (3, 7) else (f"G{g}" if not guide[g] else f"sg{g}") for g in range(n)],
        "feature_type": np.where(guide, "CRISPR Guide Capture", "Gene Expression"),
        "genome": np.where(np.arange(n) < 20, "GRCh38", "mm10"),
        "target_gene_name": [f"G{g % 10}" if guide[g] else "" for g in range(n)],
    }


def _write_v3(path, matrix, *, features=None, probes=False, filtered=False):
    """A Cell Ranger 3+ file (``matrix`` features x barcodes, stored CSC)."""
    features = features or _features()
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["barcodes"] = _strings(f"BC{c:03d}-1" for c in range(matrix.shape[1]))
        m.create_dataset("data", data=matrix.data, compression="gzip")
        m.create_dataset("indices", data=matrix.indices.astype(np.int64), compression="gzip")
        m["indptr"] = matrix.indptr.astype(np.int64)
        m["shape"] = np.array(matrix.shape, dtype=np.int32)
        ft = m.create_group("features")
        for key, values in features.items():
            ft[key] = _strings(values)
        tags = [k for k in features if k not in ("id", "name", "feature_type")]
        if probes:  # a probe-barcode matrix: ids are probes, gene_id the genes
            ft["gene_id"] = _strings(f"ENSG{g // 2:04d}" for g in range(matrix.shape[0]))
            tags.append("gene_id")
        ft["_all_tag_keys"] = _strings(tags)
        if filtered:
            m["filtered_barcodes"] = np.arange(matrix.shape[1]) % 3 != 0
    return path


def _write_v2(path, matrices):
    """A Cell Ranger 2 file with one group per genome."""
    with h5py.File(path, "w") as f:
        for genome, matrix in matrices.items():
            g = f.create_group(genome)
            g["barcodes"] = _strings(f"BC{c:03d}-1" for c in range(matrix.shape[1]))
            g["data"], g["indices"], g["indptr"] = matrix.data, matrix.indices.astype(np.int64), matrix.indptr.astype(np.int64)
            g["shape"] = np.array(matrix.shape, dtype=np.int32)
            g["genes"] = _strings(f"ENSG{i:04d}" for i in range(matrix.shape[0]))
            g["gene_names"] = _strings("DUP" if i in (3, 7) else f"G{i}" for i in range(matrix.shape[0]))
    return path


def _read(path, out, **kwargs):
    a = ad.read_h5ad(cx.read_10x_h5(path, output_path=out, verbose=False, **kwargs).path)
    assert a.X.format == "csr" and a.X.has_canonical_format and a.X.dtype == np.float32
    return a


def _same_as_scanpy(ours, theirs):
    assert np.array_equal(ours.X.toarray(), theirs.X.toarray())
    assert list(ours.obs_names) == list(theirs.obs_names)
    assert list(ours.var_names) == list(theirs.var_names)
    assert sorted(ours.var.columns) == sorted(theirs.var.columns)
    for column in theirs.var.columns:
        assert list(ours.var[column]) == list(theirs.var[column]), column
    for column in theirs.obs.columns:
        assert list(ours.obs[column]) == list(theirs.obs[column]), column


@pytest.mark.parametrize("gex_only", [True, False])
@pytest.mark.parametrize("genome", [None, "GRCh38", "mm10"])
def test_v3_matches_scanpy(tmp_path, gex_only, genome):
    path = _write_v3(tmp_path / "m.h5", _counts())
    ours = _read(path, tmp_path / "x.h5ad", gex_only=gex_only, genome=genome, make_unique=False)
    _same_as_scanpy(ours, sc.read_10x_h5(path, gex_only=gex_only, genome=genome))


def test_probe_barcode_matrix_matches_scanpy(tmp_path):
    path = _write_v3(tmp_path / "m.h5", _counts(1), probes=True, filtered=True)
    ours = _read(path, tmp_path / "x.h5ad", make_unique=False)
    theirs = sc.read_10x_h5(path)
    _same_as_scanpy(ours, theirs)
    assert "probe_ids" in ours.var and "filtered_barcodes" in ours.obs


def test_probe_matrix_gene_ids_made_unique(tmp_path):
    path = _write_v3(tmp_path / "m.h5", _counts(1), probes=True)  # two probes per gene
    ids = _read(path, tmp_path / "i.h5ad", var_names="gene_ids")
    assert ids.var_names.is_unique and list(ids.var_names[:4]) == ["ENSG0000", "ENSG0000-1", "ENSG0001", "ENSG0001-1"]
    kept = _read(path, tmp_path / "k.h5ad", var_names="gene_ids", make_unique=False)
    assert list(kept.var_names[:2]) == ["ENSG0000", "ENSG0000"]


def test_v2_matches_scanpy(tmp_path):
    one = _write_v2(tmp_path / "one.h5", {"GRCh38": _counts(2, n_features=N_GENES)})
    _same_as_scanpy(_read(one, tmp_path / "one.h5ad", make_unique=False), sc.read_10x_h5(one))
    two = _write_v2(tmp_path / "two.h5", {"GRCh38": _counts(3, n_features=N_GENES), "mm10": _counts(4, n_features=12)})
    ours = _read(two, tmp_path / "two.h5ad", genome="mm10", make_unique=False)
    _same_as_scanpy(ours, sc.read_10x_h5(two, genome="mm10"))
    with pytest.raises(ValueError, match=r"holds the genomes \['GRCh38', 'mm10'\]; choose one with genome="):
        cx.read_10x_h5(two, output_path=tmp_path / "x.h5ad", verbose=False)


def test_names_and_var_names(tmp_path):
    path = _write_v3(tmp_path / "m.h5", _counts())
    symbols = _read(path, tmp_path / "s.h5ad")
    assert symbols.var_names[3] == "DUP" and symbols.var_names[7] == "DUP-1"  # made unique, as read_10x_mtx
    ids = _read(path, tmp_path / "i.h5ad", var_names="gene_ids")
    assert ids.var_names[3] == "ENSG0003" and ids.var["gene_symbols"].iloc[7] == "DUP"
    assert "gene_ids" not in ids.var
    with pytest.raises(ValueError, match="var_names must be"):
        cx.read_10x_h5(path, output_path=tmp_path / "x.h5ad", var_names="symbols")


def test_same_as_read_10x_mtx_of_the_same_library(tmp_path):
    from scipy.io import mmwrite

    counts = _counts(5)
    features = _features()  # an antibody named as the gene after it: G1-1 in both readers, whatever gex_only drops
    features["feature_type"] = ["Antibody Capture", *features["feature_type"][1:]]
    features["name"] = ["G1", *features["name"][1:]]
    path = _write_v3(tmp_path / "m.h5", counts, features=features)
    folder = tmp_path / "mex"
    folder.mkdir()
    mmwrite(folder / "matrix.mtx", sp.coo_matrix(counts))
    pd.DataFrame({k: features[k] for k in ("id", "name", "feature_type")}).to_csv(
        folder / "features.tsv", sep="\t", header=False, index=False)
    pd.Series([f"BC{c:03d}-1" for c in range(N_CELLS)]).to_csv(folder / "barcodes.tsv", header=False, index=False)
    for gex_only in (True, False):
        ours = _read(path, tmp_path / f"h5_{gex_only}.h5ad", gex_only=gex_only)
        mtx = ad.read_h5ad(cx.read_10x_mtx(folder, output_path=tmp_path / f"mtx_{gex_only}.h5ad", gex_only=gex_only,
                                           verbose=False).path)
        assert np.array_equal(ours.X.toarray(), mtx.X.toarray())
        assert list(ours.obs_names) == list(mtx.obs_names) and list(ours.var_names) == list(mtx.var_names)
        assert "G1-1" in ours.var_names
        for column in mtx.var.columns:
            assert list(ours.var[column]) == list(mtx.var[column])
    for var_names in ("gene_symbols", "gene_ids"):
        mtx = ad.read_h5ad(cx.read_10x_mtx(folder, output_path=tmp_path / f"mtx_{var_names}.h5ad", var_names=var_names,
                                           verbose=False).path)
        assert list(_read(path, tmp_path / f"h5_{var_names}.h5ad", var_names=var_names).var_names) == list(mtx.var_names)


def test_bands_give_the_same_file(tmp_path, monkeypatch):
    path = _write_v3(tmp_path / "m.h5", _counts(6))
    whole = _read(path, tmp_path / "whole.h5ad", gex_only=False)
    appended = []
    append = cxm_io_readers._append_sparse_block
    monkeypatch.setattr(cxm_io_readers, "_append_sparse_block", lambda h5, block: appended.append(block.shape[0]) or append(h5, block))
    for _module in (cxm_io_convert, cxm_io_readers, cxm_io_subset):
        monkeypatch.setattr(_module, "_conversion_buffer_budget_bytes", lambda limit, name=None: 40 * 40)  # ~40 non-zeros
    for gex_only in (False, True):
        appended.clear()
        banded = _read(path, tmp_path / f"banded_{gex_only}.h5ad", gex_only=gex_only)
        assert len(appended) > 3 and sum(appended) == N_CELLS
        want = whole if not gex_only else whole[:, whole.var["feature_types"] == "Gene Expression"]
        assert np.array_equal(banded.X.toarray(), want.X.toarray())


def test_unsorted_and_duplicate_entries_and_stored_zeros(tmp_path):
    # barcode 0: features 5, 2, 5 (3 + 4), 1 (stored 0); barcode 1: nothing; barcode 2: feature 0
    matrix = sp.csc_matrix((np.array([3, 1, 4, 0, 6], np.int32), np.array([5, 2, 5, 1, 0]), np.array([0, 4, 4, 5])),
                           shape=(N_GENES + N_GUIDES, 3))
    out = _read(_write_v3(tmp_path / "m.h5", matrix), tmp_path / "x.h5ad", gex_only=False)
    assert out.X.nnz == 3
    assert out.X[0, 5] == 7 and out.X[0, 2] == 1 and out.X[2, 0] == 6


def test_guides_called_from_the_output(tmp_path):
    counts = _counts(7)
    path = _write_v3(tmp_path / "m.h5", counts)
    combined = tmp_path / "combined.h5ad"
    cx.read_10x_h5(path, output_path=combined, gex_only=False, verbose=False)
    calls = cx.pp.assign_guides(combined, feature_type="CRISPR Guide Capture", verbose=False)
    full = sc.read_10x_h5(path, gex_only=False)
    guides = full[:, full.var["feature_types"] == "CRISPR Guide Capture"]
    assert calls.equals(cx.pp.assign_guides(guides, verbose=False))
    genes = cx.load_var(combined)["feature_types"].to_numpy() == "Gene Expression"
    cx.write_filtered_subset(combined, cell_mask=np.ones(N_CELLS, bool), gene_mask=genes,
                             output_path=tmp_path / "genes.h5ad")
    assert np.array_equal(ad.read_h5ad(tmp_path / "genes.h5ad").X.toarray(), sc.read_10x_h5(path).X.toarray())


def test_the_output_is_reused_until_the_file_or_the_call_changes(tmp_path, capsys):
    path = _write_v3(tmp_path / "m.h5", _counts(8))
    out = tmp_path / "x.h5ad"

    def reused(**kwargs):
        capsys.readouterr()
        cx.read_10x_h5(path, output_path=out, **kwargs)
        return "Loading existing result" in capsys.readouterr().out

    assert not reused()
    assert reused()
    assert not reused(gex_only=False) and ad.read_h5ad(out).n_vars == N_GENES + N_GUIDES
    assert reused(gex_only=False)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert not reused(gex_only=False)
    assert not reused(gex_only=False, force=True)


def _damage(path, key, value):
    with h5py.File(path, "r+") as f:
        del f["matrix"][key]
        f["matrix"][key] = value


@pytest.mark.parametrize("damage, match", [
    (lambda p: _damage(p, "indptr", np.r_[_counts().indptr[:-1], 10**6].astype(np.int64)), "inconsistent indptr"),
    (lambda p: _damage(p, "indices", np.full(_counts().nnz, 99, np.int64)), "feature index outside"),
    (lambda p: _damage(p, "shape", np.array([N_GENES + N_GUIDES, N_CELLS + 1], np.int32)), "declares"),
])
def test_damaged_files_raise_and_leave_nothing(tmp_path, damage, match):
    path = _write_v3(tmp_path / "m.h5", _counts())
    damage(path)
    with pytest.raises(ValueError, match=match):
        cx.read_10x_h5(path, output_path=tmp_path / "out" / "x.h5ad", gex_only=False, verbose=False)
    assert not any((tmp_path / "out").iterdir())


def test_file_errors(tmp_path):
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["x"] = np.zeros(3)
    with pytest.raises(ValueError, match="not a 10x HDF5 matrix"):
        cx.read_10x_h5(tmp_path / "other.h5", output_path=tmp_path / "x.h5ad", verbose=False)
    path = _write_v3(tmp_path / "m.h5", _counts())
    with pytest.raises(ValueError, match=r"no genome 'hg19'; it has \['GRCh38', 'mm10'\]"):
        cx.read_10x_h5(path, output_path=tmp_path / "x.h5ad", genome="hg19", verbose=False)
    guides_only = {k: v[N_GENES:] for k, v in _features().items()}
    path = _write_v3(tmp_path / "g.h5", _counts(n_features=N_GUIDES), features=guides_only)
    with pytest.raises(ValueError, match="no 'Gene Expression' features"):
        cx.read_10x_h5(path, output_path=tmp_path / "x.h5ad", verbose=False)
    assert _read(path, tmp_path / "g.h5ad", gex_only=False).n_vars == N_GUIDES
