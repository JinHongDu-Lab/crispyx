"""crispyx.io.convert.convert_to_csc / convert_to_csr, tested symmetrically."""

from __future__ import annotations

import shutil
import types
import weakref
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.io.backed as cxm_io_backed
import crispyx.io.convert as cxm_io_convert
import crispyx.io.files as cxm_io_files
import crispyx.io.h5 as cxm_io_h5
import crispyx.io.readers as cxm_io_readers
import crispyx.io.stream as cxm_io_stream
import crispyx.io.subset as cxm_io_subset
import crispyx.preprocessing.normalize as cxm_preprocessing_normalize
import crispyx.preprocessing.qc as cxm_qc
from crispyx.io.convert import _conversion_buffer_budget_bytes, convert_to_csc, convert_to_csr
from crispyx.io.h5 import get_matrix_storage_format
from crispyx.io.stream import _contiguous_bands
from crispyx.preprocessing.metadata import standardize_dataset

CONVERT = {"csc": convert_to_csc, "csr": convert_to_csr}
OTHER = {"csc": "csr", "csr": "csc"}
targets = pytest.mark.parametrize("target", ["csc", "csr"])


def _dense(dtype=np.float64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ((rng.random((50, 30)) < 0.3) * rng.integers(1, 9, (50, 30))).astype(dtype)


def _write(path: Path, dense: np.ndarray, fmt: str) -> Path:
    """Write ``dense`` as an h5ad whose X is stored as ``fmt`` ('csr', 'csc' or 'dense')."""
    n_obs, n_vars = dense.shape
    obs = pd.DataFrame(
        {"perturbation": np.resize(["ctrl", "A", "B"], n_obs)},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame({"gene_symbols": [f"G{j}" for j in range(n_vars)]}, index=[f"g{j}" for j in range(n_vars)])
    X = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[fmt](dense)
    ad.AnnData(X, obs=obs, var=var).write(path)
    return path


def _assert_canonical(path: Path, dense: np.ndarray, fmt: str, key: str = "X") -> None:
    """The stored arrays of ``key`` equal scipy's canonical (sorted-index) matrix, byte for byte."""
    ref = sp.csc_matrix(dense) if fmt == "csc" else sp.csr_matrix(dense)
    ref.sort_indices()
    with h5py.File(path, "r") as f:
        encoding = f[key].attrs["encoding-type"]
        assert (encoding.decode() if isinstance(encoding, bytes) else encoding) == f"{fmt}_matrix"
        assert list(f[key].attrs["shape"]) == list(dense.shape)
        np.testing.assert_array_equal(f[f"{key}/indptr"][:], ref.indptr)
        np.testing.assert_array_equal(f[f"{key}/indices"][:], ref.indices)
        np.testing.assert_array_equal(f[f"{key}/data"][:], ref.data)
        assert f[f"{key}/data"].dtype == dense.dtype
    if key == "X":
        assert get_matrix_storage_format(path) == fmt


@targets
@pytest.mark.parametrize("source_fmt", ["other", "dense"])
def test_conversion_is_exact_and_keeps_metadata(tmp_path, target, source_fmt):
    dense = _dense()
    fmt = OTHER[target] if source_fmt == "other" else "dense"
    src = _write(tmp_path / "src.h5ad", dense, fmt)
    assert get_matrix_storage_format(src) == fmt
    out = tmp_path / "out.h5ad"
    CONVERT[target](src, output_path=out, verbose=False).close()
    _assert_canonical(out, dense, target)
    original, converted = ad.read_h5ad(src), ad.read_h5ad(out)
    pd.testing.assert_frame_equal(converted.obs, original.obs)
    pd.testing.assert_frame_equal(converted.var, original.var)


@targets
def test_chunking_and_memory_bands_do_not_change_the_file(tmp_path, target):
    """chunk_size=1 and a tiny memory budget (several bands) give the same file."""
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    nnz_per_band_axis = np.count_nonzero(dense, axis=0 if target == "csc" else 1)
    assert len(_contiguous_bands(nnz_per_band_axis, per_item_bytes=12,
                                 budget_bytes=_conversion_buffer_budget_bytes(1e-6))) > 1
    for name, kw in [("one", dict(chunk_size=1)), ("seven", dict(chunk_size=7)),
                     ("banded", dict(chunk_size=7, memory_limit_gb=1e-6))]:
        out = tmp_path / f"{name}.h5ad"
        CONVERT[target](src, output_path=out, verbose=False, **kw).close()
        _assert_canonical(out, dense, target)


@targets
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_conversion_preserves_value_dtype(tmp_path, target, dtype):
    dense = _dense(dtype)
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    out = tmp_path / "out.h5ad"
    CONVERT[target](src, output_path=out, verbose=False).close()
    _assert_canonical(out, dense, target)


@targets
@pytest.mark.parametrize("source_fmt", ["other", "dense"])
def test_conversion_evicts_its_output_as_it_writes(tmp_path, monkeypatch, target, source_fmt):
    """The converted file's writes are reported for page-cache eviction in
    slices, so a large output is not left in a job's page cache."""
    reported = []

    class Recorder:
        def __init__(self, *paths, nbytes=0):
            self.names = [Path(p).name for p in paths]

        def __call__(self, moved):
            reported.extend((name, moved) for name in self.names)

    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target] if source_fmt == "other" else "dense")
    for _module in (cxm_io_backed, cxm_io_convert, cxm_io_h5, cxm_io_readers, cxm_io_stream, cxm_io_subset, cxm_preprocessing_normalize):
        monkeypatch.setattr(_module, "_EvictEvery", Recorder)
    monkeypatch.setattr(cxm_io_convert, "_BAND_WRITE_BYTES", 64)
    out = tmp_path / "out.h5ad"
    CONVERT[target](src, output_path=out, chunk_size=7, memory_limit_gb=1e-6, verbose=False).close()
    _assert_canonical(out, dense, target)
    written = [
        moved for name, moved in reported
        if name.startswith(".out.h5ad.") and name.endswith(".partial")
    ]
    assert len(written) > 1
    assert sum(written) == np.count_nonzero(dense) * (dense.itemsize + 4)


@targets
def test_source_already_in_target_format_is_returned(tmp_path, target):
    src = _write(tmp_path / "src.h5ad", _dense(), target)
    out = tmp_path / "should_not_exist.h5ad"
    result = CONVERT[target](src, output_path=out, verbose=False)
    assert not out.exists()
    assert Path(result.filename).resolve() == src.resolve()
    result.file.close()


@targets
def test_default_output_path_is_next_to_the_source(tmp_path, target):
    src = _write(tmp_path / "screen.h5ad", _dense(), OTHER[target])
    CONVERT[target](src, verbose=False).close()
    assert get_matrix_storage_format(tmp_path / f"screen_cx_{target}.h5ad") == target


@targets
def test_empty_matrix(tmp_path, target):
    dense = np.zeros((3, 2), dtype=np.float32)
    src = _write(tmp_path / "empty.h5ad", dense, OTHER[target])
    out = tmp_path / "out.h5ad"
    CONVERT[target](src, output_path=out, verbose=False).close()
    _assert_canonical(out, dense, target)


@targets
def test_warns_when_disk_space_low(tmp_path, target, monkeypatch):
    """A near-full destination filesystem warns but does not block the conversion."""
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    out = tmp_path / "out.h5ad"
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1000, used=999, free=1))
    with pytest.warns(UserWarning, match=f"pp.convert_to_{target}"):
        CONVERT[target](src, output_path=out, verbose=False).close()
    _assert_canonical(out, dense, target)


@targets
def test_interrupted_conversion_leaves_no_output_file(tmp_path, target, monkeypatch):
    """A conversion killed while filling the pre-sized output must not leave a
    structurally valid file with zero-filled bands at output_path."""
    src = _write(tmp_path / "src.h5ad", _dense(), OTHER[target])
    out = tmp_path / "out.h5ad"

    def boom(*args, **kwargs):
        raise KeyboardInterrupt

    for _module in (cxm_io_convert, cxm_io_stream):
        monkeypatch.setattr(_module, "_scatter_band", boom)
    with pytest.raises(KeyboardInterrupt):
        CONVERT[target](src, output_path=out, verbose=False)
    assert not out.exists()
    assert list(tmp_path.glob(".*partial")) == []


@targets
def test_pp_namespace_forwards_to_the_function(tmp_path, target):
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    out = tmp_path / "out.h5ad"
    getattr(cx.pp, f"convert_to_{target}")(src, output_path=out, memory_limit_gb=1e-6, verbose=False).close()
    _assert_canonical(out, dense, target)


def test_contiguous_bands_respects_budget_and_covers_everything():
    counts = np.array([5, 1, 9, 2, 2, 2, 40, 1])
    bands = _contiguous_bands(counts, per_item_bytes=1, budget_bytes=10)
    assert bands[0][0] == 0 and bands[-1][1] == len(counts)
    assert all(b[1] == nb[0] for b, nb in zip(bands, bands[1:]))  # contiguous
    for start, stop in bands:
        # Within budget unless a single index alone exceeds it (index 6: 40).
        assert counts[start:stop].sum() <= 10 or stop - start == 1
    assert (6, 7) in bands
    assert _contiguous_bands(counts, per_item_bytes=1, budget_bytes=1000) == [(0, len(counts))]
    assert _contiguous_bands(np.zeros(0, dtype=np.int64), per_item_bytes=1, budget_bytes=1) == [(0, 0)]


@targets
@pytest.mark.parametrize("spill", ["tmp", "beside_output", "none"])
def test_banded_conversion_reads_once_or_per_band_to_the_same_bytes(tmp_path, monkeypatch, target, spill):
    """Several bands spill to the temporary directory (or beside the output)
    and read the source once; with no room to spill, each band rereads it.
    The files are identical and no spill files are left behind."""
    import tempfile

    scratch_root = tmp_path / "tmp"
    scratch_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_root))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    chosen = {"tmp": scratch_root, "beside_output": out_dir, "none": None}[spill]
    monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: True)  # as in a Slurm job
    monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: chosen)
    for _module in (cxm_io_convert, cxm_io_readers):
        monkeypatch.setattr(_module, "_SPILL_READ_ITEMS", 5)  # several reads per band
    reads = []
    real_chunks = cxm_io_convert._source_chunks
    for _module in (cxm_io_convert, cxm_io_subset):
        monkeypatch.setattr(_module, "_source_chunks", lambda *a: (reads.append(1), real_chunks(*a))[1])
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    out = out_dir / "out.h5ad"
    CONVERT[target](src, output_path=out, chunk_size=7, memory_limit_gb=1e-6, verbose=False).close()
    _assert_canonical(out, dense, target)
    n_bands = len(_contiguous_bands(np.count_nonzero(dense, axis=0 if target == "csc" else 1),
                                    per_item_bytes=12, budget_bytes=_conversion_buffer_budget_bytes(1e-6)))
    assert len(reads) == (n_bands if spill == "none" else 1)
    assert list(scratch_root.iterdir()) == []
    assert sorted(p.name for p in out_dir.iterdir()) == ["out.h5ad"]


@targets
def test_spill_files_are_removed_when_a_conversion_fails(tmp_path, monkeypatch, target):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: True)
    monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: tmp_path / "tmp")

    def boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cxm_io_convert, "_write_band", boom)  # after the spill files are written
    src = _write(tmp_path / "src.h5ad", _dense(), OTHER[target])
    with pytest.raises(KeyboardInterrupt):
        CONVERT[target](src, output_path=tmp_path / "out.h5ad", memory_limit_gb=1e-6, verbose=False)
    assert list((tmp_path / "tmp").iterdir()) == []


@targets
def test_a_spilled_band_is_read_back_within_the_budget(tmp_path, monkeypatch, target):
    """Each band's spill file is read back in pieces no larger than the
    band's buffers (half the budget), each dropped before the next is read,
    so a band and one piece fit the budget. A whole band's records are
    larger than its buffers (key, index and value against index and value)."""
    half = 1200  # 100 non-zeros per band: about 5 bands
    monkeypatch.setattr(cxm_io_convert, "_conversion_buffer_budget_bytes", lambda *args: half)
    monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: True)
    monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: tmp_path)
    pieces = []
    real_fromfile = np.fromfile

    def fromfile(*args, **kwargs):
        assert all(piece() is None for piece in pieces), "a piece is held while the next is read"
        records = real_fromfile(*args, **kwargs)
        assert records.nbytes <= half
        pieces.append(weakref.ref(records))
        return records

    monkeypatch.setattr(np, "fromfile", fromfile)
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    CONVERT[target](src, output_path=tmp_path / "out.h5ad", verbose=False).close()
    _assert_canonical(tmp_path / "out.h5ad", dense, target)
    assert len(pieces) > 4


def test_spill_goes_where_there_is_room(tmp_path, monkeypatch):
    """The temporary directory first, else the output's directory (which must
    also hold the output still to be written), else nowhere; never a
    RAM-backed directory, nor one on the source's filesystem where writing
    and reading back the spill costs more than re-reading the source."""
    import tempfile

    tmp, out_dir = tmp_path / "tmp", tmp_path / "out"
    tmp.mkdir()
    out_dir.mkdir()
    source = tmp_path / "src.h5ad"
    source.touch()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    free = {}
    monkeypatch.setattr(cxm_io_files, "_free_bytes_at", lambda p: free[Path(p)])
    output = out_dir / "x.h5ad"
    free.update({tmp: 2000.0, out_dir: 2000.0})
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1e9) == tmp
    # tmp and out share a filesystem here, so each needs 1.1 x spill + output = 1600
    free.update({tmp: 1500.0, out_dir: 1500.0})
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1e9) is None
    free.update({out_dir: 1700.0})
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1e9) == out_dir
    free.update({tmp: None, out_dir: None})  # unknown free space: do not spill
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1e9) is None
    free.update({tmp: 2000.0, out_dir: 2000.0})
    # Same filesystem as the source: 2 x 1000 B of spill I/O vs 1500 B of re-reads.
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1500) is None
    monkeypatch.setattr(cxm_io_files, "_is_ram_backed", lambda p: Path(p) == tmp)
    assert cxm_io_files._spill_dir(1000, output, 500, source, 1e9) == out_dir


def test_ram_backed_filesystems_are_read_from_the_mount_table(tmp_path, monkeypatch):
    import builtins
    import io

    from crispyx._core import budget as _memory

    table = f"/dev/sda1 / ext4 rw 0 0\ntmpfs {tmp_path} tmpfs rw 0 0\n"
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda path, *a, **k: io.StringIO(table)
                        if path == "/proc/self/mounts" else real_open(path, *a, **k))
    monkeypatch.setattr(_memory.os.path, "realpath", lambda p: str(p))
    assert _memory._is_ram_backed(tmp_path / "x")
    assert not _memory._is_ram_backed(Path(str(tmp_path) + "-sibling"))
    assert not _memory._is_ram_backed(Path("/home/x"))


def test_spilling_reserves_one_open_file_per_band(monkeypatch):
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert cxm_io_files._reserve_open_files(10)
    if hard != resource.RLIM_INFINITY:
        assert not cxm_io_files._reserve_open_files(hard + 1)
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[1] == hard


@targets
def test_bands_reread_the_source_where_page_cache_is_free(tmp_path, monkeypatch, target):
    """Without a memory limit that charges page cache, a band's re-read is
    served from cache and spilling would only add disk traffic."""
    monkeypatch.setattr(cxm_io_convert, "_exceeds_job_headroom", lambda nbytes: False)
    monkeypatch.setattr(cxm_io_convert, "_spill_dir", lambda *args: pytest.fail("spilled"))
    dense = _dense()
    src = _write(tmp_path / "src.h5ad", dense, OTHER[target])
    CONVERT[target](src, output_path=tmp_path / "out.h5ad", memory_limit_gb=1e-6, verbose=False).close()
    _assert_canonical(tmp_path / "out.h5ad", dense, target)


def _full_file(path: Path, dense: np.ndarray, x_fmt: str) -> Path:
    """X stored as ``x_fmt``; a dense, a CSR and a CSC layer; and every other slot."""
    a = ad.read_h5ad(_write(path, dense, x_fmt))
    rng = np.random.default_rng(1)
    a.layers["dense"] = dense * 2
    a.layers["csr"] = sp.csr_matrix(dense * 3)
    a.layers["csc"] = sp.csc_matrix(dense * 4)
    a.obsm["X_pca"] = rng.random((a.n_obs, 3))
    a.varm["PCs"] = rng.random((a.n_vars, 3))
    a.obsp["connectivities"] = sp.random(a.n_obs, a.n_obs, density=0.1, format="csr", random_state=0)
    a.varp["corr"] = sp.random(a.n_vars, a.n_vars, density=0.1, format="csr", random_state=1)
    a.uns["note"] = {"text": "kept", "values": np.arange(3)}
    a.raw = ad.AnnData(sp.csr_matrix(dense + 1), var=a.var)
    a.write(path)
    return path


@targets
@pytest.mark.parametrize("memory_limit_gb", [None, 1e-6])
def test_every_layer_is_converted_and_every_other_slot_kept(tmp_path, target, memory_limit_gb):
    dense = _dense()
    src = _full_file(tmp_path / "src.h5ad", dense, OTHER[target])
    out = tmp_path / "out.h5ad"
    CONVERT[target](src, output_path=out, chunk_size=7, memory_limit_gb=memory_limit_gb, verbose=False).close()
    _assert_canonical(out, dense, target)
    for key, factor in (("dense", 2), ("csr", 3), ("csc", 4)):
        _assert_canonical(out, dense * factor, target, key=f"layers/{key}")
    original, converted = ad.read_h5ad(src), ad.read_h5ad(out)
    pd.testing.assert_frame_equal(converted.obs, original.obs)
    pd.testing.assert_frame_equal(converted.var, original.var)
    np.testing.assert_array_equal(converted.obsm["X_pca"], original.obsm["X_pca"])
    np.testing.assert_array_equal(converted.varm["PCs"], original.varm["PCs"])
    assert (converted.obsp["connectivities"] != original.obsp["connectivities"]).nnz == 0
    assert (converted.varp["corr"] != original.varp["corr"]).nnz == 0
    assert converted.uns["note"]["text"] == "kept"
    np.testing.assert_array_equal(converted.uns["note"]["values"], np.arange(3))
    assert (converted.raw.X != original.raw.X).nnz == 0  # .raw as stored: its own layout
    assert list(converted.raw.var_names) == list(original.raw.var_names)


@targets
def test_a_layer_off_the_target_layout_is_converted_though_x_is_on_it(tmp_path, target):
    dense = _dense()
    src = _full_file(tmp_path / "src.h5ad", dense, target)
    out = tmp_path / "out.h5ad"
    converted = CONVERT[target](src, output_path=out, verbose=False)
    converted.close()
    assert out.exists()
    _assert_canonical(out, dense, target)
    _assert_canonical(out, dense * 4 if target == "csr" else dense * 3, target,
                      key="layers/csc" if target == "csr" else "layers/csr")


@targets
def test_temporary_copies_hold_x_alone(tmp_path, target):
    """The copies made for one call (stream_on_fast_axis) convert X only."""
    dense = _dense()
    src = _full_file(tmp_path / "src.h5ad", dense, OTHER[target])
    out = tmp_path / "x_only.h5ad"
    cxm_io_convert._convert_layout(src, out, target, keys=("X",), carry=False, chunk_size=None, memory_limit_gb=None,
                        verbose=False, fn_name="test")
    _assert_canonical(out, dense, target)
    with h5py.File(out, "r") as f:
        assert len(f.get("layers", {})) == 0 and len(f.get("obsm", {})) == 0 and "raw" not in f


@targets
def test_a_raw_linked_to_another_file_is_copied_as_data(tmp_path, target):
    """A standardized file's raw/X is an external link relative to its own
    folder; the converted file, written elsewhere, holds the data itself."""
    dense = _dense()
    source = tmp_path / "cache" / "source.h5ad"
    source.parent.mkdir()
    a = ad.read_h5ad(_write(source, dense, "csr"))
    a.raw = ad.AnnData(sp.csr_matrix(dense + 1), var=a.var)
    a.write(source)
    linked = tmp_path / "cache" / "linked.h5ad"
    _write(linked, dense, OTHER[target])
    with h5py.File(source, "r") as src, h5py.File(linked, "r+") as dest:
        src.copy(src["raw"], dest, name="raw")
        del dest["raw/X"]
        dest["raw/X"] = h5py.ExternalLink("source.h5ad", "/raw/X")
    with h5py.File(source, "r") as f:  # the disk check counts the linked data
        raw_bytes = sum(f["raw/X"][k].id.get_storage_size() for k in f["raw/X"])
    assert cxm_io_convert._converted_file_bytes(linked) >= 2 * raw_bytes
    out = tmp_path / "elsewhere" / "out.h5ad"
    out.parent.mkdir()
    CONVERT[target](linked, output_path=out, verbose=False).close()
    with h5py.File(out, "r") as f:
        assert not isinstance(f["raw"].get("X", getlink=True), h5py.ExternalLink)
    np.testing.assert_array_equal(ad.read_h5ad(out).raw.X.toarray(), dense + 1)


def test_copies_large_datasets_in_blocks_with_their_storage(tmp_path):
    """A dataset over ``block_bytes`` is copied a block of rows at a time,
    each block counted for eviction, its compression and attributes kept."""
    values = np.arange(10_000, dtype=np.float32).reshape(1000, 10)
    with h5py.File(tmp_path / "src.h5", "w") as f:
        g = f.create_group("g")
        g.attrs["encoding-type"] = "dict"
        d = g.create_dataset("big", data=values, chunks=(100, 10), compression="gzip", compression_opts=4,
                             fillvalue=-1)
        d.attrs["unit"] = "counts"
        g.create_dataset("small", data=np.arange(3))
        g["scalar"] = "s"
    moved = []
    with h5py.File(tmp_path / "src.h5", "r") as src, h5py.File(tmp_path / "dst.h5", "w") as dst:
        cxm_io_h5._copy_h5_object(src["g"], dst, "g", moved.append, block_bytes=4_000)
    with h5py.File(tmp_path / "dst.h5", "r") as f:
        big = f["g/big"]
        np.testing.assert_array_equal(big[()], values)
        assert (big.compression, big.compression_opts, big.chunks, big.fillvalue) == ("gzip", 4, (100, 10), -1)
        assert big.attrs["unit"] == "counts" and f["g"].attrs["encoding-type"] == "dict"
        np.testing.assert_array_equal(f["g/small"][()], np.arange(3))
        assert f["g/scalar"][()] == b"s"
    assert moved.count(4_000) == 10  # the big dataset, in blocks of 100 rows


@targets
def test_the_source_provenance_stamp_is_not_copied(tmp_path, target):
    """A converted copy is not the output of the call that made its source:
    a sorted file's stamp would let sort_by_perturbation reuse the copy."""
    from crispyx._core.checkpoint import KEY

    source = _write(tmp_path / "source.h5ad", _dense(), OTHER[target])
    with h5py.File(source, "r+") as f:
        f["uns"].create_group(KEY).attrs["kind"] = "sorted"
        f["uns"]["note"] = "kept"
    out = CONVERT[target](source, output_path=tmp_path / "out.h5ad", verbose=False)
    out.close()
    with h5py.File(tmp_path / "out.h5ad", "r") as f:
        assert KEY not in f["uns"] and f["uns/note"][()] == b"kept"


@targets
def test_dense_float16_is_written_as_float32(tmp_path, target):
    dense = _dense()
    source = tmp_path / "f16.h5ad"
    ad.AnnData(dense.astype(np.float16)).write(source)
    out = CONVERT[target](source, output_path=tmp_path / "out.h5ad", verbose=False)
    out.close()
    x = ad.read_h5ad(tmp_path / "out.h5ad").X
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x.toarray(), dense.astype(np.float16).astype(np.float32))


def test_auto_chunk_counts_columns_of_a_csc_source_against_its_cells(tmp_path, monkeypatch):
    """A CSC source is read by columns, each as long as there are cells: the
    automatic chunk is sized for that, rows for a CSR source."""
    calls = []
    real = cxm_io_stream.calculate_optimal_chunk_size
    for _module in (cxm_io_convert, cxm_io_stream, cxm_io_subset, cxm_qc):
        monkeypatch.setattr(_module, "calculate_optimal_chunk_size",
                            lambda n_read, n_across, **kw: calls.append((n_read, n_across)) or real(n_read, n_across, **kw))
    dense = _dense()
    convert_to_csr(_write(tmp_path / "csc.h5ad", dense, "csc"), output_path=tmp_path / "a.h5ad", verbose=False).close()
    convert_to_csc(_write(tmp_path / "csr.h5ad", dense, "csr"), output_path=tmp_path / "b.h5ad", verbose=False).close()
    assert calls == [(30, 50), (50, 30)]


@targets
def test_a_file_of_layers_without_x_is_reported_as_such(tmp_path, target, capsys):
    dense = _dense()
    src = tmp_path / "src.h5ad"
    holder = ad.AnnData(obs=pd.DataFrame(index=[f"c{i}" for i in range(50)]),
                        var=pd.DataFrame(index=[f"g{j}" for j in range(30)]))
    holder.layers["a"] = {"csc": sp.csr_matrix, "csr": sp.csc_matrix}[target](dense)
    holder.layers["b"] = {"csc": sp.csr_matrix, "csr": sp.csc_matrix}[target](dense * 2)
    holder.write(src)
    CONVERT[target](src, output_path=tmp_path / "out.h5ad").close()
    assert f"2 layers as {target.upper()}" in capsys.readouterr().out
    _assert_canonical(tmp_path / "out.h5ad", dense * 2, target, key="layers/b")


def _anndata_07(path: Path) -> Path:
    """An h5ad laid out as anndata 0.7 wrote it: a categorical column of
    ``obs``, ``raw/var`` and a DataFrame in ``uns`` holds codes, and an
    attribute refers to its categories elsewhere in the file."""
    text = h5py.string_dtype()

    def frame(parent, key, index):
        group = parent.create_group(key)
        group.attrs.update({"encoding-type": "dataframe", "encoding-version": "0.1.0", "_index": "_index"})
        group.attrs.create("column-order", np.array(["kind"], dtype=object), dtype=text)
        group.create_dataset("_index", data=np.array(index, dtype=object), dtype=text)
        known = group.create_dataset("__categories/kind", data=np.array(["x", "y"], dtype=object), dtype=text)
        known.attrs["ordered"] = False
        group.create_dataset("kind", data=(np.arange(len(index)) % 2).astype(np.int8))
        group["kind"].attrs["categories"] = known.ref

    X = np.random.default_rng(0).poisson(1.0, (20, 6)).astype(np.float32)
    cells, genes = [f"c{i}" for i in range(20)], [f"g{i}" for i in range(6)]
    with h5py.File(path, "w") as f:
        f.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        f.create_dataset("X", data=X)
        frame(f, "obs", cells)
        frame(f, "var", genes)
        f.create_dataset("raw/X", data=X)
        frame(f["raw"], "var", genes)
        frame(f, "uns/table", ["r0", "r1", "r2"])
    return path


@pytest.mark.parametrize("write", [
    convert_to_csc,
    convert_to_csr,
    lambda path, output_path: cx.compress_h5ad(path, output_path),
    lambda path, output_path: standardize_dataset(path, "kind", "x", None, output_path.parent),
], ids=["csc", "csr", "compress", "standardize"])
def test_a_copy_of_an_anndata_07_file_reads_back(tmp_path, write):
    source = _anndata_07(tmp_path / "old.h5ad")
    out = tmp_path / "new.h5ad"
    written = write(source, output_path=out)
    expected, copied = ad.read_h5ad(source), ad.read_h5ad(out if out.exists() else written)
    pd.testing.assert_frame_equal(copied.raw.var, expected.raw.var)
    pd.testing.assert_frame_equal(copied.uns["table"], expected.uns["table"])
    assert copied.raw.var["kind"].tolist() == ["x", "y"] * 3


@pytest.mark.parametrize("chunk_size", [0, -5])
def test_a_chunk_size_below_one_is_refused(tmp_path, chunk_size):
    path = _write(tmp_path / "a.h5ad", np.eye(6, dtype=np.float32), "csr")
    for call in (
        lambda out: convert_to_csc(path, output_path=out, chunk_size=chunk_size),
        lambda out: cx.pp.normalize_total_log1p(path, output_path=out, chunk_size=chunk_size),
        lambda out: cxm_io_subset.write_filtered_subset(
            path, cell_mask=np.ones(6, bool), gene_mask=np.ones(6, bool), output_path=out, chunk_size=chunk_size),
    ):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            call(tmp_path / "out.h5ad")
        assert not (tmp_path / "out.h5ad").exists()
