"""Tests for crispyx.compress_h5ad and the shuffle+deflate codec behind it."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
import crispyx.io.h5 as cxm_io_h5
from crispyx.io import codec as _h5codec
from crispyx.io.convert import compress_h5ad

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _single_cell(n_obs: int = 1500, n_vars: int = 400, *, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.gamma(0.3, 1.0, (n_obs, n_vars))).astype(np.float32)
    x = sp.csr_matrix(np.log1p(counts * 1e4 / np.maximum(counts.sum(1, keepdims=True), 1)))
    obs = pd.DataFrame(
        {
            "perturbation": pd.Categorical(rng.choice(["ctrl", "A", "B", "C"], n_obs)),
            "n_counts": counts.sum(1),
            "flag": rng.random(n_obs) > 0.5,
        },
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame({"gene_symbols": [f"G{i}" for i in range(n_vars)]}, index=[f"g{i}" for i in range(n_vars)])
    adata = ad.AnnData(x, obs=obs, var=var)
    adata.layers["counts"] = sp.csr_matrix(counts)
    adata.obsm["X_pca"] = rng.standard_normal((n_obs, 20)).astype(np.float32)
    adata.varm["PCs"] = rng.standard_normal((n_vars, 20))
    adata.obsp["connectivities"] = sp.random(n_obs, n_obs, density=0.001, format="csr", random_state=1)
    adata.uns["nested"] = {"a": np.arange(5000), "b": {"c": "text", "d": np.array(["x", "y"])}}
    return adata


def _write_exotic(path: Path) -> None:
    """Every HDF5 feature a future .h5ad could plausibly carry."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w", track_order=True) as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["empty_attr"] = h5py.Empty("f4")
        f.attrs["fixed_bytes"] = np.bytes_("csr_matrix")
        f.attrs["array_attr"] = np.arange(3, dtype=np.int16)
        g = f.create_group("things")
        g.create_dataset("float64", data=rng.standard_normal((700, 90)))
        g.create_dataset("float16", data=rng.standard_normal(5000).astype(np.float16))
        g.create_dataset("big_endian", data=rng.standard_normal(5000).astype(">f4"))
        g.create_dataset("bool", data=rng.random(5000) > 0.5)
        g.create_dataset("complex", data=rng.standard_normal(3000) + 1j * rng.standard_normal(3000))
        g.create_dataset("uint16", data=rng.integers(0, 60000, 5000, dtype=np.uint16))
        g.create_dataset("int8_3d", data=rng.integers(-5, 5, (30, 20, 10), dtype=np.int8))
        nan_signed = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf] * 400)
        g.create_dataset("specials", data=nan_signed)
        g.create_dataset("fixed_str", data=np.array([f"gene_{i}".encode() for i in range(3000)], dtype="S12"))
        g.create_dataset(
            "vlen_str", data=np.array([f"cell_{i}" for i in range(3000)], dtype=object),
            dtype=h5py.string_dtype(),
        )
        rec = np.zeros(2000, dtype=[("names", "S8"), ("scores", "<f4"), ("pad", "<f8")])
        rec["scores"] = rng.standard_normal(2000)
        g.create_dataset("recarray", data=rec)
        g.create_dataset(
            "resizable", data=np.arange(4000, dtype=np.int64), maxshape=(None,), chunks=(512,),
        )
        g.create_dataset("lzf_source", data=rng.standard_normal(20000), compression="lzf")
        g.create_dataset("scalar", data=3.5)
        g.create_dataset("empty", shape=(0,), dtype=np.float32)
        g.create_dataset("tiny", data=np.arange(4))
        g.create_dataset("h5empty", data=h5py.Empty("i8"))
        # A row wider than one chunk forces chunks that split trailing axes,
        # with edge chunks on both axes.
        g.create_dataset("wide", data=rng.standard_normal((3, 140_001)))
        g["soft"] = h5py.SoftLink("/things/float64")
        g["external"] = h5py.ExternalLink("elsewhere.h5", "/data")
        g["float64"].attrs["note"] = "keeps attrs"


def _datasets(path: Path) -> dict[str, h5py.Dataset]:
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = (obj.compression, obj.shuffle, obj.chunks)
        f.visititems(visit)
    return out


@pytest.fixture(scope="module")
def sc_pair(tmp_path_factory):
    """One single-cell file and its verified compressed copy, written once;
    a test that changes either works on a copy."""
    folder = tmp_path_factory.mktemp("sc_pair")
    adata = _single_cell()
    src, dst = folder / "sc.h5ad", folder / "sc.gz.h5ad"
    adata.write(src)
    result = compress_h5ad(src, dst)
    return SimpleNamespace(adata=adata, src=src, dst=dst, result=result)


def _copy(path: Path, folder: Path) -> Path:
    shutil.copyfile(path, folder / path.name)
    return folder / path.name


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_])
def test_direct_chunks_decode_through_hdf5s_own_filter(tmp_path, dtype):
    """Chunks encoded here must be exactly what HDF5's shuffle+deflate reads."""
    rng = np.random.default_rng(1)
    data = (rng.standard_normal(700_000) * 100).astype(dtype)
    src = tmp_path / "src.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("d", data=data)
    compress_h5ad(src, tmp_path / "dst.h5", verify=False)
    with h5py.File(tmp_path / "dst.h5", "r") as f:
        ds = f["d"]
        assert ds.compression == "gzip" and ds.shuffle
        assert np.array_equal(ds[:], data)
        # and our decoder agrees with HDF5 on a raw chunk
        _, blob = ds.id.read_direct_chunk((0,))
        n = ds.chunks[0]
        assert np.array_equal(_h5codec.decode_chunk(blob, ds.dtype, (n,)), data[:n])


def test_chunk_shape_targets_one_mib():
    assert _h5codec.chunk_shape((10**8,), 4) == (2**18,)
    assert _h5codec.chunk_shape((5000, 8000), 8) == (16, 8000)
    assert _h5codec.chunk_shape((3, 10**6), 8) == (1, 2**17)
    assert _h5codec.chunk_shape((10,), 4) == (10,)


# ---------------------------------------------------------------------------
# compress_h5ad
# ---------------------------------------------------------------------------


def test_anndata_round_trip_is_exact(sc_pair):
    src, dst, result = sc_pair.src, sc_pair.dst, sc_pair.result

    assert result["verified"] and result["dst_bytes"] < result["src_bytes"]
    a, b = ad.read_h5ad(src), ad.read_h5ad(dst)
    assert (a.X != b.X).nnz == 0 and a.X.dtype == b.X.dtype
    assert a.X.indices.dtype == b.X.indices.dtype and a.X.indptr.dtype == b.X.indptr.dtype
    assert (a.layers["counts"] != b.layers["counts"]).nnz == 0
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var, b.var)
    assert np.array_equal(a.obsm["X_pca"], b.obsm["X_pca"])
    assert np.array_equal(a.varm["PCs"], b.varm["PCs"])
    assert (a.obsp["connectivities"] != b.obsp["connectivities"]).nnz == 0
    assert np.array_equal(a.uns["nested"]["a"], b.uns["nested"]["a"])
    assert b.uns["nested"]["b"]["c"] == "text"

    backed = ad.read_h5ad(dst, backed="r")
    assert (backed.X[100:200] != a.X[100:200]).nnz == 0
    backed.file.close()

    layout = _datasets(dst)
    assert layout["X/data"][:2] == ("gzip", True)
    assert layout["X/indices"][:2] == ("gzip", True)


def test_every_hdf5_feature_survives(tmp_path):
    src, dst = tmp_path / "exotic.h5", tmp_path / "exotic.gz.h5"
    _write_exotic(src)
    compress_h5ad(src, dst)  # verify=True compares every byte and attribute

    with h5py.File(src, "r") as fs, h5py.File(dst, "r") as fd:
        assert fd["/"].id.get_create_plist().get_link_creation_order()  # track_order kept
        assert list(fs["things"]) == list(fd["things"])
        assert isinstance(fd["things"].get("soft", getlink=True), h5py.SoftLink)
        assert isinstance(fd["things"].get("external", getlink=True), h5py.ExternalLink)
        assert fd["things/resizable"].maxshape == (None,)
        assert fd["things/wide"].chunks == (1, 2**17)
        assert fd["things/big_endian"].dtype == np.dtype(">f4")
        assert fd["things/float64"].attrs["note"] == "keeps attrs"
        assert np.array_equal(fs["things/specials"][:], fd["things/specials"][:], equal_nan=True)
        assert fd["things/vlen_str"].compression is None  # vlen copied as is
        assert fd["things/fixed_str"].compression == "gzip"
        assert fd["things/recarray"].compression == "gzip"
        assert fd["things/lzf_source"].compression == "gzip"  # re-encoded
        assert fd["things/tiny"].compression is None


def test_crispyx_streaming_matches_on_compressed_input(tmp_path, sc_pair):
    src, dst = sc_pair.src, sc_pair.dst
    raw = cx.aggregate_pseudobulk(src, groupby="perturbation", method="mean_log1p", output_path=tmp_path / "raw.h5ad", verbose=False)
    gz = cx.aggregate_pseudobulk(dst, groupby="perturbation", method="mean_log1p", output_path=tmp_path / "gz.h5ad", verbose=False)
    assert np.array_equal(np.asarray(raw.to_memory().X), np.asarray(gz.to_memory().X))
    pd.testing.assert_frame_equal(cx.load_obs(src), cx.load_obs(dst))


def test_output_is_independent_of_thread_count(tmp_path, sc_pair):
    src = sc_pair.src
    compress_h5ad(src, tmp_path / "one.h5ad", n_jobs=1)
    compress_h5ad(src, tmp_path / "four.h5ad", n_jobs=4)
    assert (tmp_path / "one.h5ad").read_bytes() == (tmp_path / "four.h5ad").read_bytes()


def test_in_place_replacement(tmp_path, sc_pair):
    path, adata = _copy(sc_pair.src, tmp_path), sc_pair.adata
    before = path.stat().st_size
    with pytest.raises(FileExistsError):
        compress_h5ad(path, path)
    result = compress_h5ad(path, path, overwrite=True)
    assert result["dst_bytes"] == path.stat().st_size < before
    assert (ad.read_h5ad(path).X != adata.X).nnz == 0
    assert not list(tmp_path.glob("*.partial"))


def test_failure_leaves_no_partial_and_keeps_source(tmp_path, monkeypatch, sc_pair):
    src, dst = _copy(sc_pair.src, tmp_path), tmp_path / "out.h5ad"
    original = src.read_bytes()

    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(_h5codec, "verify_tree", boom)
    with pytest.raises(RuntimeError, match="injected"):
        compress_h5ad(src, dst)
    assert not dst.exists()
    assert not list(tmp_path.glob("*.partial"))
    assert src.read_bytes() == original


def test_reclaims_space_left_by_in_place_rewrites(tmp_path, sc_pair):
    path = _copy(sc_pair.src, tmp_path)
    rng = np.random.default_rng(0)
    for _ in range(5):  # e.g. rerunning pp.pca on the same file
        cxm_io_h5.write_obsm_to_h5ad(path, "X_pca", rng.standard_normal((1500, 50)).astype(np.float32))
    bloated = path.stat().st_size
    compress_h5ad(path, tmp_path / "clean.h5ad")
    assert (tmp_path / "clean.h5ad").stat().st_size < bloated


# ---------------------------------------------------------------------------
# Verifier negative controls
# ---------------------------------------------------------------------------




@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(
            lambda f: f["X/data"].__setitem__(7, np.nextafter(f["X/data"][7], np.float32(np.inf))),
            id="one-ulp",
        ),
        pytest.param(lambda f: f["obs"].attrs.__setitem__("column-order", ["flag"]), id="attr-value"),
        pytest.param(lambda f: f["uns/nested/b"].attrs.__setitem__("extra", 1), id="extra-attr"),
        pytest.param(lambda f: f["uns/nested/b"].create_dataset("new", data=1), id="extra-member"),
    ],
)
def test_verifier_detects_differences(tmp_path, sc_pair, mutate):
    src, dst = sc_pair.src, _copy(sc_pair.dst, tmp_path)
    with h5py.File(dst, "r+") as f:
        mutate(f)
    with h5py.File(src, "r") as fs, h5py.File(dst, "r") as fd, pytest.raises(ValueError):
        _h5codec.verify_tree(fs, fd)


def test_verifier_compares_the_file_an_external_link_reaches(tmp_path):
    """Not the link's text: the same text names another file from another
    folder, and other text can name the same one."""
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        with h5py.File(tmp_path / folder / "data.h5", "w") as f:
            f["x"] = np.arange(3)
    for path, target in (("a/src.h5", "data.h5"), ("b/same.h5", "../a/data.h5"), ("b/other.h5", "data.h5")):
        with h5py.File(tmp_path / path, "w") as f:
            f["x"] = h5py.ExternalLink(target, "/x")
    with h5py.File(tmp_path / "a" / "src.h5", "r") as fs:
        with h5py.File(tmp_path / "b" / "same.h5", "r") as fd:
            _h5codec.verify_tree(fs, fd)
        with h5py.File(tmp_path / "b" / "other.h5", "r") as fd, pytest.raises(ValueError, match="external link"):
            _h5codec.verify_tree(fs, fd)


@pytest.mark.parametrize("raw_beside", ["the symlink", "its target only"])
def test_a_linked_file_opened_through_a_symlink_keeps_reaching_the_file_hdf5_opens(tmp_path, monkeypatch, raw_beside):
    """HDF5 looks for a relative link's file in the folder of the name the
    linking file was opened by -- a symlink's own -- and only when none
    opens there (nor in the working directory) in the folder of the file
    the symlink points to. The copy reaches the file HDF5 opened through the
    symlink, and the verification compares that file, not the one beside
    the symlink's target."""
    from crispyx.io.convert import _write_linked_h5ad

    monkeypatch.chdir(tmp_path)
    store, project, archive = tmp_path / "store", tmp_path / "project", tmp_path / "archive"
    store.mkdir()
    project.mkdir()
    adata = _single_cell(n_obs=100, n_vars=30)
    adata.write(store / "raw.h5ad")
    _write_linked_h5ad(store / "raw.h5ad", store / "linked.h5ad", obs=adata.obs, var=adata.var, uns={})
    try:
        (project / "linked.h5ad").symlink_to(store / "linked.h5ad")
    except OSError:  # pragma: no cover - Windows without the right to make symlinks
        pytest.skip("symlinks cannot be made here")
    reached = adata
    if raw_beside == "the symlink":
        reached = _single_cell(n_obs=100, n_vars=30, seed=1)
        reached.write(project / "raw.h5ad")
    compress_h5ad(project / "linked.h5ad", archive / "linked.gz.h5ad")
    result = ad.read_h5ad(archive / "linked.gz.h5ad")
    assert (result.X != reached.X).nnz == 0
    assert (result.layers["counts"] != reached.layers["counts"]).nnz == 0
    if raw_beside == "the symlink":
        # A copy linked to the file beside the symlink's target fails the check.
        wrong = archive / "wrong.h5ad"
        shutil.copyfile(archive / "linked.gz.h5ad", wrong)
        with h5py.File(wrong, "r+") as f:
            del f["X"]
            f["X"] = h5py.ExternalLink("../store/raw.h5ad", "/X")
        with h5py.File(project / "linked.h5ad", "r") as fs, h5py.File(wrong, "r") as fd:
            with pytest.raises(ValueError, match="/X: external link target differs"):
                _h5codec.verify_tree(fs, fd)


def test_a_chain_of_links_is_relinked_to_the_object_it_ends_at(tmp_path, monkeypatch):
    """a:/foo links to b:/bar, itself a link to r:/baz; r also holds a
    different /bar. The copy links to r:/baz, which it reads, not to the
    first link's path in the last file; and the check compares the objects
    the links read, so a copy reading r:/bar fails it."""
    monkeypatch.chdir(tmp_path)
    for folder in ("a", "b", "r", "out"):
        (tmp_path / folder).mkdir()
    with h5py.File("r/r.h5", "w") as f:
        f["baz"] = np.arange(5)
        f["bar"] = np.arange(5) * 100
    with h5py.File("b/b.h5", "w") as f:
        f["bar"] = h5py.ExternalLink("../r/r.h5", "/baz")
    with h5py.File("a/a.h5", "w") as f:
        f["foo"] = h5py.ExternalLink("../b/b.h5", "/bar")
        f["absolute"] = h5py.ExternalLink(str(tmp_path / "b" / "b.h5"), "/bar")
    compress_h5ad("a/a.h5", "out/a.h5")
    with h5py.File("out/a.h5", "r") as f:
        link = f.get("foo", getlink=True)
        assert (link.filename, link.path) == ("../r/r.h5", "/baz")
        np.testing.assert_array_equal(f["foo"][()], np.arange(5))
        # an absolute link stays absolute, so the copy reads it wherever it moves
        link = f.get("absolute", getlink=True)
        assert (link.filename, link.path) == (Path(os.path.realpath("r/r.h5")).as_posix(), "/baz")
    with h5py.File("out/a.h5", "r+") as f:
        del f["foo"]
        f["foo"] = h5py.ExternalLink("../r/r.h5", "/bar")
    with h5py.File("a/a.h5", "r") as fs, h5py.File("out/a.h5", "r") as fd:
        with pytest.raises(ValueError, match="/foo: external link target differs"):
            _h5codec.verify_tree(fs, fd)


def test_a_link_through_a_symlink_names_the_file_it_reads(tmp_path, monkeypatch):
    """A file linked through a symlink is linked, in the copy, by the file
    the symlink points to, relatively or, by an absolute link, absolutely:
    repointing the symlink to another version later does not change what
    the copy reads."""
    monkeypatch.chdir(tmp_path)
    for folder in ("store", "data", "linked", "archive"):
        (tmp_path / folder).mkdir()
    for version, values in (("v1", np.arange(4)), ("v2", np.arange(4) * 10)):
        with h5py.File(f"store/{version}.h5", "w") as f:
            f["x"] = values
    try:
        (tmp_path / "data" / "raw.h5").symlink_to(tmp_path / "store" / "v1.h5")
    except OSError:  # pragma: no cover - Windows without the right to make symlinks
        pytest.skip("symlinks cannot be made here")
    with h5py.File("linked/l.h5", "w") as f:
        f["x"] = h5py.ExternalLink("../data/raw.h5", "/x")
        f["absolute"] = h5py.ExternalLink(str(tmp_path / "data" / "raw.h5"), "/x")
    compress_h5ad("linked/l.h5", "archive/l.h5")
    with h5py.File("archive/l.h5", "r") as f:
        assert f.get("x", getlink=True).filename == "../store/v1.h5"
        assert f.get("absolute", getlink=True).filename == Path(os.path.realpath(tmp_path / "store" / "v1.h5")).as_posix()
    (tmp_path / "data" / "raw.h5").unlink()
    (tmp_path / "data" / "raw.h5").symlink_to(tmp_path / "store" / "v2.h5")
    with h5py.File("archive/l.h5", "r") as f:
        np.testing.assert_array_equal(f["x"][()], np.arange(4))
        np.testing.assert_array_equal(f["absolute"][()], np.arange(4))


def test_a_chain_through_a_soft_link_is_relinked_to_the_object_it_ends_at(tmp_path, monkeypatch):
    """b:/s is a soft link to /grp/x, where /grp is a link to r:/g: HDF5
    names the object a:/viasoft reaches "/s", the soft link's path in b, not
    one in r. The copy links to r:/g/x, which it reads, and passes the check."""
    monkeypatch.chdir(tmp_path)
    for folder in ("a", "b", "r", "out"):
        (tmp_path / folder).mkdir()
    with h5py.File("r/r.h5", "w") as f:
        f.create_group("g")["x"] = np.arange(3)
    with h5py.File("b/b.h5", "w") as f:
        f["grp"] = h5py.ExternalLink("../r/r.h5", "/g")
        f["s"] = h5py.SoftLink("/grp/x")
    with h5py.File("a/a.h5", "w") as f:
        f["viasoft"] = h5py.ExternalLink("../b/b.h5", "/s")
    compress_h5ad("a/a.h5", "out/a.h5")
    with h5py.File("out/a.h5", "r") as f:
        link = f.get("viasoft", getlink=True)
        assert (link.filename, link.path) == ("../r/r.h5", "/g/x")
        np.testing.assert_array_equal(f["viasoft"][()], np.arange(3))


def test_a_linked_file_compressed_into_another_folder_still_reaches_its_source(tmp_path, monkeypatch):
    """A standardized file links its matrices into its source by a name
    relative to its own folder: written to another folder, each link is
    renamed to reach the same file from there; beside the source, the links
    are kept as they are."""
    from crispyx.io.convert import _write_linked_h5ad

    monkeypatch.chdir(tmp_path)  # HDF5 also looks from the working directory: it must not rescue a broken link
    adata = _single_cell(n_obs=200, n_vars=50)
    source = tmp_path / "data" / "raw.h5ad"
    source.parent.mkdir()
    adata.write(source)
    linked = tmp_path / "data" / "linked.h5ad"
    _write_linked_h5ad(source, linked, obs=adata.obs, var=adata.var, uns={})
    archived, beside = tmp_path / "archive" / "linked.gz.h5ad", tmp_path / "data" / "linked.gz.h5ad"
    compress_h5ad(linked, archived)
    compress_h5ad(linked, beside)
    with h5py.File(archived, "r") as a, h5py.File(beside, "r") as b:
        assert a.get("X", getlink=True).filename == "../data/raw.h5ad"
        assert a["layers"].get("counts", getlink=True).filename == "../data/raw.h5ad"
        assert b.get("X", getlink=True).filename == "raw.h5ad"
    for path in (archived, beside):
        result = ad.read_h5ad(path)
        assert (result.X != adata.X).nnz == 0
        assert (result.layers["counts"] != adata.layers["counts"]).nnz == 0


def test_rejects_bad_arguments(tmp_path):
    src = tmp_path / "sc.h5ad"
    _single_cell(n_obs=100).write(src)
    with pytest.raises(ValueError):
        compress_h5ad(src, tmp_path / "o.h5ad", level=0)
    with pytest.raises(ValueError):
        compress_h5ad(src, tmp_path / "o.h5ad", n_jobs=0)
    with pytest.raises(FileNotFoundError):
        compress_h5ad(tmp_path / "missing.h5ad", tmp_path / "o.h5ad")


# ---------------------------------------------------------------------------
# Streaming reads of compressed files (threaded decode in iter_matrix_chunks)
# ---------------------------------------------------------------------------


def _blocks(path, *, axis, chunk_size, layer=None):
    from crispyx.io.backed import read_backed
    from crispyx.io.stream import iter_matrix_chunks

    backed = read_backed(path)
    try:
        matrix = backed.layers[layer] if layer else None
        return [
            block
            for _slc, block in iter_matrix_chunks(
                backed, axis=axis, chunk_size=chunk_size, convert_to_dense=False,
                matrix=matrix, warn_slow_axis=False,
            )
        ]
    finally:
        backed.file.close()


def _assert_same_blocks(expected, actual):
    assert len(expected) == len(actual)
    for a, b in zip(expected, actual):
        assert type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape
        if sp.issparse(a):
            for attr in ("data", "indices", "indptr"):
                x, y = getattr(a, attr), getattr(b, attr)
                assert x.dtype == y.dtype and np.array_equal(x, y)
        else:
            assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize(
    "fmt, axis",
    [("csr", 0), ("csc", 1), ("dense", 0)],
)
def test_streaming_a_compressed_file_yields_identical_blocks(tmp_path, monkeypatch, fmt, axis):
    # 4 KiB codec chunks: the 400 x 120 matrix spans several of them, so blocks
    # of 97 straddle chunk boundaries and a block of 4096 covers them all.
    monkeypatch.setattr(_h5codec, "CHUNK_BYTES", 4096)
    adata = _single_cell(n_obs=400, n_vars=120)
    if fmt == "csc":
        adata.X = sp.csc_matrix(adata.X)
    elif fmt == "dense":
        adata.X = adata.X.toarray()
    src, dst = tmp_path / "raw.h5ad", tmp_path / "gz.h5ad"
    adata.write(src)
    compress_h5ad(src, dst)
    with h5py.File(dst, "r") as f:
        stored = f["X"] if fmt == "dense" else f["X/data"]
        assert stored.shape[0] > 2 * stored.chunks[0]  # several codec chunks
    for chunk_size in (1, 97, 4096):
        _assert_same_blocks(
            _blocks(src, axis=axis, chunk_size=chunk_size),
            _blocks(dst, axis=axis, chunk_size=chunk_size),
        )


def test_streaming_a_compressed_layer_and_deflate_only_file(tmp_path, sc_pair):
    """Public .h5ad files are often written by anndata with gzip but no
    shuffle; that pipeline is decoded in parallel too."""
    src, gz = sc_pair.src, tmp_path / "anndata_gzip.h5ad"
    sc_pair.adata.write(gz, compression="gzip")
    with h5py.File(gz, "r") as f:
        assert f["X/data"].compression == "gzip" and not f["X/data"].shuffle
        assert _h5codec.deflate_shuffle(f["X/data"]) is False
    _assert_same_blocks(_blocks(src, axis=0, chunk_size=300), _blocks(gz, axis=0, chunk_size=300))
    _assert_same_blocks(
        _blocks(src, axis=0, chunk_size=300, layer="counts"),
        _blocks(gz, axis=0, chunk_size=300, layer="counts"),
    )


def test_decoder_falls_back_for_unwritten_chunks(tmp_path):
    path = tmp_path / "partial.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "d", shape=(1000, 50), dtype=np.float64, chunks=(100, 50),
            compression="gzip", shuffle=True, fillvalue=np.nan,
        )
        ds[:300] = np.arange(300 * 50, dtype=np.float64).reshape(300, 50)  # chunks 3.. never written
    with h5py.File(path, "r") as f:
        ds = f["d"]
        assert _h5codec.supports_parallel_read(ds)
        for start, stop in ((0, 250), (250, 450), (990, 1000), (0, 1000)):
            assert np.array_equal(_h5codec.read_rows(ds, start, stop), ds[start:stop], equal_nan=True)


def test_uncompressed_sparse_files_are_sliced_directly(tmp_path):
    from crispyx.io.backed import read_backed
    from crispyx.io.stream import _decoded_block_reader

    path = tmp_path / "raw.h5ad"
    _single_cell(n_obs=500).write(path)
    backed = read_backed(path)
    try:
        read_block = _decoded_block_reader(backed.X, "csr", 0, backed.n_obs, backed.n_vars)
        assert read_block is not None
        for start, stop in ((0, 1), (0, 128), (120, 377), (499, 500)):
            expected = backed.X[start:stop]
            block = read_block(start, stop)
            assert type(block) is type(expected)
            assert (block != expected).nnz == 0
        assert _decoded_block_reader(backed.X, "csr", 1, backed.n_obs, backed.n_vars) is None
    finally:
        backed.file.close()


def test_named_datatypes_are_copied(tmp_path):
    src, dst = tmp_path / "typed.h5", tmp_path / "typed.gz.h5"
    with h5py.File(src, "w") as f:
        f["committed"] = np.dtype([("a", "<i4"), ("b", "<f8")])
        f["committed"].attrs["note"] = "named type"
        f.create_dataset("values", data=np.arange(5000, dtype=np.float64))
    compress_h5ad(src, dst)  # verify=True compares the named type too
    with h5py.File(dst, "r") as f:
        assert isinstance(f["committed"], h5py.Datatype)
        assert f["committed"].dtype == np.dtype([("a", "<i4"), ("b", "<f8")])
        assert f["committed"].attrs["note"] == "named type"


def test_leftover_de_resume_directory_does_not_block_compression(tmp_path):
    # An interrupted DE run keeps its arrays in ".<name>.resume"; the
    # converters' own partial file must not collide with it.
    src, dst = tmp_path / "sc.h5ad", tmp_path / "res.h5ad"
    _single_cell(n_obs=100).write(src)
    resume_dir = tmp_path / ".res.h5ad.resume"
    resume_dir.mkdir()
    (resume_dir / "pvalue.dat").write_bytes(b"\0" * 8)
    compress_h5ad(src, dst)
    assert dst.exists() and (resume_dir / "pvalue.dat").exists()


def test_streaming_reads_share_one_decode_pool(tmp_path):
    path = tmp_path / "d.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=np.arange(20000.0).reshape(400, 50), chunks=(10, 50),
                         compression="gzip", shuffle=True)
    with h5py.File(path, "r") as f:
        _h5codec.read_rows(f["d"], 0, 400)
        pool = _h5codec._decode_pool
        assert np.array_equal(_h5codec.read_rows(f["d"], 5, 395), f["d"][5:395])
        assert _h5codec._decode_pool is pool


def test_decode_threads_respect_omp_num_threads(monkeypatch):
    # joblib sets OMP_NUM_THREADS in its workers to split the CPUs among them.
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert _h5codec._decode_thread_count() == min(2, _h5codec.joblib.cpu_count())
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert _h5codec._decode_thread_count() == min(32, _h5codec.joblib.cpu_count())
