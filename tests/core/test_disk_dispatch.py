"""Tests for the disk-space estimation and warning utility (crispyx._core.budget)."""

from __future__ import annotations

import dataclasses
import shutil
import types
import warnings
from pathlib import Path

import pytest

from crispyx._core.budget import (
    DiskEstimate,
    _free_bytes_at,
    assess_bytes,
    estimate_bytes,
    estimate_sparse_output_bytes,
    warn_if_disk_space_low,
)

# ---------------------------------------------------------------------------
# estimate_bytes / estimate_sparse_output_bytes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "args, kwargs, expected",
    [
        ((100, 2000), dict(itemsize=8), 100 * 2000 * 8),
        ((10, 10), {}, 10 * 10 * 8),  # default itemsize is float64
        ((1000, 20000, 2), {}, 1000 * 20000 * 2 * 8),  # extra dims multiply
        ((100, 2000), dict(overhead=1.10), 100 * 2000 * 8 * 1.10),
        ((), {}, 8.0),  # empty dims: one element
    ],
    ids=["exact", "default-itemsize", "extra-dims", "overhead", "no-dims"],
)
def test_estimate_bytes(args, kwargs, expected):
    assert estimate_bytes(*args, **kwargs) == pytest.approx(expected)


@pytest.mark.parametrize(
    "nnz, kwargs, expected",
    [
        (1000, {}, 1000 * (4 + 4) * 1.10),
        (0, {}, 0.0),
        (100, dict(value_itemsize=8, index_itemsize=8, overhead=1.0), 100 * 16),
    ],
    ids=["defaults", "zero", "custom-itemsizes"],
)
def test_estimate_sparse_output_bytes(nnz, kwargs, expected):
    assert estimate_sparse_output_bytes(nnz, **kwargs) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# DiskEstimate / assess_bytes
# ---------------------------------------------------------------------------

class TestDiskEstimate:
    def test_sufficient_when_plenty_of_room(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=10**15, used=0, free=10**15),
        )
        estimate = assess_bytes(1e6, tmp_path)
        assert estimate.sufficient is True
        assert estimate.required_gb == pytest.approx(1e6 / 1e9)
        assert estimate.free_gb == pytest.approx(10**15 / 1e9)

    def test_insufficient_when_headroom_thin(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=100, used=95, free=5),
        )
        # required (4.9) exceeds 90% of the 5 bytes free (4.5).
        estimate = assess_bytes(4.9, tmp_path)
        assert estimate.sufficient is False

    def test_str_reports_verdict(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=10**15, used=0, free=10**15),
        )
        estimate = assess_bytes(1e6, tmp_path)
        assert "OK" in str(estimate)

    def test_walks_up_to_nearest_existing_ancestor(self, tmp_path, monkeypatch):
        # The target path itself doesn't exist yet (it's about to be
        # written); the free-space check must resolve to the nearest real
        # ancestor directory instead of raising.
        seen = {}

        def fake_disk_usage(p):
            seen["path"] = Path(p)
            return types.SimpleNamespace(total=10**15, used=0, free=10**15)

        monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)
        assess_bytes(1e6, tmp_path / "not_yet_written.h5ad")
        assert seen["path"] == tmp_path.resolve()

    def test_is_frozen_dataclass(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=10**15, used=0, free=10**15),
        )
        estimate = assess_bytes(1e6, tmp_path)
        with pytest.raises(dataclasses.FrozenInstanceError):
            estimate.required_bytes = 0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Cross-platform robustness: shutil.disk_usage (and path resolution) can
# fail in ways that are platform- or filesystem-specific -- an unreachable
# network mount, a permission error on a Windows junction, an ejected
# drive. These simulate that generically via OSError/PermissionError
# (a subclass of OSError) rather than relying on a real Windows/network
# environment, since the code path only branches on the exception type.
# ---------------------------------------------------------------------------

def _raising(exc: BaseException):
    """A callable that raises *exc* regardless of the arguments it's given.

    Used with ``monkeypatch.setattr`` to make ``shutil.disk_usage`` or
    ``Path.resolve`` fail on demand -- plain ``lambda``s can't contain a
    ``raise`` statement.
    """
    def _fn(*_args, **_kwargs):
        raise exc
    return _fn


@pytest.mark.parametrize("target", ["a file", "nothing", "a folder"])
def test_an_output_path_is_measured_at_the_folder_holding_it(tmp_path, monkeypatch, target):
    """A write replaces a link at its output path, to a file, a folder or
    nothing, writing in the link's folder, so that folder is measured; one
    that fills its output in place writes through the link."""
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    pointed = {"a file": there / "out.h5ad", "nothing": there / "gone.h5ad", "a folder": there}[target]
    if target == "a file":
        pointed.write_bytes(b"")
    link = here / "out.h5ad"
    try:
        link.symlink_to(pointed)
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")
    measured = []
    real_disk_usage = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda place: (measured.append(Path(place).resolve()), real_disk_usage(place))[1])
    assert warn_if_disk_space_low(1.0, link).path == link  # shown as given
    assert measured == [here.resolve()]
    measured.clear()  # filled in place, through the link, it is measured where the link points
    assert warn_if_disk_space_low(1.0, link, in_place=True).path == link
    assert measured == [pointed.resolve() if target == "a file" else there.resolve()]


def test_a_loop_of_links_in_an_output_path_does_not_raise(tmp_path):
    """Resolving through a loop of links raises RuntimeError before Python 3.13."""
    try:
        (tmp_path / "loop").symlink_to(tmp_path / "loop2")
        (tmp_path / "loop2").symlink_to(tmp_path / "loop")
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks cannot be made here")
    assert _free_bytes_at(tmp_path / "loop" / "out.h5ad") is not None
    assert warn_if_disk_space_low(1.0, tmp_path / "loop" / "out.h5ad").free_bytes is not None


class TestUnknownFreeSpace:
    def test_free_bytes_none_when_disk_usage_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage", _raising(PermissionError("network mount unavailable")),
        )
        estimate = assess_bytes(1e9, tmp_path)
        assert estimate.free_bytes is None
        assert estimate.free_gb is None

    def test_sufficient_fails_open_when_unknown(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage", _raising(OSError("disk_usage unavailable")),
        )
        estimate = assess_bytes(1e15, tmp_path)  # absurdly large; still "sufficient"
        assert estimate.sufficient is True

    def test_str_reports_unknown_rather_than_zero(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage", _raising(OSError("disk_usage unavailable")),
        )
        estimate = assess_bytes(1e9, tmp_path)
        assert "unknown" in str(estimate)
        assert "0.0 GB free" not in str(estimate)

    def test_path_resolution_failure_does_not_raise(self, tmp_path, monkeypatch):
        # A broken symlink or an inaccessible network mount can make
        # Path.resolve() itself raise; _safe_resolve falls back to the
        # unresolved (but already-absolute, from tmp_path) path, so the
        # free-space lookup can still succeed on the fallback -- the
        # invariant under test is simply that nothing raises.
        monkeypatch.setattr(Path, "resolve", _raising(OSError("broken symlink")))
        estimate = assess_bytes(1e9, tmp_path / "sub" / "file.h5ad")
        assert isinstance(estimate, DiskEstimate)

    def test_warn_if_disk_space_low_stays_silent_when_disk_usage_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage", _raising(OSError("disk_usage unavailable")),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # anndata sets pandas options that pandas 3.1 deprecates.
            warnings.filterwarnings("ignore", message=r"The '[\w.]+' option is deprecated")
            warn_if_disk_space_low(required_bytes=1e9, output_path=tmp_path)

    def test_warn_if_disk_space_low_still_flags_large_write_when_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage", _raising(OSError("disk_usage unavailable")),
        )
        with pytest.warns(UserWarning, match="approximately"):
            warn_if_disk_space_low(required_bytes=25 * 1e9, output_path=tmp_path)


# ---------------------------------------------------------------------------
# warn_if_disk_space_low
# ---------------------------------------------------------------------------

class TestWarnIfDiskSpaceLow:
    def test_warns_when_headroom_thin(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=100, used=95, free=5),
        )
        with pytest.warns(UserWarning, match="No space left on device|estimated disk usage"):
            warn_if_disk_space_low(required_bytes=4.9, output_path=tmp_path)

    def test_warns_for_large_output_even_with_headroom(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=10**15, used=0, free=10**15),
        )
        with pytest.warns(UserWarning, match="approximately"):
            warn_if_disk_space_low(required_bytes=25 * 1e9, output_path=tmp_path)

    def test_no_warning_when_plenty_of_room(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=10**15, used=0, free=10**15),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # anndata sets pandas options that pandas 3.1 deprecates.
            warnings.filterwarnings("ignore", message=r"The '[\w.]+' option is deprecated")
            warn_if_disk_space_low(required_bytes=1e6, output_path=tmp_path)

    def test_context_label_prefixes_message(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=100, used=95, free=5),
        )
        with pytest.warns(UserWarning, match="my_context: "):
            warn_if_disk_space_low(required_bytes=4.9, output_path=tmp_path, context="my_context")

    def test_insufficient_takes_priority_over_large_file(self, tmp_path, monkeypatch):
        # A tiny disk that is also "large" relative to what's free should
        # get the actionable "no space" message, not just "heads up".
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=1e9, used=0, free=1e9),
        )
        with pytest.warns(UserWarning, match="estimated disk usage"):
            warn_if_disk_space_low(required_bytes=25 * 1e9, output_path=tmp_path)

    def test_the_headroom_it_states_is_the_one_it_checks(self, tmp_path, monkeypatch):
        """A write that would leave less than a tenth of the free space
        warns, and says so; one that leaves a tenth does not. No parameter
        sets another threshold, or words the message apart from it."""
        monkeypatch.setattr(
            shutil, "disk_usage",
            lambda p: types.SimpleNamespace(total=100, used=0, free=100),
        )
        with pytest.warns(UserWarning, match="leaves less than 10% of the free space"):
            warn_if_disk_space_low(required_bytes=91, output_path=tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # anndata sets pandas options that pandas 3.1 deprecates.
            warnings.filterwarnings("ignore", message=r"The '[\w.]+' option is deprecated")
            warn_if_disk_space_low(required_bytes=90, output_path=tmp_path)
        for name in ("min_free_fraction", "large_file_gb"):
            with pytest.raises(TypeError, match=name):
                warn_if_disk_space_low(required_bytes=90, output_path=tmp_path, **{name: 0.5})
