"""The messages crispyx prints and warns with, and the byte counts in them."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .budget import DiskEstimate

#: Prefix of every scratch file and folder (:func:`crispyx.io.files.scratch`).
#: Dot-prefixed so it stays out of the way in an output directory, and
#: distinctive enough that the sweep of stale ones can only ever match
#: crispyx's own.
SCRATCH_PREFIX = ".cx_"
#: A scratch file's or folder's name, ".cx_{name}_{pid}-{host}_…": its
#: process and the host that issued that PID.
SCRATCH_NAME_PATTERN = rf"{re.escape(SCRATCH_PREFIX)}.+?_(\d+)-([0-9a-z]+)_"
_SCRATCH_NAME = re.compile(SCRATCH_NAME_PATTERN)


def in_scratch(path: str | Path) -> bool:
    """Whether ``path`` is a scratch file or folder, or lies in one: named as
    :func:`crispyx.io.files.scratch` names them, not merely starting with
    :data:`SCRATCH_PREFIX`, so a user's own ``.cx_runs`` folder is not one."""
    return any(_SCRATCH_NAME.match(part) for part in Path(path).parts)


def shown_path(path: str | Path) -> str:
    """A path as a message shows it: a scratch file or folder as one in the
    folder that holds it (its name carries the run's host), the temporary
    directory and the working directory by those names (their paths are
    particular to the machine and user), any other as the caller gave it."""
    path = Path(path)
    for depth, part in enumerate(path.parts):
        if _SCRATCH_NAME.match(part):
            return f"a scratch file in {shown_path(Path(*path.parts[:depth]))}"
    if path == Path(tempfile.gettempdir()):
        return "the temporary directory"
    return "the working directory" if path == Path(".") else str(path)


def format_bytes(n_bytes: float | None) -> str:
    """Render a byte count with a unit that keeps it readable.

    Every size the package reports -- a 50 MB subset's matrix as much as a
    40 GB screen's -- goes through here, so the message is informative at
    both ends instead of rounding a small file to ``0.0 GB``. Uses decimal
    units (1 GB = 1e9 bytes), matching :attr:`DiskEstimate.required_gb` and
    the free space ``shutil.disk_usage`` reports.
    """
    if n_bytes is None:
        return "unknown"
    value = float(n_bytes)
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(value) >= scale:
            return f"{value / scale:.1f} {unit}"
    return f"{value:.0f} B"


def vprint(verbose: int | bool, name: str, message: str, *, level: int = 1) -> None:
    """Print ``[cx] {name}: {message}`` when ``int(verbose) >= level``."""
    if int(verbose) >= level:
        print(f"[cx] {name}: {message}")


def print_reading(verbose: int | bool, name: str, path) -> None:
    """``vprint`` for the standard "about to read this file" announcement."""
    vprint(verbose, name, f"Reading {shown_path(path)}")


def print_saving(verbose: int | bool, name: str, path) -> None:
    """``vprint`` for the standard "about to write this file" announcement."""
    vprint(verbose, name, f"Saving → {shown_path(path)}")


def print_done(verbose: int | bool, name: str, message: str) -> None:
    """``vprint`` for the standard completion summary, e.g. shape counts."""
    vprint(verbose, name, f"Done  {message}")


def print_disk_estimate(verbose: int | bool, name: str, estimate: "DiskEstimate") -> None:
    """``vprint`` companion to ``warn_if_disk_space_low``, shown whether or
    not the warning fired -- the warning stays unconditional (safety-relevant),
    this line is the ``verbose``-gated confirmation of what was estimated.
    """
    required = format_bytes(estimate.required_bytes)
    if estimate.free_bytes is None:
        message = f"estimated disk usage: {required} (free space unknown)"
    else:
        message = (
            f"estimated disk usage: {required} "
            f"({format_bytes(estimate.free_bytes)} free)"
        )
    vprint(verbose, name, message)


#: Where crispyx's own frames come from; :func:`emit` skips past them.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__)) + os.sep  # crispyx/, above _core/


def emit(message: str, category: type[Warning] = UserWarning) -> None:
    """``warnings.warn`` attributed to the first frame outside crispyx -- the
    user's call -- however deep inside crispyx (helpers, decorators) it is
    raised, so no call site has to count frames for a ``stacklevel``."""
    level, frame = 1, sys._getframe()
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)


def warn(context: str, message: str, *, category: type[Warning] = UserWarning) -> None:
    """:func:`emit` with a ``"{context}: "`` prefix, the function's name.

    Warnings are never gated on ``verbose``: they signal something the
    caller should know about whatever the verbosity, as the disk-space
    warnings (:func:`~crispyx._core.budget.warn_if_disk_space_low`) do.
    """
    emit(f"{context}: {message}", category)


__all__ = [
    "vprint",
    "print_reading",
    "print_saving",
    "print_done",
    "print_disk_estimate",
    "emit",
    "warn",
]
