"""Provenance stamped into crispyx outputs, and the check that reuses them.

Every output a later call may reuse instead of recomputing carries
``uns["crispyx"]``: the crispyx ``version`` that wrote it, the output ``kind``
and its layout ``schema``, and the ``fingerprint`` of the call that produced
it (a :func:`crispyx._checkpoint.run_fingerprint`, stored as JSON). An
existing output is reused only when its kind, schema and fingerprint all
match the call being made, so an edited input, a changed argument or a file
written by a crispyx with another layout is recomputed rather than returned
stale. The version is recorded, not compared: a new release with the same
layout reuses an old result.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import anndata as ad
import h5py

from ._checkpoint import fingerprint_difference, run_fingerprint

KEY = "crispyx"

#: Layout version of each output kind. Bump an entry whenever what that kind
#: stores on disk changes -- its layout, or the values a call writes into
#: it -- so existing files of the old layout are recomputed instead of being
#: read under the new one.
SCHEMAS = {
    # 2: all-tied Wilcoxon genes NaN; 3: Wilcoxon X is the AUC (was AUC - 0.5);
    # 4: nb_offset_test's stratum baselines, saturated NB fits converge;
    # 5: NB-GLM standard errors and dispersion means from the floored mean;
    # 6: one-vs-rest uns order by score, not its magnitude
    "de_result": 6,
    "pseudobulk": 2,  # 2: profiles named by group key, constant obs columns carried over
    "pseudobulk_effects": 1,
    "batch": 1,
    "sorted": 3,  # 2: no per-label row map in uns (read off obs); 3: layers, obsm, obsp, varm, varp kept
    "standardized": 1,
    "concat": 1,
    "residual_effects": 1,
    "text": 1,  # read_text / read_csv
    "mtx": 2,  # read_mtx / read_10x_mtx; 2: make_unique applies to gene IDs too
    "10x_h5": 1,  # read_10x_h5
}


def call_fingerprint(path: Path, call_args: dict, operational: frozenset, **extra) -> dict:
    """:func:`run_fingerprint` of a call: the source file, every argument in
    ``call_args`` (the function's ``locals()`` at entry) not listed as
    ``operational`` -- those decide how a call runs, not what it writes --
    and ``extra``."""
    params = {k: v for k, v in call_args.items() if k not in operational}
    return run_fingerprint(path, params=params, **extra)


def stamp(kind: str, fingerprint: dict) -> dict:
    """The ``uns["crispyx"]`` entry for an output of ``kind`` made by the
    call whose identity is ``fingerprint``."""
    from . import __version__

    return {
        "version": __version__,
        "kind": kind,
        "schema": SCHEMAS[kind],
        "fingerprint": json.dumps(fingerprint, sort_keys=True),
    }


def write_stamp(path: Path, provenance: dict) -> None:
    """Set ``uns["crispyx"]`` of the existing h5ad at ``path`` in place, for
    an output that is not written through anndata. The entry is encoded by
    anndata (into a scratch file) and copied across, so it reads back like
    one written with the rest of the file."""
    with tempfile.TemporaryDirectory(prefix="cx_stamp_") as tmpdir:
        donor = Path(tmpdir) / "stamp.h5ad"
        ad.AnnData(uns={KEY: provenance}).write(donor)
        with h5py.File(donor, "r") as src, h5py.File(path, "r+") as dest:
            uns = dest["uns"]
            if KEY in uns:
                del uns[KEY]
            src.copy(src[f"uns/{KEY}"], uns, name=KEY)


def _decode(value):
    if isinstance(value, bytes):
        return value.decode()
    if hasattr(value, "item"):
        return _decode(value.item())
    return value


def read_stamp(path: Path) -> dict | None:
    """``uns["crispyx"]`` of the h5ad at ``path``, or ``None`` if it has none
    (or cannot be opened)."""
    try:
        with h5py.File(path, "r") as handle:
            group = handle.get(f"uns/{KEY}")
            if not isinstance(group, h5py.Group):
                return None
            return {
                name: _decode(obj[()])
                for name, obj in group.items()
                if isinstance(obj, h5py.Dataset) and obj.shape == ()
            }
    except OSError:
        return None


def reuse_mismatch(path: Path, kind: str, fingerprint: dict) -> str | None:
    """Why the output at ``path`` cannot stand in for this call, or ``None``
    when it can.

    ``fingerprint`` must already be JSON-normalised, as
    :func:`~crispyx._checkpoint.run_fingerprint` returns it.
    """
    stored = read_stamp(path)
    if stored is None:
        return "it has no crispyx provenance (written by crispyx 0.1.6 or earlier, or not by crispyx)"
    if stored.get("kind") != kind or stored.get("schema") != SCHEMAS[kind]:
        return (
            f"it was written by crispyx {stored.get('version', '?')} as "
            f"{stored.get('kind', '?')} layout {stored.get('schema', '?')}; "
            f"this version writes {kind} layout {SCHEMAS[kind]}"
        )
    try:
        previous = json.loads(stored.get("fingerprint", ""))
    except (TypeError, json.JSONDecodeError):
        return "its recorded inputs cannot be read"
    if not isinstance(previous, dict):
        return "its recorded inputs cannot be read"
    return fingerprint_difference(previous, fingerprint)


def reusable(path: Path, kind: str, fingerprint: dict, verbose: int | bool) -> bool:
    """Whether the existing output at ``path`` was made by this call. Prints
    the reuse notice, or why an existing output is recomputed."""
    if not path.exists():
        return False
    reason = reuse_mismatch(path, kind, fingerprint)
    if int(verbose) >= 1:
        if reason is None:
            print(f"[cx] Loading existing result: {path}")
            print("[cx] Pass force=True to rerun the analysis.")
        else:
            print(f"[cx] Existing result at {path} is not reused: {reason}; rerunning.")
    return reason is None

