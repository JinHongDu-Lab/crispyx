"""Cells grouped by label: group codes, contiguous ranges, and per-group moments of a sparse block."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence

import numba as nb
import numpy as np
import pandas as pd
import scipy.sparse as sp


def _group_seed(random_state: int, key: tuple[str, ...]) -> np.random.SeedSequence:
    """Deterministic per-group seed, independent of dict/iteration order.

    Derives from a stable hash of ``key`` (``hashlib.blake2b``, not Python's
    randomized ``hash()``) so a given ``(random_state, key)`` pair always
    produces the same seed across processes and runs. Shared by any grouped
    sampling that needs one independent RNG stream per group (pseudo-bulk
    bootstrap, stratified subsampling).
    """
    digest = hashlib.blake2b(
        "\x1f".join(key).encode("utf-8"), digest_size=8
    ).digest()
    key_seed = int.from_bytes(digest, "little", signed=False)
    return np.random.SeedSequence(
        [int(random_state), key_seed & 0xFFFFFFFF, key_seed >> 32]
    )


def resolve_group_reference_aliases(
    *,
    perturbation_column: str | None,
    groupby: str | None,
    control_label: str | None,
    reference: str | None,
    fn_name: str,
) -> tuple[str, str | None]:
    """Resolve the Scanpy-style grouping and reference aliases.

    This is shared by differential-expression functions and generic grouped
    statistics so their public argument behavior and error messages stay in
    sync.
    """
    if groupby is not None and perturbation_column is not None:
        raise TypeError(
            f"{fn_name}() received both 'perturbation_column' and 'groupby'; "
            "they are aliases for the same parameter — pass only one."
        )
    if groupby is not None:
        perturbation_column = groupby
    if perturbation_column is None:
        raise TypeError(
            f"{fn_name}() requires either 'perturbation_column' or its alias 'groupby'."
        )

    if reference is not None and control_label is not None:
        raise TypeError(
            f"{fn_name}() received both 'control_label' and 'reference'; "
            "they are aliases for the same parameter — pass only one."
        )
    if reference is not None:
        control_label = reference
    return perturbation_column, control_label


def canonical_call_args(
    call_args: dict, *, perturbation_column: str, control_label: str | None,
) -> dict:
    """``call_args`` (a function's ``locals()`` at entry) with the grouping
    column and the control under their canonical names, as
    :func:`resolve_group_reference_aliases` resolved them, so a call made
    through ``groupby``/``reference`` fingerprints the same as one made
    through ``perturbation_column``/``control_label``."""
    args = {k: v for k, v in call_args.items() if k not in ("groupby", "reference")}
    return {**args, "perturbation_column": perturbation_column, "control_label": control_label}


# Cells with a missing label carry this, which no real group can be named, so
# they fall into no comparison (``str(NaN)`` would make a group named "nan").
# In memory only: an HDF5 string cannot hold its NUL.
UNLABELLED = "\0unlabelled"

# The reference that compares each group with every other labelled cell
# (Scanpy's ``reference="rest"``), in place of a control label.
REST = "rest"


def cell_labels(obs: pd.DataFrame, labels: str | pd.Series) -> tuple[pd.Series, str]:
    """Each cell's value, in ``obs`` order (NaN = the cell is not used), and its
    name: ``labels`` is an ``obs`` column, or a ``pd.Series`` indexed by cell
    (``obs_names``), which leaves the file untouched."""
    names = pd.Index(obs.index).astype(str)
    if isinstance(labels, pd.Series):
        series = labels.set_axis(labels.index.astype(str))
        if not series.index.is_unique:
            raise ValueError("A labels Series must be indexed by cell, each cell once.")
        absent = names[~names.isin(series.index)]
        if len(absent):
            raise ValueError(
                f"The labels Series has no label for {len(absent)} of {len(names)} cells "
                f"(e.g. {absent[:3].tolist()}); index it by obs_names, with NaN for cells to leave out."
            )
        return series.reindex(names), str(labels.name or "perturbation")
    if labels not in obs.columns:
        raise KeyError(f"Column '{labels}' was not found in adata.obs. Available columns: {list(obs.columns)}")
    return obs[labels].set_axis(names), str(labels)


def label_strings(labels: pd.Series) -> np.ndarray:
    """Per-cell labels as strings, missing ones as :data:`UNLABELLED`, the
    same on pandas 2 and 3 (``astype(str)`` writes a missing label as "nan" on
    2 and keeps it on 3)."""
    return labels.astype(object).where(labels.notna(), UNLABELLED).astype(str).to_numpy()


def as_text(values: pd.Series) -> pd.Series:
    """``values`` as text with missing ones left missing, the same on pandas
    2 and 3: for values written to a file or shown, where
    :data:`UNLABELLED` cannot go."""
    return values.astype(str).where(values.notna())


def contiguous_ranges(labels: np.ndarray) -> dict[str, slice]:
    """Each label whose cells form one contiguous run of rows, as that run's
    ``slice``. Labels split over several runs are left out, so a file is
    sorted by ``labels`` exactly when every distinct label is a key.

    Derived from the labels rather than stored with the file: a map stored
    in ``uns`` is one HDF5 dataset per label, which every backed open reads
    (over a second for a genome-wide screen) and which can go stale."""
    codes, uniques = pd.factorize(np.asarray(labels), use_na_sentinel=False)
    if not codes.size:
        return {}
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    stops = np.r_[starts[1:], codes.size]
    run_codes = codes[starts]
    single = np.bincount(run_codes, minlength=len(uniques)) == 1
    return {
        str(uniques[code]): slice(int(start), int(stop))
        for code, start, stop in zip(run_codes, starts, stops)
        if single[code]
    }


@nb.njit(cache=True, nogil=True)
def _group_moments_csr(indptr, indices, data, codes, sums, sumsq, expr_counts, counts):
    """Add each group's per-gene sum and sum of squares (in float64), its
    count of non-zero values (not of zeros stored explicitly) and its cell
    count over CSR rows into the accumulators; row ``i`` is in group
    ``codes[i]``, ``-1`` rows left out.

    One pass over the stored entries whatever the row order, and each group
    summed in row order -- the same on a file sorted by group as unsorted."""
    for row in range(codes.shape[0]):
        code = codes[row]
        if code < 0:
            continue
        counts[code] += 1
        for entry in range(indptr[row], indptr[row + 1]):
            gene = indices[entry]
            value = np.float64(data[entry])
            sums[code, gene] += value
            sumsq[code, gene] += value * value
            expr_counts[code, gene] += value != 0


def _add_group_moments(
    block: sp.csr_matrix,
    codes: np.ndarray,
    sums: np.ndarray,
    sumsq: np.ndarray,
    expr_counts: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Add each group's per-gene sum, sum of squares and non-zero count,
    and its cell count, over the rows of ``block`` (group ``codes[i]`` for
    row ``i``; ``-1`` rows are left out) into the accumulators, in place.

    One pass over the block's stored entries in a numba kernel, where one
    mask scan and fancy index per group took ~3x longer on an unsorted
    chunk (thousands of groups in 4,096 rows)."""
    _group_moments_csr(
        block.indptr, block.indices, block.data, np.asarray(codes, dtype=np.int64),
        sums, sumsq, expr_counts, counts,
    )


def perturbation_candidates(labels: np.ndarray, control_label: str, perturbations: Iterable[str] | None) -> list[str]:
    """The perturbation groups a call computes: ``perturbations`` (as text), or every label of ``labels`` in order
    of appearance, less the control label and unlabelled cells. An empty selection gives none, so a caller that
    splits perturbations between calls needs no guard. A file with no group but the control, a selection naming
    only the control or unlabelled cells, or one naming a group more than once (a result has a row per group)
    raises."""
    if perturbations is None:
        candidates = [label for label in pd.Index(labels).unique().tolist() if label not in (control_label, UNLABELLED)]
        if not candidates:
            raise ValueError(f"No perturbation groups available: every cell is the control '{control_label}' or unlabelled")
        return candidates
    requested = [str(p) for p in perturbations]
    candidates = [p for p in requested if p not in (control_label, UNLABELLED)]
    if requested and not candidates:
        raise ValueError(
            f"No perturbation groups available: the requested perturbations {requested[:5]} are only the control "
            f"label '{control_label}' or unlabelled cells"
        )
    repeated = [label for label, times in Counter(candidates).items() if times > 1]
    if repeated:
        raise ValueError(
            f"perturbations names {repeated[:5]}{'...' if len(repeated) > 5 else ''} more than once: name each "
            "group once"
        )
    return candidates


def groupby_columns(groupby: str | Sequence[str] | None) -> list[str]:
    """``groupby`` as a list of obs column names, none empty, none repeated; ``None`` gives none."""
    if groupby is None:
        return []
    columns = [groupby] if isinstance(groupby, str) else [str(column) for column in groupby]
    if any(not column for column in columns):
        raise ValueError("groupby must contain only non-empty obs column names")
    if len(set(columns)) != len(columns):
        raise ValueError("groupby must not contain duplicate column names")
    return columns


def group_indicator(codes: np.ndarray, n_groups: int) -> sp.csr_matrix:
    """The ``n_groups x len(codes)`` 0/1 matrix whose row ``g`` marks the cells coded ``g`` (a cell coded -1 is in
    no row): ``group_indicator(codes, n_groups) @ block`` sums ``block``'s rows by group."""
    codes = np.asarray(codes)
    cells = np.flatnonzero(codes >= 0)
    return sp.csr_matrix((np.ones(cells.size), (codes[cells], cells)), shape=(n_groups, codes.size))
