"""Overlap of the genes several DE results call significant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

# =============================================================================
# Overlap analysis utilities
# =============================================================================

@dataclass
class OverlapResult:
    """Pairwise overlap statistics between named sets.

    Attributes
    ----------
    count_matrix
        (n_sets × n_sets) DataFrame of pairwise intersection sizes.
    jaccard_matrix
        (n_sets × n_sets) DataFrame of Jaccard similarity coefficients.
    set_sizes
        Series of sizes for each input set.
    """

    count_matrix: pd.DataFrame
    jaccard_matrix: pd.DataFrame
    set_sizes: pd.Series


def compute_overlap(
    sets_dict: dict[str, "set | list"],
    *,
    metric: Literal["count", "jaccard", "both"] = "both",
) -> OverlapResult:
    """Compute pairwise overlap statistics between named sets.

    Parameters
    ----------
    sets_dict
        Mapping of name → set (or list, converted to set).
    metric
        Which matrices to populate: ``"count"``, ``"jaccard"``, or
        ``"both"`` (default).

    Returns
    -------
    OverlapResult
        Object with ``count_matrix``, ``jaccard_matrix``, and ``set_sizes``.

    Examples
    --------
    >>> import crispyx as cx
    >>> result = cx.tl.compute_overlap({
    ...     "dataset_A": {"BRCA1", "TP53", "EGFR"},
    ...     "dataset_B": {"TP53", "KRAS"},
    ... })
    >>> result.jaccard_matrix
    """
    names = list(sets_dict.keys())
    sets: dict[str, set] = {k: set(v) for k, v in sets_dict.items()}
    n = len(names)

    count_arr = np.zeros((n, n), dtype=np.int64)
    jaccard_arr = np.zeros((n, n), dtype=np.float64)

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            inter = len(sets[name_i] & sets[name_j])
            if metric in ("count", "both"):
                count_arr[i, j] = inter
            if metric in ("jaccard", "both"):
                union = len(sets[name_i] | sets[name_j])
                jaccard_arr[i, j] = inter / union if union > 0 else 0.0

    sizes = pd.Series({k: len(v) for k, v in sets.items()}, name="set_size")
    return OverlapResult(
        count_matrix=pd.DataFrame(count_arr, index=names, columns=names),
        jaccard_matrix=pd.DataFrame(jaccard_arr, index=names, columns=names),
        set_sizes=sizes,
    )
