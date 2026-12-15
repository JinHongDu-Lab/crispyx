"""``rank_genes_groups``: Scanpy's entry to the DE tests, by ``method``."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad

from .._core.grouping import REST, resolve_group_reference_aliases
from ..io.backed import AnnData
from .logreg import logreg_test
from .nb_glm import nb_glm_test
from .t_test import t_test
from .wilcoxon import wilcoxon_test


def rank_genes_groups(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    method: str = "wilcoxon",
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    output_path: str | Path | None = None,
    data_name: str | None = None,
    corr_method: str = "benjamini-hochberg",
    verbose: int | bool = True,
    memory_limit_gb: float | None = None,
    force: bool = False,
    **kwargs,
) -> AnnData:
    """Test each perturbation against the control by ``method``, under
    Scanpy's name (``cx.tl.rank_genes_groups``).

    Parameters
    ----------
    data
        Path to an h5ad file, or an AnnData.
    perturbation_column, groupby
        The ``obs`` column of perturbation labels; ``groupby`` is Scanpy's
        name for it. Give one.
    method
        ``"wilcoxon"`` (:func:`~crispyx.wilcoxon_test`), ``"t-test"`` (:func:`~crispyx.t_test`),
        ``"nb_glm"`` (:func:`~crispyx.nb_glm_test`) or ``"logreg"``
        (``logreg_test``). Case, ``_`` and ``-`` do not matter; ``wilcox``
        and ``ttest`` are accepted too.
    control_label, reference
        The control's label; ``reference`` is Scanpy's name for it. Inferred
        when neither is given. ``"rest"`` tests each perturbation against all
        other cells (``wilcoxon`` and ``t-test`` only).
    gene_name_column, perturbations, output_path, data_name, corr_method, verbose, memory_limit_gb, force
        As in the method's function (``logreg`` takes no ``corr_method``).
    **kwargs
        The method's own options, passed through: for ``wilcoxon``
        ``min_cells_expressed``, ``min_pct_ctrl``, ``min_pct_pert``,
        ``min_mean_ctrl``, ``min_mean_pert``, ``chunk_size``,
        ``tie_correct``, ``distribution``, ``checkpoint_interval``,
        ``resume``, ``batch_column`` and ``format_mismatch_policy``; see each
        function for its own. Another raises :class:`TypeError`.

    Returns
    -------
    AnnData
        The result file, backed (:class:`crispyx.AnnData`). The method's
        function returns the same file as a :class:`~crispyx.RankGenesGroupsResult`.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.pp.normalize_total_log1p("screen.h5ad", output_path="normalized.h5ad")
    >>> cx.tl.rank_genes_groups(
    ...     "normalized.h5ad", groupby="perturbation", reference="control", method="wilcoxon",
    ...     output_path="wilcoxon.h5ad",
    ... )
    >>> cx.pl.rank_genes_groups_df("wilcoxon.h5ad", group="AARS").head()
    """
    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column,
        groupby=groupby,
        control_label=control_label,
        reference=reference,
        fn_name="rank_genes_groups",
    )

    method_key = method.lower().replace("_", "-")
    method_map = {
        "wilcoxon": "wilcoxon",
        "wilcox": "wilcoxon",
        "wilcoxon-test": "wilcoxon",
        "wilcox-test": "wilcoxon",
        "t-test": "t_test",
        "ttest": "t_test",
        "nb-glm": "nb_glm",
        "nb-glm-test": "nb_glm",
        "logreg": "logreg",
    }
    normalised = method_map.get(method_key, method_key)
    if normalised == "nb_glm" and control_label == REST:
        raise ValueError("reference='rest' is for method='wilcoxon' and 't-test'; NB-GLM needs a control label")
    # The control, when not given, is inferred by the DE function itself,
    # so this call records the same arguments as a direct one and reuses
    # (and is reused by) its result.
    base_kwargs = dict(
        perturbation_column=perturbation_column,
        control_label=control_label,
        gene_name_column=gene_name_column,
        perturbations=perturbations,
        output_path=output_path,
        data_name=data_name,
        verbose=verbose,
        memory_limit_gb=memory_limit_gb,
        force=force,
    )

    if normalised == "wilcoxon":
        allowed = {
            "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl", "min_mean_pert", "chunk_size", "tie_correct", "distribution",
            "checkpoint_interval", "resume",
            "batch_column",
            "format_mismatch_policy",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for wilcoxon method: %s"
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = wilcoxon_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("Wilcoxon test did not produce an AnnData result.")
        return result.result

    if normalised == "nb_glm":
        allowed = {
            "covariates",
            "size_factor_method",
            "dispersion",
            "shrink_dispersion",
            "targets_per_fit",
            "max_iter",
            "min_mu",
            "tol",
            "poisson_init_iter",
            "min_cells_expressed",
            "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl",
            "min_mean_pert",
            "min_total_count",
            "chunk_size",
            "n_jobs",
            "checkpoint_interval", "resume",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for nb_glm method: %s"
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = nb_glm_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("NB-GLM test did not produce an AnnData result.")
        return result.result

    if normalised == "t_test":
        allowed = {
            "min_cells_expressed", "min_pct_ctrl", "min_pct_pert",
            "min_mean_ctrl", "min_mean_pert", "cell_chunk_size",
            "n_jobs",
            "checkpoint_interval", "resume",
        }
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                (
                    "Unexpected keyword arguments for t_test method: %s. "
                    "Supported options include cell_chunk_size (cells per chunk), "
                    "min_cells_expressed, and n_jobs; perturbation_chunk_size is not yet supported."
                )
                % ", ".join(sorted(unexpected))
            )
        method_kwargs = {key: kwargs[key] for key in allowed if key in kwargs}
        result = t_test(
            data,
            corr_method=corr_method,
            **base_kwargs,
            **method_kwargs,
        )
        if result.result is None:
            raise RuntimeError("t-test did not produce an AnnData result.")
        return result.result

    if normalised == "logreg":
        allowed = {"C", "max_iter", "tol", "chunk_size", "n_jobs"}
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                "Unexpected keyword arguments for logreg method: %s" % ", ".join(sorted(unexpected))
            )
        result = logreg_test(data, **base_kwargs, **{key: kwargs[key] for key in allowed if key in kwargs})
        if result.result is None:
            raise RuntimeError("logreg did not produce an AnnData result.")
        return result.result

    raise ValueError(
        f"Unsupported differential expression method: {method}. "
        "Choose from 'wilcoxon', 't-test', 'nb_glm' or 'logreg'."
    )
