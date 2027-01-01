"""``rank_genes_groups``, Scanpy's entry to the DE tests, and the table of
those tests that it, ``estimate_disk_usage`` and the result reader share."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import anndata as ad

from .._core.grouping import REST, resolve_group_reference_aliases
from ..io.backed import AnnData
from .logreg import logreg_test
from .nb_glm import _estimate_shape_for_nb_glm_test, nb_glm_test
from .nb_offset import _estimate_shape_for_nb_offset_test, nb_offset_test
from .result import RankGenesGroupsResult, _result_keys
from .t_test import _estimate_shape_for_t_test, t_test
from .wilcoxon import _estimate_shape_for_wilcoxon_test, wilcoxon_test


@dataclass(frozen=True)
class Method:
    """A DE test, as the package looks it up by name."""

    #: The test.
    function: Callable[..., RankGenesGroupsResult]
    #: Where each field of its result lives in the h5ad (see ``_result_keys``).
    keys: Mapping[str, str | None]
    #: ``estimate_disk_usage``'s resolver; ``None`` for a test that writes no
    #: more than its result and so warns about no disk.
    estimate: Callable[..., dict[str, float]] | None = None
    #: Its names in ``rank_genes_groups(method=...)``, the first shown in
    #: messages; empty when it is not offered there.
    names: tuple[str, ...] = ()
    #: Whether it takes ``reference="rest"``.
    rest: bool = False


#: The DE tests, by the name their result stores (``uns["method"]``). A new
#: test is one entry here.
METHODS: dict[str, Method] = {
    "wilcoxon": Method(
        wilcoxon_test, _result_keys(effect="auc", u_statistics=True), _estimate_shape_for_wilcoxon_test,
        names=("wilcoxon", "wilcox", "wilcoxon_test", "wilcox_test"), rest=True,
    ),
    "t_test": Method(
        t_test, _result_keys(effect="mean_difference"), _estimate_shape_for_t_test,
        names=("t-test", "ttest"), rest=True,
    ),
    "nb_glm": Method(
        nb_glm_test, _result_keys(effect="logfoldchanges"), _estimate_shape_for_nb_glm_test,
        names=("nb_glm", "nb_glm_test"),
    ),
    "nb_offset": Method(nb_offset_test, _result_keys(effect="logfoldchanges"), _estimate_shape_for_nb_offset_test),
    # the coefficients are the scores; no p-values (NaN layers)
    "logreg": Method(logreg_test, _result_keys(effect="statistics"), names=("logreg",), rest=True),
}


def _normalised(name: str) -> str:
    return name.lower().replace("_", "-")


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
        The control's label; ``reference`` is Scanpy's name for it. When
        neither is given, the control is inferred from the labels; ``logreg``
        takes ``"rest"`` instead, Scanpy's default. ``"rest"`` tests each
        perturbation against every other labelled cell (``wilcoxon``,
        ``t-test`` and ``logreg`` only).
    gene_name_column, perturbations, output_path, data_name, corr_method, verbose, memory_limit_gb, force
        As in the method's function (``logreg`` takes no ``corr_method``).
    **kwargs
        Any other parameter of the method's function, passed through; one
        it does not take raises :class:`TypeError`.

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
    offered = [entry for entry in METHODS.values() if entry.names]
    entry = next((e for e in offered if _normalised(method) in map(_normalised, e.names)), None)
    if entry is None:
        choices = [repr(e.names[0]) for e in offered]
        raise ValueError(
            f"Unsupported differential expression method: {method}. "
            f"Choose from {', '.join(choices[:-1])} or {choices[-1]}."
        )
    if control_label == REST and not entry.rest:
        choices = [repr(e.names[0]) for e in offered if e.rest]
        raise ValueError(
            f"reference='rest' is for method={', '.join(choices[:-1])} or {choices[-1]}; "
            f"{entry.names[0]!r} needs a control label"
        )
    parameters = inspect.signature(entry.function).parameters
    unexpected = sorted(set(kwargs) - set(parameters))
    if unexpected:
        raise TypeError(
            f"rank_genes_groups(method={method!r}): {entry.function.__name__} takes no {', '.join(unexpected)}"
        )
    if "corr_method" in parameters:
        kwargs["corr_method"] = corr_method
    # The control, when not given, is inferred by the DE function itself,
    # so this call records the same arguments as a direct one and reuses
    # (and is reused by) its result.
    return entry.function(
        data,
        perturbation_column=perturbation_column,
        control_label=control_label,
        gene_name_column=gene_name_column,
        perturbations=perturbations,
        output_path=output_path,
        data_name=data_name,
        verbose=verbose,
        memory_limit_gb=memory_limit_gb,
        force=force,
        **kwargs,
    ).result
