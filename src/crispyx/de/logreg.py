"""Marker genes by logistic regression: Scanpy's ``rank_genes_groups(method="logreg")``."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd

from .._core import messages as _messages
from .._core.grouping import REST, perturbation_candidates, resolve_group_reference_aliases
from ..io.backed import AnnData, accepts_in_memory
from .driver import (
    _check_rest_labels,
    _checkpoint_fingerprint,
    _finish_result,
    _result_obs,
    _resumable_result,
    _start,
)
from .result import RankGenesGroupsResult


@accepts_in_memory
def logreg_test(
    data: str | Path | AnnData | ad.AnnData,
    *,
    perturbation_column: str | None = None,
    groupby: str | None = None,
    control_label: str | None = None,
    reference: str | None = None,
    gene_name_column: str | None = None,
    perturbations: Iterable[str] | None = None,
    C: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
    chunk_size: int | None = None,
    data_name: str | None = None,
    output_path: str | Path | None = None,
    n_jobs: int | None = None,
    verbose: int | bool = True,
    scanpy_format: bool = False,
    memory_limit_gb: float | None = None,
    force: bool = False,
) -> RankGenesGroupsResult:
    """Marker genes by logistic regression, as Scanpy's
    ``rank_genes_groups(method="logreg")`` (Ntranos et al., 2019): one
    multinomial model of the groups on the expression as it is (no scaling),
    each group's coefficients its genes' scores. Fitted by crispyx's
    CellTypist trainer on the sparse matrix in parallel (out of core when
    large): scikit-learn's L-BFGS objective, ``C`` and ``tol`` (Scanpy passes
    scikit-learn's defaults, ``max_iter=100``).

    ``reference="rest"`` (the default, Scanpy's) fits the groups against one
    another; a control label adds the control as one more class, and the
    groups are scored against it. There are no p-values (``pvalues`` and
    ``pvalues_adj`` are NaN, as Scanpy gives none); ``logfoldchanges``,
    ``pts`` and ``pts_rest`` are those of :func:`~crispyx.t_test`, from one
    more pass of the groups' sums: against the rest, every other labelled
    cell, those of groups left out of ``perturbations`` too, which the model
    is not fitted on. The other arguments are as for :func:`~crispyx.t_test`.

    Returns
    -------
    RankGenesGroupsResult
        ``statistics`` (and ``X``) the coefficients; genes without counts in
        the fitted cells score 0.
    """
    if perturbations is not None:
        perturbations = [str(p) for p in perturbations]
    call_args = dict(locals())  # for the result fingerprint, before any other local
    from .._core.grouping import _group_moments_csr
    from ..io.h5 import load_obs
    from .logistic import _expression, _row_chunks, _train

    perturbation_column, control_label = resolve_group_reference_aliases(
        perturbation_column=perturbation_column, groupby=groupby, control_label=control_label,
        reference=reference, fn_name="logreg_test",
    )
    if perturbation_column is None:
        raise ValueError("logreg_test: give the grouping column (perturbation_column or groupby)")
    control_label = REST if control_label is None else control_label
    rest = control_label == REST
    path, output_path, fingerprint, reused = _start(
        data, call_args, method="logreg", data_name=data_name, output_path=output_path,
        perturbation_column=perturbation_column, control_label=control_label, force=force, verbose=verbose,
    )
    if reused is not None:
        return reused

    obs = load_obs(path)
    if perturbation_column not in obs:
        raise ValueError(f"logreg_test: obs has no column {perturbation_column!r}")
    values = obs[perturbation_column]
    cells = np.where(values.isna().to_numpy(), None, values.astype(str).to_numpy()).astype(object)
    present = sorted({str(v) for v in cells if v is not None})
    if rest:
        _check_rest_labels(np.asarray(present, dtype=object))
    elif control_label not in present:
        raise ValueError(f"logreg_test: no cell of the control {control_label!r} in {perturbation_column!r}")
    groups = perturbation_candidates(np.asarray(present, dtype=object), control_label, perturbations)
    missing = sorted(set(groups) - set(present))
    if missing:
        raise ValueError(f"logreg_test: no cell of {missing[:5]} in {perturbation_column!r}")
    classes = groups + ([] if rest else [control_label])
    if len(classes) < 2:
        raise ValueError("logreg_test: a logistic regression needs two or more classes (groups and control)")
    fitted = np.where(np.isin(cells.astype(str), classes) & (cells != None), cells, None)  # noqa: E711
    model = _train(
        path, fitted, C=C, max_iter=max_iter, check_expression=False, multi_class="multinomial",
        sample_weight=None, mask_var=None, scale_cells="labelled", tol=tol, use_raw=False, layer=None,
        chunk_size=chunk_size, n_jobs=n_jobs, memory_limit_gb=memory_limit_gb, verbose=verbose,
        name="logreg_test", standardize=False,
    )

    # Each class's sums and stored values, in one pass. Against the rest, as
    # in t_test, the labelled cells of no class (groups left out of
    # perturbations) are a last row: part of every group's rest, though not
    # of the fit.
    code_of = {c: i for i, c in enumerate(classes)}
    other = len(classes) if rest else -1
    codes = np.array([-1 if c is None else code_of.get(c, other) for c in cells], dtype=np.int64)
    n_rows = len(classes) + int(rest)
    with _expression(path, use_raw=False, layer=None, name="logreg_test") as (matrix, _, var, _):
        n_vars = matrix.shape[1]
        sums, squares = np.zeros((n_rows, n_vars)), np.zeros((n_rows, n_vars))
        stored, counts = np.zeros((n_rows, n_vars), dtype=np.int64), np.zeros(n_rows, dtype=np.int64)
        for slc, block in _row_chunks(matrix, chunk_size, "group sums", verbose):
            _group_moments_csr(block.indptr, block.indices, block.data, codes[slc], sums, squares, stored, counts)
        gene_symbols = pd.Index(var[gene_name_column] if gene_name_column else var.index, dtype=object)
        gene_symbols = gene_symbols.where(gene_symbols.notna(), var.index).astype(str)  # none: its var_name
        var_index = pd.Index(var.index.astype(str))
    n = counts[: len(classes), None].astype(np.float64)
    mean, pts = sums[: len(classes)] / n, stored[: len(classes)] / n
    if rest:
        others = counts.sum() - counts[: len(classes), None]
        mean_ref = (sums.sum(axis=0) - sums[: len(classes)]) / np.maximum(others, 1)
        pts_ref = (stored.sum(axis=0) - stored[: len(classes)]) / np.maximum(others, 1)
    else:
        mean_ref, pts_ref = mean[-1:], pts[-1:]
    lfc = np.log2((np.expm1(mean) + 1e-9) / (np.expm1(mean_ref) + 1e-9))

    scores = np.zeros((len(classes), n_vars))
    coef = model.coef_[pd.Index(model.classes.astype(str)).get_indexer(classes)]  # its rows are in label order
    scores[:, var_index.get_indexer(model.genes.astype(str))] = coef  # genes without counts: 0
    rows = np.array([code_of[g] for g in groups])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_obs = _result_obs(groups, perturbation_column)
    result_var = pd.DataFrame({} if rest else {"pts_rest": pts_ref[0].astype(np.float32)},
                              index=pd.Index(gene_symbols))
    run = _resumable_result(
        output_path, output_path.with_suffix(".progress.json"), fingerprint=_checkpoint_fingerprint(fingerprint),
        resume=False, obs=result_obs, var=result_var,
        uns={"method": "logreg", "control_label": control_label, "perturbation_column": perturbation_column,
             "pvalue_correction": "benjamini-hochberg"},
        matrices={"X": np.float32, "layers/pvalue": np.float64, "layers/pvalue_adj": np.float64,
                  "layers/logfoldchanges": np.float32, "layers/pts": np.float32,
                  **({"layers/pts_rest": np.float32} if rest else {})},
    )
    run.file["X"][...] = scores[rows]
    run.file["layers/pvalue"][...] = np.full((len(groups), n_vars), np.nan)
    run.file["layers/logfoldchanges"][...] = lfc[rows].astype(np.float32)
    run.file["layers/pts"][...] = pts[rows].astype(np.float32)
    if rest:
        run.file["layers/pts_rest"][...] = pts_ref[rows].astype(np.float32)
    _messages.print_saving(verbose, "logreg_test", output_path)
    return _finish_result(
        run, output_path, obs=result_obs, method="logreg", corr_method="benjamini-hochberg",
        scanpy_format=scanpy_format, fingerprint=fingerprint,
    )
