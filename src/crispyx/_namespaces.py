"""The Scanpy-style namespaces ``cx.pp``, ``cx.pb``, ``cx.tl`` and ``cx.pl``,
and :func:`estimate_disk_usage`.

Each namespace entry is the function itself, so its signature, defaults and
docstring are written once, where the function is.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

from . import plotting as _plotting
from ._core.budget import DiskEstimate, assess_bytes
from .de import methods as _de
from .de import nb_offset as _nb_offset
from .de import overlap as _overlap
from .de import shrink as _shrink
from .effects import batch as _batch
from .effects import pseudobulk as _pseudobulk
from .effects import residual as _residual
from .io import convert as _convert
from .io import readers as _readers
from .io import subset as _subset
from .io.backed import AnnData, resolve_data_path, resolve_output_path
from .io.files import _scratch_root
from .preprocessing import embedding as _embedding
from .preprocessing import hvg as _hvg
from .preprocessing import multiplets as _multiplets
from .preprocessing import normalize as _normalize
from .preprocessing import qc as _qc
from .preprocessing import sample as _sample
from .singlecell import classify as _classify
from .singlecell import cnv as _cnv
from .singlecell import programs as _programs
from .singlecell import score as _score

_RESOLVERS: dict[str, Callable[..., dict[str, float]]] = {
    "compute_normalized_effects": _pseudobulk._estimate_shape_for_normalized_effects,
    "aggregate_pseudobulk": _pseudobulk._estimate_shape_for_aggregate_pseudobulk,
    "compute_pseudobulk_effects": _pseudobulk._estimate_shape_for_pseudobulk_effects,
    "residual_effects": _residual._estimate_shape_for_residual_effects,
    "shrink_lfc": _shrink._estimate_shape_for_shrink_lfc,
    **{m.function.__name__: m.estimate for m in _de.METHODS.values() if m.estimate is not None},
    "batch_process": _batch._estimate_shape_for_batch_process,
    "convert_to_csc": _convert._estimate_shape_for_conversion,
    "convert_to_csr": _convert._estimate_shape_for_conversion,
    "normalize_total_log1p": _convert._estimate_shape_for_normalize_total_log1p,
    "quality_control_summary": _qc._estimate_shape_for_quality_control_summary,
    "qc_summary": _qc._estimate_shape_for_quality_control_summary,
    "write_filtered_subset": _convert._estimate_shape_for_a_subset_of_the_input,
    "subsample": _convert._estimate_shape_for_a_subset_of_the_input,
    "downsample_counts": _convert._estimate_shape_for_thinned_counts,
    "recover_counts": _convert._estimate_shape_for_recovered_counts,
    "collapse_genes": _convert._estimate_shape_for_summed_genes,
    "sort_by_perturbation": _subset._estimate_shape_for_sort_by_perturbation,
    "compress_h5ad": _convert._estimate_shape_for_compress_h5ad,
    "read_10x_h5": _readers._estimate_shape_for_read_10x_h5,
    "read_mtx": _readers._estimate_shape_for_read_mtx,
    "read_10x_mtx": _readers._estimate_shape_for_read_10x_mtx,
    "concat_h5ad": _subset._estimate_shape_for_concat_h5ad,
    "pca": _embedding._estimate_shape_for_pca,
    "infercnv": _cnv._estimate_shape_for_infercnv,
    "copykat": _cnv._estimate_shape_for_copykat,
    "nmf_programs": _programs._estimate_shape_for_nmf_programs,
    "scrub_multiplets": _multiplets._estimate_shape_for_scrub_multiplets,
}

# Locations that live in the system temp directory rather than next to the
# output file, and those assessed at the folder of a path another keyword
# names. Anything not listed here is assessed against the output path.
_TEMPDIR_LOCATIONS = {"tempdir"}
_PATH_LOCATIONS = {"bulk_output": "bulk_output_path"}
#: The functions that fill their output in place, through a link at its path.
_FILLED_IN_PLACE = {"batch_process"}
#: The functions whose ``data`` is a list of files.
_READ_MANY = {"concat_h5ad"}


def estimate_disk_usage(
    func: str | Callable,
    data: str | Path | AnnData | Sequence[str | Path],
    **kwargs,
) -> dict[str, DiskEstimate]:
    """Estimate the disk space a crispyx function will need, before running it.

    This is a standalone, on-demand query -- separate from the automatic
    warning crispyx already emits from inside a real call when its own
    estimate looks tight. Resolvers read only cheap ``obs``/``uns`` metadata
    in backed mode to reproduce the group/batch counts the real function
    would compute in its own preamble; they never read ``X`` in full. The one
    exception is ``format_mismatch_policy="auto"`` (the default) on a source
    stored off the axis the function streams: deciding whether that call
    would write a temporary fast-axis copy means measuring the filesystem, so
    the query makes the same bounded 64 MB probe read of ``X`` the real call
    makes. The measurement is cached per file, so a call made later in the
    same process does not pay for it again and cannot resolve the decision
    differently than this query did.

    Also available as ``cx.tl.estimate_disk_usage`` for Scanpy-style
    namespace discovery (the same pattern as ``compute_overlap``, which is
    both top-level and under ``cx.tl``); the two are the same function and
    always agree.

    Parameters
    ----------
    func
        Either the function's name (e.g. ``"compute_normalized_effects"``,
        ``"t_test"``, ``"convert_to_csc"``) or the function object itself
        (e.g. ``crispyx.t_test``). Both are accepted: the string form is the
        primary interface, and accepting the callable too costs one
        ``getattr`` while removing a class of typo'd-string bugs. Every
        function that warns about disk space has an estimator except
        ``read_csv`` and ``read_text``, as a text table's non-zeros are known
        only once it is read; so do ``pca``, ``read_mtx``, ``read_10x_mtx``
        and ``concat_h5ad``. No estimate counts the temporary copy a function
        streams an in-memory AnnData from, which ``data`` cannot be.
    data
        What the function reads: a path to an h5ad file, or a backed/wrapped
        AnnData, as every other crispyx function's ``data`` parameter; for
        ``read_mtx``, ``read_10x_mtx`` and ``read_10x_h5`` the file or folder
        they read, and for ``concat_h5ad`` the list of its files.
    **kwargs
        The subset of the target function's keyword arguments that affect
        group/shape counts (e.g. ``perturbation_column``, ``control_label``,
        ``batch_column``, ``groupby``, ``perturbations``, ``min_cells``).
        ``format_mismatch_policy`` matters too, as do ``chunk_size`` and
        ``memory_limit_gb`` through it: those two set how many chunks the run
        streams, which is what decides whether it converts the source and so
        whether ``"scratch"`` appears at all. Pass the ones you will pass to
        the real call; omitted, they resolve the way the real call resolves
        them.
        Keywords that cannot change the estimate (``verbose``, ...) are
        accepted and ignored; ``n_jobs`` counts for ``residual_effects``
        alone, whose memory check counts each thread's arrays.

    Returns
    -------
    dict[str, DiskEstimate]
        Keyed by filesystem location -- ``"tempdir"`` for scratch files
        (accumulators too large for the memory budget; intermediate files
        such as ``cx.pb.effects``' profiles, CSC copies and QC's chunk
        cache) in ``$TMPDIR`` when it is on disk with room, else beside the
        output, the files a call places together in one scratch folder
        counted as one; ``"output"`` for the final result file (what a
        function writing into its input adds to it); ``"scratch"`` for a
        temporary file written beside the output: the fast-axis copy of a
        ``format_mismatch_policy="convert"`` call, ``pca``'s scores before
        they are copied in; and ``"bulk_output"`` for the profiles
        ``cx.pb.effects`` keeps at ``bulk_output_path``, assessed at that
        path's folder.
        Not every function uses all of them; a conversion function like
        ``convert_to_csc`` only has ``"output"``, and a call that writes
        nothing has none. ``"output"`` and
        ``"scratch"`` are assessed where the target function would write:
        pass the same ``output_path`` you will pass to it; without one, the
        source file's directory.

    Raises
    ------
    ValueError
        When ``func`` has no estimator, or a list of files is empty; and, as
        the call does, for many of the arguments the call refuses before
        writing anything, though not all: ``perturbations`` naming a group
        twice (the estimates of the DE tests, ``cx.pb.effects`` and
        ``cx.pb.normalized_effects``), ``covariates`` a covariate twice
        (``residual_effects``'), or a ``format_mismatch_policy`` it does not
        know, say.
    TypeError
        When ``data`` is a list for a function that reads one file, or one
        file for a function that reads several, or a keyword the call needs
        (``perturbation_column``, say) is missing.
    MemoryError
        As the call raises it before writing anything, from the estimates of
        ``wilcoxon_test``, ``cx.pb.aggregate``, ``cx.pb.effects``,
        ``cx.pb.normalized_effects``, ``residual_effects``,
        ``cx.tl.batch_process``, ``cx.pp.qc_summary`` and
        ``cx.pp.concat_h5ad``: when
        ``memory_limit_gb`` is within what the process held once crispyx was
        imported, or, for ``cx.pb.normalized_effects`` and
        ``residual_effects``, when their arrays do not fit in the memory
        budget.

    Examples
    --------
    >>> import crispyx as cx
    >>> cx.estimate_disk_usage(cx.pb.normalized_effects, "screen.h5ad", perturbation_column="perturbation")
    {'output': DiskEstimate(...)}
    """
    name = getattr(func, "__name__", func)
    try:
        resolver = _RESOLVERS[name]
    except KeyError:
        raise ValueError(
            f"No disk-usage estimator registered for {name!r}. Supported: "
            f"{sorted(_RESOLVERS)}"
        ) from None

    if isinstance(data, (list, tuple)) != (name in _READ_MANY):
        wanted = "a list of files" if name in _READ_MANY else "one file"
        raise TypeError(f"estimate_disk_usage: {name} reads {wanted}; received {type(data).__name__}")
    if name in _READ_MANY:
        if not data:
            raise ValueError(f"estimate_disk_usage: {name} needs at least one input file")
        path = [resolve_data_path(item) for item in data]
        first = path[0]
    else:
        path = first = resolve_data_path(data)
    required_by_location = resolver(path, **kwargs)
    # Same resolution the target functions apply to their own output (the
    # suffix only affects the filename, never the directory).
    output = resolve_output_path(
        first, suffix="estimate",
        output_path=kwargs.get("dst" if name == "compress_h5ad" else "output_path"),
        data_name=kwargs.get("data_name"),
    )
    output_parent = output.parent

    def place(location: str, required_bytes: float) -> Path:
        if location in _TEMPDIR_LOCATIONS:
            # where the call's scratch file would go (crispyx.io.files.scratch)
            return _scratch_root(required_bytes, output_parent)
        if location in _PATH_LOCATIONS:
            return Path(kwargs[_PATH_LOCATIONS[location]]).parent
        return output_parent

    def assess(location: str, required_bytes: float) -> DiskEstimate:
        if location == "output" and name in _FILLED_IN_PLACE and kwargs.get("output_path") is not None:
            # Measured where the run writes, through a link at its path, as its
            # own check measures; shown as the folder, as every output is.
            return replace(assess_bytes(required_bytes, output), path=output_parent)
        return assess_bytes(required_bytes, place(location, required_bytes))

    return {location: assess(location, required_bytes) for location, required_bytes in required_by_location.items()}


class _PreprocessingNamespace:
    """Scanpy-style preprocessing entry points (``cx.pp``)."""

    filter_cells = staticmethod(_qc.filter_cells_by_gene_count)
    filter_genes = staticmethod(_qc.filter_genes_by_cell_count)
    filter_perturbations = staticmethod(_qc.filter_perturbations_by_cell_count)
    subsample = staticmethod(_sample.subsample)
    qc_summary = staticmethod(_qc.qc_summary)
    compare_controls = staticmethod(_qc.compare_controls)
    control_guide_correlation = staticmethod(_qc.control_guide_correlation)
    assign_guides = staticmethod(_qc.assign_guides)
    calculate_qc_metrics = staticmethod(_qc.calculate_qc_metrics)
    mad_outliers = staticmethod(_qc.mad_outliers)
    scrublet = staticmethod(_qc.scrublet)
    scrub_multiplets = staticmethod(_multiplets.scrub_multiplets)
    check_data = staticmethod(_qc.check_perturbation_data)
    genomic_position_from_gtf = staticmethod(_cnv.genomic_position_from_gtf)
    convert_to_csc = staticmethod(_convert.convert_to_csc)
    convert_to_csr = staticmethod(_convert.convert_to_csr)
    normalize_total_log1p = staticmethod(_normalize.normalize_total_log1p)
    downsample_counts = staticmethod(_normalize.downsample_counts)
    recover_counts = staticmethod(_normalize.recover_counts)
    collapse_genes = staticmethod(_normalize.collapse_genes)
    concat_h5ad = staticmethod(_subset.concat_h5ad)
    highly_variable_genes = staticmethod(_hvg.highly_variable_genes)
    pca = staticmethod(_embedding.pca)
    neighbors = staticmethod(_embedding.neighbors)
    harmony_integrate = staticmethod(_embedding.harmony_integrate)


class _PseudobulkNamespace:
    """Pseudo-bulk estimators (``cx.pb``)."""

    aggregate = staticmethod(_pseudobulk.aggregate_pseudobulk)
    effects = staticmethod(_pseudobulk.compute_pseudobulk_effects)
    normalized_effects = staticmethod(_pseudobulk.compute_normalized_effects)


class _ToolsNamespace:
    """Differential expression and analysis tools (``cx.tl``)."""

    rank_genes_groups = staticmethod(_de.rank_genes_groups)
    nb_offset_test = staticmethod(_nb_offset.nb_offset_test)
    shrink_lfc = staticmethod(_shrink.shrink_lfc)
    shrink_lfc_arrays = staticmethod(_shrink.shrink_lfc_arrays)
    residual_effects = staticmethod(_residual.residual_effects)
    batch_process = staticmethod(_batch.batch_process)
    compute_overlap = staticmethod(_overlap.compute_overlap)
    estimate_disk_usage = staticmethod(estimate_disk_usage)
    umap = staticmethod(_embedding.umap)
    ingest = staticmethod(_embedding.ingest)
    leiden = staticmethod(_embedding.leiden)
    celltypist = staticmethod(_classify.celltypist)
    celltypist_refit = staticmethod(_classify.refit)
    score_genes = staticmethod(_score.score_genes)
    score_genes_cell_cycle = staticmethod(_score.score_genes_cell_cycle)
    nmf_programs = staticmethod(_programs.nmf_programs)
    meta_programs = staticmethod(_programs.meta_programs)
    infercnv = staticmethod(_cnv.infercnv)
    copykat = staticmethod(_cnv.copykat)
    cnv_summary = staticmethod(_cnv.cnv_summary)


class _PlottingNamespace:
    """Scanpy-style plotting entry points (``cx.pl``)."""

    rank_genes_groups = staticmethod(_plotting.rank_genes_groups)
    rank_genes_groups_df = staticmethod(_plotting.rank_genes_groups_df)
    materialize_rank_genes_groups = staticmethod(_plotting.materialize_rank_genes_groups)
    volcano = staticmethod(_plotting.plot_volcano)
    ma = staticmethod(_plotting.plot_ma)
    top_genes_bar = staticmethod(_plotting.plot_top_genes_bar)
    qc_perturbation_counts = staticmethod(_plotting.plot_qc_perturbation_counts)
    qc_summary = staticmethod(_plotting.plot_qc_summary)
    control_guide_correlation = staticmethod(_plotting.plot_control_guide_correlation)
    pca = staticmethod(_plotting.plot_pca)
    pca_variance_ratio = staticmethod(_plotting.plot_pca_variance_ratio)
    pca_loadings = staticmethod(_plotting.plot_pca_loadings)
    umap = staticmethod(_plotting.plot_umap)
    dotplot = staticmethod(_plotting.plot_dotplot)
    violin = staticmethod(_plotting.plot_violin)
    chromosome_heatmap = staticmethod(_plotting.plot_chromosome_heatmap)
    overlap_heatmap = staticmethod(_plotting.plot_overlap_heatmap)


__all__ = ["estimate_disk_usage"]
