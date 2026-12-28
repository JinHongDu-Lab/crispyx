"""Copy-number profiles inferred from expression along the genome, streamed:
infercnvpy's method (:func:`infercnvpy.tl.infercnv`), the gene positions it
needs, read from a GTF file, each group's mean profile per chromosome, and
CopyKAT's method (segmented profiles and aneuploid cells), written from its
publication."""

from __future__ import annotations

import csv
import re
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from typing import Iterator, Literal, Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset, write_elem

from .._core import messages as _messages
from .._core.budget import _EvictEvery, _releasing, _resolve_memory_limit_bytes, warn_if_disk_space_low
from .._core.checkpoint import _create_progress_context
from ..io.backed import (
    AnnData,
    _check_results_writable,
    _results_open_elsewhere,
    resolve_data_path,
    resolve_path_to_update,
)
from ..io.files import _kept_fresh, _sweep_stale_scratch_copies, partial_name, scratch
from ..io.h5 import (
    _close_wrappers_on,
    _h5_index_length,
    load_obs,
    load_var,
    write_obs_columns,
    write_obsm_to_h5ad,
    write_var_columns,
)
from ..io.readers import _append_sparse_block
from ..io.stream import _open_matrix, chunk_starts, iter_matrix_chunks, read_matrix_rows

#: GTF lines parsed per block.
_GTF_BLOCK_LINES = 200_000

_PRIMARY = [str(i) for i in range(1, 23)] + ["X", "Y"]
#: chr1..chr22, chrX, chrY under UCSC (``chr1``), Ensembl (``1``) and human
#: RefSeq (``NC_000001``, its version dropped; 23 is X, 24 Y) names.
_CHROMOSOME_NAMES = {
    alias: f"chr{name}" for i, name in enumerate(_PRIMARY, 1) for alias in (name, f"chr{name}", f"NC_{i:06d}")
}


def _primary_chromosomes(names: pd.Series) -> pd.Series:
    """``chr1`` ... ``chr22``, ``chrX``, ``chrY`` for each name; NA for any
    other sequence (scaffolds, alternate loci, the mitochondrion)."""
    return names.str.replace(r"^(NC_\d+)\.\d+$", r"\1", regex=True).map(_CHROMOSOME_NAMES)


def _gtf_genes(gtf_file: str | Path) -> pd.DataFrame:
    """The ``gene`` records of a GTF file (plain or compressed, by its
    suffix) on chr1-22, X and Y, read a block of lines at a time:
    ``chromosome`` (``chr1`` ...), ``start``, ``end``, ``gene_id`` and
    ``gene_name`` (RefSeq's ``gene`` attribute when there is no
    ``gene_name``; NA when a record has neither)."""
    # No comment character: it would also cut a record at a '#' inside an
    # attribute ("protein #2"). Header lines have one field, so no feature,
    # and the feature == "gene" filter drops them.
    reader = pd.read_csv(
        gtf_file, sep="\t", header=None, names=range(9), usecols=[0, 2, 3, 4, 8], dtype=str,
        quoting=csv.QUOTE_NONE, chunksize=_GTF_BLOCK_LINES,
    )
    parts = []
    for block in reader:
        block = block.set_axis(["chromosome", "feature", "start", "end", "attributes"], axis=1)
        block = block[block["feature"] == "gene"]
        chromosome = _primary_chromosomes(block["chromosome"])
        block = block[chromosome.notna()]
        attributes = block["attributes"]
        symbol = attributes.str.extract(r'(?:^|;)\s*gene_name "([^"]*)"', expand=False)
        parts.append(pd.DataFrame({
            "chromosome": chromosome[chromosome.notna()],
            "start": block["start"].astype(np.int64),
            "end": block["end"].astype(np.int64),
            "gene_id": attributes.str.extract(r'(?:^|;)\s*gene_id "([^"]*)"', expand=False),
            "gene_name": symbol.fillna(attributes.str.extract(r'(?:^|;)\s*gene "([^"]*)"', expand=False)),
        }))
    genes = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if genes.empty:
        raise ValueError(f"pp.genomic_position_from_gtf: {gtf_file} has no 'gene' records on chr1-22, X or Y "
                         "(UCSC's GTFs list only transcripts: use an Ensembl, GENCODE or NCBI RefSeq GTF)")
    return genes


def _unversioned(ids: pd.Index | pd.Series):
    """Ensembl IDs without their version (``ENSG00000223972.5`` and
    GENCODE's ``ENSG00000182378.14_PAR_Y`` are ``ENSG00000223972``,
    ``ENSG00000182378``); other IDs as they are."""
    return ids.str.replace(r"^(ENS[A-Z]*\d{11})\.\d+(?:_PAR_Y)?$", r"\1", regex=True)


def genomic_position_from_gtf(
    data: str | Path | AnnData | ad.AnnData,
    gtf_file: str | Path,
    *,
    gtf_gene_id: Literal["gene_id", "gene_name"] = "gene_name",
    adata_gene_id: str | None = None,
    inplace: bool = True,
    verbose: int | bool = True,
) -> pd.DataFrame | None:
    """Each gene's ``chromosome``, ``start`` and ``end`` from a GTF file, as
    :func:`infercnvpy.io.genomic_position_from_gtf` adds them to ``var``.

    The GTF's ``gene`` records are read a block of lines at a time (a
    GENCODE or RefSeq file need not fit in memory, and may be gzipped) and
    matched to ``var`` on ``gtf_gene_id``; only ``var`` is read from the
    h5ad file. Chromosomes are named ``chr1`` ... ``chr22``, ``chrX``,
    ``chrY`` whether the GTF names them so, ``1`` (Ensembl) or
    ``NC_000001.11`` (human RefSeq); genes on any other sequence (scaffolds,
    alternate loci, the mitochondrion) are left unplaced. A key on several
    records (a symbol on two loci, or both copies of a pseudoautosomal
    gene) takes the first, and how many there are is reported (infercnvpy
    leaves them all unplaced). Ensembl versions (``.12``) are ignored on
    both sides when matching IDs.

    Parameters
    ----------
    data
        Path to an h5ad file, or a crispyx AnnData / backed anndata.AnnData
        (``inplace=False`` only).
    gtf_file
        GTF annotation of the genome the counts were aligned to, with
        ``gene`` records (Ensembl, GENCODE or NCBI RefSeq; not UCSC's GTFs,
        which list only transcripts).
    gtf_gene_id
        GTF attribute matched to ``var``: ``"gene_name"`` (symbols; RefSeq's
        ``gene``) or ``"gene_id"`` (Ensembl IDs; RefSeq's are symbols).
    adata_gene_id
        ``var`` column matched to it; ``var_names`` when ``None``.
    inplace
        Write the three columns to the file's ``var`` and return ``None``;
        ``False`` returns them.
    verbose
        Print how many genes were placed.

    Returns
    -------
    pd.DataFrame or None
        ``chromosome``, ``start`` and ``end`` indexed like ``var`` (NA for a
        gene not placed), when ``inplace=False``.
    """
    name = "pp.genomic_position_from_gtf"
    path = resolve_path_to_update(data, "var") if inplace else resolve_data_path(data)
    _messages.print_reading(verbose, name, path)
    var = load_var(path)
    keys = pd.Index((var.index if adata_gene_id is None else var[adata_gene_id]).astype(str))
    genes = _gtf_genes(gtf_file)
    if gtf_gene_id == "gene_id":
        keys = _unversioned(keys)
        genes["gene_id"] = _unversioned(genes["gene_id"])
    genes = genes[genes[gtf_gene_id].notna()].drop_duplicates()
    repeated = genes[gtf_gene_id].duplicated(keep=False)
    if repeated.any():
        _messages.warn(name, f"{genes.loc[repeated, gtf_gene_id].nunique():,} {gtf_gene_id}s are on more than one "
                             "GTF record; each takes its first")
    placed = genes.drop_duplicates(gtf_gene_id).set_index(gtf_gene_id).reindex(keys)
    positions = pd.DataFrame({
        "chromosome": placed["chromosome"].to_numpy(dtype=object),
        "start": pd.array(placed["start"].to_numpy(), dtype="Int64"),
        "end": pd.array(placed["end"].to_numpy(), dtype="Int64"),
    }, index=var.index)
    n_placed = int(positions["chromosome"].notna().sum())
    if n_placed < len(var):
        _messages.warn(name, f"{len(var) - n_placed:,} of {len(var):,} genes have no position on chr1-22, X or Y "
                             f"in {gtf_file}")
    _messages.print_done(verbose, name, f"{n_placed:,}/{len(var):,} genes placed")
    if not inplace:
        return positions
    write_var_columns(path, positions)
    return None


def _natural_sort(values) -> list[str]:
    """``chr2`` before ``chr10``, as infercnvpy orders chromosomes."""
    def key(text):
        return [int(part) if part.isdigit() else part.lower() for part in re.split("([0-9]+)", text)]
    return sorted(values, key=key)


#: Cells in each partial sum of the reference means and of the spread. A
#: chunk is a whole number of them, so every sum adds the same numbers in the
#: same order whatever ``chunk_size``: the profiles do not change with it.
_SUM_ROWS = 256

#: The most bytes of profiles in one HDF5 chunk of the scratch file, whatever
#: the cells per chunk: HDF5 refuses a chunk of 4 GiB or more.
_STORE_CHUNK_BYTES = 2**30

#: Cells of the profiles read at a time by :func:`cnv_summary`.
_SUMMARY_ROWS = 2048


def _members(codes: np.ndarray, n_groups: int) -> sp.csr_matrix:
    """A groups x cells indicator of each cell's group (none when negative):
    its product with a block of cells is the groups' sums."""
    within = np.flatnonzero(codes >= 0)
    return sp.csr_matrix((np.ones(within.size), (codes[within], within)), shape=(n_groups, len(codes)))


def _windows(
    var: pd.DataFrame, window_size: int, step: int,
) -> tuple[np.ndarray, sp.csr_matrix, dict[str, int], pd.DataFrame]:
    """infercnvpy's running means as one sparse product. Returns the rows of
    ``var`` chromosome by chromosome in genomic order; a genes (in that order)
    x windows matrix of pyramid weights, each window ``window_size`` genes and
    every ``step``-th of a chromosome's windows kept (one flat window over a
    chromosome with no more genes than that); each chromosome's first window;
    and each window's chromosome, first and last gene, and the genomic span
    of its genes. Only chromosomes named ``chr*`` other than ``chrM`` are
    kept, as there."""
    chromosomes = _natural_sort([c for c in var["chromosome"].astype(str).unique() if c.startswith("chr") and c != "chrM"])
    if not chromosomes:
        raise ValueError("tl.infercnv: no gene is placed on a chromosome named 'chr*'")
    names = var.index.to_numpy(dtype=object)
    starts, ends = var["start"].to_numpy(dtype=np.int64), var["end"].to_numpy(dtype=np.int64)
    order, rows, cols, weights, tables, chr_pos = [], [], [], [], [], {}
    n_genes = n_windows = 0
    for chromosome in chromosomes:
        genes = var.index.get_indexer(var.loc[var["chromosome"] == chromosome].sort_values("start").index)
        order.append(genes)
        length = len(genes)
        if window_size < length:
            r = np.arange(1, window_size + 1)
            pyramid = np.minimum(r, r[::-1])
            members = np.arange(0, length - window_size + 1, step)[:, None] + np.arange(window_size)
            weight = np.broadcast_to(pyramid / pyramid.sum(), members.shape)
        else:
            members = np.arange(length)[None, :]
            weight = np.full(members.shape, 1.0 / length)
        rows.append(n_genes + members.ravel())
        cols.append(np.repeat(n_windows + np.arange(len(members)), members.shape[1]))
        weights.append(weight.ravel())
        first, last = genes[members[:, 0]], genes[members[:, -1]]
        tables.append(pd.DataFrame({
            "chromosome": chromosome, "first_gene": names[first], "last_gene": names[last],
            "start": starts[first], "end": ends[genes[members]].max(axis=1),
        }))
        chr_pos[chromosome] = n_windows
        n_genes += length
        n_windows += len(members)
    matrix = sp.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n_genes, n_windows),
    )
    return np.concatenate(order), matrix, chr_pos, pd.concat(tables, ignore_index=True)


def _estimate_shape_for_infercnv(
    path: Path, *, window_size: int = 100, step: int = 10, dynamic_threshold: float | None = 1.5,
    exclude_chromosomes: str | Sequence[str] | None = ("chrX", "chrY"), **_ignored,
) -> dict[str, float]:
    """The profiles, cells x windows in float32, written into the file (at
    most that, as the threshold zeroes some); with ``dynamic_threshold``
    they are also held in a scratch file before it ("tempdir")."""
    var = load_var(path)
    keep = var["chromosome"].notna()
    if exclude_chromosomes is not None:
        keep &= ~var["chromosome"].isin([exclude_chromosomes] if isinstance(exclude_chromosomes, str) else exclude_chromosomes)
    n_windows = len(_windows(var.loc[keep, ["chromosome", "start", "end"]], window_size, step)[3])
    with h5py.File(path, "r") as f:
        n_obs = _h5_index_length(f["obs"])
    size = 4.0 * n_obs * n_windows
    return {"output": size, **({"tempdir": size} if dynamic_threshold is not None else {})}


def _estimate_shape_for_copykat(path: Path, **_ignored) -> dict[str, float]:
    """The smoothed values of the genes kept, at most every gene placed on a
    chromosome, cells x genes in float32, in a scratch file ("tempdir")."""
    n_placed = int(load_var(path)["chromosome"].notna().sum())
    with h5py.File(path, "r") as f:
        n_obs = _h5_index_length(f["obs"])
    return {"tempdir": 4.0 * n_obs * n_placed}


def infercnv(
    data: str | Path | AnnData | ad.AnnData,
    *,
    reference_key: str | None = None,
    reference_cat: str | Sequence[str] | None = None,
    reference: np.ndarray | None = None,
    batch_key: str | None = None,
    holdout_key: str | None = None,
    min_reference_cells: int = 100,
    lfc_clip: float = 3,
    window_size: int = 100,
    step: int = 10,
    dynamic_threshold: float | None = 1.5,
    exclude_chromosomes: Sequence[str] | None = ("chrX", "chrY"),
    layer: str | None = None,
    key_added: str = "cnv",
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    inplace: bool = True,
    verbose: int | bool = True,
) -> tuple[dict, sp.csr_matrix] | None:
    """Copy-number profiles of cells from their expression along the genome:
    infercnvpy's method (:func:`infercnvpy.tl.infercnv`), streamed.

    Each cell's log-normalised expression less the reference cells' mean
    (between the lowest and highest reference group's mean when there are
    several, else 0) is clipped at ``lfc_clip``, averaged over windows of
    ``window_size`` genes in genomic order (pyramid weights, every
    ``step``-th window, each chromosome on its own), centred on the cell's
    median window, and values under ``dynamic_threshold`` standard
    deviations are set to 0. infercnvpy's arguments keep its defaults;
    ``batch_key``, ``holdout_key`` and ``min_reference_cells`` are crispyx's
    (infercnvpy takes a reference of any size).
    With ``batch_key`` each batch (e.g. a sample) is compared with its own
    reference cells and has its own threshold, as if run on its own; a
    reference group a batch lacks is left out of that batch's range.

    A reference cell is part of the mean it is compared with, so a group of
    reference cells is closer to 0 than any other unchanged group would be,
    and cannot tell how far one strays. With ``holdout_key`` (e.g. clusters,
    or guides) each reference cell is compared with the reference cells of
    its batch that have another value of it: a reference group's profiles
    are then those of an unchanged group left out of the reference, the null
    to read the other groups' against (:func:`cnv_summary`). The other
    cells are compared with the whole reference as before; their values
    change only through the threshold, taken over a batch's profiles.

    Memory holds a chunk of cells densely over the placed genes, never
    ``X``, which is read twice: for the reference means, then for the
    profiles, written with ``dynamic_threshold`` to a scratch file (4 bytes
    per cell and window; in the temporary directory when it is on disk with
    room, else beside the input) while their standard deviation is taken,
    and thresholded as they are read back. infercnvpy takes the standard
    deviation within each chunk of 5,000 cells, so its threshold, and which
    values it zeroes, change with ``chunksize`` and the order of the cells;
    crispyx takes it over all cells of a batch, and equals infercnvpy when
    every cell is in one of its chunks (on float32 data infercnvpy computes
    in float32 and crispyx in float64: values agree to about 1e-6, and a
    value that close to the threshold can be zeroed by one and not the
    other). The sums are taken over the same blocks of 256 cells whatever
    the chunk size, so the profiles are the same for any ``chunk_size`` or
    ``memory_limit_gb``. A CSC file is read whole for every chunk of cells:
    convert it first (:func:`crispyx.pp.convert_to_csr`). With ``inplace``,
    a file that could not be written (open elsewhere, read-only) is an error
    before the passes.

    Parameters
    ----------
    data
        Path to an h5ad file of log-normalised expression whose ``var`` has
        ``chromosome``, ``start`` and ``end``
        (:func:`~crispyx.pp.genomic_position_from_gtf`), or a crispyx AnnData /
        backed anndata.AnnData (``inplace=False`` only).
    reference_key, reference_cat
        ``obs`` column and its value(s) of the normal cells, given together;
        every cell's mean (of its batch) when both are ``None``.
    reference
        Reference expression instead, ``(n_vars,)`` or ``(groups, n_vars)``;
        not with ``batch_key``.
    batch_key
        ``obs`` column of the batches (e.g. ``"sample_id"``), each compared
        with its own reference cells, with its own threshold.
    holdout_key
        ``obs`` column grouping the reference cells (e.g. ``"leiden"``, or
        the guide column of non-targeting cells): each is compared with its
        batch's reference cells of the other groups. Memory holds a row of
        gene sums per group, batch and reference category.
    min_reference_cells
        A batch (all cells without ``batch_key``) with fewer reference cells
        is an error: the mean of a few cells puts their noise into every
        profile. So is a ``holdout_key`` group that leaves fewer to be
        compared with.
    lfc_clip
        Clip the differences from the reference at this value.
    window_size
        Genes in a window.
    step
        Keep every ``step``-th window.
    dynamic_threshold
        Set values within this many standard deviations (of all profiles of
        the batch) of 0 to 0; ``None`` keeps them.
    exclude_chromosomes
        Chromosome(s) left out (by default the sex chromosomes).
    layer
        Use ``layers[layer]`` instead of ``X``.
    key_added
        The profiles go to ``obsm["X_<key_added>"]`` (cells x windows, CSR);
        each chromosome's first window to ``uns[key_added]["chr_pos"]``, and
        each window's ``chromosome``, ``first_gene``, ``last_gene``,
        ``start`` and ``end`` (the span of its genes) to
        ``uns[key_added]["windows"]``.
    chunk_size
        Cells per chunk, rounded down to a multiple of 256 (at least 256);
        from ``memory_limit_gb`` when ``None``, which is an error when the
        memory cannot hold 256 cells.
    memory_limit_gb
        Memory limit of the process in GB; ``None`` uses the memory detected
        as available.
    inplace
        Write the result to the file; ``False`` returns it.
    verbose
        Print progress.

    Returns
    -------
    (uns, profiles) or None
        ``{"chr_pos": ..., "windows": ...}`` and the CSR profiles, when
        ``inplace=False``.
    """
    name = "tl.infercnv"
    path = resolve_path_to_update(data, "obsm") if inplace else resolve_data_path(data)
    _messages.print_reading(verbose, name, path)
    var = load_var(path)
    if var.index.has_duplicates:
        raise ValueError(f"{name}: var_names are not unique")
    missing = {"chromosome", "start", "end"} - set(var.columns)
    if missing:
        raise ValueError(f"{name}: var has no {sorted(missing)}: add the genes' positions "
                         "(pp.genomic_position_from_gtf)")
    if reference is not None and not (batch_key is None and reference_key is None and holdout_key is None):
        raise ValueError(f"{name}: pass reference, or reference_key / batch_key / holdout_key, not both")
    if (reference_key is None) != (reference_cat is None):
        raise ValueError(f"{name}: pass reference_key and reference_cat together (neither uses every cell's mean)")
    unplaced = var["chromosome"].isna()
    if unplaced.any():
        _messages.vprint(verbose, name, f"{int(unplaced.sum()):,} genes without a position are left out")
    keep = ~unplaced
    if exclude_chromosomes is not None:
        if isinstance(exclude_chromosomes, str):
            exclude_chromosomes = [exclude_chromosomes]
        keep &= ~var["chromosome"].isin(exclude_chromosomes)
    positioned = var.loc[keep, ["chromosome", "start", "end"]]
    if positioned[["start", "end"]].isna().any(axis=None):
        raise ValueError(f"{name}: genes with a chromosome but no start or end in var")
    order, smooth, chr_pos, windows = _windows(positioned, window_size, step)
    columns = np.flatnonzero(keep.to_numpy())[order]  # var positions, in genomic order
    smooth_t = smooth.T.tocsr()

    obs = load_obs(path)
    n_obs = len(obs)
    if n_obs == 0:
        raise ValueError(f"{name}: the file has no cells")
    if batch_key is None:
        batch, batches = np.zeros(n_obs, dtype=np.int64), pd.Index(["all cells"])
    else:
        if batch_key not in obs.columns:
            raise KeyError(f"{name}: obs has no column {batch_key!r}")
        batch, batches = pd.factorize(obs[batch_key])
        if (batch < 0).any():
            raise ValueError(f"{name}: obs[{batch_key!r}] has missing values")
    n_batches = len(batches)
    if holdout_key is not None and holdout_key not in obs.columns:
        raise KeyError(f"{name}: obs has no column {holdout_key!r}")

    partial = partial_name(path, f"X_{key_added}")
    alternative = "pass inplace=False to get them in memory"
    if inplace:  # before the passes, not after them
        _close_wrappers_on(path)
        _check_results_writable(path, partial, name, alternative)
        _sweep_stale_scratch_copies(path.parent, fn_name=name, verbose=verbose)
    cleanup = ExitStack()
    parts = []
    try:
        if inplace:  # the partial is touched while held, and removed once the touches stop
            cleanup.callback(partial.unlink, missing_ok=True)
            cleanup.enter_context(_kept_fresh(partial))
        key = "X" if layer is None else f"layers/{layer}"
        with h5py.File(path, "r") as handle:
            if key not in handle:
                raise KeyError(f"{name}: the file has no layer {layer!r}")
        with _open_matrix(path, key) as matrix:
            n_vars = matrix.shape[1]
            baseline, n_pieces = batch, 0  # each cell's reference: its batch's, or that without its held-out group
            if reference is None:
                if reference_key is None:
                    _messages.vprint(verbose, name, "reference: the mean of every cell (pass reference_key and "
                                                    "reference_cat to use normal cells)")
                    category, n_categories = np.zeros(n_obs, dtype=np.int64), 1
                else:
                    labels = obs[reference_key]
                    categories = list(np.atleast_1d(np.asarray(reference_cat, dtype=object)))
                    absent = [c for c in categories if not (labels == c).any()]
                    if absent:
                        raise ValueError(f"{name}: obs[{reference_key!r}] has no {absent}")
                    category = np.full(n_obs, -1, dtype=np.int64)
                    for k, value in enumerate(categories):
                        category[(labels == value).to_numpy()] = k
                    n_categories = len(categories)
                group = np.where(category >= 0, batch * n_categories + category, -1)
                counts = np.bincount(group[group >= 0], minlength=n_batches * n_categories).reshape(
                    n_batches, n_categories,
                )
                short = counts.sum(axis=1) < max(1, min_reference_cells)
                if short.any():
                    found = ", ".join(f"{b} ({n:,})" for b, n in zip(batches[short], counts.sum(axis=1)[short]))
                    raise ValueError(f"{name}: fewer than min_reference_cells={min_reference_cells} reference "
                                     f"cells in {found}")
                if holdout_key is not None:
                    # A held-out set is a batch's reference cells of one
                    # value; a piece of it, those of one reference category.
                    # Both are numbered in sorted order, a set's pieces together.
                    is_reference = group >= 0
                    value, values = pd.factorize(obs[holdout_key].to_numpy()[is_reference])
                    if (value < 0).any():
                        raise ValueError(f"{name}: obs[{holdout_key!r}] has missing values among the reference cells")
                    sets, set_of = np.unique(batch[is_reference] * len(values) + value, return_inverse=True)
                    pieces, piece_of = np.unique(set_of * n_categories + category[is_reference], return_inverse=True)
                    set_batch = sets // len(values)
                    piece_set, piece_category = pieces // n_categories, pieces % n_categories
                    left = counts[set_batch].astype(np.float64)  # reference cells left to a set, by category
                    left[piece_set, piece_category] -= np.bincount(piece_of, minlength=len(pieces))
                    few = left.sum(axis=1) < max(1, min_reference_cells)
                    if few.any():
                        found = ", ".join(
                            f"{b} without {v} ({int(n):,})" for b, v, n in
                            zip(batches[set_batch[few]], values[sets[few] % len(values)], left.sum(axis=1)[few])
                        )
                        raise ValueError(f"{name}: fewer than min_reference_cells={min_reference_cells} reference "
                                         f"cells left by holdout_key={holdout_key!r} in {found}")
                    baseline, piece = batch.copy(), np.full(n_obs, -1, dtype=np.int64)
                    baseline[is_reference], piece[is_reference] = n_batches + set_of, piece_of
                    n_pieces = len(pieces)
                    _messages.vprint(verbose, name, f"{len(sets):,} reference groups of obs[{holdout_key!r}] held out: "
                                                    "each is compared with the rest of its batch's reference")
            held_bytes = 8 * n_pieces * len(columns)
            if chunk_size is None:
                # The chunk densely over the placed genes, about four times
                # (the values, their differences, clipped, and the indexing),
                # in a quarter of the budget; the 256 cells the sums need in
                # all of it, beside the held-out groups' sums.
                budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
                per_cell = 32 * len(columns)
                if per_cell * _SUM_ROWS + held_bytes > budget:
                    beside = f" beside {held_bytes / 1e9:.2f} GB of sums for the held-out groups" if held_bytes else ""
                    raise MemoryError(
                        f"{name}: {_SUM_ROWS} cells over {len(columns):,} genes need about "
                        f"{per_cell * _SUM_ROWS / 1e9:.2f} GB{beside}, more than the {budget / 1e9:.2f} GB available: "
                        "raise memory_limit_gb, or pass chunk_size to run anyway",
                    )
                chunk_size = int(min(n_obs, 5000, max(1, 0.25 * (budget - held_bytes) // per_cell)))
            chunk_size = max(1, int(chunk_size) // _SUM_ROWS) * _SUM_ROWS

            def blocks(label):
                with _create_progress_context(-(-n_obs // chunk_size), label, verbose, unit="chunk") as bar:
                    for slc, block in iter_matrix_chunks(
                        None, axis=0, matrix=matrix, chunk_size=chunk_size, convert_to_dense=False,
                    ):
                        bar.update(1)
                        block = block[:, columns]
                        yield slc, (block.toarray() if sp.issparse(block) else np.asarray(block)).astype(np.float64)

            def sum_blocks(slc):
                """The chunk's blocks of ``_SUM_ROWS`` cells, as slices of it."""
                length = slc.stop - slc.start
                return [slice(a, min(a + _SUM_ROWS, length)) for a in range(0, length, _SUM_ROWS)]

            def group_means(sums, cells):
                """Each reference category's mean; NaN for one without cells,
                which is then not in the range."""
                with np.errstate(invalid="ignore", divide="ignore"):
                    means = sums / cells[..., None]
                means[cells == 0] = np.nan
                return means

            if reference is None:
                sums = np.zeros((n_batches * n_categories, len(columns)))
                piece_sums = np.zeros((n_pieces, len(columns)))
                for slc, x in blocks("reference"):
                    for rows in sum_blocks(slc):
                        sums += _members(group[slc][rows], len(sums)) @ x[rows]
                        held = piece[slc][rows] >= 0 if n_pieces else np.zeros(0, dtype=bool)
                        if held.any():  # the groups in the block alone, not a row of sums for each
                            present, code = np.unique(piece[slc][rows][held], return_inverse=True)
                            piece_sums[present] += _members(code, len(present)) @ x[rows][held]
                sums = sums.reshape(n_batches, n_categories, -1)
                means = group_means(sums, counts)
                low, high = np.nanmin(means, axis=1), np.nanmax(means, axis=1)
            else:
                ref = np.atleast_2d(np.asarray(reference, dtype=np.float64))
                if ref.shape[1] != n_vars:
                    raise ValueError(f"{name}: reference has {ref.shape[1]} genes, the file {n_vars}")
                ref = ref[:, columns]
                low, high = ref.min(axis=0, keepdims=True), ref.max(axis=0, keepdims=True)

            def bounds(k):
                """The lowest and highest reference mean of baseline ``k``: a
                batch's, or from ``n_batches`` on a held-out set's, its
                batch's sums less its own cells'."""
                if k < n_batches:
                    return low[k], high[k]
                k -= n_batches
                own = slice(*np.searchsorted(piece_set, [k, k + 1]))
                rest = sums[set_batch[k]].copy()
                rest[piece_category[own]] -= piece_sums[own]
                means = group_means(rest, left[k])
                return np.nanmin(means, axis=0), np.nanmax(means, axis=0)

            def profiles(x, codes):
                # Between the lowest and highest reference mean counts as no
                # change; with one reference group that is x less its mean.
                present = np.unique(codes)
                for k in present:
                    rows = slice(None) if len(present) == 1 else codes == k
                    values, (lowest, highest) = x[rows], bounds(k)
                    x[rows] = np.where(values > highest, values - highest,
                                       np.where(values < lowest, values - lowest, 0.0))
                np.clip(x, -lfc_clip, lfc_clip, out=x)
                smoothed = (smooth_t @ x.T).T
                return smoothed - np.median(smoothed, axis=1, keepdims=True)

            n_chunks = -(-n_obs // chunk_size)
            if dynamic_threshold is None:
                finished = (profiles(x, baseline[slc]) for slc, x in blocks("profiles"))
            else:
                # The profiles go to a scratch file as they are computed, with
                # the standard deviation of every value of a batch (the
                # blocks' means and sums of squares combined, Chan et al.);
                # the threshold is then applied to them as read back, rather
                # than reading X and smoothing again.
                size = 4.0 * n_obs * len(windows)
                unthresholded = cleanup.enter_context(scratch(name, path.parent, nbytes=size, suffix=".h5", verbose=verbose))
                warn_if_disk_space_low(size, unthresholded, context=f"{name} profiles before the threshold")
                evict = _EvictEvery(unthresholded)
                count, mean, m2 = np.zeros(n_batches), np.zeros(n_batches), np.zeros(n_batches)
                with h5py.File(unthresholded, "w") as store:
                    stored = store.create_dataset(
                        "profiles", shape=(n_obs, len(windows)), dtype=np.float32,
                        chunks=(max(1, min(chunk_size, n_obs, _STORE_CHUNK_BYTES // (4 * len(windows)))),
                                len(windows)),
                    )
                    for slc, x in blocks("profiles"):
                        codes = batch[slc]
                        values = profiles(x, baseline[slc])
                        stored[slc] = values
                        evict(values.size * 4)
                        for part in sum_blocks(slc):
                            for k in np.unique(codes[part]):
                                v = values[part][codes[part] == k]
                                n, m = v.size, v.mean()
                                delta = m - mean[k]
                                mean[k] += delta * n / (count[k] + n)
                                m2[k] += ((v - m) ** 2).sum() + delta ** 2 * count[k] * n / (count[k] + n)
                                count[k] += n
                threshold = dynamic_threshold * np.sqrt(m2 / count)

                def read_back():
                    with h5py.File(unthresholded, "r") as store, \
                            _create_progress_context(n_chunks, "threshold", verbose, unit="chunk") as bar:
                        for start in _releasing(chunk_starts(n_obs, chunk_size)):
                            slc = slice(start, min(start + chunk_size, n_obs))
                            values = store["profiles"][slc]
                            evict(values.nbytes)
                            bar.update(1)
                            values[np.abs(values) < threshold[batch[slc]][:, None]] = 0
                            yield values

                finished = read_back()

            # Profiles go to a scratch file beside the input, copied in once
            # complete: a run killed part way leaves the file as it was. The
            # reader is closed on an error too, so its scratch file can be
            # deleted (Windows refuses an open one).
            with closing(finished), (h5py.File(partial, "w") if inplace else nullcontext()) as out:
                for values in finished:
                    block = sp.csr_matrix(values.astype(np.float32, copy=False))
                    if inplace:
                        _append_sparse_block(out, block, f"X_{key_added}")
                    else:
                        parts.append(block)
        uns = {"chr_pos": {chromosome: int(start) for chromosome, start in chr_pos.items()}, "windows": windows}
        _messages.print_done(verbose, name, f"{n_obs:,} cells x {len(windows):,} windows on {len(chr_pos)} chromosomes")
        if not inplace:
            return uns, sp.vstack(parts, format="csr")
        _close_wrappers_on(path)
        try:
            dst = h5py.File(path, "r+")
        except OSError as err:
            raise _results_open_elsewhere(path, err, name, alternative) from err
        with dst, h5py.File(partial, "r") as tmp:
            obsm = dst.require_group("obsm")
            if f"X_{key_added}" in obsm:
                del obsm[f"X_{key_added}"]
            obsm.copy(tmp[f"X_{key_added}"], f"X_{key_added}")
            group = dst.require_group("uns")
            if key_added in group:
                del group[key_added]
            write_elem(group, key_added, uns)
    finally:
        cleanup.close()
    return None


@contextmanager
def _stored_profiles(data, use_rep: str) -> Iterator[tuple[pd.DataFrame, dict, object]]:
    """``obs``, ``uns[use_rep]`` and ``obsm["X_<use_rep>"]`` (left on disk,
    sliced by rows, when ``data`` is a file)."""
    key = f"X_{use_rep}"
    if isinstance(data, ad.AnnData) and not data.isbacked:
        if key not in data.obsm or use_rep not in data.uns:
            raise KeyError(f"no obsm[{key!r}] / uns[{use_rep!r}]: run tl.infercnv or tl.copykat first")
        yield data.obs, data.uns[use_rep], data.obsm[key]
        return
    path = resolve_data_path(data)
    obs = load_obs(path)
    with h5py.File(path, "r") as h5:
        if f"obsm/{key}" not in h5 or f"uns/{use_rep}" not in h5:
            raise KeyError(f"{path} has no obsm[{key!r}] / uns[{use_rep!r}]: run tl.infercnv or tl.copykat first")
        elem = h5["obsm"][key]
        yield obs, read_elem(h5["uns"][use_rep]), sparse_dataset(elem) if isinstance(elem, h5py.Group) else elem


def cnv_summary(
    data: str | Path | AnnData | ad.AnnData,
    groupby: str,
    *,
    batch_key: str | None = None,
    use_rep: str = "cnv",
    min_cells: int = 1,
) -> pd.DataFrame:
    """Each group's mean copy-number profile per chromosome and its CNV
    score (infercnvpy's :func:`infercnvpy.tl.cnv_score`), as a table.

    The profiles (:func:`infercnv`) are read a block of cells at a time;
    nothing else is read from the file but ``obs`` and ``uns[use_rep]``.

    Parameters
    ----------
    data
        Path to an h5ad file, a crispyx AnnData or an anndata.AnnData with
        ``obsm["X_<use_rep>"]`` and ``uns[use_rep]["chr_pos"]``.
    groupby
        ``obs`` column of the groups (e.g. ``"leiden"``).
    batch_key
        ``obs`` column (e.g. ``"sample_id"``): a row per batch and group.
    use_rep
        The profiles' key (``key_added`` of :func:`infercnv`).
    min_cells
        Leave out groups with fewer cells.

    Returns
    -------
    pd.DataFrame
        A row per group (per batch and group): ``batch_key`` and ``groupby``;
        ``cells``; ``score``, the mean absolute value over the group's cells
        and all windows; and per chromosome, the mean value over the group's
        cells and that chromosome's windows.
    """
    if batch_key == groupby:
        raise ValueError(f"tl.cnv_summary: batch_key and groupby are both {groupby!r}; pass groupby alone")
    keys = [batch_key, groupby] if batch_key is not None else [groupby]
    with _stored_profiles(data, use_rep) as (obs, uns, matrix):
        absent = [key for key in keys if key not in obs.columns]
        if absent:
            raise KeyError(f"tl.cnv_summary: obs has no column {', '.join(map(repr, absent))}")
        clash = [key for key in keys if key in {"cells", "score", *uns["chr_pos"]}]
        if clash:
            raise ValueError(f"tl.cnv_summary: {', '.join(map(repr, clash))} would collide with the table's own "
                             "columns (cells, score and the chromosomes): copy it to another obs column first")
        grouped = obs[keys].groupby(keys, observed=True, sort=True)
        codes, sizes = grouped.ngroup().fillna(-1).to_numpy(dtype=np.int64), grouped.size()  # -1: no label
        n_obs, n_windows = matrix.shape
        sums, magnitude = np.zeros((len(sizes), n_windows)), np.zeros(len(sizes))
        for start in _releasing(range(0, n_obs, _SUMMARY_ROWS)):
            block = read_matrix_rows(matrix, slice(start, start + _SUMMARY_ROWS))
            block = block.tocsr() if sp.issparse(block) else sp.csr_matrix(np.asarray(block))
            member = _members(codes[start:start + block.shape[0]], len(sizes))
            sums += (member @ block).toarray()
            magnitude += member @ np.asarray(abs(block).sum(axis=1)).ravel()
    starts = sorted(((chromosome, int(first)) for chromosome, first in uns["chr_pos"].items()), key=lambda t: t[1])
    bounds = [first for _, first in starts] + [n_windows]
    cells = sizes.to_numpy()
    table = sizes.rename("cells").reset_index()
    table["score"] = magnitude / (cells * n_windows)
    for (chromosome, a), b in zip(starts, bounds[1:]):
        table[chromosome] = sums[:, a:b].sum(axis=1) / (cells * (b - a))
    return table[table["cells"] >= min_cells].reset_index(drop=True)


#: Cells of the smoothed values read back at a time by :func:`copykat`: fixed,
#: so that its sums do not change with ``chunk_size``.
_COPYKAT_ROWS = 2048

#: The fewest cells in a chunk :func:`copykat` sizes from the memory limit: a
#: limit that cannot hold them beside the result is an error, not a pass of
#: one cell at a time.
_COPYKAT_MIN_CHUNK = 256

#: Most cells of a batch clustered by Ward's method, whose distances take
#: 4 n^2 bytes; the others join the nearer of the two clusters.
_WARD_CELLS = 10_000

#: Gamma prior (shape, rate) of a window's mean ratio to the baseline: one
#: gene at ratio 1.
_COPYKAT_PRIOR = (1.0, 1.0)

#: Breakpoints a consensus profile should give before its cut-off stops being
#: halved, and how often it is halved.
_MIN_BREAKPOINTS, _CUT_HALVINGS = 25, 2

#: Probabilities whose quantiles, of both distributions, a Kolmogorov-Smirnov
#: distance is taken over.
_KS_GRID = np.linspace(0.005, 0.995, 100)


def _gene_blocks(var: pd.DataFrame, win_size: int) -> tuple[np.ndarray, np.ndarray, dict[str, int], pd.DataFrame]:
    """The rows of ``var`` chromosome by chromosome in genomic order; each
    one's window, blocks of ``win_size`` consecutive genes of a chromosome (a
    shorter tail joins the last block; one block for a chromosome with fewer
    genes); each chromosome's first window; and each window's chromosome,
    first and last gene, the genomic span of its genes and their number."""
    chromosomes = _natural_sort([c for c in var["chromosome"].astype(str).unique() if c.startswith("chr") and c != "chrM"])
    names = var.index.to_numpy(dtype=object)
    starts, ends = var["start"].to_numpy(dtype=np.int64), var["end"].to_numpy(dtype=np.int64)
    order, window_of, tables, chr_pos, n_windows = [], [], [], {}, 0
    for chromosome in chromosomes:
        genes = var.index.get_indexer(var.loc[var["chromosome"] == chromosome].sort_values("start", kind="stable").index)
        blocks = max(1, len(genes) // win_size)
        local = np.minimum(np.arange(len(genes)) // win_size, blocks - 1)
        first = np.searchsorted(local, np.arange(blocks))
        last = np.append(first[1:], len(genes)) - 1
        tables.append(pd.DataFrame({
            "chromosome": chromosome, "first_gene": names[genes[first]], "last_gene": names[genes[last]],
            "start": starts[genes[first]], "end": np.maximum.reduceat(ends[genes], first), "genes": last - first + 1,
        }))
        chr_pos[chromosome] = n_windows
        order.append(genes)
        window_of.append(n_windows + local)
        n_windows += blocks
    return np.concatenate(order), np.concatenate(window_of), chr_pos, pd.concat(tables, ignore_index=True)


def _dlm_smooth(values: np.ndarray, bounds: Sequence[int], ratio: float) -> np.ndarray:
    """Each row smoothed along each stretch of columns ``bounds[i]:bounds[i+1]``
    (a chromosome's genes) by a local-level dynamic linear model: a random
    walk of variance ``ratio`` observed with noise of variance 1, with no
    prior on its start. Its smoothed mean minimises
    ``sum (y - m)^2 + sum diff(m)^2 / ratio``, a symmetric tridiagonal system
    solved for every row at once."""
    from scipy.linalg import solveh_banded

    smoothed = np.empty_like(values)
    for a, b in zip(bounds, bounds[1:]):
        n = b - a
        if n < 2:
            smoothed[:, a:b] = values[:, a:b]
            continue
        diagonal = np.full(n, 1 + 2 / ratio)
        diagonal[[0, -1]] = 1 + 1 / ratio
        banded = np.vstack([np.append(0.0, np.full(n - 1, -1 / ratio)), diagonal])  # the upper band, then the diagonal
        smoothed[:, a:b] = solveh_banded(banded, values[:, a:b].T).T
    return smoothed


def _gamma_ks(shape_a: np.ndarray, rate_a: np.ndarray, shape_b: np.ndarray, rate_b: np.ndarray) -> np.ndarray:
    """The Kolmogorov-Smirnov distance between Gamma distributions, pair by
    pair: the largest gap between the two distribution functions over the
    quantiles of both at :data:`_KS_GRID`."""
    from scipy.stats import gamma

    a = gamma(shape_a[:, None], scale=1 / rate_a[:, None])
    b = gamma(shape_b[:, None], scale=1 / rate_b[:, None])
    points = np.concatenate([a.ppf(_KS_GRID), b.ppf(_KS_GRID)], axis=1)
    return np.abs(a.cdf(points) - b.cdf(points)).max(axis=1)


def _breakpoints(consensus: np.ndarray, window_of: np.ndarray, same_chromosome: np.ndarray, ks_cut: float) -> np.ndarray:
    """Whether each pair of adjacent windows is separated by a breakpoint in
    a consensus profile (genes' log ratios to the baseline). A window's mean
    ratio has a Gamma posterior (its genes' ratios as Poisson counts, the
    prior :data:`_COPYKAT_PRIOR`); adjacent windows of a chromosome whose
    posteriors are more than ``ks_cut`` apart (Kolmogorov-Smirnov) are
    separated. A profile with fewer than :data:`_MIN_BREAKPOINTS` gets half
    the cut-off, at most :data:`_CUT_HALVINGS` times."""
    alpha, beta = _COPYKAT_PRIOR
    n_windows = len(same_chromosome) + 1
    shape = alpha + np.bincount(window_of, weights=np.exp(consensus), minlength=n_windows)
    rate = beta + np.bincount(window_of, minlength=n_windows)
    distance = np.where(same_chromosome, _gamma_ks(shape[:-1], rate[:-1], shape[1:], rate[1:]), 0.0)
    for halving in range(_CUT_HALVINGS + 1):
        breaks = distance > ks_cut / 2 ** halving
        if breaks.sum() >= _MIN_BREAKPOINTS:
            break
    return breaks


def _two_clusters(values: np.ndarray, random_state: int) -> np.ndarray:
    """Each row's cluster (0 or 1) when the rows are cut in two by
    hierarchical clustering with Ward linkage on Euclidean distances. Above
    :data:`_WARD_CELLS` rows, that many drawn at random are clustered and the
    others join the cluster whose mean profile is nearer."""
    from scipy.cluster.hierarchy import fcluster, ward

    n = len(values)
    if n < 2:
        return np.zeros(n, dtype=np.int64)
    sample = np.arange(n)
    if n > _WARD_CELLS:
        sample = np.sort(np.random.default_rng(random_state).choice(n, _WARD_CELLS, replace=False))
    labels = fcluster(ward(values[sample].astype(np.float64)), 2, criterion="maxclust") - 1
    if n == len(sample):
        return labels
    if not labels.any():
        return np.zeros(n, dtype=np.int64)
    # The nearer centre: |v - c|^2 is smallest where |c|^2 - 2 v.c is.
    # In the rows' own precision: a float64 centre would make the product copy every row as float64.
    centres = np.vstack([values[sample][labels == k].mean(axis=0) for k in (0, 1)]).astype(values.dtype)
    nearer = np.argmin((centres ** 2).sum(axis=1) - 2 * (values @ centres.T), axis=1)
    nearer[sample] = labels
    return nearer


#: Groups of reference cells the check of :func:`copykat`'s split needs: a
#: cluster without a change passes the largest of k groups' shares with
#: probability about 1 / (k + 1), 10% with 9.
_MIN_NULL_GROUPS = 9

#: A cut-off of the check above this share of the genome is warned about: an aneuploid
#: cluster must differ over more than the cut-off to be called, and a tumour with arm-level
#: changes typically alters a tenth to two fifths of its genome, so above a quarter many
#: could not pass. It is usually one reference group far from the rest that sets it.
_HIGH_CUTOFF = 0.25


def _reference_null(
    values: np.ndarray,
    batch: np.ndarray,
    group: np.ndarray,
    reference: np.ndarray,
    n_batches: int,
    min_cells: int,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """How far normal cell types differ in copy-number values.

    A group of reference cells is a ``group`` of one batch's ``reference``
    cells with at least ``min_cells`` of them and at least ``min_cells``
    other reference cells in its batch. Its difference is ``|its mean -
    the mean of the batch's other reference cells|`` per window: within a
    batch every profile has the same baseline, so a difference of means
    does not depend on it. Returns the groups (``batch`` and ``group``
    codes, ``cells`` and ``share``: the share of the windows, weighted by
    ``weights``, where the group's difference exceeds the largest of the
    other groups', leave one out), the per-window limit (the largest
    difference; empty without a group), and the sums and numbers of each
    batch's reference cells.
    """
    def summed(codes, n):
        """Each code's sum of ``values`` rows, in float64 a block at a time (no float64 copy of them all)."""
        out = np.zeros((n, values.shape[1]))
        for start in range(0, len(codes), _COPYKAT_ROWS):
            rows = slice(start, start + _COPYKAT_ROWS)
            out += _members(codes[rows], n) @ values[rows].astype(np.float64)
        return out

    batch_sums = summed(np.where(reference, batch, -1), n_batches)
    batch_cells = np.bincount(batch[reference], minlength=n_batches)
    n_groups = int(group.max()) + 1 if len(group) else 0
    inside = reference & (group >= 0)
    pairs, inverse = np.unique((batch * n_groups + group)[inside], return_inverse=True)
    codes = np.full(len(group), -1, dtype=np.int64)
    codes[inside] = inverse
    sums, cells = summed(codes, len(pairs)), np.bincount(inverse, minlength=len(pairs))
    pair_batch = pairs // max(1, n_groups)
    rest = batch_cells[pair_batch] - cells
    eligible = (cells >= max(1, min_cells)) & (rest >= max(1, min_cells))
    sums, cells, rest, pairs, pair_batch = (a[eligible] for a in (sums, cells, rest, pairs, pair_batch))
    difference = np.abs(sums / cells[:, None] - (batch_sums[pair_batch] - sums) / rest[:, None])
    table = pd.DataFrame({"batch": pair_batch, "group": pairs % max(1, n_groups), "cells": cells,
                          "share": np.nan})
    if len(difference) == 0:
        return table, np.empty(0), batch_sums, batch_cells
    limit = difference.max(axis=0)
    if len(difference) > 1:
        top = np.sort(difference, axis=0)
        others = np.where(difference == top[-1], top[-2], top[-1])  # the largest of the other groups'
        table["share"] = (difference > others) @ weights / weights.sum()
    return table, limit, batch_sums, batch_cells


def copykat(
    data: str | Path | AnnData,
    *,
    reference_key: str,
    reference_cat: str | Sequence[str],
    batch_key: str | None = None,
    groupby: str | None = None,
    layer: str | None = None,
    min_genes: int = 200,
    low_dr: float = 0.05,
    up_dr: float = 0.1,
    n_gene_chr: int = 5,
    win_size: int = 25,
    ks_cut: float = 0.1,
    min_reference_cells: int = 100,
    min_group_cells: int = 100,
    exclude_genes: Sequence[str] | None = None,
    exclude_chromosomes: Sequence[str] | None = ("chrY",),
    dlm_ratio: float = 0.00625,
    key_added: str = "copykat",
    random_state: int = 0,
    chunk_size: int | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
) -> None:
    """Segmented copy-number profiles of cells from raw counts, and which
    cells are aneuploid: CopyKAT's method (Gao et al., Nature Biotechnology
    2021) with known normal cells, streamed.

    Written from the publication, not from the R package: where the paper
    gives no value, crispyx's choice is stated below, so results agree with
    CopyKAT's in kind, not to the digit.

    1. Cells with fewer than ``min_genes`` detected genes are left out, then
       genes detected in under ``low_dr`` of the cells; a cell with fewer
       than ``n_gene_chr`` detected genes on a chromosome is left out too.
    2. Counts are stabilised by the Freeman-Tukey transformation,
       ``log(sqrt(x) + sqrt(x + 1))``, and each cell is centred on its mean
       (crispyx's choice: it takes out the cell's depth).
    3. Each cell is smoothed along each chromosome by a first-order dynamic
       linear model (a random walk observed with noise), whose state to
       observation variance ratio is ``dlm_ratio`` (not in the paper; the
       default averages over about 13 genes each side).
    4. The baseline is the median of the reference cells, gene by gene, in
       each batch; a cell's relative expression is its smoothed value less
       its batch's baseline. Genes detected in under ``up_dr`` of the cells
       are dropped here.
    5. Breakpoints are found on consensus profiles, the mean relative
       expression of each ``groupby`` group of a batch (of the batch, without
       ``groupby``): windows of ``win_size`` genes; the mean ratio of a
       window, its genes' ratios as Poisson counts with a Gamma prior, has a
       Gamma posterior; adjacent windows whose posteriors are more than
       ``ks_cut`` apart (Kolmogorov-Smirnov distance) are separated. The
       posterior is known in closed form, so the distance is computed from
       it rather than from 1,000 simulated draws, and the result has no
       sampling noise. A profile with fewer than 25 breakpoints gets half
       the cut-off, twice at most. A batch's breakpoints are those of all
       its profiles.
    6. A cell's value on a segment is the log of the posterior mean of the
       segment's genes, centred on the cell's mean over genes.
    7. The cells of a batch are cut in two clusters (Ward linkage, Euclidean
       distance); the one with the larger share of reference cells is
       ``diploid``, the other ``aneuploid``.
    8. crispyx's addition, not CopyKAT's (which always calls the two
       clusters): a check that they differ in copy number rather than in
       cell type. The cut is made whether or not a batch has a tumour, and
       expression differences between cell types survive the smoothing, so
       the clusters can be cell types. The ``groupby`` groups of the
       reference cells (at least ``min_group_cells`` of them, beside as many
       other reference cells in their batch) measure how far normal cell
       types differ: per window, the largest ``|a group's mean - the mean of
       its batch's other reference cells|`` over all batches' groups is the
       limit, and the largest share of the genome (windows weighted by their
       genes) a group has beyond the other groups' limit is the cut-off. A
       batch's aneuploid cluster whose mean differs from its batch's
       reference cells beyond the limit over no more of the genome than the
       cut-off is no copy-number change, nor is one smaller than
       ``min_group_cells`` (its mean is noisier than the reference groups'
       the limit comes from): every cell of the batch is called ``diploid``,
       with a warning. A cluster of cells without a change that
       differs from the reference as a group of reference cells does exceeds
       the largest of ``k`` groups' shares with probability about
       ``1 / (k + 1)``: with fewer than 9 groups (10%), or no ``groupby``,
       the clusters are called unchecked, with a warning. A cut-off above
       0.25 is warned about too, naming the reference group that sets it
       (often one far from the rest, such as doublets). Clustering each
       batch (e.g. Leiden) rather than labelling cell types gives more
       groups, and batches pool theirs.

    The counts are read twice a chunk of cells at a time, and the smoothed
    values go to a scratch file (4 bytes per cell and kept gene). Memory
    holds a chunk densely over the kept genes, one batch's reference cells
    over them for the median, and the result. CopyKAT's 220 kb bins are not
    made: values are stored by window of ``win_size`` genes, the layout of
    :func:`infercnv`, so :func:`cnv_summary` and
    :func:`crispyx.pl.chromosome_heatmap` read them with
    ``use_rep=key_added``. Its search for normal cells without a reference
    is not implemented.

    Parameters
    ----------
    data
        Path to an h5ad file of raw counts (anything else is an error)
        whose ``var`` has ``chromosome``, ``start`` and ``end``
        (:func:`~crispyx.pp.genomic_position_from_gtf`), or a crispyx AnnData on it.
    reference_key, reference_cat
        ``obs`` column and its value(s) of the normal cells.
    batch_key
        ``obs`` column of the batches (e.g. ``"sample_id"``): each has its
        own baseline, breakpoints and clusters.
    groupby
        ``obs`` column of the groups (e.g. ``"leiden"``) whose consensus
        profiles the breakpoints are found on; groups under
        ``min_group_cells`` cells are left out of that. Memory holds a row
        of gene sums for each group of each batch. Its groups of reference
        cells also check the clusters (step 8), so clusters of cells rather
        than one label per cell type give that check more groups.
    layer
        Use ``layers[layer]`` instead of ``X``.
    min_genes, low_dr, up_dr, n_gene_chr, win_size, ks_cut
        CopyKAT's ``min.gene.per.cell``, ``LOW.DR``, ``UP.DR``,
        ``ngene.chr``, ``win.size`` and ``KS.cut``, with its defaults.
    min_reference_cells
        A batch with fewer reference cells is an error.
    min_group_cells
        The fewest cells a ``groupby`` group needs to enter the breakpoints
        (step 5) and the clusters' check (step 8), and an aneuploid cluster
        to be called one.
    exclude_genes
        Genes left out (CopyKAT drops HLA and cell-cycle genes; pass them
        here, e.g. those of :func:`crispyx.cell_cycle_genes`).
    exclude_chromosomes
        Chromosome(s) left out.
    dlm_ratio
        The smoothing model's state to observation variance ratio (step 3);
        smaller smooths over more genes.
    key_added
        The values go to ``obsm["X_<key_added>"]`` (cells x windows), the
        calls to ``obs["<key_added>_pred"]`` (``aneuploid``, ``diploid``, or
        ``not defined`` for a cell left out, whose values are 0: take such
        cells out of the grouping column before :func:`cnv_summary`, which
        would count their zeros in a group's mean), and
        ``chr_pos``, ``windows``, each batch's ``segments``, its
        ``clusters`` (the two clusters' sizes and shares of reference cells;
        ``genome_share``, the share of the genome over which the aneuploid
        one differs from the reference cells beyond the limit, missing when
        unchecked; ``aneuploid_found``, whether its cells are called
        aneuploid), the ``reference_groups`` of the check (``batch``,
        ``group``, ``cells``, ``genome_share`` beyond the other groups'
        limit) and the ``cutoff`` (missing when unchecked) to
        ``uns[key_added]``.
    random_state
        Seed of the cells drawn for the clustering of a batch of more than
        10,000 cells.
    chunk_size
        Cells per chunk; from ``memory_limit_gb`` when ``None``.
    memory_limit_gb
        Memory limit of the process in GB; ``None`` uses the memory detected
        as available.
    verbose
        Print progress.
    """
    name = "tl.copykat"
    path = resolve_path_to_update(data, "obsm", has_inplace=False)
    _messages.print_reading(verbose, name, path)
    var, obs = load_var(path), load_obs(path)
    n_obs = len(obs)
    if var.index.has_duplicates:
        raise ValueError(f"{name}: var_names are not unique")
    missing = {"chromosome", "start", "end"} - set(var.columns)
    if missing:
        raise ValueError(f"{name}: var has no {sorted(missing)}: add the genes' positions "
                         "(pp.genomic_position_from_gtf)")
    absent = [key for key in (reference_key, batch_key, groupby) if key is not None and key not in obs.columns]
    if absent:
        raise KeyError(f"{name}: obs has no column {', '.join(map(repr, absent))}")
    categories = list(np.atleast_1d(np.asarray(reference_cat, dtype=object)))
    absent = [c for c in categories if not (obs[reference_key] == c).any()]
    if absent:
        raise ValueError(f"{name}: obs[{reference_key!r}] has no {absent}")
    is_reference = obs[reference_key].isin(categories).to_numpy()
    if batch_key is None:
        batch, batches = np.zeros(n_obs, dtype=np.int64), pd.Index(["all cells"])
    else:
        batch, batches = pd.factorize(obs[batch_key])
        if (batch < 0).any():
            raise ValueError(f"{name}: obs[{batch_key!r}] has missing values")
    group, groups = (np.zeros(n_obs, dtype=np.int64), [None]) if groupby is None else pd.factorize(obs[groupby])
    n_batches, n_groups = len(batches), max(1, len(groups))

    def short_of_reference(cells):
        counts = np.bincount(batch[is_reference & cells], minlength=n_batches)
        short = counts < max(1, min_reference_cells)
        if short.any():
            found = ", ".join(f"{b} ({n:,})" for b, n in zip(batches[short], counts[short]))
            raise ValueError(f"{name}: fewer than min_reference_cells={min_reference_cells} reference cells in {found}")

    short_of_reference(np.ones(n_obs, dtype=bool))
    chromosome = var["chromosome"].astype(object)
    placed = chromosome.notna() & chromosome.astype(str).str.startswith("chr") & (chromosome != "chrM")
    if exclude_chromosomes is not None:
        placed &= ~chromosome.isin(np.atleast_1d(np.asarray(exclude_chromosomes, dtype=object)))
    if exclude_genes is not None:
        placed &= ~var.index.isin(np.atleast_1d(np.asarray(exclude_genes, dtype=object)))
    if var.loc[placed, ["start", "end"]].isna().any(axis=None):
        raise ValueError(f"{name}: genes with a chromosome but no start or end in var")
    if not placed.any():
        raise ValueError(f"{name}: no gene is left on a chromosome named 'chr*' (pp.genomic_position_from_gtf "
                         "names them so)")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"{name}: chunk_size must be positive")
    if win_size < 1 or not dlm_ratio > 0:
        raise ValueError(f"{name}: win_size must be at least 1 and dlm_ratio positive")

    key = "X" if layer is None else f"layers/{layer}"
    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(f"{name}: the file has no layer {layer!r}")
    _close_wrappers_on(path)
    _check_results_writable(path, None, name, "work on a copy of the file")
    cleanup = ExitStack()
    try:
        with _open_matrix(path, key) as matrix:
            # Pass 1, the stored values alone: genes per cell, then cells per gene.
            detected, n_genes = np.zeros(matrix.shape[1]), np.zeros(n_obs, dtype=np.int64)
            n_chunks = -(-n_obs // (2 * _COPYKAT_ROWS))
            with _create_progress_context(n_chunks, "detection", verbose, unit="chunk") as bar:
                for slc, block in iter_matrix_chunks(
                    None, axis=0, matrix=matrix, chunk_size=2 * _COPYKAT_ROWS, convert_to_dense=False,
                ):
                    block = sp.csr_matrix(block)
                    if block.nnz and (block.data.min() < 0 or (block.data != np.rint(block.data)).any()):
                        raise ValueError(f"{name}: the matrix holds values that are not counts (normalised or "
                                         "log-transformed?); pass the raw counts, e.g. with layer=")
                    nonzero = block != 0
                    n_genes[slc] = np.asarray(nonzero.sum(axis=1)).ravel()
                    detected += np.asarray(nonzero[n_genes[slc] >= min_genes].sum(axis=0)).ravel()
                    bar.update(1)
            kept = n_genes >= min_genes
            if not kept.any():
                raise ValueError(f"{name}: no cell has min_genes={min_genes} detected genes (are these raw counts?)")
            short_of_reference(kept)
            rate = detected / kept.sum()
            smoothing = placed.to_numpy() & (rate >= low_dr)
            if smoothing.sum() < 7000:
                _messages.warn(name, f"{int(smoothing.sum()):,} genes with a position are detected in "
                                     f"{low_dr:.0%} of the cells; CopyKAT asks for 7,000")
            on_each = chromosome[smoothing].value_counts()
            sparse_ones = _natural_sort(on_each.index[on_each < n_gene_chr])
            if sparse_ones:  # no cell could have n_gene_chr detected genes there
                _messages.warn(name, f"{', '.join(sparse_ones)} left out: fewer than n_gene_chr={n_gene_chr} genes "
                                     f"detected in {low_dr:.0%} of the cells")
                smoothing &= ~chromosome.isin(sparse_ones).to_numpy()
            if not smoothing.any():
                raise ValueError(f"{name}: no gene with a position is detected in {low_dr:.0%} of the cells")
            order, _, _, _ = _gene_blocks(var.loc[smoothing, ["chromosome", "start", "end"]], win_size)
            columns = np.flatnonzero(smoothing)[order]  # var positions, in genomic order
            chromosome_of = chromosome.to_numpy()[columns]
            bounds = np.append(np.flatnonzero(np.append(True, chromosome_of[1:] != chromosome_of[:-1])), len(columns))
            segmented = rate[columns] >= up_dr
            if not segmented.any():
                raise ValueError(f"{name}: no gene with a position is detected in {up_dr:.0%} of the cells")
            # Already in genomic order, so the order returned is 0, 1, ...
            _, window_of, chr_pos, windows = _gene_blocks(
                var.iloc[columns[segmented]][["chromosome", "start", "end"]], win_size,
            )
            n_kept, n_windows = len(window_of), len(windows)

            # Before the second pass, not after it: what the steps after it
            # hold has to fit. The cells kept so far bound those kept at the
            # end. Throughout: the result with one batch's rows of it for the
            # clustering, and a row of gene sums per group of a batch. On top,
            # one step at a time: the largest batch's reference cells for
            # their median, a block of the smoothed values read back, or
            # Ward's distances.
            limit = _resolve_memory_limit_bytes(memory_limit_gb, name)
            result_bytes = 8.0 * n_obs * n_windows
            if result_bytes > limit:
                raise MemoryError(
                    f"{name}: the values of {n_obs:,} cells on {n_windows:,} windows need "
                    f"{result_bytes / 1e9:.2f} GB, more than the {limit / 1e9:.2f} GB available: raise memory_limit_gb",
                )
            n_pairs = len(np.unique((batch * (n_groups + 1) + np.where(group < 0, n_groups, group))[kept]))
            most_reference = np.bincount(batch[is_reference & kept], minlength=n_batches).max()
            clustered = min(np.bincount(batch[kept], minlength=n_batches).max(), _WARD_CELLS)
            steps = {
                f"the median of a batch's {most_reference:,} reference cells (mark fewer cells as the reference)":
                    4.0 * most_reference * n_kept,
                f"a block of {_COPYKAT_ROWS:,} cells read back": 28.0 * _COPYKAT_ROWS * n_kept,
                f"the distances between {clustered:,} cells for the clustering": 4.0 * clustered ** 2,
            }
            step = max(steps, key=steps.get)
            held = result_bytes + 8.0 * n_pairs * n_kept
            if held + steps[step] > limit:
                raise MemoryError(
                    f"{name}: beside {result_bytes / 1e9:.2f} GB for the result and "
                    f"{8.0 * n_pairs * n_kept / 1e9:.2f} GB for the profiles of {n_pairs:,} groups (a groupby with "
                    f"fewer groups takes less), {step} needs {steps[step] / 1e9:.2f} GB over {n_kept:,} genes, more "
                    f"than the {limit / 1e9:.2f} GB available: raise memory_limit_gb",
                )
            if chunk_size is None:
                # The chunk densely over the smoothed genes, about five times
                # (counts, transformed, smoothed, and the solver's copies),
                # in a quarter of what the result leaves; the fewest cells of
                # a chunk in all of it.
                per_cell = 40 * len(columns)
                if per_cell * _COPYKAT_MIN_CHUNK > limit - result_bytes:
                    raise MemoryError(
                        f"{name}: {_COPYKAT_MIN_CHUNK} cells over {len(columns):,} genes need about "
                        f"{per_cell * _COPYKAT_MIN_CHUNK / 1e9:.2f} GB beside {result_bytes / 1e9:.2f} GB for the "
                        f"result, more than the {limit / 1e9:.2f} GB available: raise memory_limit_gb, or pass "
                        "chunk_size to run anyway",
                    )
                chunk_size = int(min(n_obs, 4096, max(_COPYKAT_MIN_CHUNK, 0.25 * (limit - result_bytes) // per_cell)))
            size = 4.0 * n_obs * n_kept
            smoothed_path = cleanup.enter_context(scratch(name, path.parent, nbytes=size, suffix=".h5", verbose=verbose))
            warn_if_disk_space_low(size, smoothed_path, context=f"{name} smoothed values")
            evict = _EvictEvery(smoothed_path)
            # Pass 2: transformed, centred and smoothed, a chunk of cells at a time.
            with h5py.File(smoothed_path, "w") as store:
                stored = store.create_dataset(
                    "smoothed", shape=(n_obs, n_kept), dtype=np.float32,
                    chunks=(max(1, min(chunk_size, n_obs, _STORE_CHUNK_BYTES // (4 * n_kept))), n_kept),
                )
                with _create_progress_context(-(-n_obs // chunk_size), "smoothing", verbose, unit="chunk") as bar:
                    for slc, block in iter_matrix_chunks(
                        None, axis=0, matrix=matrix, chunk_size=chunk_size, convert_to_dense=False,
                    ):
                        block = block[:, columns]
                        x = (block.toarray() if sp.issparse(block) else np.asarray(block)).astype(np.float64)
                        on_chromosome = np.add.reduceat((x > 0).astype(np.int32), bounds[:-1], axis=1)
                        kept[slc] &= (on_chromosome >= n_gene_chr).all(axis=1)
                        x = np.log(np.sqrt(x) + np.sqrt(x + 1))
                        x -= x.mean(axis=1, keepdims=True)
                        stored[slc] = _dlm_smooth(x, bounds, dlm_ratio)[:, segmented]
                        evict(4 * x.shape[0] * n_kept)
                        bar.update(1)
        short_of_reference(kept)

        def rows_of(store, cells):
            """The stored rows of ``cells`` (sorted), read a block at a time."""
            rows = np.empty((cells.size, n_kept), dtype=np.float32)
            for start in _releasing(range(cells[0] // _COPYKAT_ROWS * _COPYKAT_ROWS, cells[-1] + 1, _COPYKAT_ROWS)):
                a, b = np.searchsorted(cells, start), np.searchsorted(cells, start + _COPYKAT_ROWS)
                if b > a:
                    block = store["smoothed"][start:start + _COPYKAT_ROWS]
                    evict(block.nbytes)
                    rows[a:b] = block[cells[a:b] - start]
            return rows

        def relative(store):
            """Each block of cells' smoothed values less their batch's baseline."""
            for start in _releasing(range(0, n_obs, _COPYKAT_ROWS)):
                slc = slice(start, min(start + _COPYKAT_ROWS, n_obs))
                block = store["smoothed"][slc]
                evict(block.nbytes)
                yield slc, block.astype(np.float64) - baseline[batch[slc]]

        alpha, beta = _COPYKAT_PRIOR
        same_chromosome = windows["chromosome"].to_numpy()[1:] == windows["chromosome"].to_numpy()[:-1]
        genes_in_window = windows["genes"].to_numpy()
        values = np.zeros((n_obs, n_windows), dtype=np.float32)
        with h5py.File(smoothed_path, "r") as store:
            # Consensus profiles: the mean relative expression of each group
            # of a batch, for the pairs of batch and group that occur (cells
            # without a group count for their batch alone).
            pairs, consensus = np.unique((batch * (n_groups + 1) + np.where(group < 0, n_groups, group))[kept],
                                         return_inverse=True)
            pair_batch, grouped = pairs // (n_groups + 1), pairs % (n_groups + 1) < n_groups
            cells_in = np.bincount(consensus, minlength=len(pairs))
            consensus_of = np.full(n_obs, -1, dtype=np.int64)
            consensus_of[kept] = consensus
            # What is left beside the result and the groups' sums (checked before the smoothing pass).
            room = limit - 2 * values.nbytes - 8.0 * len(pairs) * n_kept
            baseline = np.empty((n_batches, n_kept))
            reference_cells = [np.flatnonzero((batch == b) & is_reference & kept) for b in range(n_batches)]
            largest = max(cells.size for cells in reference_cells)
            # As many batches' reference cells per read of the file as fit
            # (with one batch's copy for its median): batches interleaved in
            # the file would otherwise each read nearly all of it.
            waiting = list(range(n_batches))
            while waiting:
                taken = [waiting.pop(0)]
                held = reference_cells[taken[0]].size + largest
                while waiting and 4.0 * (held + reference_cells[waiting[0]].size) * n_kept <= room:
                    held += reference_cells[waiting[0]].size
                    taken.append(waiting.pop(0))
                if len(taken) == 1:
                    baseline[taken[0]] = np.median(rows_of(store, reference_cells[taken[0]]), axis=0,
                                                   overwrite_input=True)
                    continue
                every = np.sort(np.concatenate([reference_cells[b] for b in taken]))
                rows = rows_of(store, every)
                for b in taken:
                    baseline[b] = np.median(rows[np.searchsorted(every, reference_cells[b])], axis=0,
                                            overwrite_input=True)
                del rows
            sums = np.zeros((len(pairs), n_kept))
            for slc, r in relative(store):
                inside = consensus_of[slc] >= 0
                if inside.any():  # the groups in the block alone
                    present, code = np.unique(consensus_of[slc][inside], return_inverse=True)
                    sums[present] += _members(code, len(present)) @ r[inside]
            segment_of, segments = [], []
            for b in range(n_batches):
                of_batch = pair_batch == b
                large = of_batch & grouped & (cells_in >= max(1, min_group_cells))
                profiles = sums[large] / cells_in[large][:, None]
                if not large.any():  # no group of that size: the batch as one
                    profiles = sums[of_batch].sum(axis=0, keepdims=True) / max(1, cells_in[of_batch].sum())
                breaks = np.any([_breakpoints(profile, window_of, same_chromosome, ks_cut) for profile in profiles], axis=0)
                segment = np.append(0, np.cumsum(breaks | ~same_chromosome))
                segment_of.append(segment)
                first = np.flatnonzero(np.append(True, segment[1:] != segment[:-1]))
                last = np.append(first[1:], n_windows) - 1
                segments.append(pd.DataFrame({
                    "batch": batches[b], "chromosome": windows["chromosome"].to_numpy()[first],
                    "first_window": first, "last_window": last, "start": windows["start"].to_numpy()[first],
                    "end": windows["end"].to_numpy()[last], "genes": np.add.reduceat(genes_in_window, first),
                }))
            # A cell's value on a segment: the log posterior mean of its genes' ratios, centred.
            for slc, r in relative(store):
                np.exp(r, out=r)
                for b in np.unique(batch[slc]):
                    rows = np.flatnonzero((batch[slc] == b) & kept[slc])
                    genes = segments[b]["genes"].to_numpy()
                    member = sp.csr_matrix(
                        (np.ones(n_kept), (np.arange(n_kept), segment_of[b][window_of])), shape=(n_kept, len(genes)),
                    )
                    level = np.log((alpha + r[rows] @ member) / (beta + genes))
                    level -= (level @ genes / n_kept)[:, None]
                    values[slc.start + rows] = level[:, segment_of[b]]

        # The check of each split: how far normal cell types differ, from the groups of reference cells.
        weights = genes_in_window.astype(np.float64)
        null, window_limit, reference_sums, reference_n = _reference_null(
            values, batch, group, is_reference & kept, n_batches, min_group_cells, weights,
        )
        checked = len(null) >= _MIN_NULL_GROUPS
        cutoff = float(null["share"].max()) if checked else np.nan
        if checked and cutoff > _HIGH_CUTOFF:
            ranked = null.sort_values("share", ascending=False, kind="stable")
            top, runner_up = ranked.iloc[0], float(ranked["share"].iloc[1])
            of_batch = "" if batch_key is None else f" of batch {batches[int(top['batch'])]}"
            _messages.warn(name, (
                f"the check's cut-off is {cutoff:.2f}: reference group {groups[int(top['group'])]!r}{of_batch} "
                f"({int(top['cells']):,} cells) differs from the other reference cells "
                f"over {cutoff:.0%} of the genome (the next group: {runner_up:.0%}). An aneuploid cluster must differ "
                "over more than that to be called, so tumours with fewer changes are called diploid. Check that group "
                "(doublets, a cell type far from the rest) and leave it out of the reference if it does not belong"
            ))
        calls = np.full(n_obs, "not defined", dtype=object)
        clusters = []
        for b in range(n_batches):
            cells = np.flatnonzero((batch == b) & kept)
            cluster = _two_clusters(values[cells], random_state)
            reference = is_reference[cells]
            inside = [(reference[cluster == k].sum(), (cluster == k).sum()) for k in (0, 1)]
            share = [r / max(1, n) for r, n in inside]
            diploid = int(share[1] > share[0])
            n_d, n_a = inside[diploid][1], inside[1 - diploid][1]
            genome_share = np.nan
            if checked:
                aneuploid = values[cells[cluster != diploid]]
                genome_share = 0.0 if n_a == 0 else float(
                    (np.abs(aneuploid.mean(axis=0, dtype=np.float64) - reference_sums[b] / reference_n[b]) > window_limit)
                    @ weights / weights.sum()
                )
            # A cluster smaller than the reference groups has a noisier mean than any of them: the
            # null does not cover it, so it cannot pass. Unchecked (NaN), the split stands.
            found = n_a > 0 and not genome_share <= cutoff and not (checked and n_a < max(1, min_group_cells))
            calls[cells] = np.where((cluster == diploid) | (not found), "diploid", "aneuploid")
            clusters.append({"batch": batches[b], "diploid": n_d, "aneuploid": n_a, "reference_in_diploid": share[diploid],
                             "reference_in_aneuploid": share[1 - diploid], "genome_share": genome_share,
                             "aneuploid_found": bool(found)})
        clusters = pd.DataFrame(clusters).astype({"batch": str})
        if not checked:
            _messages.warn(name, (
                f"{len(null)} group(s) of at least min_group_cells={min_group_cells} reference cells"
                + ("" if groupby is not None else " (no groupby)")
                + f", fewer than the {_MIN_NULL_GROUPS} needed to measure how far normal cell types differ: the two "
                  "clusters of each batch are called without checking that they differ in copy number"
            ))
        elif not clusters["aneuploid_found"].all():
            # A cut that left one cluster (an empty aneuploid one) is diploid with nothing to explain.
            none = clusters[~clusters["aneuploid_found"] & (clusters["aneuploid"] > 0)]
            small = none["aneuploid"] < max(1, min_group_cells)
            if (~small).any():
                _messages.warn(name, (
                    f"{', '.join(f'{b} ({s:.2f})' for b, s in zip(none['batch'][~small], none['genome_share'][~small]))}: "
                    f"the aneuploid cluster differs from the reference cells over no more of the genome than groups "
                    f"of reference cells differ from each other (at most {cutoff:.2f}), so the two clusters may be "
                    "cell types; every cell of these batches is called diploid"
                ))
            if small.any():
                _messages.warn(name, (
                    f"{', '.join(f'{b} ({n:,} cells)' for b, n in zip(none['batch'][small], none['aneuploid'][small]))}: "
                    f"the aneuploid cluster is smaller than min_group_cells={min_group_cells}, the reference groups "
                    "the check is measured on, so it cannot be told from noise; every cell of these batches is "
                    "called diploid"
                ))
        reference_groups = pd.DataFrame({
            "batch": np.asarray(batches, dtype=object)[null["batch"].to_numpy()].astype(str),
            "group": np.asarray(groups, dtype=object)[null["group"].to_numpy()].astype(str),
            "cells": null["cells"].to_numpy(dtype=np.int64), "genome_share": null["share"].to_numpy(dtype=np.float64),
        })

        uns = {
            "chr_pos": {name_: int(first) for name_, first in chr_pos.items()}, "windows": windows,
            "segments": pd.concat(segments, ignore_index=True).astype({"batch": str}),
            "clusters": clusters, "reference_groups": reference_groups, "cutoff": cutoff,
        }
        _close_wrappers_on(path)
        write_obsm_to_h5ad(path, f"X_{key_added}", values)
        with h5py.File(path, "r+") as dst:
            parent = dst.require_group("uns")
            if key_added in parent:
                del parent[key_added]
            write_elem(parent, key_added, uns)
        write_obs_columns(
            path, {f"{key_added}_pred": pd.Categorical(calls, categories=["aneuploid", "diploid", "not defined"])},
        )
        _messages.print_done(
            verbose, name, f"{int(kept.sum()):,} of {n_obs:,} cells x {n_windows:,} windows of {n_kept:,} genes; "
                           f"{int((calls == 'aneuploid').sum()):,} aneuploid",
        )
    finally:
        cleanup.close()
    return None
