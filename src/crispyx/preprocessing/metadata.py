"""Dataset metadata: gene-name standardisation, perturbation labels, and detection of the columns that hold them."""

from __future__ import annotations

import logging
import re as _re
from pathlib import Path
from typing import Literal

import anndata as ad
import pandas as pd

from .._core import messages as _messages
from .._core.checkpoint import reuse_mismatch, run_fingerprint, stamp, write_stamp
from .._core.grouping import as_text, label_strings
from ..io.backed import (
    ENSEMBL_PREFIXES,
    AnnData,
    _validate_gene_symbols,
    read_backed,
    resolve_control_label,
    resolve_data_path,
)
from ..io.convert import _replace_on_success, _write_linked_h5ad
from ..io.h5 import load_obs, load_var, write_obs_columns, write_var

logger = logging.getLogger(__name__)


def standardize_dataset(
    dataset_path: Path | str,
    perturbation_column: str,
    control_label: str | None,
    gene_name_column: str | None,
    output_dir: Path | str,
    force: bool = False,
) -> Path:
    """Standardize dataset column names and control labels with caching.
    
    Creates a standardized version of the dataset with:
    - perturbation_column renamed to 'perturbation'
    - control labels standardized to 'control'
    - gene_name_column set as var.index if specified

    Only the metadata changes, so only the metadata is written: the
    standardized file's ``X``, layers and ``raw.X`` are HDF5 external links
    into ``dataset_path`` (named relative to the cache directory), which
    anndata and crispyx read transparently. It therefore costs megabytes, not
    a copy of the counts, and needs ``dataset_path`` (the file it points to,
    if it is a symlink) to stay where it is relative to the cache directory:
    after a move that separates them, pass ``force=True``. A changed source
    is detected by the cache's fingerprint and re-standardized.
    
    Standardized files are cached in {output_dir}/.cache/ and reused
    unless force=True.
    
    Parameters
    ----------
    dataset_path
        Path to original dataset (.h5ad file).
    perturbation_column
        Name of perturbation column in original dataset.
    control_label
        Control label to standardize. If None, auto-detects.
    gene_name_column
        Gene name column to use as var.index. If None, uses existing var.index.
    output_dir
        Directory for cached standardized files.
    force
        If True, regenerate standardized file even if cache exists.
    
    Returns
    -------
    Path
        Path to standardized dataset (either cached or newly created).
    
    Examples
    --------
    >>> standardized_path = standardize_dataset(
    ...     "data/original.h5ad",
    ...     perturbation_column="gene",
    ...     control_label=None,
    ...     gene_name_column="gene_symbols",
    ...     output_dir="results",
    ...     force=False
    ... )
    """
    import datetime
    
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    standardized_path = cache_dir / f"standardized_{dataset_path.stem}.h5ad"

    # The cache is keyed by file name alone, so it is reused only when it
    # was made from this exact source with these arguments.
    fingerprint = run_fingerprint(
        dataset_path,
        params={
            "perturbation_column": perturbation_column,
            "control_label": control_label,
            "gene_name_column": gene_name_column,
        },
    )
    if standardized_path.exists() and not force:
        reason = reuse_mismatch(standardized_path, "standardized", fingerprint)
        if reason is None:
            logger.info(f"Using cached standardized dataset: {standardized_path}")
            return standardized_path
        logger.info(f"Not reusing cached standardized dataset {standardized_path}: {reason}")
    
    logger.info(f"Standardizing dataset: {dataset_path.name}")
    logger.info(f"  - Perturbation column: '{perturbation_column}' → 'perturbation'")
    
    # Track standardization metadata
    metadata = {
        "original_path": str(dataset_path),
        "standardization_timestamp": datetime.datetime.now().isoformat(),
        "column_mappings": {},
        "label_mappings": {},
    }
    
    # Read obs/var metadata only (without loading X into memory)
    adata = read_backed(dataset_path)
    obs_df = adata.obs.copy()
    var_df = adata.var.copy()
    uns_dict = dict(adata.uns)  # shallow copy of uns
    adata.file.close()
    
    # Standardize perturbation column in obs
    if perturbation_column != "perturbation":
        if perturbation_column not in obs_df.columns:
            raise KeyError(
                f"Perturbation column '{perturbation_column}' not found. "
                f"Available: {list(obs_df.columns)}"
            )
        obs_df = obs_df.rename(columns={perturbation_column: "perturbation"})
        metadata["column_mappings"]["perturbation"] = perturbation_column
        logger.info(f"  - Renamed '{perturbation_column}' → 'perturbation'")
    
    # Standardize control label
    labels = label_strings(obs_df["perturbation"])
    detected_control = resolve_control_label(labels, control_label, verbose=False)
    
    if detected_control != "control":
        obs_df["perturbation"] = as_text(obs_df["perturbation"]).replace({detected_control: "control"})
        metadata["label_mappings"][detected_control] = "control"
        logger.info(f"  - Standardized control: '{detected_control}' → 'control'")
    else:
        logger.info("  - Control label already standardized: 'control'")
    
    # Standardize gene names in var
    if gene_name_column is not None:
        if gene_name_column in var_df.columns:
            if not (var_df.index == var_df[gene_name_column]).all():
                names = pd.Index(var_df[gene_name_column], dtype=object).rename(None)  # none: the gene keeps its var_name
                var_df.index = names.where(names.notna(), var_df.index).astype(str)
                metadata["column_mappings"]["var.index"] = gene_name_column
                logger.info(f"  - Set var.index from '{gene_name_column}'")
        else:
            logger.warning(
                f"Gene column '{gene_name_column}' not found in var. "
                f"Using existing var.index."
            )
    
    # Store metadata
    if "standardization_metadata" not in uns_dict:
        uns_dict["standardization_metadata"] = {}
    uns_dict["standardization_metadata"].update(metadata)
    
    # Only the metadata changes: the matrices are linked, not copied.
    logger.info("  - Writing standardized metadata, linking the source's matrices...")
    with _replace_on_success(standardized_path) as partial:
        _write_linked_h5ad(dataset_path, partial, obs=obs_df, var=var_df, uns=uns_dict)
        write_stamp(partial, stamp("standardized", fingerprint))
    
    logger.info(f"Saved standardized dataset: {standardized_path}")
    
    return standardized_path


# =============================================================================
# Gene name standardisation
# =============================================================================

def standardise_gene_names(
    path: str | Path,
    *,
    column: str | None = None,
    strip_version: bool = True,
    normalise_mt_prefix: bool = True,
    lookup_symbols: bool = False,
    species: str = "human",
    unmapped_action: Literal["keep", "error", "warn"] = "warn",
    inplace: bool = True,
) -> "pd.Series | None":
    """Standardise gene identifiers in the var metadata table.

    Applies a deterministic normalisation pipeline:

    1. Strip Ensembl version suffixes (``ENSG00000123.4`` → ``ENSG00000123``).
    2. Normalise ``mt-`` prefix to ``MT-`` (human mitochondrial convention).
    3. Optionally resolve Ensembl IDs to HGNC symbols via ``mygene``
       (requires ``pip install mygene``). A ``tqdm`` progress bar is shown
       during batched lookups.

    Parameters
    ----------
    path
        Path to the h5ad file.
    column
        var column to normalise. ``None`` normalises the index (var_names).
    strip_version
        Strip ``".N"`` Ensembl version suffixes.
    normalise_mt_prefix
        Convert lower-case ``mt-`` prefix to ``MT-``.
    lookup_symbols
        If True, query ``mygene`` to map Ensembl IDs → gene symbols.
    species
        Species string passed to ``mygene`` (default ``"human"``).
    unmapped_action
        What to do for IDs not found by mygene: ``"keep"`` leaves them
        unchanged, ``"warn"`` emits a warning, ``"error"`` raises.
    inplace
        If True, write the result back to the file and return ``None``.
        If False, return a Series without modifying the file.

    Returns
    -------
    pd.Series or None
        Normalised gene names when ``inplace=False``, else ``None``.
    """
    path = Path(path)
    df = load_var(path)

    if column is None:
        names = pd.Series(df.index.astype(str).to_numpy(), name="_index")
    else:
        if column not in df.columns:
            raise KeyError(
                f"Column '{column}' not found in var. "
                f"Available: {list(df.columns)}"
            )
        names = as_text(df[column])  # a gene without a name keeps none

    # Step 1: strip Ensembl version suffix
    if strip_version:
        names = names.str.replace(r"\.\d+$", "", regex=True)

    # Step 2: normalise mt- prefix
    if normalise_mt_prefix:
        names = names.str.replace(r"^mt-", "MT-", regex=True)

    # Step 3: optional online lookup via mygene
    if lookup_symbols:
        try:
            import mygene  # type: ignore[import]
        except ImportError:
            raise ImportError(
                "The 'mygene' package is required for online symbol lookup. "
                "Install it with: pip install mygene"
            ) from None
        mg = mygene.MyGeneInfo()
        unique_ids = names.unique().tolist()
        symbol_map: dict[str, str] = {}
        batch_size = 1000
        batches = list(range(0, len(unique_ids), batch_size))
        try:
            from tqdm import tqdm as _tqdm  # type: ignore[import]
            it = _tqdm(batches, desc="mygene lookup", unit="batch")
        except ImportError:
            it = iter(batches)
        for start in it:
            batch = unique_ids[start : start + batch_size]
            hits = mg.querymany(
                batch,
                scopes="ensembl.gene,symbol",
                fields="symbol",
                species=species,
                verbose=False,
                as_dataframe=False,
            )
            for hit in hits:
                query_id = hit.get("query", "")
                symbol = hit.get("symbol", "")
                if symbol and not hit.get("notfound", False):
                    symbol_map[query_id] = symbol
        unmapped = [i for i in unique_ids if i not in symbol_map]
        if unmapped:
            msg = f"{len(unmapped)} gene IDs could not be mapped to symbols."
            if unmapped_action == "error":
                raise ValueError(msg + f" First 10: {unmapped[:10]}")
            elif unmapped_action == "warn":
                logger.warning("%s They will be left unchanged.", msg)
        names = names.map(lambda x: symbol_map.get(x, x))

    if not inplace:
        return names

    if column is None:
        df.index = pd.Index(names.to_numpy(), name=df.index.name)
    else:
        df[column] = names.to_numpy()

    write_var(path, df)
    return None


# =============================================================================
# Perturbation label normalisation
# =============================================================================

_DEFAULT_CONTROL_ALIASES: frozenset[str] = frozenset({
    "ntc", "non-targeting", "non_targeting", "nontarget", "non-target",
    "non_target", "control", "ctrl", "scramble", "scrambled",
    "non-targeting control", "non-targeting-control",
})


def normalise_perturbation_labels(
    path: str | Path,
    column: str,
    *,
    strip_prefixes: list[str] | None = None,
    strip_suffixes: list[str] | None = None,
    strip_suffix_regex: str | None = None,
    target_pattern: str | None = None,
    control_aliases: list[str] | None = None,
    canonical_control: str = "NTC",
    inplace: bool = True,
) -> "pd.Series | None":
    """Normalise perturbation labels stored in an obs column.

    Applies transformations in order:

    1. Strip specified prefixes via vectorised ``pd.Series.str.replace``.
    2. Strip specified suffixes via vectorised ``pd.Series.str.replace``.
    3. Apply a custom regex substitution (``strip_suffix_regex``).
    4. Replace each label that matches ``target_pattern`` by its one capture
       group, the target gene; labels that do not match are left as they are.
    5. Map known control aliases to ``canonical_control``.

    Guide names put the target gene first and the rest after a separator
    (``NKX2-5_-_172659581.23-P1P2``, ``sgHLA-B-2``, ``HLA_B_GTGGGAGCCTGG...``),
    so a pattern anchored on the *rest* keeps the gene whole; splitting at the
    first separator truncates ``NKX2-5`` to ``NKX2`` and merges ``HLA-A`` and
    ``HLA-B`` into one ``HLA``. Write the pattern for the library's grammar,
    e.g. ``r"^(.+?)_[+-]_\\d+"`` for hCRISPRi-v2 names or
    ``r"^(.+)_[ACGT]{18,25}$"`` for ``GENE_spacer`` names, and check the
    result with :func:`crispyx.pp.check_data`.

    Parameters
    ----------
    path
        Path to the h5ad file.
    column
        obs column containing perturbation labels.
    strip_prefixes
        List of prefix strings to remove (e.g. ``["sg-", "sg"]``).
    strip_suffixes
        List of suffix strings to remove (e.g. ``["_KO", "_KD", "_P1P2"]``).
    strip_suffix_regex
        A Python regex applied via ``pd.Series.str.replace`` after
        prefix/suffix stripping.
    target_pattern
        A Python regex with exactly one capture group. A label that matches
        (``re.search``) becomes the group's text; one that does not is left
        unchanged, so control names pass through to step 5.
    control_aliases
        Additional strings (case-insensitive) treated as control labels.
        The built-in aliases (``ntc``, ``ctrl``, ``scramble``, …) are always
        included.
    canonical_control
        Canonical control label substituted for all matched aliases.
    inplace
        If True, write result back and return ``None``.
        If False, return a Series without modifying the file.

    Returns
    -------
    pd.Series or None
        Normalised labels when ``inplace=False``, else ``None``.
    """
    path = Path(path)
    df = load_obs(path)

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in obs. "
            f"Available: {list(df.columns)}"
        )
    labels = as_text(df[column])  # a cell without a label keeps none

    # Step 1: strip prefixes (vectorised)
    if strip_prefixes:
        for prefix in strip_prefixes:
            labels = labels.str.replace(
                "^" + _re.escape(prefix), "", regex=True
            )

    # Step 2: strip suffixes (vectorised)
    if strip_suffixes:
        for suffix in strip_suffixes:
            labels = labels.str.replace(
                _re.escape(suffix) + "$", "", regex=True
            )

    # Step 3: custom regex substitution (vectorised)
    if strip_suffix_regex:
        labels = labels.str.replace(strip_suffix_regex, "", regex=True)

    # Step 4: the target gene out of a guide name
    if target_pattern is not None:
        if _re.compile(target_pattern).groups != 1:
            raise ValueError("target_pattern must have exactly one capture group, the target gene")
        target = labels.str.extract(target_pattern, expand=False)
        labels = labels.where(target.isna(), target)

    # Step 5: unify control labels
    all_aliases = set(_DEFAULT_CONTROL_ALIASES)
    if control_aliases:
        all_aliases.update(a.lower() for a in control_aliases)
    is_control = labels.str.lower().isin(all_aliases)
    labels = labels.where(~is_control, other=canonical_control)

    if not inplace:
        return labels

    categorical = isinstance(df[column].dtype, pd.CategoricalDtype)
    write_obs_columns(path, {column: pd.Categorical(labels.to_numpy()) if categorical else labels.to_numpy()})
    return None


# =============================================================================
# Auto-detection of metadata columns
# =============================================================================

_PERTURBATION_COL_ALIASES: frozenset[str] = frozenset({
    "perturbation", "gene", "gene_target", "condition",
    "guide_identity", "target_gene_name", "gene_name", "sgrna",
    "guide", "guide_id", "sgrna_name", "target",
})

_GENE_SYMBOL_COL_ALIASES: frozenset[str] = frozenset({
    "gene_symbols", "gene_name", "gene", "symbol",
    "hgnc_symbol", "gene_symbol", "feature_name",
})

#: Columns named for identifiers, which are never the symbol column
#: whatever their values look like (``E1``, ``LOC101``, ``FBgn0000008``).
_GENE_ID_COL_ALIASES: frozenset[str] = frozenset({
    "gene_ids", "gene_id", "ensembl_id", "ensembl_gene_id", "feature_id", "feature_ids", "id", "ids",
})

_CTRL_TERMS: frozenset[str] = frozenset({
    "ctrl", "control", "nontarget", "non-target", "non_target",
    "ntc", "scramble", "scrambled",
})


def detect_perturbation_column(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    control_label: str | None = None,
    min_unique: int = 2,
    verbose: int | bool = True,
) -> str | None:
    """Heuristically identify the obs column containing perturbation labels.

    Scoring:

    * +3 if column name matches known aliases (``perturbation``,
      ``gene_target``, …).
    * +2 if dtype is categorical or object.
    * +1 if unique-value count is in [``min_unique``, 5000].
    * +2 if at least one value matches a known control synonym or
      ``control_label`` when provided.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.io.backed.AnnData`, or path to h5ad file.
    control_label
        Known control label; boosts the score for columns containing it.
    min_unique
        Minimum number of unique values required for the +1 bonus.
    verbose
        Log the detected column name.

    Returns
    -------
    str or None
        Column name with the highest score, or ``None`` if no column scores
        above zero.
    """
    path = resolve_data_path(adata)
    obs = load_obs(path)

    scores: dict[str, int] = {}
    for col in obs.columns:
        score = 0
        if col.lower() in _PERTURBATION_COL_ALIASES:
            score += 3
        dtype = obs[col].dtype
        if isinstance(dtype, (pd.CategoricalDtype, pd.StringDtype)) or dtype == object:
            score += 2
        try:
            n_unique = int(obs[col].nunique())
        except Exception:
            n_unique = 0
        if min_unique <= n_unique <= 5000:
            score += 1
        lower_vals = obs[col].astype(str).str.lower()
        if control_label is not None:
            if (lower_vals == control_label.lower()).any():
                score += 2
        else:
            if lower_vals.isin(_CTRL_TERMS).any():
                score += 2
        scores[col] = score

    if not scores:
        return None
    best_col, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score <= 0:
        return None
    if verbose:
        logger.info(
            "Detected perturbation column: '%s' (score=%d).", best_col, best_score
        )
    _messages.vprint(
        verbose, "detect_perturbation_column", f"Detected '{best_col}' (score={best_score})",
    )
    return best_col


def detect_gene_symbol_column(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    verbose: int | bool = True,
) -> str | None:
    """Heuristically identify the var column containing gene symbols.

    Only a text column can hold gene names, and unless it is named for them
    (``gene_symbols``, ``symbol``, …) its values must be mostly distinct: a
    numeric or boolean column (``n_cells``, ``highly_variable``) and a label
    many genes share (``feature_types``, a chromosome) are not candidates.
    Nor is a column named for identifiers (``gene_ids``, ``feature_id``, …):
    only Ensembl IDs can be told from symbols by their values. Missing
    values do not count against a column.

    Scoring of the candidates:

    * +3 if column name matches known aliases (``gene_symbols``, ``symbol``, …).
    * +2 if values pass ``_validate_gene_symbols`` without error.
    * +1 if values do **not** start with Ensembl prefixes.

    Returns ``None`` when no column qualifies, which signals that
    ``var_names`` should be used as a fallback.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.io.backed.AnnData`, or path to h5ad file.
    verbose
        Log the detected column name.

    Returns
    -------
    str or None
    """
    path = resolve_data_path(adata)
    var = load_var(path)

    ensembl_3 = frozenset(p[:3].upper() for p in ENSEMBL_PREFIXES)
    scores: dict[str, int] = {}
    for col in var.columns:
        named = col.lower() in _GENE_SYMBOL_COL_ALIASES
        present = var[col].dropna()
        if (
            pd.api.types.is_numeric_dtype(var[col].dtype)
            or col.lower() in _GENE_ID_COL_ALIASES
            or (not named and present.nunique() <= len(present) / 2)
        ):
            continue
        score = 0
        if named:
            score += 3
        try:
            _validate_gene_symbols(var[col].astype(str))
            score += 2
        except ValueError:
            pass
        prefixes = var[col].astype(str).str.upper().str.slice(0, 3)
        if not prefixes.isin(ensembl_3).any():
            score += 1
        scores[col] = score

    if not scores:
        return None
    best_col, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score <= 0:
        return None
    if verbose:
        logger.info(
            "Detected gene symbol column: '%s' (score=%d).", best_col, best_score
        )
    _messages.vprint(
        verbose, "detect_gene_symbol_column", f"Detected '{best_col}' (score={best_score})",
    )
    return best_col


def infer_columns(
    adata: "str | Path | AnnData | ad.AnnData",
    *,
    control_label: str | None = None,
    verbose: int | bool = True,
) -> dict[str, str | None]:
    """Detect perturbation and gene-symbol columns in a single call.

    Parameters
    ----------
    adata
        Backed AnnData, :class:`~crispyx.io.backed.AnnData`, or path to h5ad file.
    control_label
        Known control label forwarded to :func:`detect_perturbation_column`.
    verbose
        Log detected column names.

    Returns
    -------
    dict
        ``{"perturbation_column": ..., "gene_name_column": ...}`` where each
        value is the detected column name or ``None``.
    """
    return {
        "perturbation_column": detect_perturbation_column(
            adata, control_label=control_label, verbose=verbose
        ),
        "gene_name_column": detect_gene_symbol_column(adata, verbose=verbose),
    }
