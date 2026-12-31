"""Importers: text tables, Matrix Market and 10x files, written to ``.h5ad`` in bounded memory."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Iterator, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import sparse_dataset, write_elem

from .._core import messages as _messages
from .._core.budget import (
    _EvictEvery,
    _releasing,
    _resolve_memory_limit_bytes,
    estimate_sparse_output_bytes,
    release_freed_memory,
    warn_if_disk_space_low,
)
from .._core.checkpoint import _create_progress_context, reusable, run_fingerprint, stamp, write_stamp
from .backed import AnnData, _refuse_overwriting_input
from .convert import _SPILL_READ_ITEMS, _conversion_buffer_budget_bytes, _convert_layout, _replace_on_success
from .files import _file_identity, scratch
from .stream import _contiguous_bands, _ensure_csr, _x_copy_bytes

_TEXT_BLOCK_LINES = 65536  # lines held before a block is written: each also holds small Python objects


def _text_stream(raw):
    """A text stream over the binary file ``raw``, decompressed by its name's
    suffix (``.gz``, ``.bz2``); ``raw.tell()`` keeps counting the bytes read
    from the file itself."""
    import io
    suffix = Path(raw.name).suffix
    if suffix == ".gz":
        import gzip
        return io.TextIOWrapper(gzip.GzipFile(fileobj=raw))
    if suffix == ".bz2":
        import bz2
        return io.TextIOWrapper(bz2.BZ2File(raw))
    return io.TextIOWrapper(raw)


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _append_sparse_block(h5: h5py.File, block: sp.spmatrix, key: str = "X") -> None:
    """Append ``block`` to the compressed-sparse matrix at ``key`` of the open
    h5ad ``h5`` along its compressed axis, creating it from the first block."""
    if key in h5:
        sparse_dataset(h5[key]).append(block)
    else:
        # int64 indptr: room for over 2**31 non-zeros. Set on a shallow copy, which leaves the
        # caller's matrix untouched; the constructor would narrow it back to int32.
        block = type(block)((block.data, block.indices, block.indptr), shape=block.shape, copy=False)
        block.indptr = block.indptr.astype(np.int64)
        parent, _, name = key.rpartition("/")  # anndata takes no "/" in a key
        write_elem(h5[parent] if parent else h5, name, block)


def _obs_column_kind(column: pd.Series) -> str:
    """What an ``obs`` column holds, as far as stacking blocks of it goes:
    numbers of any width stack, as do categoricals of any categories of
    one kind; a column of numbers in one block and strings in another
    does not."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return f"categorical of {_obs_column_kind(pd.Series(dtype.categories))}"
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    kind = pd.api.types.infer_dtype(column, skipna=True)
    return "string" if kind in ("string", "empty") else kind


class H5adWriter:
    """An h5ad file written a block of cells at a time, never held whole.

    For cells that arrive in batches -- a model generating them, a
    simulation, a conversion from another format -- where building the
    whole matrix in memory before :meth:`anndata.AnnData.write_h5ad` would
    not fit::

        with cx.H5adWriter("generated.h5ad", var=var) as writer:
            for x_block, obs_block, counts_block in batches:
                writer.append(x_block, obs=obs_block, layers={"counts": counts_block})

    Each block (dense or sparse, cells x ``var``) is stored as CSR with its
    zeros dropped, cast to ``dtype``, and appended to ``X`` on disk; the
    layers and ``obs`` columns of the first block are the file's, and every
    later block must have the same ones (layers in any order). ``var`` and
    ``uns`` are written when the writer opens; ``obs`` is kept in memory
    (one row per cell) and written when it closes, each categorical
    column with the categories of every block in order of appearance. The file
    appears at ``path`` only then: an exception inside the ``with`` block,
    or a writer never closed, leaves nothing there. Memory: one block and
    its CSR copy, plus ``obs``. A writer closed with no block appended
    writes a file of no cells.

    Parameters
    ----------
    path
        The h5ad file to write; an existing file is replaced on close.
    var
        The genes (features): every block has one column per row of it.
    dtype
        The values' type in ``X`` and every layer.
    uns
        Written to ``uns`` as the writer opens.
    verbose
        Print the cells and genes written on close.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        var: pd.DataFrame,
        dtype: str | np.dtype = "float32",
        uns: dict | None = None,
        verbose: int | bool = True,
    ) -> None:
        self.path = Path(path)
        self.var = var.copy()
        self.var.index = self.var.index.astype(str)
        self.dtype = np.dtype(dtype)
        if self.dtype == np.float16:
            raise ValueError("H5adWriter: dtype float16 is not supported (scipy.sparse has none); use float32")
        self.uns = dict(uns or {})
        self.verbose = verbose
        self._obs: list[pd.DataFrame] = []
        self._names: set[str] = set()
        self._layers: tuple[str, ...] | None = None
        self._n_obs = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._replace = _replace_on_success(self.path)
        self._partial = self._replace.__enter__()
        self._h5: h5py.File | None = h5py.File(self._partial, "w")
        self._h5.attrs["encoding-type"], self._h5.attrs["encoding-version"] = "anndata", "0.1.0"
        self._evict = _EvictEvery(self._partial)
        try:  # given now, so a value h5ad cannot hold fails before any block is written
            holder = ad.AnnData(var=self.var)
            holder.strings_to_categoricals()  # text with missing values, as AnnData.write stores it
            write_elem(self._h5, "var", holder.var)
            write_elem(self._h5, "uns", self.uns)
        except BaseException as error:
            self._abort(type(error), error, error.__traceback__)
            raise

    def __enter__(self) -> "H5adWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._h5 is None:  # closed inside the block: the file is in place
            return
        if exc_type is None:
            self.close()
        else:
            self._abort(exc_type, exc, tb)

    def __del__(self) -> None:  # a writer dropped unclosed leaves no partial file
        if getattr(self, "_h5", None) is not None:
            try:
                self._abort(RuntimeError, RuntimeError("H5adWriter dropped without close()"), None)
            except Exception:
                pass

    def _abort(self, exc_type, exc, tb) -> None:
        """Close the partial file and remove it."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        self._replace.__exit__(exc_type, exc, tb)

    def _block(self, matrix, what: str) -> sp.csr_matrix:
        """``matrix`` as a canonical CSR block of ``dtype`` without stored zeros."""
        if not sp.issparse(matrix):
            matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.var):
            raise ValueError(
                f"H5adWriter: {what} has shape {matrix.shape}; every block has {len(self.var)} columns, one per var row"
            )
        block = _ensure_csr(matrix, dtype=self.dtype)
        if block is matrix and (not block.has_canonical_format or not block.data.all()):
            block = block.copy()  # not the caller's matrix
        if not block.has_canonical_format:
            block.sum_duplicates()
        block.eliminate_zeros()
        return block

    def append(self, X, *, obs: pd.DataFrame | None = None, layers: dict | None = None) -> None:
        """Add a block of cells. ``obs`` has one row per cell (its index the
        cell names, which must not repeat over the file); without it the
        cells are numbered on from the last block."""
        if self._h5 is None:
            raise ValueError("H5adWriter: append after close")
        block = self._block(X, "X")
        n = block.shape[0]
        layers = dict(layers or {})
        if any("/" in str(key) for key in layers):
            raise ValueError(f"H5adWriter: layer names cannot hold '/' (an HDF5 path separator): {list(layers)}")
        if self._layers is not None and set(layers) != set(self._layers):
            raise ValueError(f"H5adWriter: a block with layers {list(layers)}; the file's are {list(self._layers)}")
        layer_blocks = {key: self._block(value, f"layers[{key!r}]") for key, value in layers.items()}
        for key, value in layer_blocks.items():
            if value.shape[0] != n:
                raise ValueError(f"H5adWriter: layers[{key!r}] has {value.shape[0]} rows for {n} cells in X")
        if obs is None:
            obs = pd.DataFrame(index=pd.Index([str(i) for i in range(self._n_obs, self._n_obs + n)]))
        elif len(obs) != n:
            raise ValueError(f"H5adWriter: obs has {len(obs)} rows for {n} cells in X")
        obs = obs.copy()
        obs.index = obs.index.astype(str)
        if self._obs:  # stacked on close: checked now, before more blocks are written
            first = self._obs[0]
            if list(obs.columns) != list(first.columns):
                raise ValueError(f"H5adWriter: a block with obs columns {list(obs.columns)}; the file's are "
                                 f"{list(first.columns)}")
            for col in obs.columns:
                kind, expected = _obs_column_kind(obs[col]), _obs_column_kind(first[col])
                if n and kind != expected:
                    raise ValueError(f"H5adWriter: obs[{col!r}] holds {kind} in this block, {expected} in the first")
        names = set(obs.index)
        repeated = (len(names) < n) or not self._names.isdisjoint(names)
        if repeated:
            raise ValueError("H5adWriter: cell names repeat; give each cell its own obs index")
        if n == 0:
            return
        _append_sparse_block(self._h5, block)
        if layer_blocks and "layers" not in self._h5:
            group = self._h5.create_group("layers")
            group.attrs["encoding-type"], group.attrs["encoding-version"] = "dict", "0.1.0"
        for key, value in layer_blocks.items():
            _append_sparse_block(self._h5, value, f"layers/{key}")
        self._evict(sum(b.nnz for b in (block, *layer_blocks.values())) * (self.dtype.itemsize + 4))
        if self._layers is None:  # set by the first block stored, as the obs columns
            self._layers = tuple(layers)
        self._names |= names
        self._obs.append(obs)
        self._n_obs += n

    def close(self) -> "AnnData":
        """Write ``obs`` and put the file at ``path``; returns it as a backed
        :class:`~crispyx.AnnData`."""
        if self._h5 is None:
            raise ValueError("H5adWriter: already closed")
        try:
            if "X" not in self._h5:
                write_elem(self._h5, "X", sp.csr_matrix((0, len(self.var)), dtype=self.dtype))
            obs = pd.concat(self._obs) if self._obs else pd.DataFrame(index=pd.Index([], dtype=str))
            for col in obs.columns:  # categories of every block in order of appearance, not object
                first = self._obs[0][col].dtype
                if isinstance(first, pd.CategoricalDtype):
                    categories = first.categories
                    for block in self._obs[1:]:
                        new = block[col].cat.categories
                        categories = categories.append(new[~new.isin(categories)])
                    obs[col] = pd.Categorical(obs[col], categories=categories, ordered=first.ordered)
            # Text columns with missing values become categoricals, as
            # AnnData.write stores them; h5ad has no other encoding for them.
            holder = ad.AnnData(obs=obs)
            holder.strings_to_categoricals()
            write_elem(self._h5, "obs", holder.obs)
            self._h5.close()
            self._h5 = None
        except BaseException as error:
            self._abort(type(error), error, error.__traceback__)
            raise
        self._replace.__exit__(None, None, None)
        _messages.print_done(
            self.verbose, "H5adWriter", f"{self._n_obs:,} cells × {len(self.var):,} genes written to {self.path}",
        )
        return AnnData(self.path)


def read_text(
    filename: str | Path,
    *,
    output_path: str | Path,
    delimiter: str | None = None,
    first_column_names: bool | None = None,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a text table of counts into an h5ad file, never holding it in memory.

    :func:`anndata.io.read_text` (Scanpy's ``sc.read_text``) with its
    names, defaults, header rules and parsing, for tables too large for
    memory: the table is read one line at a time and written to
    ``output_path`` as a CSR matrix in blocks sized to ``memory_limit_gb``.
    As in anndata, lines starting with ``#`` are comments; the first line
    holds the column names when its last field is not a number, else the
    last comment line does, else the columns are numbered; each line's
    first field is its row name when ``first_column_names`` is True, or,
    with None, when the first data line starts with something that is not
    a number; a first line one field shorter than the second is integer
    column names over integer row names; a header one field longer than
    the data drops its first name (the corner label); quotes around names
    are removed. Every data line must have as many values as the first,
    and every value must parse as ``dtype``.

    The file's rows are cells unless ``transpose`` is True, which takes them
    as genes, the layout of many published count tables (``.T`` after
    ``sc.read_text``). The genes are then written as columns of a scratch
    CSC file beside the output and turned into CSR as :func:`~crispyx.pp.convert_to_csr`
    does, which needs about twice the matrix's size on disk while it runs.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused, so a pipeline converts its
    table once (``force=True`` converts again).

    Parameters
    ----------
    filename
        The text file; ``.gz`` and ``.bz2`` are decompressed as read.
    output_path
        The h5ad file to write.
    delimiter
        The field separator; None splits at any run of whitespace.
    first_column_names
        Whether each line starts with its row name; None decides from the
        first data line.
    dtype
        The stored values' type.
    transpose
        Rows of the file are genes and columns cells.
    memory_limit_gb
        Bounds the block of non-zeros held before it is written, and with
        ``transpose`` the memory of the conversion to CSR (``None``: the
        memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    return _read_table(
        "read_text", filename, output_path=output_path, delimiter=delimiter, first_column_names=first_column_names,
        dtype=dtype, transpose=transpose, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def read_csv(
    filename: str | Path,
    *,
    output_path: str | Path,
    delimiter: str | None = ",",
    first_column_names: bool | None = None,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """:func:`read_text` with the delimiter ``","``, as :func:`anndata.io.read_csv`
    is to :func:`anndata.io.read_text`; the parameters are :func:`read_text`'s.

    Returns
    -------
    The output, backed.
    """
    return _read_table(
        "read_csv", filename, output_path=output_path, delimiter=delimiter, first_column_names=first_column_names,
        dtype=dtype, transpose=transpose, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def _read_table(
    name: str, filename, *, output_path, delimiter, first_column_names, dtype, transpose, memory_limit_gb, verbose,
    force,
) -> "AnnData":
    """:func:`read_text` and :func:`read_csv`, reporting as ``name``."""
    path = Path(filename)
    output_path = Path(output_path)
    _refuse_overwriting_input([path], output_path)
    fingerprint = run_fingerprint(path, params={
        "delimiter": delimiter, "first_column_names": first_column_names, "dtype": str(np.dtype(dtype)),
        "transpose": bool(transpose),
    })
    if not force and reusable(output_path, "text", fingerprint, verbose):
        return AnnData(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    # A block of non-zeros is held about three times over while it is written
    # (the lines' arrays, their concatenation, the sparse block): a tenth of
    # the budget for it.
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    block_nnz = int(np.clip(budget * 0.1 / (3 * (dtype.itemsize + 4)), 1e5, 1 << 26))
    with _replace_on_success(output_path) as partial:
        with ExitStack() as cleanup:
            work = partial
            if transpose:  # genes as rows: written as columns, then converted
                folder = cleanup.enter_context(scratch(name, output_path.parent, directory=True, verbose=verbose))
                work = folder / "genes_as_columns.h5ad"
            with open(path, "rb") as raw, _text_stream(raw) as handle, h5py.File(work, "w") as h5, \
                    _create_progress_context(max(1, path.stat().st_size >> 20), name, verbose, unit="MB") as pbar:
                h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
                evict = _EvictEvery(work, read=[path])
                comments: list[str] = []
                col_names: list[str] | None = None
                row_names: list[str] = []
                auto_names = first_column_names is None
                n_values = first_row = None  # set together, by the first data line
                indptr, indices, values = [0], [], []
                n_lines, read_mb = 0, 0

                def flush():
                    block = sp.csr_matrix(
                        (np.concatenate(values), np.concatenate(indices), np.asarray(indptr, dtype=np.int64)),
                        shape=(len(indptr) - 1, n_values),
                    )
                    block = block.T.tocsc() if transpose else block  # genes as columns
                    _append_sparse_block(h5, block)
                    evict(block.nnz * (dtype.itemsize + 4))
                    indptr[:] = [0]
                    indices.clear()
                    values.clear()

                def add(row: np.ndarray):
                    nonzero = np.flatnonzero(row)
                    indices.append(nonzero.astype(np.int32))
                    values.append(row[nonzero])
                    indptr.append(indptr[-1] + nonzero.size)

                for number, line in enumerate(handle, start=1):
                    line = line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    if n_lines == 0 and col_names is None and line.startswith("#"):
                        comment = line.lstrip("# ")
                        if comment:
                            comments.append(comment)
                        continue
                    fields = line.split(delimiter)
                    if n_lines == 0 and col_names is None:
                        if delimiter is not None and len(fields) == 1:
                            raise ValueError(f"{name}: did not find delimiter {delimiter!r} in the first line of {path}")
                        if not _is_float(fields[-1]):
                            col_names = fields
                            continue
                    if first_column_names is None:
                        first_column_names = not _is_float(fields[0])
                    if (n_lines == 1 and auto_names and not first_column_names and not row_names
                            and col_names is None and len(fields) == n_values + 1):
                        # anndata: integer column names over integer row names
                        col_names = [str(int(float(v))) for v in first_row]
                        indptr[:] = [0]
                        indices.clear()
                        values.clear()
                        n_lines, n_values, first_column_names = 0, None, True
                    if first_column_names:
                        row_names.append(fields[0].strip('"'))
                        fields = fields[1:]
                    try:
                        row = np.array(fields, dtype=dtype)
                    except ValueError as error:
                        raise ValueError(f"{name}: line {number} of {path}: {error}") from None
                    if row.size == 0:
                        raise ValueError(f"{name}: line {number} of {path} has no values")
                    if n_values is None:
                        n_values, first_row = row.size, row
                    elif row.size != n_values:
                        raise ValueError(f"{name}: line {number} of {path} has {row.size} values; the first had {n_values}")
                    add(row)
                    n_lines += 1
                    if n_lines > 1 and (indptr[-1] >= block_nnz or len(indptr) > _TEXT_BLOCK_LINES):
                        flush()
                    done_mb = raw.tell() >> 20
                    if done_mb > read_mb:
                        pbar.update(done_mb - read_mb)
                        evict((done_mb - read_mb) << 20)
                        read_mb = done_mb
                pbar.update(max(1, path.stat().st_size >> 20) - read_mb)  # a file under 1 MiB
                if n_values is None:
                    raise ValueError(f"{name}: {path} has no data lines")
                if len(indptr) > 1 or "X" not in h5:
                    flush()

                if col_names is None:
                    col_names = comments[-1].split() if comments else [str(i) for i in range(n_values)]
                if len(col_names) == n_values + 1:
                    col_names = col_names[1:]
                if len(col_names) != n_values:
                    raise ValueError(f"{name}: {len(col_names)} column names for {n_values} values per line in {path}")
                col_index = pd.Index([c.strip('"') for c in col_names], dtype=str)
                row_index = pd.Index(row_names if row_names else [str(i) for i in range(n_lines)], dtype=str)
                cells, genes = (col_index, row_index) if transpose else (row_index, col_index)
                write_elem(h5, "obs", pd.DataFrame(index=cells))
                write_elem(h5, "var", pd.DataFrame(index=genes))
                write_elem(h5, "uns", {})
            if transpose:
                warn_if_disk_space_low(_x_copy_bytes(work), partial, context=name)
                _convert_layout(
                    work, partial, "csr", keys=("X",), carry=True, chunk_size=None,
                    memory_limit_gb=memory_limit_gb, verbose=False, fn_name=name,
                )
        write_stamp(partial, stamp("text", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {len(cells):,} cells x {len(genes):,} genes")
    return AnnData(output_path)


#: Entries parsed per block at most.
_MTX_BLOCK_ENTRIES = 1 << 24

#: Bytes a block holds per entry: pandas' parsed columns and parser buffers
#: (about 90, measured), their zero-based copies and the spill records.
_MTX_ENTRY_BYTES = 160


def _mtx_header(handle, name: str, path: Path) -> tuple[int, int, int, str]:
    """``(rows, columns, entries, field)`` of the MatrixMarket coordinate
    file open as the text stream ``handle``, which is left at the first
    entry; ``field`` is ``"integer"`` or ``"real"``."""
    banner = handle.readline().lower().split()
    if banner[:3] != ["%%matrixmarket", "matrix", "coordinate"] or len(banner) != 5:
        raise ValueError(
            f"{name}: {path} does not start with a '%%MatrixMarket matrix coordinate' header"
        )
    if banner[3] not in ("integer", "real") or banner[4] != "general":
        raise ValueError(
            f"{name}: {path} is a '{banner[3]} {banner[4]}' matrix; only 'integer' or 'real' "
            "'general' ones are streamed (scipy.io.mmread reads the others, in memory)"
        )
    for line in handle:
        if line.startswith("%") or not line.strip():
            continue
        try:
            n_rows, n_cols, n_entries = (int(field) for field in line.split())
            if min(n_rows, n_cols, n_entries) < 0:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"{name}: {path}: expected 'rows columns entries' after the header, found {line.strip()!r}"
            ) from None
        return n_rows, n_cols, n_entries, banner[3]
    raise ValueError(f"{name}: {path} has no 'rows columns entries' line")


# pandas 3.1 parses every float correctly rounded and deprecates choosing a
# converter (float_precision, which pandas 4 removes); before 3.1 the
# correctly rounded one is "round_trip". Drop once crispyx requires pandas 3.1.
_EXACT_FLOATS = {"float_precision": "round_trip"} if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1) else {}


def _mtx_blocks(handle, name: str, path: Path, dtype: np.dtype, block_entries: int, exact: bool):
    """``(rows, columns, values)`` of the entries left in ``handle``, a block
    at a time: one-based int64 indices as written, values as ``dtype``.
    Raises on a line that is not three numbers and on a value ``dtype``
    cannot hold. ``exact`` parses decimal values with correct rounding, as
    ``scipy.io.mmread`` does; before pandas 3.1, whose one converter rounds
    correctly, the default converter is a third faster and can be one unit in
    the last place off, which integers never are."""
    # pandas casts to a narrower integer by wrapping around, so integers are
    # parsed as int64 and checked. A fourth name with index_col=False keeps a
    # line's fields in place: without them, pandas takes the first field of a
    # four-field line for an index and reads the other three. Only an absent
    # field is missing: pandas' words for a missing value (NA, null, ...)
    # would hide a fourth field that is one of them.
    integer = dtype.kind in "iu"
    names = ["row", "col", "value", "extra"]
    reader = pd.read_csv(
        handle, sep=r"\s+", header=None, names=names, index_col=False,
        dtype={"row": np.int64, "col": np.int64, "value": np.int64 if integer else dtype}, chunksize=block_entries,
        keep_default_na=False, na_values={name: [""] for name in names}, **(_EXACT_FLOATS if exact else {}),
    )
    while True:
        try:
            frame = next(reader)
        except StopIteration:
            return
        except (ValueError, OverflowError) as error:  # a field that is not a number, or too many fields
            raise ValueError(f"{name}: {path}: {error}") from None
        if not len(frame):  # no entries at all: pandas yields one empty block
            continue
        if frame["extra"].notna().any():
            raise ValueError(f"{name}: {path} has a line with more than three fields")
        values = frame["value"].to_numpy()
        if integer:
            limits = np.iinfo(dtype)
            if values.min() < limits.min or values.max() > limits.max:
                raise ValueError(f"{name}: {path} has a value that does not fit dtype {dtype}")
            values = values.astype(dtype)
        elif np.isnan(values).any():
            raise ValueError(f"{name}: {path} has an entry without a value")
        elif np.isinf(values).any():
            raise ValueError(f"{name}: {path} has a value that does not fit dtype {dtype}")
        yield frame["row"].to_numpy(), frame["col"].to_numpy(), values
        del frame, values  # or the block stays while the next is parsed


def _spilled_records(path: Path, record_dtype: np.dtype, count: int) -> Iterator[np.ndarray]:
    """The records of a spill file, ``count`` at a time."""
    with open(path, "rb") as handle:
        while True:
            records = np.fromfile(handle, dtype=record_dtype, count=count)
            if not records.size:
                return
            yield records


def _append_mtx_band(
    h5: h5py.File, path: Path, record_dtype: np.dtype, lo: int, hi: int, n_genes: int, max_items: int,
    evict: _EvictEvery, source: str,
) -> None:
    """Append the cells ``[lo, hi)``, whose ``(cell, gene, value)`` records
    were spilled to ``path``, to the CSR ``X`` of ``h5``: columns sorted,
    duplicate entries summed. One block when the records fit ``max_items``;
    else the cells are split by their counts into parts that do, and the
    file is read once per part, in pieces no larger than a part. Each array
    is dropped as soon as the next step has what it needs, so a block is
    never held beside the next one's records. ``source`` names the matrix
    file in the error raised when summed duplicates do not fit the dtype."""
    spans = [(lo, hi)]
    piece = min(_SPILL_READ_ITEMS, max_items)
    if path.stat().st_size // record_dtype.itemsize > max_items:
        counts = np.zeros(hi - lo, dtype=np.int64)
        for records in _spilled_records(path, record_dtype, piece):
            counts += np.bincount(records["cell"] - lo, minlength=hi - lo)
        spans = [(lo + a, lo + b) for a, b in _contiguous_bands(counts, per_item_bytes=1, budget_bytes=max_items)]
    for a, b in spans:
        if len(spans) == 1:
            records = np.fromfile(path, dtype=record_dtype)
        else:
            records = np.concatenate([
                part[(part["cell"] >= a) & (part["cell"] < b)] for part in _spilled_records(path, record_dtype, piece)
            ])
        # Contiguous copies of the fields, so the records can be freed before
        # scipy builds the block from them.
        cells, genes, values = records["cell"] - a, records["gene"].copy(), records["value"].copy()
        del records
        block = sp.csr_matrix((values, (cells, genes)), shape=(b - a, n_genes))
        if block.nnz < values.size:
            # Duplicate entries were summed, in the stored dtype: each fitted
            # it, their sum may not (integers wrap, float32 goes to inf).
            if values.dtype.kind in "iu" and values.dtype.itemsize < 8:
                sums = sp.csr_matrix((values.astype(np.int64), (cells, genes)), shape=block.shape).data
                limits = np.iinfo(values.dtype)
                fits = sums.size == 0 or (sums.min() >= limits.min and sums.max() <= limits.max)
            elif values.dtype.kind in "iu":
                # A 64-bit sum wraps in int64 as well: sum the halves of
                # value = high * 2**32 + low apart, and look at the upper one.
                high, low = (
                    sp.csr_matrix((half.astype(np.int64), (cells, genes)), shape=block.shape).data
                    for half in (values >> 32, values & 0xFFFFFFFF)
                )
                upper = high + (low >> 32)
                bound = 1 << (32 if values.dtype.kind == "u" else 31)
                fits = upper.size == 0 or (upper.min() >= bound - (1 << 32) and upper.max() < bound)
            else:
                fits = bool(np.isfinite(block.data).all())
            if not fits:
                raise ValueError(f"{source} has duplicate entries whose sum does not fit dtype {values.dtype}")
            block.eliminate_zeros()  # duplicates that cancel
        del cells, genes, values
        _append_sparse_block(h5, block)
        evict(block.nnz * (2 * block.data.itemsize + block.indices.itemsize))
        del block


def _mtx_record_dtype(n_cells: int, n_genes: int, dtype: np.dtype) -> np.dtype:
    """An entry as :func:`_read_mtx` spills it: its cell, gene and value,
    the widest field first so that every field is aligned."""
    cell_dtype, gene_dtype = (np.dtype(np.int32 if n <= np.iinfo(np.int32).max else np.int64) for n in (n_cells, n_genes))
    fields = sorted([("cell", cell_dtype), ("gene", gene_dtype), ("value", dtype)], key=lambda field: -field[1].itemsize)
    return np.dtype(fields, align=True)


def _estimate_shape_for_mtx(path: Path, *, name: str, dtype, transpose: bool) -> dict[str, float]:
    """What :func:`_read_mtx` writes for the coordinate file ``path``, from
    its header: every entry spilled by band of cells (``"tempdir"``), then
    the CSR output (``"output"``). The output holds at most the declared
    entries: stored zeros, and features :func:`read_10x_mtx` drops, are not
    written."""
    with open(path, "rb") as raw, _text_stream(raw) as handle:
        n_rows, n_cols, n_entries, _ = _mtx_header(handle, name, path)
    n_cells, n_genes = (n_cols, n_rows) if transpose else (n_rows, n_cols)
    dtype = np.dtype(dtype)
    record = _mtx_record_dtype(n_cells, n_genes, dtype)
    return {
        "tempdir": float(n_entries * record.itemsize),
        "output": estimate_sparse_output_bytes(
            n_entries, value_itemsize=dtype.itemsize, index_itemsize=record.fields["gene"][0].itemsize,
        ),
    }


def _estimate_shape_for_read_mtx(
    path: Path, *, dtype: str = "float32", transpose: bool = False, **_ignored,
) -> dict[str, float]:
    """:func:`read_mtx`'s scratch and output (:func:`_estimate_shape_for_mtx`)."""
    return _estimate_shape_for_mtx(path, name="read_mtx", dtype=dtype, transpose=transpose)


def _estimate_shape_for_read_10x_mtx(path: Path, *, prefix: str | None = None, **_ignored) -> dict[str, float]:
    """:func:`read_10x_mtx`'s scratch and output: its folder's matrix, genes
    as rows, as float32 counts (:func:`_estimate_shape_for_mtx`)."""
    matrix = _10x_mtx_files(path, prefix, "read_10x_mtx")[0]
    return _estimate_shape_for_mtx(matrix, name="read_10x_mtx", dtype="float32", transpose=True)


def _10x_mtx_files(folder: Path, prefix: str | None, name: str) -> tuple[Path, Path, Path]:
    """The matrix, barcodes and features (or genes) files of a 10x-style
    folder, each as it is or gzipped, their names led by ``prefix``."""

    def find(*stems: str) -> Path:
        for stem in stems:
            for suffix in (".gz", ""):
                candidate = folder / f"{prefix or ''}{stem}{suffix}"
                if candidate.is_file():
                    return candidate
        wanted = " or ".join(f"{prefix or ''}{stem}" for stem in stems)
        raise FileNotFoundError(f"{name}: no {wanted} (as it is or .gz) in {folder}")

    return find("matrix.mtx"), find("barcodes.tsv"), find("features.tsv", "genes.tsv")


def _read_mtx(
    name: str, path: Path, *, output_path, fingerprint: dict, dtype, transpose: bool,
    names: "Callable[[], tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]] | None",
    memory_limit_gb, verbose, force,
) -> "AnnData":
    """:func:`read_mtx` and :func:`read_10x_mtx`, reporting as ``name``:
    the coordinate file ``path`` into ``output_path``, its rows the genes
    when ``transpose``. ``names()`` gives the ``obs`` and ``var`` that name
    the file's cells and genes and the mask of the genes to keep (None: all);
    it is called only when the output is not reused. Without it, cells and
    genes are numbered.
    """
    output_path = Path(output_path)
    _refuse_overwriting_input([path], output_path)
    if not force and reusable(output_path, "mtx", fingerprint, verbose):
        return AnnData(output_path)
    obs, var, keep_genes = names() if names is not None else (None, None, None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    try:  # before the file is parsed and spilled, not after
        sp.csr_matrix((1, 1), dtype=dtype)
    except ValueError:
        raise ValueError(f"{name}: dtype {dtype} is not one scipy.sparse stores; use float32, float64 or an integer type") from None
    # A tenth of the budget for a parsed block, half of it for a band.
    budget = _resolve_memory_limit_bytes(memory_limit_gb, name)
    block_entries = min(_MTX_BLOCK_ENTRIES, max(100_000, int(budget * 0.1 / _MTX_ENTRY_BYTES)))

    with _replace_on_success(output_path) as partial:
        with ExitStack() as cleanup:
            with open(path, "rb") as raw, _text_stream(raw) as handle:
                n_rows, n_cols, n_entries, field = _mtx_header(handle, name, path)
                n_cells, n_file_genes = (n_cols, n_rows) if transpose else (n_rows, n_cols)
                for table, n, kind in ((obs, n_cells, "cells"), (var, n_file_genes, "genes")):
                    if table is not None and len(table) != n:
                        raise ValueError(f"{name}: {path} has {n:,} {kind} but {len(table):,} names were read for them")
                obs = pd.DataFrame(index=pd.RangeIndex(n_cells).astype(str)) if obs is None else obs
                var = pd.DataFrame(index=pd.RangeIndex(n_file_genes).astype(str)) if var is None else var
                gene_map = None
                if keep_genes is not None and not keep_genes.all():
                    gene_map = np.where(keep_genes, np.cumsum(keep_genes) - 1, -1)
                    var = var[keep_genes]
                n_genes = len(var)

                record_dtype = _mtx_record_dtype(n_cells, n_genes, dtype)
                # A band holds its records twice while its block is built
                # (as read, then field by field). Cells go in contiguous
                # bands of one width: with the non-zeros spread evenly, each
                # band's fit band_items.
                band_items = max(1, int(_conversion_buffer_budget_bytes(memory_limit_gb, name) // (2 * record_dtype.itemsize)))
                n_bands = max(1, min(n_cells, -(-n_entries // band_items)))
                width = max(1, -(-n_cells // n_bands))
                folder = cleanup.enter_context(scratch(
                    name, output_path.parent, nbytes=n_entries * record_dtype.itemsize, directory=True, verbose=verbose,
                ))
                bands = [folder / f"band{b}" for b in range(-(-n_cells // width) or 1)]
                for band in bands:
                    band.touch()

                evict = _EvictEvery(*bands, read=[path])
                n_read, read_mb = 0, 0
                with _create_progress_context(max(1, path.stat().st_size >> 20), name, verbose, unit="MB") as pbar:
                    for rows, cols, values in _mtx_blocks(handle, name, path, dtype, block_entries, field == "real"):
                        n_read += values.size
                        cells, genes = (cols, rows) if transpose else (rows, cols)
                        if cells.min() < 1 or cells.max() > n_cells or genes.min() < 1 or genes.max() > n_file_genes:
                            raise ValueError(
                                f"{name}: {path} has an entry outside its declared {n_rows:,} x {n_cols:,} shape"
                            )
                        genes = genes - 1 if gene_map is None else gene_map[genes - 1]
                        stored = np.flatnonzero((values != 0) & (genes >= 0))
                        records = np.empty(stored.size, dtype=record_dtype)
                        records["cell"], records["gene"], records["value"] = cells[stored] - 1, genes[stored], values[stored]
                        if len(bands) > 1:
                            band_of = records["cell"] // width
                            order = np.argsort(band_of, kind="stable")
                            records = records[order]
                            bounds = np.searchsorted(band_of[order], np.arange(len(bands) + 1))
                            del band_of, order
                        else:
                            bounds = np.array([0, records.size])
                        for b in np.flatnonzero(np.diff(bounds)):
                            with open(bands[b], "ab") as spill:
                                records[bounds[b]:bounds[b + 1]].tofile(spill)
                        done_mb = raw.tell() >> 20
                        pbar.update(done_mb - read_mb)
                        evict(((done_mb - read_mb) << 20) + records.nbytes)
                        read_mb = done_mb
                        # Free this block before the next is parsed, and the
                        # last one before the bands are written.
                        del rows, cols, values, cells, genes, stored, records, bounds
                    pbar.update(max(1, path.stat().st_size >> 20) - read_mb)  # a file under 1 MiB
            if n_read != n_entries:
                raise ValueError(
                    f"{name}: {path} declares {n_entries:,} entries and has {n_read:,}: "
                    "the file is truncated or was edited"
                )

            # Each band allocates arrays of its own size: without handing the
            # freed parse blocks and bands back, the next band grows from them.
            release_freed_memory()
            with h5py.File(partial, "w") as h5:
                h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
                evict = _EvictEvery(partial, *bands)
                for b, band in enumerate(bands):
                    _append_mtx_band(h5, band, record_dtype, b * width, min(n_cells, (b + 1) * width), n_genes,
                                     band_items, evict, f"{name}: {path}")
                    band.unlink()
                    release_freed_memory()
                write_elem(h5, "obs", obs)
                write_elem(h5, "var", var)
                write_elem(h5, "uns", {})
        write_stamp(partial, stamp("mtx", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {n_cells:,} cells x {n_genes:,} genes")
    return AnnData(output_path)


def read_mtx(
    filename: str | Path,
    *,
    output_path: str | Path,
    dtype: str = "float32",
    transpose: bool = False,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a MatrixMarket file of counts into an h5ad file, never holding it in memory.

    :func:`anndata.io.read_mtx` (Scanpy's ``sc.read_mtx``) for matrices too
    large for memory: that reader holds the whole matrix several times over
    (``scipy.io.mmread``, a cast, a CSR copy), while this one parses the
    entries a block at a time and writes ``output_path`` as a CSR matrix in
    bands of cells sized to ``memory_limit_gb``. As there, cells and genes
    are numbered and duplicate entries are summed; explicit zeros are not
    stored. Use :func:`read_10x_mtx` for a folder that also holds the
    barcodes and features.

    The entries may come in any order -- sorted by column (Cell Ranger),
    sorted by row, or unsorted -- because each is first appended to a
    scratch file for its band of cells, 12 bytes per non-zero for float32
    counts, in the temporary directory when that is on disk and has room,
    else beside the output; the scratch files are removed when the call
    ends.

    The file's rows are cells unless ``transpose`` is True, which takes them
    as genes (``.T`` after ``sc.read_mtx``). Only ``coordinate`` matrices
    with ``integer`` or ``real`` values and ``general`` symmetry are read,
    which is what count matrices are.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused (``force=True`` converts
    again).

    Parameters
    ----------
    filename
        The MatrixMarket file; ``.gz`` and ``.bz2`` are decompressed as read.
    output_path
        The h5ad file to write.
    dtype
        The stored values' type.
    transpose
        Rows of the file are genes and columns cells.
    memory_limit_gb
        Bounds the block of entries parsed at once and the band of cells
        built at once (``None``: the memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    path = Path(filename)
    fingerprint = run_fingerprint(path, params={"dtype": str(np.dtype(dtype)), "transpose": bool(transpose)})
    return _read_mtx(
        "read_mtx", path, output_path=output_path, fingerprint=fingerprint, dtype=dtype, transpose=transpose,
        names=None, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


def _read_name_table(file: Path, name: str) -> pd.DataFrame:
    """The tab-separated barcode or feature table ``file``, every field as
    written: no quoting, no missing-value words, an empty line an empty name.
    Empty lines at its end are not names, and lines with different numbers of
    fields are refused -- pandas would pad a short one, and a feature row
    without its type would then be dropped as not ``Gene Expression``."""
    with open(file, "rb") as raw, _text_stream(raw) as handle:
        lines = handle.read().split("\n")
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        raise ValueError(f"{name}: {file} is empty")
    rows = [line.split("\t") for line in lines]
    width = len(rows[0])
    ragged = next((number for number, row in enumerate(rows, start=1) if len(row) != width), None)
    if ragged is not None:
        raise ValueError(
            f"{name}: line {ragged} of {file} has {len(rows[ragged - 1])} tab-separated fields; the first line has {width}"
        )
    return pd.DataFrame(rows)


def read_10x_mtx(
    path: str | Path,
    *,
    output_path: str | Path,
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols",
    make_unique: bool = True,
    gex_only: bool = True,
    prefix: str | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a 10x-style matrix folder into an h5ad file, never holding it in memory.

    Scanpy's ``sc.read_10x_mtx`` with its names and defaults, for matrices
    too large for memory (see :func:`read_mtx` for how the matrix is
    streamed): ``path`` holds ``matrix.mtx`` (genes as rows), ``barcodes.tsv``
    and ``features.tsv`` or ``genes.tsv``, each as it is or gzipped. The
    cells are named by the barcodes and the genes by the feature table.

    It also reads what other pipelines write in this layout and Scanpy
    refuses: a feature table with one column (the gene names, whatever
    ``var_names`` says) or two (IDs and symbols, no feature types). Names
    are taken as written: a gene called ``NA`` keeps its name, and quotes
    are part of a name.

    Parameters
    ----------
    path
        The folder holding the three files.
    output_path
        The h5ad file to write.
    var_names
        The genes are named by their symbols (the feature table's second
        column; the IDs go to ``var["gene_ids"]``) or by their IDs (its
        first; the symbols go to ``var["gene_symbols"]``).
    make_unique
        Make the names unique by appending ``-1``, ``-2``, ... to repeats
        (:func:`anndata.utils.make_index_unique`), over every feature before
        ``gex_only`` drops any. Sum the repeats instead with
        :func:`~crispyx.pp.collapse_genes` when they are one gene.
    gex_only
        Keep only the rows whose feature type (the table's third column,
        stored as ``var["feature_types"]``) is ``Gene Expression``; a table
        without one raises. With False, the other rows -- guide capture,
        antibody capture -- stay as genes; split them off with
        :func:`write_filtered_subset`.
    prefix
        Text before each of the three file names, as in
        ``<prefix>matrix.mtx.gz``.
    memory_limit_gb, verbose, force
        As in :func:`read_mtx`.

    Returns
    -------
    The output, backed.
    """
    name = "read_10x_mtx"
    if var_names not in ("gene_symbols", "gene_ids"):
        raise ValueError(f"{name}: var_names must be 'gene_symbols' or 'gene_ids'; received {var_names!r}")
    folder = Path(path)
    matrix, barcode_file, feature_file = _10x_mtx_files(folder, prefix, name)
    params = {"var_names": var_names, "make_unique": bool(make_unique), "gex_only": bool(gex_only)}
    _refuse_overwriting_input([barcode_file, feature_file], output_path)
    fingerprint = run_fingerprint(
        matrix, params=params, inputs=[_file_identity(barcode_file), _file_identity(feature_file)],
    )

    def names() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
        barcodes, features = (_read_name_table(file, name) for file in (barcode_file, feature_file))
        obs = pd.DataFrame(index=pd.Index(barcodes[0].to_numpy(), dtype=str))
        by_symbol = features.shape[1] == 1 or var_names == "gene_symbols"
        index = pd.Index(features[min(features.shape[1] - 1, 1 if by_symbol else 0)].to_numpy(), dtype=str)
        var = pd.DataFrame(index=ad.utils.make_index_unique(index) if make_unique else index)
        if features.shape[1] > 1:
            other, column = ("gene_ids", 0) if by_symbol else ("gene_symbols", 1)
            var[other] = features[column].to_numpy()
        keep_genes = None
        if features.shape[1] > 2:
            var["feature_types"] = features[2].to_numpy()
            if gex_only:
                keep_genes = (features[2] == "Gene Expression").to_numpy()
                if not keep_genes.any():
                    raise ValueError(
                        f"{name}: {feature_file} has no 'Gene Expression' features; gex_only=False keeps the others"
                    )
        return obs, var, keep_genes

    return _read_mtx(
        name, matrix, output_path=output_path, fingerprint=fingerprint, dtype="float32", transpose=True,
        names=names, memory_limit_gb=memory_limit_gb, verbose=verbose, force=force,
    )


_10X_MATRIX_KEYS = {"data", "indices", "indptr", "shape", "barcodes"}


def _h5_strings(dataset: h5py.Dataset) -> np.ndarray:
    """A string dataset of a 10x HDF5 file, decoded."""
    return np.asarray(dataset.asstr()[()], dtype=object)


def _10x_h5_names(
    f: h5py.File, name: str, path: Path, *, genome: str | None, gex_only: bool,
    var_names: str, make_unique: bool,
) -> tuple[h5py.Group, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The matrix group of the open 10x HDF5 file ``f``, its ``obs``, the
    ``var`` of the kept features and the mask of those features."""
    if "matrix" in f:  # Cell Ranger 3 and later
        group = f["matrix"]
        if "features" not in group:
            raise ValueError(f"{name}: {path} has a /matrix group without features")
        table = group["features"]
        ids = _h5_strings(table["id"])
        symbols = _h5_strings(table["name"])
        columns: dict[str, np.ndarray] = {}
        if "gene_id" in table:  # a probe-barcode (Flex) matrix: one row per probe
            columns["gene_ids"], columns["probe_ids"] = _h5_strings(table["gene_id"]), ids
        else:
            columns["gene_ids"] = ids
        columns["feature_types"] = _h5_strings(table["feature_type"])
        for key, item in table.items():
            if isinstance(item, h5py.Dataset) and key not in ("id", "name", "feature_type", "gene_id", "_all_tag_keys"):
                columns[key] = _h5_strings(item) if item.dtype.kind in "SOU" else item[()]
        keep = np.ones(len(ids), dtype=bool)
        if genome is not None:
            genomes = columns.get("genome", np.array([], dtype=object))
            if genome not in set(genomes):
                raise ValueError(f"{name}: {path} has no genome {genome!r}; it has {sorted(set(genomes))}")
            keep &= genomes == genome
        if gex_only:
            keep &= columns["feature_types"] == "Gene Expression"
            if not keep.any():
                raise ValueError(f"{name}: {path} has no 'Gene Expression' features; gex_only=False keeps the others")
    else:  # Cell Ranger 2: one group per genome
        genomes = sorted(key for key, item in f.items() if isinstance(item, h5py.Group) and _10X_MATRIX_KEYS <= set(item))
        if not genomes:
            raise ValueError(f"{name}: {path} is not a 10x HDF5 matrix (no /matrix group, no genome group)")
        if genome is None and len(genomes) > 1:
            raise ValueError(f"{name}: {path} holds the genomes {genomes}; choose one with genome=")
        if genome is not None and genome not in genomes:
            raise ValueError(f"{name}: {path} has no genome {genome!r}; it has {genomes}")
        group = f[genome or genomes[0]]
        ids, symbols = _h5_strings(group["genes"]), _h5_strings(group["gene_names"])
        columns = {"gene_ids": ids}
        keep = np.ones(len(ids), dtype=bool)

    by_symbol = var_names == "gene_symbols"
    index = pd.Index(symbols if by_symbol else columns.pop("gene_ids"), dtype=str)
    if make_unique:  # over every feature, before any is dropped, as read_10x_mtx
        index = ad.utils.make_index_unique(index)
    if not by_symbol:
        columns = {"gene_symbols": symbols, **columns}
    var = pd.DataFrame({key: values[keep] for key, values in columns.items()}, index=index[keep])
    obs = pd.DataFrame(index=pd.Index(_h5_strings(group["barcodes"]), dtype=str))
    if "filtered_barcodes" in group:
        obs["filtered_barcodes"] = group["filtered_barcodes"][()].astype(bool)
    return group, obs, var, keep


def _estimate_shape_for_read_10x_h5(path: Path, *, genome: str | None = None, **_ignored) -> dict[str, float]:
    """The ``.h5ad`` holds at most the matrix's non-zeros (fewer when
    ``gex_only`` or ``genome`` drops features); a file of several Cell
    Ranger 2 genomes counts the one ``genome`` names, else the largest."""
    with h5py.File(path, "r") as f:
        if "matrix" in f:
            groups = [f["matrix"]]
        else:
            groups = [item for key, item in f.items() if isinstance(item, h5py.Group) and _10X_MATRIX_KEYS <= set(item)
                      and genome in (None, key)]
        nnz = max((int(group["data"].shape[0]) for group in groups), default=0)
    return {"output": estimate_sparse_output_bytes(nnz)}


def read_10x_h5(
    filename: str | Path,
    *,
    output_path: str | Path,
    genome: str | None = None,
    gex_only: bool = True,
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols",
    make_unique: bool = True,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
    force: bool = False,
) -> "AnnData":
    """Stream a 10x Genomics HDF5 matrix into an h5ad file, never holding it in memory.

    Scanpy's ``sc.read_10x_h5`` with its names and defaults, for matrices
    too large for memory: Cell Ranger's ``filtered_feature_bc_matrix.h5``
    or ``raw_feature_bc_matrix.h5`` (Cell Ranger 3 and later, probe-barcode
    matrices included) and ``filtered_gene_bc_matrices_h5.h5`` (Cell Ranger
    2). The cells are named by the barcodes, the features as in
    :func:`read_10x_mtx`.

    Cell Ranger stores each barcode's counts together, so the file is
    copied a band of cells at a time, in its order, without scratch files:
    one read of the file and one write of ``output_path`` as a CSR matrix
    of float32 counts.

    ``var`` holds ``gene_ids`` (or ``gene_symbols``, with ``var_names=
    "gene_ids"``), ``feature_types`` and every other feature column of the
    file: ``genome``, and for guides ``pattern``, ``read``, ``sequence``,
    ``target_gene_id`` and ``target_gene_name``. A probe-barcode matrix's
    probes are in ``probe_ids`` and its ``gene_ids`` are the genes (Scanpy
    puts the probe IDs there), so ``var_names="gene_ids"`` names a feature
    by its gene; its ``filtered_barcodes`` flag is a column of ``obs``. A Cell Ranger 2 file holds gene expression alone: its
    ``var`` has no ``feature_types``, and ``gex_only`` has nothing to drop.
    Unlike Scanpy's reader, repeated gene symbols are made unique by
    default, as :func:`read_10x_mtx` does.

    The output carries crispyx's provenance: an existing output written by
    the same call on the same file is reused (``force=True`` converts
    again).

    Parameters
    ----------
    filename
        The ``.h5`` file.
    output_path
        The h5ad file to write.
    genome
        Keep only this genome's features (a Cell Ranger 2 file with several
        genomes needs it).
    gex_only
        Keep only the ``Gene Expression`` features. With False, guide and
        antibody capture stay in ``X``; call guides from the output with
        :func:`crispyx.pp.assign_guides` (``feature_type="CRISPR Guide
        Capture"``) and split off the genes with
        :func:`write_filtered_subset`. A Cell Ranger 2 file has genes only.
    var_names, make_unique
        As in :func:`read_10x_mtx`.
    memory_limit_gb
        Bounds the band of cells held at once, about 25 bytes per non-zero
        (``None``: the memory available).
    verbose
        Print progress.
    force
        Convert even when ``output_path`` holds this call's output.

    Returns
    -------
    The output, backed.
    """
    name = "read_10x_h5"
    if var_names not in ("gene_symbols", "gene_ids"):
        raise ValueError(f"{name}: var_names must be 'gene_symbols' or 'gene_ids'; received {var_names!r}")
    path, output_path = Path(filename), Path(output_path)
    _refuse_overwriting_input([path], output_path)
    fingerprint = run_fingerprint(path, params={
        "genome": genome, "gex_only": bool(gex_only), "var_names": var_names, "make_unique": bool(make_unique),
    })
    if not force and reusable(output_path, "10x_h5", fingerprint, verbose):
        return AnnData(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "r") as f, _replace_on_success(output_path) as partial:
        group, obs, var, keep = _10x_h5_names(
            f, name, path, genome=genome, gex_only=gex_only, var_names=var_names, make_unique=make_unique,
        )
        n_features, n_cells = (int(n) for n in group["shape"][()])
        if (n_features, n_cells) != (len(keep), len(obs)):
            raise ValueError(f"{name}: {path} declares {n_features:,} features x {n_cells:,} barcodes but names "
                             f"{len(keep):,} features and {len(obs):,} barcodes")
        data, indices = group["data"], group["indices"]
        indptr = group["indptr"][()].astype(np.int64)
        row_nnz = np.diff(indptr)
        if (len(indptr) != n_cells + 1 or indptr[0] != 0 or (row_nnz < 0).any()
                or indptr[-1] != data.shape[0] or indptr[-1] != indices.shape[0]):
            raise ValueError(f"{name}: {path} has inconsistent indptr, data and indices: the file is damaged")
        warn_if_disk_space_low(estimate_sparse_output_bytes(int(indptr[-1])), output_path, context=name)
        n_genes = int(keep.sum())
        index_dtype = np.dtype(np.int32 if n_genes <= np.iinfo(np.int32).max else np.int64)
        gene_map = None if keep.all() else np.where(keep, np.cumsum(keep) - 1, -1).astype(index_dtype)
        # Held per non-zero at the peak, while kept features are renumbered:
        # the values as read, the new indices, the kept mask and its running count.
        per_item = data.dtype.itemsize + indices.dtype.itemsize + index_dtype.itemsize + 1 + 8
        bands = _contiguous_bands(row_nnz, per_item_bytes=per_item,
                                  budget_bytes=_conversion_buffer_budget_bytes(memory_limit_gb, name))
        del row_nnz
        evict = _EvictEvery(partial, read=[path])
        with h5py.File(partial, "w") as h5, _create_progress_context(len(bands), name, verbose, unit="band") as pbar:
            h5.attrs["encoding-type"], h5.attrs["encoding-version"] = "anndata", "0.1.0"
            for lo, hi in _releasing(bands):
                start, stop = indptr[lo], indptr[hi]
                values, columns = data[start:stop], indices[start:stop]
                if columns.size and (columns.min() < 0 or columns.max() >= n_features):
                    raise ValueError(f"{name}: {path} has a feature index outside its {n_features:,} features")
                pointers = indptr[lo:hi + 1] - start
                if gene_map is not None:
                    columns = gene_map[columns]
                    kept = columns >= 0
                    pointers = np.concatenate(([0], np.cumsum(kept)))[pointers]
                    values = values[kept]
                    columns = columns[kept]
                    del kept
                block = sp.csr_matrix(
                    (values.astype(np.float32, copy=False), columns.astype(index_dtype, copy=False), pointers),
                    shape=(hi - lo, n_genes),
                )
                del values, columns, pointers
                if not block.has_canonical_format:
                    block.sum_duplicates()
                block.eliminate_zeros()
                _append_sparse_block(h5, block)
                evict((stop - start) * (data.dtype.itemsize + indices.dtype.itemsize) + block.data.nbytes
                      + block.indices.nbytes)
                del block
                pbar.update(1)
            write_elem(h5, "obs", obs)
            write_elem(h5, "var", var)
            write_elem(h5, "uns", {})
        write_stamp(partial, stamp("10x_h5", fingerprint))
    _messages.vprint(verbose, name, f"{path} -> {output_path}: {n_cells:,} cells x {n_genes:,} features")
    return AnnData(output_path)
