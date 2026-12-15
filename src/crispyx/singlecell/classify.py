"""Cell-type annotation by CellTypist's method, fitted on the sparse matrix in
parallel.

CellTypist (Domínguez Conde et al., Science 2022; github.com/Teichlab/celltypist,
MIT licence) trains a regularised logistic regression on a labelled reference
and annotates query cells with it. This module reimplements its training and
annotation as CellTypist 1.7.1 does them -- the scaling, the one-vs-rest model,
``C``, the size-based ``max_iter``, the query's genes, ``best match`` and
``prob match``, majority voting -- from a reading of that version's source;
no CellTypist code is copied. It differs in how the fit is computed: the
matrix is never centred or densified, every L-BFGS evaluation is one pass of
a numba kernel over it on all cores, and the model is saved without pickle.
Cell types at several levels are annotated by a tree of multinomial models
(:class:`~crispyx.HierarchicalClassifier`), which CellTypist does not have: it trains
one flat model per level. crispyx is independent of the CellTypist authors
and bundles none of their models; it reads their published ``.pkl`` files
without running the pickle (:meth:`LogisticClassifier.from_celltypist`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import log_softmax

from .._core import messages as _messages
from .._core.budget import _numba_threads
from .._version import __version__
from ..de.logistic import (
    LogisticClassifier,
    _check_format,
    _column,
    _expression,
    _QueryPlan,
    _read_celltypist,
    _row_chunks,
    _save_npz,
    _train,
)
from ..io.backed import _check_results_writable, resolve_data_path, resolve_path_to_update
from ..io.h5 import _close_wrappers_on, _swap_dataframe, load_obs, write_obsm_to_h5ad, write_uns_dict_to_h5ad

_MODES = ("best match", "prob match")
_MULTI_CLASS = ("ovr", "multinomial")


@dataclass(frozen=True, eq=False)
class HierarchicalClassifier:
    """Cell types at several levels: a tree of multinomial classifiers, as
    :func:`~crispyx.tl.celltypist` returns it for several label columns.

    ``root`` gives ``P(class | x)`` over the coarsest classes, and
    ``children[c]`` gives ``P(subtype | c, x)`` over the classes that refine
    ``c`` (a class of the root or of another child), trained on the cells of
    ``c`` only. A leaf's probability is the product along its path,
    ``P(leaf | x) = P(c | x) P(leaf | c, x)``, deeper levels multiplying in
    the same way. The leaves' probabilities therefore sum to 1, and a class's
    subtypes sum to the class's own probability: a cell that is probably not
    ``c`` cannot be confidently one of its subtypes. A class without a child
    model is a leaf. Each model reads the query's genes by name, with
    :class:`~crispyx.LogisticClassifier`'s rule for genes the query lacks.

    The models may be trained separately, each on its own reference
    (``cx.tl.celltypist(None, reference=..., labels=..., multi_class=
    "multinomial")``), and put together here.

    This is a crispyx addition. CellTypist has no hierarchical model: it
    ships one flat model per level (``Immune_All_High`` and
    ``Immune_All_Low``), each applied to every cell on its own, so its
    coarse and fine calls need not agree and the coarse call does not gate
    the fine one.

    Attributes
    ----------
    root
        The model of the coarsest classes (level 1).
    children
        The model refining each class that has subtypes, keyed by that class.
    levels
        The level of each child model's classes, keyed as ``children``.
        ``None``, or a class missing: one level below its parent. At a level
        above its subtypes' own, a class is called by its own name. A model
        of one class (probability 1) renames a class at a finer level.

    Every model must be multinomial, so that a class's subtypes share out
    its probability. A class name may appear only once in the tree, or once
    more among its own subtypes (as in CellTypist's encyclopedia, where
    "B cells" are refined into "B cells", "Memory B cells", ...); that
    subtype is a leaf.
    """

    root: LogisticClassifier
    children: dict[str, LogisticClassifier]
    levels: dict[str, int] | None = None

    def __post_init__(self):
        name = "HierarchicalClassifier"
        models = {"": self.root, **dict(self.children)}
        not_multinomial = [key or "root" for key, model in models.items() if model.multi_class != "multinomial"]
        if not_multinomial:
            raise ValueError(f"{name}: every model must be multinomial (multi_class='multinomial'), so that a class's "
                             f"subtypes share out its probability; these are not: {not_multinomial}")
        holders: dict[str, list[str]] = {}
        for key, model in models.items():
            for cls in model.classes.astype(str):
                holders.setdefault(str(cls), []).append(key)  # str, not np.str_: names print plainly
        for cls, keys_ in holders.items():
            # Once, or also among its own subtypes ("B cells" refined into "B cells", "Memory B cells", ...).
            if len(keys_) > 1 and not (len(keys_) == 2 and keys_.count(cls) == 1):
                raise ValueError(f"{name}: class {cls!r} is in the models of {[k or 'root' for k in keys_]}; a class "
                                 "name may appear only once in the tree, or once more among its own subtypes")
        unknown = sorted(key for key in self.children if not any(k != key for k in holders.get(key, [])))
        if unknown:
            raise ValueError(f"{name}: children refine classes that no other model has: {unknown}")
        given = dict(self.levels or {})
        if set(given) - set(self.children):
            raise ValueError(f"{name}: levels has keys that are not keys of children: {sorted(set(given) - set(self.children))}")

        keys, model_level, key_node, columns = [""], {"": 1}, {"": -1}, {}
        nodes, parents, parent_index, node_level, leaf = [], [], [], [], []

        def visit(key: str) -> None:  # preorder: a class, then its subtypes
            columns[key] = []
            for cls in map(str, models[key].classes.astype(str)):
                columns[key].append(len(nodes))
                nodes.append(cls)
                parents.append(key)
                parent_index.append(key_node[key])
                node_level.append(model_level[key])
                refined = cls in self.children and cls != key  # a subtype named as its parent is a leaf
                leaf.append(not refined)
                if refined:
                    level = int(given.get(cls, model_level[key] + 1))
                    if level <= model_level[key]:
                        raise ValueError(f"{name}: the subtypes of {cls!r} are at level {level}, not below its own "
                                         f"level {model_level[key]}")
                    model_level[cls], key_node[cls] = level, len(nodes) - 1
                    keys.append(cls)
                    visit(cls)

        visit("")
        unreachable = sorted(set(self.children) - set(keys))
        if unreachable:
            raise ValueError(f"{name}: the models of {unreachable} cannot be reached from the root")
        set_ = lambda attr, value: object.__setattr__(self, attr, value)  # noqa: E731 (frozen)
        set_("_keys", keys)  # parents before their subtypes
        set_("_key_node", key_node)  # the node each model refines (-1: the root)
        set_("_columns", {key: np.array(cols, dtype=np.int64) for key, cols in columns.items()})
        set_("_nodes", np.array(nodes, dtype=str))
        set_("_parents", np.array(parents, dtype=str))
        set_("_parent_index", np.array(parent_index, dtype=np.int64))
        set_("_node_level", np.array(node_level, dtype=np.int64))
        set_("_leaf", np.array(leaf))

    @property
    def classes(self) -> np.ndarray:
        """The leaves, in the tree's order: the order of :meth:`predict_proba`'s columns."""
        return self._nodes[self._leaf]

    @property
    def n_levels(self) -> int:
        """The number of levels: the level of the deepest classes."""
        return int(self._node_level.max())

    def models(self) -> list[tuple[str, LogisticClassifier]]:
        """``(class refined, model)`` pairs, parents first; ``""`` for the root."""
        return [(key, self.root if key == "" else self.children[key]) for key in self._keys]

    def save(self, path: str | Path) -> None:
        """Write the hierarchy to ``path``, under that exact name (one file
        in ``.npz`` format, no pickle)."""
        arrays = {"refines": np.array(self._keys, dtype=str),
                  "levels": np.array([self._node_level[self._columns[key][0]] for key in self._keys], dtype=np.int64)}
        for i, (_, model) in enumerate(self.models()):
            arrays.update(model._arrays(f"m{i}_"))
        _save_npz(path, arrays)

    @classmethod
    def load(cls, path: str | Path) -> "HierarchicalClassifier":
        """Read a hierarchy written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            if "refines" not in z.files:
                raise ValueError(f"{path} holds a LogisticClassifier; read it with LogisticClassifier.load")
            _check_format(z, path)
            keys = [str(k) for k in z["refines"]]
            models = [LogisticClassifier._from_arrays(z, f"m{i}_") for i in range(len(keys))]
            levels = {key: int(level) for key, level in zip(keys[1:], z["levels"][1:])}
        return cls(models[0], dict(zip(keys[1:], models[1:])), levels)

    def predict_proba(self, X, var_names: Sequence[str] | None = None) -> np.ndarray:
        """Leaf probabilities (cells x :attr:`classes`) of an in-memory
        matrix whose columns are ``var_names`` (``None``: every model's genes,
        in order, when the models share them)."""
        return np.exp(self._node_log_proba(self._decisions(X, var_names))[:, self._leaf])

    def predict(self, X, var_names: Sequence[str] | None = None) -> np.ndarray:
        """The most probable leaf of each cell."""
        return self.classes[self._node_log_proba(self._decisions(X, var_names))[:, self._leaf].argmax(axis=1)]

    def _decisions(self, X, var_names) -> list[np.ndarray]:
        models = [model for _, model in self.models()]
        read = [model.classes.size > 1 for model in models]  # a one-class model (a class renamed) reads nothing
        if var_names is None:  # the genes of the models that read (a one-class root holds a stand-in gene)
            genes = [m.genes for m, r in zip(models, read) if r]
            if not genes or any(not np.array_equal(g, genes[0]) for g in genes) or X.shape[1] != genes[0].size:
                raise ValueError("HierarchicalClassifier: pass var_names, the genes of X's columns")
            var_names = genes[0]
        X = sp.csr_matrix(X)
        out = []
        for model, r in zip(models, read):
            decision = np.zeros((X.shape[0], model.classes.size))
            if r:
                _QueryPlan(model, pd.Index(var_names), "HierarchicalClassifier").decision(X, decision)
            out.append(decision)
        return out

    def _node_log_proba(self, decisions: list[np.ndarray]) -> np.ndarray:
        """Log probability of every class of the tree (cells x nodes), from
        each model's decision values (in :meth:`models` order)."""
        out = np.empty((decisions[0].shape[0], self._nodes.size))
        for key, decision in zip(self._keys, decisions):
            log_p = log_softmax(decision, axis=1)
            if key:
                log_p += out[:, [self._key_node[key]]]
            out[:, self._columns[key]] = log_p
        return out

    def _level_nodes(self, level: int) -> np.ndarray:
        """The classes a cell is called at ``level``: on every path, the
        deepest class at that level or above. They partition the leaves."""
        chosen = set()
        for leaf in np.flatnonzero(self._leaf):
            node = leaf
            while self._node_level[node] > level:
                node = self._parent_index[node]
            chosen.add(int(node))
        return np.array(sorted(chosen))


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


def _over_clustering_resolution(n_cells: int) -> int:
    """CellTypist's Leiden resolution for over-clustering ``n_cells`` cells."""
    for limit, resolution in ((5_000, 5), (20_000, 10), (40_000, 15), (100_000, 20), (200_000, 25)):
        if n_cells < limit:
            return resolution
    return 30


def _neighbour_graph(data, path: Path | None, name: str, read: bool = True):
    """The connectivities and ``uns["neighbors"]`` of the query; with
    ``read=False``, only checked to be there."""
    missing = (f"{name}: majority voting needs over_clustering or a neighbour graph in uns['neighbors']; "
               "CellTypist builds one itself, crispyx leaves it to the pipeline. As CellTypist's (but for its "
               "scaling): cx.pp.highly_variable_genes(q, flavor='mean_dispersion', n_top_genes=2500, "
               "cell_mask=None); cx.pp.pca(q, n_comps=50); cx.pp.neighbors(q, n_neighbors=10)")
    if path is None:
        if "neighbors" not in data.uns:
            raise ValueError(missing)
        neighbors = dict(data.uns["neighbors"])
        key = neighbors.get("connectivities_key", "connectivities")
        if key not in data.obsp:
            raise ValueError(f"{name}: uns['neighbors'] names obsp[{key!r}], which is not there")
        return (data.obsp[key], neighbors) if read else None
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        if "neighbors" not in f.get("uns", {}):
            raise ValueError(missing)
        neighbors = read_elem(f["uns"]["neighbors"])
        key = neighbors.get("connectivities_key", "connectivities")
        if key not in f.get("obsp", {}):
            raise ValueError(f"{name}: uns['neighbors'] names obsp[{key!r}], which is not there")
        return (read_elem(f["obsp"][key]), neighbors) if read else None


def _check_query(data, *, majority_voting: bool, over_clustering, name: str) -> pd.Series | None:
    """What annotating ``data`` needs and can be checked without its matrix:
    that its results can be written, and majority voting's inputs. Run before
    a reference is trained, so that a fitted model is not lost to them.
    Returns the over-clusters, if given and used."""
    if not (isinstance(data, ad.AnnData) and not data.isbacked):
        target = resolve_path_to_update(data, "obs", has_inplace=False)
        _close_wrappers_on(target)
        _check_results_writable(target, None, name, "pass an in-memory AnnData to get them in memory")
    if not majority_voting:
        return None
    obs = _obs_of(data)
    if len(obs) <= 50:  # CellTypist's rule: too few cells to vote
        return None
    if over_clustering is None:
        from ..preprocessing.embedding import _require_igraph

        _require_igraph(f"{name} (majority voting without over_clustering)")
        in_memory = isinstance(data, ad.AnnData) and not data.isbacked
        _neighbour_graph(data, None if in_memory else resolve_data_path(data), name, read=False)
        return None
    clusters = _column(over_clustering, obs, "over_clustering", name)
    if clusters.isna().any():
        raise ValueError(f"{name}: over_clustering has no cluster for {int(clusters.isna().sum()):,} cells; "
                         "majority voting needs one for every cell")
    return clusters


def _majority_vote(predicted: np.ndarray, clusters: np.ndarray, min_prop: float) -> np.ndarray:
    """CellTypist's majority voting: each cluster's most frequent label
    (ties to the first in sorted order), ``Heterogeneous`` where its share is
    below ``min_prop``."""
    votes = pd.crosstab(predicted, clusters)
    majority = votes.idxmax(axis=0).astype(str)
    share = (votes / votes.sum(axis=0).to_numpy()).max(axis=0)
    majority[share < min_prop] = "Heterogeneous"
    return majority.loc[clusters].to_numpy()


def _annotate(
    data, model: "LogisticClassifier | HierarchicalClassifier", *, mode: str, p_thres: float, majority_voting: bool,
    clusters: pd.Series | None, min_prop: float, prefix: str, use_raw: bool, layer: str | None, chunk_size: int | None,
    n_jobs: int | None, verbose, name: str, users_column: str | None = None, extra_scores: bool = False,
) -> None:
    """The annotation half of :func:`~crispyx.tl.celltypist`: decision values streamed in
    row chunks, labels, majority voting, and the results written to ``data``.
    :func:`_check_query` has passed (``clusters``: what it returned)."""
    hierarchical = isinstance(model, HierarchicalClassifier)
    models = model.models() if hierarchical else [("", model)]
    in_memory = isinstance(data, ad.AnnData) and not data.isbacked
    if not in_memory:
        _close_wrappers_on(resolve_path_to_update(data, "obs", has_inplace=False))
    with _expression(data, use_raw=use_raw, layer=layer, name=name) as (matrix, obs, var, path):
        if path is not None:
            _messages.print_reading(verbose, name, path)
        graph = None
        if majority_voting and len(obs) > 50:
            if clusters is None:
                graph = _neighbour_graph(data, path, name)
            else:
                clusters = clusters.to_numpy()
        queries = []
        for key, node in models:
            if node.classes.size == 1:  # a class renamed: probability 1, nothing to read
                queries.append(None)
                continue
            query = _QueryPlan(node, pd.Index(var.index), name if not key else f"{name} (subtypes of {key!r})")
            if query.n_missing:
                whose = "model's" if not key else f"model of the subtypes of {key!r}'s"
                _messages.warn(name, f"{query.n_missing} of the {whose} {node.genes.size} genes are not in the "
                                     "query; they are taken at their training mean")
            queries.append(query)
        decisions = [np.zeros((matrix.shape[0], node.classes.size)) for _, node in models]
        with _numba_threads(n_jobs):
            for slc, block in _row_chunks(matrix, chunk_size, "annotating", verbose):
                for query, decision in zip(queries, decisions):
                    if query is not None:
                        query.decision(block, decision[slc])
    levels = {}
    if hierarchical:
        log_p = model._node_log_proba(decisions)
        for level in range(1, model.n_levels):
            columns = model._level_nodes(level)
            top = log_p[:, columns].argmax(axis=1)
            levels[level] = (model._nodes[columns][top], np.exp(log_p[np.arange(len(top)), columns[top]]))
        decision = log_p[:, model._leaf]  # the leaves' log probabilities: their argmax is the best match
        probability = np.exp(decision)
    else:
        decision = decisions[0]
        probability = model._probabilities(decision)
    if mode == "best match":
        labels = model.classes[decision.argmax(axis=1)]
    else:
        flags = probability > p_thres
        labels = np.array(["|".join(model.classes[row]) for row in flags], dtype=object)
        labels[labels == ""] = "Unassigned"
    table = pd.DataFrame({"predicted_labels": np.asarray(labels, dtype=object)}, index=obs.index)
    if majority_voting:
        if len(obs) <= 50:
            _messages.warn(name, "majority voting is skipped for 50 cells or fewer, as in CellTypist")
        else:
            if clusters is None:
                from ..preprocessing.embedding import _leiden_on_graph

                clusters, _ = _leiden_on_graph(*graph, _over_clustering_resolution(len(obs)),
                                               key_added="over_clustering")
                clusters = np.asarray(clusters)
            table["over_clustering"] = clusters
            table["majority_voting"] = _majority_vote(table["predicted_labels"].to_numpy(), clusters, min_prop)
    table["conf_score"] = probability.max(axis=1)
    if extra_scores:  # of the best match: how far ahead of the next class, and (a tree) given its parent
        if probability.shape[1] > 1:
            top2 = np.partition(probability, probability.shape[1] - 2, axis=1)[:, -2:]
            table["conf_margin"] = top2[:, 1] - top2[:, 0]
        else:
            table["conf_margin"] = probability[:, 0]
        if hierarchical:
            rows = np.arange(len(table))
            best = np.flatnonzero(model._leaf)[decision.argmax(axis=1)]
            parent = model._parent_index[best]
            above = np.where(parent >= 0, log_p[rows, np.maximum(parent, 0)], 0.0)
            table["conf_score_conditional"] = np.exp(log_p[rows, best] - above)
    for level, (level_labels, level_score) in levels.items():
        table[f"predicted_labels_level{level}"] = level_labels
        table[f"conf_score_level{level}"] = level_score
    for column in table.columns:
        if column.startswith(("predicted_labels", "over_clustering", "majority_voting")):
            table[column] = table[column].astype(str).astype("category")
    table.columns = [f"{prefix}{column}" for column in table.columns]
    if users_column in table.columns:  # the over-clusters given are the results' column: left as they are
        table = table.drop(columns=users_column)
    probability = probability.astype(np.float32)
    _messages.print_done(verbose, name, f"{len(table):,} cells, {table[f'{prefix}predicted_labels'].nunique()} labels")
    params = {"classes": model.classes.astype(str), "multi_class": "multinomial" if hierarchical else model.multi_class,
              "mode": mode, "p_thres": float(p_thres), "majority_voting": bool(majority_voting),
              "min_prop": float(min_prop), "crispyx_version": __version__}
    if hierarchical:  # the tree: every class, the class it refines ("" at the top) and its level
        params.update(nodes=model._nodes, parents=model._parents, levels=model._node_level)
    # The obs columns this run wrote; the next run under this prefix removes those it does not
    # write again (majority voting, a hierarchy's levels), so none is left from another model.
    # The over_clustering column the user named is theirs, never removed.
    params["columns"] = np.array([c for c in table.columns if c != users_column], dtype=str)
    stale = [c for c in _previous_columns(data, path, f"{prefix}celltypist")
             if c not in table.columns and c != users_column]
    if in_memory:
        for column in [c for c in stale if c in data.obs.columns]:
            del data.obs[column]
        for column in table.columns:
            data.obs[column] = table[column].array  # in order, categoricals kept
        data.obsm[f"{prefix}celltypist_probability"] = probability
        data.uns[f"{prefix}celltypist"] = params
        return
    full = load_obs(path).drop(columns=stale, errors="ignore")
    for column in table.columns:
        full[column] = table[column].array
    _close_wrappers_on(path)
    with h5py.File(path, "r+") as dst:  # one session: the results land together
        write_obsm_to_h5ad(dst, f"{prefix}celltypist_probability", probability)
        write_uns_dict_to_h5ad(dst, f"{prefix}celltypist", params)
        _swap_dataframe(dst, "obs", full, unit="cells")


def _previous_columns(data, path: Path | None, key: str) -> list[str]:
    """The obs columns the last annotation under ``key`` wrote: ``uns[key]["columns"]``."""
    if path is None:
        entry = data.uns.get(key)
        columns = entry.get("columns") if hasattr(entry, "get") else None
    else:
        with h5py.File(path, "r") as f:
            node = f.get(f"uns/{key}/columns")
            columns = node[()] if isinstance(node, h5py.Dataset) else None
    if columns is None:
        return []
    return [c.decode() if isinstance(c, bytes) else str(c) for c in np.atleast_1d(columns)]


def _obs_of(data) -> pd.DataFrame:
    """``obs`` of an AnnData or of the h5ad file behind one, without reading its matrix."""
    if isinstance(data, ad.AnnData) and not data.isbacked:
        return data.obs
    return load_obs(resolve_data_path(data))


def _train_hierarchy(data, columns: list[str], *, name: str, **train) -> HierarchicalClassifier:
    """A tree trained from label columns, coarse to fine: the root on the
    first column; below a class, at the first finer column where its cells
    hold another label, a model of those labels on its cells (its cells
    without a label there left out), or, for one label, a one-class model:
    the class renamed, with its probability."""
    obs = _obs_of(data)
    labels = []
    for column in columns:
        values = _column(column, obs, "labels", name)
        labels.append(np.where(values.isna().to_numpy(), None, values.astype(str).to_numpy()).astype(object))
    specs: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}  # class -> (its subtypes' labels, the subtypes, level)

    parent_of: dict[str, str] = {}

    def split(cls: str, cells: np.ndarray, at: int, parent: str) -> None:
        if parent_of.setdefault(cls, parent) != parent:  # before its subtypes would be taken twice
            raise ValueError(f"{name}: label {cls!r} falls under "
                             f"{[k or 'the top level' for k in (parent_of[cls], parent)]}; a label may sit under one "
                             "class only (rename the others)")
        for d in range(at + 1, len(columns)):
            kinds = np.unique(labels[d][cells & pd.notna(labels[d])].astype(str))
            if kinds.size == 0 or (kinds.size == 1 and kinds[0] == cls):  # no label, or its own: look finer
                continue
            if cls in specs:
                raise ValueError(f"{name}: {cls!r} is refined at two levels under the same name; rename it at one")
            specs[cls] = (np.where(cells, labels[d], None), kinds, d + 1)
            for kind in kinds:
                members = cells & (labels[d] == kind)
                if kind != cls:
                    split(str(kind), members, d, cls)
                    continue
                # A subtype named as its class is a leaf: finer labels of its cells would be lost.
                finer = sorted({str(v) for e in range(d + 1, len(columns))
                                for v in labels[e][members & pd.notna(labels[e])] if v != kind})
                if finer:
                    raise ValueError(f"{name}: {cls!r} has a subtype of its own name, whose cells carry finer "
                                     f"labels ({finer[:5]}); a subtype named as its class is a leaf, so rename it")
            return

    root_classes = np.unique(labels[0][pd.notna(labels[0])].astype(str))
    for kind in root_classes:
        split(str(kind), labels[0] == kind, 0, "")
    holders: dict[str, list[str]] = {}
    for key, kinds in [("", root_classes)] + [(cls, kinds) for cls, (_, kinds, _) in specs.items()]:
        for kind in kinds:
            holders.setdefault(str(kind), []).append(key)
    for kind, keys in holders.items():
        if len(keys) > 1 and not (len(keys) == 2 and keys.count(kind) == 1):
            raise ValueError(f"{name}: label {kind!r} falls under {[k or 'the top level' for k in keys]}; a label may "
                             "sit under one class only (rename the others)")

    trained = {cls: _train(data, lab, name=f"{name} (subtypes of {cls!r})", **train)  # in row order
               for cls, (lab, kinds, _) in specs.items() if kinds.size > 1}
    if root_classes.size == 1 and not trained:
        raise ValueError(f"{name}: no level of {columns} splits the labelled cells into two or more labels; a "
                         "classifier needs two")
    if root_classes.size == 1:  # one class at the top ("Immune"): a model of it, probability 1
        root = _one_class(str(root_classes[0]), next(iter(trained.values())))
    else:  # the labels that occur, not a categorical's every category
        root = _train(data, labels[0], name=name, **train)
    like = root if root.classes.size > 1 else next(iter(trained.values()))
    children = {cls: trained[cls] if cls in trained else _one_class(str(kinds[0]), like)
                for cls, (_, kinds, _) in specs.items()}
    return HierarchicalClassifier(root, children, {cls: level for cls, (_, _, level) in specs.items()})


def _one_class(label: str, like: LogisticClassifier) -> LogisticClassifier:
    """A model of one class, probability 1: a class renamed at a finer level."""
    return LogisticClassifier(
        classes=np.array([label]), genes=like.genes[:1], coef_=np.zeros((1, 1)), intercept_=np.zeros(1),
        mean=like.mean[:1], sd=like.sd[:1], multi_class="multinomial", C=like.C, n_iter=0, converged=True,
        version=__version__,
    )


def _load_model(path) -> "LogisticClassifier | HierarchicalClassifier":
    with open(path, "rb") as fh:
        if fh.read(1) == b"\x80":  # a pickle: CellTypist's .pkl, read without running it
            return _read_celltypist(path)
    with np.load(path, allow_pickle=False) as z:
        hierarchical = "refines" in z.files
    return HierarchicalClassifier.load(path) if hierarchical else LogisticClassifier.load(path)


def celltypist(
    data: "str | Path | ad.AnnData | None",
    model: "LogisticClassifier | HierarchicalClassifier | str | Path | None" = None,
    *,
    reference: "str | Path | ad.AnnData | None" = None,
    labels: str | Sequence | None = None,
    C: float = 1.0,
    l1_ratio: float = 0.0,
    max_iter: int | None = None,
    check_expression: bool = True,
    multi_class: str | None = None,
    sample_weight: str | Sequence[float] | None = None,
    mask_var: str | Sequence[bool] | None = None,
    feature_selection: bool = False,
    top_genes: int = 300,
    scale_cells: str = "labelled",
    tol: float = 1e-4,
    mode: str = "best match",
    p_thres: float = 0.5,
    majority_voting: bool = False,
    over_clustering: str | Sequence | None = None,
    min_prop: float = 0.0,
    extra_scores: bool = False,
    prefix: str = "",
    use_raw: bool = False,
    layer: str | None = None,
    chunk_size: int | None = None,
    n_jobs: int | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
) -> "LogisticClassifier | HierarchicalClassifier":
    """Cell-type annotation by CellTypist's method (Domínguez Conde et al.,
    2022), fitted on the sparse matrix in parallel.

    Train on a labelled ``reference`` (CellTypist's ``celltypist.train``),
    annotate ``data`` (its ``celltypist.annotate``), or both; the model is
    returned either way, so one trained here labels other files later::

        model = cx.tl.celltypist(query, reference="ref.h5ad", labels="cell_type")
        model.save("ref.npz")
        cx.tl.celltypist(other_query, "ref.npz")
        model = cx.tl.celltypist(None, reference="ref.h5ad", labels="cell_type")  # train only

    **Training**, with CellTypist's arguments and defaults: genes without
    counts dropped; each gene scaled by its mean and standard deviation
    (ddof 0), the z-scores capped at 10 above; an L2-regularised logistic
    regression with scikit-learn's objective (inverse strength ``C``),
    one-vs-rest. The values are CellTypist's, computed without centring or
    densifying the matrix: the cap is applied to the stored values as
    ``mean + 10 sd``, the scaling is folded into the coefficients and the
    centring into the intercepts. Every evaluation of the loss and gradient
    is one pass of a numba kernel over the labelled cells, in parallel; the
    optimiser is SciPy's L-BFGS-B with scikit-learn's options, in
    scikit-learn's coordinates, whatever the number of cells (CellTypist
    switches to SAG above 50,000 cells; both minimise the same objective and
    agree once converged). One-vs-rest is one L-BFGS run per class, as in
    scikit-learn, each stopping where scikit-learn's would; the runs share
    every pass over the matrix. The reference is read twice, then never
    again.

    **Annotation**: the query's genes are matched to the model's by name;
    extra genes are ignored and a model gene the query lacks is left out of
    the centred model, as at its mean (CellTypist's rule). Values are scaled
    with the model's means and standard deviations and capped at 10 above.
    Streamed in row chunks, in parallel. Written to ``data`` (names after
    ``prefix``): ``obs["predicted_labels"]``, ``obs["conf_score"]`` (the
    largest probability), with majority voting ``obs["over_clustering"]``
    and ``obs["majority_voting"]``; ``obsm["celltypist_probability"]``
    (cells x classes, float32, columns in ``model.classes`` order) and
    ``uns["celltypist"]`` (the classes and the arguments).

    **Hierarchy** (a crispyx addition; CellTypist trains one flat model per
    level and applies each on its own): ``labels`` as a list of ``obs``
    columns, coarse to fine, trains a :class:`~crispyx.HierarchicalClassifier`::

        tree = cx.tl.celltypist(None, reference="atlas.h5ad", labels=["level1", "level2", "level3"])

    The first column trains the root. Below each class, at the first finer
    column where its cells hold a label other than its own, a multinomial
    model of those labels is trained on its cells; a single other label
    renames the class there (a one-class model, probability 1), so the leaves
    carry the finest labels. A leaf's probability is the product of the
    probabilities along its path, so a confident leaf needs a confident
    parent. The leaf is written as ``predicted_labels`` and ``conf_score``
    (``mode``, majority voting and ``prefix`` act on it as on a flat model;
    ``mode="prob match"`` with ``p_thres=0.99`` abstains below 0.99), each
    coarser level ``d`` as ``predicted_labels_level{d}`` and
    ``conf_score_level{d}`` (its most probable class; a class not refined
    at that level is called by its own name), ``obsm["celltypist_probability"]`` holds
    the leaves (``model.classes``) and ``uns["celltypist"]`` the tree
    (``nodes``, ``parents``, ``levels``). Models trained separately, each on
    its own reference, are put together with :class:`~crispyx.HierarchicalClassifier`.

    crispyx additions: ``multi_class="multinomial"``, the hierarchy,
    ``sample_weight``, ``mask_var``, ``scale_cells``, reference cells without
    a label (NaN, left out of the fit), and the arguments that say how it
    runs. Not reproduced:
    CellTypist's SGD, mini-batch and GPU training, and ``with_mean=False``
    for training (which exists to avoid densifying); majority voting
    without ``over_clustering`` clusters the query's existing graph
    (:func:`crispyx.pp.neighbors`) rather than building one; the
    probabilities go to ``obsm`` rather than one ``obs`` column per class;
    the query's expression is not checked. crispyx is independent of the
    CellTypist authors and bundles none of their models; ``model`` also
    takes one of their published ``.pkl`` files, read without running the
    pickle.

    Parameters
    ----------
    data
        The query: a path to an h5ad file of log1p-normalised expression (or
        a crispyx AnnData on one), whose file the results are written to; an
        in-memory AnnData, changed in place; or ``None`` to train only.
    model
        A trained model or hierarchy, the ``.npz`` its ``save`` wrote, or a
        CellTypist ``.pkl`` (such as ``Immune_All_Low.pkl``). Give ``model`` or ``reference``, not both.
    reference
        Labelled cells to train on: a path to an h5ad file of log1p-normalised
        expression (counts per 10,000), a crispyx or backed AnnData on one,
        or an in-memory AnnData.
    labels
        With ``reference``: its ``obs`` column of cell types, or one label
        per cell (a Series is matched to the cells by its index); NaN marks a
        cell without a label. The classes are a categorical's categories (one
        without cells gets probability 0), else the sorted labels. A list
        (or an Index or array) of columns of the reference's ``obs``, each
        once and fewer than the cells, coarse to fine, trains a hierarchy
        (above), of the labels that occur, categorical or not; the coarsest
        may hold one class. A label may sit under one class only, or also
        under a class of its own name. Every node is
        trained with the other arguments (``sample_weight`` scaled to mean 1
        over the node's cells; ``scale_cells="labelled"``: the node's cells).
    C
        Inverse regularisation strength, as scikit-learn's: the objective is
        ``Σ wᵢ lossᵢ / Σ wᵢ + ‖coef‖² / (2 C Σ wᵢ)``, intercepts unpenalised.
        With weights of mean 1, a penalty ``l2 ‖coef‖²`` on the mean loss is
        ``C = 1 / (2 l2 n)``.
    l1_ratio
        The L1 share of scikit-learn's elastic-net penalty, ``(l1_ratio
        ‖coef‖₁ + (1 - l1_ratio) ‖coef‖² / 2) / (C Σ wᵢ)``: 0 (CellTypist's)
        is L2, 1 the lasso, whose many coefficients of exactly 0 leave a
        short list of genes for each class. Fitted by L-BFGS-B on the
        coefficients' positive and negative parts (where scikit-learn takes
        SAGA): the same optimum, reached in far fewer passes.
    max_iter
        L-BFGS iterations; ``None`` takes CellTypist's: 1,000 below 50,000
        labelled cells, 500 below 500,000, else 200.
    check_expression
        Check, as CellTypist does, that the reference's first labelled cell's
        ``expm1`` values sum to 10,000 (within 1).
    multi_class
        ``"ovr"`` (CellTypist's: a sigmoid per class; rows need not sum to 1)
        or ``"multinomial"`` (a softmax over the classes); ``None``:
        ``"ovr"``, or ``"multinomial"`` for a hierarchy, which needs it.
    sample_weight
        Weight per reference cell, or an ``obs`` column of them; scaled to
        mean 1 over the labelled cells. ``None``: all 1.
    mask_var
        Genes to train on: a boolean ``var`` column of the reference (e.g.
        ``"highly_variable"``), a boolean array or a list of gene names;
        ``None`` takes all genes, as CellTypist.
    feature_selection, top_genes
        CellTypist's two rounds: a fit, then a fit on the union of each
        class's ``top_genes`` genes of largest absolute coefficient (scaled
        as in the first: the same cells' means and deviations).
    scale_cells
        Reference cells the means and standard deviations come from:
        ``"labelled"`` (CellTypist's: the training cells) or ``"all"`` (also
        the unlabelled ones, e.g. a query pooled with the reference).
    tol
        Stop when the largest gradient entry is below ``tol``, as
        scikit-learn's ``tol`` for L-BFGS.
    mode
        ``"best match"``: the class of the largest decision value.
        ``"prob match"``: every class with probability above ``p_thres``,
        joined by ``|``; ``Unassigned`` when none is.
    p_thres
        Probability threshold of ``"prob match"``.
    majority_voting
        Relabel each over-cluster of the query by its most frequent label;
        skipped for 50 cells or fewer, as in CellTypist.
    over_clustering
        ``obs`` column or one label per query cell for majority voting;
        ``None`` runs Leiden (``flavor="igraph"``, 2 iterations, as
        CellTypist) on the query's neighbour graph at CellTypist's
        resolution: 5 below 5,000 cells, 10 below 20,000, 15 below 40,000,
        20 below 100,000, 25 below 200,000, else 30. Needs
        ``pip install 'crispyx[leiden]'``. A query without a graph is
        refused: CellTypist builds one itself (2,500 HVGs, scaled, 50 PCs, 10
        neighbours) and keeps it nowhere; crispyx leaves the graph to the
        pipeline, which UMAP and Leiden reuse, and which a file too large for
        memory is given out of core::

            cx.pp.highly_variable_genes(q, flavor="mean_dispersion", n_top_genes=2500, cell_mask=None)
            cx.pp.pca(q, n_comps=50)
            cx.pp.neighbors(q, n_neighbors=10)

        builds CellTypist's but for the scaling: on CellTypist's
        demonstration query, majority voting over its clusters gave 99.75%
        of CellTypist's majority labels.
    min_prop
        An over-cluster whose top label holds a smaller share is called
        ``Heterogeneous``.
    extra_scores
        Also write two scores of the best match (not CellTypist's):
        ``obs["conf_margin"]``, its probability less the next class's (small:
        two classes nearly tied), and, for a hierarchy,
        ``obs["conf_score_conditional"]``, its probability given its parent
        class (low under a confident parent: the subtype is unsure, the
        lineage is not).
    prefix
        Prefix of every name written to the query. ``uns[prefix +
        "celltypist"]["columns"]`` lists the ``obs`` columns written; a later
        run with the same prefix removes those it does not write again (say,
        ``majority_voting`` from a run with it), so every column is of the
        latest model. The ``over_clustering`` column given is never removed.
    use_raw, layer
        Use ``raw`` or ``layers[layer]`` instead of ``X`` (CellTypist uses
        ``X``), in the reference and the query alike.
    chunk_size
        Cells per chunk read; from the file's shape when ``None``.
    n_jobs
        Threads; ``None`` uses every CPU the process may use. A given
        ``n_jobs`` gives the same coefficients every time; another one
        differs by rounding. So does a run on fewer threads, which happens
        (with a warning) when their gradients would take over a quarter of
        the memory budget. Run several trainings in separate processes,
        not threads: numba's default threading layer runs one parallel
        region at a time.
    memory_limit_gb
        Memory limit of the process in GB; ``None`` detects the memory
        available. The training copy (8 bytes per stored value) is held in
        memory when it fits in 80% of the budget, else in a scratch file in
        the temporary directory (or beside the reference), read a GB at a
        time each evaluation.
    verbose
        Print progress.

    Returns
    -------
    LogisticClassifier or HierarchicalClassifier
        The model trained on ``reference`` (a hierarchy for several label
        columns), or the ``model`` given (loaded when a path); its ``save``
        writes it.

    References
    ----------
    Domínguez Conde C et al. Cross-tissue immune cell analysis reveals
    tissue-specific features in humans. Science 376, eabl5197 (2022).
    https://doi.org/10.1126/science.abl5197; https://github.com/Teichlab/celltypist
    """
    name = "tl.celltypist"
    if (model is None) == (reference is None):
        raise ValueError(f"{name}: give model (a trained one, or its .npz) or reference (with labels), not both")
    if (reference is None) != (labels is None):
        raise ValueError(f"{name}: labels, the obs column of the cell types, go with reference and only with it")
    if data is None and reference is None:
        raise ValueError(f"{name}: nothing to do without data or reference")
    if mode not in _MODES:
        raise ValueError(f"{name}: mode must be one of {_MODES}; received {mode!r}")
    # A list of the reference's obs columns, coarse to fine, trains a hierarchy; other lists are one label per cell.
    levels = None
    if reference is not None and isinstance(labels, (list, tuple, pd.Index, np.ndarray)) and len(labels):
        names = [str(c) for c in labels] if all(isinstance(c, str) for c in labels) else None
        if names is not None:
            reference_obs = _obs_of(reference)
            missing = [c for c in names if c not in reference_obs.columns]
            twice = sorted({c for c in names if names.count(c) > 1})
            if not missing and twice and len(names) < len(reference_obs):
                raise ValueError(f"{name}: labels gives the column(s) {twice[:5]} more than once; a hierarchy takes "
                                 "each level once, coarse to fine")
            if not missing and len(set(names)) == len(names) < len(reference_obs):  # not one label per cell
                levels = names
            elif len(missing) < len(names) and len(names) != len(reference_obs):  # not one label per cell
                raise ValueError(f"{name}: labels names obs columns of the reference, coarse to fine, but these are "
                                 f"not columns: {missing[:5]}")
    if levels is not None and len(levels) < 2:
        raise ValueError(f"{name}: a hierarchy needs two or more label columns; give one column as a string")
    if multi_class is None:
        multi_class = "multinomial" if levels else "ovr"
    if multi_class not in _MULTI_CLASS:
        raise ValueError(f"{name}: multi_class must be one of {_MULTI_CLASS}; received {multi_class!r}")
    if levels and multi_class != "multinomial":
        raise ValueError(f"{name}: a hierarchy needs multi_class='multinomial', so that a class's subtypes share "
                         "out its probability")
    if scale_cells not in ("labelled", "all"):
        raise ValueError(f"{name}: scale_cells must be 'labelled' or 'all'; received {scale_cells!r}")
    if not C > 0 or not tol > 0:
        raise ValueError(f"{name}: C and tol must be positive")
    if not 0 <= l1_ratio <= 1:
        raise ValueError(f"{name}: l1_ratio must be within [0, 1]; received {l1_ratio!r}")
    if feature_selection and not top_genes >= 1:
        raise ValueError(f"{name}: top_genes must be a positive count of genes")
    clusters = None
    if data is not None:  # before training, so that a fitted model is not lost to the query
        clusters = _check_query(data, majority_voting=majority_voting, over_clustering=over_clustering, name=name)
    if reference is not None:
        train = dict(
            C=C, max_iter=max_iter, check_expression=check_expression, multi_class=multi_class,
            sample_weight=sample_weight, mask_var=mask_var, scale_cells=scale_cells, tol=tol, use_raw=use_raw,
            layer=layer, chunk_size=chunk_size, n_jobs=n_jobs, memory_limit_gb=memory_limit_gb, verbose=verbose,
            l1_ratio=l1_ratio, feature_selection=feature_selection, top_genes=int(top_genes),
        )
        if levels:
            model = _train_hierarchy(reference, levels, name=name, **train)
        else:
            model = _train(reference, labels, name=name, **train)
    elif not isinstance(model, (LogisticClassifier, HierarchicalClassifier)):
        model = _load_model(model)
    if data is not None:
        _annotate(
            data, model, mode=mode, p_thres=p_thres, majority_voting=majority_voting, clusters=clusters,
            min_prop=min_prop, prefix=prefix, use_raw=use_raw, layer=layer, chunk_size=chunk_size, n_jobs=n_jobs,
            verbose=verbose, name=name, users_column=over_clustering if isinstance(over_clustering, str) else None,
            extra_scores=extra_scores,
        )
    return model


def refit(
    model: "LogisticClassifier | str | Path",
    reference: "str | Path | ad.AnnData",
    labels: str | Sequence,
    *,
    anchor: bool = True,
    C: float | None = None,
    l1_ratio: float | None = None,
    max_iter: int | None = None,
    tol: float = 1e-4,
    sample_weight: str | Sequence[float] | None = None,
    check_expression: bool = True,
    use_raw: bool = False,
    layer: str | None = None,
    chunk_size: int | None = None,
    n_jobs: int | None = None,
    memory_limit_gb: float | None = None,
    verbose: int | bool = True,
) -> LogisticClassifier:
    """A trained model refitted on labelled cells, from where it stands: few
    cells of a new study (``anchor=True``), or the old reference with new
    cells added (``anchor=False``). Not CellTypist's.

    The model's genes and scaling are kept, so its coefficients and the new
    ones are on the same z-scores (a model gene the cells lack counts as at
    its mean); the fit starts from its coefficients, a class it does not
    know from 0 (its classes first, then the new ones, sorted).

    Parameters
    ----------
    model
        A :class:`~crispyx.LogisticClassifier` or its ``.npz``. A hierarchy is
        refitted node by node: refit its models.
    reference, labels
        The cells and their labels, as for :func:`~crispyx.tl.celltypist` (one column).
        With ``anchor``, a class of the model with no cell here is fitted
        too, as a class these cells are not: held near the model, it gives
        way only where they would be taken for it. Without, it keeps the
        model's coefficients (a penalty toward 0 would erase it).
    anchor
        ``True``: the penalty pulls toward the model's coefficients, not
        toward 0 (``‖coef - model.coef_‖²``, a prior centred on the model),
        so a few cells shift it where they disagree and leave it elsewhere:
        the cells alone suffice. ``False``: CellTypist's penalty toward 0,
        warm-started: the optimum is the model fitted from scratch on these
        cells (pass the old reference with the new cells), reached in fewer
        iterations.
    C, l1_ratio
        The penalty; ``None`` keeps the model's. With ``anchor``, smaller
        ``C`` keeps the refit closer to the model.
    max_iter, tol, sample_weight, check_expression, use_raw, layer, chunk_size, n_jobs, memory_limit_gb, verbose
        As for :func:`~crispyx.tl.celltypist`.

    Returns
    -------
    LogisticClassifier
    """
    name = "tl.celltypist_refit"
    if not isinstance(model, LogisticClassifier):
        model = _load_model(model)
    if isinstance(model, HierarchicalClassifier):
        raise TypeError(f"{name}: refit a hierarchy's models one by one (model.root, model.children[...])")
    C = model.C if C is None else C
    l1_ratio = model.l1_ratio if l1_ratio is None else l1_ratio
    if not C > 0 or not tol > 0 or not 0 <= l1_ratio <= 1:
        raise ValueError(f"{name}: C and tol must be positive, l1_ratio within [0, 1]")
    return _train(
        reference, labels, C=C, max_iter=max_iter, check_expression=check_expression, multi_class=model.multi_class,
        sample_weight=sample_weight, mask_var=None, scale_cells="labelled", tol=tol, use_raw=use_raw, layer=layer,
        chunk_size=chunk_size, n_jobs=n_jobs, memory_limit_gb=memory_limit_gb, verbose=verbose, name=name,
        l1_ratio=l1_ratio, fixed=model, anchored=anchor,
    )
