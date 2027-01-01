"""tl.celltypist: CellTypist's training and annotation, fitted on the sparse matrix."""

from __future__ import annotations

import dataclasses
import inspect
import shutil
import tempfile
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy import optimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import crispyx as cx
import crispyx.de.logistic as cxm_de_logistic
import crispyx.singlecell.classify as cxm_classify
from crispyx.de.logistic import _logistic_loss_grad

# Fits cut short on purpose warn that they did not converge.
pytestmark = pytest.mark.filterwarnings("ignore:tl.celltypist. L-BFGS stopped:UserWarning")

N_GENES, CLASSES = 40, np.array(list("abcd"))


def _reference(n=900, seed=0, dtype=np.float32):
    """Log1p of counts per 10,000 of four classes, each with two genes up; the
    last gene has no counts."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, CLASSES.size, n)
    lam = np.full((n, N_GENES), 0.5)
    lam[np.arange(n), y] += 3
    lam[np.arange(n), y + CLASSES.size] += 2
    counts = rng.poisson(lam)
    counts[:, -1] = 0
    X = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(dtype)
    obs = pd.DataFrame({"cell_type": pd.Categorical(CLASSES[y])}, index=[f"c{i}" for i in range(n)])
    return ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)]))


def _celltypist_features(adata):
    """CellTypist's training matrix: genes with counts, StandardScaler, capped at 10."""
    X = adata.X.toarray().astype(np.float64)
    kept = X.sum(axis=0) != 0
    return np.minimum(StandardScaler().fit_transform(X[:, kept]), 10), kept


def _exact(Z, y, multi_class, weights=None):
    """scikit-learn's fit to full precision, as CellTypist's would converge:
    one-vs-rest as K binary fits (Newton), multinomial by L-BFGS. Returns
    the decision values on ``Z`` and the coefficients (classes x genes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if multi_class == "multinomial":
            model = LogisticRegression(C=1.0, tol=1e-14, max_iter=10000).fit(Z, y, sample_weight=weights)
            return model.decision_function(Z), model.coef_
        fits = [LogisticRegression(C=1.0, solver="newton-cholesky", tol=1e-14, max_iter=1000)
                .fit(Z, y == k, sample_weight=weights) for k in np.unique(y)]
    return np.column_stack([f.decision_function(Z) for f in fits]), np.vstack([f.coef_ for f in fits])


def _train(data, **kwargs):
    """Train only: no query."""
    return cx.tl.celltypist(None, reference=data, labels="cell_type",
                            **{"tol": 1e-10, "max_iter": 10000, "verbose": False, **kwargs})


@pytest.fixture(scope="module")
def reference_path(tmp_path_factory):
    """:func:`_reference`, written once and read-only: a test that writes to it works on a copy."""
    path = tmp_path_factory.mktemp("reference") / "reference.h5ad"
    _reference().write(path)
    path.chmod(0o444)
    return path


def _writable(reference_path, tmp_path):
    path = tmp_path / "reference.h5ad"
    shutil.copyfile(reference_path, path)
    return path


# --- kernel -------------------------------------------------------------------


@pytest.mark.parametrize("multinomial", [False, True])
def test_kernel_loss_and_gradient(multinomial):
    """One pass gives the weighted loss and gradient of a dense reference, in
    any split of the rows into blocks."""
    rng = np.random.default_rng(1)
    X = sp.random(200, 15, density=0.3, format="csr", random_state=2, dtype=np.float32)
    y, w = rng.integers(0, 3, 200), rng.uniform(0.2, 2, 200)
    V, b = rng.normal(0, 0.5, (15, 3)), rng.normal(0, 0.5, 3)
    Z = X.toarray().astype(np.float64) @ V + b
    onehot = np.eye(3)[y]
    if multinomial:
        top = Z.max(axis=1, keepdims=True)
        log_p = Z - top - np.log(np.exp(Z - top).sum(axis=1, keepdims=True))
        loss, R = -(w * (onehot * log_p).sum(axis=1)).sum(), w[:, None] * (np.exp(log_p) - onehot)
    else:
        loss = (w[:, None] * (np.logaddexp(0, Z) - onehot * Z)).sum()
        R = w[:, None] * (1 / (1 + np.exp(-Z)) - onehot)
    for bounds in (np.array([0, 200]), np.array([0, 13, 90, 200])):
        G, gb, losses = np.zeros((bounds.size - 1, 15, 3)), np.zeros((bounds.size - 1, 3)), np.zeros((bounds.size - 1, 3))
        _logistic_loss_grad(X.indptr, X.indices, X.data, y, w, V, b, bounds, multinomial, G, gb, losses)
        np.testing.assert_allclose(losses.sum(), loss, rtol=1e-12)
        np.testing.assert_allclose(G.sum(axis=0), X.T.toarray() @ R, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(gb.sum(axis=0), R.sum(axis=0), rtol=1e-12)


@pytest.mark.parametrize("multinomial", [False, True])
def test_objective_gradient_matches_finite_differences(multinomial):
    """The centred-coordinate gradient of the training objective (the chain
    through ``c - m W``) agrees with finite differences; for one-vs-rest the
    sum of the classes' binary objectives, whose gradient stacks theirs."""
    adata = _reference(n=200)
    X = adata.X.tocsr()
    sd = np.asarray(X.toarray().std(axis=0)) + 0.5
    mean = np.asarray(X.mean(axis=0)).ravel()
    rows = cxm_de_logistic._Rows(X.indptr.astype(np.int64), None)
    rows.data[:], rows.indices[:] = X.data, X.indices
    y = adata.obs["cell_type"].cat.codes.to_numpy().astype(np.int64)
    evaluate = cxm_de_logistic._objective(rows, y, np.linspace(0.5, 1.5, 200), mean, sd, 1.0, multinomial, 2)

    def f(theta):
        terms, grad_W, grad_c = evaluate(theta[:N_GENES * 4].reshape(N_GENES, 4), theta[N_GENES * 4:])
        return float(terms.sum()), np.concatenate([grad_W.ravel(), grad_c])

    theta = np.random.default_rng(3).normal(0, 0.3, N_GENES * 4 + 4)
    error = optimize.check_grad(lambda t: f(t)[0], lambda t: f(t)[1], theta, epsilon=1e-7)
    assert error < 1e-5 * max(1.0, np.linalg.norm(f(theta)[1]))


# --- training -----------------------------------------------------------------


@pytest.mark.parametrize("multi_class", ["ovr", "multinomial"])
@pytest.mark.parametrize("weighted", [False, True])
def test_equals_scikit_learn_on_celltypist_features(reference_path, multi_class, weighted):
    """CellTypist's model (one-vs-rest, C=1, centred z-scores capped at 10),
    computed without centring: the same decision values as scikit-learn's
    on the dense centred matrix."""
    adata = ad.read_h5ad(reference_path)
    Z, kept = _celltypist_features(adata)
    y = adata.obs["cell_type"].cat.codes.to_numpy()
    w = np.random.default_rng(4).uniform(0.2, 3, adata.n_obs) if weighted else None
    model = _train(reference_path, multi_class=multi_class, sample_weight=w)
    decision, coef = _exact(Z, y, multi_class, None if w is None else w / w.mean())
    np.testing.assert_array_equal(model.genes, adata.var_names[kept])
    np.testing.assert_allclose(model.decision_function(adata.X, adata.var_names), decision, atol=1e-4)
    np.testing.assert_allclose(model.coef_, coef, atol=1e-4)
    assert model.converged and model.multi_class == multi_class


def test_float64_input_equals_float32_input(tmp_path):
    a = _train(_reference(dtype=np.float32))
    b = _train(_reference(dtype=np.float64))
    np.testing.assert_allclose(a.coef_, b.coef_, atol=1e-5)


def test_scaling_is_celltypists(reference_path):
    """Genes without counts dropped; mean and s.d. (ddof 0) of the labelled
    cells; a constant gene scaled by 1."""
    adata = ad.read_h5ad(reference_path)
    adata.X = adata.X.toarray()
    adata.X[:, 0] = adata.X[:, 0].mean()
    model = _train(adata, check_expression=False)
    X = adata.X[:, :-1].astype(np.float64)
    np.testing.assert_allclose(model.mean, X.mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(model.sd[1:], X[:, 1:].std(axis=0), rtol=1e-8)
    assert model.sd[0] == 1.0 and model.genes.size == N_GENES - 1


def test_check_expression_rejects_other_normalisations(tmp_path):
    adata = _reference()
    adata.X = adata.X * 1.5
    with pytest.raises(ValueError, match="10,000"):
        _train(adata)
    _train(adata, check_expression=False, max_iter=5)


def test_absent_class_has_probability_zero():
    """A category without labelled cells: probability exactly 0; the rest of a
    multinomial row sums to 1."""
    adata = _reference()
    adata.obs["cell_type"] = adata.obs["cell_type"].cat.add_categories("e")
    for multi_class in ("ovr", "multinomial"):
        model = _train(adata, multi_class=multi_class)
        assert list(model.classes) == ["a", "b", "c", "d", "e"]
        proba = model.predict_proba(adata.X, adata.var_names)
        assert (proba[:, 4] == 0).all()
        if multi_class == "multinomial":
            np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-12)


def test_unlabelled_cells_and_scale_cells():
    """NaN labels are left out of the fit; scale_cells="all" takes them into
    the means and standard deviations."""
    adata = _reference()
    labels = adata.obs["cell_type"].astype(object)
    labels.iloc[::3] = np.nan
    adata.obs["partial"] = labels
    labelled = adata[labels.notna().to_numpy()].copy()
    labelled.obs["partial"] = labelled.obs["partial"].astype(str)
    a = cx.tl.celltypist(None, reference=adata, labels="partial", verbose=False, tol=1e-10, max_iter=10000)
    b = cx.tl.celltypist(None, reference=labelled, labels="partial", verbose=False, tol=1e-10, max_iter=10000)
    np.testing.assert_array_equal(a.coef_, b.coef_)
    c = cx.tl.celltypist(None, reference=adata, labels="partial", scale_cells="all", verbose=False, max_iter=5)
    np.testing.assert_allclose(c.mean, adata.X.toarray()[:, :-1].astype(np.float64).mean(axis=0), rtol=1e-10)
    with pytest.raises(ValueError, match="two"):
        cx.tl.celltypist(None, reference=adata, labels=np.where(labels.notna(), "a", None), verbose=False)


def test_mask_var_restricts_the_genes(reference_path):
    var_mask = np.zeros(N_GENES, bool)
    var_mask[:10] = True
    model = _train(reference_path, mask_var=var_mask)
    assert list(model.genes) == [f"g{i}" for i in range(10)]


def test_backed_equals_in_memory_and_threads_are_deterministic(reference_path, tmp_path):
    """File = in-memory AnnData = CSC file, bit for bit; the same n_jobs twice
    the same bits; another n_jobs differs by rounding only."""
    adata = ad.read_h5ad(reference_path)
    a = _train(reference_path, n_jobs=4)
    np.testing.assert_array_equal(a.coef_, _train(adata, n_jobs=4).coef_)
    np.testing.assert_array_equal(a.coef_, _train(reference_path, n_jobs=4).coef_)
    csc = tmp_path / "csc.h5ad"
    ad.AnnData(sp.csc_matrix(adata.X), obs=adata.obs, var=adata.var).write(csc)
    np.testing.assert_array_equal(a.coef_, _train(csc, n_jobs=4).coef_)
    np.testing.assert_allclose(a.coef_, _train(reference_path, n_jobs=1).coef_, atol=1e-6)


def test_out_of_core_fit_equals_in_memory(reference_path, monkeypatch, tmp_path):
    """Above the memory budget the training matrix goes to a scratch file,
    read a block at a time; the fit is the same, and no file is left after
    the call or after an error."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    in_memory = _train(reference_path)
    monkeypatch.setattr(cxm_de_logistic, "_BUDGET_FRACTION", 0.0)
    monkeypatch.setattr(cxm_de_logistic, "_SCRATCH_BLOCK_BYTES", 8 * 4000)
    on_disk = _train(reference_path)
    np.testing.assert_allclose(on_disk.coef_, in_memory.coef_, atol=1e-7)
    assert list(scratch.iterdir()) == []

    def fail(*args, **kwargs):
        raise RuntimeError("killed")

    monkeypatch.setattr(cxm_de_logistic, "_fit", fail)
    with pytest.raises(RuntimeError):
        _train(reference_path)
    assert list(scratch.iterdir()) == []


def test_scratch_file_beside_no_input_file_is_shown_without_its_path(monkeypatch, tmp_path, capsys):
    """An AnnData in memory has no folder to spill beside: with no room in the
    temporary directory its scratch file goes in the working directory, which
    the message names as such, not by its absolute path."""
    import crispyx.io.files as cxm_io_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cxm_io_files, "_is_ram_backed", lambda path: True)
    monkeypatch.setattr(cxm_de_logistic, "_BUDGET_FRACTION", 0.0)
    _train(_reference(), verbose=True)
    out = capsys.readouterr().out
    assert "in a scratch file in the working directory" in out
    assert str(tmp_path) not in out and str(tmp_path.resolve()) not in out
    assert list(tmp_path.iterdir()) == []


def test_not_converged_warns(reference_path):
    with pytest.warns(UserWarning, match="max_iter"):
        model = _train(reference_path, max_iter=2)
    assert not model.converged and model.n_iter == 2


def test_default_max_iter_is_celltypists():
    assert [cxm_de_logistic._default_max_iter(n) for n in (49_999, 50_000, 499_999, 500_000)] == [1000, 500, 500, 200]


def test_save_and_load_round_trip(reference_path, tmp_path):
    model = _train(reference_path, max_iter=20)
    model.save(tmp_path / "model.npz")
    loaded = cxm_de_logistic.LogisticClassifier.load(tmp_path / "model.npz")
    adata = ad.read_h5ad(reference_path)
    np.testing.assert_array_equal(loaded.predict_proba(adata.X, adata.var_names),
                                  model.predict_proba(adata.X, adata.var_names))
    assert loaded.version == cx.__version__ and loaded.multi_class == "ovr"
    # A model file without this version's format (any 0.2.x save) is refused, not read
    with np.load(tmp_path / "model.npz") as z:
        old = {key: z[key] for key in z.files if key != "format"}
    np.savez(tmp_path / "old.npz", **old)
    with pytest.raises(ValueError, match="0.2 or earlier.*train it again"):
        cxm_de_logistic.LogisticClassifier.load(tmp_path / "old.npz")


# --- annotation ---------------------------------------------------------------


def test_missing_gene_is_taken_at_its_mean(reference_path):
    """A model gene the query lacks is left out of the centred model (CellTypist):
    the same as the gene at its training mean. Extra genes and the order of
    the query's genes do not matter."""
    model = _train(reference_path, max_iter=50)
    adata = ad.read_h5ad(reference_path)[:50]
    full = adata.X.toarray().astype(np.float64)
    at_mean = full.copy()
    at_mean[:, 3] = model.mean[3]
    expected = model.decision_function(at_mean, adata.var_names)
    order = [i for i in reversed(range(N_GENES)) if i != 3]
    query = np.column_stack([full[:, order], np.ones(50)])
    names = [f"g{i}" for i in order] + ["extra"]
    np.testing.assert_allclose(model.decision_function(query, names), expected, atol=1e-10)


def test_annotation_written_to_the_file(reference_path, tmp_path):
    model = _train(reference_path, max_iter=100)
    query = tmp_path / "query.h5ad"
    adata = ad.read_h5ad(reference_path)
    adata.write(query)
    assert cx.tl.celltypist(query, model, prefix="ct_", verbose=False) is model
    out = ad.read_h5ad(query)
    np.testing.assert_array_equal(out.X.toarray(), adata.X.toarray())
    proba = model.predict_proba(adata.X, adata.var_names)
    np.testing.assert_allclose(out.obsm["ct_celltypist_probability"], proba, rtol=1e-6)
    np.testing.assert_allclose(out.obs["ct_conf_score"], proba.max(axis=1))
    np.testing.assert_array_equal(out.obs["ct_predicted_labels"].astype(str), model.predict(adata.X, adata.var_names))
    assert list(out.uns["ct_celltypist"]["classes"]) == list(model.classes)
    assert (out.obs["ct_predicted_labels"].astype(str) == adata.obs["cell_type"].astype(str)).mean() > 0.9


def test_one_call_trains_and_annotates(reference_path, tmp_path):
    """A reference trains and the query is annotated in one call, which
    returns the model; a saved model annotates the same."""
    reference = ad.read_h5ad(reference_path)
    query = reference[:300].copy()
    model = cx.tl.celltypist(query, reference=reference_path, labels="cell_type", max_iter=100, verbose=False)
    assert "predicted_labels" in query.obs and "predicted_labels" not in reference.obs
    model.save(tmp_path / "model.npz")
    again = reference[:300].copy()
    loaded = cx.tl.celltypist(again, tmp_path / "model.npz", verbose=False)
    np.testing.assert_array_equal(loaded.coef_, model.coef_)
    pd.testing.assert_frame_equal(again.obs, query.obs)
    np.testing.assert_array_equal(again.obsm["celltypist_probability"], query.obsm["celltypist_probability"])


def test_arguments_say_what_to_do(reference_path):
    model = _train(reference_path, max_iter=5)
    query = ad.read_h5ad(reference_path)
    with pytest.raises(ValueError, match="not both"):
        cx.tl.celltypist(query, model, reference=reference_path, labels="cell_type")
    with pytest.raises(ValueError, match="not both"):
        cx.tl.celltypist(query)
    with pytest.raises(ValueError, match="labels"):
        cx.tl.celltypist(query, reference=reference_path)
    with pytest.raises(ValueError, match="labels"):
        cx.tl.celltypist(query, model, labels="cell_type")
    with pytest.raises(ValueError, match="nothing to do"):
        cx.tl.celltypist(None, model)


def test_prob_match_joins_labels_and_marks_unassigned(reference_path):
    model = _train(reference_path, max_iter=100)
    adata = ad.read_h5ad(reference_path)
    cx.tl.celltypist(adata, model, mode="prob match", p_thres=0.3, verbose=False)
    proba = adata.obsm["celltypist_probability"].astype(np.float64)
    expected = ["|".join(model.classes[row > 0.3]) or "Unassigned" for row in proba]
    np.testing.assert_array_equal(adata.obs["predicted_labels"].astype(str), expected)


def test_majority_voting_on_given_clusters(reference_path):
    """CellTypist's rule: each cluster's most frequent label, Heterogeneous
    below min_prop."""
    model = _train(reference_path, max_iter=100)
    adata = ad.read_h5ad(reference_path)
    clusters = np.repeat(np.arange(9), 100).astype(str)
    adata.obs["cluster"] = clusters
    cx.tl.celltypist(adata, model, majority_voting=True, over_clustering="cluster", min_prop=0.5, verbose=False)
    table = adata.obs
    predicted = table["predicted_labels"].astype(str).to_numpy()
    for cluster in np.unique(clusters):
        values, counts = np.unique(predicted[clusters == cluster], return_counts=True)
        expected = values[counts.argmax()] if counts.max() / counts.sum() >= 0.5 else "Heterogeneous"
        assert set(table.loc[clusters == cluster, "majority_voting"].astype(str)) == {expected}
    np.testing.assert_array_equal(table["over_clustering"].astype(str), clusters)


def test_majority_voting_over_clusters_the_graph(reference_path, tmp_path):
    pytest.importorskip("igraph")
    model = _train(reference_path, max_iter=100)
    reference_path = _writable(reference_path, tmp_path)
    cx.pp.pca(reference_path, n_comps=10, use_highly_variable=False, show_progress=False)
    cx.pp.neighbors(reference_path, n_neighbors=15, show_progress=False)
    cx.tl.celltypist(reference_path, model, majority_voting=True, verbose=False)
    out = ad.read_h5ad(reference_path)
    assert out.obs["over_clustering"].nunique() > 1
    assert set(out.obs["majority_voting"].astype(str)) <= set(model.classes)
    with pytest.raises(ValueError, match="neighbour graph"):
        cx.tl.celltypist(_reference(n=60), model, majority_voting=True, verbose=False)


def test_over_clustering_resolution_is_celltypists():
    sizes = (4_999, 5_000, 19_999, 39_999, 99_999, 199_999, 200_000)
    assert [cxm_classify._over_clustering_resolution(n) for n in sizes] == [5, 10, 10, 15, 20, 25, 30]


# --- hierarchy ----------------------------------------------------------------

# a split only at level 3; b refined into b and b2; b2 renamed b2x at level 3
LEAVES = np.array(["a1", "a2", "b", "b2x", "c1", "c2"])
LEVEL1 = np.array(["a", "a", "b", "b", "c", "c"])
LEVEL2 = np.array(["a", "a", "b", "b2", "c1", "c2"])


def _tree_reference(n=1200, seed=1):
    """Log1p of counts per 10,000 of six leaves under three classes, each
    class and each leaf with a gene up; the last gene has no counts."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, LEAVES.size, n)
    lam = np.full((n, N_GENES), 0.5)
    lam[np.arange(n), s // 2] += 3
    lam[np.arange(n), 3 + s] += 2
    counts = rng.poisson(lam)
    counts[:, -1] = 0
    X = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    obs = pd.DataFrame({"level1": LEVEL1[s], "level2": LEVEL2[s], "level3": LEAVES[s]},
                       index=[f"c{i}" for i in range(n)])
    return ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)]))


def _train_tree(data, **kwargs):
    return cx.tl.celltypist(None, reference=data, **{"labels": ["level1", "level2", "level3"], "tol": 1e-10,
                                                     "max_iter": 10000, "verbose": False, **kwargs})


@pytest.fixture(scope="module")
def tree():
    adata = _tree_reference()
    return adata, _train_tree(adata)


def test_hierarchy_from_label_columns(tree):
    adata, model = tree
    assert isinstance(model, cxm_classify.HierarchicalClassifier)
    assert sorted(model.children) == ["a", "b", "b2", "c"]
    assert model.levels == {"a": 3, "b": 2, "b2": 3, "c": 2}
    np.testing.assert_array_equal(model.classes, LEAVES)
    np.testing.assert_array_equal(model.children["b2"].classes, ["b2x"])  # renamed: one class
    assert model.n_levels == 3 and all(m.multi_class == "multinomial" for _, m in model.models())


def _path_product(model, X, names):
    """Each leaf's probability as the product of every model's own
    probabilities along its path."""
    prob = {}
    for key, node in model.models():  # parents first; a subtype named as its class replaces it once used
        p = node.predict_proba(X, names) * (prob[key][:, None] if key else 1)
        prob.update({cls: p[:, j] for j, cls in enumerate(node.classes)})
    return np.column_stack([prob[cls] for cls in model.classes])


def test_hierarchy_leaf_is_the_product_along_its_path(tree):
    """P(leaf) = P(class) P(leaf | class) ...: leaves sum to 1, a class's
    subtypes to the class's probability, a renamed class keeps it."""
    adata, model = tree
    leaf = model.predict_proba(adata.X, adata.var_names)
    np.testing.assert_allclose(leaf.sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(leaf, _path_product(model, adata.X, adata.var_names), rtol=1e-10)
    root = model.root.predict_proba(adata.X, adata.var_names)
    for i, cls in enumerate(model.root.classes):
        np.testing.assert_allclose(leaf[:, LEVEL1 == cls].sum(axis=1), root[:, i], rtol=1e-10)
    b2 = model.children["b"].predict_proba(adata.X, adata.var_names)[:, 1] * root[:, 1]
    np.testing.assert_allclose(leaf[:, list(model.classes).index("b2x")], b2, rtol=1e-10)


def test_hierarchy_nodes_equal_models_trained_on_their_cells(tree):
    """Each subtype model is the flat model trained on its class's cells only;
    models trained separately and put together give the same hierarchy."""
    adata, model = tree
    cells = adata[adata.obs["level1"] == "c"].copy()
    alone = cx.tl.celltypist(None, reference=cells, labels="level2", multi_class="multinomial", tol=1e-10,
                             max_iter=10000, verbose=False)
    np.testing.assert_array_equal(model.children["c"].coef_, alone.coef_)
    np.testing.assert_array_equal(model.children["c"].mean, alone.mean)
    composed = cxm_classify.HierarchicalClassifier(model.root, {**model.children, "c": alone}, model.levels)
    np.testing.assert_array_equal(composed.predict_proba(adata.X, adata.var_names),
                                  model.predict_proba(adata.X, adata.var_names))


def test_hierarchy_annotation_levels(tree):
    adata, model = tree
    query = adata.copy()
    cx.tl.celltypist(query, model, verbose=False)
    leaf = model.predict_proba(adata.X, adata.var_names)
    obs = query.obs
    np.testing.assert_allclose(query.obsm["celltypist_probability"], leaf, rtol=1e-6)
    np.testing.assert_array_equal(obs["predicted_labels"].astype(str), model.classes[leaf.argmax(axis=1)])
    np.testing.assert_allclose(obs["conf_score"], leaf.max(axis=1))
    for level, names in ((1, LEVEL1), (2, LEVEL2)):  # a level's class: the sum of its leaves
        groups = pd.Index(names)
        p = np.column_stack([leaf[:, groups == g].sum(axis=1) for g in groups.unique()])
        np.testing.assert_array_equal(obs[f"predicted_labels_level{level}"].astype(str),
                                      groups.unique()[p.argmax(axis=1)])
        np.testing.assert_allclose(obs[f"conf_score_level{level}"], p.max(axis=1), rtol=1e-10)
    assert "predicted_labels_level3" not in obs
    uns = query.uns["celltypist"]
    np.testing.assert_array_equal(uns["nodes"], ["a", "a1", "a2", "b", "b", "b2", "b2x", "c", "c1", "c2"])
    np.testing.assert_array_equal(uns["parents"], ["", "a", "a", "", "b", "b", "b2", "", "c", "c"])
    np.testing.assert_array_equal(uns["levels"], [1, 3, 3, 1, 2, 2, 3, 1, 2, 2])


def test_hierarchy_is_as_accurate_as_a_flat_model_of_the_leaves(tree):
    adata, model = tree
    flat = cx.tl.celltypist(None, reference=adata, labels="level3", multi_class="multinomial", tol=1e-10,
                            max_iter=10000, verbose=False)
    held_out = _tree_reference(seed=7)
    truth = held_out.obs["level3"].to_numpy()
    tree_accuracy = (model.predict(held_out.X, held_out.var_names) == truth).mean()
    flat_accuracy = (flat.predict(held_out.X, held_out.var_names) == truth).mean()
    assert tree_accuracy > 1 / LEAVES.size + 0.3 and abs(tree_accuracy - flat_accuracy) < 0.05


def test_hierarchy_prob_match_abstains(tree):
    adata, model = tree
    query = adata.copy()
    cx.tl.celltypist(query, model, mode="prob match", p_thres=0.99, verbose=False)
    leaf = query.obsm["celltypist_probability"].astype(np.float64)
    expected = np.where(leaf.max(axis=1) > 0.99, model.classes[leaf.argmax(axis=1)], "Unassigned")
    np.testing.assert_array_equal(query.obs["predicted_labels"].astype(str), expected)
    assert 0 < (expected == "Unassigned").mean() < 1


def test_hierarchy_reads_each_models_genes_by_name(tree):
    """The query's gene order and extra genes do not matter; a gene the query
    lacks is taken at each model's own training mean, as in a flat model."""
    adata, model = tree
    X = adata.X[:100].toarray().astype(np.float64)
    order = [i for i in reversed(range(N_GENES)) if i != 5]
    query = np.column_stack([X[:, order], np.ones(100)])
    names = [f"g{i}" for i in order] + ["extra"]
    np.testing.assert_allclose(model.predict_proba(query, names), _path_product(model, query, names), rtol=1e-10)
    np.testing.assert_allclose(model.predict_proba(X[:, ::-1], [f"g{i}" for i in reversed(range(N_GENES))]),
                               model.predict_proba(X, adata.var_names), rtol=1e-12)


def test_hierarchy_save_load_and_file_annotation(tree, tmp_path):
    adata, model = tree
    model.save(tmp_path / "tree.npz")
    loaded = cxm_classify.HierarchicalClassifier.load(tmp_path / "tree.npz")
    np.testing.assert_array_equal(loaded.predict_proba(adata.X, adata.var_names),
                                  model.predict_proba(adata.X, adata.var_names))
    assert loaded.levels == model.levels
    with pytest.raises(ValueError, match="HierarchicalClassifier.load"):
        cxm_de_logistic.LogisticClassifier.load(tmp_path / "tree.npz")
    path = tmp_path / "query.h5ad"
    adata.write(path)
    assert isinstance(cx.tl.celltypist(path, tmp_path / "tree.npz", prefix="h_", verbose=False),
                      cxm_classify.HierarchicalClassifier)
    out = ad.read_h5ad(path)
    expected = adata.copy()
    cx.tl.celltypist(expected, model, prefix="h_", verbose=False)
    for column in ("h_predicted_labels", "h_predicted_labels_level1", "h_predicted_labels_level2"):
        np.testing.assert_array_equal(out.obs[column].astype(str), expected.obs[column].astype(str))
    np.testing.assert_array_equal(out.uns["h_celltypist"]["nodes"], expected.uns["h_celltypist"]["nodes"])


def test_hierarchy_rejects_what_is_not_a_tree(tree):
    adata, model = tree
    H = cxm_classify.HierarchicalClassifier
    flat = cx.tl.celltypist(None, reference=adata, labels="level2", max_iter=50, verbose=False)  # one-vs-rest
    with pytest.raises(ValueError, match="multinomial"):
        H(flat, {})
    with pytest.raises(ValueError, match="multinomial"):
        _train_tree(adata, multi_class="ovr", max_iter=5)
    with pytest.raises(ValueError, match="no other model"):
        H(model.root, {"zzz": model.children["c"]})
    with pytest.raises(ValueError, match="only once"):  # c1, c2 under both a and c
        H(model.root, {"a": model.children["c"], "c": model.children["c"]})
    sub = model.children["c"]
    p_q, r_s = dataclasses.replace(sub, classes=np.array(["p", "q"])), dataclasses.replace(sub, classes=np.array(["r", "s"]))
    with pytest.raises(ValueError, match="cannot be reached"):  # each refines a class of the other
        H(model.root, {"r": p_q, "p": r_s})
    with pytest.raises(ValueError, match="not below"):
        H(model.root, dict(model.children), {"c": 1})
    with pytest.raises(ValueError, match="var_names"):
        model.predict_proba(np.zeros((2, N_GENES)))
    bad = adata.copy()
    bad.obs["level2"] = np.where(bad.obs["level3"] == "a1", "c1", bad.obs["level2"])  # c1 under a and c
    with pytest.raises(ValueError, match="under one class only"):
        cx.tl.celltypist(None, reference=bad, labels=["level1", "level2"], verbose=False)
    with pytest.raises(ValueError, match="two or more"):
        cx.tl.celltypist(None, reference=adata, labels=["level1"], verbose=False)


def test_hierarchy_looks_past_a_level_without_labels(tree):
    """A class whose cells have no label at a middle column is refined at the
    next column that has them."""
    adata, _ = tree
    gap = adata.copy()
    gap.obs["level2"] = np.where(gap.obs["level1"] == "c", None, gap.obs["level2"])
    model = _train_tree(gap, max_iter=200)
    assert model.levels["c"] == 3 and set(model.children["c"].classes) == {"c1", "c2"}


def test_hierarchy_reads_only_the_obs_of_the_reference(tree, monkeypatch):
    adata, _ = tree
    reads, expression = [], cxm_de_logistic._expression
    for _module in (cxm_classify, cxm_de_logistic):
        monkeypatch.setattr(_module, "_expression", lambda *a, **k: reads.append(1) or expression(*a, **k))
    model = _train_tree(adata, max_iter=50)
    assert len(reads) == sum(m.classes.size > 1 for _, m in model.models())  # one per trained model


# --- review fixes -----------------------------------------------------------


@pytest.mark.parametrize("multi_class", ["ovr", "multinomial"])
def test_training_runs_on_n_jobs_threads_in_every_thread(reference_path, monkeypatch, multi_class):
    """numba's thread count is per Python thread: one-vs-rest evaluates on
    the runs' threads, which must use n_jobs too."""
    import numba

    if numba.config.NUMBA_NUM_THREADS < 3:
        pytest.skip("needs three numba threads")
    seen, kernel = [], cxm_de_logistic._logistic_loss_grad
    monkeypatch.setattr(cxm_de_logistic, "_logistic_loss_grad", lambda *a: seen.append(numba.get_num_threads()) or kernel(*a))
    _train(reference_path, max_iter=5, n_jobs=2, multi_class=multi_class)
    assert seen and set(seen) == {2}


def test_per_cell_labels_as_a_list(reference_path):
    adata = ad.read_h5ad(reference_path)
    by_list = cx.tl.celltypist(None, reference=adata, labels=adata.obs["cell_type"].astype(str).tolist(),
                               max_iter=20, verbose=False)
    by_column = _train(adata, max_iter=20, tol=1e-4)
    np.testing.assert_array_equal(by_list.coef_, by_column.coef_)


def test_a_series_is_matched_by_its_index_and_keeps_its_categories(reference_path):
    adata = ad.read_h5ad(reference_path)
    by_column = _train(adata, max_iter=20, tol=1e-4)
    shuffled = adata.obs["cell_type"].sample(frac=1.0, random_state=0)
    by_series = cx.tl.celltypist(None, reference=adata, labels=shuffled, max_iter=20, verbose=False)
    np.testing.assert_array_equal(by_series.coef_, by_column.coef_)
    with pytest.raises(ValueError, match="index"):
        cx.tl.celltypist(None, reference=adata, labels=shuffled.reset_index(drop=True), verbose=False)
    wider = adata.obs["cell_type"].cat.add_categories(["z"])
    model = cx.tl.celltypist(None, reference=adata, labels=wider, max_iter=20, verbose=False)
    assert list(model.classes) == [*CLASSES, "z"]
    assert (model.predict_proba(adata.X, adata.var_names)[:, -1] == 0).all()


def test_majority_voting_refuses_cells_without_a_cluster(reference_path):
    model = _train(reference_path, max_iter=20)
    adata = ad.read_h5ad(reference_path)
    adata.obs["cluster"] = np.where(np.arange(adata.n_obs) < 10, None, "k")
    with pytest.raises(ValueError, match="no cluster for 10 cells"):
        cx.tl.celltypist(adata, model, majority_voting=True, over_clustering="cluster", verbose=False)
    assert "predicted_labels" not in adata.obs


def test_majority_voting_without_igraph_says_how_to_install_it(reference_path, monkeypatch, tmp_path):
    import sys

    model = _train(reference_path, max_iter=20)
    monkeypatch.setitem(sys.modules, "igraph", None)
    with pytest.raises(ImportError, match=r"crispyx\[leiden\]"):
        cx.tl.celltypist(_writable(reference_path, tmp_path), model, majority_voting=True, verbose=False)


def test_labels_are_written_as_categories(reference_path, tmp_path):
    model = _train(reference_path, max_iter=20)
    adata = ad.read_h5ad(reference_path)
    adata.obs["cluster"] = np.repeat(np.arange(9), 100).astype(str)
    cx.tl.celltypist(adata, model, majority_voting=True, over_clustering="cluster", verbose=False)
    path = tmp_path / "query.h5ad"
    ad.read_h5ad(reference_path).write(path)
    cx.tl.celltypist(path, model, verbose=False)
    for obs, columns in ((adata.obs, ("predicted_labels", "over_clustering", "majority_voting")),
                         (ad.read_h5ad(path).obs, ("predicted_labels",))):
        assert all(isinstance(obs[c].dtype, pd.CategoricalDtype) for c in columns)
        assert obs["conf_score"].dtype == np.float64


def test_a_model_saved_under_any_name_loads_from_it(reference_path, tree, tmp_path):
    model = _train(reference_path, max_iter=20)
    model.save(tmp_path / "model")
    assert not (tmp_path / "model.npz").exists()
    np.testing.assert_array_equal(cxm_de_logistic.LogisticClassifier.load(tmp_path / "model").coef_, model.coef_)
    _, hierarchy = tree
    hierarchy.save(tmp_path / "tree")
    query = ad.read_h5ad(reference_path)
    query.obs = pd.DataFrame(index=query.obs_names)
    assert isinstance(cx.tl.celltypist(query, tmp_path / "tree", verbose=False), cxm_classify.HierarchicalClassifier)


# --- second review ------------------------------------------------------------


def test_var_names_must_name_every_column(reference_path, tree):
    """The kernel indexes the gene map by column without a bounds check."""
    model = _train(reference_path, max_iter=20)
    adata = ad.read_h5ad(reference_path)
    with pytest.raises(ValueError, match="columns for"):
        model.predict(adata.X, adata.var_names[:-5])
    tree_data, hierarchy = tree
    with pytest.raises(ValueError, match="columns for"):
        hierarchy.predict_proba(tree_data.X, tree_data.var_names[:-5])


def test_hierarchy_on_repeated_cell_names(tree):
    adata, model = tree
    repeated = adata.copy()
    repeated.obs_names = ["cell"] * repeated.n_obs
    again = _train_tree(repeated)
    for (_, a), (_, b) in zip(model.models(), again.models()):
        np.testing.assert_array_equal(a.coef_, b.coef_)


def test_hierarchy_refuses_finer_labels_under_a_subtype_of_its_class_name(tree):
    adata, _ = tree
    finer = adata.copy()
    finer.obs["level3"] = np.where(finer.obs["level2"] == "b", "b-naive", finer.obs["level3"])
    with pytest.raises(ValueError, match="subtype of its own name"):
        _train_tree(finer, max_iter=5)


def test_a_gene_whose_squares_underflow_trains_as_dropped(reference_path):
    """Pass 1 sizes the rows before the kept genes are known; a gene counted
    there but dropped after (every square underflows to 0) leaves zeroed
    slots, which change nothing."""
    adata = ad.read_h5ad(reference_path)
    X = adata.X.toarray().astype(np.float64)
    without = X.copy()
    without[:, 0] = 0
    tiny = without.copy()
    tiny[::3, 0] = 1e-170
    kwargs = dict(labels="cell_type", check_expression=False, tol=1e-10, max_iter=10000, verbose=False)
    a = cx.tl.celltypist(None, reference=ad.AnnData(sp.csr_matrix(tiny), obs=adata.obs, var=adata.var), **kwargs)
    b = cx.tl.celltypist(None, reference=ad.AnnData(sp.csr_matrix(without), obs=adata.obs, var=adata.var), **kwargs)
    assert "g0" not in a.genes
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_fewer_threads_for_memory_warns(reference_path, monkeypatch):
    monkeypatch.setattr(cxm_de_logistic, "_BUFFER_FRACTION", 1e-12)
    with pytest.warns(UserWarning, match="training on 1 of 2 threads"):
        _train(reference_path, max_iter=5, n_jobs=2)


# --- third review -------------------------------------------------------------


def test_hierarchy_of_categoricals_with_unused_categories(tree):
    """The root is trained on the labels that occur, as every other node."""
    adata, model = tree
    shared = pd.CategoricalDtype(sorted({*LEVEL1, *LEVEL2, *LEAVES, "unused"}))
    cat = adata.copy()
    for column in ("level1", "level2", "level3"):
        cat.obs[column] = cat.obs[column].astype(shared)
    again = _train_tree(cat)
    np.testing.assert_array_equal(again.classes, model.classes)
    np.testing.assert_array_equal(again.root.classes, model.root.classes)


def test_query_checks_run_before_training(reference_path, monkeypatch):
    """A fitted model is not lost to a query that cannot be annotated."""
    def no_training(*args, **kwargs):
        raise AssertionError("trained before the query was checked")

    monkeypatch.setattr(cxm_classify, "_train", no_training)
    query = ad.read_h5ad(reference_path)
    with pytest.raises(ValueError, match="neighbour graph"):
        cx.tl.celltypist(query, reference=reference_path, labels="cell_type", majority_voting=True, verbose=False)
    query.obs["cluster"] = np.where(np.arange(query.n_obs) < 10, None, "k")
    with pytest.raises(ValueError, match="no cluster for 10 cells"):
        cx.tl.celltypist(query, reference=reference_path, labels="cell_type", majority_voting=True,
                         over_clustering="cluster", verbose=False)


def test_label_columns_as_an_index_and_a_misspelt_one(tree):
    adata, _ = tree
    again = _train_tree(adata, labels=pd.Index(["level1", "level2", "level3"]), max_iter=5)
    assert isinstance(again, cxm_classify.HierarchicalClassifier)
    with pytest.raises(ValueError, match=r"not columns: \['levl2'\]"):
        _train_tree(adata, labels=["level1", "levl2"], max_iter=5)


@pytest.mark.parametrize("on_disk", [False, True])
def test_a_new_annotation_removes_the_last_ones_other_columns(tree, tmp_path, on_disk):
    adata, model = tree
    flat = _train_tree(adata, labels="level3", max_iter=20)
    query = adata.copy()
    query.obs["cluster"] = np.repeat(np.arange(12), 100).astype(str)
    if on_disk:
        query.write(tmp_path / "query.h5ad")
        query = tmp_path / "query.h5ad"
    read = (lambda: ad.read_h5ad(query).obs) if on_disk else (lambda: query.obs)
    cx.tl.celltypist(query, flat, majority_voting=True, over_clustering="cluster", verbose=False)
    assert {"majority_voting", "over_clustering", "cluster"} <= set(read().columns)
    cx.tl.celltypist(query, model, verbose=False)
    columns = set(read().columns)
    assert {"predicted_labels_level1", "predicted_labels_level2", "conf_score_level1"} <= columns
    assert not {"majority_voting", "over_clustering"} & columns and "cluster" in columns  # the user's: kept
    cx.tl.celltypist(query, flat, verbose=False)
    assert not any(c.endswith(("_level1", "_level2")) for c in read().columns)
    assert {"level1", "level2", "level3", "cluster", "predicted_labels", "conf_score"} <= set(read().columns)


def test_numeric_labels_are_sorted_as_numbers(reference_path):
    adata = ad.read_h5ad(reference_path)
    adata.obs["number"] = adata.obs["cell_type"].map({"a": 2, "b": 10, "c": 1, "d": 30}).astype(int)
    model = cx.tl.celltypist(None, reference=adata, labels="number", max_iter=20, verbose=False)
    np.testing.assert_array_equal(model.classes, ["1", "2", "10", "30"])
    adata.obs["mixed"] = adata.obs["cell_type"].map({"a": 2, "b": "x", "c": 1, "d": "y"}).astype(object)
    model = cx.tl.celltypist(None, reference=adata, labels="mixed", max_iter=20, verbose=False)
    np.testing.assert_array_equal(model.classes, ["1", "2", "x", "y"])


def test_a_refined_label_under_two_classes_is_named_as_such(tree):
    adata, _ = tree
    shared = adata.copy()
    leaf = shared.obs["level3"].to_numpy()
    shared.obs["level2"] = np.where(np.isin(leaf, ["a1", "b"]), "x", np.where(leaf == "a2", "a2", shared.obs["level2"]))
    with pytest.raises(ValueError, match=r"label 'x' falls under \['a', 'b'\]"):
        _train_tree(shared, max_iter=5)


def test_repeated_gene_names_are_refused_where_they_are_ambiguous(reference_path):
    adata = ad.read_h5ad(reference_path)
    names = adata.var_names.to_numpy().copy()
    names[1] = names[0]
    repeated = adata.copy()
    repeated.var_names = names
    with pytest.raises(ValueError, match=r"repeat among the genes kept \(\['g0'\]\)"):
        _train(repeated, max_iter=5)
    keep = np.ones(adata.n_vars, bool)
    keep[1] = False
    _train(repeated, mask_var=keep, max_iter=5)  # one copy left out: trains

    model = _train(adata, max_iter=20)
    other = adata.var_names.to_numpy().copy()
    other[-1] = other[-2] = "not_a_model_gene"  # g38 left out, g39 (no counts) never in the model
    query = adata.copy()
    query.var_names = other
    expected = model.predict_proba(adata[:, :-2].X, adata.var_names[:-2])
    np.testing.assert_allclose(model.predict_proba(query.X, query.var_names), expected)
    with pytest.raises(ValueError, match=r"var_names repeat for model genes \(\['g0'\]\)"):
        model.predict(repeated.X, repeated.var_names)
    twice = dataclasses.replace(model, genes=np.where(model.genes == "g1", "g0", model.genes))
    with pytest.raises(ValueError, match="the model's genes repeat"):
        twice.predict(adata.X, adata.var_names)


def test_a_per_cell_list_of_column_names_is_labels(reference_path):
    adata = ad.read_h5ad(reference_path)
    for kind in CLASSES:
        adata.obs[kind] = adata.obs["cell_type"] == kind  # indicator columns named as the types
    model = cx.tl.celltypist(None, reference=adata, labels=list(adata.obs["cell_type"]), max_iter=20, verbose=False)
    assert isinstance(model, cxm_de_logistic.LogisticClassifier)
    np.testing.assert_array_equal(model.classes, CLASSES)


def test_a_hierarchy_with_one_class_at_the_top(tree):
    adata, model = tree
    one = adata.copy()
    one.obs.insert(0, "level0", "all")
    deeper = _train_tree(one, labels=["level0", "level1", "level2", "level3"])
    assert list(deeper.root.classes) == ["all"] and deeper.levels["all"] == 2
    np.testing.assert_array_equal(deeper.classes, model.classes)
    np.testing.assert_allclose(deeper.predict_proba(adata.X, adata.var_names),
                               model.predict_proba(adata.X, adata.var_names), atol=1e-12)
    # Without var_names: the genes of the models that read (the root's is a stand-in).
    np.testing.assert_array_equal(deeper.predict(adata.X[:, :-1]), deeper.predict(adata.X, adata.var_names))
    one.obs["level1"] = "all-again"  # renames only: no level splits the cells
    one.obs["level2"] = "x"
    with pytest.raises(ValueError, match="splits the labelled cells into two or more labels"):
        _train_tree(one, labels=["level0", "level1", "level2"], max_iter=5)
    query = adata.copy()
    cx.tl.celltypist(query, deeper, verbose=False)
    assert (query.obs["predicted_labels_level1"] == "all").all()
    assert (query.obs["predicted_labels"] == model.predict(adata.X, adata.var_names)).all()


def test_the_users_over_clustering_column_is_left_as_it_is(tree):
    adata, model = tree
    query = adata.copy()
    query.obs["over_clustering"] = np.repeat(np.arange(12), 100)
    cx.tl.celltypist(query, model, majority_voting=True, over_clustering="over_clustering", verbose=False)
    assert query.obs["over_clustering"].dtype == np.int64 and "majority_voting" in query.obs
    cx.tl.celltypist(query, model, verbose=False)
    assert "over_clustering" in query.obs and "majority_voting" not in query.obs


def test_a_label_column_given_twice_is_named(tree):
    adata, _ = tree
    with pytest.raises(ValueError, match=r"the column\(s\) \['level2'\] more than once"):
        _train_tree(adata, labels=["level2", "level2"], max_iter=5)


def test_non_finite_values_outside_mask_var_are_ignored(reference_path):
    adata = ad.read_h5ad(reference_path)
    X = adata.X.toarray()
    X[::7, 5] = np.nan
    bad = ad.AnnData(sp.csr_matrix(X), obs=adata.obs, var=adata.var)
    keep = np.ones(adata.n_vars, bool)
    keep[5] = False
    with pytest.raises(ValueError, match="NaN or infinite"):
        _train(bad, max_iter=5)
    masked = _train(bad, mask_var=keep, max_iter=20)
    np.testing.assert_array_equal(masked.coef_, _train(adata, mask_var=keep, max_iter=20).coef_)


def test_signed_expression_warns_that_zeros_escape_the_cap(reference_path):
    adata = ad.read_h5ad(reference_path)
    X = adata.X.toarray()
    X[:, 0] = -50.0
    X[::10, 0] = -49.0  # stored, far below 0: a mean under -10 sd
    signed = ad.AnnData(sp.csr_matrix(X), obs=adata.obs, var=adata.var)
    with pytest.warns(UserWarning, match="looks signed"):
        _train(signed, check_expression=False, max_iter=5)


def test_hierarchy_errors_print_plain_names(tree):
    _, model = tree
    with pytest.raises(ValueError, match=r"class 'a1' is in the models of \['a', 'c'\]"):
        cxm_classify.HierarchicalClassifier(model.root, {**model.children, "c": model.children["a"]})


# --- additions before 0.2.17 --------------------------------------------------


def test_extra_scores(tree):
    adata, model = tree
    query = adata.copy()
    cx.tl.celltypist(query, model, extra_scores=True, verbose=False)
    proba = model.predict_proba(adata.X, adata.var_names)
    p = np.sort(proba, axis=1)
    np.testing.assert_allclose(query.obs["conf_margin"], p[:, -1] - p[:, -2], atol=1e-6)
    # the leaf given its parent: over the parent's probability, the sum of the leaves below it
    under = {"a1": ["a1", "a2"], "a2": ["a1", "a2"], "b": ["b", "b2x"], "b2x": ["b2x"], "c1": ["c1", "c2"],
             "c2": ["c1", "c2"]}
    column = {c: i for i, c in enumerate(model.classes)}
    leaf = query.obs["predicted_labels"].astype(str).to_numpy()
    above = np.array([proba[i, [column[c] for c in under[x]]].sum() for i, x in enumerate(leaf)])
    np.testing.assert_allclose(query.obs["conf_score_conditional"], query.obs["conf_score"] / above, rtol=1e-5)
    flat = _train_tree(adata, labels="level3", max_iter=50)
    cx.tl.celltypist(query, flat, extra_scores=True, verbose=False)
    assert "conf_margin" in query.obs and "conf_score_conditional" not in query.obs


@pytest.mark.parametrize("multi_class", ["ovr", "multinomial"])
def test_elastic_net_is_scikit_learns(reference_path, multi_class):
    adata = ad.read_h5ad(reference_path)
    Z, _ = _celltypist_features(adata)
    y = adata.obs["cell_type"].to_numpy()
    model = _train(reference_path, multi_class=multi_class, l1_ratio=0.7, C=0.05, tol=1e-12)
    # scikit-learn 1.10 dropped ``penalty``: ``l1_ratio`` alone gives the elastic net
    net = {"penalty": "elasticnet"} if "penalty" in inspect.signature(LogisticRegression).parameters else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if multi_class == "multinomial":
            ref = LogisticRegression(C=0.05, l1_ratio=0.7, solver="saga", tol=1e-12, max_iter=100000,
                                     **net).fit(Z, y).coef_
        else:
            ref = np.vstack([LogisticRegression(C=0.05, l1_ratio=0.7, solver="saga", tol=1e-12, max_iter=100000,
                                                **net).fit(Z, y == k).coef_ for k in CLASSES])
    np.testing.assert_allclose(model.coef_, ref, atol=2e-4)
    assert ((model.coef_ == 0) == (np.abs(ref) < 1e-8)).mean() > 0.97  # the lasso's zeros, exactly
    assert model.l1_ratio == 0.7
    assert cxm_de_logistic.LogisticClassifier.load(_saved(model)).l1_ratio == 0.7


def _saved(model):
    path = tempfile.mkdtemp() + "/m.npz"
    model.save(path)
    return path


def test_refit(reference_path):
    adata = ad.read_h5ad(reference_path)
    model = _train(adata, max_iter=200)
    # warm start, penalty toward 0: the fit on the same cells from scratch, in fewer iterations
    warm = cx.tl.celltypist_refit(model, adata, "cell_type", anchor=False, tol=1e-10, verbose=False)
    np.testing.assert_allclose(warm.coef_, _train(adata).coef_, atol=1e-5)
    assert warm.n_iter < _train(adata).n_iter
    # anchored: few cells of a new class leave the known classes near the model, and add the class
    few = adata[:60].copy()
    few.obs["cell_type"] = np.where(np.arange(60) < 30, "e", few.obs["cell_type"].astype(str))
    x = few.X.tolil()  # edited outside the AnnData: newer anndata refuses a LIL X
    x[:30, 39] = 5.0  # its marker: the gene without counts in the reference
    few.X = x.tocsr()
    new = cx.tl.celltypist_refit(model, few, "cell_type", check_expression=False, verbose=False)
    assert list(new.classes) == [*CLASSES, "e"] and new.genes.tolist() == model.genes.tolist()
    np.testing.assert_array_equal(new.mean, model.mean)
    assert np.abs(new.coef_[:4] - model.coef_).max() < 0.5 * np.abs(model.coef_).max()
    assert (new.predict(few.X[:30], few.var_names) == "e").mean() > 0.9
    # anchored, a known class without cells is fitted too (these cells are not it); unanchored, it is kept
    only_e = few[:30].copy()
    only_e.obs["cell_type"] = "e"
    only_e.obs.loc[only_e.obs_names[:5], "cell_type"] = CLASSES[0]
    moved = cx.tl.celltypist_refit(model, only_e, "cell_type", check_expression=False, verbose=False)
    kept = cx.tl.celltypist_refit(model, only_e, "cell_type", anchor=False, check_expression=False, verbose=False)
    assert not np.array_equal(moved.coef_[1:4], model.coef_[1:4])
    np.testing.assert_array_equal(kept.coef_[1:4], model.coef_[1:4])


def test_feature_selection(reference_path):
    model = _train(reference_path, feature_selection=True, top_genes=3, max_iter=200)
    assert 4 <= model.genes.size <= 12  # the union of each class's 3 genes
    with pytest.raises(ValueError, match="only"):
        _train(reference_path, feature_selection=True, top_genes=100)


def test_logreg_markers_are_scikit_learns(reference_path, tmp_path):
    adata = ad.read_h5ad(reference_path)
    result = cx.tl.rank_genes_groups(reference_path, groupby="cell_type", method="logreg",
                                     output_path=tmp_path / "logreg.h5ad", tol=1e-10, max_iter=10000, verbose=False)
    X = adata.X.toarray().astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Newton-CG: the same multinomial fit as the default L-BFGS, reached exactly and sooner.
        sk = LogisticRegression(C=1.0, solver="newton-cg", tol=1e-12, max_iter=10000).fit(
            X, adata.obs["cell_type"].astype(str))
    scores = np.asarray(result.X)
    assert list(result.obs_names) == list(CLASSES)
    np.testing.assert_allclose(scores, sk.coef_, atol=1e-4)
    assert np.isnan(np.asarray(result.layers["pvalue"])).all()
    # the top marker of each class is its own gene (genes 0-3 are up in classes a-d)
    np.testing.assert_array_equal(scores[:, :N_GENES - 1].argmax(axis=1), np.arange(4))
    # Scanpy's table of a group reads the coefficients as its scores
    table = cx.pl.rank_genes_groups_df(tmp_path / "logreg.h5ad", group="a")
    assert table["names"].iloc[0] == adata.var_names[0]
    np.testing.assert_allclose(table["scores"].iloc[0], scores[0].max())


@pytest.mark.parametrize("kwargs, groups, fitted", [
    (dict(reference="b"), ["a", "c", "d"], "abcd"),
    (dict(perturbations=["d", "a", "c"]), ["d", "a", "c"], "acd"),
    (dict(reference="b", perturbations=["c", "b", "a"]), ["c", "a"], "abc"),
], ids=["control sorts among the groups", "groups out of label order", "control among the perturbations"])
def test_logreg_scores_a_group_by_its_own_coefficients(reference_path, tmp_path, kwargs, groups, fitted):
    """The model orders its classes by label: each group's scores are its own
    class's coefficients, whatever the order of the groups and wherever the
    control sorts; a control named in ``perturbations`` is not a group."""
    adata = ad.read_h5ad(reference_path)
    labels = adata.obs["cell_type"].astype(str)
    keep = labels.isin(list(fitted)).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = LogisticRegression(C=1.0, solver="newton-cg", tol=1e-12, max_iter=10000).fit(
            adata.X[keep].toarray().astype(np.float64), labels[keep])
    result = cx.tl.rank_genes_groups(reference_path, groupby="cell_type", method="logreg", **kwargs,
                                     output_path=tmp_path / "logreg.h5ad", tol=1e-10, max_iter=10000, verbose=False)
    assert list(result.obs_names) == groups
    coef = dict(zip(sk.classes_, sk.coef_))
    np.testing.assert_allclose(np.asarray(result.X), np.stack([coef[g] for g in groups]), atol=1e-4)


def test_celltypist_pkl_is_read_without_running_it(reference_path, tmp_path):
    import pickle

    # a model as celltypist.train writes it: {"Model": LogisticRegression with .features, "Scaler_": StandardScaler}
    adata = ad.read_h5ad(reference_path)
    X = adata.X.toarray().astype(np.float64)
    scaler = StandardScaler().fit(X)
    Z = np.minimum(scaler.transform(X), 10)  # CellTypist's cap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=1000).fit(Z, adata.obs["cell_type"].astype(str))
    clf.features = adata.var_names.to_numpy()
    path = tmp_path / "model.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"Model": clf, "Scaler_": scaler, "description": {"details": "test"}}, fh)
    model = cxm_de_logistic.LogisticClassifier.from_celltypist(path)
    assert list(model.classes) == list(clf.classes_) and list(model.genes) == list(adata.var_names)
    assert model.C == 1.0  # scikit-learn's default, which 1.10 stores as 'deprecated'
    np.testing.assert_allclose(model.decision_function(adata.X, adata.var_names), clf.decision_function(Z),
                               atol=1e-10)
    query = adata.copy()
    cx.tl.celltypist(query, path, check_expression=False, verbose=False)  # model= takes the .pkl itself
    np.testing.assert_array_equal(query.obs["predicted_labels"].astype(str), clf.predict(Z))

    # anything but scikit-learn's and NumPy's objects is refused, before it runs
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return exec, (f"open({str(marker)!r}, 'w').close()",)

    bad = tmp_path / "bad.pkl"
    with open(bad, "wb") as fh:
        pickle.dump({"Model": Payload(), "Scaler_": scaler}, fh)
    with pytest.raises(pickle.UnpicklingError, match="builtins.exec"):
        cxm_de_logistic.LogisticClassifier.from_celltypist(bad)
    with pytest.raises(pickle.UnpicklingError):
        cx.tl.celltypist(adata.copy(), bad, verbose=False)
    assert not marker.exists()
