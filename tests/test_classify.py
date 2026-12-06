"""tl.celltypist: CellTypist's training and annotation, fitted on the sparse matrix."""

from __future__ import annotations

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
from crispyx import classify
from crispyx._kernels import _logistic_loss_grad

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


@pytest.fixture
def reference_path(tmp_path):
    path = tmp_path / "reference.h5ad"
    _reference().write(path)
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
    rows = classify._Rows(X.indptr.astype(np.int64), False, None)
    rows.data[:], rows.indices[:] = X.data, X.indices
    y = adata.obs["cell_type"].cat.codes.to_numpy().astype(np.int64)
    evaluate = classify._objective(rows, y, np.linspace(0.5, 1.5, 200), mean, sd, 1.0, multinomial, 2)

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
    monkeypatch.setattr(classify, "_BUDGET_FRACTION", 0.0)
    monkeypatch.setattr(classify, "_SCRATCH_BLOCK_BYTES", 8 * 4000)
    on_disk = _train(reference_path)
    np.testing.assert_allclose(on_disk.coef_, in_memory.coef_, atol=1e-7)
    assert list(scratch.iterdir()) == []

    def fail(*args, **kwargs):
        raise RuntimeError("killed")

    monkeypatch.setattr(classify, "_fit", fail)
    with pytest.raises(RuntimeError):
        _train(reference_path)
    assert list(scratch.iterdir()) == []


def test_not_converged_warns(reference_path):
    with pytest.warns(UserWarning, match="max_iter"):
        model = _train(reference_path, max_iter=2)
    assert not model.converged and model.n_iter == 2


def test_default_max_iter_is_celltypists():
    assert [classify._default_max_iter(n) for n in (49_999, 50_000, 499_999, 500_000)] == [1000, 500, 500, 200]


def test_save_and_load_round_trip(reference_path, tmp_path):
    model = _train(reference_path, max_iter=20)
    model.save(tmp_path / "model.npz")
    loaded = classify.LogisticClassifier.load(tmp_path / "model.npz")
    adata = ad.read_h5ad(reference_path)
    np.testing.assert_array_equal(loaded.predict_proba(adata.X, adata.var_names),
                                  model.predict_proba(adata.X, adata.var_names))
    assert loaded.version == cx.__version__ and loaded.multi_class == "ovr"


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


def test_majority_voting_over_clusters_the_graph(reference_path):
    pytest.importorskip("igraph")
    model = _train(reference_path, max_iter=100)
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
    assert [classify._over_clustering_resolution(n) for n in sizes] == [5, 10, 10, 15, 20, 25, 30]
