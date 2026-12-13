"""pp.check_data: the mistakes that mislead an analysis without failing it."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import crispyx as cx
from crispyx.preprocessing.metadata import normalise_perturbation_labels


def _write(path: Path, labels, *, genes=None, n_counts=True, x=None) -> Path:
    n = len(labels)
    genes = genes if genes is not None else ["NKX2-5", "GATA4", "TBX5", "HLA-B", "CTRL", "MYH6", "MT-CO1"]
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, (n, len(genes))).astype(np.float32) if x is None else x
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(n)])
    if n_counts:
        obs["n_counts"] = counts.sum(axis=1)
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes)).write(path)
    return path


def _messages(issues, level):
    return [i.message for i in issues if i.level == level]


def test_clean_file_has_no_issues(tmp_path):
    path = _write(tmp_path / "ok.h5ad", ["control", "NKX2-5", "GATA4"] * 4)
    assert cx.pp.check_data(path, perturbation_column="perturbation", verbose=False) == []


def test_label_problems_are_reported(tmp_path):
    labels = ["control", "NTC", "Gata4", "GATA4", "TBX5_GTGGGAGCCTGGGGGTGAGG", "sg HLA-B", "MYH6_2", "CTRL", "ZZZ9"] * 2
    path = _write(tmp_path / "labels.h5ad", labels)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", control_label="control", verbose=False)
    errors, warnings = _messages(issues, "error"), _messages(issues, "warning")
    assert any("control synonyms" in m and "'NTC'" in m for m in errors)
    assert any("differing only by case" in m for m in errors)
    assert any("spacer" in m for m in errors)
    assert any("whitespace or a separator" in m for m in errors)
    assert any("read like a control but are also measured genes" in m and "CTRL" in m for m in warnings)
    assert any("underscore" in m and "MYH6_2" in m for m in warnings)
    assert any("name no gene in var" in m and "ZZZ9" in m for m in warnings)
    with pytest.raises(ValueError, match="error\\(s\\)"):
        cx.raise_on_errors(issues)


def test_missing_column_control_and_labels(tmp_path):
    path = _write(tmp_path / "x.h5ad", ["control", "GATA4", None, "nan"] * 3)
    issues = cx.pp.check_data(path, perturbation_column="nope", verbose=False)
    assert any("no column 'nope'" in m for m in _messages(issues, "error"))
    issues = cx.pp.check_data(path, perturbation_column="perturbation", control_label="NTC", verbose=False)
    assert any("no cell carries the control label 'NTC'" in m for m in _messages(issues, "error"))
    assert any("6 cells have no perturbation label" in m for m in _messages(issues, "warning"))
    # A control label with no column to check it in is an error, not skipped.
    with pytest.raises(ValueError, match="control_label='NTC' needs perturbation_column"):
        cx.pp.check_data(path, control_label="NTC", verbose=False)


def test_ambiguous_control_inference_is_an_error(tmp_path):
    path = _write(tmp_path / "x.h5ad", ["control", "NTC", "GATA4"] * 3)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", verbose=False)
    assert any("look like a control" in m for m in _messages(issues, "error"))


def test_gene_and_count_problems(tmp_path):
    genes = ["ENSG00000183072", "ENSG00000136574", "ENSG00000089225", "ENSG00000234745", "ENSG00000141510", "ENSG00000197616"]
    path = _write(tmp_path / "x.h5ad", ["control", "GATA4"] * 6, genes=genes)
    var = cx.load_var(path)
    var["symbol"] = ["A", "B", "C", "D", "E", "F"]
    cx.write_var(path, var)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", verbose=False)
    assert any("Ensembl IDs" in m and "gene_name_column='symbol'" in m for m in _messages(issues, "warning"))
    # duplicate var_names
    var.index = ["A", "A", "C", "D", "E", "F"]
    cx.write_var(path, var)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", verbose=False)
    assert any("duplicate var_names" in m for m in _messages(issues, "error"))
    # non-integer X and a row sum above n_counts
    with h5py.File(path, "r+") as f:
        f["X/data"][0] = 0.5
    obs = cx.load_obs(path)
    obs["n_counts"] = obs["n_counts"].astype(float) - 3
    cx.write_obs(path, obs)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", verbose=False)
    assert any("does not hold integer counts" in m for m in _messages(issues, "warning"))
    assert any("row sum above their 'n_counts'" in m for m in _messages(issues, "error"))


def test_inconsistent_pointers_are_an_error(tmp_path):
    path = _write(tmp_path / "x.h5ad", ["control", "GATA4"] * 6)
    with h5py.File(path, "r+") as f:
        indptr = f["X/indptr"][...]
        del f["X/indptr"]
        f["X"].create_dataset("indptr", data=indptr[:-2])
    issues = cx.pp.check_data(path, perturbation_column="perturbation", verbose=False)
    assert any("not written completely" in m for m in _messages(issues, "error"))


def test_verbose_prints_each_issue(tmp_path, capsys):
    path = _write(tmp_path / "x.h5ad", ["control", "NTC", "GATA4"] * 3)
    cx.pp.check_data(path, perturbation_column="perturbation", control_label="control")
    out = capsys.readouterr().out
    assert "error: control synonyms" in out and "errors, " in out


# --- normalise_perturbation_labels(target_pattern=...) -------------------------


def test_target_pattern_keeps_hyphenated_symbols_whole(tmp_path):
    labels = ["NKX2-5_-_172659581.23-P1P2", "HLA-B_+_31355001.23-P1", "non-targeting_00006", "GATA4_-_1.23-P1"]
    path = _write(tmp_path / "x.h5ad", labels)
    got = normalise_perturbation_labels(
        path, "perturbation", strip_suffix_regex=r"_\d+$", target_pattern=r"^(.+?)_[+-]_\d+",
        canonical_control="control", inplace=False,
    )
    assert got.tolist() == ["NKX2-5", "HLA-B", "control", "GATA4"]
    with pytest.raises(ValueError, match="exactly one capture group"):
        normalise_perturbation_labels(path, "perturbation", target_pattern=r"^.+?_[+-]_\d+", inplace=False)


def test_split_genes_are_reported(tmp_path):
    genes = ["ENSG00000183072", "ENSG00000183072_PAR_Y", "ENSG00000136574", "ENSG00000089225", "ENSG00000234745", "ENSG00000141510"]
    path = _write(tmp_path / "x.h5ad", ["control", "GATA4"] * 6, genes=genes)
    var = cx.load_var(path)
    var["symbol"] = ["A", "A", "B", "C", "C", "E"]
    cx.write_var(path, var)
    warnings = _messages(cx.pp.check_data(path, perturbation_column="perturbation", gene_name_column="symbol",
                                          verbose=False), "warning")
    assert any("1 genes have a _PAR_Y row" in m for m in warnings)
    assert any("2 symbols in 'symbol' sit on more than one row" in m and "'A', 'C'" in m for m in warnings)
    # Genes without a symbol are not repeats of one another.
    var["symbol"] = ["A", None, "B", None, "C", "E"]
    cx.write_var(path, var)
    warnings = _messages(cx.pp.check_data(path, perturbation_column="perturbation", gene_name_column="symbol",
                                          verbose=False), "warning")
    assert not any("sit on more than one row" in m for m in warnings)
    var.index = ["NKX2-5", "NKX2-5-1", "GATA4", "GATA4-1", "GATA4-2", "MYH6"]
    cx.write_var(path, var)
    warnings = _messages(cx.pp.check_data(path, perturbation_column="perturbation", verbose=False), "warning")
    assert any("3 var_names look like copies of other var_names made unique" in m and "'NKX2-5-1'" in m for m in warnings)
    assert not any("_PAR_Y" in m for m in warnings)
    # An Ensembl ID's version is not a copy's suffix.
    var.index = ["ENSG00000183072", "ENSG00000183072.5", "GATA4", "B", "C", "MYH6"]
    cx.write_var(path, var)
    warnings = _messages(cx.pp.check_data(path, perturbation_column="perturbation", verbose=False), "warning")
    assert not any("made unique" in m for m in warnings)


def test_an_unknown_gene_name_column_is_an_error(tmp_path):
    genes = ["ENSG00000183072", "ENSG00000136574", "ENSG00000089225", "ENSG00000234745", "ENSG00000141510", "ENSG00000197616"]
    path = _write(tmp_path / "x.h5ad", ["control", "GATA4"] * 6, genes=genes)
    var = cx.load_var(path)
    var["symbol"] = ["A", "B", "C", "D", "E", "F"]
    cx.write_var(path, var)
    issues = cx.pp.check_data(path, perturbation_column="perturbation", gene_name_column="symbols", verbose=False)
    assert any("no column 'symbols'" in m for m in _messages(issues, "error"))
    # the rest of the checks run as without the column: the Ensembl-ID warning still names the right one
    assert any("gene_name_column='symbol'" in m for m in _messages(issues, "warning"))
    issues = cx.pp.check_data(path, perturbation_column="perturbation", gene_name_column="symbol", verbose=False)
    assert not any("no column" in m for m in _messages(issues, "error"))


def test_a_csc_file_is_sampled_by_gene_window(tmp_path, monkeypatch):
    """A row window of a CSC file reads the whole matrix, so the sampled
    windows are columns instead and the row-sum check is skipped, with a
    warning that says so."""
    import crispyx.preprocessing.qc as qc

    n_cells, genes = 2000, [f"g{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, (n_cells, len(genes))).astype(np.float32)
    counts[5, 3] = 0.5  # not a count
    obs = pd.DataFrame({"perturbation": ["control"] * (n_cells // 2) + ["KO"] * (n_cells // 2),
                        "n_counts": counts.sum(axis=1) - 100.0}, index=[f"c{i}" for i in range(n_cells)])
    ad.AnnData(sp.csc_matrix(counts), obs=obs, var=pd.DataFrame(index=genes)).write(tmp_path / "csc.h5ad")
    keys: list = []
    real_read_backed = qc.read_backed

    class _Recording:
        def __init__(self, backed):
            self._backed = backed

        def __getattr__(self, name):
            return getattr(self._backed, name)

        @property
        def X(self):
            inner = self._backed.X

            class _Proxy:
                def __getitem__(self, key):
                    keys.append(key)
                    return inner[key]

            return _Proxy()

    monkeypatch.setattr(qc, "read_backed", lambda path, *a, **k: _Recording(real_read_backed(path, *a, **k)))
    issues = cx.pp.check_data(tmp_path / "csc.h5ad", perturbation_column="perturbation", verbose=False)
    assert keys and all(isinstance(key, tuple) and key[0] == slice(None) for key in keys), keys
    assert not _messages(issues, "error")
    warnings_ = _messages(issues, "warning")
    assert any("does not hold integer counts" in w for w in warnings_)
    assert any("stored as CSC" in w and "n_counts" in w for w in warnings_)
    # the same matrix as CSR: rows are sampled and the totals are checked
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes)).write(tmp_path / "csr.h5ad")
    issues = cx.pp.check_data(tmp_path / "csr.h5ad", perturbation_column="perturbation", verbose=False)
    assert any("row sum above" in e for e in _messages(issues, "error"))


def test_a_file_without_perturbations_gets_the_gene_and_count_checks(tmp_path):
    """No perturbation column: no label checks, every gene and count check."""
    genes = ["GATA4", "GATA4_1", "TBX5", "TBX5.1", "MYH6", "MT-CO1"]
    x = np.random.default_rng(0).poisson(2.0, (12, len(genes))).astype(np.float32)
    x[0, 0] = 0.5
    path = _write(tmp_path / "cohort.h5ad", ["S1", "S2"] * 6, genes=genes, x=x)
    issues = cx.pp.check_data(path, verbose=False)
    assert _messages(issues, "error") == []
    warnings = _messages(issues, "warning")
    assert any("2 var_names look like copies" in m and "'GATA4_1', 'TBX5.1'" in m for m in warnings)
    assert any("does not hold integer counts" in m for m in warnings)
    assert not any("label" in m or "mitochondrial" in m for m in warnings)


def test_no_mitochondrial_gene_is_reported(tmp_path):
    genes = ["ENSG00000136574", "ENSG00000089225", "ENSG00000198804"]
    path = _write(tmp_path / "x.h5ad", ["a", "b"] * 6, genes=genes)
    # Ensembl IDs alone hide MT-CO1 (ENSG00000198804): the IDs are reported,
    # not a missing mitochondrial gene.
    warnings = _messages(cx.pp.check_data(path, verbose=False), "warning")
    assert any("var_names are Ensembl IDs" in m for m in warnings)
    assert not any("mitochondrial" in m for m in warnings)
    symbols = _write(tmp_path / "symbols.h5ad", ["a", "b"] * 6, genes=["GATA4", "TBX5", "MYH6"])
    assert any("no mitochondrial gene" in m for m in _messages(cx.pp.check_data(symbols, verbose=False), "warning"))
    # The symbols are in a column of var, found without being named.
    var = cx.load_var(path)
    var["gene_symbols"] = ["GATA4", "TBX5", "MT-CO1"]
    cx.write_var(path, var)
    warnings = _messages(cx.pp.check_data(path, verbose=False), "warning")
    assert not any("mitochondrial" in m for m in warnings)
    var["gene_symbols"] = ["GATA4", "TBX5", "mt-Co1"]  # mouse
    cx.write_var(path, var)
    assert not any("mitochondrial" in m for m in _messages(cx.pp.check_data(path, verbose=False), "warning"))
