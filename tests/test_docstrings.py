"""Every public function and class documents each of its parameters, and
every function what it returns, so ``help()`` and the API pages are whole;
their examples run as written."""

from __future__ import annotations

import inspect
import re
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

import crispyx as cx

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]

NAMESPACES = ("pp", "pb", "tl", "pl")

#: Public functions whose docstring refers to another's for all of their
#: parameters, which are that function's.
SAME_PARAMETERS_AS = {
    "cx.pp.qc_summary": "cx.quality_control_summary",
    "cx.read_csv": "cx.read_text",
}


def _public() -> dict[str, object]:
    """Each public callable once: under its namespace name when it has one."""
    found: dict[str, object] = {}
    seen: set[int] = set()
    for namespace in NAMESPACES:
        for name in dir(getattr(cx, namespace)):
            obj = getattr(getattr(cx, namespace), name)
            if not name.startswith("_") and id(obj) not in seen:
                seen.add(id(obj))
                found[f"cx.{namespace}.{name}"] = obj
    for name in cx.__all__:
        obj = getattr(cx, name)
        if name in (*NAMESPACES, "__version__") or not callable(obj) or id(obj) in seen:
            continue
        if getattr(obj, "__module__", "") == "typing":  # a type alias, e.g. PseudobulkMethod
            continue
        seen.add(id(obj))
        found[f"cx.{name}"] = obj
    return found


PUBLIC = _public()
_SECTION = re.compile(r"^(?P<title>[A-Z][A-Za-z ]+)\n-{3,}\n", re.M)


def _sections(obj) -> dict[str, str]:
    doc = inspect.cleandoc(obj.__doc__ or "")
    marks = list(_SECTION.finditer(doc))
    return {
        mark["title"]: doc[mark.end(): marks[i + 1].start() if i + 1 < len(marks) else len(doc)]
        for i, mark in enumerate(marks)
    }


def _described(section: str) -> set[str]:
    """The names a numpydoc Parameters or Attributes section describes; a
    line ``a, b`` describes both."""
    return {
        part.strip().lstrip("*")
        for line in section.splitlines() if line and not line[0].isspace()
        for part in line.split(":")[0].split(",")
    }


def _documented(obj) -> set[str]:
    sections = _sections(obj)
    names = _described(sections.get("Parameters", ""))
    if inspect.isclass(obj):
        names |= _described(sections.get("Attributes", ""))
    return names


def _parameters(obj) -> list[str]:
    return [name for name in inspect.signature(obj).parameters if name not in ("self", "args", "kwargs")]


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_each_parameter_is_documented(name):
    obj = PUBLIC[name]
    assert obj.__doc__, f"{name} has no docstring"
    if name in SAME_PARAMETERS_AS:
        other = PUBLIC.get(SAME_PARAMETERS_AS[name]) or getattr(cx, SAME_PARAMETERS_AS[name].removeprefix("cx."))
        assert other.__name__ in obj.__doc__, f"{name}'s docstring does not name {other.__name__}"
        assert set(_parameters(obj)) == set(_parameters(other))
        obj = other
    missing = [parameter for parameter in _parameters(obj) if parameter not in _documented(obj)]
    assert not missing, f"{name} does not document {missing}"


@pytest.mark.parametrize("name", sorted(name for name, obj in PUBLIC.items() if not inspect.isclass(obj)))
def test_each_function_says_what_it_returns(name):
    obj = PUBLIC[name]
    if inspect.signature(obj).return_annotation in (None, "None"):
        return
    assert {"Returns", "Yields"} & set(_sections(obj)), f"{name} has no Returns section"


#: Public callables whose examples need files other than the demo screen.
NEEDS_OTHER_FILES = {"cx.pp.concat_h5ad": "several screens to concatenate"}


def _example(obj) -> str:
    """The ``>>>`` lines of the Examples section, as one script."""
    lines = []
    for line in _sections(obj).get("Examples", "").splitlines():
        if line.startswith((">>> ", "... ")):
            lines.append(line[4:])
        elif line in (">>>", "..."):
            lines.append("")
    return "\n".join(lines)


EXAMPLES = {name: code for name, obj in PUBLIC.items() if (code := _example(obj))}


def test_the_examples_not_run_say_why():
    assert set(NEEDS_OTHER_FILES) <= set(EXAMPLES)


@pytest.mark.parametrize("name", sorted(set(EXAMPLES) - set(NEEDS_OTHER_FILES)))
def test_each_example_runs(name, tmp_path, monkeypatch):
    """In a new folder holding the demo screen as ``screen.h5ad``: perturbations
    ``AARS`` and ``AMIGO3``, controls labelled ``control``, and two lanes in
    ``obs["lane"]`` for the examples that adjust for one."""
    import matplotlib.pyplot as plt

    shutil.copyfile(ROOT / "data" / "Adamson_subset.h5ad", tmp_path / "screen.h5ad")
    obs = cx.load_obs(tmp_path / "screen.h5ad")
    obs["lane"] = pd.Categorical(np.where(np.arange(len(obs)) % 2, "L2", "L1"))
    cx.write_obs(tmp_path / "screen.h5ad", obs)
    monkeypatch.chdir(tmp_path)
    try:
        exec(compile(EXAMPLES[name], name, "exec"), {})
    finally:
        plt.close("all")
