"""The README's and the guide pages' examples marked to run here run as
written, on the small screen in ``data/``.

A Python block preceded by ``<!-- test: run -->`` (Markdown) or by the
comment ``.. test: run`` (reStructuredText) is run in a new folder holding a
copy of ``data/Adamson_subset.h5ad``; a page's marked blocks run in order in
one namespace, with ``crispyx`` imported as ``cx`` as the guide pages assume.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
_MARKDOWN = re.compile(r"^<!-- test: run -->\n```python\n(.*?)^```", re.M | re.S)
_RST = re.compile(r"^\.\. test: run\n\n\.\. code-block:: python\n\n((?:(?: {3}.*)?\n)+)", re.M)


def _marked_blocks(page: Path) -> list[str]:
    text = page.read_text()
    if page.suffix == ".md":
        return [match[1] for match in _MARKDOWN.finditer(text)]
    return [textwrap.dedent(match[1]) for match in _RST.finditer(text)]


PAGES = {page.name: blocks for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.rst"))]
         if (blocks := _marked_blocks(page))}


def test_the_quick_starts_are_marked():
    """The quick starts are the first code a reader runs."""
    assert {"README.md", "quickstart.rst", "quality_control.rst"} <= set(PAGES)


def test_every_mark_precedes_a_block():
    """A mark the pattern misses (a typo, a missing blank line) would leave
    its block untested without a failure."""
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.rst"))]:
        marks = page.read_text().count("<!-- test: run -->" if page.suffix == ".md" else ".. test: run")
        assert marks == len(_marked_blocks(page)), page.name


@pytest.mark.parametrize("page", sorted(PAGES))
def test_marked_examples_run(page, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    import crispyx as cx

    (tmp_path / "data").mkdir()
    shutil.copyfile(ROOT / "data" / "Adamson_subset.h5ad", tmp_path / "data" / "Adamson_subset.h5ad")
    monkeypatch.chdir(tmp_path)
    namespace = {"cx": cx}
    try:
        for block in PAGES[page]:
            exec(compile(block, page, "exec"), namespace)
    finally:
        plt.close("all")


def test_every_function_the_docs_name_exists():
    """``cx.<name>`` and ``cx.<namespace>.<name>`` in the pages, the changelog
    aside, which also names what a version removed."""
    import crispyx as cx

    missing = set()
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.rst"))]:
        if page.name == "changelog.rst":
            continue
        for namespace, name in re.findall(r"\bcx\.(?:(pp|pb|tl|pl)\.)?([A-Za-z]\w*)", page.read_text(encoding="utf-8")):
            if not hasattr(getattr(cx, namespace) if namespace else cx, name):
                missing.add(f"{page.name}: cx.{namespace + '.' if namespace else ''}{name}")
    assert not missing
