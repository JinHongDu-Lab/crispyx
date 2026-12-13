"""crispyx's modules import only from their own layer or the ones below it, function-level imports included."""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "crispyx"

# Lowest first. A module is placed by its longest matching prefix.
LAYERS = [
    ["_version", "profiling", "_messages", "_memory", "_disk", "_checkpoint", "_provenance", "_grouping", "_irls",
     "_kernels", "_h5codec"],
    ["data"],
    ["_statistics", "_size_factors", "glm", "de"],
    ["qc", "hvg", "dimred", "sample", "pseudobulk", "residual", "batch", "score", "programs", "_nmf", "cnv", "classify"],
    ["plotting"],
    ["_namespaces", "_preflight", ""],
]
# (importer, imported): upward edges still to remove
EXCEPTIONS = {("de", "classify")}


def _module(path: Path) -> str:
    parts = list(path.relative_to(PKG).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _layer(module: str) -> tuple[int, str]:
    best = None
    for rank, prefixes in enumerate(LAYERS):
        for prefix in prefixes:
            if module == prefix or module.startswith(prefix + ".") or prefix == "":
                if best is None or len(prefix) > len(best[1]):
                    best = (rank, prefix)
    assert best is not None, module
    return best


def _imports(path: Path, module: str):
    is_package = path.name == "__init__.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        base = module.split(".") if module else []
        if not is_package:
            base = base[:-1]
        base = base[: len(base) - (node.level - 1)]
        target = ".".join(base + (node.module.split(".") if node.module else []))
        names = [target] if node.module else [".".join(filter(None, [target, a.name])) for a in node.names]
        for name in names:
            yield node.lineno, name


def test_every_import_goes_down_or_sideways():
    upward = []
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        module = _module(path)
        rank, prefix = _layer(module)
        for line, target in _imports(path, module):
            target_rank, target_prefix = _layer(target)
            if target_rank > rank and (prefix, target_prefix) not in EXCEPTIONS:
                upward.append(f"{path.relative_to(PKG)}:{line} imports {target} (layer {target_rank} > {rank})")
    assert not upward, "\n".join(upward)
