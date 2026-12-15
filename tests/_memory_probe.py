"""Run one crispyx call at a fixed memory budget and report what it used.

Run as a script by ``test_memory_contract.py``: ``python _memory_probe.py
'<json>'`` with ``function`` (a path from ``crispyx``, as ``tl.t_test``),
``kwargs``, ``data`` and ``warmup`` (h5ad paths), ``output`` and
``budget_bytes``. A first call on the small ``warmup`` file compiles the
kernels and loads what the function imports, so the measured call's growth
is the data's. Prints one JSON line: the budget the call resolved, the
process's resident size before the measured call and its peak after.
"""

from __future__ import annotations

import gc
import json
import resource
import sys
from pathlib import Path

import psutil

import crispyx as cx
from crispyx._core import budget as _memory


def _peak_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # bytes on macOS, KiB on Linux


def main() -> None:
    args = json.loads(sys.argv[1])
    function = cx
    for part in args["function"].split("."):
        function = getattr(function, part)
    # memory_limit_gb is the whole process's: its size once crispyx was
    # imported, plus the budget the call is to keep within.
    limit_gb = (_memory._baseline_bytes() + args["budget_bytes"]) / 1e9
    kwargs = dict(args["kwargs"], memory_limit_gb=limit_gb, verbose=False)
    output = Path(args["output"])
    function(args["warmup"], output_path=output.with_name("warmup_" + output.name), **kwargs)
    gc.collect()
    _memory.release_freed_memory()
    before = psutil.Process().memory_info().rss
    function(args["data"], output_path=output, **kwargs)
    print(json.dumps({
        "budget": _memory._resolve_memory_limit_bytes(limit_gb),
        "before": before,
        "peak": _peak_rss(),
    }))


if __name__ == "__main__":
    main()
