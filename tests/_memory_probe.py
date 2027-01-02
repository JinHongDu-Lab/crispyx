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
import inspect
import json
import re
import resource
import sys
from pathlib import Path

import psutil

import crispyx as cx
from crispyx._core import budget as _memory


def _reset_peak_rss() -> None:
    """Restart the peak from the current resident size where the system can
    (Linux, since 4.0). macOS keeps the process's lifetime peak, which bounds
    the call's from above."""
    if sys.platform.startswith("linux"):
        Path("/proc/self/clear_refs").write_text("5")


def _peak_rss() -> int:
    """The process's peak resident size, in bytes. On Linux ``VmHWM``, not
    ``ru_maxrss``: at exec the kernel records in ``ru_maxrss`` the peak of the
    parent a ``vfork`` (as ``subprocess`` uses) shares memory with, so it also
    held the test run's own gigabytes."""
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes
    status = Path("/proc/self/status").read_text()
    return int(re.search(r"^VmHWM:\s+(\d+) kB", status, re.MULTILINE).group(1)) * 1024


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

    def call(data: str, out: Path) -> None:
        writes = "output_path" in inspect.signature(function).parameters
        function(data, **({"output_path": out} if writes else {}), **kwargs)

    call(args["warmup"], output.with_name("warmup_" + output.name))
    gc.collect()
    _memory.release_freed_memory()
    _reset_peak_rss()
    before = psutil.Process().memory_info().rss
    call(args["data"], output)
    print(json.dumps({
        "budget": _memory._resolve_memory_limit_bytes(limit_gb),
        "before": before,
        "peak": _peak_rss(),
    }))


if __name__ == "__main__":
    main()
