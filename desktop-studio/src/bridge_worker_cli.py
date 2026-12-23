"""Compatibility shim forwarding `bridge_worker_cli` to `src/core/bridge_worker_cli.py`."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    _target = Path(__file__).resolve().parent / "core" / "bridge_worker_cli.py"
    runpy.run_path(str(_target), run_name="__main__")
else:
    try:
        from .core import bridge_worker_cli as _core_mod
    except (ImportError, ValueError):
        from core import bridge_worker_cli as _core_mod  # type: ignore[no-redef]

    sys.modules[__name__] = _core_mod
