"""Compatibility shim forwarding `bridge_adapter` to `src/core/bridge_adapter.py`."""

from __future__ import annotations

import sys

try:
    from .core import bridge_adapter as _core_mod
except (ImportError, ValueError):
    from core import bridge_adapter as _core_mod  # type: ignore[no-redef]

sys.modules[__name__] = _core_mod
