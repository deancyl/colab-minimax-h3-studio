"""Aggregator for auxiliary background jobs (prewarm + text/vision director)."""

from __future__ import annotations

try:
    from .jm_director import DirectorMixin, _is_transient_rpc_error, build_vision_director_registry
    from .jm_prewarm import DrivePrewarmMixin
except (ImportError, ValueError):
    from jm_director import DirectorMixin, _is_transient_rpc_error, build_vision_director_registry  # type: ignore
    from jm_prewarm import DrivePrewarmMixin  # type: ignore

__all__ = [
    "AuxJobsMixin",
    "DirectorMixin",
    "DrivePrewarmMixin",
    "_is_transient_rpc_error",
    "build_vision_director_registry",
]


class AuxJobsMixin(DrivePrewarmMixin, DirectorMixin):
    """Combined auxiliary jobs mixin preserving full backward compatibility."""
