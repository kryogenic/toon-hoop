"""Standalone transparent-background real-life animated emote cutout tool."""

from __future__ import annotations

__version__ = "0.1.0"

from emote_cutout.config import CutoutConfig, load_clip_config
from emote_cutout.cutout import CutoutResult, run_pipeline

__all__ = [
    "__version__",
    "CutoutConfig",
    "CutoutResult",
    "load_clip_config",
    "run_pipeline",
]
