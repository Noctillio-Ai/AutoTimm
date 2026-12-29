"""AutoTimm callbacks for training integration."""

from __future__ import annotations

from autotimm.callbacks.gradual_unfreeze import GradualUnfreezeCallback
from autotimm.callbacks.json_progress import JsonProgressCallback

__all__ = ["GradualUnfreezeCallback", "JsonProgressCallback"]
