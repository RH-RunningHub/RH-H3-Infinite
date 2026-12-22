"""Cognition Layer Public Exports (`rh_infinite/agent/cognition/__init__.py`)."""

from .affect import AffectModel
from .brain import WindowBrain, classify_reply_depth

__all__ = ["AffectModel", "WindowBrain", "classify_reply_depth"]
