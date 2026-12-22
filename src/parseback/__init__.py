"""Derive and check the `response_template` of a model from its chat template."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api import Derivation, check, derive
    from .chat import ChatFormat, load
    from .layout import Underivable
    from .prove import Outcome, Report

__all__ = ["ChatFormat", "Derivation", "Outcome", "Report", "Underivable", "check", "derive", "load"]


def __getattr__(name: str) -> Any:
    """Import Transformers only when something needs it, so that `parseback --help` is instant and quiet."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(".api", __name__), name)
