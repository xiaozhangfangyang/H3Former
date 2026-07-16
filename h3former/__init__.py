"""Paper-aligned H3Former package."""

from typing import Any

__all__ = ["H3Former"]


def __getattr__(name: str) -> Any:
    """Load the full vision backbone only when the model class is requested."""

    if name == "H3Former":
        from .models.h3former import H3Former

        return H3Former
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
