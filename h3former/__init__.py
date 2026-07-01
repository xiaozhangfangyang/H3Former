"""H3Former package.

The public package uses paper-aligned module names while preserving the legacy
trained implementation as the numerical source of truth.
"""

from .models.h3former import H3Former

__all__ = ["H3Former"]
