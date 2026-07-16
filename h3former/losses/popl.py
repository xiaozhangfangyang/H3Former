"""Hypergraph Partial Order Preservation Loss (POPL)."""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn
import torch.nn.functional as F

from .lorentz import expmap0, lorentz_distance


class HypergraphPartialOrderPreservationLoss(nn.Module):
    def __init__(self, curvature: float = 0.1) -> None:
        super().__init__()
        self.curvature = curvature

    def forward(self, level_features: Iterable[torch.Tensor]) -> torch.Tensor:
        levels: List[torch.Tensor] = list(level_features)
        if len(levels) < 2:
            return levels[0].sum() * 0.0 if levels else torch.tensor(0.0)
        losses = []
        for child, parent in zip(levels[:-1], levels[1:]):
            if child.ndim != 3 or parent.ndim != 3:
                raise ValueError("each hierarchy level must have shape [batch, regions, feature_dim]")
            if child.shape[0] != parent.shape[0] or child.shape[2] != parent.shape[2]:
                raise ValueError("adjacent hierarchy levels must share batch and feature dimensions")
            if child.shape[1] % parent.shape[1] != 0:
                raise ValueError("each parent must correspond to an equal-size adjacent child group")

            group_size = child.shape[1] // parent.shape[1]
            parent_for_children = parent.repeat_interleave(group_size, dim=1)
            parent_h = expmap0(parent_for_children, curvature=self.curvature)
            child_h = expmap0(child, curvature=self.curvature)
            distance = lorentz_distance(parent_h, child_h, curvature=self.curvature)

            # Eq. (18) explicitly applies ReLU to d_L.  Since d_L is
            # non-negative this is intentionally a direct distance penalty,
            # with no unreported margin.
            losses.append(F.relu(distance).mean())
        return torch.stack(losses).mean()


POPL = HypergraphPartialOrderPreservationLoss
