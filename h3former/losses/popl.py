"""Hypergraph Partial Order Preservation Loss (POPL)."""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn

from .lorentz import expmap0, lorentz_distance


class HypergraphPartialOrderPreservationLoss(nn.Module):
    def __init__(self, curvature: float = 0.1) -> None:
        super().__init__()
        self.curvature = curvature

    def forward(self, level_features: Iterable[torch.Tensor]) -> torch.Tensor:
        levels: List[torch.Tensor] = list(level_features)
        if len(levels) < 2:
            device = levels[0].device if levels else "cpu"
            return torch.tensor(0.0, device=device)
        losses = []
        for child, parent in zip(levels[:-1], levels[1:]):
            group_size = child.shape[1] // parent.shape[1]
            child_grouped = child.view(child.shape[0], parent.shape[1], group_size, child.shape[-1])
            child_summary = child_grouped.max(dim=2).values
            parent_h = expmap0(parent, curvature=self.curvature)
            child_h = expmap0(child_summary, curvature=self.curvature)
            losses.append(lorentz_distance(parent_h, child_h, curvature=self.curvature).mean())
        return torch.stack(losses).mean()


POPL = HypergraphPartialOrderPreservationLoss
