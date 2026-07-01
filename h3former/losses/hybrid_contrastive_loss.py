"""Hybrid Euclidean and hyperbolic contrastive losses."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F

from .lorentz import expmap0, lorentz_distance


def _positive_indices_from_labels(labels: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(labels.numel(), device=labels.device)
    for i in range(labels.numel()):
        same = (labels == labels[i]).nonzero(as_tuple=False).flatten()
        same = same[same != i]
        if same.numel() > 0:
            pos[i] = same[0]
    return pos


def _nce_from_distance(distance: torch.Tensor, temperature: float, pos_index: torch.Tensor) -> torch.Tensor:
    logits = -distance / temperature
    eye = torch.eye(distance.shape[0], dtype=torch.bool, device=distance.device)
    logits = logits.masked_fill(eye, float("-inf"))
    return F.cross_entropy(logits, pos_index)


class HybridContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, curvature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.curvature = curvature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        pos_index = _positive_indices_from_labels(labels)
        euclidean_distance = torch.cdist(F.normalize(features, dim=-1), F.normalize(features, dim=-1), p=2)
        z_lorentz = expmap0(features, curvature=self.curvature)
        pair_x = z_lorentz.unsqueeze(1).expand(-1, z_lorentz.shape[0], -1)
        pair_y = z_lorentz.unsqueeze(0).expand(z_lorentz.shape[0], -1, -1)
        hyperbolic_distance = lorentz_distance(pair_x, pair_y, curvature=self.curvature)
        loss_econ = _nce_from_distance(euclidean_distance, self.temperature, pos_index)
        loss_hcon = _nce_from_distance(hyperbolic_distance, self.temperature, pos_index)
        return {"loss_econ": loss_econ, "loss_hcon": loss_hcon}
