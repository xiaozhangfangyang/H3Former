"""Hybrid Euclidean and hyperbolic contrastive losses."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from .lorentz import expmap0, lorentz_distance


def supervised_contrastive_loss_from_distance(
    distance: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Implement Eqs. (15) and (16), averaging over every positive in ``P(i)``."""

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if distance.ndim != 2 or distance.shape[0] != distance.shape[1]:
        raise ValueError(f"distance must be a square matrix, got shape={tuple(distance.shape)}")

    labels = labels.reshape(-1)
    if labels.numel() != distance.shape[0]:
        raise ValueError("labels and distance matrix must have the same batch dimension")

    batch_size = distance.shape[0]
    if batch_size < 2:
        return distance.sum() * 0.0

    logits = -distance / temperature
    eye = torch.eye(batch_size, dtype=torch.bool, device=distance.device)
    logits = logits.masked_fill(eye, float("-inf"))
    positive_mask = labels[:, None].eq(labels[None, :]) & ~eye
    positive_count = positive_mask.sum(dim=1)
    valid_anchor = positive_count > 0
    if not valid_anchor.any():
        return distance.sum() * 0.0

    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_log_probability = log_probability.masked_fill(~positive_mask, 0.0).sum(dim=1)
    mean_positive_log_probability = positive_log_probability / positive_count.clamp_min(1)
    return -mean_positive_log_probability[valid_anchor].mean()


class HybridContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, curvature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.curvature = curvature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Eq. (14) uses the unnormalised Euclidean norm.
        metric_features = features.float() if features.dtype in (torch.float16, torch.bfloat16) else features
        euclidean_distance = torch.cdist(metric_features, metric_features, p=2)
        z_lorentz = expmap0(metric_features, curvature=self.curvature)
        hyperbolic_distance = lorentz_distance(
            z_lorentz.unsqueeze(1),
            z_lorentz.unsqueeze(0),
            curvature=self.curvature,
        )
        loss_econ = supervised_contrastive_loss_from_distance(
            euclidean_distance,
            labels,
            self.temperature,
        )
        loss_hcon = supervised_contrastive_loss_from_distance(
            hyperbolic_distance,
            labels,
            self.temperature,
        )
        return {"loss_econ": loss_econ, "loss_hcon": loss_hcon}
