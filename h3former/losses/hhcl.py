"""Hyperbolic Hierarchical Contrastive Loss (HHCL)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .hierarchical_tree_embedding import HierarchicalTreeEmbedding
from .hybrid_contrastive_loss import HybridContrastiveLoss
from .popl import HypergraphPartialOrderPreservationLoss


class HyperbolicHierarchicalContrastiveLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 1.0,
        curvature: float = 0.1,
        temperature: float = 0.1,
        omega_h: float = 0.1,
        omega_e: float = 0.1,
        omega_p: float = 0.1,
        hierarchy_levels: Sequence[int] = (16, 8, 4, 2, 1),
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.omega_h = omega_h
        self.omega_e = omega_e
        self.omega_p = omega_p
        self.tree_embedding = HierarchicalTreeEmbedding(hierarchy_levels=hierarchy_levels, mode="max")
        self.hybrid_contrastive = HybridContrastiveLoss(temperature=temperature, curvature=curvature)
        self.popl = HypergraphPartialOrderPreservationLoss(curvature=curvature)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        hyperedge_features: torch.Tensor,
        ce_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        loss_ce = ce_loss if ce_loss is not None else F.cross_entropy(logits, labels)
        tree = self.tree_embedding(hyperedge_features)
        contrastive = self.hybrid_contrastive(tree["fused_tree_feature"], labels)
        loss_hpop = self.popl(tree["level_features"])
        loss_hcon = contrastive["loss_hcon"]
        loss_econ = contrastive["loss_econ"]
        loss_hhcl = self.omega_h * loss_hcon + self.omega_e * loss_econ + self.omega_p * loss_hpop
        loss_total = loss_ce + self.alpha * loss_hhcl
        return {
            "loss_total": loss_total,
            "loss_ce": loss_ce,
            "loss_hhcl": loss_hhcl,
            "loss_hcon": loss_hcon,
            "loss_econ": loss_econ,
            "loss_hpop": loss_hpop,
        }


HHCL = HyperbolicHierarchicalContrastiveLoss
