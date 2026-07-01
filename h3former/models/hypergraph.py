"""Semantic prototypes and hypergraph construction."""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


class SemanticPrototypeGenerator(nn.Module):
    """Generate K_m from multi-scale context F using the legacy SAAM weights."""

    def __init__(self, saam_module: nn.Module) -> None:
        super().__init__()
        self.saam_module = saam_module

    def forward(self, F_context: torch.Tensor) -> torch.Tensor:
        # F_context: [B, 12, C]. It is chunked into M groups along C.
        chunks = torch.chunk(F_context, self.saam_module.hyper_edge_num, dim=2)
        chunks = torch.cat(chunks, dim=0)
        projected = self.saam_module.token_k_proj(chunks).squeeze(2)
        projected = torch.chunk(projected, self.saam_module.hyper_edge_num, dim=0)
        K_m = torch.stack(projected, dim=1) + self.saam_module.prototype.unsqueeze(0)
        return K_m


class HypergraphConstructor(nn.Module):
    """Construct the token-hyperedge incidence matrix A."""

    def __init__(self, saam_module: nn.Module) -> None:
        super().__init__()
        self.saam_module = saam_module
        self.prototype_generator = SemanticPrototypeGenerator(saam_module)

    def forward(self, token_features: torch.Tensor, F_context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Q = self.saam_module.token_q_proj(token_features)
        K_m = self.prototype_generator(F_context)
        A = torch.bmm(Q, K_m.transpose(1, 2)) / math.sqrt(self.saam_module.d_k)
        A = self.saam_module.dropout(A)
        incidence_matrix = F.softmax(A, dim=1)
        return incidence_matrix, K_m
