"""Hypergraph message passing."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class HypergraphMessagePassing(nn.Module):
    """V->E->V propagation using the legacy SAAM projection modules."""

    def __init__(self, saam_module: nn.Module) -> None:
        super().__init__()
        self.saam_module = saam_module

    def forward(self, token_features: torch.Tensor, incidence_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hyperedge_features = torch.bmm(incidence_matrix.transpose(1, 2), token_features)
        hyperedge_features = self.saam_module.edge_proj(hyperedge_features)
        token_update = torch.bmm(incidence_matrix, hyperedge_features)
        token_update = self.saam_module.node_proj(token_update)
        refined_tokens = token_features + token_update * self.saam_module.gate.unsqueeze(1).unsqueeze(0)
        return refined_tokens, hyperedge_features


HypergraphConvolution = HypergraphMessagePassing
