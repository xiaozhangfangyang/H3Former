"""Context Generation Module (CGM).

The active trained model implements CGM inside
``mergeclassifier.token2region``. This adapter exposes the paper name and
documents the exact context branches used by the legacy block:
avg pooling, max pooling and attention-weighted pooling for each Swin stage.
"""

from __future__ import annotations

from typing import List

import torch
from torch import nn


class ContextGenerationModule(nn.Module):
    """Adapter around the projection branches owned by the legacy SAAM module."""

    def __init__(self, saam_module: nn.Module) -> None:
        super().__init__()
        self.saam_module = saam_module

    def forward(self, x_stages: List[torch.Tensor], attn_weights_stages: List[torch.Tensor]) -> torch.Tensor:
        contexts = []
        for i, (tokens, attn) in enumerate(zip(x_stages, attn_weights_stages)):
            token_len = tokens.shape[1]
            avg_context = self.saam_module.proj_avg[i](tokens.mean(dim=1))
            max_context = self.saam_module.proj_max[i](tokens.max(dim=1)[0])
            if attn.dim() == 5:
                token_importance = self.saam_module.process_window_attention(attn, token_len)
            else:
                token_importance = attn.mean(dim=1).mean(dim=2, keepdim=True)
            attn_context = self.saam_module.proj_attn[i]((tokens * token_importance).sum(dim=1))
            contexts.extend([avg_context, max_context, attn_context])
        return torch.stack(contexts, dim=1)


CGM = ContextGenerationModule
