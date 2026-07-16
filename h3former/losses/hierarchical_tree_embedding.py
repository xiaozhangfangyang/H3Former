"""Hierarchical Tree Embedding."""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn


class HierarchicalTreeEmbedding(nn.Module):
    def __init__(self, hierarchy_levels=(16, 8, 4, 2, 1), mode: str = "max") -> None:
        super().__init__()
        self.hierarchy_levels = tuple(hierarchy_levels)
        self.mode = mode
        if not self.hierarchy_levels:
            raise ValueError("hierarchy_levels must not be empty")
        for child_count, parent_count in zip(self.hierarchy_levels[:-1], self.hierarchy_levels[1:]):
            if child_count != 2 * parent_count:
                raise ValueError(
                    "paper-aligned adjacent pooling requires hierarchy levels to halve, "
                    f"got {child_count} -> {parent_count}"
                )

    def adjacent_group_pool(self, features: torch.Tensor, group_size: int = 2) -> torch.Tensor:
        batch, num_regions, dim = features.shape
        if num_regions % group_size != 0:
            raise ValueError(f"num_regions={num_regions} must be divisible by group_size={group_size}")
        grouped = features.view(batch, num_regions // group_size, group_size, dim)
        if self.mode == "max":
            return grouped.max(dim=2).values
        if self.mode == "mean":
            return grouped.mean(dim=2)
        raise ValueError(f"Unsupported pooling mode: {self.mode}")

    def forward(self, hyperedge_features: torch.Tensor) -> Dict[str, List[torch.Tensor] | torch.Tensor]:
        if hyperedge_features.ndim != 3:
            raise ValueError("hyperedge_features must have shape [batch, regions, feature_dim]")
        if hyperedge_features.shape[1] != self.hierarchy_levels[0]:
            raise ValueError(
                f"expected {self.hierarchy_levels[0]} initial regions, "
                f"got {hyperedge_features.shape[1]}"
            )

        level_features = [hyperedge_features]
        current = hyperedge_features
        for expected_regions in self.hierarchy_levels[1:]:
            current = self.adjacent_group_pool(current, group_size=2)
            if current.shape[1] != expected_regions:
                raise RuntimeError(
                    f"hierarchy construction produced {current.shape[1]} regions; "
                    f"expected {expected_regions}"
                )
            level_features.append(current)
        pooled = [level.mean(dim=1) for level in level_features]
        fused_tree_feature = torch.stack(pooled, dim=0).mean(dim=0)
        return {"level_features": level_features, "fused_tree_feature": fused_tree_feature}
