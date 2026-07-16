"""Paper-facing H3Former model wrapper.

The class keeps the trained Swin/H3Former attribute layout unchanged so released
checkpoints can be loaded with ``strict=True``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch

from h3former.losses import HyperbolicHierarchicalContrastiveLoss
from h3former.models._impl.backbone.swin_transformer_hypergraph import (
    SwinTransformer as _TrainedSwinTransformer,
)


class H3Former(_TrainedSwinTransformer):
    """H3Former with a paper-aligned forward interface.

    The inherited attributes are deliberately named as in the trained model:
    ``patch_embed``, ``layers``, ``head`` and ``mergeclassifier.token2region``.
    """

    def __init__(
        self,
        img_size: int = 448,
        num_classes: int = 200,
        drop_path_rate: float = 0.2,
        window_size: Optional[int] = None,
        hhcl_alpha: float = 1.0,
        hhcl_curvature: float = 0.1,
        hhcl_temperature: float = 0.1,
        hhcl_omega_h: float = 0.1,
        hhcl_omega_e: float = 0.1,
        hhcl_omega_p: float = 0.1,
        hhcl_hierarchy_levels: Sequence[int] = (16, 8, 4, 2, 1),
        **kwargs: Any,
    ) -> None:
        window_size = window_size or img_size // 32
        model_kwargs = dict(
            img_size=img_size,
            patch_size=4,
            in_chans=3,
            num_classes=num_classes,
            embed_dim=128,
            depths=(2, 2, 18, 2),
            num_heads=(4, 8, 16, 32),
            window_size=window_size,
            drop_path_rate=drop_path_rate,
        )
        model_kwargs.update(kwargs)
        super().__init__(**model_kwargs)
        self.hhcl = HyperbolicHierarchicalContrastiveLoss(
            alpha=hhcl_alpha,
            curvature=hhcl_curvature,
            temperature=hhcl_temperature,
            omega_h=hhcl_omega_h,
            omega_e=hhcl_omega_e,
            omega_p=hhcl_omega_p,
            hierarchy_levels=hhcl_hierarchy_levels,
        )

    def forward(
        self,
        x: torch.Tensor,
        epoch: int = 0,
        labels: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_hypergraph: bool = False,
    ):
        """Run inference or training.

        Default behavior keeps the released call interface:
        - evaluation: returns logits
        - training with labels: returns the legacy training tuple, with the
          objective replaced by the paper-defined HHCL

        When ``return_features`` or ``return_hypergraph`` is set, a dictionary is
        returned with paper-level names: logits, features, hyperedge_features and
        incidence_matrix.
        """

        legacy_training_output = labels is not None and not (return_features or return_hypergraph)
        result = self.forward_with_paper_outputs(
            x,
            epoch=epoch,
            labels=labels,
            return_features=return_features or legacy_training_output,
            return_hypergraph=return_hypergraph or legacy_training_output,
        )
        if return_features or return_hypergraph:
            return result
        if labels is None:
            return result["logits"]
        return (
            result["logits"],
            result["loss"],
            result["multi_stage_features"],
            result["attention_maps"],
        )

    def forward_with_paper_outputs(
        self,
        x: torch.Tensor,
        epoch: int = 0,
        labels: Optional[torch.Tensor] = None,
        return_features: bool = True,
        return_hypergraph: bool = True,
    ) -> Dict[str, Any]:
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        attention_maps = []
        multi_stage_features = []
        token_features_by_stage = []
        for layer in self.layers:
            x, attn, window_tokens, stage_tokens = layer(x)
            attention_maps.append(attn[0])
            multi_stage_features.append(window_tokens)
            token_features_by_stage.append(stage_tokens)

        # SAAM in the paper is the trained mergeclassifier.token2region module.
        refined_tokens, hyperedge_features, incidence_matrix = self.mergeclassifier.token2region(
            token_features_by_stage,
            attention_maps,
        )
        pooled_features = self.avgpool(refined_tokens.transpose(1, 2))
        pooled_features = torch.flatten(pooled_features, 1)
        logits = self.head(pooled_features)

        result: Dict[str, Any] = {"logits": logits}
        if return_features:
            result.update(
                {
                    "features": pooled_features,
                    "refined_tokens": refined_tokens,
                    "multi_stage_features": token_features_by_stage,
                }
            )
        if return_hypergraph:
            result.update(
                {
                    "hyperedge_features": hyperedge_features,
                    "incidence_matrix": incidence_matrix,
                    "attention_maps": attention_maps,
                }
            )
        if labels is not None:
            losses = self._training_loss(logits, hyperedge_features, labels)
            result["loss"] = losses["loss_total"]
            result["losses"] = losses
        return result

    def _training_loss(
        self,
        logits: torch.Tensor,
        hyperedge_features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # No epoch warm-up is applied: the paper defines alpha=1.0 for the
        # complete objective throughout training.
        return self.hhcl(logits, labels, hyperedge_features)
