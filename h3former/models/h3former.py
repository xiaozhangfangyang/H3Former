"""Paper-facing H3Former model wrapper.

The class keeps the trained Swin/H3Former attribute layout unchanged so released
checkpoints can be loaded with ``strict=True``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from h3former.models._impl.hyperbolic_con_loss import (
    hierarchical_aggregate,
    tree_structure_contrastive_loss,
)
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

    def forward(
        self,
        x: torch.Tensor,
        epoch: int = 0,
        labels: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_hypergraph: bool = False,
    ):
        """Run inference or training.

        Default behavior matches the trained implementation:
        - evaluation: returns logits
        - training with labels: returns the training tuple

        When ``return_features`` or ``return_hypergraph`` is set, a dictionary is
        returned with paper-level names: logits, features, hyperedge_features and
        incidence_matrix.
        """

        if not (return_features or return_hypergraph):
            return super().forward(x, epoch, labels)

        return self.forward_with_paper_outputs(
            x,
            epoch=epoch,
            labels=labels,
            return_features=return_features,
            return_hypergraph=return_hypergraph,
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
            result["loss"] = self._training_loss(logits, hyperedge_features, labels, epoch)
        return result

    def _training_loss(
        self,
        logits: torch.Tensor,
        hyperedge_features: torch.Tensor,
        labels: torch.Tensor,
        epoch: int,
    ) -> torch.Tensor:
        # Preserve the trained HHCL calculation exactly, including the skipped
        # H3 level in H_list.
        h0 = hyperedge_features
        h1 = hierarchical_aggregate(h0, group_size=2, mode="max")
        h2 = hierarchical_aggregate(h1, group_size=2, mode="max")
        h3 = hierarchical_aggregate(h2, group_size=2, mode="max")
        h4 = hierarchical_aggregate(h3, group_size=2, mode="max")

        h0 = self.avgpool(h0.permute(0, 2, 1)).squeeze(-1)
        h1 = self.avgpool(h1.permute(0, 2, 1)).squeeze(-1)
        h2 = self.avgpool(h2.permute(0, 2, 1)).squeeze(-1)
        h4 = self.avgpool(h4.permute(0, 2, 1)).squeeze(-1)

        loss_hhcl = tree_structure_contrastive_loss([h0, h1, h2, h4], c=0.1, tau=0.1, lam=1.0)
        loss_ce = self.ce(logits, labels)
        return loss_ce + 0.1 * loss_hhcl if epoch > 5 else loss_ce
