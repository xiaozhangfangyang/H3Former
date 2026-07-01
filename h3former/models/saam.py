"""Semantic-Aware Aggregation Module (SAAM).

The trained implementation contains CGM, semantic prototype generation,
hypergraph construction, message passing and residual gated fusion under the
released checkpoint keys.
"""

from h3former.models._impl.token2region import SoftHGNN2_with_SwinAttention as _TrainedSAAM


class SemanticAwareAggregationModule(_TrainedSAAM):
    """Paper-named alias for the checkpoint-compatible SAAM block."""


SAAM = SemanticAwareAggregationModule
