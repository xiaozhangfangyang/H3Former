# Module Mapping Report

This report maps paper-level H3Former terminology to the released code and checkpoint key space.

## Paper-level Modules

| Paper Module | Code File | Class / Function Name | Main Function | Related Checkpoint Keys | Status |
|---|---|---|---|---|---|
| H3Former | h3former/models/h3former.py | H3Former | full model | patch_embed.*<br>layers.*<br>head.*<br>mergeclassifier.* | OK |
| SAAM | h3former/models/saam.py | SemanticAwareAggregationModule | token-to-region aggregation | mergeclassifier.token2region.* | OK |
| CGM | h3former/models/cgm.py | ContextGenerationModule | multi-scale context extraction | mergeclassifier.token2region.proj_avg.*<br>mergeclassifier.token2region.proj_max.*<br>mergeclassifier.token2region.proj_attn.* | OK |
| Semantic Prototype Generation | h3former/models/hypergraph.py | SemanticPrototypeGenerator | hyperedge prototypes K_m | mergeclassifier.token2region.prototype<br>mergeclassifier.token2region.token_k_proj.* | OK |
| Hypergraph Construction | h3former/models/hypergraph.py | HypergraphConstructor | incidence matrix A | mergeclassifier.token2region.prototype<br>mergeclassifier.token2region.token_q_proj.*<br>mergeclassifier.token2region.token_k_proj.* | OK |
| Hypergraph Message Passing | h3former/models/hypergraph_message_passing.py | HypergraphMessagePassing | V->E->V propagation | mergeclassifier.token2region.edge_proj.*<br>mergeclassifier.token2region.node_proj.*<br>mergeclassifier.token2region.gate | OK |
| HHCL | h3former/losses/hhcl.py | HyperbolicHierarchicalContrastiveLoss | supervised hierarchy-aware contrastive loss | runtime loss only | Paper-aligned active training path |
| Lorentz Model | h3former/losses/lorentz.py | functions | curvature-scaled hyperbolic distance | runtime loss only | Paper-aligned active training path |
| Hierarchical Tree Embedding | h3former/losses/hierarchical_tree_embedding.py | HierarchicalTreeEmbedding | group-wise max pooling | runtime loss only | OK |
| Hybrid Contrastive Loss | h3former/losses/hybrid_contrastive_loss.py | HybridContrastiveLoss | Euclidean and hyperbolic contrastive losses | runtime loss only | OK |
| POPL | h3former/losses/popl.py | HypergraphPartialOrderPreservationLoss | direct parent-child Lorentz distance penalty | runtime loss only | Eq. (18), no unreported margin |

## Compatibility Note

The active model keeps the trained parameter names required for strict checkpoint loading. HHCL contains no checkpoint parameters, so replacing the legacy runtime loss does not alter inference checkpoint keys.
