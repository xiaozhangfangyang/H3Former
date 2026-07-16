import torch

from h3former.losses.hhcl import HyperbolicHierarchicalContrastiveLoss
from h3former.losses.hierarchical_tree_embedding import HierarchicalTreeEmbedding
from h3former.losses.hybrid_contrastive_loss import (
    HybridContrastiveLoss,
    supervised_contrastive_loss_from_distance,
)
from h3former.losses.lorentz import expmap0, lorentz_distance, lorentz_inner_product
from h3former.losses.popl import HypergraphPartialOrderPreservationLoss


def test_curvature_scaled_lorentz_geometry() -> None:
    curvature = 0.1
    z = torch.randn(6, 5, dtype=torch.float64) * 0.2
    points = expmap0(z, curvature=curvature)

    manifold_norm = lorentz_inner_product(points, points)
    expected = torch.full_like(manifold_norm, -1.0 / curvature)
    assert torch.allclose(manifold_norm, expected, rtol=1e-10, atol=1e-10)

    self_distance = lorentz_distance(points, points, curvature=curvature)
    assert torch.allclose(self_distance, torch.zeros_like(self_distance), rtol=0, atol=1e-12)

    forward = lorentz_distance(points[0], points[1], curvature=curvature)
    reverse = lorentz_distance(points[1], points[0], curvature=curvature)
    assert torch.allclose(forward, reverse)
    assert forward > 0


def test_supervised_contrastive_uses_every_positive() -> None:
    distance = torch.tensor(
        [
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 3.0],
            [2.0, 3.0, 0.0],
        ],
        dtype=torch.float64,
    )
    labels = torch.tensor([4, 4, 4])
    temperature = 0.5

    actual = supervised_contrastive_loss_from_distance(distance, labels, temperature)
    per_anchor = []
    for anchor in range(3):
        positives = [index for index in range(3) if index != anchor]
        logits = -distance[anchor, positives] / temperature
        log_probabilities = logits - torch.logsumexp(logits, dim=0)
        per_anchor.append(-log_probabilities.mean())
    expected = torch.stack(per_anchor).mean()

    assert torch.allclose(actual, expected)


def test_supervised_contrastive_skips_anchors_without_positives() -> None:
    features = torch.randn(3, 4, requires_grad=True)
    labels = torch.tensor([0, 1, 2])
    losses = HybridContrastiveLoss()(features, labels)
    total = losses["loss_econ"] + losses["loss_hcon"]

    assert torch.allclose(total, torch.zeros_like(total))
    total.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_hierarchy_follows_paper_region_ratios() -> None:
    initial = torch.randn(2, 16, 7)
    tree = HierarchicalTreeEmbedding()(initial)

    assert [level.shape[1] for level in tree["level_features"]] == [16, 8, 4, 2, 1]
    expected_fused = torch.stack(
        [level.mean(dim=1) for level in tree["level_features"]],
        dim=0,
    ).mean(dim=0)
    assert torch.allclose(tree["fused_tree_feature"], expected_fused)


def test_popl_penalizes_actual_parent_child_pairs() -> None:
    child = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    parent = child.view(1, 1, 2, 2).max(dim=2).values
    curvature = 0.1

    loss = HypergraphPartialOrderPreservationLoss(curvature=curvature)([child, parent])
    parent_for_children = parent.repeat_interleave(2, dim=1)
    expected = lorentz_distance(
        expmap0(parent_for_children, curvature=curvature),
        expmap0(child, curvature=curvature),
        curvature=curvature,
    ).relu().mean()

    assert torch.allclose(loss, expected)
    assert loss > 0


def test_complete_hhcl_objective_and_gradients() -> None:
    torch.manual_seed(7)
    logits = torch.randn(4, 3, requires_grad=True)
    hyperedge_features = (torch.randn(4, 16, 6) * 0.1).requires_grad_()
    labels = torch.tensor([0, 0, 1, 1])
    loss_module = HyperbolicHierarchicalContrastiveLoss(
        alpha=1.0,
        curvature=0.1,
        temperature=0.1,
        omega_h=0.1,
        omega_e=0.1,
        omega_p=0.1,
    )

    losses = loss_module(logits, labels, hyperedge_features)
    expected_hhcl = 0.1 * (
        losses["loss_hcon"] + losses["loss_econ"] + losses["loss_hpop"]
    )
    assert torch.allclose(losses["loss_hhcl"], expected_hhcl)
    assert torch.allclose(losses["loss_total"], losses["loss_ce"] + expected_hhcl)
    assert all(torch.isfinite(value) for value in losses.values())

    losses["loss_total"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert hyperedge_features.grad is not None and torch.isfinite(hyperedge_features.grad).all()
