"""Hyperbolic geometry utilities for the Lorentz model.

The paper uses a fixed curvature magnitude ``K``.  Therefore the implemented
hyperboloid has sectional curvature ``-K`` and radius ``1 / sqrt(K)``:

    <x, x>_L = -1 / K.

For ``K = 1`` these expressions reduce to Eqs. (9)--(11) in the paper.
"""

from __future__ import annotations

import torch


def lorentz_inner_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    spatial = (x[..., 1:] * y[..., 1:]).sum(dim=-1)
    time = x[..., 0] * y[..., 0]
    return -time + spatial


def _curvature_like(reference: torch.Tensor, curvature: float) -> torch.Tensor:
    if curvature <= 0:
        raise ValueError(f"curvature must be positive, got {curvature}")
    return torch.as_tensor(curvature, dtype=reference.dtype, device=reference.device)


def expmap0(z: torch.Tensor, curvature: float = 0.1, eps: float = 1e-8) -> torch.Tensor:
    """Map Euclidean tangent vectors to the Lorentz hyperboloid of curvature ``-K``."""

    # Evaluate transcendental functions in at least float32 under AMP.
    working_z = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
    c = _curvature_like(working_z, curvature)
    sqrt_c = torch.sqrt(c)
    norm = working_z.norm(dim=-1, keepdim=True)
    scaled_norm = sqrt_c * norm
    time = torch.cosh(scaled_norm) / sqrt_c

    # sinh(r) / r has limit 1 at r=0.  The explicit small-r branch keeps the
    # origin on the manifold and avoids a zero division without perturbing it.
    safe_scaled_norm = scaled_norm.clamp_min(eps)
    scale = torch.sinh(scaled_norm) / safe_scaled_norm
    scale = torch.where(
        scaled_norm > eps,
        scale,
        1.0 + scaled_norm.square() / 6.0,
    )
    space = scale * working_z
    return torch.cat([time, space], dim=-1)


def lorentz_distance(x: torch.Tensor, y: torch.Tensor, curvature: float = 0.1, eps: float = 1e-6) -> torch.Tensor:
    """Return the geodesic distance on the curvature ``-K`` hyperboloid."""

    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    if y.dtype in (torch.float16, torch.bfloat16):
        y = y.float()
    c = _curvature_like(x, curvature)
    ip = lorentz_inner_product(x, y)
    argument = -c * ip

    # acosh has an infinite derivative at 1.  Clamp to a tiny positive offset
    # for evaluation, then set only numerically coincident pairs to zero.  All
    # distances above that tolerance use the exact Eq. (11) expression.
    floor = torch.as_tensor(1.0 + eps, dtype=x.dtype, device=x.device)
    distance = torch.acosh(argument.clamp_min(floor))
    distance = torch.where(argument <= floor, torch.zeros_like(distance), distance)
    return distance / torch.sqrt(c)
