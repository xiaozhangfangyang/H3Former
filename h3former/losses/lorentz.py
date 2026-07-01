"""Hyperbolic geometry utilities for the Lorentz model."""

from __future__ import annotations

import torch


def lorentz_inner_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    spatial = (x[..., 1:] * y[..., 1:]).sum(dim=-1)
    time = x[..., 0] * y[..., 0]
    return -time + spatial


def expmap0(z: torch.Tensor, curvature: float = 0.1, eps: float = 1e-8) -> torch.Tensor:
    c = torch.as_tensor(curvature, dtype=z.dtype, device=z.device).clamp_min(eps)
    sqrt_c = torch.sqrt(c)
    norm = z.norm(dim=-1, keepdim=True).clamp_min(eps)
    time = torch.cosh(sqrt_c * norm) / sqrt_c
    space = torch.sinh(sqrt_c * norm) * z / (sqrt_c * norm)
    return torch.cat([time, space], dim=-1)


def lorentz_distance(x: torch.Tensor, y: torch.Tensor, curvature: float = 0.1, eps: float = 1e-6) -> torch.Tensor:
    c = torch.as_tensor(curvature, dtype=x.dtype, device=x.device).clamp_min(eps)
    ip = lorentz_inner_product(x, y)
    z = (-c * ip).clamp_min(1.0 + eps)
    return torch.acosh(z) / torch.sqrt(c)
