# Paper-Code Consistency

This repository treats the accepted TIP proof as the normative specification
for HHCL.

## Resolved implementation choices

- Geometry uses the Lorentz model, not the Poincare ball. The configured
  curvature magnitude is `K = 0.1`, so the implemented hyperboloid satisfies
  `<x, x>_L = -1 / K`; the exponential map and distance include the matching
  radius and curvature factors. At `K = 1`, they reduce to Eqs. (9)-(11).
- Eqs. (15) and (16) are supervised contrastive losses. Every other sample
  with the same class label contributes to `P(i)`, and self-pairs are excluded
  from the denominator.
- The hierarchy follows the paper's region counts `[16, 8, 4, 2, 1]` using
  adjacent group-wise max pooling. Descriptors from all listed levels are
  mean-fused.
- Eq. (18) is implemented literally as `ReLU(d_L(parent, child))` for every
  adjacent parent-child pair. No margin is introduced because none is reported
  in the paper. Since Lorentz distance is non-negative, this is mathematically
  a direct parent-child distance penalty.
- The complete training objective is
  `L_CE + alpha * (omega_h * L_hcon + omega_e * L_econ + omega_p * L_hpop)`
  with `alpha = 1.0` and all three component weights equal to `0.1`.
- HHCL is active from the first epoch. The unreported five-epoch warm-up in the
  legacy implementation has been removed.

The old Mobius-addition/atanh Poincare implementation was removed so the public
training path cannot silently select a geometry different from the paper.
