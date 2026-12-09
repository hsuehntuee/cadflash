# 0016. JEPA-style latent predictor

Status: accepted (no change to the SPEC's position)
Date: 2026-12-09

## Context
SPEC 3.5 proposed an action-conditioned latent predictor and judged it not worth building
before M3. M0 measurements make the case weaker: one real executor call costs 0.24 to 0.72 ms,
so the exact answer is cheaper than any network forward pass on this hardware.

## Decision
Unchanged: no work before M3, and in M3 only as an ablation that is published whatever the
result. It becomes interesting only if the executor becomes expensive (true 3D fillets or shells
through OCCT) or if hundreds of candidates must be ranked per step.

## Consequences
- Nothing to build now. The README does not mention world models.
