"""Guided sampling for flow-matching policies.

A flow-matching policy (SmolVLA, pi0) turns noise into an action chunk in a
few denoising steps, following a learned velocity field. This module runs
that loop with a correction at each step:

1. take the policy's velocity and form its current estimate of the finished
   chunk;
2. **repair the estimate**: move it the least distance that brings the loss
   to zero;
3. continue the flow towards the repaired estimate.

The policy is not retrained and no gradient passes through it: the loss is
differentiated with respect to the estimated chunk only. When the loss is
already zero the estimate is left alone, so a chunk that breaks no rule comes
out exactly as the policy would have produced it. The chunk returned is the
last repaired estimate.

**Convention** (LeRobot's SmolVLA and pi0, to be checked against the code of
the policy you wrap): time runs from 1 (noise) to 0 (actions), with
``x_t = t * noise + (1 - t) * actions`` and ``velocity = noise - actions``.
So the estimate of the finished chunk is ``x_t - t * velocity`` and a step is
``x_t - velocity / num_steps``.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

__all__ = ["repair", "guided_sample"]

Loss = Callable[[Tensor], Tensor]
Fix = Callable[[Tensor], Tensor]


def repair(x: Tensor, loss: Loss, *, steps: int = 5, strength: float = 1.0, tighten: int = 4,
           stiffness: float = 0.0) -> Tensor:
    """Move ``x`` ``(..., T, D)`` until ``loss(x)`` ``(...)`` is zero, and no further.

    Each step is the smallest change that zeroes the linearised loss (a Polyak
    step): ``x -= strength * loss / |grad|^2 * grad``. For one linear
    constraint that is the exact minimum-norm repair in one step. A step can
    overshoot, so the last one is then shortened by ``tighten`` rounds of
    bisection to the shortest length that still gives zero loss.

    With ``stiffness > 0`` a change is measured by its size plus ``stiffness``
    times the size of its step-to-step differences, so the repair is spread
    over neighbouring steps instead of concentrated in a few: for a motion,
    a longer and gentler detour that asks for less speed.

    "Least distance" is measured in the space ``x`` lives in. Repairing
    delta actions directly shifts everything after the fix; repair the
    predicted motion instead when the rollout can be inverted (see
    :meth:`lechef.enforcement.guidance.ChunkLoss.repair`). Gives up after ``steps``;
    check the loss of the result if you need a guarantee.
    """
    x = x.detach()
    prev = x
    for _ in range(steps):
        with torch.enable_grad():
            x = x.requires_grad_()
            value = loss(x)
            if not bool((value > 0).any()):
                break
            (grad,) = torch.autograd.grad(value.sum(), x)
        direction = _smooth(grad, stiffness) if stiffness else grad
        sq = (grad * direction).sum(dim=(-2, -1)).clamp_min(1e-12)
        prev = x.detach()
        x = (prev - (strength * value.detach() / sq)[..., None, None] * direction).detach()
    x = x.detach()
    if tighten and prev is not x:
        with torch.no_grad():
            done = loss(x) <= 0                         # only shorten steps that got there
            lo, hi = torch.zeros_like(done, dtype=x.dtype), torch.ones_like(done, dtype=x.dtype)
            for _ in range(tighten):
                mid = (lo + hi) / 2
                ok = (loss(prev + mid[..., None, None] * (x - prev)) <= 0) & done
                hi = torch.where(ok, mid, hi)
                lo = torch.where(ok, lo, mid)
            x = prev + hi[..., None, None] * (x - prev)
    return x


def _smooth(grad: Tensor, stiffness: float) -> Tensor:
    """``(I + stiffness * D^T D)^-1 grad`` along the time axis, where ``D``
    takes the difference between consecutive steps (the first step against a
    fixed start). It is the steepest-descent direction when a change ``d`` is
    measured by ``|d|^2 + stiffness * |D d|^2``."""
    T = grad.shape[-2]
    D = torch.eye(T, dtype=grad.dtype, device=grad.device)
    D = D - torch.diag(torch.ones(T - 1, dtype=grad.dtype, device=grad.device), -1)
    A = torch.eye(T, dtype=grad.dtype, device=grad.device) + stiffness * D.T @ D
    return torch.linalg.solve(A, grad)


def guided_sample(
    velocity: Callable[[Tensor, float], Tensor],
    noise: Tensor,
    fix: Fix | None = None,
    *,
    num_steps: int = 10,
    start: float = 1.0,
) -> Tensor:
    """Sample a chunk, repairing the estimate at every denoising step.

    ``velocity(x_t, t)`` is the policy's velocity field (with its observation
    already bound). ``fix(actions)`` returns the repaired chunk, and must
    return its input unchanged when nothing needs fixing: pass
    :meth:`ChunkLoss.repair <lechef.enforcement.guidance.ChunkLoss.repair>`, or
    ``lambda a: repair(a, loss)`` for any loss. With ``fix=None`` this is the
    policy's own sampler. Guidance is applied only at times ``t <= start``:
    early estimates are blurry, and ``start < 1`` leaves them alone.
    """
    x = noise
    for i in range(num_steps):
        t = 1.0 - i / num_steps
        v = velocity(x, t)
        if fix is not None and t <= start:
            v = (x - fix(x - t * v)) / t        # the velocity that leads to the repaired estimate
        x = x - v / num_steps
    return x
