"""Retiming: a speed limit kept by going along the same path in shorter steps.

The gradient repair (:func:`lechef.enforcement.flow.repair`) meets a rule by moving the
waypoints of the predicted motion. For a distance that is the right move: the
path bends away. For a speed limit it is the wrong one: shortening every step
by pulling waypoints together also changes where the path goes (a plan "across,
then down" comes out as a short diagonal, and the hand comes down short of what
it was reaching for). A speed limit says nothing about where to go, only how
fast.

So a speed limit has a repair of its own, in closed form: **the planned path is
kept and walked more slowly**. The new waypoints lie on the old path; a step
the limit applies to is as long as the limit allows, in the direction the plan
had there; whatever else the plan does at a place (the fingers closing, the
wrist turning) still happens at that place, later. The part of the plan that no
longer fits in the chunk is dropped: it will be planned again.

:func:`retime` is the walk; :func:`speed_rules` finds the rules it applies to
(``G slow``, ``G (c => slow)``, and conjunctions of them); :meth:`ChunkLoss.repair
<lechef.enforcement.guidance.ChunkLoss.repair>` uses both unless told not to (``retime=False``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..world.predicates import SpeedLimit, Vocabulary
from ..language.formula import Always, And, Atom, Formula, Rule, temporal

__all__ = ["retime", "along", "speed_rules", "INSIDE"]

INSIDE = 1e-6
"""Metres a retimed step stays under its limit, so that the limit reads as kept and not as met exactly."""


def along(start: Tensor, path: Tensor, u: Tensor) -> Tensor:
    """The point at parameter ``u`` ``(B, N)`` of the polyline from ``start`` ``(B, 3)`` through ``path``
    ``(B, T, 3)``: ``u = 0`` is ``start``, ``u = k`` the ``k``-th waypoint, straight in between."""
    points = torch.cat([start[:, None, :], path], dim=1)                        # (B, T + 1, 3)
    T = path.shape[1]
    u = u.clamp(0, T)
    k = u.floor().clamp(max=T - 1).long()
    frac = (u - k).unsqueeze(-1)
    index = k.unsqueeze(-1).expand(-1, -1, 3)
    return torch.gather(points, 1, index) * (1 - frac) + torch.gather(points, 1, index + 1) * frac


def retime(start: Tensor, path: Tensor, cap: Tensor, *, rounds: int = 20) -> tuple[Tensor, Tensor]:
    """Walk ``path`` ``(B, T, 3)`` from ``start`` ``(B, 3)`` with step ``j`` at most ``cap[..., j]`` metres long
    (``inf``: no limit, the plan's own step). Returns the new waypoints ``(B, T, 3)`` and, for each, its
    parameter on the old path (``(B, T)``; ``k`` is the old ``k``-th waypoint, so ``u[j] == j + 1`` where
    nothing was slowed).

    Each step goes one old step further along the path, or, if that is longer than its cap, as far along
    it as the cap allows (bisection on the parameter: the straight distance from the last new waypoint).
    The walk never runs ahead of the plan, and every new waypoint is on the old path.
    """
    B, T, _ = path.shape
    here, u = start, path.new_zeros(B)
    waypoints, params = [], []
    for j in range(T):
        full = (u + 1).clamp(max=T)
        lo, hi = u, full
        limit = cap[:, j]
        over = torch.linalg.vector_norm(along(start, path, full[:, None])[:, 0] - here, dim=-1) > limit
        if bool(over.any()):
            for _ in range(rounds):
                mid = (lo + hi) / 2
                ok = torch.linalg.vector_norm(along(start, path, mid[:, None])[:, 0] - here, dim=-1) <= limit
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        u = torch.where(over, lo, full)
        here = along(start, path, u[:, None])[:, 0]
        waypoints.append(here)
        params.append(u)
    return torch.stack(waypoints, dim=1), torch.stack(params, dim=1)


def speed_rules(clause: Formula, vocab: Vocabulary) -> list[tuple[Formula | None, SpeedLimit]]:
    """The speed limits ``clause`` asks for at every step, each with the condition it holds under (``None``:
    always): ``G slow`` gives ``(None, slow)``, ``G (c => slow & other)`` gives ``(c, slow)``, a conjunction
    gives those of its parts. Anything else gives nothing: a limit under ``F``, in a disjunction, in a bounded
    window, or under a condition that is itself about time is left to the gradient repair."""
    if isinstance(clause, And):
        return [r for c in clause.children for r in speed_rules(c, vocab)]
    if not isinstance(clause, Always) or clause.interval.lo != 0 or clause.interval.hi is not None:
        return []

    def limits(f: Formula) -> list[SpeedLimit]:
        if isinstance(f, Atom):
            return [vocab[f.name]] if isinstance(vocab[f.name], SpeedLimit) else []
        if isinstance(f, And):
            return [p for c in f.children for p in limits(c)]
        return []

    inner = clause.child
    if isinstance(inner, Rule):
        return [(inner.condition, p) for p in limits(inner.body)] if not temporal(inner.condition) else []
    return [(None, p) for p in limits(inner)]
