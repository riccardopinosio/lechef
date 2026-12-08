"""The shield: a check after sampling, and what to execute when it fails.

Guidance repairs the policy's chunk while it is sampled, but the repair gives
up after a few steps, and a chunk can come out still breaking a rule. The
shield checks the **action that will be executed** before it is: if it keeps
the constraints, it goes; if not, the hook draws the chunk again from fresh
noise (a few times), and if none passes, the arm **holds**: no motion, the
gripper as it is (:meth:`lechef.enforcement.rollout.DeltaEE.hold`).

**The check** (:meth:`Shield.passes`). The predicted step, from the hand now to
the hand after the action, is cut into ``pieces`` equal pieces, and the
constraints' value ``m_i`` is taken at each of the ``pieces + 1`` points, as
guidance measures it (:func:`lechef.enforcement.guidance.objective`) but without its
target margin. The action passes when every ``m_i >= 0`` and every pair of
neighbours has ``m_i + m_(i+1) >= L / pieces``, ``L`` the length of the step.
For a rule whose margins are distances that move with the hand (``clear_of``,
``carried_clear_of``: they change by at most the distance the hand moves), that
bounds the value along each piece of the straight path by
``(m_i + m_(i+1) - L / pieces) / 2 >= 0``. So from a state that keeps the rule
no executed action breaks it, by induction, and holding keeps it trivially for
a fixed zone: **no violation of the predicted motion, by construction**. It is
as good as the rollout (its one-step error), and it holds for rules of that
kind; others are checked at the points only. With one piece the bound would
reject a safe 1.5 cm step that keeps 0.7 cm everywhere; with four it does not.

**What the guarantee rests on.** The check assumes the arm goes where the action
says and stops dead on a hold. A real arm carries part of each move into the
next, so a hand can coast a little past a step that passed, and a held hand can
drift. The rollout does not model that: the guarantee is on the predicted
motion, up to the rollout's one-step error.

**Already broken** (the rule switches on with the value below zero): an action
passes only if the end of its step is better than now. The hold that follows a
refusal can drift deeper if the arm is already moving inward.

The shield checks only what it is given: give it the constraints, not the
advice (a broken piece of advice is not a reason to stop the arm).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .guidance import objective, route
from ..world.predicates import Vocabulary
from ..language.formula import Formula
from ..world.state import WorldState

__all__ = ["Shield"]


class Shield:
    """The check for one control step: ``state`` is what the constraints still
    owe (a monitor's state), ``world`` the current world state, ``pieces`` the
    number of pieces the predicted step is cut into (the module's docstring)."""

    def __init__(self, state: Formula, vocab: Vocabulary, rollout, world: WorldState, *, pieces: int = 4):
        self.routing = route(state, vocab, 1)
        self.vocab, self.rollout, self.world = vocab, rollout, world
        self.pieces = pieces
        self.last: dict = {}

    def value(self, ee: Tensor, gripper: Tensor) -> Tensor:
        """The constraints' value at one step, ``ee`` ``(..., 1, 3)``, without guidance's target margin.
        (:meth:`passes` computes the same along the step, and keeps each rule's lowest value in
        ``last["clauses"]``, for a trace to say which rule an action was refused for.)"""
        return objective(self.routing, self.vocab, ee, gripper, self.world, margin=0.0).value

    def passes(self, actions: Tensor) -> bool:
        """Whether the first action of ``actions`` ``(..., T, A)`` keeps the constraints."""
        with torch.no_grad():
            ee1, g1 = self.rollout(actions[..., :1, :], self.world)
            ee1, g1 = ee1.reshape(-1, 1, 3)[:1], g1.reshape(-1, 1)[:1]          # the executed action
            ee0 = ee1.new_tensor(self.world.robot.ee_position).view(1, 1, 3)
            g0 = g1.new_full(g1.shape, float(self.world.robot.gripper_opening))
            s = torch.linspace(0.0, 1.0, self.pieces + 1, dtype=ee1.dtype).view(-1, 1, 1)
            points = objective(self.routing, self.vocab, ee0 + s * (ee1 - ee0), g0 + s[..., 0] * (g1 - g0),
                               self.world, margin=0.0)
            m = points.value                                                         # (pieces + 1,)
            clauses = {f: float(v.min()) for f, v in points.margins.items()}         # each rule's lowest value
            moved = float(torch.linalg.vector_norm(ee1 - ee0))
        self.last = {"now": float(m[0]), "next": float(m[-1]), "moved": moved, "lowest": float(m.min()),
                     "clauses": clauses}
        now = float(m[0])
        if now < 0:                                 # already broken: only an action that improves it
            return float(m[-1]) > now
        return bool((m >= 0).all()) and bool((m[:-1] + m[1:] >= moved / self.pieces).all())

    def slowed(self, actions: Tensor, factor: float) -> Tensor:
        """``actions`` with every step's translation scaled by ``factor`` (environment units; rotation and
        gripper as they are): the policy's own step, shorter, for when the shield refuses it at full length."""
        raw = self.rollout.environment_units(actions).clone()
        raw[..., :3] = raw[..., :3] * factor
        normalize = getattr(self.rollout, "normalize", None)
        return normalize(raw) if normalize is not None else raw

    def hold(self, actions: Tensor) -> Tensor:
        """Actions shaped like ``actions`` that keep the arm where it is."""
        return self.rollout.hold(actions, self.world)
