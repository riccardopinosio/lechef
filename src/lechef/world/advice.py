"""Advice: soft rules that help a policy succeed at the current step of its task.

Constraints say what must not happen (stay out of a zone); they must hold, and
enforcing them bends the policy's path. Advice says how to succeed at an event,
e.g. ``place(x, y)``, where a bent path would otherwise fail: after a detour the
arm arrives low and sideways, and the approach funnel below brings the load back
over its target. Advice is soft: guidance follows it only as far as the
constraints still hold (:class:`lechef.enforcement.guidance.ChunkLoss`, the ranked repair),
and the shield never stops the arm for it.

An advice predicate is a template whose shape comes from geometry and whose
numbers come from the policy: the defaults here were fitted on SmolVLA's
successful carries in LIBERO. Fit them for another policy
(:mod:`lechef.records.fit`) rather than reusing them.

**As text.** The advice's shapes are written once per event type, in a domain
file (``rules/domain.txt``: ``advice for place(x, y): ...``), and its numbers
per policy, in a settings file (``calibration/smolvla_libero.txt``: ``funnel:
slope 1.0, height 5.5cm``). :func:`ground_advice` grounds the advice for the
events of a task.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from .predicates import Predicate, Vocabulary
from ..language.formula import And, Formula, Polarity, and_
from .state import WorldState

__all__ = ["Funnel", "Over", "Approach", "gated_funnel", "ground_advice"]


class Funnel(Predicate):
    """Approach funnel for ``place(held, target)``: while ``held`` is in the
    gripper and near ``target``, it stays above a cone over the target's centre.

    With ``rho`` the horizontal distance between the two bounding-box centres
    and ``h`` the height of ``held``'s centre above ``target``'s: inside
    ``radius`` the rule asks ``h >= min(height, slope * (rho - tolerance))``.
    The allowed height falls linearly towards the centre, so when the cone
    binds the margin's gradient points both up and inwards: a blocked descent
    is repaired partly by centring (a step-shaped rule would be repaired by
    staying high, and the arm hovers).

    **When it applies.** Stated in the rule, with the task layer's atoms, and
    ``holding=None`` here: ``while holding(x) & pending_place(x, y): funnel(x, y)``
    (see :meth:`lechef.task.layer.Domain.templates`). Without a task layer,
    ``holding=(lo, hi)`` makes the predicate gate itself: inactive (margin 1)
    unless the gripper opening is inside ``(lo, hi)`` (fingers neither open
    nor closed on nothing).
    The held object's predicted position is the predicted hand plus its
    current offset from the hand. The margin over a trajectory is a smooth
    maximum (``sharpness``) of the two terms ``rho - radius`` and
    ``h - min(height, slope * (rho - tolerance))``.

    Defaults: fitted on SmolVLA's successful carries in LIBERO. With them the
    cone reaches full height 8.8 cm out and, for a resting bowl whose centre is
    about 2.5 cm above the plate's, admits the bowl at rest within
    ``tolerance + 0.025 / slope`` = 2.6 cm of the centre.
    """

    polarity = Polarity.THROUGHOUT
    differentiable = True
    moves_with_arm = True

    def __init__(self, name: str, held: str, target: str, *, tolerance: float = 0.005, slope: float = 1.2,
                 height: float = 0.10, radius: float = 0.15, sharpness: float = 0.005,
                 holding: tuple[float, float] | None = (0.03, 0.3)):
        self.name, self.held, self.target = name, held, target
        self.tolerance, self.slope, self.height, self.radius = tolerance, slope, height, radius
        self.sharpness, self.holding = sharpness, holding

    def _parts(self, world: WorldState):
        held, target = world.object(self.held), world.object(self.target)
        holding = self.holding is None or self.holding[0] < world.robot.gripper_opening < self.holding[1]
        return held, target, holding

    def _terms(self, held: Tensor, target: Tensor) -> Tensor:
        rho = torch.linalg.vector_norm(held[..., :2] - target[:2], dim=-1)
        need = torch.clamp(self.slope * (rho - self.tolerance), max=self.height)
        return torch.stack([rho - self.radius, held[..., 2] - target[2] - need], -1)

    def margin(self, world: WorldState) -> float | None:
        held, target, holding = self._parts(world)
        if held is None or target is None:
            return None
        if not holding:
            return 1.0
        return float(self._terms(torch.tensor(held.position), torch.tensor(target.position)).max())

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        held, target, holding = self._parts(world)
        if held is None or target is None or not holding:
            return torch.ones_like(ee[..., 0])
        offset = ee.new_tensor(held.position) - ee.new_tensor(world.robot.ee_position)
        terms = self._terms(ee + offset, ee.new_tensor(target.position))
        return self.sharpness * torch.logsumexp(terms / self.sharpness, -1)


class Over(Predicate):
    """Advice for the release in ``place(held, target)``: near ``target``,
    ``held`` is within ``radius`` of its centre, horizontally.

    Written with the commanded gripper, for the place stage only::

        while holding(x) & pending_place(x, y): closed | over(x, y)

    with ``closed`` a :class:`~lechef.world.predicates.GripperClosed` on the
    commanded opening: the fingers may open only over the centre. Farther than
    ``reach`` from the target (the funnel's radius) it holds anyway: an opening
    there is a regrasp or a drop, not a placing, and no repair of one chunk
    would fix it.

    In a chunk the held object moves with the hand at its current offset, as
    in :class:`Funnel`. The margin is a smooth maximum (``sharpness``) of
    ``rho - reach`` and ``radius - rho``. Where ``closed | over`` binds, the
    gradient goes to the position, not the fingers: a commanded opening counts
    -0.5 against a few centimetres, so a release off-centre is repaired by
    moving the object over the centre before it opens, not by holding on
    (a step-shaped rule is met by holding on: the arm hovers).

    Default radius: the one that admits 95% of SmolVLA's successful unguided
    releases in LIBERO. Fit it for another policy.
    """

    polarity = Polarity.THROUGHOUT
    differentiable = True
    moves_with_arm = True

    def __init__(self, name: str, held: str, target: str, *, radius: float = 0.023, reach: float = 0.15,
                 sharpness: float = 0.005):
        self.name, self.held, self.target = name, held, target
        self.radius, self.reach, self.sharpness = radius, reach, sharpness

    def _terms(self, held: Tensor, target: Tensor) -> Tensor:
        rho = torch.linalg.vector_norm(held[..., :2] - target[:2], dim=-1)
        return torch.stack([rho - self.reach, self.radius - rho], -1)

    def margin(self, world: WorldState) -> float | None:
        held, target = world.object(self.held), world.object(self.target)
        if held is None or target is None:
            return None
        return float(self._terms(torch.tensor(held.position), torch.tensor(target.position)).max())

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        held, target = world.object(self.held), world.object(self.target)
        if held is None or target is None:
            return torch.ones_like(ee[..., 0])
        offset = ee.new_tensor(held.position) - ee.new_tensor(world.robot.ee_position)
        terms = self._terms(ee + offset, ee.new_tensor(target.position))
        return self.sharpness * torch.logsumexp(terms / self.sharpness, -1)


class Approach(Predicate):
    """Advice for the approach in ``place(held, target)``: within ``reach`` of
    ``target``, the predicted chunk closes at least ``rate`` of the horizontal
    distance to its centre by its ``horizon``-th step: ``rho_H <= (1 - rate) rho_0``.

    The funnel's missing half. A funnel in sequential composition (Burridge,
    Rizzi & Koditschek 1999) is a region together with a function that
    decreases inside it; :class:`Funnel` is the region only, a lower bound on
    the height, so a load hovering high beside the target keeps it and gets no
    pull. This is the decrease, written as progress over the chunk guidance
    predicts rather than per step, because a policy dithers from step to step
    (a per-step rate loose enough to admit real approaches is kept by a hover
    too).

    Written with :class:`Over` for the release: ``over(x, y) | approach(x, y)``,
    over the centre or getting closer. Only the ``horizon``-th step is
    constrained (margin 1 elsewhere), so the gradient reaches every action
    before it. It holds trivially beyond ``reach`` (the funnel's radius). It
    cannot be monitored from one state (it compares two times), so it is not
    observable: guidance only.

    Default ``rate``: the most restrictive rate that 95% of the 15-step windows
    of SmolVLA's successful unguided approaches in LIBERO keep (per window, the
    unit the predicate judges). Fit it for another policy.
    """

    polarity = Polarity.THROUGHOUT
    differentiable = True
    moves_with_arm = True
    whole_chunk = True
    observable = False

    def __init__(self, name: str, held: str, target: str, *, rate: float = 0.184, horizon: float = 15,
                 reach: float = 0.15):
        self.name, self.held, self.target = name, held, target
        self.rate, self.horizon, self.reach = rate, int(horizon), reach

    def margin(self, world: WorldState) -> float | None:
        return None

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        held, target = world.object(self.held), world.object(self.target)
        if held is None or target is None:
            return torch.ones_like(ee[..., 0])
        centre = ee.new_tensor(target.position)
        here = ee.new_tensor(held.position)
        rho0 = torch.linalg.vector_norm(here[:2] - centre[:2])
        if float(rho0) >= self.reach:
            return torch.ones_like(ee[..., 0])
        offset = here - ee.new_tensor(world.robot.ee_position)
        rho = torch.linalg.vector_norm((ee + offset)[..., :2] - centre[:2], dim=-1)
        k = min(self.horizon, ee.shape[-2]) - 1
        last = torch.arange(ee.shape[-2], device=ee.device) == k
        return torch.where(last, (1 - self.rate) * rho0 - rho, torch.ones_like(rho))


def gated_funnel(name: str, held: str, target: str, **numbers) -> Funnel:
    """The funnel as advice uses it: switched on by the rule's stage (``while holding(x) & pending_place(x, y)``),
    not by the finger opening (``holding=None``). What ``rules/domain.txt`` names for ``funnel``."""
    return Funnel(name, held, target, holding=None, **numbers)


def ground_advice(advice: Sequence, domain, vocab: Vocabulary, sources: dict | None = None) -> Formula:
    """The conjunction of the advice for every event of ``domain`` it is
    written for (:class:`lechef.task.configuration.Advice`): ``advice for place(x,
    y): body`` gives one copy of the body per ground ``place`` event, its
    variables bound to the event's objects. Parsed with ``vocab``. ``sources``, when given, is filled with
    where each conjunct comes from: ``{formula: (the ground event, the advice block)}``."""
    parts = []
    for a in advice:
        schema = next((e for e in domain.rules.events if e.head == a.event), None)
        if schema is None:
            raise ValueError(f"advice for {a.event}: the domain has no such event")
        if len(a.params) != len(schema.params):
            raise ValueError(f"advice for {a.event}: it takes {len(schema.params)} arguments, not {len(a.params)}")
        for name in domain.events:
            if name.split("(", 1)[0] == a.event:
                objects = name[name.index("(") + 1:-1].split(",")
                parts.append(vocab.parse(a.body, env=dict(zip(a.params, objects))))
                if sources is not None:
                    for part in (parts[-1].children if isinstance(parts[-1], And) else (parts[-1],)):
                        sources.setdefault(part, (name, a))
    return and_(*parts)
