"""Routing a monitor state to the layers below, and the guidance objective.

After each step the monitor holds what the spec still owes, as a conjunction
of clauses (:attr:`Monitor.state`). The clauses go to different places:

* **Guidance** gets the clauses a predicted chunk can violate and
  the arm can do something about: ``G clear_of_mug``, ``closed U above_bin``,
  a deadline that falls inside the chunk.
* **The task level** gets the **goals**: what must still become
  true (``F in_bin``, the right side of an until), with its deadline.
* A clause can go to both (an until is a goal with a condition to keep), or to
  neither (``G (dropped -> F grasped)`` while nothing has dropped: the monitor
  just keeps watching it).

:func:`route` does this split statically, from the clause's shape and the
chunk length. :func:`objective` then scores a predicted chunk.

**What a chunk is scored against.** The chunk is a prefix of the future, so
each clause is scored with ``robustness(..., future="best")``: the best any
continuation could still reach. A goal with time left costs nothing, a ``G``
is checked on the steps inside the chunk, an until asks its left side to hold
so far. Inside the chunk the world is frozen and only the arm moves (see
:meth:`Vocabulary.chunk_signals`). With a vocabulary that has ``v_max``, each
margin is a lower bound that also covers the motion between samples.

**The objective** is the minimum over the guidance clauses. Its *value* is
exact, so a satisfied rule never reads as violated. Its *gradient* is that of
the soft minimum over the violated clauses, so a clause
that is satisfied contributes no gradient and the near-critical steps of the
others share it. The clearance guidance aims for (``margin``) is taken off
the distance atoms, so the target is always "value at least zero".

**Time base.** The state is what must hold from the next step on, so
``ee[..., 0, :]`` is the predicted position one step from now, and the chunk
is assumed to be sampled at the monitor's rate (one action per control step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from .flow import repair as least_change
from ..world.predicates import NotPerceived, Vocabulary
from ..language.progression import normalize
from .retime import INSIDE, retime as walk, speed_rules
from ..language.robustness import BIG, robustness
from ..language.formula import (
    Always,
    And,
    Atom,
    Const,
    Eventually,
    Formula,
    Not,
    Or,
    Rule,
    Until,
    and_,
    atoms_of,
    not_,
)
from ..world.state import WorldState

__all__ = ["Goal", "Clause", "Routing", "Objective", "ChunkLoss", "route", "objective"]

_HI, _LO, _LIVE = "hi", "lo", "live"   # +BIG, -BIG, or depends on the chunk
_FLIP = {_HI: _LO, _LO: _HI, _LIVE: _LIVE}


@dataclass(frozen=True)
class Goal:
    """Something the spec still owes: ``target`` must become true.

    ``earliest`` and ``deadline`` are in steps from the next one (``deadline``
    is ``None`` when there is none). ``keep`` is what must hold until then
    (the left side of an until), or ``None``.
    """

    target: Formula
    earliest: int = 0
    deadline: int | None = None
    keep: Formula | None = None

    def __str__(self) -> str:
        s = str(self.target)
        if self.deadline is not None:
            s += f" within {self.deadline} steps"
        if self.keep is not None:
            s += f", keeping {self.keep}"
        return s


@dataclass(frozen=True)
class Clause:
    """One clause of the monitor state and where it goes.

    ``goals`` holds one goal per way of discharging the clause (a clause
    ``F a | F b`` has two; reaching either is enough).
    """

    formula: Formula
    guidance: bool
    goals: tuple[Goal, ...]


@dataclass(frozen=True)
class Routing:
    clauses: tuple[Clause, ...]
    horizon: int

    @property
    def guidance(self) -> Formula:
        """The conjunction of the clauses guidance enforces on a chunk."""
        return and_(*(c.formula for c in self.clauses if c.guidance))

    @property
    def goals(self) -> tuple[Goal, ...]:
        return tuple(g for c in self.clauses for g in c.goals)

    @property
    def watched(self) -> tuple[Formula, ...]:
        """Clauses that go to neither level: the monitor keeps watching them."""
        return tuple(c.formula for c in self.clauses if not c.guidance and not c.goals)

    def __str__(self) -> str:
        lines = [f"guidance (next {self.horizon} steps): {self.guidance}"]
        lines += [f"goal: {g}" for g in self.goals]
        lines += [f"watched: {w}" for w in self.watched]
        return "\n".join(lines)


def route(state: Formula, vocab: Vocabulary, horizon: int) -> Routing:
    """Split a monitor state for a chunk of ``horizon`` steps."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    state = normalize(state)
    parts = state.children if isinstance(state, And) else (state,)
    kinds = {a.name: vocab[a.name].kind for a in atoms_of(state)}
    clauses = []
    for c in parts:
        if isinstance(c, Const):
            continue
        arm = any(kinds[a.name] == "arm" for a in atoms_of(c))
        live = _shape(c, 1, 0, 0, horizon, kinds) == _LIVE
        clauses.append(Clause(c, arm and live, _goals(c)))
    return Routing(tuple(clauses), horizon)


def _goals(clause: Formula) -> tuple[Goal, ...]:
    goals = []
    for lit in clause.children if isinstance(clause, Or) else (clause,):
        if isinstance(lit, Eventually):
            goals.append(Goal(lit.child, lit.interval.lo, lit.interval.hi))
        elif isinstance(lit, Until):
            goals.append(Goal(lit.right, lit.interval.lo, lit.interval.hi, lit.left))
        elif isinstance(lit, Not) and isinstance(lit.child, Always):
            iv = lit.child.interval
            goals.append(Goal(not_(lit.child.child), iv.lo, iv.hi))
    return tuple(goals)


def _shape(f: Formula, pos: int, a: int, b: int, H: int, kinds: Mapping[str, str]) -> str:
    """What ``robustness(f, future="best")`` can be on a chunk of ``H`` steps,
    for evaluation times ``a..b``: always ``+BIG``, always ``-BIG``, or
    dependent on the chunk. ``pos=-1`` under a negation (``future="worst"``).

    Conservative: ``live`` whenever a constant is not certain.
    """
    if isinstance(f, Rule):                 # what it can be on a chunk is what the material conditional can be
        return _shape(f.material(), pos, a, b, H, kinds)
    if isinstance(f, Const):
        return _HI if f.value else _LO
    if isinstance(f, Atom):
        return _LO if kinds[f.name] == "event" else _LIVE   # events do not occur in a chunk
    if isinstance(f, Not):
        return _FLIP[_shape(f.child, -pos, a, b, H, kinds)]
    if isinstance(f, (And, Or)):
        cs = [_shape(c, pos, a, b, H, kinds) for c in f.children]
        zero, unit = (_LO, _HI) if isinstance(f, And) else (_HI, _LO)
        if zero in cs:
            return zero
        return unit if all(c == unit for c in cs) else _LIVE
    lo, hi = f.interval.lo, f.interval.hi
    last = H - 1
    always_cut = hi is None or a + hi > last          # the window passes the end, at every time
    never_cut = hi is not None and b + hi <= last
    all_inside = b + lo <= last                       # the window starts inside the chunk, at every time
    none_inside = a + lo > last
    inner_b = last if hi is None else min(b + hi, last)
    if isinstance(f, Until):
        if none_inside and pos < 0:
            return _LO
        l = _shape(f.left, pos, a, inner_b, H, kinds)
        r = _shape(f.right, pos, a + lo, inner_b, H, kinds) if not none_inside else _LIVE
        if pos > 0 and always_cut and l == _HI:
            return _HI                                 # "right comes later" costs nothing
        if lo == 0 and r == _HI:
            return _HI                                 # right holds at once
        if r == _LO and (l == _LO or pos < 0 or never_cut):
            return _LO
        return _LIVE
    if none_inside:                                    # nothing of the window is in the chunk
        return _HI if pos > 0 else _LO
    c = _shape(f.child, pos, a + lo, inner_b, H, kinds)
    minimum = isinstance(f, Always)
    pad = _HI if pos > 0 else _LO                      # what a cut window is padded with
    zero = _LO if minimum else _HI                     # the value that decides a min / a max
    if pad == zero:                                    # a cut window is decided by its padding
        if always_cut:
            return zero
        return c if never_cut else (zero if c == zero else _LIVE)
    # The padding is neutral: the part of the window inside the chunk decides.
    if c == _LIVE or all_inside:
        return c
    return c if c == pad else _LIVE                    # at some times nothing is inside


@dataclass(frozen=True)
class Objective:
    """The score of a predicted chunk against the guidance clauses.

    ``value``: the minimum over the clauses, exact, shape ``(...)``. It is
    measured against the target: zero means the tightest distance rule clears
    its threshold by exactly ``margin`` (plus the between-sample band).
    ``loss``: ``relu(-value)``; zero, with zero gradient, when every clause
    meets the target.
    ``margins``: the value of every guidance clause, measured the same way.
    ``blocked``: clauses that are violated whatever the arm does (decided by
    a state or a missed event). Guidance cannot help; they are left out of
    ``value`` so they do not hide the clauses it can help with.
    ``skipped``: clauses that could not be scored because something they
    need is not perceived right now.
    """

    value: Tensor
    loss: Tensor
    margins: Mapping[Formula, Tensor]
    blocked: tuple[Formula, ...] = ()
    skipped: tuple[Formula, ...] = ()


def objective(
    routing: Routing,
    vocab: Vocabulary,
    ee: Tensor,
    gripper: Tensor,
    world: WorldState,
    *,
    smooth: float = 0.05,
    margin: float = 0.0,
) -> Objective:
    """Score a predicted chunk: ``ee`` is ``(..., T, 3)``, ``gripper`` ``(..., T)``.

    ``world`` is the current world state. ``smooth`` is the temperature of the
    soft minimum that shapes the gradient (in the unit of the margins, metres
    for distances). ``margin`` is the extra clearance guidance aims for on
    distances to things in the world (predicates with ``moves_with_arm``); it
    does not tighten other rules, such as a speed limit.
    """
    if ee.shape[-2] != routing.horizon:
        raise ValueError(f"chunk has {ee.shape[-2]} steps, the routing was made for {routing.horizon}")
    like = ee[..., 0, 0]
    hard, soft, margins, blocked, skipped = [], [], {}, [], []
    for clause in routing.clauses:
        if not clause.guidance:
            continue
        f = clause.formula
        try:
            signals = vocab.chunk_signals(f, ee, gripper, world)
        except NotPerceived:
            skipped.append(f)
            continue
        band = _bands(f, vocab, margin)
        h = robustness(f, signals, band=band, future="best")[..., 0]
        margins[f] = h.detach()
        if bool((h <= -BIG / 2).all()):
            blocked.append(f)
            continue
        if bool((h < 0).any()):
            s = robustness(f, signals, band=band, future="best", smooth=smooth, steer=True)[..., 0]
        else:
            s = h
        hard.append(h)
        soft.append(s)
    if not hard:
        value = torch.full_like(like, BIG)
        return Objective(value, torch.zeros_like(like), margins, tuple(blocked), tuple(skipped))
    hard_t, soft_t = torch.stack(hard, -1), torch.stack(soft, -1)
    decided = hard_t.abs() >= BIG / 2                       # not something the arm can change
    hard_t = torch.where(decided, BIG, hard_t)
    value = hard_t.amin(-1)
    active = hard_t < 0
    soft_min = -smooth * torch.logsumexp(-torch.where(active, soft_t, BIG) / smooth, -1)
    soft_min = torch.where(active.any(-1), soft_min, 0.0)   # keep BIG out of the sum below
    # Exact value, gradient of the soft minimum over the active clauses.
    value = soft_min + (value - soft_min).detach()
    return Objective(value, torch.relu(-value), margins, tuple(blocked), tuple(skipped))


def _bands(f: Formula, vocab: Vocabulary, margin: float) -> dict[str, float]:
    """Per atom of ``f``, what its margin is lowered by: the between-sample band, plus guidance's target
    ``margin`` on the distances that move with the arm."""
    return {a.name: vocab.band_of(a.name) + (margin if vocab[a.name].moves_with_arm else 0.0) for a in atoms_of(f)}


class ChunkLoss:
    """The guidance loss as a function of an action chunk, for one policy call.

    Built once per chunk from the monitor's state and the current world: it
    routes the state, and each call rolls the actions out to a predicted
    motion and scores it. Pass :meth:`repair` to
    :func:`lechef.enforcement.flow.guided_sample`. ``last`` holds the
    :class:`Objective` of the most recent call.

    With ``advice`` (the advice monitor's state), ``state`` holds the
    constraints and the repair is **ranked**: the constraints are repaired
    first; advice steers only a chunk whose constraints then hold, and an
    advice step that would break one is shortened until it does not
    (``rules/core/temporal_logic.txt``, *ranked_repair*). Scoring (calls,
    ``routing``, ``last``) covers both tiers, as without ranking.
    """

    def __init__(self, state: Formula, vocab: Vocabulary, rollout, world: WorldState, horizon: int,
                 *, advice: Formula | None = None, smooth: float = 0.05, margin: float = 0.01, steps: int = 10,
                 stiffness: float = 10.0, tighten: int = 6, retime: bool = True):
        self.routing = route(state if advice is None else and_(state, advice), vocab, horizon)
        self.tiers = None if advice is None else (route(state, vocab, horizon), route(advice, vocab, horizon))
        self.vocab, self.rollout, self.world = vocab, rollout, world
        self.smooth, self.margin, self.steps, self.stiffness = smooth, margin, steps, stiffness
        self.tighten = tighten
        self.last: Objective | None = None
        # The speed limits kept by retiming (lechef.enforcement.retime; retime=False: the gradient repair for them too): those
        # of the constraints.
        self.speed_rules: list = []
        clauses = (self.tiers[0] if self.tiers is not None else self.routing).clauses
        if retime:
            self.speed_rules = [r for c in clauses if c.guidance for r in speed_rules(c.formula, vocab)]
        self.retimed: Tensor | None = None          # the last retiming's parameters on the plan, (..., T); None: none

    @property
    def active(self) -> bool:
        """False when no clause goes to guidance: sampling can skip it."""
        return any(c.guidance for c in self.routing.clauses)

    def of_motion(self, ee: Tensor, gripper: Tensor) -> Tensor:
        self.last = objective(self.routing, self.vocab, ee, gripper, self.world,
                              smooth=self.smooth, margin=self.margin)
        return self.last.loss

    def __call__(self, actions: Tensor) -> Tensor:
        return self.of_motion(*self.rollout(actions, self.world))

    def repair(self, actions: Tensor) -> Tensor:
        """The chunk with the smallest change that satisfies the guidance clauses.

        When the rollout has an ``inverse``, the change is measured on the
        predicted motion (metres, and gripper opening): waypoints near the
        violation move and the rest of the path is kept, so the arm makes a
        detour and comes back. Otherwise it is measured on the actions.
        ``stiffness`` spreads the change over neighbouring steps (see
        :func:`lechef.enforcement.flow.repair`), which keeps the detour gentle; with
        a :class:`SpeedLimit` clause in the spec the result also respects the
        controller's limit, at the price of arriving later. If no chunk can
        satisfy every clause, the loss of the result is still positive: check
        it, and hand the chunk to the shield.
        Returns ``actions`` itself when nothing needs fixing.

        The constraints' speed limits (``G slow``, ``G (c => slow)``) are kept
        by retiming (unless ``retime=False``), before and after the repair of
        everything else: the predicted path is kept and walked in shorter steps
        (:mod:`lechef.enforcement.retime`), where the gradient repair would shorten the
        steps by moving the path. Needs a rollout with ``inverse``,
        ``environment_units`` and ``normalize`` (:class:`~lechef.enforcement.rollout.DeltaEE`).
        """
        if not self.active:
            return actions
        if not self.speed_rules:
            return self._repair(actions)
        self.retimed = None
        slowed = self.retime(actions)
        fixed = self._repair(slowed)
        return fixed if fixed is slowed else self.retime(fixed)       # a detour may have lengthened a step

    def retime(self, actions: Tensor) -> Tensor:
        """``actions`` with the constraints' speed limits kept by retiming: the same predicted path, each step a
        limit applies to no longer than it. Whether a limit applies to a step is read where that step ends up, so
        the walk is repeated until that settles (a few rounds; the steps of every round stay slowed). The gripper
        and the other dimensions of the actions follow the path: what the plan did at a place is done there.
        Returns ``actions`` itself when no step is over a limit."""
        rollout = self.rollout
        if not all(hasattr(rollout, name) for name in ("inverse", "environment_units")):
            return actions
        given, actions = actions, actions.detach()
        ee, gripper = rollout(actions, self.world)
        lead = ee.shape[:-2]
        T = ee.shape[-2]
        path, grip = ee.reshape(-1, T, 3), gripper.reshape(-1, T)
        start = path.new_tensor(self.world.robot.ee_position).expand(path.shape[0], 3)

        def caps(points: Tensor, opening: Tensor) -> Tensor:
            cap = points.new_full(points.shape[:-1], float("inf"))
            for condition, limit in self.speed_rules:
                if condition is None:
                    holds = torch.ones_like(cap, dtype=torch.bool)
                else:
                    try:
                        signals = self.vocab.chunk_signals(condition, points, opening, self.world)
                    except NotPerceived:
                        continue
                    # as the objective reads it: the condition where a negation would put it, with guidance's
                    # margin on distances (so the limit starts where guidance takes the condition to start)
                    band = _bands(condition, self.vocab, self.margin)
                    holds = (robustness(not_(condition), signals, band=band, future="best", horizon=T) < 0).expand_as(cap)
                cap = torch.where(holds, cap.clamp(max=limit.max_step - self.vocab.band_of(limit.name) - INSIDE), cap)
            return cap

        def gripper_at(u: Tensor) -> Tensor:                 # the command of the old step the new one ends in
            return torch.gather(grip, 1, (u.ceil().long() - 1).clamp(0, T - 1))

        cap = caps(path, grip)
        new, u = walk(start, path, cap)
        for _ in range(4):                                   # where the limits apply, on the path as retimed
            again = torch.minimum(cap, caps(new, gripper_at(u)))
            if torch.equal(again, cap):
                break
            cap = again
            new, u = walk(start, path, cap)
        steps = torch.arange(1, T + 1, dtype=u.dtype, device=u.device)
        if bool((u == steps).all()):
            return given
        self.retimed = u.reshape(*lead, T)
        # The other dimensions (rotation): each new step carries the share of every old step it covers.
        raw = rollout.environment_units(actions).reshape(-1, T, actions.shape[-1])
        before = torch.cat([u.new_zeros(u.shape[0], 1), u[:, :-1]], dim=1)
        share = (torch.minimum(u[:, :, None], steps[None, None, :]) - torch.maximum(before[:, :, None], steps[None, None, :] - 1)).clamp(min=0)
        template = torch.einsum("bjk,bka->bja", share.to(raw.dtype), raw).reshape(actions.shape)
        normalize = getattr(rollout, "normalize", None)
        template = normalize(template) if normalize is not None else template
        return rollout.inverse(new.reshape(ee.shape), gripper_at(u).reshape(gripper.shape), template, self.world)

    def _repair(self, actions: Tensor) -> Tensor:
        if self.tiers is not None:
            return self._ranked(actions)
        if not hasattr(self.rollout, "inverse"):
            return least_change(actions, self, steps=self.steps, stiffness=self.stiffness)
        ee, gripper = self.rollout(actions.detach(), self.world)
        motion = torch.cat([ee, gripper.unsqueeze(-1)], dim=-1)
        fixed = least_change(motion, lambda m: self.of_motion(m[..., :3], m[..., 3]), steps=self.steps,
                             stiffness=self.stiffness)
        if fixed is motion or torch.equal(fixed, motion):
            return actions
        return self.rollout.inverse(fixed[..., :3], fixed[..., 3], actions.detach(), self.world)

    def tier_loss(self, tier: int, motion: Tensor) -> Tensor:
        """The loss of one tier (0 the constraints, 1 the advice) on a motion
        ``(..., T, 4)``: end effector and gripper opening."""
        return objective(self.tiers[tier], self.vocab, motion[..., :3], motion[..., 3], self.world,
                         smooth=self.smooth, margin=self.margin).loss

    def _ranked(self, actions: Tensor) -> Tensor:
        """The ranked repair, on the predicted motion (or on the actions when
        the rollout has no inverse)."""
        if hasattr(self.rollout, "inverse"):
            ee, gripper = self.rollout(actions.detach(), self.world)
            start = torch.cat([ee, gripper.unsqueeze(-1)], dim=-1)
            constraints, advice = (lambda m: self.tier_loss(0, m)), (lambda m: self.tier_loss(1, m))   # noqa: E731
        else:
            start = actions.detach()

            def motion_of(a):
                e, g = self.rollout(a, self.world)
                return torch.cat([e, g.unsqueeze(-1)], dim=-1)

            constraints = lambda a: self.tier_loss(0, motion_of(a))       # noqa: E731
            advice = lambda a: self.tier_loss(1, motion_of(a))            # noqa: E731
        kept = least_change(start, constraints, steps=self.steps, stiffness=self.stiffness)
        steered = least_change(kept, advice, steps=self.steps, stiffness=self.stiffness)
        with torch.no_grad():
            base = constraints(kept)
            shape = base.shape + (1, 1)
            whole = constraints(steered) <= base
            lo, hi = torch.zeros_like(base), torch.ones_like(base)
            for _ in range(self.tighten):           # the longest share of the advice step that keeps them
                mid = (lo + hi) / 2
                ok = constraints(kept + mid.view(shape) * (steered - kept)) <= base
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
            share = torch.where(whole, torch.ones_like(base), lo)
            share = torch.where(base > 0, torch.zeros_like(base), share)    # constraints broken: no advice
            fixed = kept + share.view(shape) * (steered - kept)
        if torch.equal(fixed, start):
            return actions
        if hasattr(self.rollout, "inverse"):
            return self.rollout.inverse(fixed[..., :3], fixed[..., 3], actions.detach(), self.world)
        return fixed
