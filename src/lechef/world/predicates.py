"""Predicates: how atoms get their values from the world state.

A predicate computes a signed **margin**: positive when the atom holds, with
the magnitude saying by how much. It is evaluated in two ways:

* ``margin(world)`` on one world state, for monitoring (``None`` = unknown);
* ``margin_tensor(ee, gripper, world)`` on a predicted end-effector trajectory,
  for robustness and guidance. Only differentiable predicates support it.

A :class:`Vocabulary` collects the predicates of a task and turns world states
into observations for the monitor and into signals for :func:`robustness`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Iterable, Iterator, Mapping

import torch
from torch import Tensor

from ..language.parser import parse
from ..language.robustness import BIG
from ..language.formula import Formula, Polarity, atom, atoms_of, ground_name
from .state import ObjectState, WorldState

__all__ = [
    "Predicate",
    "ClearOf",
    "CarriedClearOf",
    "cylinder_sdf",
    "Above",
    "GripperClosed",
    "SpeedLimit",
    "Flag",
    "Vocabulary",
    "NotPerceived",
    "default_margin",
]


class NotPerceived(ValueError):
    """An atom has no value right now: its object or flag is not perceived."""


def default_margin(v_max: float, dt: float) -> float:
    """How far the arm can move between two samples: ``v_max * dt``.

    Inflating a distance threshold by this much makes a check that passes at
    every sample also hold between samples.
    """
    return v_max * dt


class Predicate(ABC):
    name: str
    polarity: Polarity
    differentiable: bool
    moves_with_arm: bool = False
    """True when the margin is a distance that changes as the arm moves, so
    that between two samples it can change by at most ``v_max * dt``."""
    observable: bool = True
    """False when :meth:`margin` can never give a value, so a monitor cannot
    judge the atom (see :func:`lechef.enforcement.linter.reach`)."""
    whole_chunk: bool = False
    """True when the margin on a predicted path judges the chunk as a whole (progress by its last step) and
    says nothing about one step of it: such an atom has no reading for a single commanded step (a trace's
    ``commanded``)."""
    unit: str | None = None
    """The unit of the margin, for reports that say by how much a rule was broken: ``"m"`` for a distance
    (a speed limit's is metres per step); ``None`` when the margin is not a physical quantity."""

    def atom(self) -> Formula:
        return atom(self.name, self.polarity, self.differentiable)

    @property
    def kind(self) -> str:
        """How the atom behaves over a predicted chunk.

        ``"arm"``: it follows the predicted motion (it has a trajectory form).
        ``"state"``: a fact about the world, which a chunk does not change.
        ``"event"``: an occurrence, which a prediction cannot foresee.
        """
        if self.differentiable:
            return "arm"
        return "state" if self.polarity is Polarity.THROUGHOUT else "event"

    def holds(self, world: WorldState, band: float = 0.0) -> bool | None:
        """Truth at this sample, or ``None`` when it cannot be vouched for.

        With ``band > 0`` the answer covers the whole interval up to the next
        sample: a margin within ``band`` of zero could change sign before
        then, so it is reported as unknown.
        """
        m = self.margin(world)
        if m is None or (band > 0 and abs(m) <= band):
            return None
        return m > 0

    @abstractmethod
    def margin(self, world: WorldState) -> float | None: ...

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        """Margins along a trajectory: ``ee`` is ``(..., T, 3)``, ``gripper`` ``(..., T)``."""
        raise NotImplementedError(f"{type(self).__name__} {self.name!r} has no trajectory form")


def _perceived(world: WorldState, name: str, min_confidence: float) -> ObjectState | None:
    obj = world.object(name)
    if obj is None or obj.confidence < min_confidence:
        return None
    return obj


class ClearOf(Predicate):
    """End-effector at least ``distance`` from the object's bounding sphere."""

    polarity = Polarity.THROUGHOUT
    unit = "m"
    differentiable = True
    moves_with_arm = True

    def __init__(self, name: str, obj: str, distance: float, min_confidence: float = 0.5):
        self.name, self.obj, self.distance, self.min_confidence = name, obj, distance, min_confidence

    def margin(self, world: WorldState) -> float | None:
        o = _perceived(world, self.obj, self.min_confidence)
        if o is None:
            return None
        return math.dist(world.robot.ee_position, o.position) - o.radius - self.distance

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        o = _perceived(world, self.obj, self.min_confidence)
        if o is None:
            raise NotPerceived(f"object {self.obj!r} not perceived")
        p = ee.new_tensor(o.position)
        return torch.linalg.vector_norm(ee - p, dim=-1) - o.radius - self.distance


class WithinReach(Predicate):
    """End-effector within ``radius`` of an upright axis through ``base`` (the robot's base), measured horizontally:
    a workspace limit, the mirror of :class:`ClearOf`. Its margin is a distance that moves with the hand (it changes
    by at most the distance the hand moves), so the shield's bound holds for it as for ``clear_of``.

    Why it exists: a detour around a keep-out zone can take the hand farther out than the policy alone ever
    goes, where the stretched arm cannot hold its load. A stand-in for the arm's real limit, which is in its
    joints."""

    polarity = Polarity.THROUGHOUT
    unit = "m"
    differentiable = True
    moves_with_arm = True

    def __init__(self, name: str, base: tuple[float, float], radius: float):
        self.name, self.base, self.radius = name, (float(base[0]), float(base[1])), float(radius)

    def margin(self, world: WorldState) -> float | None:
        x, y = world.robot.ee_position[:2]
        return self.radius - math.hypot(x - self.base[0], y - self.base[1])

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        return self.radius - torch.linalg.vector_norm(ee[..., :2] - ee.new_tensor(self.base), dim=-1)


def cylinder_sdf(point: Tensor, centre: Tensor, radius: float, half_height: float) -> Tensor:
    """Signed distance from ``point`` ``(..., 3)`` to an upright cylinder about
    ``centre`` ``(..., 3)``: positive outside, negative inside, 1-Lipschitz, with
    a gradient everywhere (so a repair can push a point out from inside)."""
    rel = point - centre
    rho = torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2 + 1e-12)
    q = torch.stack([rho - radius, rel[..., 2].abs() - half_height], dim=-1)
    outside = torch.linalg.vector_norm(q.clamp_min(0.0), dim=-1)
    inside = q.amax(dim=-1).clamp_max(0.0)
    return outside + inside


class CarriedClearOf(Predicate):
    """The object ``carried`` at least ``distance`` from ``obj``'s bounding sphere.

    For the load the arm carries: in a predicted chunk it moves rigidly with
    the end effector (its position plus the hand's predicted displacement), so
    the predicate follows the arm. Its shape is an upright cylinder
    (:attr:`ObjectState.cylinder`: the footprint, or the one around its box).
    It says nothing about whether ``carried`` *is* carried: use it under a
    rule that knows, ``while holding(x): carried_clear_of(x, zone, 5cm)``.
    ``inflate`` widens the shape on every side: an envelope for a load whose
    size is known only roughly (declared, or perceived with an error).
    """

    polarity = Polarity.THROUGHOUT
    unit = "m"
    differentiable = True
    moves_with_arm = True

    def __init__(self, name: str, carried: str, obj: str, distance: float, min_confidence: float = 0.5,
                 inflate: float = 0.0):
        self.name, self.carried, self.obj = name, carried, obj
        self.distance, self.min_confidence, self.inflate = distance, min_confidence, inflate

    def _cylinder(self, load: ObjectState) -> tuple[float, float]:
        radius, half_height = load.cylinder
        return radius + self.inflate, half_height + self.inflate

    def _shapes(self, world: WorldState):
        load = _perceived(world, self.carried, self.min_confidence)
        o = _perceived(world, self.obj, self.min_confidence)
        if load is None or o is None:
            missing = self.carried if load is None else self.obj
            raise NotPerceived(f"object {missing!r} not perceived")
        return load, o

    def margin(self, world: WorldState) -> float | None:
        try:
            load, o = self._shapes(world)
        except NotPerceived:
            return None
        radius, half_height = self._cylinder(load)
        d = cylinder_sdf(torch.tensor(o.position, dtype=torch.float64),
                         torch.tensor(load.position, dtype=torch.float64), radius, half_height)
        return float(d) - o.radius - self.distance

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        load, o = self._shapes(world)
        radius, half_height = self._cylinder(load)
        moved = ee.new_tensor(load.position) + (ee - ee.new_tensor(world.robot.ee_position))
        return cylinder_sdf(ee.new_tensor(o.position), moved, radius, half_height) - o.radius - self.distance


class Above(Predicate):
    """``subject`` (the end-effector ``"ee"`` or an object) above ``target``:
    within ``xy_tolerance`` horizontally and at least ``min_height`` higher."""

    polarity = Polarity.THROUGHOUT
    unit = "m"
    moves_with_arm = True

    def __init__(self, name: str, subject: str, target: str, xy_tolerance: float,
                 min_height: float = 0.0, min_confidence: float = 0.5):
        self.name, self.subject, self.target = name, subject, target
        self.xy_tolerance, self.min_height, self.min_confidence = xy_tolerance, min_height, min_confidence
        self.differentiable = subject == "ee"

    def _subject(self, world: WorldState):
        if self.subject == "ee":
            return world.robot.ee_position
        o = _perceived(world, self.subject, self.min_confidence)
        return None if o is None else o.position

    def margin(self, world: WorldState) -> float | None:
        s = self._subject(world)
        t = _perceived(world, self.target, self.min_confidence)
        if s is None or t is None:
            return None
        xy = math.dist(s[:2], t.position[:2])
        return min(self.xy_tolerance - xy, (s[2] - t.position[2]) - self.min_height)

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        if self.subject != "ee":
            return super().margin_tensor(ee, gripper, world)
        t = _perceived(world, self.target, self.min_confidence)
        if t is None:
            raise NotPerceived(f"object {self.target!r} not perceived")
        p = ee.new_tensor(t.position)
        xy = torch.linalg.vector_norm(ee[..., :2] - p[:2], dim=-1)
        return torch.minimum(self.xy_tolerance - xy, (ee[..., 2] - p[2]) - self.min_height)


class GripperClosed(Predicate):
    """Gripper opening below ``threshold``."""

    polarity = Polarity.THROUGHOUT
    differentiable = True

    def __init__(self, name: str, threshold: float = 0.1):
        self.name, self.threshold = name, threshold

    def margin(self, world: WorldState) -> float | None:
        return self.threshold - world.robot.gripper_opening

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        return self.threshold - gripper


class SpeedLimit(Predicate):
    """End-effector moves at most ``max_step`` metres per step.

    The margin is ``max_step`` minus the distance covered in the step, in
    metres, so it compares directly with distance margins. On a predicted
    chunk the first step is measured from the current position. For a delta
    action controller that clips actions at 1, ``max_step`` is the rollout's
    ``scale``: a chunk that respects the rule asks for nothing the controller
    would clip. For monitoring, the world state must carry the end-effector
    velocity (``RobotState.ee_velocity``, with ``dt`` to convert it);
    without it the atom is unknown.
    """

    polarity = Polarity.THROUGHOUT
    unit = "m"
    differentiable = True

    def __init__(self, name: str, max_step: float, dt: float | None = None):
        self.name, self.max_step, self.dt = name, max_step, dt

    @property
    def observable(self) -> bool:
        return self.dt is not None             # the world state must also carry ee_velocity

    def margin(self, world: WorldState) -> float | None:
        v = world.robot.ee_velocity
        if v is None or self.dt is None:
            return None
        return self.max_step - math.hypot(*v) * self.dt

    def margin_tensor(self, ee: Tensor, gripper: Tensor, world: WorldState) -> Tensor:
        start = ee.new_tensor(world.robot.ee_position).expand_as(ee[..., :1, :])
        moved = ee - torch.cat([start, ee[..., :-1, :]], dim=-2)
        return self.max_step - torch.sqrt(moved.pow(2).sum(-1) + 1e-12)   # safe gradient at rest


class Flag(Predicate):
    """A Boolean fact from ``world.flags`` (an event such as ``grasped``).

    Events are ``SOMETIME`` by default: they can happen between two samples.
    """

    differentiable = False

    def __init__(self, name: str, polarity: Polarity | str = Polarity.SOMETIME):
        self.name, self.polarity = name, Polarity(polarity)

    @classmethod
    def template(cls, polarity: Polarity | str = Polarity.SOMETIME):
        """A template for flags about objects: ``holding(cube)`` reads the
        flag ``"holding(cube)"`` from the world state."""
        return lambda name, *objects: cls(name, polarity)

    def margin(self, world: WorldState) -> float | None:
        v = world.flags.get(self.name)
        return None if v is None else (1.0 if v else -1.0)


class Vocabulary(Mapping[str, Predicate]):
    """The predicates a spec may use, by name.

    ``predicates`` are ready-made atoms (``ClearOf("clear_of_mug", "mug",
    0.10)``, used in a spec as ``clear_of_mug``).

    ``templates`` are predicates with arguments. A template is called as
    ``template(name, *args, **kwargs)`` and returns a predicate; the predicate
    classes themselves have that signature, so ``{"clear_of": ClearOf}`` lets
    a spec say ``clear_of(mug, 10cm)``, and ``functools.partial`` supplies
    defaults. Each distinct application becomes one atom the first time a spec
    uses it.

    ``objects`` declares the scene: a mapping from object name to its tags
    (or just a list of names). With it, an argument that is not a declared
    object (or ``ee``, the end-effector) is an error, and specs can quantify:
    ``forall x in fragile: ...`` ranges over the objects tagged ``fragile``,
    ``objects`` over all of them. ``tags`` lists tags that are valid even
    when no object in this scene carries them.

    ``dt`` is the sampling period in seconds and ``v_max`` the fastest the
    end-effector moves. With both, distances within ``v_max * dt`` of their
    threshold are treated as unknown between samples (``observe``) and
    ``bands`` gives the margins for robustness bounds. ``dt`` alone lets specs
    state time bounds in seconds.
    """

    def __init__(self, predicates: Iterable[Predicate] = (), *,
                 templates: Mapping[str, Callable[..., Predicate]] | None = None,
                 objects: Mapping[str, Iterable[str]] | Iterable[str] | None = None,
                 tags: Iterable[str] = (),
                 v_max: float | None = None, dt: float | None = None):
        if v_max is not None and dt is None:
            raise ValueError("v_max needs dt")
        self.dt = dt
        self.band = default_margin(v_max, dt) if v_max is not None else 0.0
        self._preds: dict[str, Predicate] = {}
        for p in predicates:
            if p.name in self._preds:
                raise ValueError(f"duplicate predicate {p.name!r}")
            self._preds[p.name] = p
        self.templates = dict(templates or {})
        if objects is None:
            self.objects = None
        elif isinstance(objects, Mapping):
            self.objects = {name: frozenset(t) for name, t in objects.items()}
        else:
            self.objects = {name: frozenset() for name in objects}
        self.tags = frozenset(tags) | {t for ts in (self.objects or {}).values() for t in ts}

    def domain(self, name: str) -> tuple[str, ...]:
        """The objects in the set ``name``: a tag, or ``objects`` for all."""
        if self.objects is None:
            raise KeyError("quantifiers need a vocabulary with objects")
        if name == "objects":
            return tuple(self.objects)
        if name not in self.tags:
            raise KeyError(f"unknown set of objects {name!r}")
        return tuple(o for o, tags in self.objects.items() if name in tags)

    def ground(self, template: str, args: tuple = (), kwargs: Mapping | None = None) -> Predicate:
        """The predicate for ``template`` applied to arguments, made on first use."""
        kwargs = dict(kwargs or {})
        name = ground_name(template, args, kwargs)
        if name in self._preds:
            return self._preds[name]
        factory = self.templates.get(template)
        if factory is None:
            what = "predicate" if args or kwargs else "atom"
            raise KeyError(f"unknown {what} {template!r}")
        if self.objects is not None:
            for a in (*args, *kwargs.values()):
                if isinstance(a, str) and a != "ee" and a not in self.objects:
                    raise ValueError(f"unknown object {a!r}")
        try:
            pred = factory(name, *args, **kwargs)
        except TypeError as e:
            raise ValueError(f"wrong arguments for {template!r}: {e}") from None
        self._preds[name] = pred
        return pred

    def __getitem__(self, name: str) -> Predicate:
        return self._preds[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._preds)

    def __len__(self) -> int:
        return len(self._preds)

    def parse(self, text: str, dt: float | None = None, env: Mapping[str, str] | None = None) -> Formula:
        """Parse a spec over this vocabulary. ``dt`` overrides the vocabulary's
        sampling period, e.g. to compile the same text for the chunk's rate;
        ``env`` binds free variables to objects (see :func:`lechef.language.parser.parse`)."""
        return parse(text, self, self.dt if dt is None else dt, env)

    def band_of(self, name: str) -> float:
        return self.band if self._preds[name].moves_with_arm else 0.0

    def bands(self, spec: Formula) -> dict[str, float]:
        """Between-sample margins per atom, for ``robustness(..., band=)``."""
        return {a.name: self.band_of(a.name) for a in atoms_of(spec)}

    def observe(self, world: WorldState, names: Iterable[str] | None = None) -> dict[str, bool | None]:
        """Atom values for a monitor (``None`` where unknown)."""
        names = self._preds if names is None else names
        return {n: self._preds[n].holds(world, self.band_of(n)) for n in names}

    def margins(self, world: WorldState, names: Iterable[str] | None = None) -> dict[str, float | None]:
        names = self._preds if names is None else names
        return {n: self._preds[n].margin(world) for n in names}

    def signals(self, spec: Formula, ee: Tensor, gripper: Tensor, world: WorldState) -> dict[str, Tensor]:
        """Trajectory signals for every atom of ``spec``, for :func:`robustness`.

        ``world`` supplies the object positions, held fixed over the predicted
        horizon (a chunk is one to two seconds).
        """
        return {a.name: self._preds[a.name].margin_tensor(ee, gripper, world) for a in atoms_of(spec)}

    def chunk_signals(self, spec: Formula, ee: Tensor, gripper: Tensor, world: WorldState) -> dict[str, Tensor]:
        """Signals for every atom of ``spec`` over a predicted chunk.

        The prediction model is a frozen world in which only the arm moves:
        arm atoms follow the predicted trajectory, state atoms keep the value
        they have in ``world``, and events do not occur. States and events are
        constants at ``+-BIG``, so they switch rules on and off without
        entering the margin. Raises :class:`NotPerceived` when an arm or state
        atom has no value in ``world``.
        """
        out: dict[str, Tensor] = {}
        for a in atoms_of(spec):
            pred = self._preds[a.name]
            if pred.kind == "arm":
                out[a.name] = pred.margin_tensor(ee, gripper, world)
                continue
            value = False if pred.kind == "event" else pred.holds(world)
            if value is None:
                raise NotPerceived(f"{a.name!r} has no value in this world state")
            out[a.name] = torch.full_like(ee[..., 0], BIG if value else -BIG)
        return out
