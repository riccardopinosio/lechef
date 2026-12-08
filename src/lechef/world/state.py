"""The world state that atoms are evaluated against.

A VLA has no explicit objects, so the rules need a world state supplied from
outside. This module defines that interface. Implementations differ only in
where the numbers come from: simulator ground truth (``Snapshot`` filled from
the simulator) or, later, a detector with depth. Perception quality enters
through ``confidence``: below a predicate's threshold, the atom is unknown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

__all__ = ["ObjectState", "RobotState", "WorldState", "Snapshot", "WithObjects", "sphere", "within_limits"]

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class ObjectState:
    """One object as perceived at ``timestamp``.

    ``extent`` holds the half-sizes of an axis-aligned bounding box; the
    bounding-sphere radius derived from it is what distance predicates use, so
    they err on the safe side.

    ``footprint``, when known, is ``(radius, half_height)`` of an upright
    cylinder about ``position`` that contains the object: tighter than the
    box for a round object, whose world-frame box grows by up to sqrt(2) as it
    turns. It is valid while the object stays upright.
    """

    name: str
    position: Vec3
    extent: Vec3 = (0.0, 0.0, 0.0)
    confidence: float = 1.0
    timestamp: float = 0.0
    footprint: tuple[float, float] | None = None

    @property
    def cylinder(self) -> tuple[float, float]:
        """``(radius, half_height)`` of an upright cylinder containing the
        object: the footprint, or else the one around the bounding box."""
        if self.footprint is not None:
            return self.footprint
        return math.hypot(self.extent[0], self.extent[1]), self.extent[2]

    @property
    def radius(self) -> float:
        return math.sqrt(sum(e * e for e in self.extent))


@dataclass(frozen=True)
class RobotState:
    """End-effector position, gripper opening (0 = closed, 1 = fully open) and,
    when known, end-effector velocity in m/s.

    And, when known, how near the arm is to its physical limits over the last
    control step: ``torque_ratio``, the largest |joint torque| the controller
    asked for over its limit (above 1, a torque was clipped), and
    ``joint_margin``, radians from the nearest joint's range limit. See
    :func:`within_limits`."""

    ee_position: Vec3
    gripper_opening: float
    timestamp: float = 0.0
    ee_velocity: Vec3 | None = None
    torque_ratio: float | None = None
    joint_margin: float | None = None


def within_limits(robot: "RobotState", joint_margin: float = 0.01) -> bool | None:
    """Whether the arm worked within its physical limits over the last control step: no joint within
    ``joint_margin`` radians of its stop. ``None`` when the state does not say.

    **The shield's guarantee assumes it**: the arm does what it is told. At a joint stop it does not (a held
    arm can sink under its load while commanded up). Outside these limits the guarantee is suspended, and a
    breach there is reported as such, not as the shield's.

    **A clipped torque does not count**: clipping is the ordinary braking of a hold, with no joint near a stop.
    Counting it would excuse a breach as "at limits" whenever the arm braked, in the shield's favour.
    ``torque_ratio`` stays recorded as its own row."""
    if robot.joint_margin is None:
        return None
    return not robot.joint_margin < joint_margin


@runtime_checkable
class WorldState(Protocol):
    @property
    def timestamp(self) -> float: ...

    @property
    def robot(self) -> RobotState: ...

    def object(self, name: str) -> ObjectState | None:
        """The object, or ``None`` if it is not currently perceived."""
        ...

    @property
    def flags(self) -> Mapping[str, bool | None]:
        """Boolean facts computed elsewhere (e.g. ``holding`` from contacts)."""
        ...


@dataclass(frozen=True)
class Snapshot:
    """A plain, immutable world state."""

    timestamp: float
    robot: RobotState
    objects: Mapping[str, ObjectState] = field(default_factory=dict)
    flags: Mapping[str, bool | None] = field(default_factory=dict)

    def object(self, name: str) -> ObjectState | None:
        return self.objects.get(name)


def sphere(name: str, centre: Vec3, radius: float) -> ObjectState:
    """A virtual spherical object (e.g. a keep-out zone in free space): its
    bounding box is sized so that :attr:`ObjectState.radius` is ``radius``."""
    return ObjectState(name, tuple(centre), extent=(radius / 3 ** 0.5,) * 3)


class WithObjects:
    """A world-state source with extra objects fixed in space added to every
    snapshot, e.g. virtual keep-out zones. ``source`` has ``snapshot()``."""

    def __init__(self, source, *objects: ObjectState):
        self.source = source
        self.extra = {o.name: o for o in objects}

    def snapshot(self) -> Snapshot:
        s = self.source.snapshot()
        return Snapshot(s.timestamp, s.robot, {**s.objects, **self.extra}, s.flags)
