"""The library's recognisers: how an event is known to have happened.

The domain file names one per event that the robot can sense (``recognised by lechef.task.recognisers.recognise_grasp``).
Each is called once per control step by :meth:`lechef.task.layer.TaskLayer.track` and returns the arguments of the event
it recognised, or None; the layer then applies the event's effects. These three read the fingers and the
end-effector position, for SmolVLA in LIBERO. How to write your own: *how things are known* in :mod:`lechef.task.layer`.
"""

from __future__ import annotations

import math
from typing import Sequence

from .layer import TaskLayer, with_layer
from ..world.state import WorldState

__all__ = ["recognise_grasp", "recognise_fingers_open", "recognise_fingers_meet"]


@with_layer
def recognise_grasp(layer: TaskLayer, world: WorldState, fingers: str | None, doubts: list,
                    candidates: Sequence[tuple] = ()) -> tuple | None:
    """``pick(x)``: the hand was believed empty and the fingers came to rest
    apart, so they hold something: the object nearest the end effector, among those the event
    ranges over (a doubt when none is within ``reach`` of its bounding sphere)."""
    if layer.held is not None or fingers != "holding":
        return None
    ee, best, gap = world.robot.ee_position, None, math.inf
    for (x, *_) in candidates:
        o = layer._object(world, x)
        if o is not None and (d := math.dist(ee, o.position) - o.radius) < gap:
            best, gap = x, d
    if best is None:
        doubts.append("the fingers hold something, and no graspable object is perceived")
        return None
    if gap > layer.reach:
        doubts.append(f"the fingers hold something {100 * gap:.0f} cm from {best}")
    return (best,)


@with_layer
def recognise_fingers_open(layer: TaskLayer, world: WorldState, fingers: str | None, doubts: list,
                           candidates: Sequence[tuple] = ()) -> tuple | None:
    """``release(x)``: believed ``holding(x)``, and the fingers opened."""
    held = layer.held
    return (held,) if held is not None and fingers == "open" else None


@with_layer
def recognise_fingers_meet(layer: TaskLayer, world: WorldState, fingers: str | None, doubts: list,
                           candidates: Sequence[tuple] = ()) -> tuple | None:
    """``slip(x)``: believed ``holding(x)``, and the fingers met."""
    held = layer.held
    return (held,) if held is not None and fingers == "empty" else None
