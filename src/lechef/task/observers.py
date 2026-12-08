"""The library's observers: how a fluent is read from the world.

The domain file names one per fluent that the robot can see (``observed by lechef.task.observers.observe_grip``). Each
is called once per control step by :meth:`lechef.task.layer.TaskLayer.track` and reports a value with
``layer._observe(fluent, value)``. A fluent with no observer (``holding``) is known only through the events that
change it. These read the fingers, bounding boxes and a sensors callback, for SmolVLA in LIBERO. How to write your
own: *how things are known* in :mod:`lechef.task.layer`.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable, Iterable, Sequence

from .layer import TaskLayer, arguments, with_layer
from ..world.state import ObjectState, WorldState

__all__ = ["resting_on", "gripped", "observe_grip", "observe_resting_on", "observe_sensors"]


def resting_on(x: ObjectState, y: ObjectState, tolerance: float = 0.03) -> bool:
    """``x``'s centre is over ``y``'s footprint and its bottom is near ``y``'s top
    (or below it, for a bowl in a dish), from their bounding boxes."""
    over = all(abs(x.position[i] - y.position[i]) <= y.extent[i] for i in (0, 1))
    gap = (x.position[2] - x.extent[2]) - (y.position[2] + y.extent[2])
    return bool(over and -2 * y.extent[2] - tolerance <= gap <= tolerance)


def gripped(world: WorldState, graspable: Iterable[str], *, reach: float, empty_below: float, open_above: float,
            find: Callable[[str], ObjectState | None] | None = None) -> str | None:
    """The graspable object the fingers are closing on or holding, or None.

    The fingers part-closed (between meeting, ``empty_below``, and open, ``open_above``; moving or not) and the
    graspable object nearest the end effector within ``reach`` of its bounding sphere. Unlike
    :func:`lechef.task.recognisers.recognise_grasp`, which waits for the fingers to settle before it recognises the pick, there is no
    rest test: it is true from the close command on. It is the switch for constraints on a carried load
    (``gripping(x)``), and a constraint's switch errs early: switched late, the load is carried unguarded over
    the first centimetres of its lift (``holding`` waits for the fingers to settle); switched early, the rule
    guards a load that may not move with the hand, which costs only performance."""
    opening = world.robot.gripper_opening
    if not empty_below < opening < open_above:
        return None
    find = find or world.object
    ee, best, gap = world.robot.ee_position, None, math.inf
    for x in graspable:
        o = find(x)
        if o is not None and (d := math.dist(ee, o.position) - o.radius) < gap:
            best, gap = x, d
    return best if best is not None and gap <= reach else None


@with_layer
def observe_grip(layer: TaskLayer, world: WorldState, fluents: Sequence[str]) -> None:
    """``gripping(x)``: :func:`gripped` among the objects of its fluents, at every step, with the layer's
    finger thresholds and reach."""
    x = gripped(world, [arguments(f)[0] for f in fluents], reach=layer.reach, empty_below=layer.sense.empty_below,
                open_above=layer.sense.open_above, find=lambda name: layer._object(world, name))
    for f in fluents:
        layer._observe(f, arguments(f)[0] == x)


@with_layer
def observe_resting_on(layer: TaskLayer, world: WorldState, fluents: Sequence[str]) -> None:
    """``on(x,y)``, ``inside(x,c)``: from bounding boxes (:func:`resting_on`),
    only for an object that is not held and has settled (it moved less than
    ``rest_distance`` over the last ``rest_window`` steps). A held object is
    on nothing (``pick``'s effect), and a moving one is not yet anywhere."""
    places: dict[str, list[tuple[str, str]]] = {}
    for f in fluents:
        x, y = arguments(f)
        places.setdefault(x, []).append((f, y))
    held = layer.held
    for x, where in places.items():
        ox = layer._object(world, x)
        if ox is None:
            layer._tracks.pop(x, None)
            continue
        track = layer._tracks.setdefault(x, deque(maxlen=layer.rest_window + 1))
        track.append(ox.position)
        settled = len(track) > layer.rest_window and all(
            math.dist(p, ox.position) <= layer.rest_distance for p in track)
        if x == held or not settled:
            continue
        for f, y in where:
            oy = layer._object(world, y)
            if oy is not None and y != x:
                layer._observe(f, resting_on(ox, oy))


@with_layer
def observe_sensors(layer: TaskLayer, world: WorldState, fluents: Sequence[str]) -> None:
    """``open(o)``, ``turned_on(s)``: what the ``sensors`` callback given to
    :class:`TaskLayer` reports, for the fluents the domain says it observes."""
    if layer.sensors is None:
        return
    wanted = set(fluents)
    for f, v in layer.sensors(world).items():
        if v is not None and f in wanted:
            layer._observe(f, v)
