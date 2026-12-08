"""From an action chunk to the motion it predicts.

Guidance scores where the arm will be, but a policy outputs actions. A
:class:`Rollout` turns a chunk of actions into predicted end-effector
positions and gripper openings, differentiably, starting from the current
world state. Step ``k`` of the output is the state after action ``k``, which
is the time base :mod:`lechef.enforcement.guidance` expects.
"""

from __future__ import annotations

from typing import Callable, Protocol

import torch
from torch import Tensor

from ..world.state import WorldState

__all__ = ["Rollout", "DeltaEE"]


class Rollout(Protocol):
    """A rollout may also define ``inverse(ee, gripper, actions, world)``, the
    actions that produce a given motion. Guidance then repairs the motion
    rather than the actions."""

    def __call__(self, actions: Tensor, world: WorldState) -> tuple[Tensor, Tensor]:
        """``actions`` ``(..., T, A)`` -> ``ee`` ``(..., T, 3)``, ``gripper`` ``(..., T)``."""
        ...


class DeltaEE:
    """Kinematic model for end-effector delta actions (LIBERO-style).

    ``ee[k] = ee[k-1] + scale * action[k, :3]``. ``scale`` is the distance in
    metres that one unit of action moves the end-effector in one step: a
    number, or three (one per axis). The controller does not track its target
    perfectly, so calibrate ``scale`` on recorded steps with :meth:`fit`
    rather than reading it from the controller's settings.

    The gripper opening (0 closed, 1 open) is read from one action dimension:
    ``opening = (1 - action[gripper_index]) / 2``, for the convention -1 open,
    +1 close. It is the *commanded* opening: the fingers take a few steps to
    get there. If the policy works in normalised units, ``unnormalize`` maps
    its output to environment actions and ``normalize`` maps back.
    """

    def __init__(self, scale: float | tuple[float, float, float], *, gripper_index: int = -1,
                 unnormalize: Callable[[Tensor], Tensor] | None = None,
                 normalize: Callable[[Tensor], Tensor] | None = None):
        if (unnormalize is None) != (normalize is None):
            raise ValueError("give both unnormalize and normalize, or neither")
        self.scale = scale
        self.gripper_index = gripper_index
        self.unnormalize, self.normalize = unnormalize, normalize

    def inverse(self, ee: Tensor, gripper: Tensor, actions: Tensor, world: WorldState) -> Tensor:
        """The actions that produce this motion. Dimensions the motion does not
        determine (rotation) are copied from ``actions``."""
        out = (self.unnormalize(actions) if self.unnormalize is not None else actions).clone()
        start = ee.new_tensor(world.robot.ee_position).expand_as(ee[..., :1, :])
        before = torch.cat([start, ee[..., :-1, :]], dim=-2)
        out[..., :3] = (ee - before) / ee.new_tensor(self.scale)
        out[..., self.gripper_index] = 1 - 2 * gripper
        return self.normalize(out) if self.normalize is not None else out

    def hold(self, actions: Tensor, world: WorldState) -> Tensor:
        """Actions shaped like ``actions`` that keep the end effector where it
        is: no translation, no rotation, and the gripper commanded to stay as
        the fingers are now (closed below half open, else open)."""
        raw = torch.zeros_like(self.environment_units(actions))
        raw[..., self.gripper_index] = 1.0 if world.robot.gripper_opening < 0.5 else -1.0
        return self.normalize(raw) if self.normalize is not None else raw

    def environment_units(self, actions: Tensor) -> Tensor:
        return self.unnormalize(actions) if self.unnormalize is not None else actions

    def __call__(self, actions: Tensor, world: WorldState) -> tuple[Tensor, Tensor]:
        if self.unnormalize is not None:
            actions = self.unnormalize(actions)
        start = actions.new_tensor(world.robot.ee_position)
        scale = actions.new_tensor(self.scale)
        ee = start + torch.cumsum(actions[..., :3] * scale, dim=-2)
        gripper = (1 - actions[..., self.gripper_index]) / 2
        return ee, gripper

    @classmethod
    def fit(cls, actions: Tensor, ee: Tensor, **kwargs) -> "DeltaEE":
        """Calibrate ``scale`` per axis by least squares.

        ``actions`` is ``(N, A)`` (environment units) and ``ee`` ``(N + 1, 3)``:
        the positions before and after each action, from recorded steps.
        """
        moved = ee[1:] - ee[:-1]
        a = actions[..., :3]
        scale = (a * moved).sum(0) / (a * a).sum(0).clamp_min(1e-12)
        return cls(tuple(scale.tolist()), **kwargs)
