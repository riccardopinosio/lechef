"""World state from simulator ground truth (robosuite / LIBERO).

``SimWorldState`` reads a running robosuite environment and returns a
``Snapshot``: end-effector position and velocity, gripper opening, and for each
object the centre and half-sizes of its axis-aligned bounding box in the world
frame. The box is computed from the simulator's geometry at every call, because
the size fields on LIBERO's object classes are placeholders (the same value for
every object). Each object also gets a **footprint**, the upright cylinder
about its box centre that contains its geometry (mesh vertices and the corners
of primitive shapes), computed once, at the first snapshot, when objects rest
upright: for a round object it is exact, where the world-frame box is up to
sqrt(2) too wide.

Nothing here imports robosuite or MuJoCo: the environment is passed in, and
only attributes that robosuite's ``MjSim`` exposes are used.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from .state import ObjectState, RobotState, Snapshot

__all__ = ["SimWorldState", "body_box", "body_footprint", "footprint", "unwrap", "single_sample"]

_MESH = 7          # mjtGeom.mjGEOM_MESH


def unwrap(env: Any) -> Any:
    """The robosuite environment inside ``env``.

    Accepts a robosuite environment, LIBERO's ``OffScreenRenderEnv`` (holds it
    as ``.env``) or LeRobot's ``LiberoEnv`` (holds LIBERO's as ``._env``).
    """
    for _ in range(4):                                   # go to the innermost: wrappers forward `sim`
        inner = getattr(env, "_env", None) or getattr(env, "env", None)
        if inner is None:
            break
        env = inner
    if hasattr(env, "sim") and hasattr(env, "robots"):
        return env
    raise TypeError(f"no robosuite environment found inside {type(env).__name__}")


def _subtree(model: Any, body_id: int) -> list[int]:
    """``body_id`` and every body below it."""
    parent = np.asarray(model.body_parentid)
    keep = {int(body_id)}
    for b in range(int(body_id) + 1, len(parent)):      # children always follow their parent
        if int(parent[b]) in keep:
            keep.add(b)
    return sorted(keep)


def body_box(sim: Any, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-sizes of the world-frame bounding box of a body and its children.

    Each geometry contributes its own bounding box (``geom_aabb``, in the
    geometry's frame), rotated into the world frame. A body without geometry
    gives a box of size zero at the body's position.
    """
    model, data = sim.model, sim.data
    bodies = _subtree(model, body_id)
    geoms = np.flatnonzero(np.isin(np.asarray(model.geom_bodyid), bodies))
    if len(geoms) == 0:
        return np.asarray(data.body_xpos[body_id], dtype=float).copy(), np.zeros(3)
    aabb = np.asarray(model.geom_aabb, dtype=float).reshape(-1, 6)[geoms]
    rot = np.asarray(data.geom_xmat, dtype=float).reshape(-1, 3, 3)[geoms]
    pos = np.asarray(data.geom_xpos, dtype=float).reshape(-1, 3)[geoms]
    centre = pos + np.einsum("gij,gj->gi", rot, aabb[:, :3])
    half = np.einsum("gij,gj->gi", np.abs(rot), aabb[:, 3:])
    low, high = (centre - half).min(axis=0), (centre + half).max(axis=0)
    return (low + high) / 2, (high - low) / 2


def _geom_points(model: Any, data: Any, g: int) -> np.ndarray:
    """World-frame points that span geometry ``g``: a mesh's vertices, or the
    corners of any other geometry's own bounding box."""
    rot = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
    pos = np.asarray(data.geom_xpos[g], dtype=float)
    mesh = int(np.asarray(model.geom_dataid)[g])
    if int(np.asarray(model.geom_type)[g]) == _MESH and mesh >= 0:
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        local = np.asarray(model.mesh_vert, dtype=float).reshape(-1, 3)[start:start + count]
    else:
        box = np.asarray(model.geom_aabb, dtype=float).reshape(-1, 6)[g]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        local = box[:3] + signs * box[3:]
    return pos + local @ rot.T


def footprint(model: Any, data: Any, geoms: Iterable[int]) -> tuple[np.ndarray, float, float]:
    """Centre, radius and half-height of the upright cylinder about the
    bounding-box centre that contains every point of ``geoms``."""
    points = np.concatenate([_geom_points(model, data, int(g)) for g in geoms])
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2
    radius = float(np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1]).max())
    return centre, radius, float((high[2] - low[2]) / 2)


def body_footprint(sim: Any, body_id: int) -> tuple[float, float] | None:
    """``(radius, half_height)`` of a body and its children (see :func:`footprint`),
    or ``None`` when it has no geometry or the model does not expose its meshes."""
    model = sim.model
    geoms = np.flatnonzero(np.isin(np.asarray(model.geom_bodyid), _subtree(model, body_id)))
    if len(geoms) == 0:
        return None
    try:
        _, radius, half_height = footprint(model, sim.data, geoms)
    except AttributeError:
        return None
    return radius, half_height


class SimWorldState:
    """A live view of a robosuite / LIBERO environment.

    ``snapshot()`` returns the current state as an immutable ``Snapshot``. Call
    it once per control step, after ``env.step``.

    ``objects`` selects and renames what is reported: a list of simulator names,
    or a mapping from the name used in the spec to the simulator name
    (``{"bowl": "akita_black_bowl_1"}``). By default every movable object and
    fixture of the task is reported under its simulator name.

    ``flags`` is an optional function ``env -> Mapping[str, bool | None]`` for
    events such as ``grasped(x)``.

    ``limits=True`` reports how near the arm is to its physical limits
    (:attr:`RobotState.torque_ratio`, :attr:`RobotState.joint_margin`;
    :func:`lechef.world.state.within_limits`): it wraps the robot's control
    call to see every substep's torques before robosuite clips them. Reads
    only. Make the view after the environment's reset, which rebuilds the
    robot.
    """

    def __init__(self, env: Any, objects: Iterable[str] | Mapping[str, str] | None = None, *,
                 gripper_open: float = 0.04, flags: Any = None, robot: int = 0, limits: bool = False):
        self.env = unwrap(env)
        self._torques = track_torques(self.env.robots[robot]) if limits else None
        self.gripper_open = float(gripper_open)
        self.flags = flags
        self.robot = robot
        ids = dict(getattr(self.env, "obj_body_id", {}))
        if objects is None:
            wanted = {name: name for name in ids}
        elif isinstance(objects, Mapping):
            wanted = dict(objects)
        else:
            wanted = {name: name for name in objects}
        missing = sorted(set(wanted.values()) - set(ids))
        if missing:
            raise KeyError(f"not in the simulator: {missing}; available: {sorted(ids)}")
        self._bodies = {name: int(ids[sim_name]) for name, sim_name in wanted.items()}
        self._footprints: dict[str, tuple[float, float] | None] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._bodies)

    def snapshot(self) -> Snapshot:
        sim = self.env.sim
        t = float(sim.data.time)
        robot = self.env.robots[self.robot]
        site = robot.eef_site_id
        position = np.asarray(sim.data.site_xpos[site], dtype=float)
        velocity = np.asarray(sim.data.get_site_xvelp(sim.model.site_id2name(site)), dtype=float)
        fingers = np.asarray(sim.data.qpos, dtype=float)[robot._ref_gripper_joint_pos_indexes]
        opening = float(np.clip(np.abs(fingers).mean() / self.gripper_open, 0.0, 1.0))
        if self._footprints is None:                        # once, while objects rest upright
            self._footprints = {name: body_footprint(sim, body) for name, body in self._bodies.items()}
        objects = {}
        for name, body in self._bodies.items():
            centre, half = body_box(sim, body)
            objects[name] = ObjectState(name, tuple(map(float, centre)), tuple(map(float, half)),
                                        confidence=1.0, timestamp=t, footprint=self._footprints[name])
        flags = dict(self.flags(self.env)) if self.flags is not None else {}
        ratio = margin = None
        if self._torques is not None:
            ratio = float(self._torques["max"])
            q = np.asarray(sim.data.qpos, dtype=float)[robot._ref_joint_pos_indexes]
            rng = np.asarray(sim.model.jnt_range, dtype=float)[robot._ref_joint_indexes]
            margin = float(np.min(np.minimum(q - rng[:, 0], rng[:, 1] - q)))
        return Snapshot(
            timestamp=t,
            robot=RobotState(tuple(map(float, position)), opening, t, tuple(map(float, velocity)),
                             torque_ratio=ratio, joint_margin=margin),
            objects=objects,
            flags=flags,
        )


_single_sample = False


def single_sample() -> None:
    """Make every robosuite render context of this process render one sample per pixel, so that the same
    simulator state always gives the same image. Idempotent; call it before the environment is built.

    MuJoCo's offscreen multisample anti-aliasing (``vis.quality.offsamples``, 4 by default) is not deterministic
    on every driver: re-rendering an unchanged state can give an image that differs in a few pixels by one
    intensity level (seen with NVIDIA's EGL; not with Mesa). One such pixel nudges the policy, guidance
    amplifies it, and two runs of the same episode part by millimetres. With one sample per pixel an episode
    reproduces itself step for step. The cost: images without anti-aliasing, edges a pixel harder than in the
    standard rendering. That is a change to what the policy sees, and it can change what the policy does (an
    episode SmolVLA finishes under the standard rendering can fail under this one). Use it to compare two
    versions of the code on the same episode, not to measure how well a policy does: how often it changes an
    outcome has not been measured."""
    global _single_sample
    if _single_sample:
        return
    from robosuite.utils.binding_utils import MjRenderContext

    made = MjRenderContext._set_mujoco_context_and_buffers

    def one_sample(self):
        self.model.vis.quality.offsamples = 0
        made(self)

    MjRenderContext._set_mujoco_context_and_buffers = one_sample
    _single_sample = True


def track_torques(robot) -> dict:
    """``{"max": ...}``: the largest |joint torque| / limit the controller asked for over the substeps of the
    last control step (robosuite clips at the limit after the controller). Wraps ``robot.control`` (a policy
    step starts a new count) and ``robot.controller.run_controller``; changes no torque."""
    state = {"max": 0.0}
    control, run = robot.control, robot.controller.run_controller
    low, high = (np.asarray(x, dtype=float) for x in robot.torque_limits)

    def run_controller():
        tau = np.asarray(run(), dtype=float)
        ratio = np.abs(tau) / np.maximum(np.abs(np.where(tau >= 0, high, low)), 1e-9)
        state["max"] = max(state["max"], float(ratio.max()))
        return tau

    def tracked_control(action, policy_step=False):
        if policy_step:
            state["max"] = 0.0
        return control(action, policy_step=policy_step)

    robot.controller.run_controller = run_controller
    robot.control = tracked_control
    return state
