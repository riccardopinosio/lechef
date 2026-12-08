"""SimWorldState on a hand-made stand-in for robosuite's simulator (no MuJoCo needed)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lechef.world.predicates import ClearOf
from lechef.world.sim import SimWorldState, body_box, unwrap


def make_env():
    """Bodies: 0 world, 1 cube (one box geom), 2 mug, 3 handle (child of mug), 4 empty.

    The cube's geom is rotated 90 degrees about z, so its half-sizes swap in x and y.
    """
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    eye = np.eye(3)
    model = SimpleNamespace(
        body_parentid=np.array([0, 0, 0, 2, 0]),
        geom_bodyid=np.array([1, 2, 3]),
        geom_aabb=np.array([
            [0.0, 0.0, 0.0, 0.03, 0.01, 0.02],      # cube
            [0.0, 0.0, 0.0, 0.04, 0.04, 0.05],      # mug body
            [0.01, 0.0, 0.0, 0.01, 0.01, 0.02],     # handle, box centre offset in its own frame
        ]),
        site_id2name=lambda i: "grip",
    )
    data = SimpleNamespace(
        time=1.5,
        body_xpos=np.array([[0, 0, 0], [0.5, 0, 0.8], [0, 0.3, 0.85], [0.05, 0.3, 0.85], [1, 1, 1]], dtype=float),
        geom_xpos=np.array([[0.5, 0, 0.8], [0, 0.3, 0.85], [0.05, 0.3, 0.85]], dtype=float),
        geom_xmat=np.stack([turn, eye, eye]).reshape(3, 9),
        site_xpos=np.array([[0.5, 0.0, 1.0]]),
        qpos=np.array([0.0, 0.02, -0.02]),
        get_site_xvelp=lambda name: np.array([0.1, 0.0, 0.0]),
    )
    robot = SimpleNamespace(eef_site_id=0, _ref_gripper_joint_pos_indexes=[1, 2])
    inner = SimpleNamespace(sim=SimpleNamespace(model=model, data=data), robots=[robot],
                            obj_body_id={"cube_1": 1, "mug_1": 2, "ghost_1": 4})
    return inner


def test_box_of_a_rotated_geom():
    centre, half = body_box(make_env().sim, 1)
    assert centre == pytest.approx([0.5, 0.0, 0.8])
    assert half == pytest.approx([0.01, 0.03, 0.02])          # x and y swapped by the rotation


def test_box_includes_child_bodies():
    centre, half = body_box(make_env().sim, 2)
    # mug spans x in [-0.04, 0.04]; the handle spans [0.05, 0.07]
    assert centre[0] == pytest.approx(0.015) and half[0] == pytest.approx(0.055)
    assert half[2] == pytest.approx(0.05)


def test_body_without_geometry():
    centre, half = body_box(make_env().sim, 4)
    assert centre == pytest.approx([1, 1, 1]) and half == pytest.approx([0, 0, 0])


def test_unwrap_goes_to_the_innermost_environment():
    inner = make_env()
    libero = SimpleNamespace(env=inner, sim=inner.sim, robots=inner.robots)     # forwards sim, like LIBERO's wrapper
    lerobot = SimpleNamespace(_env=libero)
    assert unwrap(inner) is inner and unwrap(libero) is inner and unwrap(lerobot) is inner
    with pytest.raises(TypeError):
        unwrap(SimpleNamespace())


def test_snapshot():
    snap = SimWorldState(make_env()).snapshot()
    assert snap.timestamp == 1.5
    assert snap.robot.ee_position == pytest.approx((0.5, 0.0, 1.0))
    assert snap.robot.ee_velocity == pytest.approx((0.1, 0.0, 0.0))
    assert snap.robot.gripper_opening == pytest.approx(0.5)                     # 0.02 of 0.04
    assert set(snap.objects) == {"cube_1", "mug_1", "ghost_1"}
    assert snap.object("cube_1").extent == pytest.approx((0.01, 0.03, 0.02))
    assert snap.object("nothing") is None


def test_renaming_and_selection():
    world = SimWorldState(make_env(), {"cube": "cube_1"})
    snap = world.snapshot()
    assert world.names == ("cube",) and snap.object("cube").name == "cube"
    assert SimWorldState(make_env(), ["mug_1"]).names == ("mug_1",)
    with pytest.raises(KeyError, match="not in the simulator"):
        SimWorldState(make_env(), {"cube": "box_9"})


def test_predicates_read_the_snapshot():
    snap = SimWorldState(make_env(), {"cube": "cube_1"}, flags=lambda env: {"holding(cube)": False}).snapshot()
    assert snap.flags == {"holding(cube)": False}
    radius = snap.object("cube").radius
    # the end effector is 20 cm above the cube's centre
    assert ClearOf("clear", "cube", 0.05).margin(snap) == pytest.approx(0.2 - radius - 0.05)


def test_limits_are_tracked_over_each_control_step():
    """SimWorldState(limits=True): the largest |torque| / limit the controller asked for over a control step's
    substeps (robosuite clips after it), and the distance to the nearest joint stop; within_limits reads the
    stop only (a clipped torque is a hold's ordinary braking)."""
    from lechef.world.state import within_limits
    env = make_env()
    env.sim.model.jnt_range = np.array([[-1.0, 1.0], [-2.0, 2.0], [-0.1, 0.1], [-0.1, 0.1]])
    env.sim.data.qpos = np.array([0.5, 1.95, 0.02, -0.02])     # joints 0 and 1 of the arm; 2 and 3 the fingers
    queue = []

    class Controller:
        def run_controller(self):
            return queue.pop(0)

    class Robot(SimpleNamespace):
        def control(self, action, policy_step=False):
            for _ in range(len(queue)):
                self.controller.run_controller()

    robot = Robot(eef_site_id=0, _ref_gripper_joint_pos_indexes=[2, 3], _ref_joint_pos_indexes=[0, 1],
                  _ref_joint_indexes=[0, 1], torque_limits=(np.array([-10.0, -20.0]), np.array([10.0, 20.0])),
                  controller=Controller())
    env.robots = [robot]
    world = SimWorldState(env, limits=True)
    queue[:] = [np.array([5.0, -10.0]), np.array([12.0, 0.0]), np.array([0.0, 0.0])]   # 1.2 on joint 0 mid-step
    robot.control(None, policy_step=True)
    snap = world.snapshot()
    assert snap.robot.torque_ratio == pytest.approx(1.2) and snap.robot.joint_margin == pytest.approx(0.05)
    assert within_limits(snap.robot) is True                                           # clipped, but off every stop
    assert within_limits(replace(snap.robot, joint_margin=0.005)) is False             # at a stop
    assert world.snapshot().robot.torque_ratio == pytest.approx(1.2)                   # reading again: the same step
    queue[:] = [np.array([5.0, 10.0])]
    robot.control(None, policy_step=True)                                              # a new step starts a new count
    assert world.snapshot().robot.torque_ratio == pytest.approx(0.5)
    assert within_limits(world.snapshot().robot) is True                               # 0.05 rad from the stop: fine
    assert within_limits(world.snapshot().robot, joint_margin=0.1) is False            # at the stop by a wider rule
    assert SimWorldState(make_env()).snapshot().robot.torque_ratio is None             # not asked: not tracked
