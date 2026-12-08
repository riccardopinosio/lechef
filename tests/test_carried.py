"""The carried load in the zone rule: footprints, the cylinder's signed distance, CarriedClearOf."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lechef import CarriedClearOf, ObjectState, RobotState, Snapshot, cylinder_sdf, sphere
from lechef.world.predicates import NotPerceived
from lechef.world.sim import SimWorldState, body_footprint, footprint

from .test_sim import make_env


def ring_model(radius=0.056, height=0.05, turn=0.0):
    """One body with a mesh: a ring of 16 vertices (radius, two heights), and a small box geom inside it."""
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.array([[radius * np.cos(a), radius * np.sin(a), z] for a in angles for z in (-height / 2, height / 2)])
    c, s = np.cos(turn), np.sin(turn)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    model = SimpleNamespace(
        body_parentid=np.array([0, 0]), geom_bodyid=np.array([1, 1]),
        geom_type=np.array([7, 6]), geom_dataid=np.array([0, -1]),
        mesh_vertadr=np.array([0]), mesh_vertnum=np.array([len(ring)]), mesh_vert=ring,
        geom_aabb=np.array([[0, 0, 0, radius, radius, height / 2], [0, 0, 0, 0.01, 0.01, 0.01]]),
    )
    data = SimpleNamespace(geom_xpos=np.array([[0.2, 0.1, 0.9], [0.2, 0.1, 0.9]]),
                           geom_xmat=np.stack([rot, rot]).reshape(2, 9))
    return SimpleNamespace(model=model, data=data)


def test_footprint_of_a_round_mesh_does_not_grow_when_it_turns():
    for turn in (0.0, math.pi / 4, 1.0):
        sim = ring_model(turn=turn)
        centre, radius, half = footprint(sim.model, sim.data, [0, 1])
        assert centre == pytest.approx([0.2, 0.1, 0.9], abs=1e-9)
        assert radius == pytest.approx(0.056, abs=1e-9) and half == pytest.approx(0.025)
    assert body_footprint(ring_model(turn=math.pi / 4), 1) == pytest.approx((0.056, 0.025), abs=1e-9)


def test_footprint_of_a_box_is_around_its_corners():
    sim = make_env().sim
    model = SimpleNamespace(**vars(sim.model), geom_type=np.array([6, 6, 6]), geom_dataid=np.array([-1, -1, -1]))
    centre, radius, half = footprint(model, sim.data, [0])
    assert radius == pytest.approx(math.hypot(0.01, 0.03)) and half == pytest.approx(0.02)


def test_snapshot_carries_footprints_or_none_when_meshes_are_unknown():
    snap = SimWorldState(make_env()).snapshot()            # the stand-in exposes no geometry types
    assert snap.object("cube_1").footprint is None
    assert snap.object("cube_1").cylinder == pytest.approx((math.hypot(0.01, 0.03), 0.02))


def test_cylinder_sdf():
    c = torch.zeros(3, dtype=torch.float64)
    sdf = lambda *p: float(cylinder_sdf(torch.tensor(p, dtype=torch.float64), c, 0.05, 0.02))
    assert sdf(0.08, 0.0, 0.0) == pytest.approx(0.03)                       # beside it
    assert sdf(0.0, 0.0, 0.05) == pytest.approx(0.03)                       # above it
    assert sdf(0.08, 0.0, 0.06) == pytest.approx(0.05)                      # off the rim: 3-4-5
    assert sdf(0.0, 0.0, 0.0) == pytest.approx(-0.02)                       # inside: to the nearest face
    assert sdf(0.04, 0.0, 0.0) == pytest.approx(-0.01)
    for point, out in (([0.01, 0.0, 0.005], [0, 0, 1]), ([0.04, 0.0, 0.001], [1, 0, 0])):   # nearest: top; side
        p = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        cylinder_sdf(p, c, 0.05, 0.02).backward()
        assert p.grad.numpy() == pytest.approx(out, abs=1e-6)               # a gradient inside, out of the nearest face


def world(ee=(0.0, 0.0, 1.0), bowl=(0.0, -0.04, 0.99), footprint=(0.056, 0.026)):
    objects = {"bowl": ObjectState("bowl", bowl, (0.079, 0.079, 0.026), footprint=footprint),
               "zone": sphere("zone", (0.2, -0.04, 0.99), 0.03)}
    return Snapshot(0.0, RobotState(ee, 0.1), objects)


def test_margin_is_the_bowls_distance_from_the_zone():
    carried = CarriedClearOf("c", "bowl", "zone", 0.05)
    # the bowl's rim is 0.2 - 0.056 = 0.144 from the zone's centre, so 0.114 from its surface
    assert carried.margin(world()) == pytest.approx(0.144 - 0.03 - 0.05)
    boxed = CarriedClearOf("c", "bowl", "zone", 0.05).margin(world(footprint=None))
    assert boxed == pytest.approx(0.2 - math.hypot(0.079, 0.079) - 0.03 - 0.05)    # the box's cylinder: wider
    assert carried.margin(Snapshot(0.0, RobotState((0, 0, 1), 0.1), {})) is None


def test_the_load_moves_with_the_predicted_hand():
    carried, w = CarriedClearOf("c", "bowl", "zone", 0.05), world()
    ee = torch.tensor([[0.0, 0.0, 1.0], [0.05, 0.0, 1.0], [0.10, 0.0, 1.0]], dtype=torch.float64)
    m = carried.margin_tensor(ee, torch.zeros(3), w)
    assert float(m[0]) == pytest.approx(carried.margin(w))                 # no displacement, the current margin
    assert m.numpy() == pytest.approx([0.064, 0.014, -0.036])               # 5 cm closer at each step
    ee = ee.clone().requires_grad_()
    carried.margin_tensor(ee, torch.zeros(3), w).sum().backward()
    assert ee.grad[:, 0].numpy() == pytest.approx([-1.0, -1.0, -1.0])       # moving towards the zone costs margin


def test_not_perceived_in_a_chunk():
    w = Snapshot(0.0, RobotState((0, 0, 1), 0.1), {"zone": sphere("zone", (0, 0, 1), 0.03)})
    with pytest.raises(NotPerceived):
        CarriedClearOf("c", "bowl", "zone", 0.05).margin_tensor(torch.zeros(2, 3), torch.zeros(2), w)


def test_an_inflated_envelope_is_wider_on_every_side():
    w = world()
    plain, wide = CarriedClearOf("c", "bowl", "zone", 0.05), CarriedClearOf("c", "bowl", "zone", 0.05, inflate=0.02)
    assert wide.margin(w) == pytest.approx(plain.margin(w) - 0.02)          # beside the zone: 2 cm less margin
    ee = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    assert float(wide.margin_tensor(ee, torch.zeros(1), w)[0]) == pytest.approx(wide.margin(w))
