"""The workspace limit (``within_reach``): the hand's horizontal distance from the robot's base."""
import torch

from lechef import ClearOf, Vocabulary, WithinReach
from lechef.enforcement.rollout import DeltaEE
from lechef.enforcement.shield import Shield
from lechef.world.state import ObjectState, RobotState, Snapshot

BASE = (-0.66, 0.0)


def world(ee):
    return Snapshot(0, RobotState(tuple(ee), 0.04), {"zone": ObjectState("zone", (9.0, 9.0, 9.0), extent=(0.03, 0.03, 0.03))})


def test_margin_is_radius_minus_horizontal_distance():
    p = WithinReach("workspace", BASE, 0.85)
    assert abs(p.margin(world((0.0, 0.0, 1.2))) - 0.19) < 1e-9          # 66 cm out: 19 cm to spare, whatever the height
    assert abs(p.margin(world((0.0, 0.0, 0.2))) - 0.19) < 1e-9
    assert p.margin(world((0.24, 0.0, 1.0))) < 0                          # 90 cm out


def test_tensor_matches_and_pulls_back_towards_the_base():
    p = WithinReach("workspace", BASE, 0.85)
    ee = torch.tensor([[0.24, 0.10, 1.0]], requires_grad=True)
    m = p.margin_tensor(ee, torch.zeros(1), world((0.24, 0.10, 1.0)))
    assert abs(float(m) - p.margin(world((0.24, 0.10, 1.0)))) < 1e-6
    m.sum().backward()
    g = ee.grad[0]
    assert g[0] < 0 and g[1] < 0 and g[2] == 0                           # raising the margin moves the hand inward, never up or down
    assert abs(float(torch.linalg.vector_norm(g)) - 1.0) < 1e-6          # a distance: it changes by at most the hand's move


def test_the_shield_refuses_a_step_out_of_the_workspace():
    vocab = Vocabulary([ClearOf("clear", "zone", distance=0.05), WithinReach("workspace", BASE, 0.85)], objects={"zone": ()})
    rollout = DeltaEE(scale=(0.01, 0.01, 0.01))
    start = (0.185, 0.0, 1.0)                                              # 84.5 cm out
    shield = Shield(vocab.parse("G clear & G workspace"), vocab, rollout, world(start))
    out, back = torch.zeros(1, 7), torch.zeros(1, 7)
    out[0, 0], back[0, 0] = 1.0, -1.0                                      # 1 cm outward, 1 cm inward
    assert not shield.passes(out) and shield.passes(back)
