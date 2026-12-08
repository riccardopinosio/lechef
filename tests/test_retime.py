"""Retiming: a speed limit kept by walking the same predicted path in shorter steps (lechef.enforcement.retime)."""

import types

import pytest
import torch

from lechef import ChunkLoss, ClearOf, DeltaEE, ObjectState, RobotState, SamplerPatch, Snapshot, SpeedLimit, Vocabulary, wrap
from lechef.enforcement.retime import along, retime, speed_rules

from .test_flow import T
from .test_guided import StubPolicy, euler

START = (0.0, 0.0, 0.5)
SCALE = 0.01                                     # one unit of action moves the hand 1 cm
LIMIT = 0.007


def across_then_down(across=8, step=0.011):
    """A plan like the policy's reach for the bowl: ``across`` steps along x, then straight down; the fingers
    close on the last three steps. Actions ``(1, T, 7)`` for ``DeltaEE(SCALE)``."""
    a = torch.zeros(1, T, 7)
    a[0, :across, 0] = step / SCALE
    a[0, across:, 2] = -step / SCALE
    a[0, :, 5] = 0.3                               # a steady turn of the wrist
    a[0, :, 6] = -1.0
    a[0, -3:, 6] = 1.0
    return a


def world(mug=(0.30, 0.0, 0.5)):
    return Snapshot(0.0, RobotState(START, 1.0), {"mug": ObjectState("mug", mug, extent=(0.01, 0.01, 0.01))})


def vocabulary():
    return Vocabulary([SpeedLimit("slow", LIMIT), ClearOf("far", "mug", distance=0.25), ClearOf("clear", "mug", distance=0.05)])


def steps_of(actions, w=None):
    ee, gripper = DeltaEE(SCALE)(actions, w or world())
    path = torch.cat([torch.tensor(START).view(1, 1, 3), ee], dim=1)
    return path[0, 1:] - path[0, :-1], ee[0], gripper[0]


def test_the_walk_keeps_the_path_and_the_cap():
    plan = across_then_down()
    _, ee, _ = steps_of(plan)
    start = torch.tensor([START])
    new, u = retime(start, ee[None], torch.full((1, T), LIMIT))
    moved = torch.cat([start[:, None], new], 1).diff(dim=1).norm(dim=-1)[0]
    assert (moved <= LIMIT + 1e-9).all() and (moved[:5] > LIMIT - 1e-5).all()        # as long as the cap allows
    assert (u.diff() > 0).all() and u[0, -1] < T                                    # forward, and behind the plan
    assert torch.allclose(new, along(start, ee[None], u), atol=1e-7)                # every waypoint on the old path
    same, v = retime(start, ee[None], torch.full((1, T), float("inf")))
    assert torch.equal(v[0], torch.arange(1.0, T + 1)) and torch.allclose(same, ee[None])


def test_which_rules_are_retimed():
    v = vocabulary()
    one = lambda text: speed_rules(v.parse(text), v)                                 # noqa: E731
    assert [(c, p.name) for c, p in one("G slow")] == [(None, "slow")]
    [(condition, limit)] = one("while !far: slow")
    assert str(condition) == "!far" and limit.name == "slow"
    assert [p.name for _, p in one("G (clear & slow)")] == ["slow"]
    assert one("G clear") == [] and one("F slow") == [] and one("G (far | slow)") == [] and one("G[0,3] slow") == []


@pytest.mark.parametrize("retimed", [True, False])
def test_a_speed_limit_keeps_the_plans_direction_only_when_retimed(retimed):
    """The finding behind retiming: against a speed limit the gradient repair turns "across, then down" into a diagonal,
    so the first step comes down; retimed, the first step goes across as the plan's did, shorter."""
    plan, v, w = across_then_down(), vocabulary(), world()
    loss = ChunkLoss(v.parse("G slow"), v, DeltaEE(SCALE), w, T, retime=retimed)
    fixed = loss.repair(plan)
    moved, _, _ = steps_of(fixed)
    first = moved[0]
    if retimed:
        assert float(loss(fixed)) == 0.0
        assert abs(float(first[2])) < 1e-7 and float(first[0]) == pytest.approx(LIMIT, abs=2e-6)
        assert (moved.norm(dim=-1) <= LIMIT).all()
    else:
        assert float(first[2]) < -0.0005                                             # it descends from the first step


def test_what_the_plan_did_at_a_place_is_done_there():
    plan, v, w = across_then_down(), vocabulary(), world()
    loss = ChunkLoss(v.parse("G slow"), v, DeltaEE(SCALE), w, T, retime=True)
    fixed = loss.repair(plan)
    _, ee, gripper = steps_of(fixed)
    _, old, _ = steps_of(plan)
    assert (gripper > 0.5).all()                     # the plan closed 12 steps in, 13 cm along; 15 slow steps do not get there
    assert float(ee[-1, 0]) == pytest.approx(float(old[7, 0]), abs=1e-4)            # across first: the corner is reached
    assert float(ee[-1, 2]) < START[2] - 0.01 and float(ee[7, 2]) == pytest.approx(START[2], abs=1e-6)   # then down
    u = loss.retimed[0]
    turned = DeltaEE(SCALE).environment_units(fixed)[0, :, 5]
    assert torch.allclose(turned, 0.3 * torch.cat([u[:1], u.diff()]), atol=1e-5)    # the wrist turns with the path


def test_a_limit_under_a_condition_slows_only_where_the_condition_holds():
    plan, v = across_then_down(across=T), vocabulary()            # straight along x, 1.1 cm a step, towards the mug
    w = world(mug=(0.32, 0.0, 0.5))                                # "far" ends about 5 cm from the start
    loss = ChunkLoss(v.parse("while !far: slow"), v, DeltaEE(SCALE), w, T, retime=True)
    fixed = loss.repair(plan)
    assert float(loss(fixed)) == 0.0
    moved, ee, _ = steps_of(fixed, w)
    length = moved.norm(dim=-1)
    far = v["far"].margin_tensor(ee[None], torch.ones(1, T), w)[0]
    near, away = far <= 0, far > 0.01                              # guidance takes the condition to start 1 cm early
    assert near.any() and away.any()
    assert (length[near] <= LIMIT).all() and (length[away][:-1] > 0.0109).all()
    assert length[away][-1] <= LIMIT          # the step the plan's own pace would have ended in the band: slowed too
    assert (moved[:, 1:].abs() < 1e-7).all()                       # still straight along x


def test_nothing_over_the_limit_nothing_changed():
    plan, v, w = across_then_down(step=0.005), vocabulary(), world()
    loss = ChunkLoss(v.parse("G slow"), v, DeltaEE(SCALE), w, T, retime=True)
    assert loss.repair(plan) is plan and loss.retimed is None


def test_wrap_retimes_by_default_and_says_so():
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    policy = StubPolicy(module, across_then_down()[0])
    make = lambda rules, **kw: wrap(policy, rules, vocabulary(), DeltaEE(SCALE),                    # noqa: E731
                                    adapter=SamplerPatch(module, action_dim=7), horizon=T, **kw)
    guided = make("G slow")
    torch.manual_seed(0)
    out = guided.select_action({}, snapshot=world())
    moved, _, _ = steps_of(out[None])
    assert (moved.norm(dim=-1) <= LIMIT + 1e-6).all() and abs(float(moved[0, 2])) < 1e-4
    assert "slow: kept by retiming" in guided.report() and "gradient repair" not in guided.report()
    guided.close()
    for rules, said in (("while !far: slow", "slow under !far: kept by retiming"),
                        ("G (far | slow)", "slow everywhere: the gradient repair"),
                        ("(while !far: slow) & G (clear | slow)", "slow elsewhere in the rules: the gradient repair"),
                        ("G clear", None)):
        guided = make(rules)
        assert (said in guided.report()) if said else ("speed limits" not in guided.report())
        guided.close()
    guided = make("G slow", retime=False)
    assert "slow everywhere: the gradient repair" in guided.report()
    guided.close()
