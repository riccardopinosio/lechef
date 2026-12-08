"""The shield: the check after sampling, redraws, and holding (lechef.enforcement.shield)."""

import types

import pytest
import torch

from lechef import ClearOf, DeltaEE, RobotState, SamplerPatch, Snapshot, Vocabulary, sphere, wrap
from lechef.enforcement.shield import Shield

from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG
from .test_guided import StubPolicy, euler
from .test_ranked import XBound


def zone_world(ee, opening=1.0):
    return Snapshot(0.0, RobotState(ee, opening), {"zone": sphere("zone", (0.0, 0.0, 0.0), 0.03)})


def step_to(ee0, ee1, scale=0.02):
    """One delta action (and two more of nothing) from ee0 to ee1, gripper open."""
    actions = torch.zeros(1, 3, 7)
    actions[0, 0, :3] = (torch.tensor(ee1) - torch.tensor(ee0)) / scale
    actions[..., 6] = -1.0
    return actions


def shield_at(ee):
    vocab = Vocabulary([ClearOf("clear", "zone", distance=0.05)])           # keep 8 cm from the centre
    return Shield(vocab.parse("G clear"), vocab, DeltaEE(0.02), zone_world(ee))


def test_hold_keeps_the_arm_still_and_the_gripper_as_it_is():
    actions = torch.randn(1, 4, 7)
    for opening, command in ((0.1, 1.0), (0.9, -1.0)):
        held = DeltaEE(0.02).hold(actions, zone_world((0.2, 0, 0), opening))
        assert (held[..., :6] == 0).all() and (held[..., 6] == command).all()
    to_policy = lambda a: a / 2                                             # noqa: E731
    from_policy = lambda a: a * 2                                           # noqa: E731
    held = DeltaEE(0.02, unnormalize=from_policy, normalize=to_policy).hold(actions, zone_world((0.2, 0, 0), 0.1))
    assert (held[..., :6] == 0).all() and (held[..., 6] == 0.5).all()      # in the policy's units


def test_the_check():
    ee = (0.10, 0.0, 0.0)                                                  # 2 cm outside the keep-out
    assert shield_at(ee).passes(step_to(ee, (0.11, 0.0, 0.0)))             # away: passes
    s = shield_at(ee)
    assert not s.passes(step_to(ee, (0.07, 0.0, 0.0)))                     # in: fails
    assert s.last["next"] == pytest.approx(-0.01, abs=1e-6)
    ee = (0.10, -0.04, 0.0)
    # across the front of the zone, 8 cm in one step, 2 cm clear all the way: the pieces vouch for it
    assert shield_at(ee).passes(step_to(ee, (0.10, 0.04, 0.0)))
    ee = (0.07, -0.05, 0.0)
    s = shield_at(ee)
    # both ends outside the keep-out, the middle 1 cm inside it
    assert not s.passes(step_to(ee, (0.07, 0.05, 0.0)))
    assert s.last["now"] > 0 and s.last["next"] > 0 and s.last["lowest"] < 0
    s = Shield(s.routing.clauses[0].formula, s.vocab, s.rollout, s.world, pieces=1)
    assert not s.passes(step_to((0.10, -0.04, 0.0), (0.10, 0.04, 0.0)))    # one piece: too coarse to vouch
    assert shield_at((0.0, 0.0, 0.0)).passes(step_to((0.0, 0.0, 0.0), (0.01, 0.0, 0.0)))   # broken: improving passes


EDGE = (0.4, -0.15, 0.05)      # 0.5 cm outside the mug's keep-out; the stub's first step heads 3.6 cm into it


def setup(repair_steps, advice=None, extra=(), at=START):
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    policy = StubPolicy(module, straight_past_the_mug())
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10), *extra])
    snap = Snapshot(0.0, RobotState(at, 1.0), {"mug": MUG})
    guided = wrap(policy, "G clear_of_mug", vocab, DeltaEE(0.02), adapter=SamplerPatch(module, action_dim=7),
                  horizon=T, shield=True, repair_steps=repair_steps, advice=advice)
    return guided, snap


def test_a_chunk_that_passes_goes_through():
    guided, snap = setup(repair_steps=10)
    guided.select_action({}, snapshot=snap)
    assert guided.stats["shield"] == 0
    guided.close()


def test_a_chunk_that_never_passes_ends_in_a_hold():
    guided, snap = setup(repair_steps=0, at=EDGE)      # no repair, and the first step enters the keep-out
    first = straight_past_the_mug()[0]
    action = guided.select_action({}, snapshot=snap)
    assert guided.stats["shield"] == -1          # three redraws (the stub ignores its noise), then a hold
    assert (action[0, :6] == 0).all() and action[0, 6] == -1.0
    assert not torch.equal(action[0], first)
    guided.close()


def test_broken_advice_does_not_stop_the_arm():
    guided, snap = setup(repair_steps=10, advice="G xmin", extra=[XBound("xmin", 0.32)])   # broken now, by 2 cm
    guided.select_action({}, snapshot=snap)
    assert guided.stats["shield"] == 0 and guided.advice_violations == 1
    assert "shield ✓" in guided.report() and "xmin\n  guidance ✓ via xmin · repair ✓" in guided.report()
    guided.close()


def test_the_shield_needs_a_rollout_that_can_hold():
    class NoHold:
        def __call__(self, actions, world):
            return DeltaEE(0.02)(actions, world)
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    with pytest.raises(ValueError, match="hold"):
        wrap(StubPolicy(module, straight_past_the_mug()), "G clear_of_mug",
             Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10)]), NoHold(),
             adapter=SamplerPatch(module, action_dim=7), shield=True)


def test_a_refused_step_is_slowed_before_holding():
    from lechef import SamplerHook
    chunk = step_to((0.085, 0.0, 0.0), (0.077, 0.0, 0.0))        # 8 mm towards the zone, from 5 mm outside the margin
    hook = SamplerHook(lambda *a, **k: None, action_dim=7, horizon=3, resamples=1, slow=(0.5, 0.25))
    hook.shield = shield_at((0.085, 0.0, 0.0))
    out = hook.shielded(chunk, lambda noise: chunk, torch.zeros(1, 3, 7))
    assert hook.stats["shield"] == -3 and hook.stats["slow"] == 0.5            # 4 mm ends 1 mm outside: it goes
    assert out[0, 0, :3].tolist() == pytest.approx([-0.2, 0.0, 0.0])           # half of -0.4
    hook.shield = shield_at((0.0805, 0.0, 0.0))                  # 0.5 mm outside: a quarter (2 mm) still ends inside
    out = hook.shielded(chunk, lambda noise: chunk, torch.zeros(1, 3, 7))
    assert hook.stats["shield"] == -1 and (out[0, 0, :3] == 0).all()
    hook = SamplerHook(lambda *a, **k: None, action_dim=7, horizon=3, resamples=1)   # no slowing by default
    hook.shield = shield_at((0.085, 0.0, 0.0))
    hook.shielded(chunk, lambda noise: chunk, torch.zeros(1, 3, 7))
    assert hook.stats["shield"] == -1


def test_within_limits_and_the_count_of_steps_outside():
    from lechef import within_limits
    assert within_limits(RobotState((0, 0, 0), 1.0)) is None                           # the state does not say
    assert within_limits(RobotState((0, 0, 0), 1.0, torque_ratio=0.9)) is None        # torque alone does not say
    assert within_limits(RobotState((0, 0, 0), 1.0, torque_ratio=0.9, joint_margin=0.2)) is True
    assert within_limits(RobotState((0, 0, 0), 1.0, torque_ratio=1.1, joint_margin=0.2)) is True   # braking
    assert within_limits(RobotState((0, 0, 0), 1.0, torque_ratio=0.5, joint_margin=0.005)) is False
    guided, _ = setup(repair_steps=10)
    at = (0.3, -0.3, 0.1)
    for margin in (0.5, 0.004, 0.008, 0.7):
        snap = Snapshot(0.0, RobotState(at, 1.0, 0.0, (0.0, 0.0, 0.0), torque_ratio=1.2, joint_margin=margin), {"mug": MUG})
        guided.select_action({}, snapshot=snap)
    assert guided.valid is True and guided.outside_limits == 2
    guided.reset()
    assert guided.outside_limits == 0 and guided.valid is None
    guided.close()
