"""The library's policy wrapper, advice predicate and calibration, on stubs (no LeRobot)."""

import types

import numpy as np
import pytest
import torch

from lechef import (
    ClearOf, DeltaEE, Funnel, ObjectState, RobotState, SamplerHook, SamplerPatch, Snapshot,
    Vocabulary, WithObjects, sphere, wrap,
)
from lechef.records.calibration import fit, load, open_loop_error, save, steps
from lechef.enforcement.flow import guided_sample

from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG

PAD = 10            # the policy pads its chunks wider than the real action dimension, as SmolVLA does


def euler(denoise_fn, noise, num_steps=None, **kwargs):
    """The policy's own sampler (LeRobot's convention: noise at t = 1)."""
    x, n = noise, num_steps
    for i in range(n):
        t = torch.full((x.shape[0],), 1.0 - i / n)
        x = x - denoise_fn(x, t) / n
    return x


class StubPolicy:
    """A 'policy' whose velocity field always leads to ``target``, sampled
    through the module-level integrator, the way LeRobot's policies do."""

    def __init__(self, module, target):
        self.module, self.target, self.resets = module, target, 0
        padded = torch.zeros(1, T, PAD)
        padded[0, :, :7] = target
        self.padded = padded

    def reset(self):
        self.resets += 1

    def select_action(self, batch):
        denoise = lambda x, t: (x - self.padded) / t[:, None, None]
        chunk = self.module.euler_integrate(denoise, torch.randn(1, T, PAD), 10)
        return chunk[0, :, :7]


def setup(enabled=True, rules="G clear_of_mug"):
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    target = straight_past_the_mug()
    policy = StubPolicy(module, target)
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10)])
    rollout = DeltaEE(0.02)
    snap = Snapshot(0.0, RobotState(START, 1.0), {"mug": MUG})
    guided = wrap(policy, rules, vocab, rollout, adapter=SamplerPatch(module, action_dim=7),
                  horizon=T, enabled=enabled)
    return guided, module, policy, rollout, snap, vocab


@pytest.mark.parametrize("executed, shield, outcome", [
    (1, True, None), (None, True, None),                    # one action a chunk, or a policy that does not say
    (5, False, "warns"), (5, True, "warns"),                # several: guided, but only the first is checked
    (T + 1, False, "refused"),                              # past the horizon: neither guided nor checked
])
def test_wrap_looks_at_how_many_actions_of_a_chunk_the_policy_executes(executed, shield, outcome):
    from lechef import UncheckedActions
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    policy = StubPolicy(module, straight_past_the_mug())
    if executed is not None:
        policy.config = types.SimpleNamespace(n_action_steps=executed)
    make = lambda **kw: wrap(policy, "G clear_of_mug", Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10)]),   # noqa: E731
                             DeltaEE(0.02), adapter=SamplerPatch(module, action_dim=7), horizon=T, shield=shield, **kw)
    if outcome == "refused":
        with pytest.raises(ValueError, match="neither guided nor checked"):
            make()
        make(enabled=False).close()                         # enabled=False measures; nothing is enforced, nothing refused
        return
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make().close()
    said = [str(w.message) for w in caught if issubclass(w.category, UncheckedActions)]
    assert len(said) == (1 if outcome == "warns" else 0)
    if said:
        assert ("the shield checks only the first" in said[0]) == shield


def test_wrap_installs_a_hook_and_close_restores_the_sampler():
    guided, module, *_ = setup()
    assert isinstance(module.euler_integrate, SamplerHook)
    guided.close()
    assert module.euler_integrate is euler


def test_unguided_wrapper_returns_the_policy_chunk_unchanged():
    guided, module, policy, rollout, snap, _ = setup(enabled=False)
    torch.manual_seed(0)
    out = guided.select_action({}, snapshot=snap)
    assert torch.allclose(out, policy.target, atol=1e-5)
    assert guided.stats == {"guided": False}
    guided.close()


def test_guided_wrapper_keeps_the_rule_and_leaves_padding_alone():
    guided, module, policy, rollout, snap, vocab = setup()
    torch.manual_seed(0)
    out = guided.select_action({}, snapshot=snap)
    assert guided.stats["guided"] and guided.stats["loss_after"] == 0
    ee, _ = rollout(out, snap)
    clearance = (ee - torch.tensor(MUG.position)).norm(dim=-1) - MUG.radius - 0.10
    assert clearance.min() > -1e-4
    assert guided.hook.loss is None                  # nothing left behind for the next policy call
    guided.close()


def test_a_broken_rule_is_counted_and_enforcement_restarts():
    guided, module, policy, rollout, snap, _ = setup()
    inside = Snapshot(0.0, RobotState(MUG.position, 1.0), {"mug": MUG})
    guided.select_action({}, snapshot=inside)
    assert guided.violations == 1
    guided.reset()
    assert guided.violations == 0 and policy.resets == 1
    guided.close()


def test_hook_check_compares_with_the_original_sampler():
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    hook = SamplerPatch(module, action_dim=7).install(horizon=T, check=True)
    target = straight_past_the_mug()
    hook.loss = types.SimpleNamespace(active=True, repair=lambda a: a, __call__=None)
    hook.head_loss = lambda chunk: 0.0
    padded = torch.zeros(1, T, PAD)
    padded[0, :, :7] = target
    module.euler_integrate(lambda x, t: (x - padded) / t[:, None, None], torch.randn(1, T, PAD), 10)
    assert hook.check is False                       # checked once, and passed


def test_installing_twice_on_one_module_is_refused():
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    SamplerPatch(module, action_dim=7).install()
    with pytest.raises(RuntimeError):
        SamplerPatch(module, action_dim=7).install()


# --- advice: the approach funnel ---------------------------------------------

PLATE = ObjectState("plate", (0.0, 0.0, 0.90), extent=(0.08, 0.08, 0.01))


def funnel_world(bowl, opening=0.1, hand=None):
    hand = hand or (bowl[0], bowl[1], bowl[2] + 0.05)
    return Snapshot(0.0, RobotState(hand, opening), {"bowl": ObjectState("bowl", bowl), "plate": PLATE})


def test_funnel_is_inactive_when_nothing_is_held():
    f = Funnel("funnel", "bowl", "plate")
    assert f.margin(funnel_world((0.05, 0.0, 0.91), opening=0.9)) == 1.0


def test_funnel_forbids_a_low_off_centre_approach_and_allows_a_centred_one():
    f = Funnel("funnel", "bowl", "plate")
    assert f.margin(funnel_world((0.06, 0.0, 0.92))) < 0       # 6 cm out, 2 cm up: below the cone
    assert f.margin(funnel_world((0.06, 0.0, 1.00))) > 0       # 6 cm out, 10 cm up: above it
    assert f.margin(funnel_world((0.01, 0.0, 0.925))) > 0      # centred, at rest height


def test_funnel_gradient_points_up_and_inwards():
    f = Funnel("funnel", "bowl", "plate")
    w = funnel_world((0.06, 0.0, 0.92))
    ee = torch.tensor([[0.06, 0.0, 0.97]], requires_grad=True)   # the hand, 5 cm above the bowl
    f.margin_tensor(ee, torch.ones(1), w).sum().backward()
    g = ee.grad[0]
    assert g[2] > 0 and g[0] < 0                     # raising the margin: go up, and towards the centre


# --- world helpers -----------------------------------------------------------

def test_sphere_has_the_given_radius_and_with_objects_adds_it():
    zone = sphere("zone", (0.1, 0.2, 1.0), 0.03)
    assert zone.radius == pytest.approx(0.03)
    source = types.SimpleNamespace(snapshot=lambda: Snapshot(0.0, RobotState(START, 1.0), {"mug": MUG}))
    snap = WithObjects(source, zone).snapshot()
    assert set(snap.objects) == {"mug", "zone"}


# --- calibration -------------------------------------------------------------

def recording(path, scale, after_only=False, n=3, length=80, seed=0):
    rng = np.random.default_rng(seed)
    data = {"n_episodes": n}
    for i in range(n):
        a = rng.normal(size=(length, 7))
        p = np.concatenate([[[0.0, 0.0, 1.0]], 1.0 * np.cumsum(a[:, :3] * scale, axis=0) + [0, 0, 1.0]])
        data[f"ep{i}_action"] = a
        if after_only:
            data[f"ep{i}_ee"] = p[1:]
        else:
            data[f"ep{i}_ee"], data[f"ep{i}_ee_next"] = p[:-1], p[1:]
    np.savez(path, **data)
    return path


@pytest.mark.parametrize("after_only", [False, True])
def test_calibration_recovers_the_scale(tmp_path, after_only):
    scale = np.array([0.0106, 0.0125, 0.0106])
    eps = steps(recording(tmp_path / "r.npz", scale, after_only))
    assert np.allclose(fit(eps), scale, atol=1e-9)
    assert open_loop_error(eps, scale)[15] < 1e-9


def test_calibration_file_round_trip(tmp_path):
    save(tmp_path / "c.json", [0.01, 0.02, 0.03], episodes=4)
    data = load(tmp_path / "c.json")
    assert data["scale"] == [0.01, 0.02, 0.03] and data["episodes"] == 4
