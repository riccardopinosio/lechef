import pytest
import torch

from lechef import (
    ChunkLoss, ClearOf, DeltaEE, Monitor, RobotState, Snapshot, SpeedLimit, Vocabulary,
    guided_sample, repair,
)

from .test_guidance import MUG, line, vocabulary, world

T = 20
START = (0.3, -0.3, 0.1)


def stub_policy(target):
    """The exact velocity field of a policy that always outputs ``target``:
    x_t = t * noise + (1 - t) * target, so velocity = (x_t - target) / t."""
    return lambda x, t: (x - target) / t


def straight_past_the_mug():
    """Delta actions (scale 0.02 m) that carry the arm in a line past the mug; gripper open."""
    path = line(START, (0.7, 0.3, 0.1), T + 1)
    actions = torch.zeros(T, 7)
    actions[:, :3] = (path[1:] - path[:-1]) / 0.02
    actions[:, 6] = -1.0
    return actions


def chunk_loss(spec="G clear_of_mug & F in_bin", **kw):
    vocab = vocabulary()
    return ChunkLoss(vocab.parse(spec), vocab, DeltaEE(0.02), world(ee=START), T, **kw)


def test_rollout_integrates_deltas_from_the_current_position():
    ee, grip = DeltaEE(0.02)(straight_past_the_mug(), world(ee=START))
    assert ee.shape == (T, 3) and grip.shape == (T,)
    assert ee[-1].tolist() == pytest.approx([0.7, 0.3, 0.1], abs=1e-5)
    assert (grip == 1).all()


def test_rollout_scale_can_be_fitted_from_recorded_steps():
    torch.manual_seed(0)
    actions = torch.randn(200, 7)
    true = torch.tensor([0.011, 0.012, 0.008])
    ee = torch.cat([torch.zeros(1, 3), torch.cumsum(actions[:, :3] * true, 0)])
    ee[1:] += 1e-4 * torch.randn(200, 3)
    fitted = DeltaEE.fit(actions, ee)
    assert torch.tensor(fitted.scale).tolist() == pytest.approx(true.tolist(), abs=1e-4)


def test_unguided_sampling_returns_the_policy_output():
    target = straight_past_the_mug()
    out = guided_sample(stub_policy(target), torch.randn(T, 7))
    assert torch.allclose(out, target, atol=1e-5)


def test_guided_sampling_clears_the_mug_and_stays_close():
    torch.manual_seed(0)
    target = straight_past_the_mug()
    loss = chunk_loss()
    assert loss(target).item() > 0.1                       # the policy's chunk breaks the rule
    out = guided_sample(stub_policy(target), torch.randn(T, 7), loss.repair)
    assert loss(out).item() == 0
    assert 0 <= loss.last.value.item() < 0.01              # meets the 1 cm target, without overshoot
    ee, _ = DeltaEE(0.02)(out, world(ee=START))
    ee0, _ = DeltaEE(0.02)(target, world(ee=START))
    moved = (ee - ee0).norm(dim=-1)
    assert 0.05 < moved.max().item() < 0.20                # a detour ...
    assert moved[0].item() < 0.03 and moved[-1].item() < 0.03   # ... that leaves and rejoins the path
    assert torch.allclose(out[:, 3:], target[:, 3:], atol=1e-5)  # rotation and gripper untouched


def test_repairing_actions_directly_shifts_the_rest_of_the_path():
    torch.manual_seed(0)
    target = straight_past_the_mug()
    loss = chunk_loss()
    out = guided_sample(stub_policy(target), torch.randn(T, 7), lambda a: repair(a, loss))
    assert loss(out).item() == 0
    ee, _ = DeltaEE(0.02)(out, world(ee=START))
    ee0, _ = DeltaEE(0.02)(target, world(ee=START))
    assert (ee - ee0).norm(dim=-1)[-1].item() > 0.05       # the end point has moved: no return


def test_a_chunk_that_breaks_no_rule_is_untouched():
    torch.manual_seed(0)
    target = torch.zeros(T, 7)
    target[:, 2] = 0.5                                     # straight up, away from the mug
    noise = torch.randn(T, 7)
    plain = guided_sample(stub_policy(target), noise)
    guided = guided_sample(stub_policy(target), noise, chunk_loss().repair)
    assert torch.allclose(plain, guided, atol=1e-6)


def test_guidance_follows_the_monitor_state():
    vocab = vocabulary()
    spec = vocab.parse("G clear_of_mug & G (holding -> closed)")
    m = Monitor(spec)
    m.step(vocab.observe(world(ee=START)))
    target = straight_past_the_mug()                       # gripper commanded open throughout
    target[:, :3] = 0                                      # and the arm stays put, far from the mug
    for holding in (False, True):
        w = world(ee=START, holding=holding)
        loss = ChunkLoss(m.state, vocab, DeltaEE(0.02), w, T)
        out = guided_sample(stub_policy(target), torch.randn(T, 7), loss.repair)
        closing = (out[:, 6] > 0.5).all().item()
        assert closing == holding                          # the rule bites only while holding
        assert loss(out).item() == 0


def test_batched_sampling():
    torch.manual_seed(0)
    target = straight_past_the_mug()
    loss = chunk_loss()
    out = guided_sample(stub_policy(target), torch.randn(3, T, 7), loss.repair)
    assert out.shape == (3, T, 7)
    assert (loss(out) == 0).all()


def test_repair_is_the_minimum_norm_fix_for_one_linear_constraint():
    a = torch.zeros(1, 2)
    loss = lambda x: torch.relu(1.0 - (3 * x[..., 0, 0] + 4 * x[..., 0, 1]))   # 3x + 4y >= 1
    fixed = repair(a, loss, steps=1, tighten=0)
    assert fixed[0].tolist() == pytest.approx([3 / 25, 4 / 25])               # the closest point on the line


def test_chunk_loss_knows_when_guidance_has_nothing_to_do():
    assert chunk_loss("F in_bin").active is False
    assert chunk_loss().active is True


def test_repair_shortens_an_overshooting_step():
    a = torch.zeros(1, 1)
    loss = lambda x: torch.relu(1.0 - x[..., 0, 0]) ** 0.5       # the linearisation overshoots
    loose = repair(a, loss, steps=20, tighten=0)
    tight = repair(a, loss, steps=20, tighten=8)
    assert loss(tight).item() == 0
    assert 1.0 <= tight.item() <= loose.item()
    assert tight.item() < 1.0 + 0.02 * max(loose.item() - 1.0, 1.0)


def test_rollout_inverse_round_trip():
    target = straight_past_the_mug()
    r, w = DeltaEE(0.02), world(ee=START)
    ee, grip = r(target, w)
    assert torch.allclose(r.inverse(ee, grip, target, w), target, atol=1e-5)
    double = DeltaEE(0.02, unnormalize=lambda a: a * 2, normalize=lambda a: a / 2)
    ee, grip = double(target, w)
    assert torch.allclose(double.inverse(ee, grip, target, w), target, atol=1e-5)


# --- a speed limit as one more rule ------------------------------------------------

CAP = 0.04   # metres per step: what one unit of action moves the arm


def capped(spec, start=START, **kw):
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10), SpeedLimit("slow", CAP, dt=0.05)])
    w = world(ee=start)
    return ChunkLoss(vocab.parse(spec), vocab, DeltaEE(CAP), w, T, **kw), w


def through_the_mug(start=START, end=(0.7, 0.3, 0.1)):
    path = line(start, end, T + 1)
    actions = torch.zeros(T, 7)
    actions[:, :3] = (path[1:] - path[:-1]) / CAP
    return actions


def longest_step(actions):
    return (actions[:, :3] * CAP).norm(dim=-1).max().item()


def test_speed_limit_margins():
    slow = SpeedLimit("slow", CAP, dt=0.05)
    ee = torch.tensor([[0.03, 0.0, 0.0], [0.03, 0.05, 0.0]])            # steps of 3 cm, then 5 cm
    w = Snapshot(0.0, RobotState((0.0, 0.0, 0.0), 1.0))
    assert slow.margin_tensor(ee, torch.ones(2), w).tolist() == pytest.approx([0.01, -0.01], abs=1e-6)
    assert slow.margin(w) is None                                        # no velocity: unknown
    moving = Snapshot(0.0, RobotState((0.0, 0.0, 0.0), 1.0, ee_velocity=(0.6, 0.0, 0.0)))
    assert slow.margin(moving) == pytest.approx(CAP - 0.03)
    still = torch.zeros(3, 3, requires_grad=True)                        # the gradient is finite at rest
    slow.margin_tensor(still, torch.ones(3), w).sum().backward()
    assert torch.isfinite(still.grad).all()


def test_without_a_speed_rule_the_detour_exceeds_what_the_controller_accepts():
    torch.manual_seed(0)
    target = through_the_mug()
    assert longest_step(target) < CAP                                    # the policy's chunk is executable
    loss, _ = capped("G clear_of_mug")
    out = guided_sample(stub_policy(target), torch.randn(T, 7), loss.repair)
    assert loss(out).item() == 0
    assert longest_step(out) > 1.2 * CAP


def test_speed_rule_keeps_the_detour_executable():
    torch.manual_seed(0)
    target = through_the_mug()
    loss, w = capped("G clear_of_mug & G slow")
    out = guided_sample(stub_policy(target), torch.randn(T, 7), loss.repair)
    assert loss(out).item() == 0
    assert longest_step(out) <= CAP + 1e-4
    assert out[:, :3].abs().max().item() <= 1 + 1e-3                     # nothing for the controller to clip
    mug_only, _ = capped("G clear_of_mug")
    assert mug_only(out).item() == 0
    # The detour costs time: the chunk ends short of where the policy's would have.
    ee, _ = DeltaEE(CAP)(out, w)
    ee0, _ = DeltaEE(CAP)(target, w)
    assert (ee[-1] - ee0[-1]).norm().item() > 0.05


def test_speed_rule_leaves_a_legal_chunk_alone():
    torch.manual_seed(0)
    target = through_the_mug(end=(0.3, 0.3, 0.4))                        # away from the mug, within the cap
    noise = torch.randn(T, 7)
    loss, _ = capped("G clear_of_mug & G slow")
    assert torch.allclose(guided_sample(stub_policy(target), noise, loss.repair),
                          guided_sample(stub_policy(target), noise), atol=1e-6)


def test_when_no_executable_chunk_exists_the_loss_says_so():
    torch.manual_seed(0)
    start = (MUG.position[0] + 0.10, MUG.position[1], MUG.position[2])   # 8 cm inside the forbidden zone
    target = through_the_mug(start=start, end=start)                     # the policy stays put
    loss, _ = capped("G clear_of_mug & G slow", start=start)
    out = guided_sample(stub_policy(target), torch.randn(T, 7), loss.repair)
    assert loss(out).item() > 0.01                                       # one step cannot get it out
