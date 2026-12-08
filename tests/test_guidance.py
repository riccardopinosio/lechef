import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from lechef import (
    BIG, Above, ClearOf, Flag, GripperClosed, Monitor, ObjectState, RobotState, Snapshot,
    Vocabulary, objective, parse, robustness, route,
)
from lechef.enforcement.guidance import _shape
from lechef.language.formula import atom

from .strategies import NAMES, formulas, signals
from .test_robustness import tensors

MUG = ObjectState("mug", (0.5, 0.0, 0.05), extent=(0.04, 0.04, 0.05))
BIN = ObjectState("bin", (0.1, 0.35, 0.0))


def vocabulary(**kw):
    return Vocabulary([
        ClearOf("clear_of_mug", "mug", distance=0.10),
        Above("above_bin", "ee", "bin", xy_tolerance=0.08, min_height=0.10),
        GripperClosed("closed"),
        Flag("holding", "throughout"),
        Flag("dropped"), Flag("grasped"), Flag("in_bin"), Flag("release"),
    ], **kw)


def world(ee=(0.3, -0.3, 0.2), holding=False, mug=MUG):
    objects = {"bin": BIN} | ({"mug": mug} if mug else {})
    flags = {"holding": holding, "dropped": False, "grasped": False, "in_bin": False, "release": False}
    return Snapshot(0.0, RobotState(ee, 1.0), objects, flags)


def line(start, end, T=20):
    a = torch.linspace(0, 1, T).unsqueeze(-1)
    return torch.tensor(start) + a * (torch.tensor(end) - torch.tensor(start))


# --- robustness of a prefix ---------------------------------------------------

@settings(max_examples=300)
@given(formulas, signals(min_len=2), st.data())
def test_future_bounds_hold_for_every_continuation(f, sig, data):
    T = len(sig["p"])
    k = data.draw(st.integers(1, T - 1))
    prefix = {n: v[:k] for n, v in sig.items()}
    full = robustness(f, tensors(sig))[:k]
    best = robustness(f, tensors(prefix), future="best")
    worst = robustness(f, tensors(prefix), future="worst")
    assert (worst <= full + 1e-9).all() and (full <= best + 1e-9).all()


def test_future_best_by_operator():
    x = {"p": torch.tensor([0.3, 0.1, 0.4]), "q": torch.tensor([-0.5, -0.2, -0.3])}

    def best(text):
        return robustness(parse(text), x, future="best")[0].item()

    assert best("G p") == pytest.approx(0.1)            # checked on what is inside
    assert best("F q") == BIG                           # still time
    assert best("F[0,2] q") == pytest.approx(-0.2)      # the deadline is inside
    assert best("F[0,3] q") == BIG
    assert best("p U q") == pytest.approx(0.1)          # q may come later; p held so far
    assert best("p U[0,2] q") == pytest.approx(-0.2)
    assert best("!F p") == pytest.approx(-0.4)          # = G !p
    assert best("!G q") == BIG                          # = F !q, a goal
    assert robustness(parse("G p"), x, future="worst")[0].item() == -BIG


def test_future_must_be_valid():
    with pytest.raises(ValueError, match="future"):
        robustness(parse("p"), {"p": torch.zeros(2)}, future="maybe")


def _loop_until(left, right, lo, hi, smooth):
    """The previous implementation: explicit loops."""
    def mx(x):
        return x.amax(-1) if smooth is None else smooth * torch.logsumexp(x / smooth, -1)
    T = left.shape[-1]
    hi_ = T - 1 if hi is None else hi
    out = []
    for t in range(T):
        cands = []
        for s in range(t + lo, min(t + hi_, T - 1) + 1):
            if s > t:
                cands.append(-mx(-torch.stack([right[s], -mx(-left[t:s])])))
            else:
                cands.append(right[s])
        out.append(mx(torch.stack(cands)) if cands else torch.tensor(-BIG, dtype=left.dtype))
    return torch.stack(out)


@settings(max_examples=100)
@given(signals(), st.integers(0, 2), st.one_of(st.none(), st.integers(2, 5)),
       st.sampled_from([None, 0.1, 1.0]))
def test_vectorised_until_matches_the_loop(sig, lo, hi, smooth):
    x = tensors(sig)
    f = parse(f"p U[{lo},{'inf' if hi is None else hi}] q")
    got = robustness(f, x, smooth=smooth)
    want = _loop_until(x["p"], x["q"], lo, hi, smooth)
    assert torch.allclose(got, want, atol=1e-4)


def test_undeclared_atom_with_gradients_is_an_error():
    x = torch.zeros(3, requires_grad=True)
    with pytest.raises(ValueError, match="undeclared"):
        robustness(parse("G p"), {"p": x})
    robustness(parse("G p"), {"p": x.detach()})


# --- routing --------------------------------------------------------------------

SPEC = """
G clear_of_mug
& F[0,60] in_bin
& G (dropped -> F grasped)
& G (holding -> (closed U above_bin))
"""


def test_route_splits_the_initial_state():
    vocab = vocabulary()
    r = route(vocab.parse(SPEC), vocab, horizon=20)
    assert str(r.guidance) == "G (!holding | closed U above_bin) & G clear_of_mug"
    assert [str(g) for g in r.goals] == ["in_bin within 60 steps"]
    assert [str(w) for w in r.watched] == ["G (!dropped | F grasped)"]


def test_route_follows_the_monitor():
    vocab = vocabulary()
    m = Monitor(vocab.parse(SPEC))
    obs = dict(clear_of_mug=True, in_bin=False, dropped=False, grasped=False,
               holding=False, closed=False, above_bin=False)
    m.step(obs)
    m.step(obs | dict(holding=True, closed=True))          # picked up: the until is now owed
    r = route(m.state, vocab, horizon=20)
    assert "closed U above_bin" in [str(c.formula) for c in r.clauses if c.guidance]
    assert "above_bin, keeping closed" in [str(g) for g in r.goals]
    m.step(obs | dict(dropped=True, closed=True))          # the cube slipped out: a regrasp is owed
    r = route(m.state, vocab, horizon=20)
    assert "grasped" in [str(g) for g in r.goals]


def test_deadline_inside_the_chunk_goes_to_guidance():
    vocab = vocabulary()
    spec = vocab.parse("F[0,10] above_bin & F[0,40] above_bin & F[0,10] in_bin")
    r = route(spec, vocab, horizon=20)
    assert str(r.guidance) == "F[0,10] above_bin"          # the arm can meet it, and must in this chunk
    assert len(r.goals) == 3                               # all three are still goals for the task level


def test_rules_the_arm_cannot_affect_are_not_guidance():
    vocab = vocabulary()
    r = route(vocab.parse("!release U above_bin"), vocab, horizon=20)
    assert not r.clauses[0].guidance                       # no release in a frozen world: nothing to push
    assert [str(g) for g in r.goals] == ["above_bin, keeping !release"]


@settings(max_examples=400)
@given(formulas, st.integers(1, 6), st.data())
def test_static_shape_agrees_with_the_chunk_robustness(f, T, data):
    kinds = {n: data.draw(st.sampled_from(["arm", "state", "event"])) for n in NAMES}
    sig = {}
    for n in NAMES:
        if kinds[n] == "arm":
            sig[n] = torch.tensor(data.draw(st.lists(st.floats(-5, 5), min_size=T, max_size=T)),
                                  dtype=torch.float64)
        else:
            on = kinds[n] == "state" and data.draw(st.booleans())
            sig[n] = torch.full((T,), BIG if on else -BIG, dtype=torch.float64)
    value = robustness(f, sig, future="best", horizon=T)[0].item()
    shape = _shape(f, 1, 0, 0, T, kinds)
    if shape == "hi":
        assert value >= BIG / 2
    if shape == "lo":
        assert value <= -BIG / 2


# --- the objective ----------------------------------------------------------------

def test_objective_pushes_the_chunk_away_from_the_mug():
    vocab = vocabulary()
    r = route(vocab.parse("G clear_of_mug & F in_bin"), vocab, horizon=20)
    ee = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1)).requires_grad_()   # straight past the mug
    grip = torch.ones(20)
    w = world()
    obj = objective(r, vocab, ee, grip, w)
    assert obj.value.item() < 0 and obj.loss.item() == pytest.approx(-obj.value.item())
    for _ in range(200):                                   # plain gradient descent on the loss
        obj = objective(r, vocab, ee, grip, w, margin=0.02)
        if obj.loss.item() == 0:
            break
        (g,) = torch.autograd.grad(obj.loss, ee)
        ee = (ee - 0.02 * g / g.norm()).detach().requires_grad_()
    assert obj.value.item() >= 0                           # the 2 cm target is met
    assert objective(r, vocab, ee, grip, w).value.item() >= 0.02
    assert objective(r, vocab, ee, grip, w).loss.item() == 0


def test_satisfied_rule_is_never_reported_violated_and_gives_no_gradient():
    vocab = vocabulary()
    r = route(vocab.parse("G clear_of_mug"), vocab, horizon=40)
    # 40 steps, every one 5 cm clear: the soft minimum alone would read negative.
    ee = torch.tensor([[0.5 + 0.2255, 0.0, 0.05]]).repeat(40, 1).requires_grad_()
    hard = objective(r, vocab, ee, torch.ones(40), world(), smooth=0.1)
    assert hard.value.item() == pytest.approx(0.05, abs=1e-3)
    assert hard.loss.item() == 0
    (g,) = torch.autograd.grad(hard.loss, ee, allow_unused=True)
    assert g is None or g.abs().sum().item() == 0
    sig = vocab.chunk_signals(r.guidance, ee, torch.ones(40), world())
    assert robustness(r.guidance, sig, smooth=0.1, future="best")[0].item() < 0   # the old trap


def test_only_violated_clauses_get_gradient():
    vocab = vocabulary()
    r = route(vocab.parse("G clear_of_mug & G closed"), vocab, horizon=20)
    ee = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1)).requires_grad_()     # violates the mug rule
    grip = torch.full((20,), 0.02, requires_grad=True)               # closed by 0.08: satisfied
    obj = objective(r, vocab, ee, grip, world())
    g_ee, g_grip = torch.autograd.grad(obj.loss, (ee, grip), allow_unused=True)
    assert g_ee.abs().sum().item() > 0
    assert g_grip is None or g_grip.abs().sum().item() == 0


def test_state_switches_a_rule_on():
    vocab = vocabulary()
    r = route(vocab.parse("G (holding -> closed)"), vocab, horizon=20)
    ee, grip = line((0.3, -0.3, 0.2), (0.3, 0.0, 0.2)), torch.ones(20)   # gripper open
    assert objective(r, vocab, ee, grip, world(holding=False)).loss.item() == 0
    assert objective(r, vocab, ee, grip, world(holding=True)).loss.item() == pytest.approx(0.9)


def test_until_asks_the_left_side_to_hold_so_far():
    vocab = vocabulary()
    r = route(vocab.parse("closed U above_bin"), vocab, horizon=20)
    ee = line((0.3, -0.3, 0.2), (0.3, 0.0, 0.2))                         # not at the bin yet
    assert objective(r, vocab, ee, torch.zeros(20), world()).loss.item() == 0
    opening_early = torch.cat([torch.zeros(10), torch.ones(10)])
    assert objective(r, vocab, ee, opening_early, world()).loss.item() > 0
    to_bin = line((0.3, 0.0, 0.2), (0.1, 0.35, 0.2))                     # reaches the bin, then opens
    assert objective(r, vocab, to_bin, torch.cat([torch.zeros(19), torch.ones(1)]), world()).loss.item() == 0


def test_unperceived_object_skips_the_clause():
    vocab = vocabulary()
    r = route(vocab.parse("G clear_of_mug & G closed"), vocab, horizon=20)
    ee = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1))
    obj = objective(r, vocab, ee, torch.zeros(20), world(mug=None))
    assert [str(f) for f in obj.skipped] == ["G clear_of_mug"]
    assert obj.loss.item() == 0


def test_blocked_clause_does_not_hide_the_others():
    vocab = vocabulary()
    # holding is false and cannot change inside a chunk, so the first rule is lost whatever the arm does.
    r = route(vocab.parse("G (holding & closed) & G clear_of_mug"), vocab, horizon=20)
    ee = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1)).requires_grad_()
    obj = objective(r, vocab, ee, torch.zeros(20), world())
    assert [str(f) for f in obj.blocked] == ["G (closed & holding)"]
    assert -1 < obj.value.item() < 0                                    # the mug rule still drives the loss
    (g,) = torch.autograd.grad(obj.loss, ee)
    assert g.abs().sum().item() > 0


def test_batched_chunks_and_band():
    vocab = vocabulary(v_max=0.3, dt=0.1)
    r = route(vocab.parse("G clear_of_mug"), vocab, horizon=20)
    far = line((0.3, -0.3, 0.3), (0.3, 0.3, 0.3))
    near = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1))
    obj = objective(r, vocab, torch.stack([far, near]), torch.ones(2, 20), world())
    assert obj.loss.shape == (2,)
    assert obj.loss[0].item() == 0 and obj.loss[1].item() > 0
    plain = objective(route(vocabulary().parse("G clear_of_mug"), vocabulary(), 20),
                      vocabulary(), near, torch.ones(20), world())
    assert obj.value[1].item() == pytest.approx(plain.value.item() - 0.03)   # v_max * dt off the margin


def test_horizon_mismatch():
    vocab = vocabulary()
    r = route(vocab.parse("G clear_of_mug"), vocab, horizon=20)
    with pytest.raises(ValueError, match="steps"):
        objective(r, vocab, torch.zeros(10, 3), torch.zeros(10), world())
