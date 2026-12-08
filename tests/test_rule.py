"""The rule ``c => b``: classical in truth and in value, and steered only through its body."""
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from lechef import ClearOf, SpeedLimit, Vocabulary, atom, implies, objective, parse, robustness, route, rule
from lechef.world.state import ObjectState, RobotState, Snapshot

floats = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False).filter(lambda x: abs(x) > 1e-6)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(floats, floats), min_size=1, max_size=6))
def test_the_sign_is_the_material_conditional_s(pairs):
    sig = {"a": torch.tensor([p[0] for p in pairs]), "b": torch.tensor([p[1] for p in pairs])}
    for text in ("a => b", "G (a => b)"):
        exact = robustness(parse(text), sig)
        steer = robustness(parse(text), sig, steer=True)
        assert torch.equal(exact, robustness(parse(text.replace("=>", "->")), sig))
        assert torch.equal(torch.sign(steer), torch.sign(exact))


@pytest.mark.parametrize("c, b", [(0.30, -0.40), (0.01, -0.70), (0.50, -0.01), (0.20, 0.30), (-0.20, -0.40)])
def test_no_gradient_reaches_the_condition_and_a_violated_rule_always_moves_its_body(c, b):
    a_sig, b_sig = torch.tensor([c], requires_grad=True), torch.tensor([b], requires_grad=True)
    sig = {"a": a_sig, "b": b_sig}
    a, b_ = atom("a", "throughout", True), atom("b", "throughout", True)
    steer = robustness(rule(a, b_), sig, steer=True, smooth=0.05)
    ga, gb = torch.autograd.grad(steer.sum(), (a_sig, b_sig), allow_unused=True)
    assert ga is None or float(ga.abs().sum()) == 0.0                 # the condition is read, never steered
    if c > 0 and b < 0:                                               # violated: the body alone carries the repair,
        assert float(gb) == pytest.approx(1.0)                        # also when -rho(c) > rho(b) (0.01, -0.70)
    material = robustness(implies(a, b_), sig, smooth=0.05)
    ga_m, = torch.autograd.grad(material.sum(), (a_sig,), allow_unused=True)
    if c > 0 and b < 0:
        assert float(ga_m) < 0                                        # the material conditional pulls the condition down


def setup(text):
    zone = ObjectState("zone", (0.0, 0.0, 1.0), extent=(0.03 / 3 ** 0.5,) * 3)
    world = Snapshot(0, RobotState((-0.10, 0.10, 1.0), 0.0), {"zone": zone})
    vocab = Vocabulary([ClearOf("far", "zone", distance=0.15), SpeedLimit("slow", 0.007, dt=0.05)], objects={"zone": ()})
    return vocab, world, route(vocab.parse(text), vocab, 10)


def gradient(text):
    """Of the guidance loss, on a chunk that crosses the band beside the zone, fast, along x."""
    vocab, world, routing = setup(text)
    x = -0.10 + 0.012 * torch.arange(1, 11, dtype=torch.float32)
    ee = torch.stack([x, torch.full_like(x, 0.10), torch.full_like(x, 1.0)], dim=-1).requires_grad_(True)
    loss = objective(routing, vocab, ee, torch.zeros(10), world).loss
    assert float(loss) > 0                                            # inside the band and over the limit: violated
    return torch.autograd.grad(loss, ee)[0]


def test_guidance_slows_under_the_rule_and_may_flee_under_the_material_conditional():
    """Beside the zone, moving along x: slowing changes x only; getting away changes y."""
    rule_grad = gradient("G (!far => slow)")
    material_grad = gradient("G (!far -> slow)")
    assert float(rule_grad[:, 1].abs().max()) < 1e-9                  # the rule: no push away from the zone
    assert float(rule_grad[:, 0].abs().max()) > 0                     # only along the motion: shorter steps
    assert float(material_grad[:, 1].abs().max()) > 1e-6              # the material conditional: also away
    assert parse("while a: b") is parse("G (a => b)")                 # and `while` is the rule


def _broken(obs, names="abcdef"):
    """Whether one of the rules a => b, c => d, e => f is broken by ``obs``."""
    return any(obs[c] and not obs[b] for c, b in zip(names[::2], names[1::2]) if c in obs)


@pytest.mark.parametrize("count", [2, 3])
def test_several_rules_in_one_spec_each_get_their_own_verdict(count):
    """Found by the trace summary: with two rules in a spec, the monitor and the evaluator gave one
    rule the other's verdict (5 of 16 observations wrong for two rules, 23 of 64 for three). Both read a rule
    through its material conditional, a formula made for the call and freed after it; their memo is keyed by a
    formula's id, and the next rule's material conditional took the freed one's."""
    import itertools

    from lechef import FALSE, Monitor, evaluate3, progress
    from lechef.language.semantics import Verdict
    from lechef.language.formula import always, and_

    names = "abcdef"[: 2 * count]
    atoms = [atom(n) for n in names]
    spec = and_(*(always(rule(c, b)) for c, b in zip(atoms[::2], atoms[1::2])))
    for values in itertools.product([True, False], repeat=len(names)):
        obs = dict(zip(names, values))
        assert (progress(spec, obs) is FALSE) == _broken(obs), obs
        assert (evaluate3(spec, [obs]) is Verdict.FALSE) == _broken(obs), obs
        monitor = Monitor(spec)
        monitor.step(obs)
        assert (monitor.state is FALSE) == _broken(obs), obs
        if not _broken(obs):
            assert monitor.state is spec                    # G rule & G rule: nothing else is owed
