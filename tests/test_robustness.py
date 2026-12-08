import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from lechef import BIG, evaluate, parse, robustness
from lechef.language.formula import Always, And, Atom, Const, Eventually, Not, Or, Until, atom

from .strategies import formulas, signals


def reference(f, sig, t):
    """Robustness by brute force, straight from the definitions."""
    T = len(next(iter(sig.values())))

    def win(lo, hi):
        end = T - 1 if hi is None else min(t + hi, T - 1)
        return range(t + lo, end + 1)

    if isinstance(f, Const):
        return BIG if f.value else -BIG
    if isinstance(f, Atom):
        return sig[f.name][t] if t < T else -BIG
    if isinstance(f, Not):
        return -reference(f.child, sig, t)
    if isinstance(f, And):
        return min(reference(c, sig, t) for c in f.children)
    if isinstance(f, Or):
        return max(reference(c, sig, t) for c in f.children)
    if isinstance(f, Always):
        return min((reference(f.child, sig, s) for s in win(f.interval.lo, f.interval.hi)), default=BIG)
    if isinstance(f, Eventually):
        return max((reference(f.child, sig, s) for s in win(f.interval.lo, f.interval.hi)), default=-BIG)
    if isinstance(f, Until):
        return max(
            (min([reference(f.right, sig, s)] + [reference(f.left, sig, k) for k in range(t, s)])
             for s in win(f.interval.lo, f.interval.hi)),
            default=-BIG,
        )
    raise TypeError(f)


def tensors(sig):
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in sig.items()}


@settings(max_examples=300)
@given(formulas, signals())
def test_matches_reference_at_every_step(f, sig):
    rho = robustness(f, tensors(sig))
    T = len(sig["p"])
    for t in range(T):
        assert rho[t].item() == pytest.approx(reference(f, sig, t))


@settings(max_examples=300)
@given(formulas, signals())
def test_sign_agrees_with_boolean_truth(f, sig):
    rho = robustness(f, tensors(sig))[0].item()
    trace = [{k: v[t] > 0 for k, v in sig.items()} for t in range(len(sig["p"]))]
    assert (rho > 0) == evaluate(f, trace)


def test_batched_signals():
    spec = parse("G p & F q")
    sig = {"p": torch.randn(4, 10), "q": torch.randn(4, 10)}
    rho = robustness(spec, sig)
    assert rho.shape == (4, 10)
    for b in range(4):
        one = robustness(spec, {k: v[b] for k, v in sig.items()})
        assert torch.allclose(rho[b], one)


def test_gradients_flow_to_the_critical_step():
    x = torch.tensor([0.5, 0.2, 0.9], requires_grad=True)
    spec = atom("clear", "throughout", True)
    rho = robustness(parse("G clear", {"clear": spec}), {"clear": x})[0]
    rho.backward()
    assert x.grad.tolist() == [0.0, 1.0, 0.0]


def test_smooth_semantics_spreads_gradients_and_bounds_hard_value():
    x = torch.tensor([0.5, 0.2, 0.9], requires_grad=True)
    spec = parse("G clear", {"clear": atom("clear", "throughout", True)})
    hard = robustness(spec, {"clear": x})[0]
    soft = robustness(spec, {"clear": x}, smooth=0.1)[0]
    assert soft.item() <= hard.item()  # soft-min under-approximates min
    soft.backward()
    assert (x.grad > 0).all()
    assert math.isclose(x.grad.sum().item(), 1.0, rel_tol=1e-6)


def test_non_differentiable_atoms_are_detached():
    x = torch.tensor([0.5, -0.2], requires_grad=True)
    spec = parse("F evt", {"evt": atom("evt", "sometime", False)})
    rho = robustness(spec, {"evt": x})[0]
    assert not rho.requires_grad


def test_constant_spec_needs_horizon():
    with pytest.raises(ValueError, match="horizon"):
        robustness(parse("true"), {})
    assert robustness(parse("true"), {}, horizon=3).tolist() == [BIG] * 3


def test_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        robustness(parse("p & q"), {"p": torch.zeros(3), "q": torch.zeros(4)})


@settings(max_examples=300)
@given(formulas, signals(), st.floats(0.0, 1.0), st.data())
def test_band_gives_bounds_for_every_signal_within_it(f, sig, band, data):
    T = len(sig["p"])
    nudge = {k: data.draw(st.lists(st.floats(-1.0, 1.0), min_size=T, max_size=T)) for k in sig}
    moved = {k: [v + band * d for v, d in zip(sig[k], nudge[k])] for k in sig}
    lo = robustness(f, tensors(sig), band=band)
    hi = robustness(f, tensors(sig), band=band, bound="upper")
    exact = robustness(f, tensors(moved))
    assert (lo <= exact + 1e-9).all() and (exact <= hi + 1e-9).all()


def test_band_shifts_against_the_spec_under_negation():
    x = {"near": torch.tensor([0.30, 0.12, 0.40])}
    assert robustness(parse("G near"), x, band=0.05)[0].item() == pytest.approx(0.07)
    assert robustness(parse("G !near"), x, band=0.05)[0].item() == pytest.approx(-0.45)
    assert robustness(parse("G near"), x, band={"near": 0.2})[0].item() < 0   # not certified
    assert robustness(parse("G near"), x, band={"other": 0.2})[0].item() == pytest.approx(0.12)
