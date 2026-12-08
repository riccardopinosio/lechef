import itertools

import pytest
from hypothesis import given

from lechef import Verdict, evaluate, evaluate3, parse

from .strategies import formulas, traces, traces3


@given(formulas, traces)
def test_three_valued_agrees_on_complete_traces(f, trace):
    assert evaluate3(f, trace) is Verdict.of(evaluate(f, trace))


@given(formulas, traces3)
def test_three_valued_is_sound(f, trace):
    v = evaluate3(f, trace)
    if v is Verdict.UNKNOWN:
        return
    holes = [(i, n) for i, obs in enumerate(trace) for n, x in obs.items() if x is None]
    for fill in itertools.product((False, True), repeat=min(len(holes), 6)):
        filled = [dict(obs) for obs in trace]
        for (i, n), x in zip(holes, fill):
            filled[i][n] = x
        for i, n in holes[len(fill):]:
            filled[i][n] = False
        assert evaluate(f, filled) == (v is Verdict.TRUE)


def test_occlusion_gives_unknown_not_a_guess():
    spec = parse("G clear")
    assert evaluate3(spec, [{"clear": True}, {"clear": None}, {"clear": True}]) is Verdict.UNKNOWN
    assert evaluate3(spec, [{"clear": True}, {"clear": None}, {"clear": False}]) is Verdict.FALSE


def test_finite_trace_windows():
    assert evaluate(parse("G[5,9] p"), [{"p": False}]) is True  # window past the end
    assert evaluate(parse("F[5,9] p"), [{"p": True}]) is False
    assert evaluate(parse("p U q"), [{"p": True, "q": False}] * 3) is False  # strong until


def test_unknown_values_rejected_by_boolean_evaluate():
    with pytest.raises(ValueError, match="evaluate3"):
        evaluate(parse("p"), [{"p": None}])
