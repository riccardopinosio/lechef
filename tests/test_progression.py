import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lechef import Monitor, Verdict, evaluate, explore, finalize, parse, progress, progress_all
from lechef.language.formula import FALSE, TRUE

from .strategies import formulas, traces, traces3


@given(formulas, traces)
def test_progression_agrees_with_direct_evaluation(f, trace):
    assert finalize(progress_all(f, trace)) == evaluate(f, trace)


@given(formulas)
def test_empty_trace(f):
    assert finalize(f) == evaluate(f, [], 0)


@given(formulas, traces, st.integers(0, 8))
def test_evaluation_at_later_steps_is_progression_of_the_prefix(f, trace, k):
    k = min(k, len(trace) - 1)
    rest = progress_all(f, trace[:k])
    assert evaluate(f, trace) == evaluate(rest, trace[k:])


@settings(max_examples=150)
@given(formulas, traces)
def test_automaton_accepts_exactly_the_satisfying_traces(f, trace):
    aut = explore(f)
    assert aut.accepts(trace) == evaluate(f, trace)
    assert aut.states[aut.run(trace)] is progress_all(f, trace)


@given(formulas, traces)
def test_monitor_verdicts_are_sound(f, trace):
    m = Monitor(f)
    for i, obs in enumerate(trace):
        v = m.step(obs)
        if v is not Verdict.UNKNOWN:
            # Decided early: every continuation agrees, in particular this one.
            assert (v is Verdict.TRUE) == evaluate(f, trace)
            return


def test_until_example_from_the_notes():
    spec = parse("closed U above_bin")
    assert progress(spec, {"closed": True, "above_bin": True}) is TRUE
    assert progress(spec, {"closed": True, "above_bin": False}) is spec
    assert progress(spec, {"closed": False, "above_bin": False}) is FALSE


def test_bounded_window_counts_down():
    spec = parse("F[0,2] p")
    s1 = progress(spec, {"p": False})
    assert s1 is parse("F[0,1] p")
    s2 = progress(s1, {"p": False})
    assert s2 is parse("F[0,0] p")
    assert progress(s2, {"p": False}) is FALSE


def test_progression_needs_known_values():
    with pytest.raises(ValueError, match="unknown"):
        progress(parse("G p"), {"p": None})
    with pytest.raises(KeyError, match="'q'"):
        progress(parse("G (p | q)"), {"p": False})


def test_task_automaton_is_small():
    spec = parse("F in_bin & G (dropped -> F grasped)")
    aut = explore(spec)
    assert len(aut.states) == 4  # initial, waiting to regrasp, done, done-but-regrasping


@given(formulas, traces)
def test_normal_form_preserves_meaning(f, trace):
    from lechef.language.progression import normalize

    g = normalize(f)
    assert evaluate(g, trace) == evaluate(f, trace)
    assert finalize(g) == finalize(f)
    assert normalize(g) is g


def _fills(trace3, cap=7):
    """Every way of filling the unknowns (the first ``cap`` exhaustively)."""
    import itertools

    holes = [(i, n) for i, obs in enumerate(trace3) for n, x in obs.items() if x is None]
    for fill in itertools.product((False, True), repeat=min(len(holes), cap)):
        filled = [dict(obs) for obs in trace3]
        for (i, n), x in zip(holes, fill):
            filled[i][n] = x
        for i, n in holes[len(fill):]:
            filled[i][n] = False
        yield filled


@given(formulas, traces3)
def test_monitor_with_unknowns_is_sound(f, trace):
    m = Monitor(f)
    early = None
    for obs in trace:
        v = m.step(obs)
        if early is None and v is not Verdict.UNKNOWN:
            early = v
    final = m.finish()
    for filled in _fills(trace):
        truth = evaluate(f, filled)
        if early is not None:
            assert (early is Verdict.TRUE) == truth
        if final is not Verdict.UNKNOWN:
            assert (final is Verdict.TRUE) == truth


@given(formulas, traces3)
def test_monitor_is_exact_when_few_unknowns(f, trace):
    holes = sum(x is None for obs in trace for x in obs.values())
    if holes > 7:
        return
    m = Monitor(f)
    for obs in trace:
        m.step(obs)
    truths = {evaluate(f, filled) for filled in _fills(trace)}
    expected = Verdict.of(truths.pop()) if len(truths) == 1 else Verdict.UNKNOWN
    assert m.finish() is expected  # as precise as the unknowns allow


@given(formulas, traces3)
def test_monitor_is_at_least_as_precise_as_kleene(f, trace):
    from lechef import evaluate3

    m = Monitor(f)
    for obs in trace:
        m.step(obs)
    offline = evaluate3(f, trace)
    if offline is not Verdict.UNKNOWN:
        assert m.finish() is offline


def test_monitor_survives_occlusion_and_recovers():
    m = Monitor(parse("G clear & F in_bin"))
    assert m.step({"clear": True, "in_bin": False}) is Verdict.UNKNOWN and m.certain
    assert m.step({"clear": None, "in_bin": False}) is Verdict.UNKNOWN
    assert not m.certain and len(m.states) == 2          # violated, or still fine
    assert m.step({"clear": True, "in_bin": True}) is Verdict.UNKNOWN
    assert m.finish() is Verdict.UNKNOWN                   # cannot certify the gap
    # an unknown that cannot matter leaves no doubt
    m = Monitor(parse("F in_bin"))
    m.step({"in_bin": True})
    assert m.step({"in_bin": None}) is Verdict.TRUE and m.certain


def test_monitor_state_is_the_conservative_obligation():
    m = Monitor(parse("closed U above_bin"))
    m.step({"closed": True, "above_bin": None})
    assert m.states == {parse("true"), parse("closed U above_bin")}
    assert m.state is parse("closed U above_bin") and not m.may_be_violated
    m = Monitor(parse("G clear"))
    m.step({"clear": None})
    assert m.state is parse("G clear") and m.may_be_violated   # what to keep doing, if not lost
    m.step({"clear": False})
    assert m.state is parse("false") and m.verdict is Verdict.FALSE


def test_monitor_limits_branching():
    m = Monitor(parse("G (p | q | r)"), max_branches=4)
    with pytest.raises(RuntimeError, match="unknown atoms"):
        m.step({"p": None, "q": None, "r": None})
    with pytest.raises(KeyError, match="'q'"):
        Monitor(parse("G (p | q)")).step({"p": True})


def test_normal_form_has_a_size_guard(monkeypatch):
    from lechef import parse
    from lechef.language import progression
    monkeypatch.setattr(progression, "MAX_CLAUSES", 100)
    big = " | ".join(f"(G a{i} & G b{i})" for i in range(8))     # 256 clauses
    with pytest.raises(RuntimeError, match="clauses"):
        progression.normalize(parse(big))
