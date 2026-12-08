import pytest
from hypothesis import given

from lechef import ParseError, parse
from lechef.world.predicates import ClearOf, Flag, Vocabulary
from lechef.language.formula import Interval, Polarity, always, and_, atom, eventually, implies, not_, or_, until

from .strategies import formulas

p, q, r = atom("p"), atom("q"), atom("r")


@given(formulas)
def test_print_parse_roundtrip(f):
    assert parse(str(f)) is f


def test_precedence():
    assert parse("p | q & r") is or_(p, and_(q, r))
    assert parse("p & q U r") is and_(p, until(q, r))
    assert parse("p U q U r") is until(p, until(q, r))
    assert parse("!p U q") is until(not_(p), q)
    assert parse("G p & q") is and_(always(p), q)
    assert parse("p -> q -> r") is implies(p, implies(q, r))
    assert parse("p | q -> r") is implies(or_(p, q), r)


def test_intervals_and_words():
    assert parse("G[2,5] p") is always(p, Interval(2, 5))
    assert parse("F[1,inf] p") is eventually(p, Interval(1, None))
    assert parse("p U[0,3] q") is until(p, q, Interval(0, 3))
    assert parse("always (p implies eventually q)") is always(implies(p, eventually(q)))
    assert parse("not p and q or r") is or_(and_(not_(p), q), r)


def test_comments_and_newlines():
    spec = """
    G p          # safety
    & F q        # goal
    """
    assert parse(spec) is and_(always(p), eventually(q))


@pytest.mark.parametrize(
    "text, where",
    [
        ("p &", "column 4"),
        ("G[3,1] p", "empty"),
        ("(p | q", "expected ')'"),
        ("p q", "unexpected 'q'"),
        ("p $ q", "unexpected character"),
        ("G[a,2] p", "expected a number"),
        ("G[0,1.5] p", "needs a unit"),
        ("G[0,2s] p", "needs dt"),
        ("F inf", "reserved"),
    ],
)
def test_errors(text, where):
    with pytest.raises(ParseError, match=where.replace("(", r"\(").replace(")", r"\)")):
        parse(text)


def test_vocabulary_declares_atoms():
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", 0.1), Flag("dropped")])
    f = vocab.parse("G clear_of_mug & F dropped")
    mug = atom("clear_of_mug", Polarity.THROUGHOUT, True)
    dropped = atom("dropped", Polarity.SOMETIME, False)
    assert f is and_(always(mug), eventually(dropped))
    with pytest.raises(ParseError, match="unknown atom 'held'"):
        vocab.parse("G held")


def test_bounds_in_seconds_round_on_the_safe_side():
    assert parse("G[0,2s] p", dt=0.1) is always(p, Interval(0, 20))
    assert parse("F[0,500ms] p", dt=0.1) is eventually(p, Interval(0, 5))
    # 0.25 s and 1.04 s at 10 Hz: G widens, F and U narrow
    assert parse("G[0.25s,1.04s] p", dt=0.1) is always(p, Interval(2, 11))
    assert parse("F[0.25s,1.04s] p", dt=0.1) is eventually(p, Interval(3, 10))
    assert parse("p U[0.25s,1.04s] q", dt=0.1) is until(p, q, Interval(3, 10))
    assert parse("F[1s,inf] p", dt=1 / 30) is eventually(p, Interval(30, None))
    assert parse("G[3,2s] p", dt=0.5) is always(p, Interval(3, 4))  # steps and seconds mix


def test_seconds_window_that_rounds_to_nothing_is_an_error():
    with pytest.raises(ParseError, match="empty"):
        parse("F[0.05s,0.09s] p", dt=0.1)
    with pytest.raises(ValueError, match="positive"):
        parse("F[0,1s] p", dt=0)


def test_vocabulary_compiles_one_text_for_two_rates():
    vocab = Vocabulary([Flag("grasped")], dt=0.1)
    text = "F[0,3s] grasped"
    assert str(vocab.parse(text)) == "F[0,30] grasped"
    assert str(vocab.parse(text, dt=1 / 30)) == "F[0,90] grasped"
