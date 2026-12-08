"""Hypothesis strategies: random formulas, traces and signals."""

from __future__ import annotations

from hypothesis import strategies as st

from lechef.language.formula import (
    FALSE,
    TRUE,
    Interval,
    always,
    and_,
    atom,
    eventually,
    not_,
    or_,
    until,
)

NAMES = ("p", "q", "r")


@st.composite
def intervals(draw):
    lo = draw(st.integers(0, 2))
    hi = draw(st.one_of(st.none(), st.integers(lo, lo + 3)))
    return Interval(lo, hi)


leaves = st.one_of(
    st.sampled_from([atom(n) for n in NAMES]),
    st.sampled_from([TRUE, FALSE]),
)


def _extend(children):
    return st.one_of(
        children.map(not_),
        st.tuples(children, children).map(lambda ab: and_(*ab)),
        st.tuples(children, children).map(lambda ab: or_(*ab)),
        st.tuples(children, intervals()).map(lambda a: always(*a)),
        st.tuples(children, intervals()).map(lambda a: eventually(*a)),
        st.tuples(children, children, intervals()).map(lambda a: until(*a)),
    )


formulas = st.recursive(leaves, _extend, max_leaves=8)

observations = st.fixed_dictionaries({n: st.booleans() for n in NAMES})
traces = st.lists(observations, min_size=1, max_size=8)

observations3 = st.fixed_dictionaries({n: st.sampled_from([True, False, None]) for n in NAMES})
traces3 = st.lists(observations3, min_size=1, max_size=6)

# Signal values bounded away from zero, so signs are unambiguous.
_margin = st.one_of(st.floats(0.1, 5.0), st.floats(-5.0, -0.1))


@st.composite
def signals(draw, min_len=1, max_len=8):
    T = draw(st.integers(min_len, max_len))
    return {n: draw(st.lists(_margin, min_size=T, max_size=T)) for n in NAMES}
