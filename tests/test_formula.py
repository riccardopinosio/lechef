import gc

import pytest
from hypothesis import given

from lechef import parse
from lechef.language.formula import (
    FALSE,
    TRUE,
    Interval,
    Polarity,
    always,
    and_,
    atom,
    atoms_of,
    eventually,
    not_,
    or_,
    until,
)

from .strategies import formulas

p, q, r = atom("p"), atom("q"), atom("r")


def test_hash_consing_gives_identical_objects():
    assert and_(p, q) is and_(q, p)
    assert always(or_(p, q), (0, 3)) is always(or_(q, p), Interval(0, 3))
    assert parse("G (p | q)") is always(or_(p, q))


def test_boolean_simplification():
    assert and_(p, TRUE) is p
    assert and_(p, FALSE) is FALSE
    assert or_(p, TRUE) is TRUE
    assert and_(p, not_(p)) is FALSE
    assert or_(p, not_(p)) is TRUE
    assert not_(not_(p)) is p
    assert and_(p, and_(q, r)) is and_(p, q, r)
    assert and_() is TRUE and or_() is FALSE


def test_temporal_simplification_respects_finite_traces():
    # Only rewrites that also hold past the end of the trace, where every
    # window is empty: G is then true, F and U false.
    assert always(TRUE) is TRUE
    assert eventually(FALSE, (2, None)) is FALSE
    assert until(p, FALSE) is FALSE
    assert until(TRUE, q, (1, 4)) is eventually(q, (1, 4))
    # Not allowed: each differs from the right-hand side on an empty suffix.
    assert always(FALSE) is not FALSE
    assert eventually(TRUE) is not TRUE
    assert always(p, (0, 0)) is not p
    assert until(FALSE, always(q)) is not always(q)


def test_intervals_validate():
    with pytest.raises(ValueError):
        Interval(3, 2)
    with pytest.raises(ValueError):
        Interval(-1, None)
    assert Interval(2, 5).shifted() == Interval(1, 4)
    assert Interval(0, None).shifted() == Interval(0, None)


def test_atom_names_validate():
    for bad in ("G", "until", "1x", "a-b", "inf"):
        with pytest.raises(ValueError):
            atom(bad)


def test_atoms_keep_their_declaration():
    a = atom("near", Polarity.THROUGHOUT, True)
    assert a is atom("near", "throughout", True)
    assert a is not atom("near")
    assert atoms_of(and_(always(a), eventually(q))) == [a, q]


def test_interning_table_is_weak():
    import lechef.language.formula as spec

    tmp = always(and_(atom("zz1"), atom("zz2")), (3, 9))
    key = (spec.Always, tmp.child, tmp.interval)
    assert spec._TABLE.get(key) is tmp
    del tmp
    gc.collect()
    assert spec._TABLE.get(key) is None


@given(formulas)
def test_operator_overloads(f):
    assert (f & p) is and_(f, p)
    assert (f | p) is or_(f, p)
    assert ~f is not_(f)
    assert (f >> p) is or_(not_(f), p)


@given(formulas)
def test_pickle_and_deepcopy_return_the_interned_formula(f):
    import copy
    import pickle

    assert pickle.loads(pickle.dumps(f)) is f
    assert copy.deepcopy(f) is f


def test_pickle_keeps_atom_declarations():
    import pickle

    f = always(atom("near", Polarity.THROUGHOUT, True)) & eventually(atom("evt", "sometime"))
    assert pickle.loads(pickle.dumps(f)) is f
