import pickle
from functools import partial

import pytest
import torch

from lechef import (
    Above, ClearOf, Flag, GripperClosed, Monitor, ObjectState, ParseError, RobotState, Snapshot,
    SpeedLimit, Verdict, Vocabulary, ground_name, lint, objective, parse, route,
)
from lechef.language.formula import and_, atom, or_

from .test_guidance import line

OBJECTS = {"mug": ["fragile"], "vase": ["fragile"], "cube": ["graspable"], "bin": ["container"]}


def vocabulary(objects=OBJECTS, **kw):
    return Vocabulary(
        templates={
            "clear_of": ClearOf,
            "near": partial(ClearOf, distance=0.05),
            "above": Above,
            "closed": GripperClosed,
            "slow": SpeedLimit,
            "holding": Flag.template("throughout"),
            "dropped": Flag.template(),
            "inside": Flag.template(),
        },
        objects=objects, **kw,
    )


def scene(ee=(0.3, -0.3, 0.2), flags=None):
    objects = {
        "mug": ObjectState("mug", (0.5, 0.0, 0.05), extent=(0.04, 0.04, 0.05)),
        "vase": ObjectState("vase", (0.2, 0.3, 0.10), extent=(0.04, 0.04, 0.10)),
        "cube": ObjectState("cube", (0.4, -0.2, 0.02)),
        "bin": ObjectState("bin", (0.1, 0.35, 0.0)),
    }
    return Snapshot(0.0, RobotState(ee, 1.0), objects, flags or {})


def test_ground_names_are_canonical():
    assert ground_name("clear_of", ("mug", 0.10)) == "clear_of(mug,0.1)"
    assert ground_name("above", ("ee", "bin"), {"xy_tolerance": 0.08, "min_height": 1}) == \
        "above(ee,bin,min_height=1,xy_tolerance=0.08)"
    assert ground_name("closed") == "closed"


def test_application_becomes_one_atom():
    vocab = vocabulary()
    spec = vocab.parse("G clear_of(mug, 10cm) & F above(ee, bin, xy_tolerance=8cm)")
    assert str(spec) == "F above(ee,bin,xy_tolerance=0.08) & G clear_of(mug,0.1)"
    pred = vocab["clear_of(mug,0.1)"]
    assert isinstance(pred, ClearOf) and pred.obj == "mug" and pred.distance == pytest.approx(0.10)
    # Different spellings of the same application are the same atom.
    assert vocab.parse("G clear_of( mug , 0.1 )") is vocab.parse("G clear_of(mug,100mm)")
    assert len([n for n in vocab if n.startswith("clear_of")]) == 1


def test_template_defaults_and_no_argument_templates():
    vocab = vocabulary()
    assert vocab.parse("near(mug)") is atom("near(mug)", "throughout", True)
    assert vocab["near(mug)"].distance == 0.05
    assert isinstance(vocab[str(vocab.parse("closed"))], GripperClosed)
    assert vocab[str(vocab.parse("slow(4cm)"))].max_step == pytest.approx(0.04)


def test_printed_spec_parses_back_to_the_same_formula():
    vocab = vocabulary()
    spec = vocab.parse("forall x in fragile: G clear_of(x, 10cm) & (closed U above(ee, bin, 0.08))")
    assert vocab.parse(str(spec)) is spec
    assert pickle.loads(pickle.dumps(spec)) is spec
    assert parse(str(spec)) is not spec          # without the vocabulary the atoms are undeclared


def test_forall_and_exists_expand_over_the_scene():
    vocab = vocabulary()
    every = vocab.parse("forall x in fragile: G clear_of(x, 10cm)")
    assert every is and_(vocab.parse("G clear_of(mug, 10cm)"), vocab.parse("G clear_of(vase, 10cm)"))
    some = vocab.parse("exists x in fragile: F near(x)")
    assert some is or_(vocab.parse("F near(mug)"), vocab.parse("F near(vase)"))
    assert len(vocab.parse("forall x in objects: G clear_of(x, 1cm)").children) == 4


def test_nested_quantifiers_and_scope():
    vocab = vocabulary()
    spec = vocab.parse("forall c in graspable: exists b in container: F inside(c, b)")
    assert str(spec) == "F inside(cube,bin)"
    # The body runs to the end of the spec unless parentheses end it.
    wide = vocab.parse("forall x in fragile: G clear_of(x, 10cm) & F inside(cube, bin)")
    tight = vocab.parse("(forall x in fragile: G clear_of(x, 10cm)) & F inside(cube, bin)")
    assert wide is tight                         # for a conjunction it makes no difference
    assert vocab.parse("exists x in fragile: F near(x) & closed") is not \
        vocab.parse("(exists x in fragile: F near(x)) & closed")


def test_empty_sets():
    vocab = vocabulary(objects={"cube": ["graspable"]}, tags=["fragile"])
    assert str(vocab.parse("forall x in fragile: G clear_of(x, 10cm)")) == "true"
    assert str(vocab.parse("exists x in fragile: F near(x)")) == "false"
    assert str(vocab.parse("closed & forall x in fragile: G clear_of(x, 10cm)")) == "closed"
    with pytest.raises(ParseError, match="expected a number"):       # the body is still checked
        vocab.parse("forall x in fragile: G[a,2] clear_of(x, 10cm)")


@pytest.mark.parametrize("text, message", [
    ("G clear_of(table, 10cm)", "unknown object 'table'"),
    ("G clear_off(mug, 10cm)", "unknown predicate 'clear_off'"),
    ("G clear_of(mug, 10cm, 3, 4, 5)", "wrong arguments for 'clear_of'"),
    ("G clear_of(mug, distance=1, distance=2)", "given twice"),
    ("G clear_of(distance=1, mug)", "positional argument after"),
    ("G clear_of(mug", "expected ','"),
    ("G clear_of()", "expected an object or a number"),
    ("forall x in breakable: G near(x)", "unknown set of objects 'breakable'"),
    ("forall x fragile: G near(x)", "expected 'in'"),
    ("forall mug in fragile: G near(mug)", "has the name of an object"),
    ("forall x in fragile: forall x in fragile: G near(x)", "cannot be used as a variable"),
    ("G near(x)", "unknown object 'x'"),
    ("G[0,2cm] closed", "a bound is"),
    ("F in", "reserved"),
])
def test_errors(text, message):
    with pytest.raises(ParseError, match=message.replace("(", r"\(").replace(")", r"\)")):
        vocabulary().parse(text)


def test_quantifiers_need_a_scene():
    with pytest.raises(ParseError, match="need a vocabulary with objects"):
        parse("forall x in fragile: p")
    with pytest.raises(ParseError, match="need a vocabulary with objects"):
        Vocabulary(templates={"near": ClearOf}).parse("forall x in fragile: near(x, 1)")
    # Without declared objects, arguments are not checked.
    assert str(Vocabulary(templates={"near": ClearOf}).parse("near(anything, 1)")) == "near(anything,1)"
    assert str(parse("G p(a, 2) & q")) == "G p(a,2) & q"             # and without a vocabulary, undeclared


def test_ready_made_atoms_and_templates_mix():
    vocab = Vocabulary([GripperClosed("closed")], templates={"clear_of": ClearOf}, objects=["mug"])
    spec = vocab.parse("G (closed -> clear_of(mug, 5cm))")
    assert sorted(vocab) == ["clear_of(mug,0.05)", "closed"]
    assert [i.atom for i in lint(spec)] == ["clear_of(mug,0.05)", "closed"]   # the linter sees ground atoms


def test_monitor_and_guidance_run_on_a_quantified_spec():
    vocab = vocabulary()
    spec = vocab.parse("""
        forall x in fragile: G clear_of(x, 10cm)
        & forall c in graspable: (dropped(c) -> F holding(c))
        & F inside(cube, bin)
    """)
    flags = {"dropped(cube)": False, "holding(cube)": False, "inside(cube,bin)": False}
    m = Monitor(spec)
    assert m.step(vocab.observe(scene(flags=flags))) is Verdict.UNKNOWN
    r = route(m.state, vocab, horizon=20)
    assert str(r.guidance) == "G clear_of(mug,0.1) & G clear_of(vase,0.1)"
    assert [str(g) for g in r.goals] == ["inside(cube,bin)"]
    ee = line((0.3, -0.3, 0.1), (0.7, 0.3, 0.1))                    # past the mug, far from the vase
    obj = objective(r, vocab, ee, torch.ones(20), scene(flags=flags))
    by_name = {str(f): v.item() for f, v in obj.margins.items()}
    assert by_name["G clear_of(mug,0.1)"] < 0 < by_name["G clear_of(vase,0.1)"]
    assert obj.loss.item() == pytest.approx(-by_name["G clear_of(mug,0.1)"])
