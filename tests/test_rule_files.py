"""The advice, calibration and constraints files: how they are read, and that
the shipped ones give exactly the rule and the numbers the recorded runs used."""

from pathlib import Path

import pytest

from lechef import Vocabulary
from lechef.world.advice import Funnel, Over, ground_advice
from lechef.task.layer import Domain, parse_bddl
from lechef.world.predicates import ClearOf, GripperClosed
from lechef.task.rulebook import load_domain, templates_of
from lechef.task.configuration import (DomainError, parse_advice, parse_calibration, parse_constraints,
                                write_calibration)

from .test_ec import BOWL, PLATE, SPATIAL

ROOT = Path(__file__).resolve().parents[1]
ADVICE = ROOT / "rules" / "domain.txt"                   # the domain, which carries the advice the library ships
CALIBRATION = ROOT / "calibration" / "smolvla_libero.txt"      # its numbers, fitted for SmolVLA in LIBERO


def advice_templates(calibration=None):
    """The domain's predicate templates with a calibration's numbers, as a rulebook builds them."""
    return templates_of(load_domain().predicates, calibration)


PLACE = ("forall x in graspable: forall y in surfaces: while holding(x) & pending_place(x, y): "
         "funnel(x, y) & (over(x, y) | approach(x, y)) & (closed | over(x, y))")


# --- the shipped files ---------------------------------------------------------

def test_the_shipped_advice_and_its_numbers_join_a_rules_file_s_constraints():
    domain = parse_bddl(SPATIAL).domain
    cal = parse_calibration(CALIBRATION.read_text())
    assert cal == {"funnel": {"slope": 1.0, "height": 0.055}, "over": {"radius": 0.023}, "closed": {"threshold": 0.5},
                   "approach": {"rate": 0.184, "horizon": 15.0}}
    vocab = Vocabulary([ClearOf("clear", "zone", 0.05)], templates={**domain.templates(), **advice_templates(cal)},
                       objects=domain.objects())
    constraints = parse_constraints("region zone: sphere, radius 3cm\n    centre: 0, 0, 1\nclear: clear_of(zone, 5cm)\nconstraint: G clear\n")
    rules = vocab.parse(constraints.rule) & ground_advice(parse_advice(ADVICE.read_text()), domain, vocab)
    assert rules is vocab.parse("G clear & " + PLACE)
    funnel, over = vocab[f"funnel({BOWL},{PLATE})"], vocab[f"over({BOWL},{PLATE})"]
    assert (funnel.slope, funnel.height, funnel.tolerance, funnel.radius, funnel.holding) == (1.0, 0.055, 0.005, 0.15, None)
    assert (over.radius, over.reach) == (0.023, 0.15) and vocab["closed"].threshold == 0.5


def test_the_shipped_files_are_all_there_is_of_advice_and_calibration():
    """What ships is the final advice and its numbers for one policy: no earlier versions, no research records."""
    assert sorted(p.name for p in (ROOT / "rules").glob("*advice*")) == []                 # the advice is in the domain file
    assert [a.event for a in parse_advice(ADVICE.read_text())] == ["place"]
    assert sorted(p.name for p in (ROOT / "calibration").iterdir()) == ["smolvla_libero.txt"]


def test_the_shipped_advice_is_place_with_the_approach():
    domain = parse_bddl(SPATIAL).domain
    cal = parse_calibration(CALIBRATION.read_text())
    assert cal["approach"] == {"rate": 0.184, "horizon": 15.0}
    vocab = Vocabulary(templates={**domain.templates(), **advice_templates(cal)}, objects=domain.objects())
    rule = ground_advice(parse_advice(ADVICE.read_text()), domain, vocab)
    assert rule is vocab.parse(PLACE)
    approach = vocab[f"approach({BOWL},{PLATE})"]
    assert (approach.rate, approach.horizon, approach.reach) == (0.184, 15, 0.15)


def test_advice_blocks():
    a = parse_advice("# a comment\nadvice for place(x, y):\n    while holding(x):   # stage\n        funnel(x, y)\n"
                     "advice for pick(x):\n    G clear\n")
    assert [(b.event, b.params, b.body) for b in a] == [
        ("place", ("x", "y"), "while holding(x):\nfunnel(x, y)"), ("pick", ("x",), "G clear")]
    for text, message in (("    G clear\n", "outside an event block or an advice block"), ("advice place(x):\n  G a\n", "expected 'advice for"),
                          ("advice for place(x, y):\n", "has no rule")):
        with pytest.raises(DomainError, match=message):
            parse_advice(text)


def test_advice_for_an_event_the_domain_lacks_is_refused():
    d = Domain(graspable=["bowl"], surfaces=["plate"])
    vocab = Vocabulary(templates={**d.templates(), **advice_templates()}, objects=d.objects())
    with pytest.raises(ValueError, match="no such event"):
        ground_advice(parse_advice("advice for pour(x, y):\n    G closed\n"), d, vocab)
    with pytest.raises(ValueError, match="takes 2 arguments"):
        ground_advice(parse_advice("advice for place(x):\n    G closed\n"), d, vocab)


def test_calibration_numbers_are_exact():
    cal = parse_calibration("a: slope 1.0, height 5.5cm  # note\nb: radius 2.3cm, cap 1.3cm, t 50ms\n")
    assert cal == {"a": {"slope": 1.0, "height": 0.055}, "b": {"radius": 0.023, "cap": 0.013, "t": 0.05}}
    with pytest.raises(DomainError, match="not a number"):
        parse_calibration("a: slope steep\n")


def test_write_calibration_sets_its_own_line_and_keeps_the_rest(tmp_path):
    path = tmp_path / "generated" / "cal.txt"
    write_calibration(path, "funnel", "slope 1.0, height 5.5cm", "fit A", header="# header")
    write_calibration(path, "over", "radius 2.3cm", "fit B", header="# other header")
    write_calibration(path, "funnel", "slope 0.9, height 6.0cm", "fit A again", header="# ignored")
    lines = path.read_text().splitlines()
    assert lines[0] == "# header" and len([l for l in lines if l.startswith(("funnel", "over"))]) == 2
    assert parse_calibration(path.read_text()) == {"funnel": {"slope": 0.9, "height": 0.06}, "over": {"radius": 0.023}}
    with pytest.raises(DomainError):
        write_calibration(path, "bad", "slope steep", "x", header="#")
    assert "bad" not in path.read_text()                      # never written


def test_a_constraint_is_announced_and_may_be_named():
    c = parse_constraints("region r: sphere, radius 2cm\n    centre: 0, 0, 1\n"
                          "# Keep out.\nconstraint keep_out: G clear_of(r, 5cm)\n\nconstraint:\n    F clear_of(r, 1m)\n")
    assert [(w.name, w.text, w.line, w.doc) for w in c.rules] == [
        ("keep_out", "G clear_of(r, 5cm)", 4, "Keep out."), ("", "F clear_of(r, 1m)", 6, "")]
    assert c.rule == "(G clear_of(r, 5cm)) & (F clear_of(r, 1m))"
    for text, message in (("G clear_of(r, 5cm)\n", "A rule that must hold is written 'constraint: G clear_of\\(r, 5cm\\)'"),
                          ("regoin r: sphere, radius 2cm\n", "expected a region, an object, a goal"),
                          ("constraint a: G true\nconstraint a: G true\n", "constraint a is named twice"),
                          ("constraint:\n", "constraint has no rule"),
                          ("constraint: clear_of(r, 5cm)\nconstraint: G constraint\n", "")):
        with pytest.raises(DomainError, match=message):
            c = parse_constraints("region r: sphere, radius 2cm\n    centre: 0, 0, 1\n" + text)
            if not message:                                   # "constraint" is not a name an atom can take
                assert "constraint" not in c.atoms
                raise DomainError("as expected")


def test_constraints_rules_are_conjoined_and_continue_on_indented_lines():
    c = parse_constraints("region r: sphere, radius 2cm\n    centre: 0, 0, 1\nnear: clear_of(r, 10cm)\n"
                          "constraint: G near\nconstraint: while holding:\n    near\n")
    assert c.regions["r"].centre(7) == (0.0, 0.0, 1.0) and c.atoms["near"] == ("clear_of", ("r", 0.1))
    assert c.rule == "(G near) & (while holding: near)"
    assert parse_constraints("# nothing\n").rule == "true"
    for text, message in (("region r: sphere, radius 2cm\n", "has no centre"),
                          ("region r: sphere, radius 2cm\n    task x: 1, 2, 3\n", "expected 'task N"),
                          ("    G a\n", "nothing to continue")):
        with pytest.raises(DomainError, match=message):
            parse_constraints(text)


def test_the_domain_s_advice_predicates_take_the_calibration_and_refuse_unknown_names():
    t = advice_templates({"funnel": {"slope": 1.0, "height": 0.055}})
    f = t["funnel"]("funnel(b,p)", "b", "p")
    assert isinstance(f, Funnel) and (f.slope, f.height, f.holding) == (1.0, 0.055, None)
    assert isinstance(t["over"]("o", "b", "p"), Over) and isinstance(t["closed"]("closed"), GripperClosed)
    with pytest.raises(DomainError, match="no such predicate"):
        advice_templates({"tilt": {"angle": 0.1}})
