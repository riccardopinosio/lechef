"""The domain file's predicates, settings files, and the loader for a rules file (lechef.task.rulebook)."""

from pathlib import Path

import pytest

from lechef import ClearOf, Rulebook, SpeedLimit, WithinReach, load_domain
from lechef.task.layer import parse_bddl, rules_path
from lechef.world.predicates import Predicate
from lechef.task.rulebook import describe, parse_settings, templates_of
from lechef.task.configuration import DomainError, parse_domain
from lechef.language.formula import Polarity
from lechef.world.state import ObjectState, RobotState, Snapshot

from .test_ec import BOWL, PLATE, SPATIAL


def parse_vocabulary(text, source="<domain>"):
    return parse_domain(text, source).predicates


def load_vocabulary(*extra):
    return load_domain(*extra).predicates

ROOT = Path(__file__).resolve().parents[1]
ZONE = """
region zone: sphere, radius 3cm
    task 6: 0.12, 0.08, 1.09
    task 7: 0.20, 0.00, 1.10

clear: clear_of(zone, 5cm)
constraint: G clear
workspace: within_reach(85cm)
constraint: G workspace
slow: speed_limit(0.7cm)
constraint: while !clear_of(zone, 15cm): slow
"""
SETTINGS = {"within_reach": {"base": (-0.66, 0.0)}, "speed_limit": {"dt": 0.05}}


class Upright(Predicate):
    """A user's own predicate: an object no more than ``tilt`` off the vertical (its margin is made up here)."""

    polarity = Polarity.THROUGHOUT
    differentiable = False

    def __init__(self, name: str, obj: str, tilt: float, sensor: str = "none"):
        self.name, self.obj, self.tilt, self.sensor = name, obj, tilt, sensor

    def margin(self, world):
        return self.tilt


def test_a_vocabulary_file_is_names_arguments_kinds_and_a_class():
    [d] = parse_vocabulary("# The hand keeps away.\n# Second line.\npredicate clear_of(obj: object, distance: distance): by lechef.world.predicates.ClearOf\n")
    assert d.name == "clear_of" and d.parameters == (("obj", "object"), ("distance", "distance"))
    assert d.signature == "clear_of(obj: object, distance: distance)" and d.doc == "The hand keeps away. Second line."
    assert d.resolve() is ClearOf
    [bare] = parse_vocabulary("predicate closed: by lechef.world.predicates.GripperClosed")
    assert bare.parameters == () and bare.signature == "closed"


@pytest.mark.parametrize("text, said", [
    ("predicate p(x: thing): by a.B", "unknown kind 'thing'"),
    ("predicate p(x): by a.B", "expected 'argument: kind'"),
    ("predicate clear_of: something", "expected 'predicate name"),
    ("predicate p: by a.B\npredicate p: by a.C", "declared twice"),
])
def test_a_vocabulary_file_that_is_wrong_says_where(text, said):
    with pytest.raises(DomainError, match=said):
        parse_vocabulary(text, "mine.txt")


def test_the_librarys_vocabulary_names_classes_that_take_what_it_says():
    declarations = load_vocabulary()
    assert {"clear_of", "carried_clear_of", "within_reach", "speed_limit", "closed", "funnel", "over", "approach"} <= \
        {d.name for d in declarations}
    templates_of(declarations)                                  # every class found, every argument a parameter of it
    assert all(d.doc for d in declarations)                     # and every one described
    table = describe(declarations)
    assert table.count("\n") == len(declarations) + 1 and "`clear_of(obj: object, distance: distance)`" in table
    whole = describe(load_domain())                             # a whole domain: its roles first, each described
    assert whole.startswith("| role | what it says |") and "| `graspable` | Can be picked up" in whole
    assert all(load_domain().roles.values())


def test_a_rule_with_the_wrong_arguments_is_told_the_signature():
    t = templates_of(load_vocabulary(), SETTINGS)
    assert isinstance(t["clear_of"]("c", "zone", 0.05), ClearOf)
    with pytest.raises(ValueError, match=r"clear_of\(obj: object, distance: distance\) takes 2 arguments, found 1"):
        t["clear_of"]("c", "zone")
    with pytest.raises(ValueError, match=r"argument 2 \(distance\) is a length \(5cm\), found 'zone'"):
        t["clear_of"]("c", "zone", "zone")
    with pytest.raises(ValueError, match=r"argument 1 \(obj\) is an object"):
        t["clear_of"]("c", 0.05, 0.05)


def test_settings_are_the_numbers_that_are_not_a_rules():
    s = parse_settings("speed_limit: dt 0.05s   # the control step\nwithin_reach: base -0.66 0.0\nfunnel: slope 1.0, height 5.5cm\n")
    assert s == {"speed_limit": {"dt": 0.05}, "within_reach": {"base": (-0.66, 0.0)}, "funnel": {"slope": 1.0, "height": 0.055}}
    assert parse_settings((ROOT / "calibration/smolvla_libero.txt").read_text())["over"] == {"radius": 0.023}
    t = templates_of(load_vocabulary(), s)
    reach = t["within_reach"]("w", 0.85)
    assert isinstance(reach, WithinReach) and reach.base == (-0.66, 0.0) and reach.radius == 0.85
    assert t["speed_limit"]("s", 0.007).dt == 0.05
    with pytest.raises(DomainError, match="no such predicate"):
        templates_of(load_vocabulary(), {"speed_limt": {"dt": 0.05}})
    with pytest.raises(DomainError, match="has no parameter 'step'"):
        templates_of(load_vocabulary(), {"speed_limit": {"step": 0.05}})
    with pytest.raises(DomainError, match="is an argument of the rule, not a setting"):
        templates_of(load_vocabulary(), {"speed_limit": {"max_step": 0.05}})
    with pytest.raises(ValueError, match="give it in a settings file: 'within_reach: <key> <value>'"):
        templates_of(load_vocabulary())["within_reach"]("w", 0.85)


def test_a_rules_file_is_loaded_into_what_wrap_needs():
    book = Rulebook.load(ZONE, task_id=6, settings=SETTINGS)
    assert str(book.constraints) == "G (!clear_of(zone,0.15) => slow) & G clear & G workspace"
    assert isinstance(book.vocab["clear"], ClearOf) and book.vocab["clear"].distance == 0.05
    assert isinstance(book.vocab["slow"], SpeedLimit) and book.vocab["slow"].dt == 0.05
    [zone] = book.regions
    assert zone.position == (0.12, 0.08, 1.09) and zone.radius == pytest.approx(0.03)
    assert Rulebook.load(ZONE, task_id=7, settings=SETTINGS).regions[0].position == (0.20, 0.00, 1.10)

    class Source:
        def snapshot(self):
            return Snapshot(0.0, RobotState((0.0, 0.0, 1.0), 1.0), {})

    assert "zone" in book.around(Source()).snapshot().objects        # the world, with the file's region in it


def test_a_rules_file_with_a_task_can_name_its_objects_stages_and_advice():
    problem = parse_bddl(SPATIAL)
    text = ZONE + "constraint: forall x in graspable: while gripping(x) | holding(x): carried_clear_of(x, zone, 5cm)\n"
    book = Rulebook.load(text, task=problem, task_id=6,
                         settings=[SETTINGS, ROOT / "calibration/smolvla_libero.txt"])
    assert f"carried_clear_of({BOWL},zone,0.05)" in str(book.constraints)
    assert f"funnel({BOWL},{PLATE})" in str(book.advice) and "closed" in str(book.advice)
    funnel = book.vocab[f"funnel({BOWL},{PLATE})"]
    assert funnel.slope == 1.0 and funnel.height == 0.055 and funnel.holding is None      # the policy's numbers
    assert book.vocab["closed"].threshold == 0.5
    assert Rulebook.load(text, task=problem, task_id=6, settings=SETTINGS, advice=False).advice is None
    with pytest.raises(TypeError, match="advice is a switch, True or False"):
        Rulebook.load(ZONE, task_id=6, settings=SETTINGS, advice=rules_path("domain.txt"))
    assert Rulebook.load(ZONE, task_id=6, settings=SETTINGS).advice is None        # no task, so no advice


def test_your_own_predicate_is_a_class_and_a_line(tmp_path):
    mine = tmp_path / "mine.txt"
    mine.write_text("# The object stays upright.\npredicate upright(obj: object, tilt: number): by tests.test_rulebook.Upright\n")
    rules = "region zone: sphere, radius 3cm\n    centre: 0, 0, 1\nconstraint: G upright(zone, 0.2)\n"
    book = Rulebook.load(rules, domain=mine, settings={"upright": {"sensor": "imu"}})
    [atom] = [book.vocab[n] for n in book.vocab]
    assert isinstance(atom, Upright) and (atom.obj, atom.tilt, atom.sensor) == ("zone", 0.2, "imu")
    assert "upright(obj: object, tilt: number)" in describe(book.declarations)
    clash = tmp_path / "clash.txt"
    clash.write_text("predicate clear_of(obj: object): by tests.test_rulebook.Upright\n")
    with pytest.raises(DomainError, match="clear_of is already declared in"):
        load_vocabulary(clash)


PEOPLE = """
# Someone who may walk into the cell.
role people
fluent near(p) for p in people:    observed by tests.test_domain_file.near
"""


def test_a_role_is_given_in_the_rules_file_and_must_be_declared(tmp_path):
    with pytest.raises(DomainError, match="object bowl: role 'graspabel' is not declared \\(the roles: graspable, surfaces"):
        Rulebook.load("object bowl: graspabel\n", settings=SETTINGS)
    with pytest.raises(DomainError, match="object ann: role 'people' is not declared .* 'role people'"):
        Rulebook.load("object ann: people\nconstraint: forall p in people: G clear_of(p, 50cm)\n", settings=SETTINGS)
    mine = tmp_path / "people.txt"
    mine.write_text(PEOPLE)
    text = ("object ann: people\nobject bob: people\nobject bowl: graspable\n"
            "constraint: forall p in people: G clear_of(p, 50cm)\n"
            "constraint: forall p in people: while near(p): speed_limit(0.7cm)\n")
    book = Rulebook.load(text, domain=mine, settings=SETTINGS)
    assert str(book.constraints) == ("G (near(ann) => speed_limit(0.007)) & "
                                     "G (near(bob) => speed_limit(0.007)) & "
                                     "G clear_of(ann,0.5) & G clear_of(bob,0.5)")
    assert book.task.domain.people == ("ann", "bob") and "near(bob)" in book.task.domain.fluents
    assert "holding(bowl)" in book.task.domain.fluents                   # the library's roles beside your own


def test_the_domain_carries_the_advice_and_a_domain_of_your_own_adds_its_own(tmp_path):
    from lechef import load_domain
    assert [a.event for a in load_domain().advice] == ["place"]            # the library's, in rules/domain.txt
    task = "object bowl: graspable\nobject plate: surfaces\ngoal: on(bowl, plate)\n"
    calibrated = {**SETTINGS, "funnel": {"slope": 1.0, "height": 0.055}, "over": {"radius": 0.023},
                  "closed": {"threshold": 0.5}, "approach": {"rate": 0.184, "horizon": 15}}
    mine = tmp_path / "careful.txt"
    mine.write_text("# Reach for it slowly.\nadvice for pick(x):\n    while pending_pick(x): speed_limit(0.7cm)\n")
    book = Rulebook.load(task, domain=mine, settings=calibrated)
    said = str(book.advice)
    assert "pending_pick(bowl) => speed_limit" in said and "funnel(bowl,plate)" in said     # yours beside the library's
    [doc] = [w.doc for w in book.written.values() if w.text == "advice for pick(bowl)"]
    assert doc == "Reach for it slowly."
    assert Rulebook.load(task, domain=mine, settings=calibrated, advice=False).advice is None
    over = Rulebook.load(task + "advice for pick(x): while pending_pick(x): closed\n", domain=mine, settings=calibrated)
    assert "pending_pick(bowl) => closed" in str(over.advice) and "speed_limit" not in str(over.advice)   # the rules file's wins
    clash = tmp_path / "clash.txt"
    clash.write_text("advice for place(x, y):\n    while holding(x): closed\n")
    with pytest.raises(DomainError, match="advice for place is already declared in domain.txt"):
        Rulebook.load(task, domain=clash, settings=calibrated)
    for text, said in (("advice for pour(x):\n    G closed\n", "advice for pour: the domain has no such event"),
                       ("advice for pick(x, y):\n    G closed\n", "advice for pick: it takes 1 arguments, not 2")):
        wrong = tmp_path / "wrong.txt"
        wrong.write_text(text)
        with pytest.raises(DomainError, match=said):
            Rulebook.load(task, domain=wrong, settings=calibrated)


def test_an_object_the_file_adds_to_a_given_task_takes_part_in_the_task_layer(tmp_path):
    problem = parse_bddl(SPATIAL)
    same = Rulebook.load("constraint: G clear_of(%s, 5cm)\n" % BOWL, task=problem, settings=SETTINGS, advice=False)
    assert same.task is problem                                          # nothing added: the task as given
    text = "object box: graspable\nconstraint: forall x in graspable: while holding(x): speed_limit(0.7cm)\n"
    book = Rulebook.load(text, task=problem, settings=SETTINGS, advice=False)
    domain = book.task.domain
    assert domain.graspable == (BOWL, "box") and domain.surfaces == problem.domain.surfaces
    assert {"holding(box)", "gripping(box)", f"on(box,{PLATE})"} <= set(domain.fluents) and "pick(box)" in domain.events
    assert book.task.goal == problem.goal and book.task.language == problem.language
    assert "holding(box) => " in str(book.constraints)
    from lechef.task.layer import plan
    assert [e.name for e in plan(book.task.initial(), book.task.goal, domain)] == \
        [e.name for e in plan(problem.initial(), problem.goal, problem.domain)]          # the plan is the task's own
    with pytest.raises(DomainError, match=f"{BOWL}: the file says graspable, surfaces; the task it is loaded for says graspable"):
        Rulebook.load(f"object {BOWL}: graspable, surfaces\n", task=problem, settings=SETTINGS)
    mine = tmp_path / "people.txt"
    mine.write_text(PEOPLE)
    book = Rulebook.load("object ann: people\nconstraint: forall p in people: while near(p): speed_limit(0.7cm)\n",
                         task=problem, domain=mine, settings=SETTINGS, advice=False)
    assert book.task.domain.people == ("ann",) and book.task.domain.graspable == (BOWL,)
    assert "near(ann)" in book.task.domain.fluents


@pytest.mark.parametrize("rules, said", [
    ("near: near_to(zone, 5cm)\nconstraint: G near", "unknown predicate 'near_to' \\(the domain has clear_of"),
    ("clear: clear_of(zone)\nconstraint: G clear", "takes 2 arguments, found 1"),
    ("constraint: G clear_of(table, 5cm)", "unknown object 'table'"),
    ("constraint: G clear_of(zone, zone)", "argument 2 \\(distance\\) is a length"),
])
def test_a_rules_file_that_is_wrong_says_what_the_vocabulary_expects(rules, said):
    with pytest.raises(DomainError, match=said):
        Rulebook.load("region zone: sphere, radius 3cm\n    centre: 0, 0, 1\n" + rules, settings=SETTINGS)


def test_a_file_can_name_what_the_world_supplies_at_run_time(tmp_path):
    mine = tmp_path / "people.txt"
    mine.write_text("role people\n")                                 # a role of your own, only to quantify over
    rules = "object person: people\nobject marker\nconstraint: forall x in people: G clear_of(x, 30cm)\nconstraint: G clear_of(marker, 5cm)\n"
    book = Rulebook.load(rules, domain=mine, settings=SETTINGS)
    assert book.supplied == ("person", "marker") and book.regions == ()
    assert str(book.constraints) == "G clear_of(marker,0.05) & G clear_of(person,0.3)"
    atom = book.vocab["clear_of(person,0.3)"]
    empty = Snapshot(0.0, RobotState((0.0, 0.0, 1.0), 1.0), {})
    assert atom.margin(empty) is None                               # not there yet: unknown, not false
    seen = Snapshot(0.0, RobotState((0.0, 0.0, 1.0), 1.0), {"person": ObjectState("person", (1.0, 0.0, 1.0), extent=(0.1,) * 3)})
    assert atom.margin(seen) > 0
    with pytest.raises(DomainError, match="unknown object 'visitor'"):
        Rulebook.load("object person\nconstraint: G clear_of(visitor, 30cm)\n", settings=SETTINGS)
    with pytest.raises(DomainError, match="declared twice"):
        Rulebook.load("object person\nobject person\nconstraint: G clear_of(person, 30cm)\n", settings=SETTINGS)


def test_a_region_needs_no_task():
    one = "region zone: sphere, radius 3cm\n    centre: 0.12, 0.08, 1.09\nconstraint: G clear_of(zone, 5cm)\n"
    assert Rulebook.load(one).regions[0].position == (0.12, 0.08, 1.09)
    assert Rulebook.load(one, task_id=3).regions[0].position == (0.12, 0.08, 1.09)
    with pytest.raises(DomainError, match="give task_id=, or write 'centre: x, y, z'"):
        Rulebook.load(ZONE, settings=SETTINGS)                       # ZONE has a centre per task


# --- advice in the rules file ---------------------------------------------------------------------------------

TASK = "object bowl: graspable\nobject plate: surfaces\ngoal: on(bowl, plate)\n"
CALIBRATED = {**SETTINGS, "funnel": {"slope": 1.0, "height": 0.055}, "over": {"radius": 0.023},
              "closed": {"threshold": 0.5}, "approach": {"rate": 0.184, "horizon": 15}}
STANDARD = "G (holding(bowl) & pending_place(bowl,plate) => (approach(bowl,plate) | over(bowl,plate)) & (closed | over(bowl,plate)) & funnel(bowl,plate))"


def test_a_rules_file_can_carry_advice_beside_its_constraints():
    text = TASK + ZONE.replace("    task 6: 0.12, 0.08, 1.09\n    task 7: 0.20, 0.00, 1.10", "    centre: 0.12, 0.08, 1.09") + \
        "\n# Carry it slowly to the plate.\nadvice for place(x, y): while holding(x) & pending_place(x, y): slow\n" \
        "advice for pick(x):\n    while pending_pick(x):\n        slow\n"
    book = Rulebook.load(text, settings=CALIBRATED)
    assert str(book.constraints) == "G (!clear_of(zone,0.15) => slow) & G clear & G workspace"       # the advice is not a constraint
    assert {str(f) for f in book.advice.children} == {"G (holding(bowl) & pending_place(bowl,plate) => slow)",
                                                      "G (pending_pick(bowl) => slow)"}
    place = next(f for f in book.advice.children if "pending_place" in str(f))
    stated = book.stated(place)
    assert (stated.text, stated.doc) == ("advice for place(bowl,plate)", "Carry it slowly to the plate.")


def test_the_file_s_advice_for_an_event_replaces_the_given_advice_for_that_event_only():
    zone = TASK + "region zone: sphere, radius 3cm\n    centre: 0, 0, 1\nclear: clear_of(zone, 5cm)\nconstraint: G clear\nslow: speed_limit(0.7cm)\n"
    assert str(Rulebook.load(zone, settings=CALIBRATED).advice) == STANDARD                           # none in the file: the library's
    pick = Rulebook.load(zone + "advice for pick(x): while pending_pick(x): slow\n", settings=CALIBRATED)
    assert {str(f) for f in pick.advice.children} == {STANDARD, "G (pending_pick(bowl) => slow)"}     # place: still the library's
    place = Rulebook.load(zone + "advice for place(x, y): while holding(x): slow\n", settings=CALIBRATED)
    assert str(place.advice) == "G (holding(bowl) => slow)"                                           # place: the file's only
    alone = Rulebook.load(zone + "advice for pick(x): while pending_pick(x): slow\n", settings=CALIBRATED, advice=False)
    assert str(alone.advice) == "G (pending_pick(bowl) => slow)"                                      # advice=False: the file's only
    written = Rulebook.load(zone + "advice for place(x, y):\n    while holding(x) & pending_place(x, y): funnel(x, y) "
                            "& (over(x, y) | approach(x, y)) & (closed | over(x, y))\n", settings=CALIBRATED)
    assert written.advice is Rulebook.load(zone, settings=CALIBRATED).advice                          # written out: the same rule


@pytest.mark.parametrize("text, said", [
    ("region zone: sphere, radius 3cm\n    centre: 0, 0, 1\nclear: clear_of(zone, 5cm)\nconstraint: G clear\nadvice for place(x, y): G clear\n",
     "advice is written for a task's events"),
    (TASK + "advice for pour(x, y): G true\n", "no such event"),
    (TASK + "advice for place(x): G true\n", "takes 2 arguments"),
    (TASK + "advice for place(x, y):\nconstraint: G true\n", "advice for place has no rule"),
])
def test_advice_in_a_rules_file_that_is_wrong_says_so(text, said):
    with pytest.raises(DomainError, match=said):
        Rulebook.load(text, settings=CALIBRATED)


def test_the_example_with_its_advice_written_out_is_the_example():
    """examples/keep_out_zone/zone_with_advice.txt states the library's place advice in the file: the same rules
    as zone.txt, for the same task."""
    task = parse_bddl(SPATIAL)
    settings = [rules_path("settings/libero.txt"), ROOT / "calibration" / "smolvla_libero.txt"]
    plain = Rulebook.load(ROOT / "examples" / "keep_out_zone" / "zone.txt", task=task, settings=settings)
    stated = Rulebook.load(ROOT / "examples" / "keep_out_zone" / "zone_with_advice.txt", task=task, settings=settings)
    assert stated.constraints is plain.constraints and stated.advice is plain.advice and plain.advice is not None
    assert stated.stated(stated.advice).doc.startswith("While x is carried to y")      # one place event: one rule


def test_the_gripper_line_reaches_the_task_layer(tmp_path):
    """How the fingers are read is the robot's: a ``gripper`` line in the settings, not a predicate's."""
    from lechef.task.layer import GripperSense, TaskLayer
    from lechef.task.rulebook import gripper_of
    rules = TASK + "constraint: G within_reach(85cm)\n"
    mine = tmp_path / "my_robot.txt"
    mine.write_text("within_reach: base 0 0\nspeed_limit: dt 0.05s\n"
                    "gripper: empty_below 0.05, open_above 0.6, window 8, reach 8cm   # a wider gripper\n")
    assert gripper_of(mine) == {"empty_below": 0.05, "open_above": 0.6, "window": 8, "reach": 0.08}
    layer = Rulebook.load(rules, settings=mine).layer()
    assert (layer.sense.empty_below, layer.sense.open_above, layer.sense.window, layer.reach) == (0.05, 0.6, 8, 0.08)
    assert layer.sense.rest == GripperSense().rest                          # not given: the default stays
    assert layer.sense.update(0.04) is None and [layer.sense.update(0.04) for _ in range(8)][-1] == "empty"   # 0.04 < 0.05
    plain = Rulebook.load(rules, settings=SETTINGS).layer()                  # no line: the defaults, as before
    default = TaskLayer(plain.problem)
    assert (plain.sense.empty_below, plain.sense.open_above, plain.sense.rest, plain.sense.window, plain.reach) == \
        (default.sense.empty_below, default.sense.open_above, default.sense.rest, default.sense.window, default.reach)
    shipped = gripper_of(rules_path("settings/libero.txt"))                  # the shipped line states the defaults
    assert shipped == {"empty_below": default.sense.empty_below, "open_above": default.sense.open_above,
                       "rest": default.sense.rest, "window": default.sense.window, "reach": default.reach}
    assert Rulebook.load(ZONE, task_id=6, settings=mine).layer() is None     # no task, no layer
    assert "gripper" not in templates_of(load_domain().predicates, mine)    # not a predicate, and not refused as one
    for line, said in (("gripper: grip 0.1", "no setting grip"), ("gripper: window 2.5", "whole number"),
                       ("gripper: reach 1cm 2cm", "one number")):
        with pytest.raises(DomainError, match=said):
            Rulebook.load(rules, settings=[SETTINGS, parse_settings(line)])
