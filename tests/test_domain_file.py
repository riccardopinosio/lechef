"""The domain file, ``rules/domain.txt``: the migration from the
hard-coded generator, the checks made when a file is read, roles declared in the file, and recognisers
and observers found in Python by the module and name the file gives them."""

import pytest

from lechef import Polarity, Predicate
from lechef.task.layer import Domain, Problem, TaskLayer, parse_bddl, plan, rules_path, with_layer
from lechef.task.configuration import DomainError, merge, parse_domain

from .legacy_domain import legacy_domain
from .test_ec import BOWL, PLATE, SPATIAL, run, world

CABINET = "white_cabinet_1"
ROLES = [
    dict(graspable=[BOWL], surfaces=[PLATE]),
    dict(graspable=[BOWL, "cup", PLATE], surfaces=[PLATE, "table", BOWL], containers=["basket"]),
    dict(graspable=[BOWL, "cup"], containers=[f"{CABINET}_top_region", f"{CABINET}_bottom_region", "basket"],
         openable=[f"{CABINET}_top_region", f"{CABINET}_bottom_region", "microwave"],
         switches=["stove", "lamp"], surfaces=["table"]),
    dict(openable=["microwave"], containers=["microwave"], graspable=["mug"]),
    dict(),
]


@pytest.mark.parametrize("roles", ROLES)
def test_the_file_gives_the_hard_coded_domain_event_for_event_in_order(roles):
    old_events, old_fluents = legacy_domain(**roles)
    new = Domain(**roles)
    assert list(new.events.items()) == list(old_events.items())
    # Added since the migration, on purpose: gripping(x), the early switch for carried-load constraints.
    added = {f"gripping({x})" for x in roles.get("graspable", [])}
    assert set(new.fluents) == set(old_fluents) | added and len(new.fluents) == len(old_fluents) + len(added)


def test_two_drawers_plan_as_before():
    text = """
  (:init
    (Open white_cabinet_1_bottom_region)
  )

  (:goal
    (And (Close white_cabinet_1_bottom_region) (Open white_cabinet_1_top_region))
  )

)
"""
    p = parse_bddl(text)
    assert [e.name for e in plan(p.initial(), p.goal, p.domain)] == [
        "close(white_cabinet_1_bottom_region)", "open(white_cabinet_1_top_region)"]


def test_the_standard_file_is_found_and_read():
    assert rules_path().name == "domain.txt" and Domain().rules.source == "domain.txt"
    heads = [e.head for e in Domain().rules.events]
    assert heads == ["pick", "place", "put_in", "open", "close", "turn_on", "release", "slip"]


def test_only_recognised_events_happen_and_only_planned_ones_are_pending():
    d = Domain(graspable=["bowl"], surfaces=["plate"], openable=["drawer"], switches=["stove"])
    t = d.templates()
    assert {k for k in t if k.startswith("happens_")} == {"happens_pick", "happens_release", "happens_slip"}
    assert {k for k in t if k.startswith("pending_")} == {
        "pending_pick", "pending_place", "pending_open", "pending_close", "pending_turn_on"}
    assert t["happens_pick"]("x").polarity is Polarity.SOMETIME and t["pending_place"]("x").polarity is Polarity.THROUGHOUT
    layer = TaskLayer(parse_bddl(SPATIAL))
    layer.step(world((0.0, 0.0, 0.95), 0.98, (0.0, 0.0, 0.93)))
    flags = layer.flags()
    assert f"happens_place({BOWL},{PLATE})" not in flags and f"pending_release({BOWL})" not in flags
    assert flags[f"happens_pick({BOWL})"] is False and flags[f"pending_pick({BOWL})"] is True


# --- checks when a file is read -----------------------------------------------

BASE = """
role graspable
role surfaces
fluent handempty: true unless holding(*)
fluent holding(x) for x in graspable
fluent on(x, y) for x in graspable, y in surfaces:  observed by lechef.task.observers.observe_resting_on
"""


def domain(blocks, base=BASE):
    return Domain(graspable=["bowl"], surfaces=["plate"], rules=base + blocks)


@pytest.mark.parametrize("blocks, message", [
    ("event pick(x) for x in graspable:\n    requires handempty\n    initiates holding(x)\n",
     "say how it is known"),
    ("event pick(x) for x in graspable:\n    requires handempty\n    initiates holding(x)\n    recognised by senses.eyes\n",
     "recognised by: cannot find senses.eyes in Python"),
    ("event pick(x) for x in graspable:\n    requires handempty\n    initiates holding(x)\n    known by its effects\n",
     "none of them is observed: it can never be known"),
    ("event pick(x) for x in graspable:\n    initiates lifted(x)\n    recognised by lechef.task.recognisers.recognise_grasp\n",
     "lifted is not a declared fluent"),
    ("event place(x, y) for x in graspable, y in surfaces:\n    initiates on(x, z)\n    known by its effects\n",
     "'z' in on(...) is not bound"),
    ("event place(x, y) for x in graspable, y in surfaces:\n    requires on(x, *)\n    initiates on(x, y)\n"
     "    known by its effects\n", "only an effect can use"),
    ("event place(x, y) for x in graspable, y in surfaces where near(x, y):\n    initiates on(x, y)\n"
     "    known by its effects\n", "relation near is not declared"),
    ("relation near(x, y): by lechef.task.layer.near\n", "relation near: cannot find lechef.task.layer.near in Python"),
    ("relation near(x, y)\n", "expected 'relation name(a, b): by module.function'"),
    ("fluent seen(x) for x in grasable\n", "role 'grasable' is not declared (the roles: graspable, surfaces)"),
    ("event peek(x) for x in people:\n    initiates holding(x)\n    known by its effects\n",
     "role 'people' is not declared"),
    ("role graspable\n", "role graspable declared twice"),
    ("fluent free: true unless busy(*)\n", "busy is not a declared fluent"),
    ("event place(x, y) for x in graspable, y in surfaces:\n    initiates on(x)\n    known by its effects\n",
     "on takes 2 arguments, not 1"),
    ("event place(x, y) for x in graspable, y in surfaces:\n    initiates on(x, y)\n    known by its effects\n"
     '    says "put the {x} on the {z}"\n', "says {z}"),
    ("exogenous event drop(x) for x in graspable:\n    terminates holding(x)\n    recognised by lechef.task.recognisers.recognise_fingers_open\n"
     '    says "drop the {x}"\n', "never planned, so it says nothing"),
    ("event pick(x) for x in graspable:\n    requires handempty\n    jumps\n", "not a line of an event block"),
    ("    requires handempty\n", "outside an event block"),
    ("event pick(x, y) for x in graspable:\n    recognised by lechef.task.recognisers.recognise_grasp\n", "bind each argument once"),
])
def test_a_file_that_cannot_be_used_is_refused_with_its_line(blocks, message):
    with pytest.raises(DomainError, match=r"line \d+|<domain>") as caught:
        domain(blocks)
    assert message in str(caught.value)


def test_an_observer_must_exist():
    with pytest.raises(DomainError, match="observed by: cannot find senses.camera in Python"):
        domain("", base="role graspable\nrole surfaces\n"
                        "fluent on(x, y) for x in graspable, y in surfaces: observed by senses.camera\n")


def test_an_effect_on_an_object_outside_the_fluent_s_roles_is_refused():
    blocks = "event put(x, y) for x in surfaces, y in graspable:\n    initiates on(x, y)\n    known by its effects\n"
    with pytest.raises(DomainError, match=r"on\(plate,bowl\) is not a fluent of this domain"):
        domain(blocks)


def test_comments_and_quotes():
    rules = parse_domain(BASE + 'event place(x, y) for x in graspable, y in surfaces:   # a comment\n'
                         '    initiates on(x, y)   # another\n    known by its effects\n'
                         '    says "put # here"\n')
    assert rules.events[0].says == "put # here"


# --- recognisers and observers by module and name -------------------------------

CALLS: list = []


@with_layer
def bump(layer, world, fingers, doubts, candidates):
    CALLS.append((layer.t, candidates))
    return ("bowl",) if layer.t == 2 else None


def test_a_new_recogniser_named_by_the_file_drives_a_new_event():
    """A domain with a ``nudge`` recognised by a recogniser the file names:
    the layer's step is a loop over what the file asks for."""
    CALLS.clear()
    text = BASE + ("fluent nudged(x) for x in graspable\n"
                   "exogenous event nudge(x) for x in graspable:\n    initiates nudged(x)\n"
                   "    recognised by tests.test_domain_file.bump\n")
    d = Domain(graspable=["bowl"], surfaces=["plate"], rules=text)
    assert d.recognised == {"nudge": "tests.test_domain_file.bump"}
    assert set(d.observed) == {"lechef.task.observers.observe_resting_on"}
    layer = TaskLayer(Problem(goal=(("nudged(bowl)", True),), facts=(), domain=d))
    happened = [[e.name for e in layer.step(world((0, 0, 1), 0.98, (0, 0, 0.93)))[0].happened] for _ in range(4)]
    assert happened == [[], [], ["nudge(bowl)"], []] and [t for t, _ in CALLS] == [0, 1, 2, 3]
    assert CALLS[0][1] == (("bowl",),)                   # the events it may recognise: nudge's, grounded
    assert layer.state["nudged(bowl)"] is True and layer.planned.done


# --- a domain of your own beside the library's: a role, a fluent, an event, in the plain way --------------------

def near(world, person):
    """``near(p)``: the person is within half a metre of the hand; not seen, not said."""
    o = world.object(person)
    if o is None:
        return None
    ee = world.robot.ee_position
    return sum((a - b) ** 2 for a, b in zip(ee, o.position)) ** 0.5 < 0.5


class Approaching:
    """``approaching(p)``: nearer than at the last step. A class: the layer makes one per episode."""

    made = 0

    def __init__(self):
        type(self).made += 1
        self.last: dict = {}

    def __call__(self, world, person):
        o = world.object(person)
        if o is None:
            return None
        d = sum((a - b) ** 2 for a, b in zip(world.robot.ee_position, o.position)) ** 0.5
        before, self.last[person] = self.last.get(person), d
        return None if before is None else d < before


def arrived(world, person):
    return world.object(person) is not None


MINE = """
# Someone who may walk into the cell.
role people

fluent near(p) for p in people:           observed by tests.test_domain_file.near
fluent approaching(p) for p in people:    observed by tests.test_domain_file.Approaching
fluent present(p) for p in people

exogenous event arrive(p) for p in people:
    requires !present(p)
    initiates present(p)
    recognised by tests.test_domain_file.arrived
"""


def scene(person_at=None, ee=(0.0, 0.0, 1.0)):
    from lechef import RobotState, Snapshot, sphere

    objects = {"bowl": sphere("bowl", (0.3, 0.0, 0.9), 0.05)}
    if person_at is not None:
        objects["ann"] = sphere("ann", person_at, 0.2)
    return Snapshot(0.0, RobotState(ee, 0.98), objects)


def test_a_domain_of_your_own_adds_a_role_with_its_fluents_and_events(tmp_path):
    mine = tmp_path / "people.txt"
    mine.write_text(MINE)
    d = Domain(graspable=["bowl"], people=["ann"], rules=[mine])
    assert list(d.roles) == ["graspable", "surfaces", "containers", "openable", "switches", "people"]
    assert d.people == ("ann",) and d.graspable == ("bowl",)
    assert {"near(ann)", "approaching(ann)", "present(ann)", "holding(bowl)"} <= set(d.fluents)
    assert "arrive(ann)" in d.events and d.events["arrive(ann)"].exogenous
    assert d.rules.roles["people"] == "Someone who may walk into the cell."
    made = Approaching.made
    layer = TaskLayer(Problem((), (), d))
    assert Approaching.made == made + 1                       # one instance for the episode
    layer.step(scene())                                       # nobody there: nothing seen, nothing happened
    assert layer.state["near(ann)"] is False and layer.state["present(ann)"] is False and not layer.tracked.happened
    tracked = layer.track(scene((2.0, 0.0, 1.0)))
    assert [e.name for e in tracked.happened] == ["arrive(ann)"] and layer.state["present(ann)"] is True
    assert layer.state["near(ann)"] is False and layer.state["approaching(ann)"] is False     # first sight: no "before"
    tracked = layer.track(scene((0.4, 0.0, 1.0)))
    assert not tracked.happened                                  # arrive needs !present: it is not asked again
    assert layer.state["near(ann)"] is True and layer.state["approaching(ann)"] is True
    layer.step(scene((0.45, 0.0, 1.0)))
    assert layer.state["approaching(ann)"] is False
    layer.reset()
    assert Approaching.made == made + 2 and layer.state["present(ann)"] is False


def test_a_role_the_domain_does_not_declare_is_refused():
    with pytest.raises(DomainError, match="role 'graspabel' is not declared in the domain"):
        Domain(graspabel=["bowl"])
    with pytest.raises(DomainError, match="role 'people' is not declared in the domain"):
        Problem.of({"ann": ["people"]})


def test_a_name_declared_in_two_domain_files_is_refused(tmp_path):
    for text, message in (("role graspable\n", "role graspable is already declared in domain.txt"),
                          ("fluent holding(x) for x in graspable\n", "fluent holding is already declared"),
                          ("predicate closed: by lechef.world.predicates.GripperClosed\n", "predicate closed is already declared")):
        clash = tmp_path / "clash.txt"
        clash.write_text(text)
        with pytest.raises(DomainError, match=message):
            Domain(rules=[clash])


def test_the_hand_is_empty_unless_the_file_says_what_it_holds():
    d = Domain(graspable=["bowl", "cup"])
    assert d.unless == {"handempty": ("holding(bowl)", "holding(cup)")}
    assert d.initial()["handempty"] is True and d.initial(["holding(cup)"])["handempty"] is False
    assert Domain().initial() == {"handempty": True}


def test_merge_checks_the_files_together():
    own = parse_domain("fluent seen(x) for x in graspable\n", "own.txt", complete=False)
    with pytest.raises(DomainError, match="role 'graspable' is not declared"):
        parse_domain("fluent seen(x) for x in graspable\n", "own.txt")
    both = merge([parse_domain(BASE, "base.txt", complete=False), own])
    assert [f.head for f in both.fluents] == ["handempty", "holding", "on", "seen"] and both.source == "base.txt, own.txt"


def test_the_sensors_observe_only_what_the_file_says_they_observe():
    text = """
  (:goal
    (And (Open microwave_1))
  )

)
"""
    seen = {"open(microwave_1)": True, "handempty": False}
    layer = TaskLayer(parse_bddl(text), sensors=lambda w: seen)
    _, planned = layer.step(world((0, 0, 1), 0.98, (0, 0, 0.93)))
    assert layer.state["open(microwave_1)"] is True and planned.done
    assert layer.state["handempty"] is True              # not the sensors' to say


# --- the README's people.txt, whole (and one more fact, near, from the test above): a role, an observed fact,
# events and the fact they change, a predicate, advice ---

def left(world, person):
    return world.object(person) is None


class Below(Predicate):
    """The hand below a height (metres, world frame)."""
    polarity = Polarity.THROUGHOUT
    differentiable = True
    moves_with_arm = True
    unit = "m"

    def __init__(self, name, height):
        self.name, self.height = name, height

    def margin(self, world):
        return self.height - world.robot.ee_position[2]

    def margin_tensor(self, ee, gripper, world):
        return self.height - ee[..., 2]


README_PEOPLE = MINE + """
exogenous event leave(p) for p in people:
    requires present(p)
    terminates present(p)
    recognised by tests.test_domain_file.left

predicate below(height: distance): by tests.test_domain_file.Below

advice for pick(x):
    while pending_pick(x): speed_limit(1cm)
"""
README_RULES = """
object ann: people
object bowl: graspable
object plate: surfaces
goal: on(bowl, plate)

constraint: forall p in people: G clear_of(p, 50cm)
constraint: forall p in people: while !clear_of(p, 1m): speed_limit(0.7cm)     # near: read along the planned motion
constraint: forall p in people: while approaching(p): speed_limit(0.7cm)       # a fact: on once it is observed
constraint: forall p in people: while present(p): below(1.2m)
"""


def test_the_readme_s_people_domain_loads_and_runs(tmp_path):
    import torch

    from lechef import Rulebook

    mine = tmp_path / "people.txt"
    mine.write_text(README_PEOPLE)
    book = Rulebook.load(README_RULES, domain=mine)
    assert str(book.constraints) == ("G (!clear_of(ann,1) => speed_limit(0.007)) & G (approaching(ann) => speed_limit(0.007)) & "
                                     "G (present(ann) => below(1.2)) & G clear_of(ann,0.5)")   # 0.7cm reads as 0.007
    kinds = {name: book.vocab[name].kind for name in book.vocab}
    assert kinds["clear_of(ann,1)"] == "arm" and kinds["approaching(ann)"] == "state"     # foreseen; a switch
    # the user's advice for pick beside the library's for place
    assert "pending_pick(bowl) => speed_limit(0.01)" in str(book.advice) and "funnel(bowl,plate)" in str(book.advice)
    below = book.vocab["below(1.2)"]
    assert isinstance(below, Below) and below.kind == "arm"
    assert below.margin(scene(ee=(0.0, 0.0, 1.0))) == pytest.approx(0.2)
    path = torch.tensor([[0.0, 0.0, 1.1], [0.0, 0.0, 1.3]])
    assert below.margin_tensor(path, torch.zeros(2), scene()).tolist() == pytest.approx([0.1, -0.1])
    layer = TaskLayer(book.task)
    layer.step(scene())
    assert layer.state["present(ann)"] is False
    assert [e.name for e in layer.step(scene((2.0, 0.0, 1.0)))[0].happened] == ["arrive(ann)"]
    assert layer.state["present(ann)"] is True and layer.flags()["happens_arrive(ann)"] is True
    assert [e.name for e in layer.step(scene())[0].happened] == ["leave(ann)"] and layer.state["present(ann)"] is False
