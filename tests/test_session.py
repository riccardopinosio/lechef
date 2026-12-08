"""A session: the pieces a chef needs in one place, and wrap given a rulebook (lechef.session)."""

import types

import pytest
import torch

from lechef import DeltaEE, ObjectState, RobotState, Rulebook, SamplerPatch, Session, Snapshot, wrap
from lechef.task.layer import TaskLayer, parse_bddl

from .test_ec import BOWL, PLATE, SPATIAL
from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG
from .test_guided import StubPolicy, euler

RULES = "region zone: sphere, radius 3cm\n    centre: 0.5, 0.05, 0.05\nconstraint: G clear_of(mug, 10cm)\n"


class World:
    def snapshot(self):
        return Snapshot(0.0, RobotState(START, 1.0),
                        {"mug": MUG, BOWL: ObjectState(BOWL, (0.3, 0.3, 0.92), extent=(0.04, 0.04, 0.025)),
                         PLATE: ObjectState(PLATE, (0.1, 0.2, 0.90), extent=(0.08, 0.08, 0.01))})


def pieces():
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    return StubPolicy(module, straight_past_the_mug()), SamplerPatch(module, action_dim=7)


def test_a_session_gives_its_task_and_settings_to_its_rulebooks_and_its_pieces_to_its_chefs():
    policy, adapter = pieces()
    session = Session(policy, DeltaEE(0.02), World(), task=parse_bddl(SPATIAL),
                      settings={"speed_limit": {"dt": 0.05}}, adapter=adapter)
    book = session.rulebook(RULES + "object mug\nslow: speed_limit(1cm)\nconstraint: forall x in graspable: while holding(x): slow\n")
    assert book.task is session.task and book.vocab["slow"].dt == 0.05 and book.advice is not None
    chef = session.chef(book, horizon=T)
    assert chef.book is book and isinstance(chef.layer, TaskLayer) and chef.advice is book.advice
    torch.manual_seed(0)
    chef.reset()
    action = chef.select_action({})                              # the chef reads the session's world itself
    assert action.shape[-1] == 7 and chef.stats.get("guided")
    assert "zone" in chef.last_snapshot.objects                  # with the file's region in it
    chef.close()
    plain = session.chef(RULES + "object mug\n", horizon=T, enabled=False)      # the policy alone: text works too
    assert not plain.enabled
    plain.close()
    with pytest.raises(NotImplementedError, match="your own control loop"):
        session.run(chef)


def test_wrap_takes_a_rulebook_or_the_pieces_one_by_one():
    policy, adapter = pieces()
    book = Rulebook.load(RULES + "object mug\n")
    chef = wrap(policy, book, DeltaEE(0.02), World(), adapter=adapter, horizon=T)
    assert chef.spec is book.constraints and chef.vocab is book.vocab and chef.book is book and chef.layer is None
    chef.close()
    old = wrap(policy, "G clear_of(mug, 10cm)", book.vocab, DeltaEE(0.02), adapter=adapter, horizon=T)
    assert old.book is None and str(old.spec) == str(book.constraints)
    old.close()
    with pytest.raises(TypeError, match="a rulebook brings its own vocabulary"):
        wrap(policy, book, book.vocab, DeltaEE(0.02), adapter=adapter)
    with pytest.raises(TypeError, match="wrap needs a vocabulary and a rollout"):
        wrap(policy, "G clear_of(mug, 10cm)", adapter=adapter)


def test_the_loader_takes_anything_with_a_task_and_settings():
    setting = types.SimpleNamespace(task=parse_bddl(SPATIAL), settings={"within_reach": {"base": (0.0, 0.0)}})
    book = Rulebook.load("w: within_reach(85cm)\nconstraint: G w\nconstraint: forall x in graspable: G clear_of(x, 1cm)\n", setting)
    assert book.vocab["w"].base == (0.0, 0.0) and BOWL in str(book.constraints)
    other = Rulebook.load("w: within_reach(85cm)\nconstraint: G w\n", setting, settings={"within_reach": {"base": (1.0, 1.0)}})
    assert other.vocab["w"].base == (1.0, 1.0)                   # what is given by name comes first


# --- the task stated in the rules file --------------------------------------------------------------------------

from lechef.task.layer import Problem          # noqa: E402
from lechef.task.configuration import DomainError   # noqa: E402
from lechef.session import NotInWorld  # noqa: E402

TASK = f"object {BOWL}: graspable\nobject {PLATE}: surfaces\ngoal: on({BOWL}, {PLATE})\n"
CARRY = "slow: speed_limit(1cm)\nconstraint: forall x in graspable: while gripping(x) | holding(x): slow\n"


def test_a_task_from_its_pieces_is_the_task_liberos_file_gives():
    ours, theirs = Problem.of({BOWL: ["graspable"], PLATE: ["surfaces"]}, [f"on({BOWL},{PLATE})"]), parse_bddl(SPATIAL)
    assert ours.goal == theirs.goal and ours.domain.roles == theirs.domain.roles
    assert ours.domain.fluents == theirs.domain.fluents and list(ours.domain.events) == list(theirs.domain.events)
    with pytest.raises(ValueError, match="no such fluent for these objects and roles"):
        Problem.of({BOWL: ["graspable"]}, [f"on({BOWL},{PLATE})"])


def test_a_rules_file_can_state_the_task_and_reads_as_with_liberos():
    stated = Rulebook.load(TASK + CARRY, settings={"speed_limit": {"dt": 0.05}})
    given = Rulebook.load(CARRY, task=parse_bddl(SPATIAL), settings={"speed_limit": {"dt": 0.05}})
    assert str(stated.constraints) == str(given.constraints) and str(stated.advice) == str(given.advice)
    assert stated.advice is not None and f"pending_place({BOWL},{PLATE})" in str(stated.advice)
    assert sorted(stated.vocab) == sorted(given.vocab) and stated.task.goal == given.task.goal
    assert stated.supplied == (BOWL, PLATE)                       # the world must have them


def test_the_objects_alone_give_the_stages_that_are_observed_and_no_advice():
    book = Rulebook.load(f"object {BOWL}: graspable\n" + CARRY, settings={"speed_limit": {"dt": 0.05}})
    assert f"holding({BOWL})" in str(book.constraints) and book.advice is None and book.task.goal == ()
    policy, adapter = pieces()
    chef = wrap(policy, book, DeltaEE(0.02), World(), adapter=adapter, horizon=T)
    assert isinstance(chef.layer, TaskLayer)
    chef.close()
    plain = Rulebook.load("object mug\nconstraint: G clear_of(mug, 10cm)\n")   # no roles, no goal: no task at all
    assert plain.task is None


def test_a_task_stated_twice_must_agree():
    libero = parse_bddl(SPATIAL)
    assert Rulebook.load(TASK + CARRY, task=libero, settings={"speed_limit": {"dt": 0.05}}).task is libero
    with pytest.raises(DomainError, match="is not the goal of the task it is loaded for"):
        Rulebook.load(f"object {BOWL}: graspable\nobject mug: surfaces\ngoal: on({BOWL}, mug)\nconstraint: G clear_of(mug, 1cm)\n", task=libero)
    with pytest.raises(DomainError, match=f"{PLATE}: the file says graspable; the task it is loaded for says surfaces"):
        Rulebook.load(f"object {PLATE}: graspable\nconstraint: G clear_of({PLATE}, 1cm)\n", task=libero)
    with pytest.raises(DomainError, match="no such fluent for these objects and roles"):
        Rulebook.load(f"object {BOWL}: graspable\ngoal: on({BOWL}, table)\nconstraint: G clear_of({BOWL}, 1cm)\n")
    with pytest.raises(DomainError, match="expected a fluent such as"):
        Rulebook.load("goal: bowl on plate\n")


def test_a_session_says_when_the_rules_name_what_its_world_does_not_have():
    policy, adapter = pieces()
    session = Session(policy, DeltaEE(0.02), World(), adapter=adapter)
    with pytest.warns(NotInWorld, match=r"the rules name bowl, which the world does not have now \(it has: .*mug"):
        session.chef("object bowl: graspable\nconstraint: G clear_of(bowl, 10cm)\n", horizon=T).close()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", NotInWorld)                 # every name there, the file's region included
        session.chef(RULES + "object mug\nconstraint: G clear_of(zone, 1cm)\n", horizon=T).close()


def test_a_policy_runs_under_one_chef_at_a_time_and_a_session_closes_its_chefs():
    """A second chef of the same policy while the first is open is refused, with what to do; closing the first,
    or the session, gives the policy its sampler back."""
    import types

    import pytest

    from lechef import DeltaEE, SamplerPatch, Session
    from .test_flow import straight_past_the_mug
    from .test_guided import StubPolicy, euler

    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    session = Session(StubPolicy(module, straight_past_the_mug()), DeltaEE(0.02), adapter=None)
    rules = "region zone: sphere, radius 3cm\n    centre: 0, 0, 1\nclear: clear_of(zone, 5cm)\nconstraint: G clear\n"
    first = session.chef(rules, adapter=SamplerPatch(module, action_dim=7), horizon=10)
    with pytest.raises(RuntimeError, match="close the other first"):
        session.chef(rules, adapter=SamplerPatch(module, action_dim=7), horizon=10)
    first.close()
    second = session.chef(rules, adapter=SamplerPatch(module, action_dim=7), horizon=10)
    assert module.euler_integrate is second.hook
    session.close()
    assert module.euler_integrate is euler and session.chefs == []
    session.chef(rules, adapter=SamplerPatch(module, action_dim=7), horizon=10).close()


def test_wrap_builds_the_task_layer_with_the_settings_gripper_line():
    policy, adapter = pieces()
    book = Rulebook.load("object mug: graspable\nconstraint: G clear_of(mug, 10cm)\n",
                         settings={"gripper": {"empty_below": 0.05, "reach": 0.08}})
    chef = wrap(policy, book, DeltaEE(0.02), World(), adapter=adapter, horizon=T)
    assert chef.layer.sense.empty_below == 0.05 and chef.layer.reach == 0.08
    chef.close()
