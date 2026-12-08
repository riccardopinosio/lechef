"""Stage rules: ``while condition: body``, the task layer's atoms with their
polarity derived from the domain, and the layer running inside the policy wrapper."""

import types
from functools import partial

import pytest
import torch

from lechef import (
    ClearOf, DeltaEE, Flag, Funnel, ObjectState, ParseError, RobotState, SamplerPatch, Snapshot,
    Vocabulary, lint, parse, wrap,
)
from lechef.task.layer import Domain, TaskLayer, fluent, parse_bddl

from .test_ec import BOWL, PLATE, SPATIAL, world
from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG
from .test_guided import StubPolicy, euler


# --- the syntax --------------------------------------------------------------

def test_while_is_always_condition_implies_body():
    assert parse("while a: b") is parse("G (a => b)")
    assert parse("while a & b: c | d") is parse("G (a & b => c | d)")


def test_the_body_runs_to_the_right_and_parentheses_end_it():
    assert parse("while a: b & c") is parse("G (a => b & c)")
    assert parse("x & (while a: b) & c") is parse("x & G (a => b) & c")


@pytest.mark.parametrize("text", ["while a: G b", "while a: F b", "while a: b U c", "while F a: b",
                                  "while a: !(b & G c)"])
def test_timed_conditions_and_bodies_are_refused(text):
    with pytest.raises(ParseError, match="state formula"):
        parse(text)


def test_while_is_reserved():
    with pytest.raises(ParseError):
        parse("G while")


# --- the task layer's atoms --------------------------------------------------

DOMAIN = Domain(graspable=["bowl"], surfaces=["plate"])


def domain_vocab(domain=DOMAIN):
    templates = {**domain.templates(), "funnel": partial(Funnel, holding=None)}
    return Vocabulary(templates=templates, objects=domain.objects())


def test_polarity_comes_from_the_event_calculus():
    vocab = domain_vocab()
    vocab.parse("holding(bowl) & on(bowl, plate) & handempty & pending_place(bowl, plate) & happens_pick(bowl)")
    kinds = {name: vocab[name].kind for name in vocab}
    assert kinds == {"holding(bowl)": "state", "on(bowl,plate)": "state", "handempty": "state",
                     "pending_place(bowl,plate)": "state", "happens_pick(bowl)": "event"}


def test_the_linter_accepts_a_fluent_and_refuses_an_event_where_it_must_hold_throughout():
    vocab = domain_vocab()
    assert not [i for i in lint(vocab.parse("G holding(bowl)")) if i.level == "error"]
    assert [i.atom for i in lint(vocab.parse("G happens_pick(bowl)")) if i.level == "error"] == ["happens_pick(bowl)"]
    assert not [i for i in lint(vocab.parse("F happens_pick(bowl)")) if i.level == "error"]


def test_a_quantified_stage_rule_grounds_over_the_domain_roles():
    vocab = domain_vocab()
    rule = vocab.parse("forall x in graspable: forall y in surfaces: "
                       "while holding(x) & pending_place(x, y): funnel(x, y)")
    assert rule is vocab.parse("G (holding(bowl) & pending_place(bowl, plate) => funnel(bowl, plate))")
    with pytest.raises(ParseError, match="unknown object"):
        vocab.parse("while holding(cup): funnel(cup, plate)")


def test_the_layer_reports_the_pending_event_and_what_just_happened():
    layer = TaskLayer(parse_bddl(SPATIAL))
    at_bowl, home = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)
    pick, place = f"pick({BOWL})", f"place({BOWL},{PLATE})"
    layer.step(world(at_bowl, 0.98, home))
    flags = layer.flags()
    assert flags["pending_" + pick] is True and flags["pending_" + place] is False
    picked_at = None
    for k in range(8):
        tracked, _ = layer.step(world(at_bowl, 0.06, home))
        if tracked.happened:
            picked_at = k
            assert layer.flags()["happens_" + pick] is True
    assert picked_at is not None
    flags = layer.flags()
    assert flags["happens_" + pick] is False                    # an occurrence: true at its step only
    assert flags["pending_" + place] is True and flags[fluent("holding", BOWL)] is True


# --- the layer inside the wrapper --------------------------------------------

class FakeLayer:
    """A task layer that says whether a stage is on: ``stage`` is read at each step."""

    def __init__(self, stages):
        self.stages, self.steps, self.resets = list(stages), 0, 0

    def reset(self):
        self.resets += 1

    def step(self, snapshot):
        self.steps += 1
        return None, types.SimpleNamespace(stage=self.stages[self.steps - 1])     # (tracked, planned)

    def flags(self):
        return {"stage": self.stages[self.steps - 1]}


def clearance_of(out, rollout, snap):
    ee, _ = rollout(out, snap)
    return float(((ee - torch.tensor(MUG.position)).norm(dim=-1) - MUG.radius - 0.10).min())


def test_the_wrapper_steps_the_layer_once_per_call_and_the_stage_switches_the_rule():
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    policy = StubPolicy(module, straight_past_the_mug())
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10), Flag("stage", "throughout")])
    rollout = DeltaEE(0.02)
    snap = Snapshot(0.0, RobotState(START, 1.0), {"mug": MUG})
    layer = FakeLayer([False, True])
    guided = wrap(policy, "while stage: clear_of_mug", vocab, rollout, layer=layer,
                  adapter=SamplerPatch(module, action_dim=7), horizon=T)
    guided.reset()
    torch.manual_seed(0)
    off = guided.select_action({}, snapshot=snap)
    assert clearance_of(off, rollout, snap) < -0.01                 # stage off: the path goes past the mug
    assert guided.last_snapshot.flags == {"stage": False}
    torch.manual_seed(0)
    on = guided.select_action({}, snapshot=snap)
    assert clearance_of(on, rollout, snap) > -1e-4                  # stage on: the rule is kept
    assert layer.steps == 2 and layer.resets == 1 and guided.task.stage is True
    guided.close()


# --- the funnel, gated by the rule -------------------------------------------

def test_a_funnel_without_its_own_gate_applies_whatever_the_fingers_do():
    plate = ObjectState("plate", (0.0, 0.0, 0.90), extent=(0.08, 0.08, 0.01))
    low = Snapshot(0.0, RobotState((0.06, 0.0, 0.97), 0.9),
                   {"bowl": ObjectState("bowl", (0.06, 0.0, 0.92)), "plate": plate})
    assert Funnel("f", "bowl", "plate").margin(low) == 1.0                     # fingers open: gated off
    assert Funnel("f", "bowl", "plate", holding=None).margin(low) < 0          # the rule decides instead


def test_a_carried_load_rule_switched_by_gripping_or_holding():
    vocab = domain_vocab()
    rule = vocab.parse("forall x in graspable: forall y in surfaces: while gripping(x) | holding(x): funnel(x, y)")
    assert rule is vocab.parse("G ((gripping(bowl) | holding(bowl)) => funnel(bowl, plate))")
    assert vocab["gripping(bowl)"].kind == "state"
