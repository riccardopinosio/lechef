"""Which levels a rule reaches (guidance, shield, monitor): the report at registration."""

import types
import warnings
from functools import partial

import pytest
import torch

from lechef import (
    ClearOf, Funnel, GripperClosed, Over, SamplerPatch, SpeedLimit, UnguidedClause, Vocabulary, reach,
    reach_report, wrap,
)
from lechef.task.layer import Domain
from lechef.enforcement.rollout import DeltaEE

from .test_flow import T
from .test_guided import StubPolicy, euler

RELEASE = ("G clear & forall x in graspable: forall y in surfaces: "
           "while holding(x) & pending_place(x, y): funnel(x, y) & (closed | over(x, y))")


def vocabulary(graspable=("bowl",), **options):
    domain = Domain(graspable=list(graspable), surfaces=["plate"])
    return Vocabulary([ClearOf("clear", "zone", distance=0.05), GripperClosed("closed", threshold=0.5),
                       SpeedLimit("slow", 0.013)],
                      templates={**domain.templates(), "funnel": partial(Funnel, holding=None), "over": Over},
                      objects=domain.objects(), dt=0.05, **options)


def one(text, vocab=None, horizon=15):
    vocab = vocab or vocabulary()
    [r] = reach(vocab.parse(text), vocab, horizon)
    return r


def test_the_release_rule_reaches_guidance_through_its_arm_atoms_switched_by_the_layer():
    vocab = vocabulary()
    by_text = {str(r.clause): r for r in reach(vocab.parse(RELEASE), vocab)}
    clear, stage = by_text["G clear"], next(r for t, r in by_text.items() if t != "G clear")
    assert clear.guidance and clear.repair and clear.via == ("clear",) and clear.switches == ()
    assert stage.guidance and stage.repair and not stage.why_not
    assert not clear.shield and not stage.shield                   # no check after sampling unless one runs
    assert set(stage.via) == {"closed", "funnel(bowl,plate)", "over(bowl,plate)"}
    assert set(stage.switches) == {"holding(bowl)", "pending_place(bowl,plate)"}
    assert "guidance ✓ via" in stage.levels() and "switched by holding(bowl)" in stage.levels()


def test_a_rule_made_of_facts_about_the_world_has_no_margin_and_steers_nothing():
    r = one("G (holding(bowl) -> on(bowl, plate))")
    assert not r.guidance and not r.later and not r.repair and not r.shield and r.via == ()
    assert r.why_not.startswith("no margin") and r.monitor_mark == "✓"


def test_a_rule_switched_by_an_event_is_never_enforced_and_the_report_says_use_a_state():
    r = one("while happens_release(bowl): over(bowl, plate)")
    assert r.via == ("over(bowl,plate)",) and not r.steers
    assert r.why_not.startswith("switched by an event: happens_release(bowl)") and "pending_*" in r.why_not
    assert r.monitor_mark == "⚠"                                  # and the monitor can miss the event
    assert one("while pending_place(bowl, plate): over(bowl, plate)").guidance  # the state does it


def test_goals_go_to_the_task_level_and_a_deadline_brings_them_into_guidance():
    assert one("F[0, 5] over(bowl, plate)").guidance                       # deadline inside the chunk
    later = one("F[0, 5s] over(bowl, plate)")                               # 100 steps: not yet
    assert not later.guidance and later.later and later.steers and "time bound" in later.why_not
    nowhere = one("F over(bowl, plate)")
    assert not nowhere.steers and nowhere.why_not.startswith("a goal with no deadline")
    assert [str(g.target) for g in nowhere.goals] == ["over(bowl,plate)"]


def test_the_monitor_column():
    assert one("G slow").monitor_mark == "✗"                     # a speed limit without dt is never observed
    assert one("G clear").monitor_mark == "✓ at samples"         # a distance, no v_max: samples only
    assert one("G clear", vocabulary(v_max=0.5)).monitor_mark == "✓"
    assert one("closed U over(bowl, plate)").monitor_mark == "✓"


def test_the_report_gives_one_entry_per_form_of_clause():
    vocab = vocabulary(graspable=("bowl", "cup"))
    text = reach_report(vocab.parse(RELEASE), vocab)
    assert text.count("(and 1 more of this form)") == 1 and text.count("G clear") == 1
    assert "guidance ✓ via closed, funnel, over, switched by holding, pending_place · repair ✓" in text
    assert "shield ✓" not in text
    checked = reach_report(vocab.parse("G clear"), vocab, checked=True)
    assert "guidance ✓ via clear · shield ✓" in checked                # only where a shield checks it


def guided(rules, vocab):
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    return wrap(StubPolicy(module, torch.zeros(T, 7)), rules, vocab, DeltaEE(0.02), adapter=SamplerPatch(module, action_dim=7))


def test_wrap_warns_at_registration_about_clauses_that_steer_nothing_and_only_those():
    vocab = vocabulary(graspable=("bowl", "cup"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = guided(RELEASE, vocab)                                # every clause steers: no warning
    assert "guidance ✓" in g.report()
    g.close()
    with pytest.warns(UnguidedClause) as caught:
        g = guided("G clear & forall x in graspable: while happens_release(x): over(x, plate)", vocab)
    g.close()
    [w] = caught                                                  # one warning per form, not per object
    assert "steers nothing: switched by an event" in str(w.message) and "1 more of this form" in str(w.message)
