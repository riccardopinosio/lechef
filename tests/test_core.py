"""The core semantics, ``rules/core/*.txt``, checked against the engine.

The core files state the two logics in text: ``event_calculus.txt`` (what is
true, what comes next) and ``temporal_logic.txt`` (what a motion must
satisfy, and how a rule steers one). The engine does not load them; these
tests hold the two together. There is one test per named axiom or
definition, ``test_ec_<name>`` and ``test_tl_<name>``, and the last test
fails if a name in a file has no test or a test has no name in a file.
"""

import re
from pathlib import Path

import pytest
import torch

from lechef import (
    BIG, FALSE, TRUE, Above, ClearOf, Flag, ParseError, Polarity, RobotState, Snapshot, Verdict, Vocabulary,
    atom, evaluate, evaluate3, lint, objective, parse, robustness, route,
)
from lechef.task.layer import Domain, Event, Narrative, TaskLayer, fluent, parse_bddl, plan
from lechef.task.configuration import DomainError
from lechef.language.formula import Always, Eventually, Interval, Until, not_, rule

from .test_ec import BOWL, PLATE, SPATIAL, grasped_layer, run, world
from .test_guidance import BIN, MUG, line

CORE = Path(__file__).resolve().parents[1] / "rules" / "core"
FILES = {"ec": "event_calculus", "tl": "temporal_logic"}

TABLE = "table"
DOM = Domain(graspable=[BOWL], surfaces=[PLATE, TABLE])
PICK, PLACE, SLIP = f"pick({BOWL})", f"place({BOWL},{PLATE})", f"slip({BOWL})"
HELD, ON_TABLE, ON_PLATE = fluent("holding", BOWL), fluent("on", BOWL, TABLE), fluent("on", BOWL, PLATE)
AT_BOWL, HOME = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)


def names(steps):
    return [e.name for e in steps]


def narrative():
    """The bowl on the table; picked up at 3, slips at 7."""
    n = Narrative(DOM.initial([ON_TABLE]))
    n.happens += [(3, DOM[PICK]), (7, DOM[SLIP])]
    return n


# === rules/core/event_calculus.txt ===========================================

def test_ec_translation():
    d = Domain(graspable=[BOWL], surfaces=[PLATE, TABLE], containers=["drawer_1_top"], openable=["drawer_1"])
    place = d[PLACE]
    assert place.preconditions == {(HELD, True)} and place.initiates == {ON_PLATE, "handempty"}
    assert place.terminates == {HELD} and not place.releases and not place.exogenous
    assert f"place({BOWL},{BOWL})" not in d.events                        # where y != x
    assert d[PICK].terminates == {"handempty", ON_PLATE, ON_TABLE, fluent("inside", BOWL, "drawer_1_top")}  # on(x, *)
    assert (fluent("open", "drawer_1"), True) in d[f"put_in({BOWL},drawer_1_top)"].preconditions   # for o in ...
    assert (fluent("open", "drawer_1"), False) in d["open(drawer_1)"].preconditions                 # !open(o)
    assert d[SLIP].exogenous and d[SLIP].releases == {ON_PLATE, ON_TABLE, fluent("inside", BOWL, "drawer_1_top")}


def test_ec_knowable():
    base = "role graspable\nfluent handempty\nfluent holding(x) for x in graspable\n"
    unknowable = "event pick(x) for x in graspable:\n    initiates holding(x)\n    known by its effects\n"
    with pytest.raises(DomainError, match="can never be known"):
        Domain(graspable=[BOWL], rules=base + unknowable)
    seen = base.replace("for x in graspable\n", "for x in graspable: observed by lechef.task.observers.observe_sensors\n")
    assert Domain(graspable=[BOWL], rules=seen + unknowable)[PICK].initiates == {HELD}          # now it shows
    assert Domain(graspable=[BOWL], rules=base + unknowable.replace("known by its effects", "recognised by lechef.task.recognisers.recognise_grasp"))


def test_ec_closed_world():
    s = DOM.initial([ON_TABLE])
    assert s[ON_TABLE] is True and s["handempty"] is True
    assert all(v is False for f, v in s.items() if f not in (ON_TABLE, "handempty"))
    assert DOM.initial([HELD])["handempty"] is False


def test_ec_effect():
    n = narrative()
    assert n.holds_at(HELD, 3) is False and n.holds_at(HELD, 4) is True        # from t + 1


def test_ec_termination():
    n = narrative()
    assert n.holds_at(ON_TABLE, 3) is True and n.holds_at(ON_TABLE, 4) is False
    assert n.holds_at(HELD, 8) is False                     # slip terminates holding: false, not unknown


def test_ec_release():
    n = narrative()
    assert n.holds_at(ON_TABLE, 8) is None and n.holds_at(ON_PLATE, 8) is None   # slip releases where the bowl is
    assert Event("e", releases=frozenset({"f"})).apply({"f": True})["f"] is None


def test_ec_effect_order():
    all_three = Event("e", initiates=frozenset({"f"}), terminates=frozenset({"f"}), releases=frozenset({"f"}))
    assert all_three.apply({"f": False})["f"] is True
    two = Event("e", terminates=frozenset({"f"}), releases=frozenset({"f"}))
    assert two.apply({"f": True})["f"] is False


def test_ec_inertia():
    n = narrative()
    assert all(n.holds_at(HELD, t) is True for t in range(4, 8))                # until the slip changes it
    assert all(n.holds_at(ON_PLATE, t) is False for t in range(0, 8))           # nothing changed it
    assert all(n.holds_at(ON_TABLE, t) is None for t in range(8, 30))           # unknown persists too
    assert Event("e", initiates=frozenset({"f"})).apply({"f": False, "g": None})["g"] is None


def test_ec_observation():
    n = narrative()
    n.observed.append((10, ON_TABLE, True))
    assert n.holds_at(ON_TABLE, 9) is None and n.holds_at(ON_TABLE, 10) is True
    assert n.holds_at(ON_TABLE, 30) is True                 # and inertia again
    n.observed.append((4, HELD, False))                     # seen at the step pick's effect arrives
    assert n.holds_at(HELD, 4) is False


def test_ec_clipped():
    n = narrative()
    assert n.clipped(0, ON_TABLE, 4) and not n.clipped(0, ON_TABLE, 3)          # pick at 3 terminates it
    assert not n.clipped(4, HELD, 7) and n.clipped(4, HELD, 8)                  # slip at 7 terminates it
    assert n.clipped(4, ON_PLATE, 8)                                             # and releases this one


def test_ec_recognition_time():
    layer = TaskLayer(parse_bddl(SPATIAL))
    layer.step(world(AT_BOWL, 0.98, HOME))
    for _ in range(8):
        t = layer.t
        step = layer.track(world(AT_BOWL, 0.06, HOME))
        if step.happened:
            break
    assert names(step.happened) == [PICK]
    assert layer.narrative.happens[-1] == (t - 1, step.happened[0])
    assert layer.narrative.holds_at(HELD, t - 1) is False and layer.narrative.holds_at(HELD, t) is True


def test_ec_possible():
    pick = DOM[PICK]
    s = DOM.initial([])
    assert pick.possible(s)
    assert not pick.possible({**s, "handempty": False})
    assert not pick.possible({**s, "handempty": None})      # an unknown precondition is not met


def test_ec_plan():
    p = parse_bddl(SPATIAL)
    start = p.initial()
    steps = plan(start, p.goal, p.domain)
    assert names(steps) == [PICK, PLACE] and not any(e.exogenous for e in steps)
    assert names(plan({**start, HELD: True, "handempty": False}, p.goal, p.domain)) == [PLACE]   # shortest
    assert plan({**start, ON_PLATE: True}, p.goal, p.domain) == []                               # already done
    assert plan({**start, "handempty": None}, p.goal, p.domain) is None                          # no guessing
    assert plan(start, p.goal, Domain(graspable=[BOWL])) is None                                 # no way there
    drawers = Domain(openable=["drawer_top", "drawer_bottom"])                                    # a tie: the order
    assert names(drawers.events.values()) == ["open(drawer_top)", "close(drawer_top)",
                                              "open(drawer_bottom)", "close(drawer_bottom)"]
    tie = plan({**drawers.initial(), "open(drawer_bottom)": True},
               [("open(drawer_bottom)", False), ("open(drawer_top)", True)], drawers)
    assert names(tie) == ["open(drawer_top)", "close(drawer_bottom)"]


def test_ec_waiting():
    layer = grasped_layer()
    over = (0.1, 0.2, 1.0)
    step, log = run(layer, [(over, 0.98, (0.1, 0.2, 0.97 - 0.015 * k)) for k in range(4)])   # released, falling
    assert log == [f"release({BOWL})"]
    assert step.waiting == (ON_PLATE,) and step.event is None and step.plan == () and not step.done


def template_polarity(domain, head):
    return domain.templates()[head](head).polarity


def test_ec_bridge_fluent():
    assert {template_polarity(DOM, f.split("(")[0]) for f in DOM.fluents} == {Polarity.THROUGHOUT}
    layer = grasped_layer()
    flags = layer.flags()
    assert all(flags[f] is v for f, v in layer.state.items())
    assert flags[HELD] is True


def test_ec_bridge_pending():
    assert template_polarity(DOM, "pending_place") is Polarity.THROUGHOUT
    assert "pending_release" not in DOM.templates() and "pending_slip" not in DOM.templates()   # never planned
    layer = grasped_layer()
    flags = layer.flags()
    pending = [k for k, v in flags.items() if k.startswith("pending_") and v]
    assert pending == ["pending_" + layer.planned.plan[0].name] == ["pending_" + PLACE]


def test_ec_bridge_happens():
    assert template_polarity(DOM, "happens_pick") is Polarity.SOMETIME
    assert "happens_place" not in DOM.templates()           # known by its effects: never seen happening
    layer = TaskLayer(parse_bddl(SPATIAL))
    layer.step(world(AT_BOWL, 0.98, HOME))
    seen = []
    for _ in range(8):
        tracked, _ = layer.step(world(AT_BOWL, 0.06, HOME))
        seen.append(layer.flags()["happens_" + PICK])
        assert seen[-1] is bool(tracked.happened)
    assert seen.count(True) == 1                            # at the step it is recognised, and only then


def test_ec_bridge_chunk():
    vocab = Vocabulary([ClearOf("clear", "mug", distance=0.10), Flag("holding", "throughout"), Flag("grasped")])
    now = Snapshot(0.0, RobotState((0.3, -0.3, 0.2), 1.0), {"mug": MUG}, {"holding": True, "grasped": True})
    ee, grip = line((0.3, -0.3, 0.2), (0.7, 0.3, 0.2)), torch.ones(20)
    signals = vocab.chunk_signals(vocab.parse("clear & holding & grasped"), ee, grip, now)
    assert (signals["holding"] == BIG).all()                # a state keeps its value, as a constant
    assert (signals["grasped"] == -BIG).all()               # an occurrence does not happen in the chunk
    assert torch.equal(signals["clear"], vocab["clear"].margin_tensor(ee, grip, now))   # the arm moves
    off = Snapshot(0.0, now.robot, now.objects, {"holding": False, "grasped": False})
    assert (vocab.chunk_signals(vocab.parse("holding"), ee, grip, off)["holding"] == -BIG).all()


# === rules/core/temporal_logic.txt ===========================================

def sat(text, trace, t=0):
    return evaluate3(parse(text), trace, t)


def bools(**atoms):
    n = len(next(iter(atoms.values())))
    return [{k: v[t] for k, v in atoms.items()} for t in range(n)]


def test_tl_kleene():
    trace = [{"p": None, "q": True, "r": False}]
    assert sat("!p", trace) is Verdict.UNKNOWN and sat("!r", trace) is Verdict.TRUE
    assert sat("p & q", trace) is Verdict.UNKNOWN and sat("p & r", trace) is Verdict.FALSE
    assert sat("p | q", trace) is Verdict.TRUE and sat("p | r", trace) is Verdict.UNKNOWN


def test_tl_implies():
    assert parse("a -> b") is parse("!a | b")
    assert parse("a -> b -> c") is parse("!a | !b | c")


def test_tl_end_of_trace():
    trace = [{"a": True}]
    assert sat("a", trace, 1) is Verdict.FALSE and sat("!a", trace, 1) is Verdict.TRUE


def test_tl_always():
    trace = bools(a=[True, True, False, True])
    assert sat("G a", trace) is Verdict.FALSE
    assert sat("G[0,1] a", trace) is Verdict.TRUE and sat("G[3,5] a", trace) is Verdict.TRUE   # clipped at the end
    assert sat("G[5,6] a", trace) is Verdict.TRUE and sat("G a", trace, 4) is Verdict.TRUE     # empty: true


def test_tl_eventually():
    trace = bools(a=[False, False, True])
    assert sat("F a", trace) is Verdict.TRUE and sat("F[0,1] a", trace) is Verdict.FALSE
    assert sat("F[5,6] a", trace) is Verdict.FALSE                                              # empty: false


def test_tl_until():
    trace = bools(p=[False, True, True, True], q=[False, False, True, False])
    assert sat("p U q", trace, 1) is Verdict.TRUE
    assert sat("p U[2,3] q", trace, 0) is Verdict.FALSE         # p must hold from t itself
    assert sat("p U q", bools(p=[True] * 3, q=[False] * 3)) is Verdict.FALSE       # strong: q must come


def test_tl_rule():
    a, b = atom("a"), atom("b")
    r = parse("a => b")
    assert r is rule(a, b) and r is not parse("a -> b") and r.material() is parse("a -> b")
    assert parse("a => b => c") is rule(a, rule(b, atom("c")))                     # right-associative, like ->
    assert parse("!b => !a") is not r                                              # no contraposition
    assert rule(TRUE, b) is b and rule(FALSE, b) is TRUE and rule(a, TRUE) is TRUE
    with pytest.raises(ValueError, match="cannot be negated"):
        not_(r)
    for va in (True, False):                                                       # truth: the material conditional's
        for vb in (True, False):
            trace = bools(a=[va], b=[vb])
            assert sat("a => b", trace) is sat("a -> b", trace)
    sig = {"a": torch.tensor([0.3, 0.3, -0.2, 0.01]), "b": torch.tensor([0.5, -0.4, -0.4, -0.7])}
    exact, steer = robustness(r, sig), robustness(r, sig, steer=True)
    assert torch.equal(exact, robustness(parse("a -> b"), sig))                    # the value reported
    assert torch.equal(torch.sign(steer), torch.sign(exact))
    assert torch.allclose(steer, torch.tensor([0.5, -0.4, 0.2, -0.7]))            # where a holds, b's value alone


def test_tl_while():
    assert parse("while a: b") is parse("G (a => b)")
    assert parse("while a & b: c | d") is parse("G (a & b => c | d)")
    for text in ("while a: F b", "while G a: b", "while a: b U c"):
        with pytest.raises(ParseError, match="state formula"):
            parse(text)


def test_tl_advice():
    from lechef.world.advice import ground_advice
    from lechef.task.rulebook import load_domain, templates_of
    from lechef.task.configuration import parse_advice
    d = Domain(graspable=["bowl", "cup"], surfaces=["plate", "bowl"])           # the bowl is both: y != x
    vocab = Vocabulary(templates={**d.templates(), **templates_of(load_domain().predicates)}, objects=d.objects())
    advice = parse_advice("advice for place(x, y):\n    while holding(x) & pending_place(x, y): funnel(x, y)\n")
    expected = " & ".join(f"(while holding({x}) & pending_place({x}, {y}): funnel({x}, {y}))"
                          for x, y in (("bowl", "plate"), ("cup", "plate"), ("cup", "bowl")))
    assert ground_advice(advice, d, vocab) is vocab.parse(expected)


def test_tl_quantifiers():
    vocab = Vocabulary(templates={"near": Flag.template("throughout")}, tags=["fragile"],
                       objects={"bowl": {"graspable"}, "cup": {"graspable"}, "plate": {"surfaces"}})
    assert vocab.parse("forall x in graspable: near(x)") is vocab.parse("near(bowl) & near(cup)")
    assert vocab.parse("exists x in graspable: near(x)") is vocab.parse("near(bowl) | near(cup)")
    assert vocab.parse("forall x in objects: near(x)") is vocab.parse("near(bowl) & near(cup) & near(plate)")
    assert vocab.parse("forall x in fragile: near(x)") is TRUE
    assert vocab.parse("exists x in fragile: near(x)") is FALSE


def test_tl_seconds():
    dt = 0.04                                     # 0.1 s = 2.5 steps, 0.3 s = 7.5 steps
    g, f, u = (parse(text, dt=dt) for text in ("G[0.1s, 0.3s] a", "F[0.1s, 0.3s] a", "a U[0.1s, 0.3s] b"))
    assert isinstance(g, Always) and g.interval == Interval(2, 8)               # widened
    assert isinstance(f, Eventually) and f.interval == Interval(3, 7)           # narrowed
    assert isinstance(u, Until) and u.interval == Interval(3, 7)
    assert parse("G[0.08s, 0.2s] a", dt=dt).interval == Interval(2, 5)          # exact: no rounding


def test_tl_polarity():
    vocab = Vocabulary([Flag("held", "throughout"), Flag("dropped")])
    assert vocab["held"].polarity is Polarity.THROUGHOUT and vocab["dropped"].polarity is Polarity.SOMETIME

    def errors(text):
        return [i.atom for i in lint(vocab.parse(text)) if i.level == "error"]

    assert errors("G dropped") == ["dropped"] and errors("dropped U held") == ["dropped"]   # universal
    assert errors("F dropped") == [] and errors("held U dropped") == []                     # existential
    assert errors("!F dropped") == ["dropped"]                                              # swapped
    assert errors("G held") == []


X = {"p": torch.tensor([0.3, -0.1, 0.2]), "q": torch.tensor([-0.5, 0.4, -0.2])}


def rho(text, signals=X, **kw):
    return robustness(parse(text), signals, **kw)


def test_tl_robustness():
    assert rho("!p")[0].item() == pytest.approx(-0.3)
    assert rho("p & q")[0].item() == pytest.approx(-0.5) and rho("p | q")[0].item() == pytest.approx(0.3)
    assert rho("G p")[0].item() == pytest.approx(-0.1) and rho("F q")[0].item() == pytest.approx(0.4)
    assert rho("p U q")[0].item() == pytest.approx(0.3)     # q at 1 (0.4), p at 0 (0.3)
    assert rho("true")[0].item() == BIG and rho("false")[0].item() == -BIG
    assert rho("G[5,6] p")[0].item() == BIG and rho("F[5,6] q")[0].item() == -BIG     # empty windows


def test_tl_sign():
    trace = [{k: bool(v[t] > 0) for k, v in X.items()} for t in range(3)]
    for text in ("G p", "F q", "p U q", "!(p & q)", "G[0,1] (p | q)", "F[1,2] !q", "q U[1,2] p"):
        r = rho(text)
        for t in range(3):
            assert bool(r[t] > 0) == evaluate(parse(text), trace, t), (text, t)


def test_tl_smooth():
    assert rho("G p", smooth=0.05)[0] <= rho("G p")[0] and rho("F q", smooth=0.05)[0] >= rho("F q")[0]
    p = atom("p", "throughout", differentiable=True)
    grads = []
    for smooth in (None, 0.05):
        s = torch.tensor([0.3, -0.1, -0.09], requires_grad=True)
        robustness(parse("G p", {"p": p}), {"p": s}, smooth=smooth)[0].backward()
        grads.append(s.grad)
    assert grads[0].nonzero().flatten().tolist() == [1]                         # exact: the critical step only
    assert grads[1][1] > 0 and grads[1][2] > 0                                  # soft: the near-critical too


def test_tl_band():
    x = {"p": torch.tensor([0.3, 0.1, 0.2])}
    low = rho("G p", x, band=0.05)[0].item()
    assert low == pytest.approx(0.05)                       # shifted down where p occurs positively
    assert rho("G !p", x, band=0.05)[0].item() == pytest.approx(-0.35)        # and up under a negation
    for shift in (-0.05, 0.0, 0.05):                        # a lower bound for every signal within the band
        assert rho("G p", {"p": x["p"] + shift})[0].item() >= low - 1e-9


def test_tl_future():
    x = {"p": torch.tensor([0.3, 0.1, 0.4]), "q": torch.tensor([-0.5, -0.2, -0.3])}

    def best(text):
        return rho(text, x, future="best")[0].item()

    assert best("G p") == pytest.approx(0.1)                # judged on the steps inside
    assert best("F q") == BIG and best("F[0,3] q") == BIG   # may still be met
    assert best("F[0,2] q") == pytest.approx(-0.2)          # the deadline is inside
    assert best("p U q") == pytest.approx(0.1)              # met later, if p holds to the end
    assert rho("G p", x, future="worst")[0].item() == -BIG
    assert best("!G q") == BIG                              # best and worst swap under a negation
    longer = {"p": torch.tensor([0.3, 0.1, 0.4, 0.5]), "q": torch.tensor([-0.5, -0.2, -0.3, 0.6])}
    for text in ("G p", "F q", "p U q", "F[0,2] q", "!G q", "G (p | q)"):
        full = rho(text, longer)[0].item()
        assert rho(text, x, future="worst")[0].item() <= full <= best(text)


def test_tl_objective():
    vocab = Vocabulary([ClearOf("clear", "mug", distance=0.10),
                        Above("above", "ee", "bin", xy_tolerance=0.08, min_height=0.10),
                        Flag("holding", "throughout")])
    now = Snapshot(0.0, RobotState((0.3, -0.3, 0.2), 1.0), {"mug": MUG, "bin": BIN}, {"holding": False})
    spec = vocab.parse("G clear & G above & G (holding -> above)")
    ee, grip = line((0.3, -0.3, 0.2), (0.7, 0.3, 0.2)), torch.ones(20)
    obj = objective(route(spec, vocab, 20), vocab, ee, grip, now)
    margins = {f: m.item() for f, m in obj.margins.items()}
    assert margins[vocab.parse("G (holding -> above)")] == BIG      # decided by its switch: drops out
    live = [m for m in margins.values() if abs(m) < BIG / 2]
    assert len(live) == 2 and obj.value.item() == pytest.approx(min(live))      # every live clause the same


def test_tl_ranked_repair():
    from .test_ranked import XBound, ranked_loss, still
    loss = ranked_loss(constraint=XBound("xmax", 0.25, upper=True), advice=XBound("xmin", 0.35))    # they conflict
    x = rolled(loss, loss.repair(still()))
    assert x.max() <= 0.25 - 0.01 + 1e-5            # the constraint is kept, at guidance's margin
    assert x.max() < 0.35                            # the advice gives way
    loss = ranked_loss(constraint=XBound("xmax", 0.60, upper=True), advice=XBound("xmin", 0.70))
    x = rolled(loss, loss.repair(still()))
    assert 0.55 < x.max() <= 0.60 - 0.01 + 1e-5     # advice steers as far as the constraint allows


def rolled(loss, actions):
    return loss.rollout(actions, loss.world)[0][..., 0]


# === the files and the tests match ===========================================

def core_names(stem):
    text = (CORE / f"{stem}.txt").read_text()
    found = re.findall(r"^(?:axiom|definition) (\w+):", text, re.M)
    assert len(found) == len(set(found)), f"a name appears twice in {stem}.txt"
    return set(found)


def test_every_core_file_is_checked():
    assert {p.stem for p in CORE.glob("*.txt")} == set(FILES.values())


@pytest.mark.parametrize("prefix", sorted(FILES))
def test_every_name_has_a_test_and_every_test_a_name(prefix):
    tests = {n[len(f"test_{prefix}_"):] for n in globals() if n.startswith(f"test_{prefix}_")}
    assert core_names(FILES[prefix]) == tests
