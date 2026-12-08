"""The approach advice: progress towards the target over the predicted chunk."""

import pytest
import torch

from lechef import Approach, ObjectState, RobotState, Snapshot
from lechef.task.rulebook import load_domain, templates_of

BOWL, PLATE = "bowl", "plate"


def world(bowl_xy, hand_above=0.05):
    bowl = ObjectState(BOWL, (*bowl_xy, 1.0), extent=(0.05, 0.05, 0.025))
    plate = ObjectState(PLATE, (0.0, 0.0, 0.9), extent=(0.08, 0.08, 0.01))
    return Snapshot(0.0, RobotState((*bowl_xy, 1.0 + hand_above), 0.06), {BOWL: bowl, PLATE: plate})


def chunk(start_xy, end_xy, steps=15, hand_above=0.05):
    """A straight predicted path of the hand, ``steps`` points from (just after) start to end."""
    s = torch.linspace(1.0 / steps, 1.0, steps)[:, None]
    a, b = torch.tensor([*start_xy, 1.0 + hand_above]), torch.tensor([*end_xy, 1.0 + hand_above])
    return a + s * (b - a)


def test_a_hover_breaks_it_at_the_horizon_and_only_there():
    p = Approach("approach(bowl,plate)", BOWL, PLATE, rate=0.054, horizon=15)
    m = p.margin_tensor(chunk((0.10, 0.0), (0.10, 0.0)), torch.zeros(15), world((0.10, 0.0)))
    assert torch.all(m[:-1] == 1.0)
    assert float(m[-1]) == pytest.approx((1 - 0.054) * 0.10 - 0.10, abs=1e-6)        # -5.4 mm


def test_a_real_approach_keeps_it_and_beyond_reach_it_holds():
    p = Approach("a", BOWL, PLATE, rate=0.054, horizon=15)
    m = p.margin_tensor(chunk((0.10, 0.0), (0.04, 0.0)), torch.zeros(15), world((0.10, 0.0)))
    assert float(m[-1]) == pytest.approx(0.946 * 0.10 - 0.04, abs=1e-6) and float(m[-1]) > 0
    far = p.margin_tensor(chunk((0.20, 0.0), (0.20, 0.0)), torch.zeros(15), world((0.20, 0.0)))
    assert torch.all(far == 1.0)


def test_its_gradient_pulls_towards_the_target():
    p = Approach("a", BOWL, PLATE, rate=0.054, horizon=15)
    ee = chunk((0.10, 0.03), (0.10, 0.03)).requires_grad_(True)
    p.margin_tensor(ee, torch.zeros(15), world((0.10, 0.03)))[-1].backward()
    g = ee.grad[-1, :2]
    towards = -torch.tensor([0.10, 0.03]) / torch.linalg.vector_norm(torch.tensor([0.10, 0.03]))
    assert float(g @ towards) > 0.99 * float(torch.linalg.vector_norm(g))           # straight at the centre
    assert torch.all(ee.grad[:-1] == 0) and float(ee.grad[-1, 2]) == 0                # only the last step, only horizontally


def test_a_short_chunk_is_judged_at_its_last_step():
    p = Approach("a", BOWL, PLATE, rate=0.054, horizon=15)
    m = p.margin_tensor(chunk((0.10, 0.0), (0.10, 0.0), steps=5), torch.zeros(5), world((0.10, 0.0)))
    assert torch.all(m[:-1] == 1.0) and float(m[-1]) < 0


def test_it_is_guidance_only_and_comes_from_the_calibration():
    p = Approach("a", BOWL, PLATE)
    assert p.observable is False and p.margin(world((0.1, 0.0))) is None
    templates = templates_of(load_domain().predicates, {"approach": {"rate": 0.054, "horizon": 15.0}})
    t = templates["approach"]("approach(b,p)", BOWL, PLATE)
    assert isinstance(t, Approach) and (t.rate, t.horizon, t.reach) == (0.054, 15, 0.15)


def test_the_advice_monitor_keeps_the_clause_when_approach_is_never_known():
    from pathlib import Path

    from lechef import Monitor, Vocabulary
    from lechef.world.advice import ground_advice
    from lechef.task.layer import parse_bddl
    from lechef.task.configuration import parse_advice, parse_calibration
    from lechef.language.formula import FALSE

    from .test_ec import SPATIAL

    root = Path(__file__).resolve().parents[1]
    domain = parse_bddl(SPATIAL).domain
    cal = parse_calibration((root / "calibration" / "smolvla_libero.txt").read_text())
    vocab = Vocabulary(templates={**domain.templates(), **templates_of(load_domain().predicates, cal)}, objects=domain.objects())
    rule = ground_advice(parse_advice((root / "rules" / "domain.txt").read_text()), domain, vocab)
    names = list(vocab)
    monitor = Monitor(rule)
    for step in range(300):
        obs = {n: True for n in names}
        obs.update({n: None for n in names if n.startswith("approach(")})      # never has a value at a sample
        obs.update({n: step % 2 == 0 for n in names if n.startswith("over(")})  # sometimes over the centre, sometimes not
        monitor.step(obs)
        assert monitor.state is not FALSE and len(monitor.states) <= 2
    assert "approach(" in str(monitor.state)                                    # still there for guidance to repair
