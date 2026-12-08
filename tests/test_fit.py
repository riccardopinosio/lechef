"""Fitting the advice's numbers on a policy's own successes (lechef.records.fit)."""

import numpy as np
import pytest

from lechef.records.fit import (Episode, Fitted, below_cone, carry, fit_advice, fit_approach, fit_funnel, fit_release, from_trace,
                        main, outcome, release, replay, windows)
from lechef.task.rulebook import parse_settings
from lechef.world.state import ObjectState

BOWL, PLATE = "bowl", "plate"


def episode(rho, h, *, success=True, open_at=None, held_until=None, final_rho=0.0):
    """A carry by hand: the bowl picked at step 2 and carried along ``rho`` (horizontal distance from the plate's
    centre) at height ``h`` above it; the fingers commanded open from step ``open_at``; held to ``held_until``."""
    n = len(rho) + 3
    held_until = n if held_until is None else held_until
    held = [None, None] + [BOWL if k < held_until else None for k in range(2, n)]
    pending = [f"pick({BOWL})", f"pick({BOWL})"] + [f"place({BOWL},{PLATE})"] * (n - 2)
    path = np.zeros((n, 3))
    path[:, 0] = np.r_[[rho[0]] * 3, rho]
    path[:, 2] = np.r_[[h[0]] * 3, h] + 0.9
    events = [(2, f"pick({BOWL})")] + ([(held_until, f"release({BOWL})")] if held_until < n else [])
    last = {BOWL: ObjectState(BOWL, (final_rho, 0.0, 0.925), extent=(0.04, 0.04, 0.025)),
            PLATE: ObjectState(PLATE, (0.0, 0.0, 0.9), extent=(0.08, 0.08, 0.01))}
    commanded = np.array([0.0 if open_at is None or k < open_at else 1.0 for k in range(n)])
    return Episode(held, pending, events, {BOWL: path, PLATE: np.tile([0.0, 0.0, 0.9], (n, 1))}, last, (BOWL, PLATE),
                   success, commanded)


def test_a_carry_is_the_place_stage_and_its_outcome_is_read_from_where_the_object_ends():
    e = episode(np.linspace(0.2, 0.0, 21), np.linspace(0.2, 0.0, 21))
    rho, h = carry(e)
    assert len(rho) == len(e.stage) == 22 and rho[-1] == pytest.approx(0.0) and h[0] == pytest.approx(0.2)
    assert outcome(e) == "placed"
    assert outcome(episode(np.linspace(0.2, 0.05, 21), np.linspace(0.2, 0.0, 21), final_rho=0.05)) == "off target"
    hover = episode(np.linspace(0.2, 0.3, 21), np.full(21, 0.2), final_rho=0.3)
    assert outcome(hover) == "hover"
    assert outcome(Episode([None] * 3, [None] * 3, [], e.positions, e.last, e.goal, False)) == "no grasp"


def test_the_cone_is_the_most_restrictive_that_admits_the_placed_carries():
    """Carries that come down the cone h = 1.0 * rho, capped at 6 cm: the fit finds that cone, not a lower one."""
    rho = np.linspace(0.2, 0.0, 81)
    carries = [(rho, np.minimum(0.06, 1.0 * rho) + lift) for lift in (0.0, 0.001, 0.002, 0.004)]
    slope, height = fit_funnel(carries)
    assert all(below_cone(r, h, slope, height) <= 0.005 for r, h in carries)                 # it admits them all,
    assert slope >= 1.0 and 0.06 <= height <= 0.07                                           # to within the 5 mm depth,
    grid = np.linspace(0, 0.15, 61)
    area = lambda k, H: np.clip(np.minimum(H, k * (grid - 0.005)), 0, None).mean()           # noqa: E731
    assert area(slope, height) >= area(1.0, 0.06)                                            # and is no laxer than theirs
    assert not all(below_cone(r, h, slope, height + 0.01) <= 0.005 for r, h in carries)      # a higher one would not
    low = (rho, np.minimum(0.04, 0.6 * rho))                    # one carry in twenty-one under it: the 95% cone stays
    assert fit_funnel(carries * 5 + [low], admit=0.95) == (slope, height)
    assert fit_funnel(carries * 5 + [low], admit=1.0)[1] < height
    with pytest.raises(ValueError, match="no carry"):
        fit_funnel([])


def test_the_release_is_where_the_policy_first_commands_the_fingers_open_in_the_last_carry():
    rho = np.linspace(0.20, 0.00, 21)                           # 1 cm a step
    assert release(episode(rho, rho, open_at=3 + 18)) == pytest.approx(0.02)
    assert release(episode(rho, rho)) is None                   # never opens: ended at first contact
    assert release(episode(rho, rho, open_at=3 + 2)) is None    # opened 18 cm out: beyond the reach, not a placing
    distances = [0.010, 0.012, 0.015, 0.020, 0.030]
    assert fit_release(distances, admit=0.95) == pytest.approx(np.quantile(distances, 0.95))
    with pytest.raises(ValueError, match="no successful release"):
        fit_release([])


def test_the_approach_rate_is_what_the_windows_of_successful_carries_keep():
    rho = 0.14 * 0.95 ** np.arange(60)                          # closes 5% of the distance a step
    e = episode(rho, np.full(60, 0.1))
    w = windows(e, over=0.023, horizon=15)
    assert len(w) > 20 and np.allclose(w[1:], 0.95 ** 15)       # (the first starts on the helper's still steps)
    assert fit_approach([w[1:]]) == pytest.approx(1 - 0.95 ** 15)
    assert len(windows(episode(rho, np.full(60, 0.1), held_until=10), over=0.023)) == 0      # let go before a window ends


def test_fit_advice_gives_the_settings_a_session_reads_and_says_what_each_stands_on(tmp_path):
    rho = np.r_[np.linspace(0.20, 0.02, 40), np.full(5, 0.02)]
    episodes = [episode(rho, np.minimum(0.06, rho) + 0.001 * i, open_at=3 + 41) for i in range(20)]
    episodes.append(episode(rho + 0.2, np.full(45, 0.2), success=False, final_rho=0.22))      # a failure: not fitted on
    fitted = fit_advice(episodes)
    assert set(fitted.settings) == {"funnel", "over", "closed", "approach"}
    assert fitted.counts["episodes"] == 21 and fitted.counts["placed"] == 20 and fitted.counts["releases"] == 20
    assert fitted.settings["over"]["radius"] == pytest.approx(0.02) and "20 successful releases" in fitted.notes["over"]
    out = fitted.write(tmp_path / "mine.txt")
    read = parse_settings(out.read_text())
    assert read["funnel"] == {"slope": round(fitted.settings["funnel"]["slope"], 2),
                              "height": pytest.approx(fitted.settings["funnel"]["height"])}
    assert read["over"] == {"radius": pytest.approx(0.02)} and read["closed"] == {"threshold": 0.5}
    assert read["approach"]["horizon"] == 15 and read["approach"]["rate"] == pytest.approx(fitted.settings["approach"]["rate"], abs=1e-3)
    assert "the most restrictive cone" in out.read_text()


def test_what_cannot_be_fitted_is_left_out_and_said():
    rho = np.linspace(0.20, 0.0, 40)
    fitted = fit_advice([episode(rho, np.minimum(0.06, rho)) for _ in range(5)])             # no episode ever lets go
    assert set(fitted.settings) == {"funnel"}
    assert "no successful release" in fitted.notes["skipped"] and "approach: it needs the release radius" in fitted.notes["skipped"]
    with_radius = fit_advice([episode(rho, np.minimum(0.06, rho)) for _ in range(5)], over=0.023)
    assert "approach" in with_radius.settings


def test_a_recording_is_labelled_by_replaying_it_and_a_trace_brings_its_own_labels(tmp_path, capsys):
    from .test_ec import SPATIAL
    from .test_trace import actions, setup
    from lechef.task.layer import parse_bddl

    guided, snap = setup()
    actions(guided, snap, n=3, trace=tmp_path / "a.trace.jsonl.gz")
    guided.close()
    e = from_trace(tmp_path / "a.trace.jsonl.gz")
    assert len(e) == 3 and e.goal == ("akita_black_bowl_1", "plate_1") and e.success is False
    assert e.pending[0].startswith("pick") and e.held == [None] * 3 and e.commanded.shape == (3,)
    assert outcome(e) == "no grasp"
    again = replay([snap.robot.ee_position] * 3, [snap.robot.gripper_opening] * 3, [snap.objects] * 3, parse_bddl(SPATIAL),
                   success=False)
    assert again.held == e.held and again.pending == e.pending and list(again.events) == list(e.events)
    main([str(tmp_path), "-o", str(tmp_path / "out.txt")])
    said = capsys.readouterr().out
    assert "1 episodes, 0 successful, 0 carries that ended in a placement" in said and "not fitted: funnel: no carry" in said
