"""The release rule: in the place stage the fingers open only over the target's
centre, ``closed | over(x, y)``; an opening off-centre is repaired by moving
the held object, not by holding on."""

from functools import partial

import pytest
import torch

from lechef import (
    ChunkLoss, DeltaEE, Funnel, GripperClosed, ObjectState, Over, RobotState, Snapshot, Vocabulary, lint,
)
from lechef.task.layer import Domain
from lechef.enforcement.guidance import objective, route

PLATE = ObjectState("plate", (0.0, 0.0, 0.90), extent=(0.08, 0.08, 0.01))
HAND_ABOVE_BOWL = 0.05


def scene(x):
    """Hand at ``x`` along the x axis, holding the bowl 5 cm below it, over the plate's height."""
    bowl = ObjectState("bowl", (x, 0.0, 0.93), extent=(0.08, 0.08, 0.025))
    return Snapshot(0.0, RobotState((x, 0.0, 0.93 + HAND_ABOVE_BOWL), 0.06), {"bowl": bowl, "plate": PLATE})


def test_over_holds_over_the_centre_and_far_away_but_not_just_off_centre():
    over = Over("over", "bowl", "plate")
    assert over.margin(scene(0.01)) > 0                 # inside 2.3 cm
    assert over.margin(scene(0.04)) < 0                 # off-centre, near the plate
    assert over.margin(scene(0.20)) > 0                 # beyond the funnel's radius: a regrasp, not a placing


def test_the_release_rule_comes_from_the_domain_and_lints_clean():
    domain = Domain(graspable=["bowl"], surfaces=["plate"])
    vocab = Vocabulary([GripperClosed("closed", threshold=0.5)],
                       templates={**domain.templates(), "funnel": partial(Funnel, holding=None), "over": Over},
                       objects=domain.objects())
    rule = vocab.parse("forall x in graspable: forall y in surfaces: "
                       "while holding(x) & pending_place(x, y): funnel(x, y) & (closed | over(x, y))")
    assert rule is vocab.parse("G (holding(bowl) & pending_place(bowl, plate) "
                               "=> funnel(bowl, plate) & (closed | over(bowl, plate)))")
    assert not [i for i in lint(rule) if i.level == "error"]


def chunk(x, open_from, steps=10):
    ee = torch.tensor([[x, 0.0, 0.93 + HAND_ABOVE_BOWL]]).repeat(steps, 1)
    grip = (torch.arange(steps) >= open_from).float()          # commanded opening: 0 closed, 1 open
    return ee, grip


def release_vocab():
    return Vocabulary([GripperClosed("closed", threshold=0.5), Over("over", "bowl", "plate")])


def test_an_opening_off_centre_is_repaired_by_moving_not_by_holding_on():
    vocab = release_vocab()
    r = route(vocab.parse("G (closed | over)"), vocab, horizon=10)
    w = scene(0.04)
    held, _ = chunk(0.04, open_from=10)
    assert objective(r, vocab, held, torch.zeros(10), w).value.item() > 0      # fingers stay shut: kept
    centred, grip = chunk(0.01, open_from=5)
    assert objective(r, vocab, centred, grip, w).value.item() > 0              # opens over the centre: kept
    ee, grip = chunk(0.04, open_from=5)
    ee.requires_grad_(), grip.requires_grad_()
    obj = objective(r, vocab, ee, grip, w)
    assert obj.value.item() < 0                                                 # opens 4 cm out: broken
    g_ee, g_grip = torch.autograd.grad(obj.loss, (ee, grip))
    assert (g_ee[5:, 0] > 0).all()                                              # descent moves the open steps inward
    assert g_ee[:5].abs().max() < 1e-6 * g_ee[5:].abs().max()                   # and not the closed ones
    assert g_grip.abs().max() < 1e-2 * g_ee.abs().max()                         # and leaves the fingers alone


def test_the_repaired_chunk_releases_over_the_centre_and_still_releases():
    vocab = release_vocab()
    w = scene(0.04)
    rollout = DeltaEE(0.02)
    actions = torch.zeros(10, 7)
    actions[:, -1] = torch.where(torch.arange(10) >= 5, -1.0, 1.0)            # LIBERO: +1 close, -1 open
    loss = ChunkLoss(vocab.parse("G (closed | over)"), vocab, rollout, w, horizon=10)
    fixed = loss.repair(actions)
    ee, grip = rollout(fixed, w)
    bowl_x = ee[5:, 0] - (w.robot.ee_position[0] - w.object("bowl").position[0])
    assert (bowl_x.abs() < 0.023).all()                                         # over the centre when it opens
    assert torch.allclose(fixed[5:, -1], actions[5:, -1], atol=0.05)            # the policy's release kept
    assert loss(fixed).item() == pytest.approx(0.0, abs=1e-6)
