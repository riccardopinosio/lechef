"""Constraints over advice: the ranked repair (``ChunkLoss(advice=...)``) and the ranked wrapper."""

import pytest
import torch

from lechef import ChunkLoss, DeltaEE, Predicate, RobotState, Snapshot, Vocabulary
from lechef.language.formula import Polarity

T = 10


class XBound(Predicate):
    """The hand's x below ``bound`` (``upper``) or above it: a margin linear in the motion."""

    polarity = Polarity.THROUGHOUT
    differentiable = True
    moves_with_arm = True

    def __init__(self, name, bound, upper=False):
        self.name, self.bound, self.sign = name, bound, (-1.0 if upper else 1.0)

    def margin(self, world):
        return self.sign * (world.robot.ee_position[0] - self.bound)

    def margin_tensor(self, ee, gripper, world):
        return self.sign * (ee[..., 0] - self.bound)


def still():
    """A chunk that keeps the hand where it is (x = 0.3), gripper open."""
    actions = torch.zeros(1, T, 7)
    actions[..., 6] = -1.0
    return actions


def ranked_loss(constraint, advice, ranked=True):
    vocab = Vocabulary([constraint, advice])
    world = Snapshot(0.0, RobotState((0.3, 0.0, 0.2), 1.0))
    c, a = vocab.parse(f"G {constraint.name}"), vocab.parse(f"G {advice.name}")
    if ranked:
        return ChunkLoss(c, vocab, DeltaEE(0.02), world, T, advice=a)
    from lechef.language.formula import and_
    return ChunkLoss(and_(c, a), vocab, DeltaEE(0.02), world, T)


def xs(loss, actions):
    return loss.rollout(actions, loss.world)[0][..., 0]


def test_conflict_the_constraint_wins():
    loss = ranked_loss(XBound("xmax", 0.25, upper=True), XBound("xmin", 0.35))
    x = xs(loss, loss.repair(still()))
    assert float(x.max()) <= 0.24 + 1e-5                    # kept, at guidance's 1 cm target (float32 round trip)
    assert float(x.max()) < 0.35                            # the advice gives way


def test_advice_steers_only_as_far_as_the_constraint_allows():
    loss = ranked_loss(XBound("xmax", 0.60, upper=True), XBound("xmin", 0.70))
    x = xs(loss, loss.repair(still()))
    assert 0.55 < float(x.max()) <= 0.59 + 1e-5           # bisection: within 2^-6 of the whole step


def test_compatible_rules_are_both_met():
    loss = ranked_loss(XBound("xmax", 0.60, upper=True), XBound("xmin", 0.40))
    x = xs(loss, loss.repair(still()))
    assert float(x.min()) >= 0.41 - 1e-5 and float(x.max()) <= 0.59 + 1e-5


def test_nothing_to_fix_returns_the_chunk_itself():
    loss = ranked_loss(XBound("xmax", 0.60, upper=True), XBound("xmin", 0.10))
    chunk = still()
    assert loss.repair(chunk) is chunk


def test_without_advice_clauses_it_is_the_unranked_repair():
    vocab = Vocabulary([XBound("xmax", 0.25, upper=True)])
    world = Snapshot(0.0, RobotState((0.3, 0.0, 0.2), 1.0))
    c = vocab.parse("G xmax")
    ranked = ChunkLoss(c, vocab, DeltaEE(0.02), world, T, advice=vocab.parse("true"))
    plain = ChunkLoss(c, vocab, DeltaEE(0.02), world, T)
    assert torch.equal(ranked.repair(still()), plain.repair(still()))


def test_scoring_covers_both_tiers():
    loss = ranked_loss(XBound("xmax", 0.60, upper=True), XBound("xmin", 0.70))
    assert len(loss.routing.clauses) == 2
    assert float(loss(still())) == pytest.approx(0.70 + 0.01 - 0.3)          # the advice's shortfall, + margin


def test_the_wrapper_keeps_two_monitors():
    from .test_guided import setup

    guided, module, policy, rollout, snap, vocab = setup()
    from lechef import SamplerPatch, wrap
    guided.close()
    vocab = Vocabulary([*vocab.values(), XBound("xmin", 0.9)])
    guided = wrap(policy, "G clear_of_mug", vocab, rollout, adapter=SamplerPatch(module, action_dim=7),
                  horizon=10, advice="G xmin")
    assert "xmin" in str(guided.rules) and "clear_of_mug" in str(guided.rules)
    assert "xmin" in guided.report() and "clear_of_mug" in guided.report()
    guided.select_action({}, snapshot=snap)              # the hand is at x = 0.3: the advice is broken
    assert guided.violations == 0 and guided.advice_violations == 1
    guided.close()
