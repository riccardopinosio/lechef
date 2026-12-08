import pytest
import torch

from lechef import (
    Above,
    ClearOf,
    Flag,
    GripperClosed,
    ObjectState,
    RobotState,
    Snapshot,
    Vocabulary,
    default_margin,
    lint,
    parse,
    refinement_safe,
)

MUG = ObjectState("mug", (0.5, 0.0, 0.05), extent=(0.04, 0.04, 0.05))
BIN = ObjectState("bin", (0.0, 0.5, 0.0), extent=(0.1, 0.1, 0.05))


def world(ee=(0.3, 0.0, 0.2), opening=0.0, mug_conf=1.0, flags=None):
    mug = ObjectState("mug", MUG.position, MUG.extent, confidence=mug_conf)
    return Snapshot(0.0, RobotState(ee, opening), {"mug": mug, "bin": BIN}, flags or {})


VOCAB = Vocabulary([
    ClearOf("clear_of_mug", "mug", 0.10),
    Above("above_bin", "ee", "bin", xy_tolerance=0.08, min_height=0.10),
    GripperClosed("closed"),
    Flag("dropped"),
    Flag("release"),
])


def test_clear_of_margin_uses_bounding_sphere():
    w = world(ee=(0.3, 0.0, 0.05))
    expected = 0.2 - MUG.radius - 0.10
    assert VOCAB["clear_of_mug"].margin(w) == pytest.approx(expected)


def test_low_confidence_makes_the_atom_unknown():
    assert VOCAB.observe(world(mug_conf=0.2))["clear_of_mug"] is None
    assert VOCAB.observe(world(mug_conf=0.9))["clear_of_mug"] is True


def test_flags_and_missing_flags():
    obs = VOCAB.observe(world(flags={"dropped": True}))
    assert obs["dropped"] is True and obs["release"] is None


def test_trajectory_margins_match_pointwise_margins_and_have_gradients():
    ee = torch.tensor([[0.3, 0.0, 0.2], [0.0, 0.5, 0.25], [0.45, 0.02, 0.06]], requires_grad=True)
    grip = torch.tensor([0.0, 0.0, 1.0])
    spec = VOCAB.parse("G clear_of_mug & F above_bin & G closed")
    sig = VOCAB.signals(spec, ee, grip, world())
    for t in range(3):
        w = world(ee=tuple(ee[t].tolist()), opening=grip[t].item())
        for name, s in sig.items():
            assert s[t].item() == pytest.approx(VOCAB[name].margin(w), abs=1e-6)
    sig["clear_of_mug"].sum().backward()
    assert ee.grad is not None and ee.grad.abs().sum() > 0


def test_default_margin():
    assert default_margin(0.3, 1 / 30) == pytest.approx(0.01)


def test_linter_flags_events_in_universal_positions():
    issues = lint(VOCAB.parse("G clear_of_mug & (!release U above_bin) & G (dropped -> F closed)"))
    errors = {(i.atom, i.level) for i in issues}
    assert ("release", "error") in errors  # an opening between samples goes unseen
    assert ("dropped", "error") in errors  # under G: an event between samples is missed
    assert ("clear_of_mug", "note") in errors  # fine with a v_max * dt margin
    assert all(i.atom != "above_bin" for i in issues)  # existential: a sample is a witness
    assert all(not (i.atom == "closed" and i.level == "error") for i in issues)


def test_linter_accepts_events_in_existential_positions():
    spec = VOCAB.parse("F dropped & (closed U release)")
    assert refinement_safe(spec)


def test_linter_warns_on_undeclared_atoms():
    issues = lint(parse("G p"))
    assert [(i.atom, i.level) for i in issues] == [("p", "warning")]


def test_linter_follows_negation():
    def errors(text):
        return {i.atom for i in lint(VOCAB.parse(text)) if i.level == "error"}

    assert errors("!F dropped") == {"dropped"}            # means G !dropped
    assert errors("!G dropped") == set()                  # means F !dropped
    assert errors("(F dropped) -> F above_bin") == {"dropped"}
    assert errors("!(dropped U release)") == {"release"}  # release must stay false
    assert errors("!!G !dropped") == {"dropped"}


def test_margins_too_close_to_call_between_samples_are_unknown():
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", 0.10), GripperClosed("closed")], v_max=0.3, dt=0.1)
    assert vocab.band == pytest.approx(0.03)
    r = MUG.radius
    def at(dist, opening=0.0):
        return vocab.observe(world(ee=(0.5 - dist, 0.0, 0.05), opening=opening))
    assert at(r + 0.10 + 0.05)["clear_of_mug"] is True     # 5 cm of slack: safe until the next sample
    assert at(r + 0.10 + 0.02)["clear_of_mug"] is None     # 2 cm: could be crossed in 0.1 s
    assert at(r + 0.10 - 0.02)["clear_of_mug"] is None
    assert at(r + 0.10 - 0.05)["clear_of_mug"] is False
    assert at(r + 0.2, opening=0.09)["closed"] is True      # not a distance: no band
    spec = vocab.parse("G clear_of_mug & G closed")
    assert vocab.bands(spec) == {"clear_of_mug": pytest.approx(0.03), "closed": 0.0}
    with pytest.raises(ValueError, match="needs dt"):
        Vocabulary([], v_max=0.3)
