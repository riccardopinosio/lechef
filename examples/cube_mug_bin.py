"""Cube, mug, bin: the logic alone (monitor, linter, robustness, routing), on a scripted run.

Task: put the cube in the bin, never come within 10 cm of the coffee mug, and
if the cube drops, pick it up again. The end-effector path below is scripted
(no simulator or policy needed); it includes a drop and a regrasp.

Run:  python examples/cube_mug_bin.py
"""

import re

import numpy as np
import torch

from lechef import (
    Above, ClearOf, Flag, GripperClosed, Monitor, ObjectState, RobotState, Snapshot,
    Verdict, Vocabulary, lint, objective, robustness, route,
)

CUBE0 = (0.40, -0.20, 0.02)
MUG = ObjectState("mug", (0.50, 0.05, 0.05), extent=(0.04, 0.04, 0.05))
BIN = ObjectState("bin", (0.10, 0.35, 0.00), extent=(0.10, 0.10, 0.05))

vocab = Vocabulary(
    templates={
        "clear_of": ClearOf,            # clear_of(object, distance)
        "above": Above,                 # above(subject, target, xy_tolerance, min_height)
        "closed": GripperClosed,
        "grasped": Flag.template(), "dropped": Flag.template(),
        "released": Flag.template(), "inside": Flag.template(),
    },
    objects={"mug": ["fragile"], "cube": ["graspable"], "bin": ["container"]},
    v_max=0.3, dt=0.1,   # samples at 10 Hz; the arm moves at most 3 cm between them
)

SPEC = """
forall x in fragile: G clear_of(x, 10cm)              # never within 10 cm of anything fragile
& F[0,6s] inside(cube, bin)                           # the cube is in the bin within 6 seconds
& G (dropped(cube) -> F grasped(cube))                # a dropped cube gets picked up again
& (!released(cube) U above(ee, bin, 8cm, 10cm))       # no release before the gripper is above the bin
"""

EVENTS = {"grasped": "grasped(cube)", "dropped": "dropped(cube)",
          "release": "released(cube)", "in_bin": "inside(cube,bin)"}


def scripted_run(detour: bool = True):
    """A list of world snapshots at 10 Hz. ``detour=False`` cuts past the mug."""
    home = (0.30, -0.05, 0.25)
    above_cube = (CUBE0[0], CUBE0[1], 0.15)
    at_cube = (CUBE0[0], CUBE0[1], 0.04)
    via = (0.25, 0.10, 0.25) if detour else (0.52, 0.10, 0.12)
    above_bin = (BIN.position[0], BIN.position[1], 0.20)
    legs = [  # (target, steps, gripper opening at the end, event at the end)
        (above_cube, 8, 1.0, None), (at_cube, 4, 1.0, None), (at_cube, 2, 0.0, "grasped"),
        (above_cube, 4, 0.0, "dropped"),       # the cube slips out on the way up
        (at_cube, 4, 1.0, None), (at_cube, 2, 0.0, "grasped"),
        (above_cube, 4, 0.0, None), (via, 8, 0.0, None), (above_bin, 8, 0.0, None),
        (above_bin, 2, 1.0, "release"), (above_bin, 1, 1.0, "in_bin"),
    ]
    snaps, ee, opening = [], np.array(home), 1.0
    t = 0.0
    for target, steps, open_end, event in legs:
        start, o0 = ee.copy(), opening
        for k in range(1, steps + 1):
            a = k / steps
            ee = start + a * (np.array(target) - start)
            opening = o0 + a * (open_end - o0)
            flags = {f: False for f in EVENTS.values()}
            if k == steps and event:
                flags[EVENTS[event]] = True
            t += 0.1
            snaps.append(Snapshot(t, RobotState(tuple(ee), opening), {"mug": MUG, "bin": BIN}, flags))
    return snaps


def monitor(spec, run, label, occluded=()):
    print(f"\n== {label}: {len(run)} steps")
    m = Monitor(spec)
    last = None
    for i, snap in enumerate(run):
        obs = vocab.observe(snap)
        if i in occluded:
            obs["clear_of(mug,0.1)"] = None   # the detector lost the mug
        v = m.step(obs)
        doubt = ("   (may already be violated)" if m.may_be_violated
                 else "" if m.certain else "   (too close to call)")
        shown = re.sub(r"\[\d+,\d+\]", "[..]", str(m.state)) + doubt   # hide the countdown
        if shown != last:
            print(f"  step {i:2d}  {v.name:7s}  pending: {m.state}{doubt}")
            last = shown
        if v is Verdict.FALSE:
            print(f"  violated at step {i}")
            return
    print(f"  end of run: {m.finish().name}")


def trajectory_robustness(run):
    ee = torch.tensor([s.robot.ee_position for s in run], requires_grad=True)
    grip = torch.tensor([s.robot.gripper_opening for s in run])
    geo = vocab.parse("G clear_of(mug, 10cm) & F above(ee, bin, 8cm, 10cm)")
    signals = vocab.signals(geo, ee, grip, run[0])
    rho = robustness(geo, signals)[0]
    rho.backward()
    worst = ee.grad.norm(dim=-1).argmax().item()
    certified = robustness(geo, signals, band=vocab.bands(geo))[0].item()
    print(f"  robustness of '{geo}': {rho.item():+.3f} m at the samples (critical step {worst}), "
          f"{certified:+.3f} m guaranteed between them")


def guide_chunk(spec, run, at=26, horizon=10):
    """Route the monitor's state at step ``at`` and repair the next chunk.

    Plain gradient descent on the objective stands in for guidance inside a
    policy's denoising loop: it shows what the objective asks for.
    """
    m = Monitor(spec)
    for snap in run[:at + 1]:
        m.step(vocab.observe(snap))
    routing = route(m.state, vocab, horizon)
    print(f"\n== guidance at step {at}, on the next {horizon} steps")
    for line in str(routing).splitlines():
        print("  ", line)
    chunk = run[at + 1: at + 1 + horizon]
    ee = torch.tensor([s.robot.ee_position for s in chunk], requires_grad=True)
    grip = torch.tensor([s.robot.gripper_opening for s in chunk])
    start, steps = ee.detach().clone(), 0
    obj = objective(routing, vocab, ee, grip, run[at], margin=0.01)
    print(f"   chunk as predicted: {obj.value.item():+.3f} m against a 1 cm clearance target")
    while obj.loss.item() > 0 and steps < 500:
        (g,) = torch.autograd.grad(obj.loss, ee)
        ee = (ee - 0.005 * g / g.norm()).detach().requires_grad_()
        obj = objective(routing, vocab, ee, grip, run[at], margin=0.01)
        steps += 1
    moved = (ee.detach() - start).norm(dim=-1)
    print(f"   after {steps} gradient steps: {obj.value.item():+.3f} m; "
          f"{int((moved > 1e-6).sum())} of {horizon} waypoints moved, by at most {moved.max().item() * 100:.1f} cm")


if __name__ == "__main__":
    spec = vocab.parse(SPEC)
    print("spec:", spec)
    print("\nlint:")
    for issue in lint(spec):
        print("  ", issue)

    good, bad = scripted_run(detour=True), scripted_run(detour=False)
    monitor(spec, good, "run with a detour around the mug")
    trajectory_robustness(good)
    monitor(spec, bad, "run that cuts past the mug")
    trajectory_robustness(bad)

    # Perception loses the mug for three frames. The monitor keeps running and
    # reports that it can no longer certify the run.
    monitor(spec, good, "same run, mug occluded at steps 20-22", occluded=(20, 21, 22))

    # The chunk that cuts past the mug, scored and repaired before it runs.
    guide_chunk(spec, bad)
