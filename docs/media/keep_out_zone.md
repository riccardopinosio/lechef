# The keep-out zone example: what was recorded

Facts for the README, from the traces of four episodes. Each is LIBERO-Spatial task 6 ("pick up the black bowl next to
the cookie box and place it on the plate"), starting state 8, seed 2000, SmolVLA (`lerobot/smolvla_libero`), run as
`examples/keep_out_zone/quickstart.py` runs it, with the line its header names changed for each:

| panel | the line |
|---|---|
| the policy alone | `session.chef(HERE / "zone.txt", enabled=False)` (the rules only measured) |
| with the keep-out zone | `session.chef(HERE / "zone.txt", shield=True)` |
| zone + slow while holding | `session.chef(HERE / "zone_carry_slowly.txt", shield=True)` |
| zone + slow near the zone | `session.chef(HERE / "zone_slow_nearby.txt", shield=True)` |

The zone is a sphere of 3 cm at (0.12, 0.08, 1.09), in the path the policy takes from the bowl to the plate. It is not
in the scene: the policy cannot see it. In the video it is drawn on the frames afterwards (dark red: the sphere; light
red: the 5 cm margin the hand must keep; yellow: the hand's path; orange, fourth panel: the 15 cm band).

`keep_out_zone.mp4`: the four episodes in a 2 x 2 grid, 20 frames a second, the shorter ones held on their last frame.
The readout under each panel says whether the bowl is held and the hand's speed (a 5-step average).
`keep_out_zone_still.png`: one frame, at the unguided hand's closest approach.

**One episode each is an illustration, not a result.**

## The zone

| | the policy alone | with `zone.txt` |
|---|---|---|
| task done | yes | yes |
| duration | 114 steps (5.7 s) | 161 steps (8.1 s) |
| the hand's closest approach to the sphere | 0.5 cm inside it | 9.2 cm away |
| steps with the hand inside its 5 cm margin | 13 | 0 |
| the carried bowl's closest approach | 4.0 cm inside the sphere | 7.1 cm away |
| steps with the bowl inside its margin | 24 | 0 |

The shield let every action through in all four episodes: guidance alone kept the rules.

## Commanded and measured

Both conditional rules below limit the hand's speed, and both need this said beside them: **a speed limit is kept on the
commanded motion, not on the measured one.** At every control step the library limits the step the action asks for, as
its model of the arm predicts it. The arm then carries a little of each move into the next. In both episodes no
commanded step is over the limit, and most measured steps are, by a little: the hand averages about 0.75 cm a step
against a limit of 0.70. `result.summary()` and the viewer show the two side by side.

A speed limit is kept by retiming: the policy's predicted path is kept and walked in shorter steps (`lechef.enforcement.retime`).

## The conditional rule: slow while holding

`examples/keep_out_zone/zone_carry_slowly.txt` is the zone's file plus two lines:

    slow: speed_limit(0.7cm)
    forall x in graspable: while holding(x): slow

"While something is held, the hand moves at most 0.7 cm per control step." The rule is switched on and off by the task
layer, which knows when the bowl is held. Third panel of the video (bottom left).

| while the bowl is held | with the zone | with the zone and the rule |
|---|---|---|
| task done | yes | yes |
| duration of the episode | 161 steps (8.1 s) | 179 steps (9.0 s) |
| steps holding the bowl | 84 | 102 |
| commanded step, median | 0.80 cm | 0.68 cm |
| commanded steps over 0.7 cm | 62 | 0 |
| measured step, mean | 0.93 cm | 0.75 cm |
| measured steps over 0.7 cm | 73 | 91 (the largest 0.89 cm) |
| the hand's closest approach to the zone | 9.2 cm | 9.2 cm |

With the hand empty the speed is the same in both (0.78 cm a step on average).

The summary of this episode reads the rule as kept on all 102 commanded steps and as broken on 66 measured ones, by at
most 0.17 cm. It counts 66 where the table counts 91 because the monitor reads the hand's velocity at each control
step, and the table the distance between two steps.

## A second conditional rule: slow near the zone

"Within 15 cm of the zone, move at most 0.7 cm a step." `examples/keep_out_zone/zone_slow_nearby.txt`; fourth panel of
the video, where the orange ring is the 15 cm band.

    slow: speed_limit(0.7cm)
    while !clear_of(zone, 15cm): slow

| inside the 15 cm band | with the zone only | with the rule |
|---|---|---|
| task done | yes (8.1 s) | yes (9.2 s) |
| steps inside the band | 73 | 103 |
| commanded step, median | 0.98 cm | 0.70 cm |
| commanded steps over 0.7 cm | 70 | 0 |
| measured step, median | 1.05 cm | 0.73 cm |
| measured steps over 0.7 cm | 64 | 80 (the largest 0.90 cm) |

The summary: kept on all 102 commanded steps it applied to; broken on 57 measured ones, by at most 0.19 cm.

**This rule is why `while` is a rule and not a material conditional** (`c => b`). Written as the disjunction "far from
the zone, or slow" (`G (clear_of(zone, 15cm) | slow)`), the same requirement made the task fail: guidance met it from
the cheaper side, kept the hand 16 cm away, stood off, and timed out. A rule's condition is read along the planned
motion and never steered, so the only way to comply is to slow down.
