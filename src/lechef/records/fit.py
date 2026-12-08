"""Fitting the advice's numbers on a policy's own successes.

The advice for ``place`` (``rules/domain.txt``) has shapes that come
from geometry and numbers that are the policy's: how steep a cone its carries
come down in, how near the centre it lets go, how fast it closes on the target.
This module reads those numbers off recorded episodes of the policy **running
alone**, with no reward and nothing tuned by hand:

    lechef-fit-advice runs/*.trace.jsonl.gz -o my_policy.txt

    from lechef.records.fit import fit_advice, from_trace
    fitted = fit_advice([from_trace(p) for p in paths])
    fitted.write("my_policy.txt")                    # a settings file: give it to the session (settings=)

Record the episodes with the rules only measured and a trace each, e.g.
``session.run(session.chef(rules, enabled=False), state=i, trace=f"runs/{i}.trace.jsonl.gz")``
(a trace of the policy alone is small: no guidance to record). A few dozen
successful placements are the least that gives stable numbers; the numbers
shipped for SmolVLA in LIBERO come from 14 to 203 successes, depending on the
number (:func:`fit_advice` reports how many each one stands on).

**The three fits**, each on successes only (failures are too few to separate
from, and the advice is meant to keep the policy where it already succeeds):

* **the cone** (``funnel: slope, height``; :func:`fit_funnel`): over the steps at
  which the object is held with the placement pending, its height above the
  target against its horizontal distance from the target's centre. The most
  restrictive cone that still admits ``admit`` of the carries that ended in a
  placement; restrictive = the largest area under it;
* **the release** (``over: radius``; ``closed: threshold``; :func:`fit_release`):
  the object's horizontal distance from the centre at the step the policy first
  commands the fingers open in the last carry. The radius that admits ``admit``
  of the successful releases;
* **the approach** (``approach: rate, horizon``; :func:`fit_approach`): over
  windows of ``horizon`` steps of successful carries, between the release radius
  and the cone's reach, the share of the horizontal distance closed. The most
  restrictive rate that ``admit`` of the windows keep. Per window, not per
  carry: a policy dithers from step to step, and a rate is judged over a window.

**What an episode must carry** (:class:`Episode`): at every control step, what
the task layer says is held and which step of the task is next, the events it
inferred, where the objects are, the opening the policy commanded; and whether
the episode succeeded. A trace has all of it (:func:`from_trace`). Recordings
that have only the hand, the fingers and the objects can be labelled afterwards
by replaying them through the task layer (:func:`replay`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..task.configuration import write_calibration
from ..world.state import ObjectState, RobotState, Snapshot

__all__ = ["Episode", "Fitted", "replay", "from_trace", "outcome", "carry", "fit_funnel", "fit_release",
           "fit_approach", "fit_advice", "SLOPES", "HEIGHTS"]

SLOPES = np.round(np.arange(0.2, 3.001, 0.05), 3)
HEIGHTS = np.round(np.arange(0.03, 0.161, 0.005), 3)
"""The cones tried: slopes (metres of height per metre of distance) and full heights (metres)."""


@dataclass
class Episode:
    """One recorded episode with the task layer's reading of it.

    ``held[k]``: the object held at step ``k`` (or ``None``); ``pending[k]``: the next step of the task
    (``"place(bowl,plate)"``), or ``None``; ``events``: ``(step, event)`` as the layer inferred them;
    ``positions[name]``: ``(T, 3)``, each object's centre; ``last``: the objects at the last step (with their
    sizes: whether the object rests on the target is read from them); ``commanded``: ``(T,)``, the opening the
    policy commanded (0 closed, 1 open), or ``None`` when it was not recorded (no release fit then);
    ``goal``: ``(object, target)`` of the placement; ``success``: whether the task was done."""

    held: Sequence[str | None]
    pending: Sequence[str | None]
    events: Sequence[tuple[int, str]]
    positions: Mapping[str, np.ndarray]
    last: Mapping[str, ObjectState]
    goal: tuple[str, str]
    success: bool
    commanded: np.ndarray | None = None
    source: str = ""

    def __len__(self) -> int:
        return len(self.held)

    @property
    def stage(self) -> np.ndarray:
        """The steps of the place stage: something held, a placement pending."""
        return np.array([k for k in range(len(self)) if self.held[k] is not None and self.pending[k] is not None
                         and self.pending[k].startswith("place")], dtype=int)


def _goal(facts) -> tuple[str, str]:
    """``(object, target)`` of a goal ``on(object, target)`` (the first such fact)."""
    for fact, value in facts:
        if value and fact.startswith("on("):
            x, y = fact[fact.index("(") + 1:-1].split(",")
            return x.strip(), y.strip()
    raise ValueError(f"the task has no goal on(object, target): {list(facts)}")


def replay(ee, opening, objects: Sequence[Mapping[str, ObjectState]], problem, *, success: bool, commanded=None,
           dt: float = 0.05, source: str = "") -> Episode:
    """Label a recording afterwards: ``ee`` ``(T, 3)``, ``opening`` ``(T,)`` (the fingers, 0 closed to 1 open)
    and ``objects`` (per step, by name) replayed through a task layer for ``problem``
    (a :class:`lechef.task.layer.Problem`). No simulator and no policy."""
    from ..task.layer import TaskLayer

    layer = TaskLayer(problem)
    held, pending, events = [], [], []
    for k in range(len(ee)):
        tracked, planned = layer.step(Snapshot(dt * k, RobotState(tuple(float(v) for v in ee[k]), float(opening[k])), objects[k]))
        events += [(k, e.name) for e in tracked.happened]
        held.append(layer.held)
        pending.append(planned.event.name if planned.event is not None else None)
    names = list(objects[0])
    positions = {n: np.array([objects[k][n].position for k in range(len(ee))], dtype=float) for n in names}
    return Episode(held, pending, events, positions, dict(objects[len(ee) - 1]), _goal(problem.goal), bool(success),
                   None if commanded is None else np.asarray(commanded, dtype=float), source)


def from_trace(path: str | Path) -> Episode:
    """An episode from a trace (:mod:`lechef.records.trace`) of a run with a task: the layer's reading is the one
    recorded while it ran, and the commanded opening is that of the action that went out."""
    from .trace import load_trace

    trace = load_trace(path)
    header, steps = trace["header"], trace["steps"]
    if not steps or steps[0].get("layer") is None:
        raise ValueError(f"{path}: the trace has no task layer (the run had no task), so nothing says what was held and when")
    names = list(steps[0]["world"]["objects"])
    positions = {n: np.array([s["world"]["objects"][n]["position"] for s in steps], dtype=float) for n in names}
    final = steps[-1]["world"]["objects"]
    last = {n: ObjectState(n, tuple(final[n]["position"]), extent=tuple(final[n]["extent"])) for n in names}
    commanded = np.array([s["sampler"]["final"]["gripper"][0] if s["sampler"].get("final") else np.nan for s in steps])
    success = ((trace["summary"] or {}).get("final") or {}).get("success")
    if success is None:
        raise ValueError(f"{path}: the trace does not say whether the task was done (stop_trace(success=...))")
    return Episode([s["layer"]["held"] for s in steps], [s["layer"]["pending"] for s in steps],
                   [(k, e) for k, s in enumerate(steps) for e in s["layer"]["happened"]], positions, last,
                   _goal(header["layer"]["goal"]), bool(success), commanded, str(path))


def carry(ep: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Over the place stage: the held object's horizontal distance from the target's centre and its height above
    it (centre to centre), metres."""
    x, y = ep.goal
    rel = ep.positions[x][ep.stage] - ep.positions[y][ep.stage]
    return np.hypot(rel[:, 0], rel[:, 1]), rel[:, 2]


def outcome(ep: Episode, *, centred: float = 0.03, radius: float = 0.15) -> str:
    """How the carry ended, from the layer's events and where the object is at the end: ``"placed"`` (resting on
    the target within ``centred`` of its centre, held or released), ``"off target"`` (on or near the target, not
    centred), ``"hover"`` (still held, not resting on it), or what the placement advice cannot help with:
    ``"no grasp"``, ``"slip"``, ``"other"``."""
    from ..task.observers import resting_on

    x, y = ep.goal
    kinds = [name.split("(")[0] for _, name in ep.events]
    rho_end = float(np.hypot(*(np.subtract(ep.last[x].position, ep.last[y].position)[:2])))
    resting = resting_on(ep.last[x], ep.last[y])
    on_target = resting and rho_end < centred
    if "pick" not in kinds:
        return "no grasp"
    if kinds[-1] == "slip":
        return "slip"
    if ep.held[-1] == x:
        return "placed" if on_target else ("off target" if resting else "hover")
    if kinds[-1] == "release":
        return "placed" if on_target else ("off target" if rho_end < radius else "other")
    return "other"


def below_cone(rho: np.ndarray, h: np.ndarray, slope: float, height: float, *, tolerance: float = 0.005,
               radius: float = 0.15) -> float:
    """How far (metres) a carry goes below the cone ``min(height, slope * (rho - tolerance))`` within ``radius``
    of the centre; negative when it never does (``-1`` when it never comes within the radius)."""
    near = rho < radius
    if not near.any():
        return -1.0
    return float((np.minimum(height, slope * (rho[near] - tolerance)) - h[near]).max())


def fit_funnel(carries: Sequence[tuple[np.ndarray, np.ndarray]], *, admit: float = 0.95, depth: float = 0.005,
               tolerance: float = 0.005, radius: float = 0.15, slopes=SLOPES, heights=HEIGHTS) -> tuple[float, float]:
    """``(slope, height)`` of the most restrictive cone that admits ``admit`` of ``carries`` (each ``(rho, h)``
    over a place stage that ended in a placement: :func:`carry`). A carry is admitted when it goes no more than
    ``depth`` below the cone; restrictive is the largest area under the cone out to ``radius``."""
    if not carries:
        raise ValueError("no carry that ended in a placement: nothing to fit the cone on")
    grid = np.linspace(0, radius, 61)
    best = None
    for k in slopes:
        for H in heights:
            ok = np.mean([below_cone(rho, h, k, H, tolerance=tolerance, radius=radius) <= depth for rho, h in carries])
            if ok >= admit:
                area = np.clip(np.minimum(H, k * (grid - tolerance)), 0, None).mean()
                if best is None or area > best[0]:
                    best = (area, float(k), float(H))
    if best is None:
        raise ValueError(f"no cone on the grid admits {admit:.0%} of the {len(carries)} carries")
    return best[1], best[2]


def release(ep: Episode, *, threshold: float = 0.5, reach: float = 0.15) -> float | None:
    """The held object's horizontal distance from the target's centre at the release: the first step of the last
    carry (after the last pick), inside the place stage, at which the policy commands an opening above
    ``threshold``. ``None`` when there is none within ``reach`` (an opening far from the target is a regrasp or
    a drop, not a placing; and an episode that ends at first contact never releases)."""
    if ep.commanded is None:
        raise ValueError("the episode has no commanded opening: the release cannot be fitted on it")
    picks = [k for k, name in ep.events if name.startswith("pick")]
    if not picks:
        return None
    at = next((k for k in ep.stage if picks[-1] <= k < len(ep.commanded) and ep.commanded[k] > threshold), None)
    if at is None:
        return None
    x, y = ep.goal
    rho = float(np.hypot(*(ep.positions[x][at] - ep.positions[y][at])[:2]))
    return rho if rho < reach else None


def fit_release(distances: Sequence[float], *, admit: float = 0.95) -> float:
    """The radius (metres) that admits ``admit`` of the successful releases (:func:`release`)."""
    if not len(distances):
        raise ValueError("no successful release: nothing to fit the radius on (episodes that end at first "
                         "contact never release)")
    return float(np.quantile(np.asarray(distances, dtype=float), admit))


def windows(ep: Episode, *, over: float, reach: float = 0.15, horizon: int = 15) -> np.ndarray:
    """For every window of ``horizon`` steps that starts and ends with the goal's object held, starting between
    ``over`` and ``reach`` of the target's centre: the horizontal distance at its end over that at its start."""
    x, y = ep.goal
    held = np.array([h == x for h in ep.held])
    rho = np.linalg.norm(ep.positions[x][:, :2] - ep.positions[y][:, :2], axis=1)
    start = np.flatnonzero(held & (rho > over) & (rho < reach))
    start = start[start + horizon < len(rho)]
    start = start[held[start + horizon]]
    return rho[start + horizon] / rho[start]


def fit_approach(approaches: Sequence[np.ndarray], *, admit: float = 0.95) -> float:
    """The rate that ``admit`` of the windows keep: ``1 - `` the ``admit`` quantile of the ratios
    (:func:`windows`), all successful approaches pooled."""
    if not approaches:
        raise ValueError("no window of a successful approach: nothing to fit the rate on")
    return 1.0 - float(np.quantile(np.concatenate(approaches), admit))


@dataclass
class Fitted:
    """The advice's numbers for a policy, with what each stands on. ``settings``: per predicate, its numbers
    (lengths in metres); ``notes``: per predicate, one line saying what it is and from how many episodes."""

    settings: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def lines(self) -> dict[str, str]:
        """Per predicate, its numbers as a settings file writes them."""
        out = {}
        if "funnel" in self.settings:
            out["funnel"] = f"slope {round(self.settings['funnel']['slope'], 2)}, height {round(100 * self.settings['funnel']['height'], 1)}cm"
        if "over" in self.settings:
            out["over"] = f"radius {round(1000 * self.settings['over']['radius']) / 10}cm"
        if "closed" in self.settings:
            out["closed"] = f"threshold {self.settings['closed']['threshold']}"
        if "approach" in self.settings:
            out["approach"] = f"rate {round(self.settings['approach']['rate'], 3)}, horizon {self.settings['approach']['horizon']}"
        return out

    def write(self, path: str | Path, *, header: str | None = None) -> Path:
        """Set this fit's lines in the settings file ``path`` (made if it is not there; other lines are kept)."""
        path = Path(path)
        header = header or (f"# {path.name}\n#\n# The numbers of the advice for one policy, fitted on its own successful, unguided "
                            f"episodes (lechef.records.fit).\n# A settings file: one line per advice predicate.")
        for name, values in self.lines().items():
            write_calibration(path, name, values, self.notes[name], header=header)
        return path

    def __str__(self) -> str:
        return "\n".join(f"{name + ': ' + values:<40}# {self.notes[name]}" for name, values in self.lines().items())


def fit_advice(episodes: Sequence[Episode], *, admit: float = 0.95, threshold: float = 0.5, reach: float = 0.15,
               horizon: int = 15, depth: float = 0.005, over: float | None = None) -> Fitted:
    """The numbers of the place advice from ``episodes`` of the policy running alone (see the module's text).
    What cannot be fitted is left out, with the reason in ``notes["skipped"]``: the release needs the
    commanded opening and at least one successful release; the approach needs the release radius (``over``
    gives it when the release is not fitted here)."""
    fitted, skipped = Fitted(), []
    placed = [carry(e) for e in episodes if outcome(e, radius=reach) == "placed"]
    fitted.counts = {"episodes": len(episodes), "successes": sum(e.success for e in episodes), "placed": len(placed)}
    try:
        slope, height = fit_funnel(placed, admit=admit, depth=depth, radius=reach)
        fitted.settings["funnel"] = {"slope": slope, "height": height}
        fitted.notes["funnel"] = (f"the most restrictive cone that admits {admit:.0%} of {len(placed)} carries that "
                                  f"ended in a placement")
    except ValueError as e:
        skipped.append(f"funnel: {e}")
    if all(e.commanded is not None for e in episodes) and episodes:
        found = [(release(e, threshold=threshold, reach=reach), e.success) for e in episodes]
        good = [r for r, ok in found if r is not None and ok]
        fitted.counts["releases"] = len(good)
        try:
            radius = fit_release(good, admit=admit)
            fitted.settings["over"] = {"radius": round(radius, 3)}
            fitted.settings["closed"] = {"threshold": threshold}
            fitted.notes["over"] = f"admits {admit:.0%} of {len(good)} successful releases ({100 * radius:.2f} cm)"
            fitted.notes["closed"] = "the commanded opening that counts as a release"
            over = round(radius, 3) if over is None else over
        except ValueError as e:
            skipped.append(f"over, closed: {e}")
    else:
        skipped.append("over, closed: the episodes have no commanded opening")
    if over is not None:
        approaches = [w for w in (windows(e, over=over, reach=reach, horizon=horizon) for e in episodes if e.success) if len(w)]
        fitted.counts["windows"], fitted.counts["approaches"] = int(sum(len(w) for w in approaches)), len(approaches)
        try:
            rate = fit_approach(approaches, admit=admit)
            fitted.settings["approach"] = {"rate": rate, "horizon": horizon}
            fitted.notes["approach"] = (f"admits {admit:.0%} of {fitted.counts['windows']} {horizon}-step windows of "
                                        f"{len(approaches)} successful approaches")
        except ValueError as e:
            skipped.append(f"approach: {e}")
    else:
        skipped.append("approach: it needs the release radius (over=), which was not fitted")
    if skipped:
        fitted.notes["skipped"] = "; ".join(skipped)
    return fitted


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", nargs="+", type=Path, help="traces of the policy running alone, with a task (files or folders)")
    p.add_argument("-o", "--out", type=Path, default=None, help="the settings file to write the numbers into")
    p.add_argument("--admit", type=float, default=0.95, help="the share of the policy's successes each number admits")
    p.add_argument("--threshold", type=float, default=0.5, help="the commanded opening that counts as a release")
    args = p.parse_args(argv)
    from .viewer import find_traces

    paths = [path for target in args.traces for path in find_traces(target).values()]
    if not paths:
        raise SystemExit("no trace files given")
    fitted = fit_advice([from_trace(path) for path in paths], admit=args.admit, threshold=args.threshold)
    c = fitted.counts
    print(f"{c['episodes']} episodes, {c['successes']} successful, {c['placed']} carries that ended in a placement")
    print(fitted)
    if "skipped" in fitted.notes:
        print("not fitted: " + fitted.notes["skipped"])
    if c["placed"] < 30:
        print(f"warning: {c['placed']} placements is few: the numbers will move with a few more episodes")
    if args.out is not None:
        print(f"wrote {fitted.write(args.out)}")


if __name__ == "__main__":
    main()
