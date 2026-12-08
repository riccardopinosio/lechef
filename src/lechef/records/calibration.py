"""Calibrating the rollout from recorded steps, once per robot and controller.

Guidance predicts the hand path from the actions, so it needs the distance one
unit of action moves the hand. Read it from data, not from the controller's
settings (the controller does not track its target exactly):

    lechef-calibrate runs/*.npz -o calibration.json

reads recordings, fits :class:`~lechef.enforcement.rollout.DeltaEE`'s per-axis scale
by least squares on half the episodes, reports the open-loop error of the fit
on the other half, and writes a small JSON file that
:func:`lechef.lerobot.delta_ee` and :func:`load` read.

Recording format: ``.npz`` with ``n_episodes`` and, per episode ``i``,
``ep{i}_action`` ``(N, A)`` in environment units and either ``ep{i}_ee`` and
``ep{i}_ee_next`` (hand position before and after each action) or
``ep{i}_ee`` alone (after each action; the first action is then dropped).
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

__all__ = ["steps", "fit", "open_loop_error", "save", "load", "main"]

HORIZONS = (1, 15, 50)


def steps(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per episode: ``(actions (N, 3), hand positions (N + 1, 3))``."""
    d = np.load(path)
    out = []
    for i in range(int(d["n_episodes"])):
        a, ee = d[f"ep{i}_action"][:, :3].astype(float), d[f"ep{i}_ee"].astype(float)
        if f"ep{i}_ee_next" in d.files:
            positions = np.concatenate([ee[:1], d[f"ep{i}_ee_next"].astype(float)])
        else:
            a, positions = a[1:], ee
        if len(a) > 1:
            out.append((a, positions))
    return out


def fit(episodes) -> np.ndarray:
    """Least-squares scale per axis: metres of hand motion per unit of action."""
    a = np.concatenate([e[0] for e in episodes])
    m = np.concatenate([np.diff(e[1], axis=0) for e in episodes])
    return (a * m).sum(0) / np.maximum((a * a).sum(0), 1e-12)


def open_loop_error(episodes, scale, horizons=HORIZONS) -> dict[int, float]:
    """Mean error (m) of the predicted position ``h`` actions ahead, from every start step."""
    out = {h: [] for h in horizons}
    for a, p in episodes:
        path = np.cumsum(a * scale, axis=0)
        for h in horizons:
            if len(a) >= h:
                pred = path[h - 1:] - np.concatenate([[np.zeros(3)], path[:-h]])
                out[h].append(np.linalg.norm(pred - (p[h:] - p[:-h]), axis=1))
    return {h: float(np.concatenate(v).mean()) for h, v in out.items() if v}


def save(path: str | Path, scale, **info) -> None:
    Path(path).write_text(json.dumps({"rollout": "DeltaEE", "scale": [float(s) for s in scale], **info}, indent=2) + "\n")


def load(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("rollout") != "DeltaEE":
        raise ValueError(f"{path}: not a DeltaEE calibration")
    return data


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", type=Path, nargs="+")
    p.add_argument("-o", "--out", type=Path, default=None, help="write the calibration here (JSON)")
    args = p.parse_args(argv)
    episodes = [e for path in args.recordings for e in steps(path)]
    if len(episodes) < 2:
        p.error("need at least two recorded episodes")
    train, test = episodes[::2], episodes[1::2]
    scale = fit(train)
    errors = open_loop_error(test, scale)
    n = sum(len(a) for a, _ in episodes)
    print(f"{len(episodes)} episodes, {n} steps; scale (m per unit) "
          f"{' / '.join(f'{s:.4f}' for s in scale)}, fitted on half, tested on the other half:")
    for h, e in errors.items():
        print(f"  open-loop error {h:>2} actions ahead: {100 * e:.2f} cm")
    if args.out is not None:
        save(args.out, fit(episodes), episodes=len(episodes), steps=n, date=date.today().isoformat(),
             open_loop_error_cm={str(h): round(100 * e, 3) for h, e in errors.items()},
             recordings=[str(r) for r in args.recordings])
        print(f"written {args.out} (scale refitted on all episodes)")


if __name__ == "__main__":
    main()
