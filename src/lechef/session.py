"""A session: the pieces a chef needs, in one place.

    session = libero(policy="lerobot/smolvla_libero", suite="libero_spatial", task_id=6)   # lechef.lerobot
    chef = session.chef("zone.txt", shield=True)       # the policy under the rules of zone.txt
    result = session.run(chef, trace="zone.trace.jsonl.gz")

The pieces, whatever the robot:

* ``policy``: the frozen policy (a LeRobot flow-matching policy, or any policy with a sampler adapter);
* ``rollout``: from an action chunk to the hand's predicted path (:mod:`lechef.enforcement.rollout`);
* ``world``: where the hand and the objects are, anything with ``snapshot()`` (a simulator's ground truth,
  :class:`lechef.world.sim.SimWorldState`, or perception of your own);
* ``task`` (optional): the objects with their roles and the goal (:class:`lechef.task.layer.Problem`). Without it,
  rules cannot quantify over roles or be switched by the task's stages, and there is no advice;
* ``settings``: the numbers that are the robot's or the policy's (:func:`lechef.task.rulebook.parse_settings`).

:class:`Session` takes them as given: for a robot or a simulator of your own, supply all five and drive your own
loop with ``chef.select_action(batch)``. A session for an environment the library knows (LIBERO through LeRobot:
:func:`lechef.lerobot.libero`) builds them and can also run an episode (:meth:`Session.run`).

Nothing in a session is needed by the core: ``session.chef(rules)`` is
``wrap(session.policy, session.rulebook(rules), session.rollout, session.world)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .enforcement.guided import GuidedPolicy, wrap
from .task.rulebook import Rulebook

__all__ = ["Session", "Result", "NotInWorld"]


class NotInWorld(UserWarning):
    """A rule names an object the session's world does not have right now."""


@dataclass
class Result:
    """How an episode went. ``broken``: the control steps at which the monitor found a constraint broken, as
    measured in the world (a speed limit kept on every commanded step can still read as broken on the steps
    where the real arm carried a little further)."""

    success: bool
    steps: int
    seconds: float
    broken: int = 0
    trace: Path | None = None
    video: Path | None = None

    def __str__(self) -> str:
        text = f"task {'done' if self.success else 'not done'} in {self.steps} steps ({self.seconds:.1f} s)"
        text += f"; a constraint measured as broken on {self.broken} step{'s' * (self.broken != 1)}"
        if self.trace is not None:
            text += f"; trace: {self.trace}"
        return text

    def summary(self) -> str:
        """The episode rule by rule, from its trace (:func:`lechef.records.summary.summary_text`): each rule kept or
        broken, as commanded and as measured, and where guidance and the shield acted. Needs ``trace``."""
        if self.trace is None:
            raise ValueError("no trace of this episode: run it with trace=...")
        from .records.summary import summary_text
        return summary_text(self.trace)


class Session:
    """The pieces, as given (see the module's text). ``settings``: a file, several, or a mapping."""

    def __init__(self, policy, rollout, world=None, *, task=None, settings=None, adapter=None, domain=None):
        self.policy, self.rollout, self.world = policy, rollout, world
        self.task, self.settings, self.adapter = task, settings, adapter
        self.domain = domain                                 # your own domain files, beside the library's
        self.chefs: list[GuidedPolicy] = []                  # made here, closed with the session

    def rulebook(self, rules: str | Path, **options) -> Rulebook:
        """``rules`` (a rules file, or its text) read for this session's task, with its settings
        (:meth:`lechef.task.rulebook.Rulebook.load`; ``options`` go to it, e.g. ``domain=``, ``advice=``)."""
        return Rulebook.load(rules, self, **options)

    def chef(self, rules: str | Path | Rulebook, **options) -> GuidedPolicy:
        """The session's policy under ``rules`` (a rules file, its text, or a rulebook already read):
        ``wrap(policy, rulebook, rollout, world)``. ``options`` go to :func:`lechef.wrap`, e.g. ``shield=True``,
        ``enabled=False`` (the policy alone, the rules only measured), ``slow=(0.85, 0.7, 0.5)``."""
        book = rules if isinstance(rules, Rulebook) else self.rulebook(rules)
        if self.world is not None:                           # the names the rules use against the names the world has
            there = set(self.world.snapshot().objects) | {r.name for r in book.regions} | {"ee"}
            missing = sorted(set(book.vocab.objects or ()) - there)
            if missing:
                warnings.warn(f"the rules name {', '.join(missing)}, which the world does not have now (it has: "
                              f"{', '.join(sorted(there - {'ee'})) or 'nothing'}). Until it does, the rules about "
                              f"{'them' if len(missing) > 1 else 'it'} are neither kept nor broken: unknown",
                              NotInWorld, stacklevel=2)
        if self.adapter is not None:
            options.setdefault("adapter", self.adapter)
        chef = wrap(self.policy, book, self.rollout, self.world, **options)
        self.chefs.append(chef)
        return chef

    def close(self) -> None:
        """Close the chefs made here (each gives the policy back its own sampler). A policy runs under one chef
        at a time: to make a second in the same session, close the first (``chef.close()``)."""
        for chef in self.chefs:
            chef.close()
        self.chefs = []

    def run(self, chef: GuidedPolicy, **options: Any) -> Result:
        """One episode with ``chef``. Only a session that has an environment can: here, drive your own loop,
        ``action = chef.select_action(batch)`` at every control step (the chef reads ``world`` itself)."""
        raise NotImplementedError("this session has no environment to run an episode in: call "
                                  "chef.select_action(batch) from your own control loop")
