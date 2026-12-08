"""Spec linter: is the spec safe to check at a coarse sampling rate?

A monitor sees the world at samples (chunk steps, perception frames). Whether
"passes at every sample" implies "holds in between" depends on where each atom
sits in the spec and on its polarity:

* An atom under ``G`` or on the left of ``U`` is in a **universal** position:
  it must hold at every instant, including between samples.

  - A ``SOMETIME`` atom there is **unsafe**: an event can happen between two
    samples and go unseen (the classic case is ``G !contact``). No margin
    fixes this; observe the event existentially, or replace it by a state.
  - A ``THROUGHOUT`` atom there is fine **if** its margin is inflated by the
    motion possible between samples, ``v_max * dt`` (see
    :func:`lechef.world.predicates.default_margin`). Reported as a note.

* Under ``F`` or on the right of ``U`` the position is **existential**: a
  witness seen at a sample is a real witness, whatever the polarity.

* Outside any temporal operator an atom refers to the current step only.

* Negation swaps the two: ``!F p`` is ``G !p``, so ``p`` is universal there,
  and in ``!(a U b)`` it is ``b`` that must stay false at every instant.

Atoms without a declared polarity are reported so that nothing is assumed.

**Which levels a rule reaches** (:func:`reach`, :func:`reach_report`). A rule
can act at three levels: **guidance** steers the policy while it samples a
chunk, the **shield** checks the action about to go out (and redraws, shortens
or holds), and the **monitor** judges the rule from samples as the task runs. Which of them a rule reaches depends on its
atoms and its shape, and nothing fails loudly when it reaches none: a rule built
only from facts about the world (``holding``, ``on``) has no margin for guidance
to push on, so it silently steers nothing. The report says so when the rules are
registered, and :class:`~lechef.enforcement.guided.GuidedPolicy` warns
(:class:`UnguidedClause`) about every clause that steers nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .guidance import _LIVE, Goal, _shape, route
from ..world.predicates import Vocabulary
from ..language.formula import Always, And, Atom, Const, Eventually, Formula, Not, Or, Polarity, Rule, Until, atoms_of

__all__ = ["LintIssue", "Reach", "UnguidedClause", "lint", "reach", "reach_report", "refinement_safe", "unguided"]

Position = Literal["instant", "universal", "existential"]


@dataclass(frozen=True)
class LintIssue:
    level: Literal["error", "warning", "note"]
    atom: str
    position: Position
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.atom}: {self.message}"


def lint(spec: Formula) -> list[LintIssue]:
    found: dict[tuple, LintIssue] = {}

    def visit(f: Formula, pos: Position, neg: bool) -> None:
        # ``neg`` is True under an odd number of negations, where the temporal
        # operators swap roles: !F p means G !p, and !(a U b) needs !b at every
        # instant up to a witness of !a.
        if isinstance(f, Const):
            return
        if isinstance(f, Atom):
            issue = _check(f, pos)
            if issue is not None:
                found.setdefault((issue.level, issue.atom, issue.position), issue)
        elif isinstance(f, Rule):
            visit(f.material(), pos, neg)
        elif isinstance(f, Not):
            visit(f.child, pos, not neg)
        elif isinstance(f, (And, Or)):
            for c in f.children:
                visit(c, pos, neg)
        elif isinstance(f, Always):
            visit(f.child, "existential" if neg else "universal", neg)
        elif isinstance(f, Eventually):
            visit(f.child, "universal" if neg else "existential", neg)
        elif isinstance(f, Until):
            visit(f.left, "existential" if neg else "universal", neg)
            visit(f.right, "universal" if neg else "existential", neg)
        else:
            raise TypeError(f"not a formula: {f!r}")

    visit(spec, "instant", False)
    order = {"error": 0, "warning": 1, "note": 2}
    return sorted(found.values(), key=lambda i: (order[i.level], i.atom))


def _check(a: Atom, pos: Position) -> LintIssue | None:
    if a.polarity is None:
        return LintIssue("warning", a.name, pos, "polarity not declared; cannot judge sampling safety")
    if pos != "universal":
        return None
    if a.polarity is Polarity.SOMETIME:
        return LintIssue(
            "error", a.name, pos,
            "an event in a position that must hold at every instant can occur between "
            "samples and be missed; observe it existentially (under F, or right of U) "
            "or replace it by a state",
        )
    return LintIssue(
        "note", a.name, pos,
        "holds between samples only with a v_max * dt margin: give the Vocabulary "
        "v_max and dt, and check robustness with band=vocab.bands(spec)",
    )


def refinement_safe(spec: Formula) -> bool:
    """True when no check of ``spec`` can be fooled by sampling (no errors)."""
    return not any(i.level == "error" for i in lint(spec))


# --- which levels a rule reaches ----------------------------------------------

class UnguidedClause(UserWarning):
    """A clause of a guided policy's rules that neither guidance nor the shield can act on."""


@dataclass(frozen=True)
class Reach:
    """Where one clause of a spec acts. See :func:`reach`.

    ``via``: its *arm* atoms, the predicates with a trajectory form; guidance and
    the shield act through their margins. ``switches``: its states and events,
    which turn the clause on and off but carry no gradient. ``guidance``: the
    clause goes to guidance on a chunk now; ``later``: not now, but once its time
    window reaches the chunk; ``why_not`` says why when it does not go now.
    ``goals``: what it hands to the task level. ``monitor``: caveats on judging
    it from samples (empty when there are none), summed up by ``monitor_mark``.
    ``checked``: a shield checks it after sampling (:mod:`lechef.enforcement.shield`).
    """

    clause: Formula
    via: tuple[str, ...]
    switches: tuple[str, ...]
    guidance: bool
    later: bool
    why_not: str
    goals: tuple[Goal, ...]
    monitor: tuple[str, ...]
    monitor_mark: str
    checked: bool = False

    @property
    def steers(self) -> bool:
        """Guidance and the repair act on it, now or once its window comes."""
        return self.guidance or self.later

    @property
    def repair(self) -> bool:
        """Repairing a finished chunk (:meth:`~lechef.enforcement.guidance.ChunkLoss.repair`)
        uses the same routing and loss as guidance, so it reaches the same
        clauses: it is what a policy without a denoiser gets."""
        return self.steers

    @property
    def shield(self) -> bool:
        """A shield checks it after sampling, with a fallback when the check
        fails: only when the policy runs one (``shield=True``) and the repair reaches it."""
        return self.checked and self.steers

    def levels(self) -> str:
        if self.guidance:
            g = "guidance ✓ via " + ", ".join(self.via)
            if self.switches:
                g += ", switched by " + ", ".join(self.switches)
        elif self.later:
            g = "guidance ✓ later: " + self.why_not
        else:
            g = "guidance ✗ " + self.why_not
        m = "monitor " + self.monitor_mark + (": " + "; ".join(self.monitor) if self.monitor else "")
        r = "shield ✓" if self.shield else ("repair ✓" if self.repair else "repair ✗")
        return " · ".join([g, r, m])

    def __str__(self) -> str:
        return f"{self.clause}\n  {self.levels()}"


def reach(spec: Formula, vocab: Vocabulary, horizon: int = 15, *, checked: bool = False) -> list[Reach]:
    """Which levels each clause of ``spec`` reaches, for chunks of ``horizon``
    guided steps (the clauses of :func:`~lechef.enforcement.guidance.route`);
    ``checked``: a shield checks ``spec`` after sampling.

    * **Guidance** needs an *arm* atom, a predicate with a trajectory form
      (:attr:`~lechef.world.predicates.Predicate.kind`), in a clause whose value
      depends on the chunk. States and events only switch a clause on and off:
      a clause made of them alone has **no margin** to push on, and a clause
      **switched by an event** is never enforced, because a predicted chunk
      contains no events (switch it with a state: a fluent, or a ``pending_*``
      atom of the task layer). A **goal** (``F``, the right of ``U``) goes to
      the task level; with a deadline, guidance takes it up once the deadline
      falls inside the chunk.
    * **The repair** of a finished chunk reaches what guidance reaches
      (:attr:`Reach.repair`); **the shield**, a check after sampling with a
      fallback, reaches the same when it runs (:attr:`Reach.shield`).
    * **The monitor** judges every clause from samples, with the caveats of
      :func:`lint`: an event where the rule must hold at every instant can be
      missed; a distance between samples is covered only with ``v_max`` and
      ``dt`` in the vocabulary; an atom that never has a value cannot be judged.
    """
    out = []
    for c in route(spec, vocab, horizon).clauses:
        f = c.formula
        kinds = {a.name: vocab[a.name].kind for a in atoms_of(f)}
        via = tuple(n for n, k in kinds.items() if k == "arm")
        switches = tuple(n for n, k in kinds.items() if k != "arm")
        events = tuple(n for n in switches if kinds[n] == "event")
        why, later = "", False
        if not c.guidance:
            if not via:
                why = (f"no margin: {', '.join(switches)} {'is' if len(switches) == 1 else 'are'} about the "
                       "world, not the arm, so no chunk can change the clause; monitored only")
            elif events and _shape(f, 1, 0, 0, horizon, {**kinds, **dict.fromkeys(events, "state")}) == _LIVE:
                why = (f"switched by an event: {', '.join(events)} never occurs in a predicted chunk, so the "
                       "clause asks nothing of it; switch it with a state (a fluent, or a pending_* atom)")
            elif _windowed(f):
                later = True
                why = (f"its time bound lies beyond the chunk ({horizon} steps); guidance takes it up once the "
                       "bound falls inside it")
            elif c.goals:
                why = (f"a goal with no deadline ({'; '.join(map(str, c.goals))}): it is for the task level, "
                       "which the guided policy does not run; monitored only")
            else:
                why = f"constant over a chunk of {horizon} steps; monitored only"
        monitor, mark = _monitor(f, vocab)
        out.append(Reach(f, via, switches, c.guidance, later, why, c.goals, monitor, mark, checked))
    return out


def reach_report(spec: Formula, vocab: Vocabulary, horizon: int = 15, *, checked: bool = False) -> str:
    """:func:`reach` as text, one entry per form of clause: the instances of a
    ``forall`` that differ only in their objects share an entry."""
    groups: dict[tuple[str, str], list[Reach]] = {}
    for r in reach(spec, vocab, horizon, checked=checked):
        groups.setdefault((_generic(str(r.clause), r), _generic(r.levels(), r)), []).append(r)
    lines = []
    for (_, levels), rs in groups.items():
        if len(rs) == 1:
            lines += [str(rs[0].clause), "  " + rs[0].levels()]
        else:
            lines += [f"{rs[0].clause}   (and {len(rs) - 1} more of this form)", "  " + levels]
    return "\n".join(lines)


def unguided(spec: Formula, vocab: Vocabulary, horizon: int = 15) -> list[str]:
    """One message per form of clause that guidance and the shield cannot act on."""
    groups: dict[str, list[Reach]] = {}
    for r in reach(spec, vocab, horizon):
        if not r.steers:
            groups.setdefault(_generic(r.why_not, r), []).append(r)
    return [f"{rs[0].clause}{f' (and {len(rs) - 1} more of this form)' if len(rs) > 1 else ''} steers nothing: "
            f"{rs[0].why_not}" for rs in groups.values()]


def _windowed(f: Formula) -> bool:
    """Does any temporal operator in ``f`` have a bounded window or a delayed start?"""
    if isinstance(f, (Always, Eventually, Until)):
        if f.interval.hi is not None or f.interval.lo > 0:
            return True
        children = (f.left, f.right) if isinstance(f, Until) else (f.child,)
    elif isinstance(f, Not):
        children = (f.child,)
    elif isinstance(f, (And, Or)):
        children = f.children
    elif isinstance(f, Rule):
        children = (f.condition, f.body)
    else:
        return False
    return any(_windowed(c) for c in children)


def _monitor(f: Formula, vocab: Vocabulary) -> tuple[tuple[str, ...], str]:
    issues = lint(f)
    blind = [a.name for a in atoms_of(f) if not vocab[a.name].observable]
    unsafe = [i.atom for i in issues if i.level == "error"]
    undeclared = [i.atom for i in issues if i.level == "warning"]
    between = [i.atom for i in issues
               if i.level == "note" and vocab[i.atom].moves_with_arm and vocab.band_of(i.atom) == 0]
    notes, mark = [], "✓"
    if between:
        notes.append(f"{', '.join(between)} {'needs' if len(between) == 1 else 'need'} v_max and dt in the "
                     "vocabulary to hold between samples")
        mark = "✓ at samples"
    if undeclared:
        notes.append(f"{', '.join(undeclared)}: polarity not declared")
        mark = "?"
    if unsafe:
        notes.append(f"{', '.join(unsafe)}: an event where the rule must hold at every instant; it can "
                     "happen between samples unseen")
        mark = "⚠"
    if blind:
        notes.append(f"{', '.join(blind)} never {'has' if len(blind) == 1 else 'have'} a value at a sample")
        mark = "✗"
    return tuple(reversed(notes)), mark


def _generic(text: str, r: Reach) -> str:
    """``text`` with each atom of ``r`` named by its template: ``over(bowl,plate)`` -> ``over``."""
    for name in sorted((*r.via, *r.switches), key=len, reverse=True):
        text = text.replace(name, name.split("(", 1)[0])
    return text
