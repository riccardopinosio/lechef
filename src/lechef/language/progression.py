"""Formula progression: rewrite a spec into what remains to be satisfied.

``progress(f, obs)`` takes the spec that must hold from the current step on,
and the observation at the current step, and returns the spec that must hold
from the next step on. For "keep the gripper closed until above the bin"::

    above the bin             -> true    (the obligation is discharged)
    not above, gripper closed -> unchanged
    not above, gripper open   -> false   (violated)

Because formulas are hash-consed and simplified, the distinct remainders are
finitely many and each one is a state of a monitor automaton.
:func:`explore` builds that automaton explicitly; :class:`Monitor` runs it
online. The remainder also tells the layers below which constraints are active
right now.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Mapping, Sequence

from .semantics import Verdict
from .formula import (
    FALSE,
    TRUE,
    Always,
    And,
    Atom,
    Const,
    Eventually,
    Formula,
    Not,
    Or,
    Rule,
    Until,
    always,
    and_,
    atoms_of,
    eventually,
    not_,
    or_,
    until,
)

__all__ = [
    "progress",
    "normalize",
    "progress_all",
    "finalize",
    "verdict",
    "Monitor",
    "Automaton",
    "explore",
]


def progress(f: Formula, obs: Mapping[str, bool]) -> Formula:
    """The remainder of ``f`` after observing ``obs`` at the current step.

    Every atom of ``f`` must have a Boolean value in ``obs``. Unknown values
    are a policy decision (wait, assume the worst, ...) that belongs to the
    caller; :func:`lechef.language.semantics.evaluate3` handles them for offline
    evaluation.
    """
    memo: dict[int, tuple[Formula, Formula]] = {}       # by identity; the formula is kept, so its id is not reused

    def go(g: Formula) -> Formula:
        found = memo.get(id(g))
        if found is not None:
            return found[1]
        r = _step(g, obs, go)
        memo[id(g)] = (g, r)
        return r

    return normalize(go(f))


# --- Boolean normal form for remainders -------------------------------------
#
# Hash-consing alone does not make the set of remainders finite: Boolean
# structure can keep nesting (e.g. negations over disjunctions) without the
# formulas becoming equal syntactically. Remainders are therefore rewritten
# into conjunctive normal form over their temporal subformulas, with
# tautologies removed and absorption applied. Every temporal subformula of a
# remainder is a subformula of the original spec with a narrower window, so
# there are finitely many such leaves and hence finitely many normal forms.
# CNF (rather than DNF) because a monitor state then reads as a set of pending
# obligations, each one a clause.

MAX_CLAUSES = 20_000
"""Size guard: distributing ``|`` over ``&`` can grow exponentially."""

_Lit = tuple  # (leaf formula, positive: bool)
_Clause = frozenset
_TRUE_CNF: frozenset = frozenset()
_FALSE_CNF: frozenset = frozenset({frozenset()})


def normalize(f: Formula) -> Formula:
    """An equivalent formula in canonical-ish CNF over temporal subformulas."""
    return _rebuild(_cnf(f, False))


def _cnf(f: Formula, neg: bool) -> frozenset:
    if isinstance(f, Const):
        return _FALSE_CNF if f.value == neg else _TRUE_CNF
    if isinstance(f, Not):
        return _cnf(f.child, not neg)
    if isinstance(f, (And, Or)):
        parts = [_cnf(c, neg) for c in f.children]
        conjunctive = isinstance(f, And) != neg
        return _conj(parts) if conjunctive else _disj(parts)
    return frozenset({frozenset({(f, not neg)})})  # atom or temporal leaf


def _conj(parts: list) -> frozenset:
    out: set = set()
    for p in parts:
        out |= p
    return _simplify(out)


def _disj(parts: list) -> frozenset:
    acc: set = {frozenset()}
    for p in parts:
        if not p:  # a true disjunct
            return _TRUE_CNF
        if len(acc) * len(p) > MAX_CLAUSES:
            raise RuntimeError(
                f"the spec needs more than {MAX_CLAUSES} clauses in normal form; "
                "split the disjunction of conjunctions into separate rules"
            )
        acc = {a | b for a in acc for b in p}
        acc = set(_simplify(acc))
    return _simplify(acc)


def _simplify(clauses) -> frozenset:
    kept = []
    for c in clauses:
        if any((leaf, not pos) in c for leaf, pos in c):
            continue  # tautology
        kept.append(c)
    if frozenset() in kept:
        return _FALSE_CNF
    kept.sort(key=len)
    minimal: list = []
    for c in kept:
        if not any(m <= c for m in minimal):
            minimal.append(c)
    return frozenset(minimal)


def _rebuild(cnf: frozenset) -> Formula:
    return and_(*(or_(*(leaf if pos else not_(leaf) for leaf, pos in clause)) for clause in cnf))


def _step(g: Formula, obs: Mapping[str, bool], go) -> Formula:
    if isinstance(g, Const):
        return g
    if isinstance(g, Atom):
        try:
            value = obs[g.name]
        except KeyError:
            raise KeyError(f"observation has no value for atom {g.name!r}") from None
        if value is None:
            raise ValueError(f"atom {g.name!r} is unknown; progression needs a Boolean value")
        return TRUE if value else FALSE
    if isinstance(g, Rule):                 # at this step it is true or false as the material conditional is
        # Stated on the rule's own parts, not as go(g.material()): that formula is made for the call and freed
        # after it, the next rule's can take its id, and the memo (keyed by id) would then give the second
        # rule the first one's remainder (tests/test_rule.py).
        return or_(not_(go(g.condition)), go(g.body))
    if isinstance(g, Not):
        return not_(go(g.child))
    if isinstance(g, And):
        return and_(*(go(c) for c in g.children))
    if isinstance(g, Or):
        return or_(*(go(c) for c in g.children))
    iv = g.interval
    # A window [0, 0] has no "rest": the remainder after this step is empty.
    has_rest = not (iv.lo == 0 and iv.hi == 0)
    rest = iv.shifted() if has_rest else None
    if isinstance(g, Always):
        if iv.lo > 0:
            return always(g.child, rest)
        return and_(go(g.child), always(g.child, rest) if has_rest else TRUE)
    if isinstance(g, Eventually):
        if iv.lo > 0:
            return eventually(g.child, rest)
        return or_(go(g.child), eventually(g.child, rest) if has_rest else FALSE)
    if isinstance(g, Until):
        if iv.lo > 0:
            return and_(go(g.left), until(g.left, g.right, rest))
        later = and_(go(g.left), until(g.left, g.right, rest)) if has_rest else FALSE
        return or_(go(g.right), later)
    raise TypeError(f"not a formula: {g!r}")


def progress_all(f: Formula, trace: Sequence[Mapping[str, bool]]) -> Formula:
    for obs in trace:
        f = progress(f, obs)
    return f


def finalize(f: Formula) -> bool:
    """Truth of a remainder when the trace ends here (no more steps).

    ``G`` holds vacuously, ``F`` and ``U`` fail, atoms are false.
    """
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Atom):
        return False
    if isinstance(f, Rule):
        return finalize(f.material())
    if isinstance(f, Not):
        return not finalize(f.child)
    if isinstance(f, And):
        return all(finalize(c) for c in f.children)
    if isinstance(f, Or):
        return any(finalize(c) for c in f.children)
    if isinstance(f, Always):
        return True
    if isinstance(f, (Eventually, Until)):
        return False
    raise TypeError(f"not a formula: {f!r}")


def verdict(remainder: Formula) -> Verdict:
    """What a monitor can say now, before the trace ends.

    ``TRUE``/``FALSE`` once the remainder has simplified to a constant (the
    outcome no longer depends on the future), otherwise ``UNKNOWN``. Sound but
    not complete: simplification is syntactic, so a remainder that is
    semantically a tautology may still read as ``UNKNOWN``.
    """
    if remainder is TRUE:
        return Verdict.TRUE
    if remainder is FALSE:
        return Verdict.FALSE
    return Verdict.UNKNOWN


@dataclass
class Monitor:
    """Online monitor: feed one observation per step.

    An observation may leave atoms unknown (``None``): the object is occluded,
    or its margin is too close to call between two samples. The monitor then
    follows every value the unknown atoms could have had, and keeps the set of
    remainders that are still possible (``states``). Its verdict is definite
    only when all of them agree, so a definite verdict is never a guess.
    """

    spec: Formula
    max_branches: int = 4096
    states: frozenset = field(init=False)
    steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.states = frozenset({self.spec})

    def step(self, obs: Mapping[str, "bool | None"]) -> Verdict:
        nxt: set[Formula] = set()
        for state in self.states:
            names = list(dict.fromkeys(a.name for a in atoms_of(state)))
            try:
                known = {n: obs[n] for n in names}
            except KeyError as e:
                raise KeyError(f"observation has no value for atom {e.args[0]!r}") from None
            unknown = [n for n in names if known[n] is None]
            if len(self.states) * 2 ** len(unknown) > self.max_branches:
                raise RuntimeError(
                    f"too many unknown atoms to follow at once ({len(unknown)}); "
                    "raise max_branches or reduce the unknowns"
                )
            for fill in product((False, True), repeat=len(unknown)):
                known.update(zip(unknown, fill))
                nxt.add(progress(state, known))
        self.states = frozenset(nxt)
        self.steps += 1
        return self.verdict

    @property
    def certain(self) -> bool:
        """True when no unknown observation has left the remainder in doubt."""
        return len(self.states) == 1

    @property
    def state(self) -> Formula:
        """What is still owed.

        The remainder itself when ``certain``. Otherwise the conjunction of
        the possible remainders that can still be satisfied: a continuation
        that satisfies it satisfies the true one, unless an unknown
        observation was in fact a violation (see ``may_be_violated``).
        """
        live = [s for s in self.states if s is not FALSE]
        return normalize(and_(*live)) if live else FALSE

    @property
    def may_be_violated(self) -> bool:
        """True when one of the unknown observations could have been a violation."""
        return FALSE in self.states

    @property
    def verdict(self) -> Verdict:
        verdicts = {verdict(s) for s in self.states}
        return verdicts.pop() if len(verdicts) == 1 else Verdict.UNKNOWN

    def finish(self) -> Verdict:
        """The verdict if the trace ended now."""
        outcomes = {finalize(s) for s in self.states}
        return Verdict.of(outcomes.pop()) if len(outcomes) == 1 else Verdict.UNKNOWN


@dataclass
class Automaton:
    """The monitor automaton of a spec: states are remainders.

    ``transitions[(i, valuation)]`` is the index of the successor state, where
    ``valuation`` is a tuple of Booleans in the order of ``atoms``.
    ``accepting[i]`` says whether the trace may end in state ``i``.
    """

    atoms: tuple[str, ...]
    states: list[Formula]
    transitions: dict[tuple[int, tuple[bool, ...]], int]
    accepting: list[bool]

    def run(self, trace: Iterable[Mapping[str, bool]]) -> int:
        i = 0
        for obs in trace:
            i = self.transitions[(i, tuple(obs[a] for a in self.atoms))]
        return i

    def accepts(self, trace: Iterable[Mapping[str, bool]]) -> bool:
        return self.accepting[self.run(trace)]


def explore(spec: Formula, max_states: int = 10_000) -> Automaton:
    """Build the monitor automaton by progressing over every valuation.

    The cost is exponential in the number of atoms (2^k valuations per state),
    so this is for inspection, testing and small task specs.
    """
    names = tuple(a.name for a in atoms_of(spec))
    if len(set(names)) != len(names):
        raise ValueError("spec uses the same atom name with different declarations")
    valuations = list(product((False, True), repeat=len(names)))
    states = [spec]
    index = {id(spec): 0}
    transitions: dict[tuple[int, tuple[bool, ...]], int] = {}
    i = 0
    while i < len(states):
        for val in valuations:
            nxt = progress(states[i], dict(zip(names, val)))
            j = index.get(id(nxt))
            if j is None:
                if len(states) >= max_states:
                    raise RuntimeError(f"more than {max_states} states")
                j = len(states)
                index[id(nxt)] = j
                states.append(nxt)
            transitions[(i, val)] = j
        i += 1
    return Automaton(names, states, transitions, [finalize(s) for s in states])
