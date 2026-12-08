"""Boolean and three-valued semantics on finite traces.

A trace is a sequence of observations, one per step; an observation maps atom
names to ``True``, ``False`` or ``None`` (unknown, e.g. the object is occluded
or detected with low confidence).

Time windows are clipped at the end of the trace (finite-trace semantics):
``G`` over an empty window is true, ``F`` and ``U`` over an empty window are
false. At or past the end of the trace an atom is false. These conventions are
the ones formula progression uses, so for every formula ``f`` and trace ``w``::

    evaluate(f, w) == finalize(progress_all(f, w))

Unknowns are combined with Kleene's strong three-valued logic, which is sound:
if the verdict is ``TRUE`` or ``FALSE``, every way of filling in the unknowns
gives that same verdict.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Mapping, Sequence

from .formula import Always, And, Atom, Const, Eventually, Formula, Not, Or, Rule, Until

__all__ = ["Verdict", "evaluate", "evaluate3"]

Observation = Mapping[str, "bool | None"]


class Verdict(IntEnum):
    """Three-valued truth, ordered FALSE < UNKNOWN < TRUE (so min is "and")."""

    FALSE = 0
    UNKNOWN = 1
    TRUE = 2

    @classmethod
    def of(cls, value: bool | None) -> Verdict:
        if value is None:
            return cls.UNKNOWN
        return cls.TRUE if value else cls.FALSE

    def negate(self) -> Verdict:
        return Verdict(2 - self)


def evaluate3(f: Formula, trace: Sequence[Observation], t: int = 0) -> Verdict:
    """Three-valued truth of ``f`` at step ``t`` of ``trace``."""
    return _Evaluator(trace).at(f, t)


def evaluate(f: Formula, trace: Sequence[Mapping[str, bool]], t: int = 0) -> bool:
    """Boolean truth of ``f`` at step ``t``. Every atom must be observed."""
    v = evaluate3(f, trace, t)
    if v is Verdict.UNKNOWN:
        raise ValueError("trace has unknown atom values; use evaluate3")
    return v is Verdict.TRUE


class _Evaluator:
    def __init__(self, trace: Sequence[Observation]):
        self.trace = trace
        self.n = len(trace)
        self.memo: dict[tuple[int, int], Verdict] = {}
        self.kept: dict[int, Formula] = {}          # every formula in the memo, so that its id is not reused

    def window(self, t: int, lo: int, hi: int | None) -> range:
        end = self.n - 1 if hi is None else min(t + hi, self.n - 1)
        return range(t + lo, end + 1)

    def at(self, f: Formula, t: int) -> Verdict:
        key = (id(f), t)
        v = self.memo.get(key)
        if v is None:
            v = self._at(f, t)
            self.memo[key] = v
            self.kept[id(f)] = f
        return v

    def _at(self, f: Formula, t: int) -> Verdict:
        if isinstance(f, Const):
            return Verdict.of(f.value)
        if isinstance(f, Atom):
            if t >= self.n:
                return Verdict.FALSE
            try:
                return Verdict.of(self.trace[t][f.name])
            except KeyError:
                raise KeyError(f"step {t} has no value for atom {f.name!r}") from None
        if isinstance(f, Rule):                     # the material conditional, on the rule's own parts (not
            # self.at(f.material(), t): that formula is freed after the call, the next rule's can take its
            # id, and the memo would then give one rule the other's verdict)
            return max(self.at(f.condition, t).negate(), self.at(f.body, t))
        if isinstance(f, Not):
            return self.at(f.child, t).negate()
        if isinstance(f, And):
            return min(self.at(c, t) for c in f.children)
        if isinstance(f, Or):
            return max(self.at(c, t) for c in f.children)
        if isinstance(f, Always):
            iv = f.interval
            return min((self.at(f.child, s) for s in self.window(t, iv.lo, iv.hi)),
                       default=Verdict.TRUE)
        if isinstance(f, Eventually):
            iv = f.interval
            return max((self.at(f.child, s) for s in self.window(t, iv.lo, iv.hi)),
                       default=Verdict.FALSE)
        if isinstance(f, Until):
            iv = f.interval
            best = Verdict.FALSE
            for s in self.window(t, iv.lo, iv.hi):
                before = min((self.at(f.left, k) for k in range(t, s)), default=Verdict.TRUE)
                best = max(best, min(self.at(f.right, s), before))
                if best is Verdict.TRUE:
                    break
            return best
        raise TypeError(f"not a formula: {f!r}")
