"""Formula syntax for the spec language.

A spec is a temporal-logic formula over named atoms, in discrete time (one step
per control tick or per chunk step). The operators are the Boolean connectives
plus ``G`` (always), ``F`` (eventually) and ``U`` (until), each with an optional
step interval ``[lo, hi]`` (``hi=None`` means unbounded).

Formulas are immutable and **hash-consed**: every formula is built by a smart
constructor that simplifies it and interns the result, so two structurally
equal formulas are the same object. This is what makes formula progression
(``lechef.language.progression``) produce a finite set of remainders that can be
used directly as the states of a monitor automaton.
"""

from __future__ import annotations

import re
import weakref
from dataclasses import dataclass
from enum import Enum
from typing import Union

__all__ = [
    "Polarity",
    "Interval",
    "Formula",
    "Const",
    "Atom",
    "Not",
    "And",
    "Or",
    "Rule",
    "Always",
    "Eventually",
    "Until",
    "TRUE",
    "FALSE",
    "atom",
    "not_",
    "and_",
    "or_",
    "implies",
    "rule",
    "always",
    "eventually",
    "until",
    "G",
    "F",
    "U",
    "atoms_of",
    "temporal",
    "ground_name",
    "RESERVED",
]


class Polarity(str, Enum):
    """How an atom behaves when the time grid is refined.

    ``THROUGHOUT``: a state that, when it holds on an interval, holds on every
    part of it ("at least 10 cm from the mug"). Sub-intervals inherit it.

    ``SOMETIME``: an occurrence somewhere inside an interval ("the cube was
    released"). Coarser intervals inherit it; finer ones need not, so sampling
    can miss it. The linter uses this to flag specs that are not safe to check
    at a coarse rate.
    """

    THROUGHOUT = "throughout"
    SOMETIME = "sometime"


@dataclass(frozen=True)
class Interval:
    """A window of steps ``[lo, hi]`` relative to the current step."""

    lo: int = 0
    hi: int | None = None

    def __post_init__(self) -> None:
        if self.lo < 0:
            raise ValueError(f"interval lower bound must be >= 0, got {self.lo}")
        if self.hi is not None and self.hi < self.lo:
            raise ValueError(f"interval [{self.lo},{self.hi}] is empty")

    @property
    def is_default(self) -> bool:
        return self.lo == 0 and self.hi is None

    def shifted(self) -> Interval:
        """The same window seen from one step later."""
        hi = None if self.hi is None else self.hi - 1
        return Interval(max(self.lo - 1, 0), hi)

    def __str__(self) -> str:
        if self.is_default:
            return ""
        return f"[{self.lo},{'inf' if self.hi is None else self.hi}]"


IntervalLike = Union[Interval, tuple, None]


def _interval(iv: IntervalLike) -> Interval:
    if iv is None:
        return Interval()
    if isinstance(iv, Interval):
        return iv
    lo, hi = iv
    return Interval(lo, hi)


# Printing precedence, lowest to highest. The parser uses the same table.
PREC_OR, PREC_AND, PREC_UNTIL, PREC_UNARY, PREC_ATOM = 1, 2, 3, 4, 5
PREC_RULE = 0                                    # binds loosest: a rule is parenthesised inside anything else

RESERVED = frozenset(
    {"G", "F", "U", "true", "false", "not", "and", "or", "implies",
     "always", "eventually", "until", "inf", "forall", "exists", "in", "while"}
)
# A plain name, or a predicate applied to arguments: clear_of(mug,0.1)
_IDENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(\([A-Za-z0-9_.,=+\-]+\))?\Z")


def ground_name(predicate: str, args: tuple = (), kwargs: dict | None = None) -> str:
    """The canonical name of a predicate applied to arguments.

    ``ground_name("clear_of", ("mug", 0.10))`` is ``"clear_of(mug,0.1)"``.
    Arguments are object names or numbers; keyword arguments follow the
    positional ones, sorted by key.
    """
    def show(v) -> str:
        if isinstance(v, str):
            return v
        text = repr(float(v))
        return text[:-2] if text.endswith(".0") else text

    parts = [show(a) for a in args]
    parts += [f"{k}={show(v)}" for k, v in sorted((kwargs or {}).items())]
    return f"{predicate}({','.join(parts)})" if parts else predicate


class Formula:
    """Base class. Build formulas with the smart constructors, not directly."""

    __slots__ = ()
    text: str
    prec: int

    def __and__(self, other: Formula) -> Formula:
        return and_(self, other)

    def __or__(self, other: Formula) -> Formula:
        return or_(self, other)

    def __invert__(self) -> Formula:
        return not_(self)

    def __rshift__(self, other: Formula) -> Formula:
        return implies(self, other)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.text}>"

    def __reduce__(self):  # interning is per process; rebuild on unpickle
        from .parser import _from_declarations

        decls = {a.name: (a.polarity.value if a.polarity else None, a.differentiable)
                 for a in atoms_of(self)}
        return (_from_declarations, (self.text, decls))


_TABLE: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _make(cls, args: tuple, text: str, prec: int) -> Formula:
    key = (cls, *args)
    node = _TABLE.get(key)
    if node is None:
        node = cls(*args, text, prec)
        _TABLE[key] = node
    return node


_NODE = dict(frozen=True, eq=False, slots=True, weakref_slot=True)


@dataclass(**_NODE)
class Const(Formula):
    value: bool
    text: str
    prec: int


@dataclass(**_NODE)
class Atom(Formula):
    name: str
    polarity: Polarity | None
    differentiable: bool
    text: str
    prec: int


@dataclass(**_NODE)
class Not(Formula):
    child: Formula
    text: str
    prec: int


@dataclass(**_NODE)
class And(Formula):
    children: tuple
    text: str
    prec: int


@dataclass(**_NODE)
class Or(Formula):
    children: tuple
    text: str
    prec: int


@dataclass(**_NODE)
class Always(Formula):
    child: Formula
    interval: Interval
    text: str
    prec: int


@dataclass(**_NODE)
class Eventually(Formula):
    child: Formula
    interval: Interval
    text: str
    prec: int


@dataclass(**_NODE)
class Until(Formula):
    left: Formula
    right: Formula
    interval: Interval
    text: str
    prec: int


@dataclass(**_NODE)
class Rule(Formula):
    """``condition => body``: a rule, not a proposition. Given the condition, the body is to be brought about.

    Its truth is the material conditional's (:meth:`material`): the monitor, the shield and every exact value read it
    so. What differs is what a controller may do to comply: the condition is read (foreseen along a planned motion),
    never steered, so the rule cannot be met by making its condition false. It is not rewritten into a disjunction,
    it does not contrapose, and it cannot be negated (:func:`not_` refuses)."""
    condition: Formula
    body: Formula
    text: str
    prec: int

    def material(self) -> Formula:
        """The material conditional with the same truth conditions: ``!condition | body``."""
        return or_(not_(self.condition), self.body)


TRUE: Formula = _make(Const, (True,), "true", PREC_ATOM)
FALSE: Formula = _make(Const, (False,), "false", PREC_ATOM)
# Keep the constants alive: the intern table holds only weak references.
_KEEP = (TRUE, FALSE)


def _wrap(f: Formula, needs_parens: bool) -> str:
    return f"({f.text})" if needs_parens else f.text


def atom(name: str, polarity: Polarity | str | None = None, differentiable: bool = False) -> Formula:
    """An atomic proposition. ``polarity`` is ``None`` when undeclared."""
    m = _IDENT.match(name)
    if not m or m.group(1) in RESERVED:
        raise ValueError(f"invalid atom name {name!r}")
    pol = Polarity(polarity) if polarity is not None else None
    return _make(Atom, (name, pol, bool(differentiable)), name, PREC_ATOM)


def not_(f: Formula) -> Formula:
    if f is TRUE:
        return FALSE
    if f is FALSE:
        return TRUE
    if isinstance(f, Not):
        return f.child
    if isinstance(f, Rule):
        raise ValueError(f"a rule is not a proposition and cannot be negated: {f.text}; "
                         "for the material conditional write '->'")
    return _make(Not, (f,), "!" + _wrap(f, f.prec < PREC_UNARY), PREC_UNARY)


def _junction(kind, unit: Formula, zero: Formula, fs) -> Formula:
    flat: list[Formula] = []
    for f in fs:
        flat.extend(f.children if isinstance(f, kind) else (f,))
    seen: dict[int, Formula] = {}
    for f in flat:
        if f is zero:
            return zero
        if f is not unit:
            seen[id(f)] = f
    members = set(seen)
    for f in seen.values():  # p and !p together
        if isinstance(f, Not) and id(f.child) in members:
            return zero
    if not seen:
        return unit
    if len(seen) == 1:
        return next(iter(seen.values()))
    children = tuple(sorted(seen.values(), key=_order))
    if kind is And:
        text = " & ".join(_wrap(c, c.prec <= PREC_AND) for c in children)
        return _make(And, (children,), text, PREC_AND)
    text = " | ".join(_wrap(c, c.prec <= PREC_OR) for c in children)
    return _make(Or, (children,), text, PREC_OR)


def _order(f: Formula) -> tuple:
    # Canonical child order: by text, then by atom metadata so that atoms
    # sharing a name but not a declaration still sort deterministically.
    if isinstance(f, Atom):
        return (f.text, str(f.polarity), f.differentiable)
    return (f.text, "", False)


def and_(*fs: Formula) -> Formula:
    return _junction(And, TRUE, FALSE, fs)


def or_(*fs: Formula) -> Formula:
    return _junction(Or, FALSE, TRUE, fs)


def implies(a: Formula, b: Formula) -> Formula:
    """The material conditional, ``!a | b``: either side will do."""
    return or_(not_(a), b)


def rule(condition: Formula, body: Formula) -> Formula:
    """``condition => body`` (:class:`Rule`): given the condition, the body. Only what holds whatever the condition
    is simplified: a rule with a true condition is its body; with a false condition, or a true body, it is true."""
    if condition is TRUE:
        return body
    if condition is FALSE or body is TRUE:
        return TRUE
    text = _wrap(condition, condition.prec <= PREC_OR) + " => " + _wrap(body, body.prec < PREC_OR)
    return _make(Rule, (condition, body), text, PREC_RULE)


def _temporal_text(op: str, iv: Interval, child: Formula) -> str:
    return f"{op}{iv} " + _wrap(child, child.prec < PREC_UNARY)


def always(f: Formula, interval: IntervalLike = None) -> Formula:
    iv = _interval(interval)
    # Only simplifications that also hold on an empty suffix (past the end of
    # a finite trace, where every window is empty) are allowed here: the
    # remainders of progression are evaluated there by ``finalize``.
    if f is TRUE:
        return TRUE
    return _make(Always, (f, iv), _temporal_text("G", iv, f), PREC_UNARY)


def eventually(f: Formula, interval: IntervalLike = None) -> Formula:
    iv = _interval(interval)
    if f is FALSE:
        return FALSE
    return _make(Eventually, (f, iv), _temporal_text("F", iv, f), PREC_UNARY)


def until(left: Formula, right: Formula, interval: IntervalLike = None) -> Formula:
    """Strong until: ``right`` holds at some step in the window, and ``left``
    holds at every step before it."""
    iv = _interval(interval)
    if right is FALSE:
        return FALSE
    if left is TRUE:
        return eventually(right, iv)
    text = (
        _wrap(left, left.prec <= PREC_UNTIL)
        + f" U{iv} "
        + _wrap(right, right.prec < PREC_UNTIL)
    )
    return _make(Until, (left, right, iv), text, PREC_UNTIL)


def G(f: Formula, lo: int = 0, hi: int | None = None) -> Formula:
    return always(f, Interval(lo, hi))


def F(f: Formula, lo: int = 0, hi: int | None = None) -> Formula:
    return eventually(f, Interval(lo, hi))


def U(left: Formula, right: Formula, lo: int = 0, hi: int | None = None) -> Formula:
    return until(left, right, Interval(lo, hi))


def atoms_of(f: Formula) -> list[Atom]:
    """The distinct atoms of ``f``, in canonical (sorted) order."""
    out: dict[int, Atom] = {}
    stack = [f]
    seen: set[int] = set()
    while stack:
        g = stack.pop()
        if id(g) in seen:
            continue
        seen.add(id(g))
        if isinstance(g, Atom):
            out.setdefault(id(g), g)
        elif isinstance(g, (Not, Always, Eventually)):
            stack.append(g.child)
        elif isinstance(g, (And, Or)):
            stack.extend(reversed(g.children))
        elif isinstance(g, Until):
            stack.extend((g.right, g.left))
        elif isinstance(g, Rule):
            stack.extend((g.body, g.condition))
    return sorted(out.values(), key=_order)


def temporal(f: Formula) -> bool:
    """Whether ``f`` has a temporal operator (``G``, ``F``, ``U``) anywhere: false for a state formula."""
    if isinstance(f, (Always, Eventually, Until)):
        return True
    if isinstance(f, Rule):
        return temporal(f.condition) or temporal(f.body)
    if isinstance(f, Not):
        return temporal(f.child)
    if isinstance(f, (And, Or)):
        return any(temporal(c) for c in f.children)
    return False
