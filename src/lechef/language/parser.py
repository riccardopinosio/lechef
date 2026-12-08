"""Text syntax for specs.

Grammar, from lowest to highest precedence::

    spec     := implies
    implies  := or ( ("->" | "implies") implies )?        right-associative
    or       := and ( ("|" | "or") and )*
    and      := until ( ("&" | "and") until )*
    until    := unary ( ("U" | "until") interval? until )?  right-associative
    unary    := ("!" | "not") unary
              | ("G" | "always" | "F" | "eventually") interval? unary
              | ("forall" | "exists") NAME "in" NAME ":" spec
              | "while" spec ":" spec
              | "(" spec ")" | "true" | "false" | atom
    atom     := NAME ( "(" arg ("," arg)* ")" )?
    arg      := value | NAME "=" value
    value    := NAME           an object, or a quantified variable
              | NUMBER         optionally with a unit: m, cm, mm, s, ms
    interval := "[" bound "," (bound | "inf") "]"
    bound    := INT            a number of steps
              | NUMBER "s"     seconds, e.g. 2s or 0.5s
              | NUMBER "ms"    milliseconds

A bound in seconds is converted to steps with ``dt``, the sampling period of
whatever will check the spec, so the same text can be compiled once for the
monitor's rate and once for the chunk's. Rounding is on the safe side: a ``G``
window is widened to cover the whole stated time, an ``F`` or ``U`` window is
narrowed so a witness is inside it. (Under a negation the safe direction is
the opposite one; use step bounds there.)

**Predicates with arguments.** ``clear_of(mug, 10cm)`` applies a predicate to
objects and numbers (lengths are converted to metres, times to seconds). The
application is *grounded* when the spec is parsed: it becomes one ordinary
atom, named canonically (``clear_of(mug,0.1)``), so the rest of the library
only ever sees propositional formulas.

**Quantifiers.** ``forall x in fragile: G clear_of(x, 10cm)`` ranges over the
objects of the scene tagged ``fragile`` (``objects`` is the set of all of
them). A scene has finitely many objects, so ``forall`` expands to a
conjunction and ``exists`` to a disjunction, one copy of the body per object.
Over an empty set ``forall`` is ``true`` and ``exists`` is ``false``. The body
extends as far to the right as possible; use parentheses to end it sooner.

**Stage rules.** ``while holding(bowl) & pending_place(bowl, plate):
funnel(bowl, plate)`` says that the body holds at every step at which the
condition holds; it is ``G (condition => body)``, a rule: the condition is
read, never steered (:class:`lechef.language.formula.Rule`). The condition names a stage
of the task, typically in the task layer's atoms (:meth:`lechef.task.layer.Domain.templates`).
Both sides must be state formulas, without ``G``, ``F`` or ``U``: a body with
its own timing ("within 2 s of entering the stage") needs the clock to restart
at each entry, which is not built. The body extends as far to the right as
possible, as a quantifier's does.

``#`` starts a comment that runs to the end of the line. Whitespace and
newlines are free, so a spec can be written as one conjunct per line.

Atoms get their polarity and differentiability from the ``atoms`` mapping
passed to :func:`parse` (any object with ``polarity`` and ``differentiable``
attributes will do, e.g. a :class:`lechef.world.predicates.Predicate`). With a
mapping, an unknown name is an error; without one, atoms are undeclared. A
:class:`lechef.world.predicates.Vocabulary` also supplies the predicate
templates (``ground``) and the object sets (``domain``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping

from .formula import (
    FALSE,
    RESERVED,
    TRUE,
    Formula,
    Interval,
    always,
    and_,
    atom,
    eventually,
    ground_name,
    implies,
    not_,
    or_,
    rule,
    temporal,
    until,
)

__all__ = ["parse", "ParseError"]


class ParseError(ValueError):
    def __init__(self, message: str, text: str, pos: int):
        line = text.count("\n", 0, pos) + 1
        col = pos - (text.rfind("\n", 0, pos) + 1) + 1
        super().__init__(f"{message} (line {line}, column {col})")
        self.pos = pos


_TOKEN = re.compile(
    r"""
    (?P<ws>\s+|\#[^\n]*)
  | (?P<arrow>->|=>)
  | (?P<sym>[!&|()\[\],:=])
  | (?P<int>-?\d+(?:\.\d+)?(?:ms|mm|cm|s|m)?(?![A-Za-z0-9_]))
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)

_WORDS = {
    "not": "!", "and": "&", "or": "|", "implies": "->",
    "always": "G", "eventually": "F", "until": "U",
}


@dataclass
class _Tok:
    kind: str  # "op", "int", "name", "end"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise ParseError(f"unexpected character {text[pos]!r}", text, pos)
        kind = m.lastgroup
        value = m.group()
        if kind == "name" and value in _WORDS:
            kind, value = "op", _WORDS[value]
        elif kind == "name" and value in {"G", "F", "U"}:
            kind = "op"
        elif kind in ("arrow", "sym"):
            kind = "op"
        if kind != "ws":
            toks.append(_Tok(kind, value, m.start()))
        pos = m.end()
    toks.append(_Tok("end", "", len(text)))
    return toks


class _Parser:
    def __init__(self, text: str, atoms: Mapping[str, Any] | None, dt: float | None = None):
        if dt is not None and dt <= 0:
            raise ValueError("dt must be positive")
        self.dt = dt
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.atoms = atoms
        self.env: dict[str, str] = {}     # quantified variable -> object
        self.dry = False                  # inside a quantifier over an empty set

    def peek(self) -> _Tok:
        return self.toks[self.i]

    def take(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def accept(self, value: str) -> bool:
        tok = self.peek()
        if tok.kind == "op" and tok.value == value:
            self.i += 1
            return True
        return False

    def expect(self, value: str) -> None:
        if not self.accept(value):
            tok = self.peek()
            found = tok.value or "end of input"
            raise ParseError(f"expected {value!r}, found {found!r}", self.text, tok.pos)

    def parse(self) -> Formula:
        f = self.spec()
        tok = self.peek()
        if tok.kind != "end":
            raise ParseError(f"unexpected {tok.value!r}", self.text, tok.pos)
        return f

    def name(self, what: str) -> _Tok:
        tok = self.take()
        if tok.kind != "name":
            found = tok.value or "end of input"
            raise ParseError(f"expected {what}, found {found!r}", self.text, tok.pos)
        return tok

    def spec(self) -> Formula:
        return self.implies()

    def quantifier(self, tok: _Tok) -> Formula:
        var = self.name("a variable")
        if var.value in RESERVED or var.value in self.env:
            raise ParseError(f"{var.value!r} cannot be used as a variable here", self.text, var.pos)
        kw = self.take()
        if not (kw.kind == "name" and kw.value == "in"):
            raise ParseError(f"expected 'in', found {kw.value or 'end of input'!r}", self.text, kw.pos)
        set_tok = self.name("a set of objects")
        self.expect(":")
        members = self.domain(set_tok)
        if var.value in members:
            raise ParseError(f"variable {var.value!r} has the name of an object", self.text, var.pos)
        start, was_dry = self.i, self.dry
        parts = []
        for obj in members or ("",):          # an empty set still has its body checked
            self.i, self.dry = start, was_dry or not members
            self.env[var.value] = obj
            try:
                parts.append(self.spec())
            finally:
                del self.env[var.value]
        self.dry = was_dry
        if not members:
            parts = []
        return and_(*parts) if tok.value == "forall" else or_(*parts)

    def stage(self) -> Formula:
        """``while condition: body``, i.e. ``G (condition => body)``: a rule, its condition read and never steered."""
        at = self.peek().pos
        condition = self.spec()
        self.expect(":")
        body_at = self.peek().pos
        body = self.spec()
        for f, pos, what in ((condition, at, "condition"), (body, body_at, "body")):
            if temporal(f):
                raise ParseError(f"the {what} of a while rule must be a state formula, without G, F or U "
                                 "(timing that restarts at each entry to the stage is not supported)",
                                 self.text, pos)
        return always(rule(condition, body))

    def domain(self, tok: _Tok) -> tuple[str, ...]:
        lookup = getattr(self.atoms, "domain", None)
        if lookup is None:
            raise ParseError("quantifiers need a vocabulary with objects", self.text, tok.pos)
        try:
            return tuple(lookup(tok.value))
        except KeyError as e:
            raise ParseError(str(e.args[0]), self.text, tok.pos) from None

    def implies(self) -> Formula:
        left = self.or_()
        if self.accept("->"):
            return implies(left, self.implies())
        if self.accept("=>"):
            return rule(left, self.implies())
        return left

    def or_(self) -> Formula:
        fs = [self.and_()]
        while self.accept("|"):
            fs.append(self.and_())
        return or_(*fs)

    def and_(self) -> Formula:
        fs = [self.until()]
        while self.accept("&"):
            fs.append(self.until())
        return and_(*fs)

    def until(self) -> Formula:
        left = self.unary()
        if self.accept("U"):
            iv = self.interval(widen=False)
            return until(left, self.until(), iv)
        return left

    def unary(self) -> Formula:
        tok = self.peek()
        if self.accept("!"):
            return not_(self.unary())
        if self.accept("G"):
            iv = self.interval(widen=True)
            return always(self.unary(), iv)
        if self.accept("F"):
            iv = self.interval(widen=False)
            return eventually(self.unary(), iv)
        if self.accept("("):
            f = self.spec()
            self.expect(")")
            return f
        if tok.kind == "name":
            self.take()
            if tok.value in ("forall", "exists"):
                return self.quantifier(tok)
            if tok.value == "while":
                return self.stage()
            return self.atom(tok)
        found = tok.value or "end of input"
        raise ParseError(f"expected a formula, found {found!r}", self.text, tok.pos)

    def atom(self, tok: _Tok) -> Formula:
        if tok.value == "true":
            return TRUE
        if tok.value == "false":
            return FALSE
        if tok.value in RESERVED:
            raise ParseError(f"{tok.value!r} is a reserved word", self.text, tok.pos)
        args, kwargs = self.arguments() if self.accept("(") else ((), {})
        if self.dry:
            return TRUE
        name = ground_name(tok.value, args, kwargs)
        if self.atoms is None:
            return atom(name)
        decl = self.atoms.get(name)
        if decl is None:
            ground = getattr(self.atoms, "ground", None)
            if ground is None:
                raise ParseError(f"unknown atom {name!r}", self.text, tok.pos)
            try:
                decl = ground(tok.value, args, kwargs)
            except (KeyError, ValueError, TypeError) as e:
                raise ParseError(str(e.args[0]) if e.args else str(e), self.text, tok.pos) from None
        return atom(name, decl.polarity, decl.differentiable)

    def arguments(self) -> tuple[tuple, dict]:
        args: list = []
        kwargs: dict = {}
        while True:
            tok = self.peek()
            if tok.kind == "name" and self.toks[self.i + 1].value == "=" and self.toks[self.i + 1].kind == "op":
                self.i += 2
                if tok.value in kwargs:
                    raise ParseError(f"argument {tok.value!r} given twice", self.text, tok.pos)
                kwargs[tok.value] = self.value()
            elif kwargs:
                raise ParseError("positional argument after a keyword argument", self.text, tok.pos)
            else:
                args.append(self.value())
            if self.accept(")"):
                return tuple(args), kwargs
            self.expect(",")

    def value(self):
        tok = self.take()
        if tok.kind == "name":
            if tok.value in RESERVED:
                raise ParseError(f"{tok.value!r} is a reserved word", self.text, tok.pos)
            return self.env.get(tok.value, tok.value)
        if tok.kind == "int":
            for unit, factor in (("ms", "0.001"), ("mm", "0.001"), ("cm", "0.01"), ("s", "1"), ("m", "1")):
                if tok.value.endswith(unit):         # in decimal: 0.7cm is 0.007, not 0.7 * 0.01 = 0.00699...
                    return float(Decimal(tok.value[: -len(unit)]) * Decimal(factor))
            return float(tok.value)
        found = tok.value or "end of input"
        raise ParseError(f"expected an object or a number, found {found!r}", self.text, tok.pos)

    def interval(self, *, widen: bool) -> Interval:
        if not self.accept("["):
            return Interval()
        start = self.peek().pos
        lo = self.bound(round_up=not widen)
        self.expect(",")
        tok = self.peek()
        if tok.kind == "name" and tok.value == "inf":
            self.take()
            hi = None
        else:
            hi = self.bound(round_up=widen)
        self.expect("]")
        try:
            return Interval(lo, hi)
        except ValueError as e:
            raise ParseError(str(e), self.text, start) from None

    def bound(self, *, round_up: bool) -> int:
        tok = self.take()
        if tok.kind != "int":
            found = tok.value or "end of input"
            raise ParseError(f"expected a number, found {found!r}", self.text, tok.pos)
        v = tok.value
        if v.startswith("-") or v.endswith(("mm", "cm")) or (v.endswith("m") and not v.endswith("ms")):
            raise ParseError("a bound is a number of steps, or a time in s or ms", self.text, tok.pos)
        if v.endswith("ms"):
            seconds = float(v[:-2]) / 1000.0
        elif v.endswith("s"):
            seconds = float(v[:-1])
        elif "." in v:
            raise ParseError("a fractional bound needs a unit (s or ms)", self.text, tok.pos)
        else:
            return int(v)
        if self.dt is None:
            raise ParseError("a bound in seconds needs dt, the sampling period", self.text, tok.pos)
        steps = seconds / self.dt
        nearest = round(steps)
        if abs(steps - nearest) < 1e-9:
            return nearest
        return math.ceil(steps) if round_up else math.floor(steps)


def parse(text: str, atoms: Mapping[str, Any] | None = None, dt: float | None = None,
          env: Mapping[str, str] | None = None) -> Formula:
    """Parse a spec. See the module docstring for the syntax.

    ``dt`` is the sampling period in seconds; it is only needed when the spec
    has time bounds in seconds. ``env`` binds free variables to objects, as a
    quantifier does: ``parse("funnel(x, y)", vocab, env={"x": "bowl", "y": "plate"})``
    (how advice written for an event is grounded for each of its occurrences).
    """
    parser = _Parser(text, atoms, dt)
    parser.env.update(env or {})
    return parser.parse()


@dataclass(frozen=True)
class _Decl:
    polarity: str | None
    differentiable: bool


def _from_declarations(text: str, decls: Mapping[str, tuple]) -> Formula:
    """Rebuild a formula from its text and plain atom declarations (pickling)."""
    return parse(text, {name: _Decl(*d) for name, d in decls.items()})
