"""Readers for the library's text files: a domain file, a rules file, a calibration file.

A rules file (regions, objects, the goal, named atoms, constraints, advice) is read by
:func:`parse_constraints`, whose docstring gives its syntax; a calibration file (a policy's numbers for the
advice) by :func:`parse_calibration`. The rest of this text is about the third and largest, the domain file
(``rules/domain.txt``): roles, predicates, fluents and events as text. Nothing here imports from the rest of
the package.

A domain file declares what a rules file may speak of: the **roles** an object can have, the **predicates**
a rule is built from, the **fluents** a task layer tracks and the **events** that change them, with variables
over roles (``graspable``, ``surfaces``, ...). :class:`lechef.task.layer.Domain` grounds it for the objects of a
task. What a block means is stated in ``rules/core/event_calculus.txt`` (*translation*). The syntax, by
example::

    role graspable
    predicate clear_of(obj: object, distance: distance): by lechef.world.predicates.ClearOf

    fluent handempty: true unless holding(*)
    fluent on(x, y) for x in graspable, y in surfaces:  observed by lechef.task.observers.observe_resting_on
    relation door_of(o, c): by lechef.task.layer.door_of

    event put_in(x, c) for x in graspable, c in containers:
        requires holding(x), open(o) for o in openable where door_of(o, c)
        initiates inside(x, c), handempty
        terminates holding(x)
        known by its effects
        says "put the {x} in the {c}"

    exogenous event slip(x) for x in graspable:
        requires holding(x)
        initiates handempty
        terminates holding(x)
        releases on(x, *), inside(x, *)
        recognised by lechef.task.recognisers.recognise_fingers_meet

* ``role NAME``: a tag an object can be given (in a rules file: ``object bowl: graspable``). A role that no
  file declares is an error wherever it is used, so a misspelt one is caught.
* ``predicate NAME(argument: kind, ...): by MODULE.CLASS``: a predicate rules are built from, and the Python
  class that computes it (:class:`Declaration`).
* A fluent: ``fluent NAME`` or ``fluent NAME(vars) for var in role, ...``, optionally
  ``: observed by MODULE.FUNCTION`` (how the robot sees it) or ``: true unless FLUENT`` (at the start it is
  true exactly when none of those fluents is; ``*`` stands for every argument there is).
* ``relation NAME(vars): by MODULE.FUNCTION``: a fixed relation between objects, computed in Python.
* An event block: ``[exogenous] event NAME(vars) for var in role, ...
  [where condition & ...]:``, then indented lines. ``requires`` takes
  literals (``!f`` for false); ``initiates``, ``terminates``, ``releases``
  take fluents, in which ``*`` stands for every argument there is. A
  literal can range over a role: ``open(o) for o in openable where
  door_of(o, c)``. A condition is ``a != b`` or a relation. An event says
  how it is known (``recognised by MODULE.FUNCTION`` or ``known by its effects``)
  and, if it is planned, what to tell the policy (``says "..."``, with the
  variables in braces). ``exogenous`` events happen to the robot and are
  never planned.
* ``advice for EVENT(vars):`` with the rule on the indented lines under it (or on the header's line): how to
  succeed at an event, a soft rule in temporal logic over the event's variables (:class:`Advice`). It is the
  advice a rules file gets for that event unless it writes its own.
* ``#`` starts a comment. The comment lines directly above a declaration are its description.

What Python must provide for ``observed by``, ``recognised by`` and a relation's ``by`` is said in
:mod:`lechef.task.layer` (*how things are known*). Several domain files can be read together (the library's and
your own: :func:`merge`): a name declared in two of them is an error.

:func:`parse_domain` reads the text and checks what it can alone (every role declared, every
variable bound, every fluent declared, with its arity); :func:`check` checks
that the Python each line names can be found, and that every event can be known.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = [
    "DomainError", "Ref", "FluentSchema", "EventSchema", "DomainRules", "Declaration", "KINDS", "parse_domain",
    "merge", "check", "resolve",
    "Advice", "parse_advice", "parse_calibration", "write_calibration", "Region", "Written", "Constraints",
    "parse_constraints",
]


class DomainError(ValueError):
    """A domain file that cannot be used, with the line it is on."""

    def __init__(self, message: str, source: str = "<domain>", line: int | None = None):
        where = f"{source}, line {line}" if line is not None else source
        super().__init__(f"{where}: {message}")


@dataclass(frozen=True)
class Cond:
    """``a != b``, or a relation applied to variables."""

    name: str                   # "!=" or a relation
    args: tuple[str, ...]


@dataclass(frozen=True)
class Ref:
    """A fluent in a block: ``holding(x)``, ``!open(o)``, ``on(x, *)``,
    ``open(o) for o in openable where door_of(o, c)``."""

    head: str
    args: tuple[str, ...]       # variables, or "*"
    value: bool = True          # False for a negated precondition
    each: tuple[str, str] | None = None     # (variable, role) it ranges over
    where: tuple[Cond, ...] = ()


@dataclass(frozen=True)
class FluentSchema:
    head: str
    params: tuple[str, ...]
    roles: tuple[str, ...]
    observed_by: str | None         # "package.module.function", or None
    line: int
    unless: Ref | None = None       # "true unless holding(*)": at the start, true exactly when none of these is
    source: str = "<domain>"


@dataclass(frozen=True)
class EventSchema:
    head: str
    params: tuple[str, ...]
    roles: tuple[str, ...]
    where: tuple[Cond, ...]
    requires: tuple[Ref, ...]
    initiates: tuple[Ref, ...]
    terminates: tuple[Ref, ...]
    releases: tuple[Ref, ...]
    exogenous: bool
    recognised_by: str | None
    known_by_effects: bool
    says: str | None
    line: int
    source: str = "<domain>"

    @property
    def effects(self) -> tuple[Ref, ...]:
        return self.initiates + self.terminates + self.releases


KINDS = {"object": "an object of the scene, a region, or ee", "distance": "a length (5cm)",
         "duration": "a time (2s)", "number": "a number"}


def resolve(target: str) -> Any:
    """``"package.module.name"`` -> the Python object of that name (``ImportError`` if there is none)."""
    module, _, attribute = target.rpartition(".")
    if not module:
        raise ImportError(f"{target!r} is not 'package.module.name'")
    try:
        return getattr(importlib.import_module(module), attribute)
    except (AttributeError, ValueError) as e:
        raise ImportError(str(e)) from None


@dataclass(frozen=True)
class Declaration:
    """One predicate of a domain file: ``predicate clear_of(obj: object, distance: distance): by pkg.Class``."""

    name: str
    parameters: tuple[tuple[str, str], ...]      # (the class's parameter, its kind), in the order rules write them
    target: str                                  # "package.module.Attribute"
    doc: str = ""
    source: str = "<domain>"
    line: int = 0

    @property
    def signature(self) -> str:
        inside = ", ".join(f"{n}: {k}" for n, k in self.parameters)
        return f"{self.name}({inside})" if self.parameters else self.name

    def resolve(self) -> Callable:
        try:
            return resolve(self.target)
        except ImportError as e:
            raise DomainError(f"predicate {self.name}: cannot find {self.target} ({e})", self.source, self.line) from None


@dataclass(frozen=True)
class DomainRules:
    """A parsed domain file (or several, merged), before grounding. ``roles``: the declared roles, each with
    its description; ``relations``: each relation's Python (``"package.module.function"``)."""

    fluents: tuple[FluentSchema, ...]
    relations: tuple[str, ...]
    events: tuple[EventSchema, ...]
    source: str = "<domain>"
    lines: dict = field(default_factory=dict, compare=False)     # relation -> (source, line)
    roles: dict = field(default_factory=dict, compare=False)     # role -> its description
    predicates: tuple[Declaration, ...] = ()
    relation_targets: dict = field(default_factory=dict, compare=False)   # relation -> "package.module.function"
    advice: tuple = ()                                           # the advice blocks (:class:`Advice`), in order

    def fluent(self, head: str) -> FluentSchema | None:
        return next((f for f in self.fluents if f.head == head), None)


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_TARGET = r"[A-Za-z_][\w.]*"
_FLUENT = re.compile(rf"fluent\s+({_NAME})(?:\s*\(([^)]*)\))?(?:\s+for\s+(.+?))?"
                     rf"(?:\s*:\s*(?:observed\s+by\s+({_TARGET})|true\s+unless\s+(.+?)))?\s*$")
_RELATION = re.compile(rf"relation\s+({_NAME})\s*\(([^)]*)\)\s*:\s*by\s+({_TARGET})\s*$")
_ROLE = re.compile(rf"role\s+({_NAME})\s*$")
_PREDICATE = re.compile(rf"predicate\s+({_NAME})\s*(?:\(([^)]*)\))?\s*:\s*by\s+({_TARGET})\s*$")
_PARAMETER = re.compile(rf"({_NAME})\s*:\s*({_NAME})$")
_EVENT = re.compile(rf"(exogenous\s+)?event\s+({_NAME})\s*\(([^)]*)\)\s+for\s+(.+?)(?:\s+where\s+(.+?))?\s*:\s*$")
_REF = re.compile(rf"(!)?\s*({_NAME})\s*(?:\(([^)]*)\))?\s*$")
_BINDING = re.compile(rf"({_NAME})\s+in\s+({_NAME})\s*$")
_NOT_EQUAL = re.compile(rf"({_NAME})\s*!=\s*({_NAME})\s*$")
_RELATION_USE = re.compile(rf"({_NAME})\s*\(([^)]*)\)\s*$")
_ADVICE = re.compile(rf"advice\s+for\s+({_NAME})\s*\(([^)]*)\)\s*:\s*(.*)$")      # the rule may follow on the line


def _strip_comment(line: str) -> str:
    quoted = False
    for i, ch in enumerate(line):
        if ch == '"':
            quoted = not quoted
        elif ch == "#" and not quoted:
            return line[:i].rstrip()
    return line.rstrip()


def _split(text: str, sep: str = ",") -> list[str]:
    """Split at ``sep`` outside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _names(text: str | None) -> tuple[str, ...]:
    return tuple(a.strip() for a in text.split(",")) if text and text.strip() else ()


class _Reader:
    def __init__(self, source: str):
        self.source = source
        self.line = 0

    def error(self, message: str) -> DomainError:
        return DomainError(message, self.source, self.line)

    def bindings(self, text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        variables, roles = [], []
        for part in _split(text):
            m = _BINDING.match(part)
            if not m:
                raise self.error(f"expected 'variable in role', found {part!r}")
            if m.group(1) in variables:
                raise self.error(f"variable {m.group(1)!r} bound twice")
            variables.append(m.group(1)); roles.append(m.group(2))
        return tuple(variables), tuple(roles)

    def conditions(self, text: str | None) -> tuple[Cond, ...]:
        out = []
        for part in _split(text or "", "&"):
            if m := _NOT_EQUAL.match(part):
                out.append(Cond("!=", (m.group(1), m.group(2))))
            elif m := _RELATION_USE.match(part):
                out.append(Cond(m.group(1), _names(m.group(2))))
            else:
                raise self.error(f"expected 'a != b' or a relation, found {part!r}")
        return tuple(out)

    def ref(self, text: str, *, literal: bool) -> Ref:
        each, where = None, ()
        if " for " in f" {text} ":
            text, _, rest = text.partition(" for ")
            rest, _, cond = rest.partition(" where ")
            variables, roles = self.bindings(rest)
            if len(variables) != 1:
                raise self.error("a literal ranges over one variable")
            each, where = (variables[0], roles[0]), self.conditions(cond or None)
        m = _REF.match(text.strip())
        if not m:
            raise self.error(f"expected a fluent, found {text.strip()!r}")
        if m.group(1) and not literal:
            raise self.error("only a precondition can be negated")
        return Ref(m.group(2), _names(m.group(3)), value=not m.group(1), each=each, where=where)


def parse_domain(text: str, source: str = "<domain>", *, complete: bool = True) -> DomainRules:
    """Read a domain file (see the module docstring); raises :class:`DomainError`. ``complete=False``: a
    file that builds on another (it uses roles or fluents the other declares), to be checked once they are
    merged (:func:`merge`)."""
    r = _Reader(source)
    fluents: list[FluentSchema] = []
    relations: dict[str, tuple] = {}
    targets: dict[str, str] = {}
    roles: dict[str, str] = {}
    predicates: list[Declaration] = []
    events: list[EventSchema] = []
    advice: list[list] = []             # per block: event, variables, the body's lines, line, description
    block: dict | None = None
    advising = False                    # the indented lines belong to the last advice block
    doc: list[str] = []                 # the comment lines directly above the next declaration

    def close() -> None:
        nonlocal block
        if block is not None:
            events.append(EventSchema(**{k: tuple(v) if isinstance(v, list) else v for k, v in block.items()}))
            block = None

    for r.line, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if stripped.startswith("#"):
            doc = [] if stripped.startswith("##") else doc + [stripped.lstrip("#").strip()]
            continue
        line = _strip_comment(raw)
        if not line.strip():
            doc = []
            continue
        described, doc = " ".join(d for d in doc if d), []
        if line[0].isspace():                            # a line of the current event or advice block
            if advising:
                advice[-1][2].append(line.strip())
                continue
            if block is None:
                raise r.error("an indented line outside an event block or an advice block")
            body = line.strip()
            keyword, _, rest = body.partition(" ")
            if keyword in ("requires", "initiates", "terminates", "releases") and rest.strip():
                block[keyword].extend(r.ref(p, literal=keyword == "requires") for p in _split(rest))
            elif body.startswith("recognised by ") and re.fullmatch(_TARGET, body[14:].strip()):
                block["recognised_by"] = body[14:].strip()
            elif body == "known by its effects":
                block["known_by_effects"] = True
            elif m := re.fullmatch(r'says\s+"(.*)"', body):
                block["says"] = m.group(1)
            else:
                raise r.error(f"not a line of an event block: {body!r}")
            continue
        close()
        advising = False
        if m := _ADVICE.match(line):
            if any(a[0] == m.group(1) for a in advice):
                raise r.error(f"advice for {m.group(1)} is given twice")
            advice.append(_advice_header(m, r.line, described))
            advising = True
        elif line.startswith("advice"):
            raise r.error(f"expected 'advice for EVENT(vars):', found {line.strip()!r}")
        elif m := _ROLE.match(line):
            if m.group(1) in roles:
                raise r.error(f"role {m.group(1)} declared twice")
            roles[m.group(1)] = described
        elif m := _PREDICATE.match(line):
            parameters = []
            for part in (_split(m.group(2)) if m.group(2) and m.group(2).strip() else []):
                q = _PARAMETER.match(part.strip())
                if not q:
                    raise r.error(f"predicate {m.group(1)}: expected 'argument: kind', found {part.strip()!r}")
                if q.group(2) not in KINDS:
                    raise r.error(f"predicate {m.group(1)}: unknown kind {q.group(2)!r} (the kinds: {', '.join(KINDS)})")
                parameters.append((q.group(1), q.group(2)))
            if any(d.name == m.group(1) for d in predicates):
                raise r.error(f"predicate {m.group(1)} is declared twice")
            predicates.append(Declaration(m.group(1), tuple(parameters), m.group(3), described, source, r.line))
        elif m := _FLUENT.match(line):
            params = _names(m.group(2))
            variables, bound = r.bindings(m.group(3)) if m.group(3) else ((), ())
            if variables != params:
                raise r.error(f"fluent {m.group(1)}: bind each argument once, in order ({', '.join(params)})")
            if any(f.head == m.group(1) for f in fluents):
                raise r.error(f"fluent {m.group(1)} declared twice")
            unless = r.ref(m.group(5), literal=False) if m.group(5) else None
            fluents.append(FluentSchema(m.group(1), params, bound, m.group(4), r.line, unless, source))
        elif m := _RELATION.match(line):
            if m.group(1) in relations:
                raise r.error(f"relation {m.group(1)} declared twice")
            relations[m.group(1)] = (source, r.line)
            targets[m.group(1)] = m.group(3)
        elif m := _EVENT.match(line):
            params = _names(m.group(3))
            variables, bound = r.bindings(m.group(4))
            if variables != params:
                raise r.error(f"event {m.group(2)}: bind each argument once, in order ({', '.join(params)})")
            if any(e.head == m.group(2) for e in events):
                raise r.error(f"event {m.group(2)} declared twice")
            block = dict(head=m.group(2), params=params, roles=bound, where=r.conditions(m.group(5)),
                         requires=[], initiates=[], terminates=[], releases=[], exogenous=bool(m.group(1)),
                         recognised_by=None, known_by_effects=False, says=None, line=r.line, source=source)
        elif line.startswith(("relation ", "predicate ")):
            kind = line.split()[0]
            what = "predicate name(argument: kind, ...): by module.Class" if kind == "predicate" else \
                "relation name(a, b): by module.function"
            raise r.error(f"expected '{what}', found {line.strip()!r}")
        else:
            raise r.error(f"expected a role, a predicate, a fluent, a relation, an event or advice, "
                          f"found {line.strip()!r}")
    close()
    rules = DomainRules(tuple(fluents), tuple(relations), tuple(events), source, relations, roles,
                        tuple(predicates), targets, _advice_blocks(advice, source))
    if complete:
        _check_shape(rules)
    return rules


def merge(parts: Iterable[DomainRules]) -> DomainRules:
    """Several domain files as one domain: the library's, then your own, which may use what the earlier ones
    declare (their roles, their fluents) and add to it. A role, predicate, fluent, relation or event declared
    in two files is an error: a name must mean one thing."""
    parts = tuple(parts)
    if len(parts) == 1:
        _check_shape(parts[0])
        return parts[0]
    seen: dict[tuple[str, str], str] = {}

    def once(kind: str, name: str, source: str, line: int | None) -> None:
        if (kind, name) in seen:
            raise DomainError(f"{kind} {name} is already declared in {seen[kind, name]}", source, line)
        seen[kind, name] = source

    roles: dict[str, str] = {}
    lines: dict[str, tuple] = {}
    targets: dict[str, str] = {}
    for part in parts:
        for role, described in part.roles.items():
            once("role", role, part.source, None)
            roles[role] = described
        for d in part.predicates:
            once("predicate", d.name, d.source, d.line)
        for f in part.fluents:
            once("fluent", f.head, f.source, f.line)
        for name in part.relations:
            once("relation", name, *part.lines.get(name, (part.source, None)))
        for e in part.events:
            once("event", e.head, e.source, e.line)
        for a in part.advice:
            once("advice for", a.event, part.source, a.line)
        lines.update(part.lines)
        targets.update(part.relation_targets)
    rules = DomainRules(tuple(f for part in parts for f in part.fluents), tuple(n for part in parts for n in part.relations),
                        tuple(e for part in parts for e in part.events), ", ".join(part.source for part in parts),
                        lines, roles, tuple(d for part in parts for d in part.predicates), targets,
                        tuple(a for part in parts for a in part.advice))
    _check_shape(rules)
    return rules


def _check_shape(rules: DomainRules) -> None:
    """What the files must get right on their own: roles, variables, fluents, relations."""
    def role(name: str, fail) -> None:
        if name not in rules.roles:
            raise fail(f"role {name!r} is not declared (the roles: {', '.join(rules.roles) or 'none'}); "
                       f"declare it with a line 'role {name}'")

    def fluent_ref(ref: Ref, scope: set, fail) -> None:
        schema = rules.fluent(ref.head)
        if schema is None:
            raise fail(f"{ref.head} is not a declared fluent")
        if len(ref.args) != len(schema.params):
            raise fail(f"{ref.head} takes {len(schema.params)} arguments, not {len(ref.args)}")
        if ref.each:
            role(ref.each[1], fail)
        for a in ref.args:
            if a != "*" and a not in scope | ({ref.each[0]} if ref.each else set()):
                raise fail(f"{a!r} in {ref.head}(...) is not bound")

    for f in rules.fluents:
        def fail(message: str, f=f) -> DomainError:
            return DomainError(f"fluent {f.head}: {message}", f.source, f.line)

        for name in f.roles:
            role(name, fail)
        if f.unless is not None:
            fluent_ref(f.unless, set(f.params), fail)
            if f.unless.head == f.head:
                raise fail("'true unless' names the fluent itself")
    for e in rules.events:
        def fail(message: str, e=e) -> DomainError:
            return DomainError(f"event {e.head}: {message}", e.source, e.line)

        for name in e.roles:
            role(name, fail)
        bound = set(e.params)
        for c in e.where:
            _check_cond(c, bound, rules, fail)
        for ref in (*e.requires, *e.effects):
            fluent_ref(ref, bound, fail)
            scope = bound | ({ref.each[0]} if ref.each else set())
            if "*" in ref.args and ref in e.requires:
                raise fail("* stands for every argument there is, which only an effect can use")
            for c in ref.where:
                _check_cond(c, scope, rules, fail)
        if e.says is not None:
            for name in re.findall(r"\{(\w+)\}", e.says):
                if name not in bound:
                    raise fail(f"says {{{name}}}, which is not one of its variables")
    for a in rules.advice:
        schema = next((e for e in rules.events if e.head == a.event), None)
        if schema is None:
            raise DomainError(f"advice for {a.event}: the domain has no such event", rules.source, a.line)
        if len(a.params) != len(schema.params):
            raise DomainError(f"advice for {a.event}: it takes {len(schema.params)} arguments, not {len(a.params)}",
                              rules.source, a.line)


def _check_cond(c: Cond, scope: set, rules: DomainRules, fail) -> None:
    if c.name != "!=" and c.name not in rules.relations:
        raise fail(f"relation {c.name} is not declared")
    for a in c.args:
        if a not in scope:
            raise fail(f"{a!r} in a condition is not bound")


def check(rules: DomainRules) -> None:
    """That the Python each line names can be found (a relation's, an observer's, a recogniser's: their
    ``package.module.name``), and that every event can be known: recognised, or known by an effect on an
    observed fluent. A predicate's class is looked up when a rule uses it (:meth:`Declaration.resolve`)."""
    def found(target: str, what: str, source: str, line: int | None) -> None:
        try:
            resolve(target)
        except ImportError as e:
            raise DomainError(f"{what}: cannot find {target} in Python ({e})", source, line) from None

    for name in rules.relations:
        found(rules.relation_targets[name], f"relation {name}", *rules.lines.get(name, (rules.source, None)))
    for f in rules.fluents:
        if f.observed_by is not None:
            found(f.observed_by, f"fluent {f.head}: observed by", f.source, f.line)
    for e in rules.events:
        def fail(message: str, e=e) -> DomainError:
            return DomainError(f"event {e.head}: {message}", e.source, e.line)

        if e.recognised_by is not None:
            found(e.recognised_by, f"event {e.head}: recognised by", e.source, e.line)
        elif e.known_by_effects:
            if not any(rules.fluent(ref.head).observed_by for ref in e.effects):
                raise fail("known by its effects, but none of them is observed: it can never be known")
        else:
            raise fail("say how it is known: 'recognised by <module.function>' or 'known by its effects'")
        if e.exogenous and e.says is not None:
            raise fail("an exogenous event is never planned, so it says nothing to the policy")


# --- advice: the "advice for EVENT(vars):" blocks of a domain file -----------------

@dataclass(frozen=True)
class Advice:
    """``advice for place(x, y): body``: soft rules for every occurrence of an event. ``doc``: the comment
    above the block."""

    event: str
    params: tuple[str, ...]
    body: str                   # temporal logic over the event's variables
    line: int
    doc: str = ""


def _advice_header(m: re.Match, line: int, doc: str) -> list:
    """An advice block as it is being read: the event, its variables, the body's lines so far, the header's
    line, the comment above it. The lines under the header are appended to the third."""
    return [m.group(1), _names(m.group(2)), [m.group(3).strip()] if m.group(3).strip() else [], line, doc]


def _advice_blocks(read: list[list], source: str) -> tuple[Advice, ...]:
    for event, _, body, line, _ in read:
        if not body:
            raise DomainError(f"advice for {event} has no rule", source, line)
    return tuple(Advice(event, params, "\n".join(body), line, doc) for event, params, body, line, doc in read)


def parse_advice(text: str, source: str = "<advice>") -> tuple[Advice, ...]:
    """The advice blocks of a domain file, or of a file that holds nothing else: ``advice for EVENT(vars):``
    with one temporal-logic formula over the event's variables on the indented lines. The
    variables range over the event's roles, with its where-condition
    (:func:`lechef.world.advice.ground_advice` grounds it for a domain)."""
    return parse_domain(text, source, complete=False).advice


# --- calibration: calibration/<policy>.txt -------------------------------------

_UNITS = (("ms", "0.001"), ("mm", "0.001"), ("cm", "0.01"), ("s", "1"), ("m", "1"))


def _number(text: str) -> float:
    """``5.5cm`` -> 0.055; ``1.0`` -> 1.0: lengths in metres, times in seconds.
    Converted in decimal, so ``1.3cm`` is the float ``0.013`` (not
    ``1.3 * 0.01 = 0.013000000000000001``): a number in a file is the number a
    flag would give."""
    text = text.strip()
    for unit, factor in _UNITS:
        if text.endswith(unit) and re.fullmatch(r"-?\d+(\.\d+)?", text[: -len(unit)]):
            return float(Decimal(text[: -len(unit)]) * Decimal(factor))
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        return float(text)
    raise ValueError(f"not a number: {text!r}")


_CALIBRATION = re.compile(rf"({_NAME})\s*:\s*(.+)$")


def parse_calibration(text: str, source: str = "<calibration>") -> dict[str, dict[str, float]]:
    """Read a calibration file: ``funnel: slope 1.0, height 5.5cm`` per line,
    the numbers of an advice predicate. Lengths come back in metres."""
    out: dict[str, dict[str, float]] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        m = _CALIBRATION.match(line)
        if not m:
            raise DomainError(f"expected 'name: key value, ...', found {line!r}", source, number)
        values = {}
        for part in _split(m.group(2)):
            key, _, value = part.partition(" ")
            try:
                values[key] = _number(value)
            except ValueError as e:
                raise DomainError(f"{m.group(1)}: {e}", source, number) from None
        out[m.group(1)] = values
    return out


def write_calibration(path, name: str, values: str, note: str, *, header: str) -> None:
    """Set the line for ``name`` in a calibration file (``values`` as written,
    e.g. ``"slope 1.0, height 5.5cm"``; ``note`` the comment saying where they
    come from), keeping the other lines. A new file starts with ``header``.
    Each fit owns its lines (:meth:`lechef.records.fit.Fitted.write`)."""
    path = Path(path)
    text = path.read_text() if path.exists() else header.rstrip("\n") + "\n\n"
    line = f"{name + ': ' + values:<40}# {note}"
    lines = text.splitlines()
    for i, old in enumerate(lines):
        if re.match(rf"{re.escape(name)}\s*:", old):
            lines[i] = line
            break
    else:
        lines.append(line)
    parse_calibration("\n".join(lines), str(path))           # never write what cannot be read back
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# --- constraints: a rules file ---------------------------------------------------

@dataclass(frozen=True)
class Region:
    """A named shape fixed in the world frame: a sphere, with a centre for
    every task (``task 2: x, y, z``) or one for all (``centre: x, y, z``)."""

    name: str
    shape: str
    radius: float
    centres: dict = field(default_factory=dict, compare=False)    # task (int) or None -> (x, y, z)

    def centre(self, task: int | None = None) -> tuple[float, float, float]:
        if task in self.centres:
            return self.centres[task]
        if None in self.centres:
            return self.centres[None]
        raise KeyError(f"region {self.name} has no centre for task {task}")


@dataclass(frozen=True)
class Written:
    """A rule as its file states it: the text, the line it starts on, the comment above its block
    (the comment lines directly above the rule, or above the atoms defined just before it), and the name
    the file gives it, if any (``constraint keep_out: G clear``)."""

    text: str
    line: int
    doc: str = ""
    name: str = ""


@dataclass(frozen=True)
class Constraints:
    """A rules file, read: its regions, objects, goal, named atoms, constraints and advice blocks."""

    regions: dict
    atoms: dict                 # name -> (template, args): clear -> ("clear_of", ("zone", 0.05))
    rule: str                   # the constraints as one formula, one conjunct per constraint
    source: str = "<constraints>"
    objects: dict = field(default_factory=dict)     # name -> roles: objects the world supplies at run time
    goal: tuple = ()                                # (fluent as written, value): what the robot is to bring about
    rules: tuple = ()                               # each constraint as written (:class:`Written`), in the file's order
    advice: tuple = ()                              # the file's advice blocks (:class:`Advice`), in its order


_REGION = re.compile(rf"region\s+({_NAME})\s*:\s*(sphere)\s*,\s*radius\s+(\S+)\s*$")
_ATOM = re.compile(rf"({_NAME})\s*:\s*({_NAME})\s*\(([^)]*)\)\s*$")
_OBJECT = re.compile(rf"object\s+({_NAME})\s*(?::\s*(.+))?$")
_GOAL = re.compile(r"goal\s*:\s*(.+)$")
_CONSTRAINT = re.compile(rf"constraint(?:\s+({_NAME}))?\s*:\s*(.*)$")
_RESERVED = {"while", "forall", "exists", "G", "F", "U", "not", "always", "eventually", "goal", "constraint"}


def parse_constraints(text: str, source: str = "<constraints>") -> Constraints:
    """Read a rules file (see ``examples/keep_out_zone/zone.txt``):

    * ``region NAME: sphere, radius 3cm`` with indented ``task N: x, y, z``
      or ``centre: x, y, z`` lines (metres, world frame);
    * ``object NAME`` or ``object NAME: role, role``: something the world supplies at run time (a person a
      camera finds, a zone an operator draws), named here so that rules can refer to it; the roles let
      ``forall x in role`` range over it. While the world does not have it, the atoms about it are unknown;
    * ``goal: on(bowl, plate)``: what the robot is doing, as fluents of the task layer's domain that must come to
      hold (several, separated by commas or on several lines; ``!open(drawer)`` for one that must not). With the
      objects' roles it makes the task: the layer then plans, rules can name the next step
      (``pending_place(x, y)``), and advice applies;
    * ``NAME: template(args)``: an atom, e.g. ``clear: clear_of(zone, 5cm)``;
    * ``advice for place(x, y): RULE``: advice, a rule that guidance follows only as far as every other rule
      of the file allows and that the shield never stops the arm for. It is written for an event of the task
      (``pick``, ``place``, ...): its variables are the event's objects, and it holds for every such event of
      the task. The rule is on the header's line, on the indented lines under it, or both (one formula);
    * ``constraint: RULE``: a constraint, a rule in temporal logic that must hold. The rule is on the header's
      line, on the indented lines under it, or both (one formula); the constraints are conjoined.
      ``constraint NAME: RULE`` also gives it a name, for reports. A line that is none of these is refused.

    Lines are grouped in blocks by blank lines. The comment that opens a block (above a rule, or above the
    atoms defined just before it) is kept as that rule's description (:attr:`Constraints.rules`), for
    reports that name a rule to a reader.
    """
    regions: dict[str, Region] = {}
    atoms: dict[str, tuple] = {}
    objects: dict[str, tuple] = {}
    goal: list[tuple] = []
    rules: list[list[str]] = []
    advice: list[list] = []                    # per block: event, variables, the body's lines, line, comment
    written: list[tuple[int, str, str]] = []   # per rule: the line it starts on, its block's comment, its name
    doc: list[str] = []                 # the comment above the current block
    stated = False                      # something of the block has been read since its comment
    current = None                      # "region" or "rule": what an indented line continues
    for number, raw in enumerate(text.splitlines(), 1):
        if raw.strip().startswith("#"):
            if stated:
                doc, stated = [], False
            doc.append(raw.strip().lstrip("#").strip())
            continue
        if not raw.strip():
            doc, stated = [], False
            continue
        stated = True
        line = _strip_comment(raw)
        if not line.strip():
            continue
        def fail(message):
            return DomainError(message, source, number)
        if line[0].isspace():
            body = line.strip()
            if current == "rule":
                rules[-1].append(body)
            elif current == "advice":
                advice[-1][2].append(body)
            elif isinstance(current, Region):
                key, _, xyz = body.partition(":")
                key = key.strip()
                try:
                    centre = tuple(float(v) for v in xyz.split(","))
                except ValueError:
                    raise fail(f"expected 'task N: x, y, z' or 'centre: x, y, z', found {body!r}") from None
                m = re.fullmatch(r"task\s+(\d+)", key)
                if len(centre) != 3 or not (m or key == "centre"):
                    raise fail(f"expected 'task N: x, y, z' or 'centre: x, y, z', found {body!r}")
                current.centres[int(m.group(1)) if m else None] = centre
            else:
                raise fail("an indented line with nothing to continue")
            continue
        if m := _REGION.match(line):
            try:
                current = Region(m.group(1), m.group(2), _number(m.group(3)))
            except ValueError as e:
                raise fail(str(e)) from None
            regions[current.name] = current
        elif m := _ADVICE.match(line):
            advice.append(_advice_header(m, number, " ".join(d for d in doc if d)))
            current = "advice"
        elif m := _GOAL.match(line):
            for part in _split(m.group(1)):
                part = part.strip()
                value = not part.startswith(("!", "not "))
                fact = re.sub(r"^(!|not\s+)\s*", "", part)
                if not re.fullmatch(rf"{_NAME}\s*(\(\s*{_NAME}\s*(,\s*{_NAME}\s*)*\))?", fact):
                    raise fail(f"goal: expected a fluent such as on(bowl, plate), found {part!r}")
                goal.append((fact.replace(" ", ""), value))
            current = None
        elif m := _OBJECT.match(line):
            roles = tuple(r.strip() for r in m.group(2).split(",")) if m.group(2) else ()
            if not all(re.fullmatch(_NAME, r) for r in roles):
                raise fail(f"expected 'object name' or 'object name: role, role', found {line.strip()!r}")
            if m.group(1) in objects or m.group(1) in regions:
                raise fail(f"{m.group(1)} is declared twice")
            objects[m.group(1)] = roles
            current = None
        elif (m := _ATOM.match(line)) and m.group(1) not in _RESERVED:
            args = []
            for a in _split(m.group(3)):
                try:
                    args.append(_number(a))
                except ValueError:
                    if not re.fullmatch(_NAME, a):
                        raise fail(f"expected a name or a number, found {a!r}") from None
                    args.append(a)
            atoms[m.group(1)] = (m.group(2), tuple(args))
            current = None
        elif m := _CONSTRAINT.match(line):
            if m.group(1) and any(m.group(1) == name for _, _, name in written):
                raise fail(f"constraint {m.group(1)} is named twice")
            rules.append([m.group(2).strip()] if m.group(2).strip() else [])
            written.append((number, " ".join(d for d in doc if d), m.group(1) or ""))
            current = "rule"
        else:
            raise fail(f"expected a region, an object, a goal, a named atom ('name: predicate(...)'), "
                       f"'constraint: RULE' or 'advice for EVENT(...): RULE', found {line.strip()!r}. "
                       f"A rule that must hold is written 'constraint: {line.strip()}'")
    for region in regions.values():
        if not region.centres:
            raise DomainError(f"region {region.name} has no centre", source)
    text = " & ".join("(" + " ".join(r) + ")" if len(rules) > 1 else " ".join(r) for r in rules)
    for name in objects:
        if name in regions:
            raise DomainError(f"{name} is a region and an object", source)
    for r, (number, _, name) in zip(rules, written):
        if not r:
            raise DomainError(f"constraint{' ' + name if name else ''} has no rule", source, number)
    stated_rules = tuple(Written(" ".join(r), n, d, name) for r, (n, d, name) in zip(rules, written))
    return Constraints(regions, atoms, text or "true", source, objects, tuple(goal), stated_rules,
                       _advice_blocks(advice, source))
