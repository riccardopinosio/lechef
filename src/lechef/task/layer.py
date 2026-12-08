"""The task layer, on the event calculus.

The temporal logic in :mod:`lechef.language.formula` says what a motion must
satisfy. It has no account of *change*: what a grasp does, what persists, what
to do next. This module adds one, following the event calculus of van
Lambalgen and Hamm (*The Proper Treatment of Events*, 2005) in a grounded,
discrete-time form:

* **fluents** are time-dependent facts (``holding(bowl)``, ``on(bowl,plate)``);
* **events** happen at a time and *initiate*, *terminate* or *release* fluents;
* **inertia**: a fluent keeps its value until an event clips it. A released
  fluent is no longer protected by inertia: its value is unknown until it is
  observed again;
* a **narrative** is what is known: the initial facts, the events that
  happened, the fluents that were observed;
* a **plan** is a hypothetical continuation of the narrative that makes the
  goal hold. It is recomputed whenever the narrative changes, so a failed
  grasp needs no retry rule: ``holding`` is still false, hence the plan still
  begins with the grasp.

The roles, fluents and events are text: ``rules/domain.txt``, read by
:class:`Domain` (:mod:`lechef.task.configuration`); their semantics is stated in
``rules/core/event_calculus.txt`` and checked by ``tests/test_core.py``.

Events are not given here, as they are in the book: they are inferred from
what the robot senses (:class:`GripperSense`, :meth:`TaskLayer.step`). How
each event and fluent is known is Python, which the domain file names by
module and name (*how things are known*, below). What the layer
believes feeds the temporal layer as flags (:meth:`TaskLayer.flags`): the
fluents, the plan's next event (``pending_place(x,y)``) and the events just
recognised (``happens_pick(x)``). :meth:`Domain.templates` declares them for
a :class:`~lechef.world.predicates.Vocabulary`, with the polarity the event
calculus gives them, so a rule can name a stage of the task:
``while holding(x) & pending_place(x, y): funnel(x, y)``.

Not modelled: continuous change (the book's ``Trajectory``), durations, and
concurrent events. Planning is a breadth-first search over ground events,
which is enough for goals of a few steps.
"""

from __future__ import annotations

import functools
import re
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from ..world.predicates import Flag
from .configuration import DomainError, DomainRules, check, merge, parse_domain, resolve
from ..language.formula import Polarity, ground_name
from ..world.state import ObjectState, WorldState

__all__ = [
    "Event", "Domain", "Narrative", "plan", "parse_bddl", "Problem", "GripperSense",
    "TaskLayer", "Tracked", "Planned", "fluent", "arguments", "rules_path", "load_rules", "with_layer", "door_of",
]

Literal = tuple[str, bool]           # (ground fluent, value)
State = Mapping[str, "bool | None"]  # None: unknown


def fluent(predicate: str, *args: str) -> str:
    """The name of a ground fluent: ``fluent("on", "bowl", "plate")`` is ``"on(bowl,plate)"``."""
    return ground_name(predicate, args)


@dataclass(frozen=True)
class Event:
    """A ground event type. ``preconditions`` must hold for it to be planned;
    when it happens it initiates, terminates and releases the fluents listed.
    An ``exogenous`` event happens to the robot (a slip) and is never planned."""

    name: str
    preconditions: frozenset = frozenset()
    initiates: frozenset = frozenset()
    terminates: frozenset = frozenset()
    releases: frozenset = frozenset()
    exogenous: bool = False
    instruction: str | None = None

    def possible(self, state: State) -> bool:
        return all(state.get(f) is v for f, v in self.preconditions)

    def apply(self, state: State) -> dict:
        """The state after the event: effects, then inertia for everything else."""
        out = dict(state)
        for f in self.releases:
            out[f] = None
        for f in self.terminates:
            out[f] = False
        for f in self.initiates:
            out[f] = True
        return out

    def __str__(self) -> str:
        return self.name


def _head(name: str) -> str:
    """``on(bowl,plate)`` -> ``on``."""
    return name.split("(", 1)[0]


def _pretty(name: str) -> str:
    """``akita_black_bowl_1`` -> ``akita black bowl``; region suffixes are dropped."""
    name = re.sub(r"_(contain|cook|heating)?_?region$", "", name)
    return re.sub(r"_\d+$", "", name).replace("_", " ")


def rules_path(name: str = "domain.txt") -> Path:
    """A file of the rules shipped with the library: in the installed package,
    or in ``rules/`` at the root of a source checkout."""
    here = Path(__file__).resolve().parents[1]              # the package's root: lechef/
    for folder in (here / "rules", here.parents[1] / "rules"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"rules file {name!r} not found next to the package or in the source tree")


@functools.lru_cache(maxsize=None)
def _parse_cached(text: str, source: str, complete: bool = True) -> DomainRules:
    return parse_domain(text, source, complete=complete)


@functools.lru_cache(maxsize=None)
def _merge_cached(parts: tuple) -> DomainRules:
    return merge(parts)


def load_rules(rules: DomainRules | str | Path | Sequence | None = None, *, standard: bool = True) -> DomainRules:
    """A parsed domain: the library's (``rules/domain.txt``) by default; a path, or the text of a domain file,
    for another one in its place; or a list of files, **your own beside the library's** (``standard=False``
    leaves the library's out), which may use what it declares and add to it. Read once: the same files give
    the same object."""
    if isinstance(rules, DomainRules):
        return rules
    if rules is None:
        rules = rules_path()
    if isinstance(rules, Path):
        return _parse_cached(rules.read_text(), rules.name)
    if isinstance(rules, str):
        return _parse_cached(rules, "<domain>")
    files = ([rules_path()] if standard else []) + [Path(f) for f in rules]
    if len(files) == 1:
        return load_rules(files[0])
    names = [f.name if f == rules_path() else str(f) for f in files]
    return _merge_cached(tuple(_parse_cached(f.read_text(), n, False) for f, n in zip(files, names)))


class Domain:
    """The domain's fluents and events, grounded for a set of objects.

    The roles, fluents and events are read from a domain file, by default
    ``rules/domain.txt``: ``graspable`` objects can be picked up,
    placed on ``surfaces`` and put in ``containers``; ``openable`` things
    can be opened and closed, and a container behind a door (``door_of``)
    can only be filled while the door is open; ``switches`` can be turned on.
    The robot does ``pick(x)``, ``place(x,y)``, ``put_in(x,c)``, ``open(o)``,
    ``close(o)``, ``turn_on(s)``; ``release(x)`` (the fingers opened: where
    ``x`` ends up is not known until it is seen) and ``slip(x)`` (the fingers
    met while holding) happen to it.

    The objects are given by role, each role by its name: ``Domain(graspable=["bowl"], surfaces=["plate"])``,
    or ``roles={"graspable": ["bowl"]}``. A role must be one the domain file declares (``role graspable``):
    ``domain.roles`` has every declared role with its objects, and ``domain.graspable`` is
    ``domain.roles["graspable"]``. ``rules`` is another domain file, or a list of your own beside the
    library's (:func:`load_rules`). Reading checks that the Python the file names can be found and that
    every event can be known (:class:`~lechef.task.configuration.DomainError`).
    """

    def __init__(self, *, roles: Mapping[str, Iterable[str]] | None = None,
                 rules: DomainRules | str | Path | Sequence | None = None, **members: Iterable[str]):
        self.rules = load_rules(rules)
        check(self.rules)
        given = {**{k: tuple(v) for k, v in (roles or {}).items()}, **{k: tuple(v) for k, v in members.items()}}
        unknown = [r for r in given if r not in self.rules.roles]
        if unknown:
            raise DomainError(f"role {unknown[0]!r} is not declared in the domain (the roles: "
                              f"{', '.join(self.rules.roles) or 'none'}). To add it, declare it in a domain file "
                              f"of your own, 'role {unknown[0]}', and give that file beside the library's",
                              self.rules.source)
        self.roles = {r: tuple(dict.fromkeys(given.get(r, ()))) for r in self.rules.roles}
        self.known = {t: resolve(t) for t in (*self.rules.relation_targets.values(),
                                               *(f.observed_by for f in self.rules.fluents if f.observed_by),
                                               *(e.recognised_by for e in self.rules.events if e.recognised_by))}
        self._ground()

    def __getattr__(self, name: str):
        roles = self.__dict__.get("roles")
        if roles is not None and name in roles:
            return roles[name]
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def _ground(self) -> None:
        rules = self.rules

        def members(role: str) -> tuple:
            return self.roles.get(role, ())

        fluents: list[str] = []
        args_of: dict[str, list[tuple]] = {}
        observed: dict[str, list[str]] = {}
        for fs in rules.fluents:
            for combo in product(*(members(r) for r in fs.roles)):
                name = fluent(fs.head, *combo)
                fluents.append(name)
                args_of.setdefault(fs.head, []).append(combo)
                if fs.observed_by is not None:
                    observed.setdefault(fs.observed_by, []).append(name)
        declared = set(fluents)
        relation = {name: self.known[target] for name, target in rules.relation_targets.items()}

        def holds(conds, env: dict) -> bool:
            return all(env[c.args[0]] != env[c.args[1]] if c.name == "!=" else
                       bool(relation[c.name](*(env[a] for a in c.args))) for c in conds)

        def expand(ref, env: dict, line: int):
            scopes = [env] if ref.each is None else [{**env, ref.each[0]: o} for o in members(ref.each[1])]
            for scope in scopes:
                if not holds(ref.where, scope):
                    continue
                if "*" in ref.args:                       # every such fluent there is
                    for combo in args_of.get(ref.head, ()):
                        if all(a == "*" or scope[a] == g for a, g in zip(ref.args, combo)):
                            yield fluent(ref.head, *combo)
                    continue
                name = fluent(ref.head, *(scope[a] for a in ref.args))
                if name not in declared:
                    raise DomainError(f"{name} is not a fluent of this domain (its declaration does not "
                                      f"cover these objects)", rules.source, line)
                yield name

        unless: dict[str, tuple] = {}                    # "true unless ...": fluent -> the fluents it is the absence of
        for fs in rules.fluents:
            if fs.unless is not None:
                for combo in args_of.get(fs.head, ()):
                    unless[fluent(fs.head, *combo)] = tuple(expand(fs.unless, dict(zip(fs.params, combo)), fs.line))
        self.unless = unless

        events: list[Event] = []
        order: list[tuple] = []
        grounded: dict[str, list[tuple]] = {}            # event schema -> the arguments of its ground events
        first_roles = list(dict.fromkeys(es.roles[0] for es in rules.events if es.roles))
        for es in rules.events:
            for combo in product(*(members(r) for r in es.roles)):
                env = dict(zip(es.params, combo))
                if not holds(es.where, env):
                    continue
                facts = {k: frozenset(f for ref in getattr(es, k) for f in expand(ref, env, es.line))
                         for k in ("initiates", "terminates", "releases")}
                requires = frozenset((f, ref.value) for ref in es.requires for f in expand(ref, env, es.line))
                says = es.says.format(**{k: _pretty(v) for k, v in env.items()}) if es.says else None
                events.append(Event(ground_name(es.head, combo), requires, exogenous=es.exogenous,
                                    instruction=says, **facts))
                order.append(self._rank(es, combo, first_roles))
                grounded.setdefault(es.head, []).append(combo)
        # Object by object, then in the order of the blocks: the planner tries events in this order,
        # so among equally short plans it decides which is found first.
        events = [e for _, e in sorted(zip(order, events), key=lambda pair: pair[0])]
        self.events = {e.name: e for e in events}
        self.fluents = tuple(fluents)
        self.observed = {name: tuple(fs) for name, fs in observed.items()}       # observer -> its fluents
        self.recognised = {es.head: es.recognised_by for es in rules.events if es.recognised_by}
        self.grounded = {head: tuple(combos) for head, combos in grounded.items()}
        self.holding = tuple((f, arguments(f)[0]) for f in fluents if _head(f) == "holding")   # for TaskLayer.held

    def _rank(self, es, combo: tuple, first_roles: list) -> tuple:
        """Where a ground event goes: by its first argument (its role's place
        among the events' first roles, then the object's place in the role),
        then by block, then by the other arguments (kept in grounding order)."""
        if not combo:
            return (-1, 0, self.rules.events.index(es))
        role = es.roles[0]
        return (first_roles.index(role), self.roles[role].index(combo[0]), self.rules.events.index(es))

    def __getitem__(self, name: str) -> Event:
        return self.events[name]

    def templates(self) -> dict:
        """Predicate templates for the atoms the task layer reports, for a
        :class:`~lechef.world.predicates.Vocabulary`, with their polarity
        derived from the event calculus rather than declared by hand:

        * every fluent (``holding(x)``, ``on(x,y)``, ``handempty``, ...) is a
          **state** (``THROUGHOUT``): it persists until an event changes it;
        * ``pending_<event>`` (``pending_place(x,y)``: the event is the next
          step of the plan) is a state too: it lasts until the narrative
          changes. Only for planned events: an exogenous one is never pending;
        * ``happens_<event>`` (``happens_pick(x)``: the event was recognised at
          this step) is an **occurrence** (``SOMETIME``): it can fall between
          two samples, so the linter flags it where it must hold at every
          instant. Only for recognised events: one known by its effects is
          never seen happening.

        Values come from :meth:`TaskLayer.flags`.
        """
        state, occurrence = Flag.template(Polarity.THROUGHOUT), Flag.template(Polarity.SOMETIME)
        out = {_head(f): state for f in self.fluents}
        for name, e in self.events.items():
            if not e.exogenous:
                out["pending_" + _head(name)] = state
            if _head(name) in self.recognised:
                out["happens_" + _head(name)] = occurrence
        return out

    def objects(self) -> dict[str, set]:
        """The domain's objects tagged by role (``graspable``, ``surfaces``, and every other role the domain
        file declares), for a vocabulary's ``objects``: rules can then quantify, ``forall x in graspable: ...``."""
        out: dict[str, set] = {}
        for tag, members in self.roles.items():
            for o in members:
                out.setdefault(o, set()).add(tag)
        return out

    def initial(self, facts: Iterable[str] = ()) -> dict:
        """A complete state from the facts that are true: every other fluent is
        false (the closed world of the book's completion), except one the domain file declares
        ``true unless ...`` (``handempty: true unless holding(*)``: the hand is empty unless something is held)."""
        facts = set(facts)
        state = {f: f in facts for f in self.fluents}
        for f, others in self.unless.items():
            state[f] = not any(state[o] for o in others)
        return state

    def with_objects(self, objects: Mapping[str, Iterable[str]], rules=None) -> "Domain":
        """This domain with more objects (``{"box": ["graspable"]}``), and optionally read from other domain
        files: its own objects first, in their order, then the new ones."""
        roles = {r: list(members) for r, members in self.roles.items()}
        for name, tags in objects.items():
            for role in tags:
                roles.setdefault(role, []).append(name)
        return Domain(roles=roles, rules=self.rules if rules is None else rules)


# --- narrative ----------------------------------------------------------------

@dataclass
class Narrative:
    """What is known: initial facts, events with their times, observations.

    ``Happens(e, t)`` changes the fluents from ``t + 1`` on; an observation at
    ``t`` fixes the value at ``t``. :meth:`holds_at` is the book's ``HoldsAt``,
    three-valued: ``None`` when the fluent has been released and not seen since.
    """

    initially: dict
    happens: list = field(default_factory=list)        # (t, Event)
    observed: list = field(default_factory=list)       # (t, fluent, value)

    def state(self, t: int) -> dict:
        out = dict(self.initially)
        changes = sorted([(time + 1, 0, e) for time, e in self.happens] +
                         [(time, 1, (f, v)) for time, f, v in self.observed], key=lambda c: (c[0], c[1]))
        for time, kind, what in changes:
            if time > t:
                break
            if kind == 0:
                out = what.apply(out)
            else:
                out[what[0]] = what[1]
        return out

    def holds_at(self, f: str, t: int) -> bool | None:
        return self.state(t).get(f)

    def clipped(self, t1: int, f: str, t2: int) -> bool:
        """An event in ``[t1, t2)`` terminates or releases ``f``."""
        return any(t1 <= time < t2 and (f in e.terminates or f in e.releases) for time, e in self.happens)


# --- planning -----------------------------------------------------------------

def plan(state: State, goal: Iterable[Literal], domain: Domain, max_steps: int = 8) -> list[Event] | None:
    """The shortest sequence of planned events after which the goal holds, or
    ``None``. Unknown fluents count as false: nothing is planned on a guess."""
    goal = tuple(goal)
    start = frozenset(f for f, v in state.items() if v is True)
    actions = [e for e in domain.events.values() if not e.exogenous]

    def holds(s: frozenset, literals) -> bool:
        return all((f in s) is v for f, v in literals)

    if holds(start, goal):
        return []
    seen, queue = {start}, deque([(start, [])])
    while queue:
        s, path = queue.popleft()
        if len(path) >= max_steps:
            continue
        for e in actions:
            if not holds(s, e.preconditions):
                continue
            nxt = (s - e.terminates) | e.initiates
            if nxt in seen:
                continue
            if holds(nxt, goal):
                return path + [e]
            seen.add(nxt)
            queue.append((nxt, path + [e]))
    return None


# --- the task, and LIBERO's BDDL -----------------------------------------------

@dataclass(frozen=True)
class Problem:
    """A task: the goal, the initial facts, the domain. Made from its pieces (:meth:`of`: what a rules file's
    ``object`` and ``goal`` lines give) or read from a LIBERO BDDL file (:func:`parse_bddl`)."""

    goal: tuple
    facts: tuple
    domain: Domain
    language: str | None = None

    def initial(self) -> dict:
        return self.domain.initial(self.facts)

    @classmethod
    def of(cls, objects: Mapping[str, Iterable[str]], goal: Iterable = (), *, facts: Iterable[str] = (),
           language: str | None = None, rules=None) -> "Problem":
        """A task from its pieces, with no task file: the objects with their roles
        (``{"bowl": ["graspable"], "plate": ["surfaces"]}``) and, optionally, the goal (fluents that must hold,
        ``"on(bowl,plate)"``, or ``(fluent, False)`` for one that must not). With the objects alone, the task
        layer follows what is gripped and held; with a goal it also plans, so rules can name the next step
        (``pending_place(x, y)``) and advice applies. What a rules file states with ``object`` and ``goal``
        lines (:meth:`lechef.task.rulebook.Rulebook.load`), and what :func:`parse_bddl` reads from LIBERO's files."""
        by_role: dict[str, list[str]] = {}
        for name, roles in objects.items():
            for role in roles:
                by_role.setdefault(role, []).append(name)
        domain = Domain(roles=by_role, rules=rules)
        literals = []
        for g in goal:
            name, value = (g, True) if isinstance(g, str) else g
            name = name.replace(" ", "")
            if name not in domain.fluents:
                raise ValueError(f"goal {name}: no such fluent for these objects and roles (there are: "
                                 f"{', '.join(domain.fluents) or 'none'}); e.g. on(x,y) needs x graspable and y a surface")
            literals.append((name, bool(value)))
        return cls(tuple(literals), tuple(f for f in facts if f in domain.fluents), domain, language)


_BDDL = {"on": "on", "in": "inside", "open": "open", "turnon": "turned_on"}


def _sexprs(text: str, head: str) -> list[list[str]]:
    m = re.search(r"\(:" + head + r"\b(.*?)\n\s*\)\s*\n", text + "\n", re.S)
    return [a.split() for a in re.findall(r"\(([A-Za-z]+(?:\s+[A-Za-z0-9_]+)+)\)", m.group(1))] if m else []


def parse_bddl(text: str, *, rules=None) -> Problem:
    """Goal, initial facts and domain from the text of a LIBERO BDDL file.

    LIBERO states goals over ``On``, ``In``, ``Open``, ``Close`` and
    ``Turnon``; ``(Close x)`` is read as ``open(x)`` being false. The roles of
    the objects (graspable, surface, container, ...) are read off the goal.
    """
    def literal(parts: list[str]) -> Literal:
        head, args = parts[0].lower(), parts[1:]
        if head == "close":
            return fluent("open", *args), False
        if head not in _BDDL:
            raise ValueError(f"unknown BDDL predicate {parts[0]!r}")
        return fluent(_BDDL[head], *args), True

    goal_parts = [p for p in _sexprs(text, "goal") if p[0].lower() != "and"]
    goal = tuple(literal(p) for p in goal_parts)
    roles = {"graspable": [], "surfaces": [], "containers": [], "openable": [], "switches": []}
    for p in goal_parts:
        head = p[0].lower()
        if head == "on":
            roles["graspable"].append(p[1]); roles["surfaces"].append(p[2])
        elif head == "in":
            roles["graspable"].append(p[1]); roles["containers"].append(p[2])
        elif head in ("open", "close"):
            roles["openable"].append(p[1])
        elif head == "turnon":
            roles["switches"].append(p[1])
    domain = Domain(roles=roles, rules=rules)
    facts = tuple(f for f, v in (literal(p) for p in _sexprs(text, "init")) if v and f in domain.fluents)
    language = re.search(r"\(:language\s+(.*?)\)", text, re.S)
    return Problem(goal, facts, domain, language.group(1).strip() if language else None)


# --- sensing ------------------------------------------------------------------

class GripperSense:
    """What the fingers say, with no camera.

    ``"open"``, ``"holding"`` (at rest and kept apart by something) or
    ``"empty"`` (at rest and met), and ``None`` while they move. The defaults
    come from LIBERO recordings of SmolVLA: a held bowl leaves an
    opening of 0.045 to 0.17, closed on nothing 0.012. For another gripper, give them in the settings file:
    ``gripper: empty_below 0.03, open_above 0.5, rest 0.01, window 5, reach 5cm`` (``reach`` is the task
    layer's; :func:`lechef.task.rulebook.gripper_of`).
    """

    def __init__(self, empty_below: float = 0.03, open_above: float = 0.5, rest: float = 0.01, window: int = 5):
        self.empty_below, self.open_above, self.rest, self.window = empty_below, open_above, rest, window
        self.history: deque = deque(maxlen=window + 1)

    def reset(self) -> None:
        self.history.clear()

    def update(self, opening: float) -> str | None:
        self.history.append(opening)
        if opening > self.open_above:
            return "open"
        if len(self.history) <= self.window or abs(self.history[0] - opening) > self.rest:
            return None
        return "empty" if opening < self.empty_below else "holding"


# --- how things are known: the Python a domain file names ----------------------
#
# A domain file says how each fluent and event is known by naming Python, ``observed by package.module.name``
# and ``recognised by package.module.name``. There are two ways to write it.
#
# **The plain way**, for your own: one call per ground fluent or event, with the world and that fluent's or
# event's objects, by name.
#
#     def approaching(world, person) -> bool | None:      # fluent approaching(p) for p in people
#         ...                                             # True, False, or None: not seen at this step
#
#     def entered(world, person) -> bool:                 # exogenous event enter(p) for p in people
#         ...                                             # True: it happened since the last step
#
# ``world`` is the world state at this step (``world.object(name)``, ``world.robot``). An event is asked about
# only while its preconditions hold, so a recogniser need not check them. If the name is a **class**, the
# layer makes one instance of it at every reset and calls that: use it when the answer needs memory (the last
# positions, say). The instance is called as the functions above.
#
# **With the layer** (:func:`with_layer`), for what must read what the layer believes or do one piece of
# work for several fluents: a recogniser is called once per step as
# ``f(layer, world, fingers, doubts, candidates)`` (``candidates``: the arguments of every ground event of
# its schema) and returns the arguments of the event it recognised (``("bowl",)``), or None; an observer once
# per step as ``f(layer, world, fluents)`` with the ground fluents the domain says it observes, and reports
# with ``layer._observe(fluent, value)``. The library's own are written this way, for SmolVLA in LIBERO with the
# fingers and bounding boxes: :mod:`lechef.task.recognisers` (events) and :mod:`lechef.task.observers` (fluents).
#
# A relation (``relation door_of(o, c): by package.module.name``) is a function of the objects' names.

def with_layer(f: Callable) -> Callable:
    """Mark a recogniser or an observer as called once per step with the task layer (see above)."""
    f.with_layer = True
    return f


def door_of(o: str, c: str) -> bool:
    """``door_of(o, c)``: ``c`` is behind door ``o``. LIBERO names a drawer after its cabinet: ``c`` is ``o``,
    or ``c``'s name begins with ``o_``."""
    return c == o or c.startswith(o + "_")


def arguments(name: str) -> tuple[str, ...]:
    """``on(bowl,plate)`` -> ``("bowl", "plate")``."""
    inside = name.partition("(")[2].rstrip(")")
    return tuple(inside.split(",")) if inside else ()


# --- the task layer -----------------------------------------------------------

@dataclass(frozen=True)
class Tracked:
    """What the task layer recognised at one control step (:meth:`TaskLayer.track`). The fluents themselves
    are the layer's ``state``; the whole history is its ``narrative``."""

    happened: tuple = ()           # events inferred at this step
    doubts: tuple = ()             # reasons an inference is uncertain


@dataclass(frozen=True)
class Planned:
    """What the task layer plans from what it believes (:meth:`TaskLayer.plan`)."""

    event: Event | None            # the pending planned event; None when done or when no plan exists
    plan: tuple                    # the whole plan, pending event first
    done: bool                     # the goal holds
    waiting: tuple = ()            # goal fluents that are unknown: no plan is made until they are seen

    @property
    def instruction(self) -> str | None:
        return self.event.instruction if self.event else None


class TaskLayer:
    """Follows a task: infers events from the world, keeps the fluents, plans.

    Two jobs, kept apart. :meth:`track` reads the world: it recognises events, observes fluents and
    updates ``state`` and ``narrative``. :meth:`plan` reads only ``state`` and the goal and says what
    comes next; a planner of another kind replaces it and nothing else. :meth:`step` runs both, once
    per control step with the current world state.
    Events are inferred by the recognisers the domain file names. With the
    library's domain, from the fingers and the end-effector position:

    * hand believed empty, fingers now ``"holding"``: ``pick(x)`` happened, for
      the graspable object nearest the end effector (a doubt is recorded when
      none is within ``reach`` of its bounding sphere);
    * believed ``holding(x)``, fingers ``"empty"``: ``slip(x)``;
    * believed ``holding(x)``, fingers ``"open"``: ``release(x)``.

    ``on`` and ``inside`` are observed from bounding boxes only when the
    object is **not held and at rest** (it moved less than ``rest_distance``
    over the last ``rest_window`` steps). A held object is on nothing: that is
    ``pick``'s effect, and a bowl being lowered onto a plate is not yet on it.
    After a release or a slip the object's place is unknown until it settles;
    while a goal fluent is unknown the layer waits (``Planned.waiting``) instead
    of planning on a guess, so a bowl in mid-fall is neither "placed" nor
    "to be picked up again". ``sensors`` adds observations that
    geometry cannot give (``open``, ``turned_on``): a function from the world
    state to fluent values.
    """

    def __init__(self, problem: Problem, *, sense: GripperSense | None = None, reach: float = 0.05,
                 sensors: Callable[[WorldState], Mapping[str, "bool | None"]] | None = None,
                 aliases: Mapping[str, str] | None = None, rest_distance: float = 0.005, rest_window: int = 5):
        self.problem, self.domain, self.goal = problem, problem.domain, problem.goal
        self.sense, self.reach, self.sensors = sense or GripperSense(), reach, sensors
        self.aliases = dict(aliases or {})        # fluent argument -> name in the world state
        self.rest_distance, self.rest_window = rest_distance, rest_window
        self.reset()

    def reset(self) -> None:
        self.sense.reset()
        self.narrative = Narrative(self.problem.initial())
        self.state = dict(self.narrative.initially)
        self.t = 0
        self._plan_key, self._plan = None, None
        self._tracks: dict = {}                   # recent positions of each object that can rest somewhere
        # The domain's Python for this episode: a class is made anew (it may remember), a function is itself.
        self._known = {t: (k() if isinstance(k, type) else k) for t, k in self.domain.known.items()}
        self.tracked: Tracked | None = None       # what the last call to track returned
        self.planned: Planned | None = None       # what the last call to plan returned
        self.fingers: str | None = None           # what the fingers said at the last step

    # what is believed
    @property
    def held(self) -> str | None:
        return next((x for f, x in self.domain.holding if self.state.get(f)), None)

    def flags(self) -> dict:
        """What the layer believes, as flags for a :class:`~lechef.world.state.Snapshot`:
        every fluent (``None`` while released and not seen since),
        ``pending_<event>`` for every planned event (it is the next step of
        the plan) and ``happens_<event>`` for every recognised one (it was
        recognised at the last step). Declare them with :meth:`Domain.templates`."""
        out = dict(self.state)
        pending = self.planned.event.name if self.planned is not None and self.planned.event is not None else None
        happened = {e.name for e in self.tracked.happened} if self.tracked is not None else set()
        for name, e in self.domain.events.items():
            if not e.exogenous:
                out["pending_" + name] = name == pending
            if _head(name) in self.domain.recognised:
                out["happens_" + name] = name in happened
        return out

    def _object(self, world: WorldState, name: str) -> ObjectState | None:
        return world.object(self.aliases.get(name, name))

    def _happen(self, name: str, happened: list) -> None:
        event = self.domain[name]
        # It took place between the previous sample and this one, so its effects hold now.
        self.narrative.happens.append((self.t - 1, event))
        self.state = event.apply(self.state)
        happened.append(event)

    def _observe(self, f: str, value: bool) -> None:
        value = bool(value)                  # a NumPy boolean is not ``True``; fluents are compared by identity
        if self.state.get(f) is not value:
            self.narrative.observed.append((self.t, f, value))
            self.state[f] = value

    def step(self, world: WorldState) -> tuple[Tracked, Planned]:
        """One control step: :meth:`track` the world, then :meth:`plan` from what is now believed."""
        return self.track(world), self.plan()

    def track(self, world: WorldState) -> Tracked:
        """What happened and what is seen: the recognisers and the observers the domain names, applied to
        ``state`` and recorded in ``narrative``. Advances the layer's clock by one step."""
        happened: list[Event] = []
        doubts: list[str] = []
        fingers = self.sense.update(world.robot.gripper_opening)
        self.fingers = fingers
        for schema, name in self.domain.recognised.items():          # what happened: the recognisers
            known, candidates = self._known[name], self.domain.grounded.get(schema, ())
            if getattr(known, "with_layer", False):
                args = known(self, world, fingers, doubts, candidates)
                if args is not None:
                    self._happen(ground_name(schema, args), happened)
                continue
            for args in candidates:                                  # the plain way: asked of each event that can happen
                event = ground_name(schema, args)
                if self.domain[event].possible(self.state) and known(world, *args):
                    self._happen(event, happened)
        for name, fluents in self.domain.observed.items():           # what is seen: the observers
            known = self._known[name]
            if getattr(known, "with_layer", False):
                known(self, world, fluents)
                continue
            for f in fluents:                                        # the plain way: asked of each fluent
                value = known(world, *arguments(f))
                if value is not None:
                    self._observe(f, value)

        self.t += 1
        self.tracked = Tracked(tuple(happened), tuple(doubts))
        return self.tracked

    def plan(self) -> Planned:
        """What comes next, from ``state`` and the goal alone. While a goal fluent is unknown nothing is
        planned; the search runs again only when the state has changed."""
        waiting = tuple(f for f, _ in self.goal if self.state.get(f) is None)
        if waiting:
            self.planned = Planned(None, (), False, waiting)
            return self.planned
        key = tuple(sorted((f, v) for f, v in self.state.items()))
        if key != self._plan_key:            # replan only when the narrative changed the state
            self._plan_key, self._plan = key, plan(self.state, self.goal, self.domain)
        steps = tuple(self._plan or ())
        self.planned = Planned(steps[0] if steps else None, steps, self._plan == [])
        return self.planned
