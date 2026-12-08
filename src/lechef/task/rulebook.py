"""From text files to what :func:`lechef.wrap` needs: a loader for a rules file.

    book = Rulebook.load("zone.txt", task=task, settings=["libero.txt", "calibration/smolvla_libero.txt"])
    chef = wrap(policy, book, rollout, world)          # the policy under the book's rules
    book = Rulebook.load("zone.txt", session)          # or: the task and the settings from a session

A session (:mod:`lechef.session`) does both lines for you: ``session.chef("zone.txt")``.

Three kinds of file, each saying one thing:

* **the domain** (``rules/domain.txt``, and any of your own beside it): which roles an object can have, which
  predicates exist with their arguments and the Python class behind each, and the fluents and events of the
  task layer (:func:`lechef.task.configuration.parse_domain`, :func:`load_domain`). Extending the library is a line there
  and the Python it names;
* **settings** (:func:`parse_settings`): the numbers that are the robot's or the policy's and not a rule's, one
  line per predicate, ``speed_limit: dt 0.05s``. A calibration file (the advice's fitted numbers) is one. One
  line is the task layer's and not a predicate's: ``gripper: empty_below 0.03, open_above 0.5, ...``, how the
  fingers are read (:func:`gripper_of`, :meth:`Rulebook.layer`);
* **a rules file** (:func:`lechef.task.configuration.parse_constraints`): regions, objects with their roles, named atoms,
  and the rules.

The logic itself (``G``, ``F``, ``U``, ``while``, the quantifiers) is fixed: the library is extended through
predicates, roles, fluents and events, not operators.

``python -m lechef.task.rulebook [DOMAIN ...]`` prints the roles and the predicates as tables.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..world.predicates import Predicate, Vocabulary
from .configuration import (KINDS, Declaration, DomainError, DomainRules, Written, _NAME, _number, _split, _strip_comment,
                    parse_constraints)
from ..language.formula import And, Formula
from ..world.state import ObjectState, WithObjects, sphere

__all__ = ["Declaration", "Rulebook", "load_domain", "parse_settings", "templates_of", "gripper_of", "describe",
           "KINDS", "GRIPPER"]

GRIPPER = "gripper"         # the settings line that is the task layer's: how the fingers are read
_GRIPPER_KEYS = ("empty_below", "open_above", "rest", "window", "reach")

_SETTING = re.compile(rf"({_NAME})\s*:\s*(.+)$")


def load_domain(*extra: str | Path, standard: bool = True) -> DomainRules:
    """The library's domain (``rules/domain.txt``), then every file of ``extra``, yours, which may use what
    the library's declares and add roles, predicates, fluents and events. A name declared in two files is an
    error: a rule must mean one thing. ``standard=False`` leaves the library's out."""
    from .layer import load_rules

    return load_rules(list(extra), standard=standard) if extra or not standard else load_rules()


def parse_settings(text: str, source: str = "<settings>") -> dict[str, dict[str, Any]]:
    """Read a settings file: per line, the numbers a predicate is built with besides a rule's arguments,
    ``speed_limit: dt 0.05s`` or ``within_reach: base -0.66 0.0`` (several numbers: a tuple). Lengths come back
    in metres, times in seconds. A calibration file (:func:`lechef.task.configuration.parse_calibration`) reads the same."""
    out: dict[str, dict[str, Any]] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        m = _SETTING.match(line)
        if not m:
            raise DomainError(f"expected 'predicate: key value, ...', found {line!r}", source, number)
        values = out.setdefault(m.group(1), {})
        for part in _split(m.group(2)):
            key, *numbers = part.split()
            try:
                parsed = tuple(_number(n) for n in numbers)
            except ValueError as e:
                raise DomainError(f"{m.group(1)}: {e}", source, number) from None
            if not parsed or not re.fullmatch(_NAME, key):
                raise DomainError(f"{m.group(1)}: expected 'key value', found {part.strip()!r}", source, number)
            values[key] = parsed[0] if len(parsed) == 1 else parsed
    return out


def _merged(settings) -> dict[str, dict[str, Any]]:
    if settings is None:
        return {}
    if isinstance(settings, Mapping):
        return {k: dict(v) for k, v in settings.items()}
    if isinstance(settings, (str, Path)):
        settings = [settings]
    out: dict[str, dict[str, Any]] = {}
    for s in settings:
        part = _merged(s) if isinstance(s, Mapping) else parse_settings(Path(s).read_text(), str(s))
        for name, values in part.items():
            out.setdefault(name, {}).update(values)
    return out


def gripper_of(settings) -> dict[str, Any]:
    """The ``gripper`` line of the settings, for the task layer: ``empty_below`` and ``open_above`` (where the
    fingers count as met and as open, on the opening's scale of 0 to 1), ``rest`` and ``window`` (at rest: the
    opening changed by at most ``rest`` over ``window`` steps), ``reach`` (how far from an object's surface a
    grasp is believed without a doubt; a length). Only the keys the settings give; the rest keep
    :class:`lechef.task.layer.GripperSense`'s and :class:`lechef.task.layer.TaskLayer`'s defaults."""
    given = dict(_merged(settings).get(GRIPPER, {}))
    unknown = sorted(set(given) - set(_GRIPPER_KEYS))
    if unknown:
        raise DomainError(f"{GRIPPER}: no setting {', '.join(unknown)} (it has {', '.join(_GRIPPER_KEYS)})", "<settings>")
    for key, value in given.items():
        if isinstance(value, tuple):
            raise DomainError(f"{GRIPPER}: {key} takes one number", "<settings>")
    if "window" in given:
        if given["window"] != int(given["window"]) or given["window"] < 1:
            raise DomainError(f"{GRIPPER}: window is a number of steps, a whole number from 1", "<settings>")
        given["window"] = int(given["window"])
    return given


def _task(parsed, given, domain: DomainRules, source: str):
    """The task a rules file is read for: the one given (a session's), the one the file states, or both.
    A role the file gives must be one the domain declares. Stated twice, they must agree: the same goal, and
    no object of the given task with other roles. **What the file adds is added**: an object the given task
    does not have, with its roles, takes part in the fluents and events of those roles like any other; and a
    domain of your own beside the library's is the domain the task is grounded in."""
    from .layer import Problem

    stated = {name: roles for name, roles in parsed.objects.items() if roles}
    for name, roles in stated.items():
        for role in roles:
            if role not in domain.roles:
                raise DomainError(f"object {name}: role {role!r} is not declared (the roles: "
                                  f"{', '.join(domain.roles) or 'none'}). To add it, declare it in a domain file "
                                  f"of your own, 'role {role}', and give that file with domain=", source)
    if given is None:
        if not stated and not parsed.goal:
            return None
        try:
            return Problem.of(stated, parsed.goal, rules=domain)
        except ValueError as e:
            raise DomainError(str(e), source) from None
    known = given.domain.objects()
    for name, roles in stated.items():
        if name in known and set(roles) != set(known[name]):
            raise DomainError(f"{name}: the file says {', '.join(roles)}; the task it is loaded for says "
                              f"{', '.join(sorted(known[name]))}", source)
    if parsed.goal and set(parsed.goal) != set(given.goal):
        show = lambda g: ", ".join(("" if v else "!") + f for f, v in g)        # noqa: E731
        raise DomainError(f"the file's goal ({show(parsed.goal)}) is not the goal of the task it is loaded for "
                          f"({show(given.goal)})", source)
    more = {name: roles for name, roles in stated.items() if name not in known}
    if not more and domain is given.domain.rules:
        return given
    return Problem(given.goal, given.facts, given.domain.with_objects(more, domain), given.language)


def _template(d: Declaration, settings: Mapping[str, Any]) -> Callable[..., Predicate]:
    target = d.resolve()
    accepted = inspect.signature(target).parameters
    open_ended = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values())
    for name in (*(n for n, _ in d.parameters), *settings):
        if name not in accepted and not open_ended:
            where = "argument" if any(name == n for n, _ in d.parameters) else "setting"
            raise DomainError(f"predicate {d.name}: {d.target} has no parameter {name!r} for the {where} of that name "
                              f"(it takes {', '.join(list(accepted)[1:])})", d.source, d.line)
    clash = sorted(set(settings) & {n for n, _ in d.parameters})
    if clash:
        raise DomainError(f"predicate {d.name}: {', '.join(clash)} is an argument of the rule, not a setting", d.source, d.line)

    def make(name: str, *args, **kwargs) -> Predicate:
        if kwargs or len(args) != len(d.parameters):
            raise ValueError(f"{d.signature} takes {len(d.parameters)} argument{'s' * (len(d.parameters) != 1)}, "
                             f"found {len(args) + len(kwargs)}")
        for i, ((parameter, kind), value) in enumerate(zip(d.parameters, args), 1):
            if (kind == "object") != isinstance(value, str):
                raise ValueError(f"{d.signature}: argument {i} ({parameter}) is {KINDS[kind]}, found {value!r}")
        try:
            return target(name, **{p: v for (p, _), v in zip(d.parameters, args)}, **settings)
        except TypeError as e:              # most often a number the class needs and no settings file gives
            raise ValueError(f"{d.signature}: {e}. If it is a setting, give it in a settings file: "
                             f"'{d.name}: <key> <value>'") from None

    make.declaration = d
    return make


def templates_of(declarations: Iterable[Declaration], settings=None) -> dict[str, Callable[..., Predicate]]:
    """A template per declared predicate, for :class:`~lechef.world.predicates.Vocabulary`: it checks the number
    and the kinds of a rule's arguments, and builds the class with them by name and with the predicate's settings.
    Settings for a predicate that is not declared are an error (a misspelt line would otherwise do nothing);
    the ``gripper`` line is the task layer's and is left to :func:`gripper_of`."""
    declarations = tuple(declarations)
    merged = _merged(settings)
    merged.pop(GRIPPER, None)
    unknown = sorted(set(merged) - {d.name for d in declarations})
    if unknown:
        raise DomainError(f"settings for {', '.join(unknown)}: no such predicate in the domain "
                          f"({', '.join(d.name for d in declarations)})", "<settings>")
    return {d.name: _template(d, merged.get(d.name, {})) for d in declarations}


def describe(declarations: Iterable[Declaration] | DomainRules) -> str:
    """The predicates as a Markdown table (for a README); given a whole domain, its roles first."""
    rows = []
    if isinstance(declarations, DomainRules):
        rows += ["| role | what it says |", "|---|---|"]
        rows += [f"| `{role}` | {doc} |" for role, doc in declarations.roles.items()] + [""]
        declarations = declarations.predicates
    rows += ["| predicate | what it says | class |", "|---|---|---|"]
    rows += [f"| `{d.signature}` | {d.doc} | `{d.target}` |" for d in declarations]
    return "\n".join(rows)


@dataclass
class Rulebook:
    """A rules file, read: what :func:`lechef.wrap` and the world need from it. Made by :meth:`load`.

    ``vocab``: the vocabulary (the domain's predicates, the file's named atoms, the task layer's atoms);
    ``constraints``: the file's rules; ``advice``: the advice grounded for the task, or ``None``;
    ``regions``: the file's regions as objects fixed in space (:meth:`around` adds them to a world);
    ``supplied``: the names the file declares with ``object NAME``, which the world must supply at run time
    (e.g. ``WithObjects(world, sphere("person", centre, radius))``, or a perception source of your own);
    ``task``: the task it was loaded for (a :class:`lechef.task.layer.Problem`), or ``None``;
    ``written``: for each rule (a conjunct of ``constraints`` or of ``advice``), how its file states it
    (:class:`lechef.task.configuration.Written`: the text, the line, the comment above it), for reports that name a rule
    to a reader (:meth:`stated`); ``gripper``: the settings' ``gripper`` line (:func:`gripper_of`), which
    :meth:`layer` gives to the task layer."""

    vocab: Vocabulary
    constraints: Formula
    advice: Formula | None = None
    regions: tuple[ObjectState, ...] = ()
    declarations: tuple[Declaration, ...] = ()
    source: str = "<rules>"
    supplied: tuple[str, ...] = ()
    task: Any = None
    written: dict = field(default_factory=dict, repr=False, compare=False)
    gripper: dict = field(default_factory=dict)

    def stated(self, rule: Formula) -> Written | None:
        """How the file states ``rule``, one of the conjuncts of the constraints or of the advice (a rule with
        ``forall`` is one line of the file and several conjuncts: each gives that line)."""
        return self.written.get(rule)

    def layer(self):
        """A task layer for the book's task (``None`` without one), reading the fingers as the settings'
        ``gripper`` line says. :func:`lechef.wrap` makes one with this when it is given none."""
        if self.task is None:
            return None
        from .layer import GripperSense, TaskLayer
        sense = {k: v for k, v in self.gripper.items() if k != "reach"}
        reach = {"reach": self.gripper["reach"]} if "reach" in self.gripper else {}
        return TaskLayer(self.task, sense=GripperSense(**sense), **reach)

    def around(self, world):
        """``world`` (anything with ``snapshot()``) with the file's regions added to every snapshot."""
        return WithObjects(world, *self.regions) if self.regions else world

    @classmethod
    def load(cls, rules: str | Path, setting=None, *, task=None, advice: bool = True,
             settings=None, domain: Sequence[str | Path] | str | Path | None = None, standard: bool = True,
             task_id: int | None = None, dt: float | None = None, v_max: float | None = None) -> "Rulebook":
        """Read ``rules`` (a path, or the text of a rules file).

        ``setting``: anything with a ``task`` and ``settings`` (a :class:`lechef.session.Session`); what is given
        by name below comes first. ``task`` (a :class:`lechef.task.layer.Problem`): the task, whose objects the rules may
        name and quantify over, and whose stages (``holding(x)``, ``pending_place(x, y)``) they may be switched
        by. **The file can state the task itself**, with ``object NAME: roles`` and ``goal: ...`` lines: the
        objects' roles alone give the stages that are observed (gripping, holding), a goal adds the plan's
        (``pending_...``) and the advice. A task given here and one stated in the file must agree; an object
        the file adds to a given task, with its roles, takes part in the task layer like the task's own.

        **Advice.** The domain carries the advice for its events (``advice for place(x, y): RULE`` in
        ``rules/domain.txt``, and in a domain file of your own for your events), used when the task has a goal.
        The rules file can carry advice beside its constraints, written the same way (see
        :func:`lechef.task.configuration.parse_constraints`). **For an event the rules file gives advice for, the file's
        replaces the domain's for that event**: write ``advice for place(x, y): ...`` and the library's place
        advice is not used, for the events you do not mention it still is. ``advice=False``: none of the
        domain's advice, only what the rules file writes itself. :meth:`GuidedPolicy.report
        <lechef.enforcement.guided.GuidedPolicy.report>` lists the advice in force.

        ``settings``: a settings file, several (later ones win, key by key), or
        a mapping ``{predicate: {key: value}}``. ``domain``: your own domain files, beside the library's
        (``standard=False`` leaves the library's out): more roles, predicates, fluents and events
        (``rules/domain.txt`` says how). By default the setting's (``session.domain``). ``task_id``: only for a
        file that gives a region one centre per task (``task N: x, y, z``: one file for several tasks). ``dt``
        and ``v_max``: as for :class:`~lechef.world.predicates.Vocabulary`.
        """
        if advice not in (True, False):
            raise TypeError(f"advice={advice!r}: advice is a switch, True or False. The advice itself is written in "
                            f"a domain file (domain=) or in the rules file")
        problem = task if task is not None else getattr(setting, "task", None)
        if settings is None:
            settings = getattr(setting, "settings", None)
        if domain is None:
            domain = getattr(setting, "domain", None) or ()
        if isinstance(rules, Path) or (isinstance(rules, str) and "\n" not in rules and Path(rules).is_file()):
            source, text = str(rules), Path(rules).read_text()
        else:
            source, text = "<rules>", str(rules)
        parsed = parse_constraints(text, source)
        extra = [domain] if isinstance(domain, (str, Path)) else list(domain)
        rules_of_domain = load_domain(*extra, standard=standard)
        problem = _task(parsed, problem, rules_of_domain, source)
        declarations = rules_of_domain.predicates
        templates = templates_of(declarations, settings)
        gripper = gripper_of(settings)
        named = []
        for name, (template, args) in parsed.atoms.items():
            if template not in templates:
                raise DomainError(f"{name}: unknown predicate {template!r} (the domain has "
                                  f"{', '.join(templates)})", source)
            try:
                named.append(templates[template](name, *args))
            except (ValueError, TypeError) as e:
                raise DomainError(f"{name}: {e}", source) from None
        try:
            regions = tuple(sphere(r.name, r.centre(task_id), r.radius) for r in parsed.regions.values())
        except KeyError:
            raise DomainError("a region has a centre per task ('task N: x, y, z'): give task_id=, or write "
                              "'centre: x, y, z'", source) from None
        objects: dict[str, Any] = {**{r.name: () for r in regions}, **parsed.objects}
        if problem is not None:
            layer = problem.domain.templates()
            both = sorted(set(layer) & set(templates))
            if both:
                raise DomainError(f"{', '.join(both)}: a predicate of the domain and an atom of its task layer", source)
            templates = {**layer, **templates}
            objects = {**objects, **{n: set(objects.get(n, ())) | set(r) for n, r in problem.domain.objects().items()}}
        vocab = Vocabulary(named, templates=templates, objects=objects, dt=dt, v_max=v_max)
        try:
            constraints = vocab.parse(parsed.rule)
        except (KeyError, ValueError) as e:
            raise DomainError(str(e.args[0]) if e.args else str(e), source) from None
        written: dict[Formula, Written] = {}
        for rule in parsed.rules:                            # formulas are interned: a rule parsed alone is the
            f = vocab.parse(rule.text)                       # same object as its conjunct in the whole
            for part in (f.children if isinstance(f, And) else (f,)):
                written.setdefault(part, rule)
        grounded = None
        if parsed.advice and problem is None:
            raise DomainError("the file gives advice, and advice is written for a task's events: state the task "
                              "in the file ('object NAME: roles', 'goal: ...') or give task=", source, parsed.advice[0].line)
        # The domain's own advice, for a task with a goal (advice is written over the plan's steps); the file's
        # advice for an event replaces the domain's for that event.
        given = rules_of_domain.advice if advice and problem is not None and problem.goal else ()
        own = {a.event for a in parsed.advice}
        blocks = [a for a in given if a.event not in own] + list(parsed.advice)
        if blocks:
            from ..world.advice import ground_advice
            advised: dict = {}
            try:
                grounded = ground_advice(blocks, problem.domain, vocab, advised)
            except (KeyError, ValueError) as e:
                raise DomainError(str(e.args[0]) if e.args else str(e), source) from None
            for part, (event, block) in advised.items():
                written.setdefault(part, Written(f"advice for {event}", block.line, block.doc))
        return cls(vocab, constraints, grounded, regions, declarations, source, tuple(parsed.objects), problem,
                   written, gripper)


def main(argv=None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Print a domain's roles and predicates as Markdown tables.")
    p.add_argument("domain", nargs="*", type=Path, help="your own domain files, beside the library's")
    p.add_argument("--no-standard", action="store_true", help="leave the library's domain out")
    args = p.parse_args(argv)
    print(describe(load_domain(*args.domain, standard=not args.no_standard)))


if __name__ == "__main__":
    main()
