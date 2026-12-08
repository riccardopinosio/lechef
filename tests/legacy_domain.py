"""The manipulation domain as it was hard-coded in ``Domain.__init__`` until
the rules became text, frozen here as the reference for the
migration test: the domain read from ``rules/domain.txt`` must equal it
event for event. Do not edit (but for a field ``Event`` no longer has).
"""

from lechef.task.layer import Event, _pretty, fluent
from lechef.language.formula import ground_name

HANDEMPTY = "handempty"


def legacy_domain(graspable=(), surfaces=(), containers=(), openable=(), switches=()):
    """``(events, fluents)``: the events by name, in their original order, and the fluents."""
    graspable, surfaces = tuple(dict.fromkeys(graspable)), tuple(dict.fromkeys(surfaces))
    containers, openable = tuple(dict.fromkeys(containers)), tuple(dict.fromkeys(openable))
    switches = tuple(dict.fromkeys(switches))
    events: list[Event] = []

    def add(schema, args, instruction, exogenous=False, **kw):
        events.append(Event(ground_name(schema, args), instruction=instruction or None,
                            exogenous=exogenous, **{k: frozenset(v) for k, v in kw.items()}))

    for x in graspable:
        where = [fluent("on", x, y) for y in surfaces] + [fluent("inside", x, c) for c in containers]
        held = fluent("holding", x)
        add("pick", (x,), f"pick up the {_pretty(x)}",
            preconditions={(HANDEMPTY, True)}, initiates={held}, terminates={HANDEMPTY, *where})
        for y in surfaces:
            if y != x:
                add("place", (x, y), f"place the {_pretty(x)} on the {_pretty(y)}",
                    preconditions={(held, True)}, initiates={fluent("on", x, y), HANDEMPTY}, terminates={held})
        for c in containers:
            doors = [(fluent("open", o), True) for o in openable if c == o or c.startswith(o + "_")]
            add("put_in", (x, c), f"put the {_pretty(x)} in the {_pretty(c)}",
                preconditions={(held, True), *doors}, initiates={fluent("inside", x, c), HANDEMPTY},
                terminates={held})
        add("release", (x,), "", preconditions={(held, True)}, initiates={HANDEMPTY}, terminates={held},
            releases=set(where), exogenous=True)
        add("slip", (x,), "", preconditions={(held, True)}, initiates={HANDEMPTY}, terminates={held},
            releases=set(where), exogenous=True)
    for o in openable:
        is_open = fluent("open", o)
        add("open", (o,), f"open the {_pretty(o)}",
            preconditions={(HANDEMPTY, True), (is_open, False)}, initiates={is_open})
        add("close", (o,), f"close the {_pretty(o)}",
            preconditions={(HANDEMPTY, True), (is_open, True)}, terminates={is_open})
    for s in switches:
        add("turn_on", (s,), f"turn on the {_pretty(s)}",
            preconditions={(HANDEMPTY, True), (fluent("turned_on", s), False)},
            initiates={fluent("turned_on", s)})
    fluents = tuple(dict.fromkeys(
        [HANDEMPTY] + [f for e in events for f in (*e.initiates, *e.terminates, *e.releases)]))
    return {e.name: e for e in events}, fluents
