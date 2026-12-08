"""A trace read rule by rule: was each rule kept, and who kept it.

    from lechef.records.summary import summarize, summary_text
    print(summary_text("zone.trace.jsonl.gz"))

    lechef-view zone.trace.jsonl.gz --summary          # the same, from the command line

A trace (:mod:`lechef.records.trace`) records everything; this module answers the first
question a reader has. For every rule (a conjunct of the rules as run):

* **measured**: at which control steps the rule was broken in the world, as
  the monitor read it, and by how much at worst;
* **commanded**: the same for the motion that was asked for, the step the
  returned action commands as the rollout predicts it. The two differ, and the
  difference matters: an arm does not do exactly what it is told. A speed
  limit kept on every commanded step still reads as broken in the measurements
  on the steps where the arm carried a little further. The library promises
  the commanded motion; the measured one is the evidence of how well the arm
  follows;
* **guidance**: at how many steps the policy's own plan broke the rule and
  guidance changed it, and at how many the plan that came out still did;
* **shield**: at how many steps the shield refused the action because of it.

Step numbers: ``measured`` at step ``t`` is the world the policy saw at step
``t``; ``commanded`` at step ``t`` is the motion asked for there, whose outcome
is measured at ``t + 1``.

Only a rule of the form ``G body`` is read step by step (a ``while`` rule is
one); any other rule gets its verdict over the whole episode. The commanded
reading needs a body without temporal operators. Nothing here needs the
policy, the simulator or a GPU: it reads the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

__all__ = ["summarize", "summary_text", "runs"]

TEMPORAL = {"G", "F", "U"}
BIG = 1e5          # margins beyond this are a switch (a rule that does not apply), not a quantity


def runs(steps: list[int]) -> list[list[int]]:
    """Consecutive steps as ``[first, last]`` pairs: ``[3, 4, 5, 9]`` gives ``[[3, 5], [9, 9]]``."""
    out: list[list[int]] = []
    for t in steps:
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


class _Reading:
    """Truth and margin of the nodes of the rules at one step, from one source of atom values."""

    def __init__(self, nodes: list[dict], value: Callable[[str], bool | None], margin: Callable[[str], float | None]):
        self.nodes, self.value, self.atom_margin = nodes, value, margin

    def truth(self, i: int) -> bool | None:
        """Three-valued (Kleene); a rule ``c => b`` reads as the material conditional."""
        node = self.nodes[i]
        op, kids = node["op"], node["children"]
        if op == "const":
            return bool(node["value"])
        if op == "atom":
            return self.value(node["atom"])
        if op == "not":
            v = self.truth(kids[0])
            return None if v is None else not v
        if op in ("and", "or"):
            values = [self.truth(k) for k in kids]
            decisive = op == "or"
            if any(v is decisive for v in values):
                return decisive
            return None if any(v is None for v in values) else not decisive
        if op == "rule":
            c, b = self.truth(kids[0]), self.truth(kids[1])
            if c is False or b is True:
                return True
            return False if c is True and b is False else None
        raise ValueError(f"a temporal operator ({op}) has no value at one step")

    def margin(self, i: int) -> tuple[float, str] | None:
        """How far node ``i`` is from changing its truth, with the atom that decides it; ``None`` when that is
        not a quantity (a flag decides, or a rule that does not apply). For a rule ``c => b`` whose condition
        holds, the body's margin alone: the condition is read, it is not part of how much."""
        node = self.nodes[i]
        op, kids = node["op"], node["children"]
        if op == "atom":
            m = self.atom_margin(node["atom"])
            return None if m is None or abs(m) >= BIG else (m, node["atom"])
        if op == "not":
            m = self.margin(kids[0])
            return None if m is None else (-m[0], m[1])
        if op in ("and", "or"):
            neutral = op == "and"                # a child that is plainly true (and) or false (or) decides nothing
            found = []
            for k in kids:
                m = self.margin(k)
                if m is None:
                    if self.truth(k) is neutral:
                        continue
                    return None
                found.append(m)
            if not found:
                return None
            return min(found) if op == "and" else max(found)
        if op == "rule":
            return self.margin(kids[1]) if self.truth(kids[0]) is True else None
        return None


def _timeless(nodes: list[dict], i: int) -> bool:
    return nodes[i]["op"] not in TEMPORAL and all(_timeless(nodes, k) for k in nodes[i]["children"])


def _atoms(nodes: list[dict], i: int) -> set[str]:
    node = nodes[i]
    return {node["atom"]} if node["op"] == "atom" else set().union(*(_atoms(nodes, k) for k in node["children"]), set())


def _side(letters: str, margins: list, applies: int | None) -> dict:
    """One reading of a rule over the episode: ``letters`` per step (T, F, U, or - for no reading)."""
    broken = [t for t, v in enumerate(letters) if v == "F"]
    worst = min((m for t, m in enumerate(margins) if m is not None and letters[t] == "F"), default=None)
    judged = sum(v in "TF" for v in letters)
    verdict = "broken" if broken else "kept" if judged else "not judged"
    return {"verdict": verdict, "steps": letters, "broken": len(broken), "runs": runs(broken),
            "first": broken[0] if broken else None, "judged": judged, "unknown": letters.count("U"),
            "applies": applies, "worst": None if worst is None else {"margin": round(worst[0], 6), "atom": worst[1]}}


def summarize(trace: dict | str | Path) -> dict:
    """The rules of ``trace`` (a loaded trace, or a trace file) one by one.

    ``{"steps", "success", "guided", "shield", "rules": [...]}``; each rule: ``id`` (its node in the trace's
    tree), ``text`` (the formula), ``source`` / ``line`` / ``doc`` (as its file states it, when known),
    ``role`` (``"constraint"`` or ``"advice"``), ``stepwise`` (it is a ``G body``, read step by step),
    ``measured`` and ``commanded`` (``verdict``: kept, broken or not judged; ``steps``: a letter per step;
    ``broken``, ``runs``, ``first``; ``applies``: the steps a ``while`` rule's condition held on; ``worst``:
    the lowest margin on a broken step, with the atom it is of), ``guidance`` (``changed``: steps at which the
    policy's own plan broke the rule and guidance changed it; ``unrepaired``: steps at which the plan that
    came out still broke it; ``first``), ``shield`` (``refused``: steps at which the shield refused the
    action for this rule; ``first``), and ``first``: the step to look at first. A reading the trace cannot
    give is ``None``.
    """
    if not isinstance(trace, dict):
        from .trace import load_trace
        trace = load_trace(trace)
    header, steps, final = trace["header"], trace["steps"], trace["summary"] or {}
    truth = final.get("truth") or {}
    tree = header["tree"]
    nodes = tree["nodes"]
    root = nodes[tree["root"]]
    top = header.get("top") or [{"id": i} for i in (root["children"] if root["op"] == "and" else [root["id"]])]
    units = {a["name"]: a.get("unit") for a in header["atoms"]}
    formulas = {int(k): v for k, v in trace["formulas"].items()}
    formula_atoms = {int(k): v for k, v in (trace.get("formula_atoms") or {}).items()}
    n = len(steps)
    has_commanded = any(s.get("commanded") is not None for s in steps)

    # which rule a routed clause belongs to: the rule itself (G body progresses to itself), or else the only
    # rule that has all the clause's atoms
    text_of = {nodes[r["id"]]["text"]: r["id"] for r in top}
    atoms_of = {r["id"]: _atoms(nodes, r["id"]) for r in top}
    owner: dict[int, int | None] = {}

    def rule_of(clause: int) -> int | None:
        if clause not in owner:
            found = text_of.get(formulas.get(clause))
            if found is None and formula_atoms.get(clause):
                having = [i for i, atoms in atoms_of.items() if set(formula_atoms[clause]) <= atoms]
                found = having[0] if len(having) == 1 else None
            owner[clause] = found
        return owner[clause]

    guidance = {r["id"]: {"changed": [], "unrepaired": []} for r in top}
    refused: dict[int, list[int]] = {r["id"]: [] for r in top}
    shield = {"redrawn": [], "slowed": [], "held": []}
    guided_steps, shield_seen, attributed = 0, False, False
    for t, s in enumerate(steps):
        g = s["sampler"]
        if not g.get("called"):
            continue
        outcome = (g.get("stats") or {}).get("shield")
        if outcome is not None:
            shield_seen = True
            if outcome != 0:
                shield["held" if outcome == -1 else "slowed" if outcome == -3 else "redrawn"].append(t)
                lowest = {int(c): v for c, v in (g.get("refused") or {}).items() if v is not None}
                if lowest:
                    attributed = True
                    blamed = [c for c, v in lowest.items() if v < 0] or [min(lowest, key=lowest.get)]
                    for i in {rule_of(c) for c in blamed} - {None}:
                        refused[i].append(t)
        final_margins = {int(c): v for c, v in ((g.get("final") or {}).get("margins") or {}).items()}
        if not g.get("guided"):
            continue
        guided_steps += 1
        own = g.get("policy")
        if own is not None:
            before = {int(c): v for c, v in own["margins"].items()}
        else:                                   # no counterfactual: the estimates guidance was given to repair
            before = {}
            for d in g.get("denoise") or []:
                for c, v in d["before"]["margins"].items():
                    before[int(c)] = min(v, before.get(int(c), v))
        for c, v in before.items():
            i = rule_of(c)
            if i is not None and v is not None and v < 0:
                guidance[i]["changed"].append(t)
        for c, v in final_margins.items():
            i = rule_of(c)
            if i is not None and v is not None and v < 0:
                guidance[i]["unrepaired"].append(t)

    rules = []
    for r in top:
        node = nodes[r["id"]]
        stepwise = node["op"] == "G" and node.get("lo", 0) == 0 and node.get("hi") is None
        body = node["children"][0] if stepwise else node["id"]
        condition = nodes[body]["children"][0] if nodes[body]["op"] == "rule" else None
        entry: dict[str, Any] = {"id": r["id"], "text": node["text"], "source": r.get("source"), "line": r.get("line"),
                                 "doc": r.get("doc"), "name": r.get("name"), "role": r.get("role"), "stepwise": stepwise,
                                 "commanded": None, "guidance": None, "shield": None}
        letters = truth.get(str(body))
        if stepwise and letters is not None:
            margins, applies = [None] * n, None
            if _timeless(nodes, body):
                for t, s in enumerate(steps):
                    reading = _Reading(nodes, lambda a, s=s: s["atoms"][a]["value"], lambda a, s=s: s["atoms"][a]["margin"])
                    margins[t] = reading.margin(body) if letters[t] == "F" else None
                if condition is not None:
                    applies = truth[str(condition)].count("T")
            entry["measured"] = _side(letters, margins, applies)
            if has_commanded and _timeless(nodes, body):
                asked, margins, applies = [], [None] * n, 0 if condition is not None else None
                for t, s in enumerate(steps):
                    c = s.get("commanded")
                    if c is None:
                        asked.append("-")
                        continue
                    value = lambda a, s=s, c=c: (c[a] > 0) if c.get(a) is not None else s["atoms"][a]["value"]    # noqa: E731
                    margin = lambda a, s=s, c=c: c[a] if c.get(a) is not None else s["atoms"][a]["margin"]         # noqa: E731
                    reading = _Reading(nodes, value, margin)
                    v = reading.truth(body)
                    asked.append("U" if v is None else "T" if v else "F")
                    if v is False:
                        margins[t] = reading.margin(body)
                    if condition is not None and reading.truth(condition) is True:
                        applies += 1
                entry["commanded"] = _side("".join(asked), margins, applies)
        else:                                    # not G body: one verdict, over the whole episode
            whole = (truth.get(str(node["id"])) or "U")[:1] or "U"
            entry["measured"] = {"verdict": {"T": "kept", "F": "broken"}.get(whole, "not judged"), "steps": None,
                                 "broken": None, "runs": [], "first": None, "judged": None, "unknown": None,
                                 "applies": None, "worst": None}
        for side in ("measured", "commanded"):
            worst = (entry[side] or {}).get("worst")
            if worst is not None:
                worst["unit"] = units.get(worst["atom"])
        if guided_steps:
            g = guidance[r["id"]]
            entry["guidance"] = {"changed": len(g["changed"]), "unrepaired": len(g["unrepaired"]),
                                 "first": min(g["changed"] + g["unrepaired"], default=None),
                                 "runs": runs(sorted(set(g["changed"]) | set(g["unrepaired"])))}
        if shield_seen and (attributed or not any(shield.values())):
            entry["shield"] = {"refused": len(refused[r["id"]]), "first": min(refused[r["id"]], default=None),
                               "runs": runs(refused[r["id"]])}
        firsts = [entry["measured"]["first"], (entry["commanded"] or {}).get("first"),
                  (entry["shield"] or {}).get("first"), (entry["guidance"] or {}).get("first")]
        entry["first"] = next((t for t in firsts if t is not None), None)
        rules.append(entry)

    return {"steps": n, "success": (final.get("final") or {}).get("success"), "guided": guided_steps,
            "shield": None if not shield_seen else {k: len(v) for k, v in shield.items()} | {
                "first": min((t for v in shield.values() for t in v), default=None)},
            "rules": rules}


# --- as text ------------------------------------------------------------------------------------------------

def _amount(worst: dict | None) -> str:
    if worst is None:
        return ""
    if worst.get("unit") == "m":
        return f", by at most {abs(worst['margin']) * 100:.2f} cm"
    return f", lowest margin {worst['margin']:.4g} ({worst['atom']})"


def _where(side: dict) -> str:
    shown = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in side["runs"][:4])
    return shown + (", ..." if len(side["runs"]) > 4 else "")


def _steps(k: int) -> str:
    return f"{k} step{'s' * (k != 1)}"


def _reading(side: dict, total: int) -> str:
    scope = f"all {_steps(side['applies'])} it applied to" if side.get("applies") is not None else f"all {_steps(total)}"
    if side["steps"] is None:                               # one verdict over the episode
        return {"kept": "holds over the episode", "broken": "fails over the episode"}.get(side["verdict"], "not judged")
    if side["verdict"] == "kept":
        text = f"kept on {scope}"
        if side["applies"] == 0:
            text = "never applied"
        elif side["unknown"]:
            return f"not broken on any step it could be judged on ({side['judged']} of {side['judged'] + side['unknown']})"
    elif side["verdict"] == "broken":
        text = f"broken on {_steps(side['broken'])} ({_where(side)}){_amount(side['worst'])}"
        if side.get("applies") is not None:
            text += f"; it applied on {side['applies']}"
    else:
        return "not judged (its atoms have no value at a control step)"
    if side["unknown"]:
        text += f"; not judged on {side['unknown']}"
    return text


def summary_text(trace: dict | str | Path) -> str:
    """The summary as a few lines per rule, for a terminal."""
    s = trace if isinstance(trace, dict) and "rules" in trace and "header" not in trace else summarize(trace)
    head = f"{_steps(s['steps'])}"
    if s["success"] is not None:
        head = f"task {'done' if s['success'] else 'not done'} in " + head
    if s["shield"] is not None:
        acted = s["shield"]["redrawn"] + s["shield"]["slowed"] + s["shield"]["held"]
        head += "; the shield let every action through" if not acted else \
            (f"; the shield refused the action at {_steps(acted)} (redrawn {s['shield']['redrawn']}, "
             f"slowed {s['shield']['slowed']}, held {s['shield']['held']})")
    lines = [head]
    for r in s["rules"]:
        name = r["doc"] or r["source"] or r["text"]
        if r.get("name"):                                 # the name its file gives it: "constraint keep_out: ..."
            name = f"{r['name']}: {name}"
        tag = " [advice]" if r["role"] == "advice" else ""
        origin = f"   ({r['source']}, line {r['line']})" if r["doc"] and r["source"] else ""
        lines.append(f"\n{name}{tag}{origin}")
        measured, commanded = r["measured"], r["commanded"]
        if commanded is None:
            lines.append(f"    measured:  {_reading(measured, s['steps'])}")
        elif commanded["verdict"] == measured["verdict"] == "kept" and not measured["unknown"] and not commanded["unknown"]:
            lines.append(f"    {_reading(measured, s['steps'])}, as commanded and as measured")
        else:
            lines.append(f"    commanded: {_reading(commanded, s['steps'])}")
            lines.append(f"    measured:  {_reading(measured, s['steps'])}")
        notes = []
        if r["guidance"] and r["guidance"]["changed"]:
            notes.append(f"guidance changed the policy's plan for it at {_steps(r['guidance']['changed'])}")
        if r["guidance"] and r["guidance"]["unrepaired"]:
            notes.append(f"the plan still broke it at {_steps(r['guidance']['unrepaired'])}")
        if r["shield"] and r["shield"]["refused"]:
            notes.append(f"the shield refused an action for it at {_steps(r['shield']['refused'])}")
        if notes:
            lines.append("    " + "; ".join(notes))
    return "\n".join(lines)
