"""A trace of everything a guided policy computes, one record per control step.

    guided = wrap(policy, rules, vocab, rollout, world, layer=TaskLayer(problem))
    guided.start_trace("episode.trace.jsonl.gz", task=2, episode=0)
    ...                                   # the episode: guided.select_action(batch) per step
    guided.stop_trace(success=True)

    python -m lechef.records.viewer episode.trace.jsonl.gz      # look at it

The trace only reads. Nothing it does changes an action: it scores chunks
the sampler has already produced, with the same objective guidance uses, and
the policy's own chunk (``counterfactual``) is sampled from the same noise
by the policy's own integrator, outside the guided path.

The file is JSON lines (gzipped when the name ends in ``.gz``), in order:

* ``header``: the rules as a tree of formula nodes (each node's ``id`` is
  used by the summary), the atoms with their kind and polarity, the options,
  the task layer's domain, the levels report, and ``meta`` from the caller;
  ``top``: the rules one by one (the conjuncts of the whole), each with its
  node, whether it is a constraint or advice, and, when the rules came from a
  file, the line as written and the comment above it.
* ``formula``: a formula met for the first time (a monitor remainder, a
  routed clause), with its id and its atoms. Records refer to formulas by id:
  the monitor revisits the same remainders, and hash-consing makes them the
  same object.
* ``step``, one per control step:

  - ``world``: the hand (position, commanded opening, velocity) and every
    object (centre, half-sizes, confidence), as the step saw them;
  - ``layer``: the task layer, when there is one: what the fingers say,
    the events inferred at this step, doubts, the fluents, the plan and its
    pending event;
  - ``atoms``: every atom of the rules: its value as the monitor read it
    (``true``, ``false``, ``null`` = unknown) and its margin;
  - ``monitor``: the remainder before and after this step, and whether the
    step broke the rules (the monitor then restarts from the full rules);
  - ``routing``: each clause of the remainder, whether guidance takes it,
    and its goals;
  - ``sampler``: whether the policy sampled a chunk at this step and whether
    guidance ran; ``denoise``: per denoising step, the estimate before and
    after its repair, each as a predicted path with every guidance clause's
    margin; ``final``: the chunk that came out; ``policy``: the chunk the
    policy samples from the same noise without guidance (counterfactual);
    ``refused``: when the shield refused the first chunk, each clause's
    lowest value along the step it refused (``stats["shield"]`` says what
    it did next);
  - ``commanded``: the margin of every atom that follows the arm (but for
    one that judges a chunk as a whole, such as ``approach``), on the
    step the returned action asks for (from the hand now to where the
    rollout predicts it after the chunk's first action). ``atoms`` is what
    was measured, ``commanded`` what was asked for: an arm does not do
    exactly what it is told, and a rule kept on every commanded step can
    read as broken in the measurements (a speed limit, by the arm's own
    carry). ``null`` when no chunk was sampled at this step;
  - ``action``: what the wrapper returned; ``notes``: what the caller added
    with :meth:`Trace.note` (the environment's action, the step's outcome).

* ``last``: the world after the last action (as ``world`` in a step, with the
  atoms' margins there), when the caller gives it at the end
  (``stop_trace(last=snapshot)``): a step's ``world`` is what the policy saw
  *before* its action, so without this the outcome of the last action is not in
  the file.
* ``summary``: for every node of the rules and every step, its truth over the
  whole episode (finite-trace semantics, with the future known: ``T``, ``F``,
  ``U``), plus ``final`` from the caller.

Margins are in the unit of the predicate (metres for distances); clause
margins are measured as guidance measures them, against its target margin.

:mod:`lechef.records.summary` reads a trace rule by rule: kept or broken, as
measured and as commanded, and where guidance and the shield acted.

**A light trace** (``start_trace(path, detail="light")``) is for recording many
episodes: it leaves out what the sampler did inside a call (the estimates at
each denoising step, the counterfactual chunk, the chunks' paths and actions
beyond their first step) and keeps everything a score is computed from: the
world, the task layer, the atoms, the monitor, what guidance and the shield did,
the commanded step and the action. About a tenth of the size, and it costs no
extra sampling pass.

Version 2 added ``top``, a formula's ``atoms``, ``commanded`` and ``refused``;
version 3 the light detail, ``last``, the arm's limits in ``world`` and each
object's footprint. Earlier versions are still read, with less to say.
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from ..enforcement.guidance import ChunkLoss, objective
from ..language.semantics import Verdict, _Evaluator
from ..language.formula import Always, And, Atom, Const, Eventually, Formula, Not, Or, Rule, Until, atoms_of

__all__ = ["Trace", "spec_tree", "load_trace"]

VERSION = 3
DECIMALS = 6


def _r(x: Any) -> Any:
    """JSON-ready, floats rounded to ``DECIMALS`` (a micrometre for positions)."""
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return 1e9 if x > 0 else -1e9
        return round(x, DECIMALS)
    if isinstance(x, torch.Tensor):
        return _r(x.detach().to("cpu", torch.float64).tolist())
    if hasattr(x, "tolist"):                    # NumPy arrays and scalars
        return _r(x.tolist())
    if isinstance(x, dict):
        return {str(k): _r(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    return str(x)


def spec_tree(spec: Formula) -> tuple[dict, list[Formula]]:
    """The rules as nodes: ``{"root": id, "nodes": [...]}``, and the formula of
    each node by id. A subformula shared by two parents (hash-consing) is one node."""
    ids: dict[int, int] = {}
    order: list[Formula] = []
    nodes: list[dict] = []

    def visit(f: Formula) -> int:
        if id(f) in ids:
            return ids[id(f)]
        if isinstance(f, (And, Or)):
            kids = [visit(c) for c in f.children]
        elif isinstance(f, (Not, Always, Eventually)):
            kids = [visit(f.child)]
        elif isinstance(f, Until):
            kids = [visit(f.left), visit(f.right)]
        elif isinstance(f, Rule):
            kids = [visit(f.condition), visit(f.body)]
        else:
            kids = []
        i = len(order)
        ids[id(f)] = i
        order.append(f)
        node = {"id": i, "op": _op(f), "text": str(f), "children": kids}
        if isinstance(f, (Always, Eventually, Until)):
            node["lo"], node["hi"] = f.interval.lo, f.interval.hi
        if isinstance(f, Atom):
            node["atom"] = f.name
        if isinstance(f, Const):
            node["value"] = f.value
        nodes.append(node)
        return i

    root = visit(spec)
    return {"root": root, "nodes": nodes}, order


def _op(f: Formula) -> str:
    return {Const: "const", Atom: "atom", Not: "not", And: "and", Or: "or", Always: "G",
            Eventually: "F", Until: "U", Rule: "rule"}[type(f)]


class Call:
    """What the sampler did in one policy call (filled by :class:`SamplerHook`)."""

    def __init__(self, scorer: ChunkLoss, counterfactual: bool, atoms: tuple[str, ...] = (), light: bool = False):
        self.scorer, self.counterfactual, self.atoms, self.light = scorer, counterfactual and not light, atoms, light
        self.commanded: dict | None = None
        self.refusal: dict | None = None
        self.called = False
        self.guided = False
        self.num_steps: int | None = None
        self.times: list[float] = []
        self.denoise: list[dict] = []
        self.final: dict | None = None
        self.policy: dict | None = None
        self.stats: dict = {}

    def score(self, actions: torch.Tensor, with_actions: bool = False) -> dict:
        """The predicted path of ``actions`` (``(..., horizon, action_dim)``) and
        every guidance clause's margin on it, as guidance computes them."""
        s = self.scorer
        with torch.no_grad():
            a = actions.detach().to("cpu", torch.float32)
            ee, gripper = s.rollout(a, s.world)
            obj = objective(s.routing, s.vocab, ee, gripper, s.world, smooth=s.smooth, margin=s.margin)
        first = (lambda t: t.reshape(-1, *t.shape[-2:])[0]) if ee.dim() > 2 else (lambda t: t)
        keep = 1 if self.light else None                    # a light trace keeps the first step of a chunk only
        with_actions = with_actions and not self.light
        out = {"path": _r(first(ee)[:keep]), "gripper": _r(gripper.reshape(-1, gripper.shape[-1])[0][:keep]),
               "value": _r(float(obj.value.flatten()[0])), "loss": _r(float(obj.loss.flatten()[0])),
               "margins": {f: _r(float(v.flatten()[0])) for f, v in obj.margins.items()},
               "blocked": list(obj.blocked), "skipped": list(obj.skipped)}
        if with_actions:
            out["actions"] = _r(a.reshape(-1, *a.shape[-2:])[0])
        return out

    def asked(self, actions: torch.Tensor) -> dict:
        """The margin of every atom that follows the arm on the step the first of ``actions`` asks for, from the
        hand now to where the rollout predicts it next (``None`` where the atom has no value in this world)."""
        s = self.scorer
        out: dict = {}
        with torch.no_grad():
            a = actions.detach().to("cpu", torch.float32)
            ee, gripper = s.rollout(a[..., :1, :], s.world)
            for name in self.atoms:
                predicate = s.vocab[name]
                if predicate.kind != "arm" or predicate.whole_chunk:        # no reading for one step
                    continue
                try:
                    out[name] = _r(float(predicate.margin_tensor(ee, gripper, s.world).flatten()[0]))
                except Exception:                           # not perceived, or an object the world lacks now
                    out[name] = None
        return out

    def refused(self, shield) -> None:
        """The shield refused the chunk it was first given: each clause's lowest value along the step."""
        self.refusal = dict(shield.last.get("clauses") or {})

    def repaired(self, before: torch.Tensor, after: torch.Tensor) -> None:
        if self.light:
            return
        t = self.times[len(self.denoise)] if len(self.denoise) < len(self.times) else None
        self.denoise.append({"t": t, "changed": after is not before,
                             "before": self.score(before), "after": self.score(after)})

    def finished(self, hook, chunk: torch.Tensor, guided: bool, policy_chunk: torch.Tensor | None = None) -> None:
        self.called, self.guided = True, guided
        self.final = self.score(hook.head(chunk), with_actions=True)
        self.commanded = self.asked(hook.head(chunk))
        if policy_chunk is not None:
            self.policy = self.score(hook.head(policy_chunk), with_actions=True)
        self.stats = dict(hook.stats)

    def flow_times(self, num_steps: int | None, start: float) -> None:
        self.num_steps = num_steps
        if num_steps is None:
            return
        self.times = [1.0 - i / num_steps for i in range(num_steps) if 1.0 - i / num_steps <= start]


class Trace:
    """Writes a trace file for one episode. Made by :meth:`GuidedPolicy.start_trace`."""

    def __init__(self, path: str | Path, guided, *, counterfactual: bool = True, detail: str = "full",
                 meta: dict | None = None):
        if detail not in ("full", "light"):
            raise ValueError(f"detail is 'full' or 'light', not {detail!r}")
        self.light = detail == "light"
        counterfactual = counterfactual and not self.light
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = gzip.open(self.path, "wt", encoding="utf-8") if self.path.suffix == ".gz" \
            else open(self.path, "w", encoding="utf-8")
        self.counterfactual = counterfactual
        self.spec = guided.rules
        self.tree, self.nodes = spec_tree(guided.rules)
        self.atom_names = sorted({a.name for a in atoms_of(guided.rules)})
        self.formula_ids: dict[int, int] = {}
        self.formulas: list[Formula] = []            # kept alive, so their ids stay unique
        self.observations: list[dict] = []
        self.pending: dict | None = None
        self.n = 0
        self._write(self._header(guided, meta or {}))

    # --- writing -------------------------------------------------------------

    def _write(self, record: dict) -> None:
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _flush_pending(self) -> None:
        if self.pending is not None:
            self._write(self.pending)
            self.pending = None

    def formula(self, f: Formula) -> int:
        """The id of ``f``, writing a ``formula`` record the first time it is seen."""
        i = self.formula_ids.get(id(f))
        if i is None:
            i = len(self.formulas)
            self.formula_ids[id(f)] = i
            self.formulas.append(f)
            self._write({"kind": "formula", "id": i, "text": str(f), "atoms": sorted(a.name for a in atoms_of(f))})
        return i

    def _header(self, guided, meta: dict) -> dict:
        vocab = guided.vocab
        atoms = []
        for name in self.atom_names:
            p = vocab[name]
            atoms.append({"name": name, "kind": p.kind, "predicate": type(p).__name__,
                          "polarity": getattr(getattr(p, "polarity", None), "name", None),
                          "unit": getattr(p, "unit", None)})
        layer = None
        if guided.layer is not None:
            d = guided.layer.domain
            layer = {"goal": [[f, v] for f, v in guided.layer.goal],
                     "events": sorted(d.events), "objects": _r(d.objects())}
        hook = guided.hook
        return {"kind": "header", "version": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
                "meta": _r(meta), "rules": str(guided.rules), "tree": self.tree, "top": self._top(guided), "atoms": atoms,
                "options": _r({**guided.options, "horizon": hook.horizon, "start": hook.start,
                               "enabled": guided.enabled, "counterfactual": self.counterfactual,
                               "detail": "light" if self.light else "full"}),
                "layer": layer, "report": guided.report()}

    def _top(self, guided) -> list[dict]:
        """The rules one by one: the conjuncts of the whole, each with its node, its rank, and how its file
        states it (when the rules came from one: a :class:`~lechef.task.rulebook.Rulebook`)."""
        conjuncts = lambda f: list(f.children) if isinstance(f, And) else [f]       # noqa: E731
        advice = set(conjuncts(guided.advice)) - set(conjuncts(guided.spec)) if guided.advice is not None else set()
        book = guided.__dict__.get("book")
        node = {id(f): i for i, f in enumerate(self.nodes)}
        out = []
        for f in conjuncts(guided.rules):
            written = book.stated(f) if book is not None else None
            out.append({"id": node[id(f)], "role": "advice" if f in advice else "constraint",
                        "source": written.text if written else None, "line": written.line if written else None,
                        "doc": (written.doc or None) if written else None,
                        "name": (written.name or None) if written else None})
        return out

    # --- one control step ----------------------------------------------------

    def call(self, scorer: ChunkLoss) -> Call:
        return Call(scorer, self.counterfactual, tuple(self.atom_names), self.light)

    def step(self, guided, snapshot, before: Formula, violated: bool, observation: dict,
             scorer: ChunkLoss, call: Call, action, seconds: float) -> None:
        self._flush_pending()
        obs = {n: observation.get(n) for n in self.atom_names}
        self.observations.append(obs)
        margins = guided.vocab.margins(snapshot, self.atom_names)
        record = {
            "kind": "step", "t": self.n, "time": _r(snapshot.timestamp), "seconds": _r(seconds),
            "world": self._world(snapshot),
            "layer": self._layer(guided),
            "atoms": {n: {"value": obs[n], "margin": _r(margins[n])} for n in self.atom_names},
            "monitor": {"before": self.formula(before), "after": self.formula(guided.monitor.state),
                        "violated": violated, "violations": guided.violations},
            "routing": [{"formula": self.formula(c.formula), "guidance": c.guidance,
                         "goals": [str(g) for g in c.goals]} for c in scorer.routing.clauses],
            "sampler": self._sampler(call),
            "commanded": call.commanded,
            "action": _r(action),
            "notes": {},
        }
        self.pending = record
        self.n += 1

    @staticmethod
    def _world(snapshot) -> dict:
        robot = snapshot.robot
        world = {"ee": _r(robot.ee_position), "opening": _r(robot.gripper_opening), "velocity": _r(robot.ee_velocity),
                 "objects": {n: {"position": _r(o.position), "extent": _r(o.extent), "confidence": _r(o.confidence),
                                 **({"footprint": _r(o.footprint)} if getattr(o, "footprint", None) is not None else {})}
                             for n, o in snapshot.objects.items()}}
        for name in ("torque_ratio", "joint_margin"):               # the arm's limits, when the world tracks them
            if getattr(robot, name, None) is not None:
                world[name] = _r(getattr(robot, name))
        return world

    def _layer(self, guided) -> dict | None:
        layer = guided.layer
        if layer is None:
            return None
        s, seen = layer.planned, layer.tracked
        return {"fingers": getattr(layer, "fingers", None), "fluents": dict(layer.state),
                "held": layer.held,
                "pending": s.event.name if s is not None and s.event is not None else None,
                "instruction": s.instruction if s is not None else None,
                "plan": [e.name for e in s.plan] if s is not None else [],
                "done": s.done if s is not None else False,
                "happened": [e.name for e in seen.happened] if seen is not None else [],
                "doubts": list(seen.doubts) if seen is not None else [],
                "waiting": list(s.waiting) if s is not None else []}

    def _sampler(self, call: Call) -> dict:
        if not call.called:
            return {"called": False}

        def ids(score: dict | None) -> dict | None:
            if score is None:
                return None
            out = dict(score)
            out["margins"] = {str(self.formula(f)): v for f, v in score["margins"].items()}
            out["blocked"] = [self.formula(f) for f in score["blocked"]]
            out["skipped"] = [self.formula(f) for f in score["skipped"]]
            return out

        return {"called": True, "guided": call.guided, "num_steps": call.num_steps,
                "denoise": [{"t": _r(d["t"]), "changed": d["changed"], "before": ids(d["before"]),
                             "after": ids(d["after"])} for d in call.denoise],
                "final": ids(call.final), "policy": ids(call.policy), "stats": _r(call.stats),
                "refused": None if call.refusal is None else
                {str(self.formula(f)): _r(v) for f, v in call.refusal.items()}}

    def note(self, **values) -> None:
        """Add ``values`` to the last step's record (e.g. the environment's
        action, or where the hand went), before the next step writes it."""
        if self.pending is None:
            raise RuntimeError("no step to note: call it after select_action")
        self.pending["notes"].update(_r(values))

    # --- the end -------------------------------------------------------------

    def close(self, last=None, vocab=None, **final) -> None:
        """Write the last step, the world after it (``last``, a snapshot, when given), the truth of every node
        of the rules at every step, and ``final``; close the file."""
        if self.file is None:
            return
        self._flush_pending()
        if last is not None:
            margins = {}
            for name in self.atom_names:
                try:
                    margins[name] = _r(vocab[name].margin(last)) if vocab is not None else None
                except Exception:                           # an atom that needs what a bare snapshot lacks
                    margins[name] = None
            self._write({"kind": "last", "time": _r(last.timestamp), "world": self._world(last), "margins": margins})
        evaluator = _Evaluator(self.observations)
        letter = {Verdict.TRUE: "T", Verdict.FALSE: "F", Verdict.UNKNOWN: "U"}
        truth = {}
        for i, f in enumerate(self.nodes):
            truth[str(i)] = "".join(letter[evaluator.at(f, t)] for t in range(len(self.observations)))
        self._write({"kind": "summary", "steps": self.n, "truth": truth, "final": _r(final)})
        self.file.close()
        self.file = None


def load_trace(path: str | Path) -> dict:
    """A trace file as ``{"header", "formulas", "formula_atoms", "steps", "last", "summary"}``."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out: dict = {"header": None, "formulas": {}, "formula_atoms": {}, "steps": [], "last": None, "summary": None}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            kind = rec["kind"]
            if kind == "header":
                out["header"] = rec
            elif kind == "formula":
                out["formulas"][rec["id"]] = rec["text"]
                out["formula_atoms"][rec["id"]] = rec.get("atoms")
            elif kind == "step":
                out["steps"].append(rec)
            elif kind == "last":
                out["last"] = rec
            elif kind == "summary":
                out["summary"] = rec
    return out
