"""A policy under rules: wrap a flow-matching policy so that every action it
selects is sampled with guidance.

    guided = wrap(policy, "G clear & G funnel", vocab, rollout, world)
    guided.reset()
    action = guided.select_action(batch)        # same call as the policy's own

Three pieces come from outside, each behind a small interface:

* **the policy adapter** (:class:`SamplerPatch`): puts a :class:`SamplerHook`
  in place of the policy's denoising loop. LeRobot's flow-matching policies
  (SmolVLA, pi0, pi0.5, GR00T) all call one shared Euler integrator from their
  modeling module, so one patch covers them: see
  :func:`lechef.lerobot.adapter_for`;
* **the rollout** (:class:`lechef.enforcement.rollout.Rollout`): action chunk to
  predicted hand path, e.g. :class:`~lechef.enforcement.rollout.DeltaEE` with a
  calibrated scale (:mod:`lechef.records.calibration`);
* **the world state**: anything with ``snapshot()``, e.g.
  :class:`~lechef.world.sim.SimWorldState`.

At each call the monitor is advanced on the current world state, the part of
the spec still owed is turned into a :class:`~lechef.enforcement.guidance.ChunkLoss`,
and the policy samples its chunk through :func:`~lechef.enforcement.flow.guided_sample`
with that loss's repair. When no clause needs guidance the policy's own sampler
runs, unchanged.

:meth:`GuidedPolicy.start_trace` records what every layer computed at each
control step (:mod:`lechef.records.trace`); the trace only reads.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Callable

import torch
from torch import Tensor

from .flow import guided_sample
from .guidance import ChunkLoss, route
from .linter import UnguidedClause, reach_report, unguided
from ..world.predicates import SpeedLimit, Vocabulary
from ..language.progression import Monitor
from .retime import speed_rules
from .shield import Shield
from ..language.formula import FALSE, Formula, and_, atoms_of
from ..world.state import Snapshot, within_limits

__all__ = ["SamplerHook", "SamplerPatch", "GuidedPolicy", "UncheckedActions", "wrap"]


class UncheckedActions(UserWarning):
    """The policy executes more than one action of each chunk: the shield checks only the first, and the
    rollout's error grows with every action executed without a new look at the world."""


class SamplerHook:
    """Stands in for a policy's Euler integrator (``euler_integrate(denoise_fn,
    noise, num_steps, **kwargs)``, LeRobot's signature).

    With ``loss`` unset or inactive it calls the original integrator, so the
    policy behaves exactly as before. Otherwise it samples with
    :func:`guided_sample`, repairing the first ``horizon`` actions of each
    estimate (the real ``action_dim`` columns of a padded chunk; the repair
    runs on the CPU in float32). ``stats`` describes the last call.

    With ``shield`` set (a :class:`~lechef.enforcement.shield.Shield`, per call), the
    chunk is checked after sampling: if its first action fails, it is drawn
    again from fresh noise, up to ``resamples`` times, and if none passes the
    arm holds. ``stats["shield"]``: 0 passed at once, k after k redraws, -1
    held, -3 slowed. Fresh noise comes from ``generator``, seeded by :meth:`reset`, so a
    run stays reproducible.

    ``slow`` (factors, e.g. ``(0.5, 0.25)``; none by default): before holding,
    the last drawn chunk's first step at each factor of its translation
    (:meth:`~lechef.enforcement.shield.Shield.slowed`), the first that passes going
    (``stats["slow"]`` the factor). A rule that only short steps keep (a speed
    limit under the policy's usual step) otherwise freezes a policy that keeps
    proposing longer ones in holds.
    """

    def __init__(self, original: Callable, action_dim: int, horizon: int = 15, start: float = 1.0,
                 check: bool = False, resamples: int = 3, slow: tuple[float, ...] = ()):
        self.original, self.action_dim, self.horizon, self.start = original, action_dim, horizon, start
        self.check, self.resamples, self.slow = check, resamples, tuple(slow)
        self.loss: ChunkLoss | None = None
        self.shield = None
        self.generator: torch.Generator | None = None
        self.stats: dict = {}
        self.recording = None               # a trace.Call while a traced policy call runs

    def reset(self, seed: int, device) -> None:
        """A noise generator of its own, so that drawing again leaves the policy's own noise untouched."""
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def fresh(self, noise: Tensor) -> Tensor:
        if self.generator is None or self.generator.device != noise.device:
            self.reset(0, noise.device)
        return torch.randn(noise.shape, generator=self.generator, device=noise.device, dtype=noise.dtype)

    def shielded(self, chunk: Tensor, draw: Callable[[Tensor], Tensor], noise: Tensor) -> Tensor:
        """The chunk, or a redrawn one, or a hold: what the shield lets through."""
        if self.shield is None:
            return chunk
        tries = 0
        while not self.shield.passes(self.head(chunk)):
            if tries == 0 and self.recording is not None:          # a trace keeps why the first chunk was refused
                self.recording.refused(self.shield)
            if tries == self.resamples:
                for factor in self.slow:
                    slowed = self.shield.slowed(self.head(chunk), factor)
                    if self.shield.passes(slowed):
                        out = chunk.clone()
                        out[..., : self.horizon, : self.action_dim] = slowed.to(out)
                        self.stats = {**self.stats, "shield": -3, "slow": factor}
                        return out
                held = chunk.clone()
                held[..., : self.horizon, : self.action_dim] = self.shield.hold(self.head(chunk)).to(held)
                self.stats = {**self.stats, "shield": -1}
                return held
            tries += 1
            chunk = draw(self.fresh(noise))
        self.stats = {**self.stats, "shield": tries}
        return chunk

    def head(self, chunk: Tensor) -> Tensor:
        return chunk[..., : self.horizon, : self.action_dim].detach().to("cpu", torch.float32)

    def fix(self, estimate: Tensor) -> Tensor:
        head = self.head(estimate).clone()
        fixed = self.loss.repair(head)
        if self.recording is not None:
            self.recording.repaired(head, fixed)
        if fixed is head:
            return estimate
        out = estimate.clone()
        out[..., : self.horizon, : self.action_dim] = fixed.to(out)
        return out

    def head_loss(self, chunk: Tensor) -> float:
        return float(self.loss(self.head(chunk)).max())

    def __call__(self, denoise_fn, noise, num_steps=None, **kwargs):
        record = self.recording
        if self.loss is None or not self.loss.active:
            self.stats = {"guided": False}
            chunk = self.original(denoise_fn, noise, num_steps, **kwargs)
            chunk = self.shielded(chunk, lambda n: self.original(denoise_fn, n, num_steps, **kwargs), noise)
            if record is not None:
                record.finished(self, chunk, guided=False)
            return chunk
        convention = kwargs.get("convention")
        if convention is not None and "ONE" not in str(convention).upper():
            raise NotImplementedError(f"guidance assumes noise at t = 1; the policy uses {convention}")
        if kwargs.get("rtc_enabled"):
            raise NotImplementedError("guidance with real-time chunking (RTC) is not supported")

        def velocity(x, t):
            return denoise_fn(x, torch.full((x.shape[0],), t, dtype=torch.float32, device=x.device))

        if self.check:                      # guided_sample without a fix must be the policy's own sampler
            gap = float((guided_sample(velocity, noise, None, num_steps=num_steps)
                         - self.original(denoise_fn, noise, num_steps, **kwargs)).abs().max())
            if gap >= 1e-4:
                raise AssertionError(f"guided_sample differs from the policy's sampler by {gap:.2e}")
            self.check = False
        draw = lambda n: self.sample(velocity, denoise_fn, n, num_steps)       # noqa: E731
        if record is None:
            return self.shielded(self.sample(velocity, denoise_fn, noise, num_steps), draw, noise)
        # Traced: the policy's own chunk from the same noise first (it reads only),
        # then the guided chunk exactly as untraced.
        own = self.original(denoise_fn, noise.clone(), num_steps, **kwargs) if record.counterfactual else None
        record.flow_times(num_steps, self.start)
        chunk = self.shielded(self.sample(velocity, denoise_fn, noise, num_steps), draw, noise)
        record.finished(self, chunk, guided=True, policy_chunk=own)
        return chunk

    def sample(self, velocity, denoise_fn, noise, num_steps) -> Tensor:
        """The guided chunk. Override to change how it is drawn (e.g. noise selection)."""
        begin = time.perf_counter()
        chunk = guided_sample(velocity, noise, self.fix, num_steps=num_steps, start=self.start)
        self.stats = {"guided": True, "loss_after": self.head_loss(chunk), "seconds": time.perf_counter() - begin}
        return chunk


class SamplerPatch:
    """A policy adapter that replaces ``module.<name>`` (the integrator the
    policy's ``sample_actions`` calls) with a hook, and restores it on
    :meth:`uninstall`. It affects every policy that uses that module; the hook
    passes calls through unchanged while it has no loss."""

    def __init__(self, module: Any, name: str = "euler_integrate", *, action_dim: int):
        self.module, self.name, self.action_dim = module, name, action_dim
        self.hook: SamplerHook | None = None

    def install(self, hook_type: type[SamplerHook] = SamplerHook, **options) -> SamplerHook:
        if self.hook is not None:
            return self.hook
        current = getattr(self.module, self.name)
        if isinstance(current, SamplerHook):
            raise RuntimeError(f"{self.module.__name__}.{self.name} already has a hook installed: another chef of this "
                               f"policy is still open. A policy runs under one chef at a time: close the other first "
                               f"(chef.close()), or close its session")
        self.hook = hook_type(current, self.action_dim, **options)
        setattr(self.module, self.name, self.hook)
        return self.hook

    def uninstall(self) -> None:
        if self.hook is not None:
            setattr(self.module, self.name, self.hook.original)
            self.hook = None


class GuidedPolicy:
    """A policy whose actions are sampled under ``spec``.

    ``world`` is a source with ``snapshot()``; or pass ``snapshot=`` to
    :meth:`select_action` each call (one world-state read per control step,
    shared with your own logging). Guidance options: ``horizon`` actions of
    each chunk are guided; ``repair_steps``, ``stiffness``, ``margin`` and
    ``smooth`` go to :class:`ChunkLoss`; guidance applies at flow times
    ``<= start``. ``enabled=False`` keeps the monitor running but samples
    unguided (the policy alone, the rules only measured). The constraints' speed limits
    are kept by retiming the predicted path, not by moving it
    (:mod:`lechef.enforcement.retime`); ``retime=False`` gives them to the gradient
    repair like every other rule. :meth:`report` says
    which speed limits are retimed.

    When the monitor finds the spec already broken it starts again from the
    full spec and counts it in ``violations``: guidance keeps enforcing what
    can still be kept. Other attributes are the wrapped policy's.

    ``layer`` (a :class:`~lechef.task.layer.TaskLayer`) follows the task: it is
    stepped once per call, before the monitor, and what it believes is added
    to the snapshot as flags, so rules can name stages of the task
    (``while holding(x) & pending_place(x, y): funnel(x, y)``; declare the
    atoms with the domain's ``templates()``). ``task`` is its last step.

    ``advice`` (a formula, or ``None``) ranks the rules: ``spec`` is then the
    constraints and ``advice`` the advice, each with its own monitor, and
    guidance repairs the constraints first (:class:`ChunkLoss` with
    ``advice``). ``rules`` is the two together; ``violations`` counts the
    constraints, ``advice_violations`` the advice. Without it every rule in
    ``spec`` counts the same.

    ``shield=True`` checks each sampled chunk's first action against ``spec``
    (the constraints, when ``advice`` is given separately) and redraws it, up
    to ``resamples`` times, or holds (:mod:`lechef.enforcement.shield`); the rollout
    must be able to hold. ``stats["shield"]`` says what happened.
    ``slow`` (a hook option, see :class:`SamplerHook`) tries the refused step
    shorter before holding. ``valid`` says whether the arm worked within its
    physical limits over the last control step (:func:`~lechef.world.state.within_limits`;
    ``None`` when the snapshot does not say), ``outside_limits`` counts the steps
    it did not: the shield's guarantee assumes it.

    On construction every clause that guidance cannot act on (no margin,
    switched by an event, a goal with no deadline) draws an
    :class:`~lechef.enforcement.linter.UnguidedClause` warning; :meth:`report`
    says which levels each rule reaches.

    **Actions executed per chunk.** The rules are kept on what is sampled, and
    a policy that executes several actions of a chunk before sampling again
    (``policy.config.n_action_steps``, LeRobot's name) runs the later ones
    without a new look at the world. More than ``horizon`` of them is refused
    when the rules are enforced: the actions past the horizon would be neither
    guided nor checked. More than one draws an :class:`UncheckedActions`
    warning: the shield checks only the first action of a chunk, and the
    rollout's prediction, good to millimetres over one action, is not over
    many. A LIBERO session (:func:`lechef.lerobot.libero`) sets it to one.

    :meth:`start_trace` writes what every layer computes at each call to a
    file, until :meth:`stop_trace` (:mod:`lechef.records.trace`). Tracing does
    not change an action.
    """

    def __init__(self, policy, spec: Formula, vocab: Vocabulary, rollout, world=None, *, adapter: SamplerPatch,
                 horizon: int = 15, repair_steps: int = 10, stiffness: float = 10.0, margin: float = 0.01,
                 smooth: float = 0.05, start: float = 1.0, enabled: bool = True, check: bool = False,
                 retime: bool = True, layer=None, advice: Formula | None = None, shield: bool = False, resamples: int = 3,
                 hook_type: type[SamplerHook] = SamplerHook, **hook_options):
        if shield and not hasattr(rollout, "hold"):
            raise ValueError("the shield needs a rollout that can hold the arm (DeltaEE.hold)")
        executed = getattr(getattr(policy, "config", None), "n_action_steps", None)
        if enabled and isinstance(executed, int) and executed > 1:
            if executed > horizon:
                raise ValueError(f"the policy executes {executed} actions of each chunk and the rules reach {horizon} "
                                 f"(horizon): the actions after that would be neither guided nor checked. Lower "
                                 f"policy.config.n_action_steps (a LIBERO session sets 1) or raise horizon")
            warnings.warn(f"the policy executes {executed} actions of each chunk before it samples again: "
                          + ("the shield checks only the first, and " if shield else "")
                          + "the predicted motion the rules are kept on is less accurate for the later ones. "
                          "A LIBERO session sets policy.config.n_action_steps = 1", UncheckedActions, stacklevel=3)
        self.valid, self.outside_limits = None, 0           # the arm within its physical limits (within_limits)
        self.policy, self.spec, self.vocab, self.rollout, self.world = policy, spec, vocab, rollout, world
        self.advice, self.shield = advice, shield
        self.rules = spec if advice is None else and_(spec, advice)
        self.adapter, self.enabled, self.layer = adapter, enabled, layer
        self.options = dict(steps=repair_steps, stiffness=stiffness, margin=margin, smooth=smooth, retime=retime)
        self.hook = adapter.install(hook_type, horizon=horizon, start=start, check=check, resamples=resamples,
                                    **hook_options)
        for message in unguided(self.rules, vocab, horizon):
            warnings.warn(message, UnguidedClause, stacklevel=3)
        self.monitor = Monitor(spec)
        self.advice_monitor = Monitor(advice) if advice is not None else None
        self.violations = self.advice_violations = 0
        self.last_snapshot = None
        self.last_observation: dict = {}
        self.task = None
        self.tracer = None

    def start_trace(self, path, *, counterfactual: bool = True, detail: str = "full", **meta):
        """Record every call from now on to ``path`` (JSON lines; gzipped for
        ``.gz``), with ``meta`` in its header. ``counterfactual``: also sample
        the policy's own chunk from the same noise at every guided call (one
        more sampling pass per call). Ends any trace already running."""
        from ..records.trace import Trace

        self.stop_trace()
        self.tracer = Trace(path, self, counterfactual=counterfactual, detail=detail, meta=meta)
        return self.tracer

    def stop_trace(self, last=None, **final) -> None:
        """Close the trace, with ``final`` (e.g. the episode's outcome) in its summary. ``last``: the world after
        the last action (a snapshot), which no step of the trace has."""
        if self.tracer is not None:
            self.tracer.close(last, self.vocab, **final)
            self.tracer = None

    @property
    def stats(self) -> dict:
        return self.hook.stats

    def report(self) -> str:
        """Which levels each rule reaches: guidance, the shield, the monitor
        (:func:`~lechef.enforcement.linter.reach_report`)."""
        if not self.shield:
            text = reach_report(self.rules, self.vocab, self.hook.horizon)
        else:
            text = reach_report(self.spec, self.vocab, self.hook.horizon, checked=True)
            if self.advice is not None:
                text += "\n" + reach_report(self.advice, self.vocab, self.hook.horizon)
        return text + self._speed_report()

    def _speed_report(self) -> str:
        """Which repair each speed limit of the rules gets: retimed, or the gradient repair."""
        constraints = self.spec                                  # retiming is the constraints' (ChunkLoss)
        retimed = [(c, p) for clause in route(constraints, self.vocab, self.hook.horizon).clauses if clause.guidance
                   for c, p in speed_rules(clause.formula, self.vocab)] if self.options["retime"] else []
        names = {a.name for a in atoms_of(self.rules) if isinstance(self.vocab[a.name], SpeedLimit)}
        if not names:
            return ""
        lines = ["speed limits:"]
        for condition, limit in retimed:
            lines.append(f"  {limit.name}" + (f" under {condition}" if condition is not None else "")
                         + ": kept by retiming (the predicted path walked in shorter steps)")
        covered = {p.name for _, p in retimed}
        for name in sorted(names):
            where = "elsewhere in the rules" if name in covered else "everywhere"
            if name not in covered or self._outside_retiming(name):
                lines.append(f"  {name} {where}: the gradient repair (it may move the path to shorten a step)")
        return "\n" + "\n".join(lines)

    def _outside_retiming(self, name: str) -> bool:
        """Whether the speed limit ``name`` also occurs where retiming does not reach (a disjunction, ``F``, a
        bounded window, the advice)."""
        for clause in route(self.rules, self.vocab, self.hook.horizon).clauses:
            if name in {a.name for a in atoms_of(clause.formula)} and \
                    name not in {p.name for _, p in speed_rules(clause.formula, self.vocab)}:
                return True
        if self.advice is not None and name in {a.name for a in atoms_of(self.advice)}:
            return True
        return False

    def reset(self) -> None:
        self.policy.reset()
        self.monitor = Monitor(self.spec)
        self.advice_monitor = Monitor(self.advice) if self.advice is not None else None
        self.violations = self.advice_violations = 0
        self.task = None
        self.valid, self.outside_limits = None, 0
        if self.layer is not None:
            self.layer.reset()

    def observe(self, snapshot) -> None:
        """Advance the monitor by one control step."""
        self.last_observation = self.vocab.observe(snapshot)
        self.monitor.step(self.last_observation)
        if self.monitor.state is FALSE:
            self.violations += 1
            self.monitor = Monitor(self.spec)
        if self.advice_monitor is not None:
            self.advice_monitor.step(self.last_observation)
            if self.advice_monitor.state is FALSE:
                self.advice_violations += 1
                self.advice_monitor = Monitor(self.advice)

    def chunk_loss(self, snapshot) -> ChunkLoss:
        """The guidance loss for this call, from what the monitors still owe."""
        advice = self.advice_monitor.state if self.advice_monitor is not None else None
        return ChunkLoss(self.monitor.state, self.vocab, self.rollout, snapshot, self.hook.horizon,
                         advice=advice, **self.options)

    def select_action(self, batch, *, snapshot=None, **kwargs) -> Tensor:
        if snapshot is None:
            if self.world is None:
                raise ValueError("no world state: give `world` to the constructor or `snapshot=` here")
            snapshot = self.world.snapshot()
        if self.layer is not None:
            _, self.task = self.layer.step(snapshot)       # the layer's plan at this step (task.layer.Planned)
            snapshot = Snapshot(snapshot.timestamp, snapshot.robot, snapshot.objects,
                                {**snapshot.flags, **self.layer.flags()})
        self.last_snapshot = snapshot
        self.valid = within_limits(snapshot.robot)           # the last control step: did the arm work within its limits?
        if self.valid is False:
            self.outside_limits += 1
        before, violations = self.monitor.state, self.violations
        self.observe(snapshot)
        self.hook.loss = self.hook.shield = None
        if self.enabled:
            self.hook.loss = self.chunk_loss(snapshot)
            if self.shield:
                self.hook.shield = Shield(self.monitor.state, self.vocab, self.rollout, snapshot)
        if self.tracer is None:
            try:
                with torch.no_grad():
                    action = self.policy.select_action(batch, **kwargs)
            finally:
                self.hook.loss = self.hook.shield = None
            return action
        # Traced: the same call, with the hook recording what the sampler does. With
        # enabled=False the chunks are scored by a loss of their own, never given to the hook.
        scorer = self.hook.loss or self.chunk_loss(snapshot)
        call = self.tracer.call(scorer)
        self.hook.recording = call
        begin = time.perf_counter()
        try:
            with torch.no_grad():
                action = self.policy.select_action(batch, **kwargs)
        finally:
            self.hook.loss = self.hook.shield = None
            self.hook.recording = None
        self.tracer.step(self, snapshot, before, self.violations > violations, self.last_observation,
                         scorer, call, action, time.perf_counter() - begin)
        return action

    def close(self) -> None:
        """Restore the policy's own sampler."""
        self.adapter.uninstall()

    def __getattr__(self, name):
        return getattr(self.policy, name)


_UNSET: Any = object()


def wrap(policy, rules, vocab=None, rollout=None, world=None, *,
         adapter: SamplerPatch | None = None, advice: Any = _UNSET, **options) -> GuidedPolicy:
    """``policy`` under ``rules``: the policy as a chef runs it.

        chef = wrap(policy, book, rollout, world)                  # a Rulebook: its rules, vocabulary, advice, task
        chef = wrap(policy, "G clear", vocab, rollout, world)      # a formula, or text parsed with ``vocab``

    With a :class:`~lechef.task.rulebook.Rulebook` the constraints, the vocabulary and the advice are the book's,
    the task layer is built for the book's task (unless ``layer=`` is given), and the book's regions are added
    to ``world``; the book is kept as ``chef.book``. Otherwise ``rules`` are the constraints, and ``advice``
    (a formula or text) is outranked by them. The adapter is found from the policy's type when not given
    (LeRobot's flow-matching policies); ``options`` go to :class:`GuidedPolicy`."""
    from ..task.rulebook import Rulebook

    book = rules if isinstance(rules, Rulebook) else None
    if book is not None:
        if isinstance(vocab, Vocabulary):
            raise TypeError("wrap(policy, book, rollout, world): a rulebook brings its own vocabulary")
        if vocab is not None:                                # by position: wrap(policy, book, rollout[, world])
            if world is not None:
                raise TypeError("wrap(policy, book, rollout, world) takes no more positional arguments")
            rollout, world = vocab, rollout
        vocab, rules = book.vocab, book.constraints
        if advice is _UNSET:
            advice = book.advice
        if "layer" not in options and book.task is not None:
            options["layer"] = book.layer()                  # with the settings' gripper line
        if world is not None:
            world = book.around(world)
    if vocab is None or rollout is None:
        raise TypeError("wrap needs a vocabulary and a rollout: wrap(policy, rules, vocab, rollout) or wrap(policy, book, rollout)")
    if advice is _UNSET:
        advice = None
    if adapter is None:
        from ..lerobot import adapter_for
        adapter = adapter_for(policy)
    spec = vocab.parse(rules) if isinstance(rules, str) else rules
    if isinstance(advice, str):
        advice = vocab.parse(advice)
    chef = GuidedPolicy(policy, spec, vocab, rollout, world, adapter=adapter, advice=advice, **options)
    chef.book = book
    return chef
