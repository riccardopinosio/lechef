"""Quantitative semantics (robustness) on signal tensors, in PyTorch.

Each atom is a real-valued signal, positive where the atom holds; its value is
a margin ("how far inside"). Robustness extends margins to formulas: negation
flips the sign, ``&``/``G`` take the minimum, ``|``/``F`` the maximum, and
``U`` combines both. The sign of the robustness agrees with Boolean truth when
the atom margins are non-zero (for the exact semantics, ``smooth=None``).

Windows are clipped at the end of the signal exactly as in
:mod:`lechef.language.semantics`, so a window past the end gives ``+BIG`` under
``G`` and ``-BIG`` under ``F``/``U``.

``smooth`` replaces min/max by temperature-``smooth`` soft-min/soft-max
(log-sum-exp), which spreads gradients over all near-critical steps instead of
one. The soft versions over-approximate max and under-approximate min, so the
sign agreement only holds for the exact semantics.

**Bounds between samples.** A signal is known only at its samples. If an atom's
margin can change by at most ``band`` between two samples (``v_max * dt`` for
a distance), ``band=`` makes :func:`robustness` return a guaranteed **lower
bound** (or, with ``bound="upper"``, an upper bound) on the robustness of
every signal within ``band`` of the given one. Each atom is shifted against
the spec: down where it occurs positively, up under a negation. A positive
lower bound means the spec holds between the samples too.

**A signal that is only a prefix.** A predicted action chunk covers the next
second or two, not the rest of the task. ``future="best"`` gives the highest
robustness any continuation of the signal could still reach, ``future="worst"``
the lowest (together, the robust satisfaction interval of online monitoring).
A window that reaches past the end of the signal then counts as undetermined
instead of empty: under ``"best"`` an ``F`` that still has time left is not a
failure and a ``U`` only asks its left side to hold so far, while a ``G`` is
checked on the part that is inside. A negative ``"best"`` value means no
continuation can repair the prefix; this is the quantity guidance pushes up.
The bounds are computed operator by operator, so they are sound but not always
tight.

Atoms declared non-differentiable are detached. An *undeclared* atom whose
signal requires gradients is an error, not a silent detach.
"""

from __future__ import annotations

from typing import Literal, Mapping

import torch
from torch import Tensor

from .formula import Always, And, Atom, Const, Eventually, Formula, Not, Or, Rule, Until

__all__ = ["robustness", "BIG"]

BIG = 1e6
"""Stand-in for infinity: the robustness of ``true`` and of empty ``G`` windows."""


def robustness(
    f: Formula,
    signals: Mapping[str, Tensor],
    *,
    smooth: float | None = None,
    horizon: int | None = None,
    band: float | Mapping[str, float] = 0.0,
    bound: Literal["lower", "upper"] = "lower",
    future: Literal["best", "worst"] | None = None,
    steer: bool = False,
) -> Tensor:
    """Robustness of ``f`` at every step.

    ``signals`` maps atom names to tensors of shape ``(..., T)`` (leading batch
    dimensions are allowed and must broadcast). Returns a tensor ``(..., T)``;
    index ``[..., 0]`` is the robustness of the spec over the whole signal.
    ``horizon`` is only needed when ``f`` has no atoms. ``band`` is a margin
    per atom name (or one number for all). ``future`` treats the signal as
    a prefix of a longer one; ``None`` means the signal ends here. See the
    module docstring for both.

    ``steer`` chooses how a :class:`~lechef.language.formula.Rule` (``c => b``) is scored. ``False`` (the default): as the
    material conditional, ``max(-rho(c), rho(b))``; this is the value to report, monitor and check. ``True``: the
    reading a controller follows. The condition is read, never steered: no gradient flows through it, and where it
    holds the score is the body's alone,

        rho(c => b) = rho(b)                   where rho(c) > 0
                      max(-rho(c), rho(b))     elsewhere, rho(c) held constant

    Its sign is the material conditional's everywhere; its value differs only where the rule is violated, where the
    violation is measured by the body. (A blocked gradient under an exact ``max`` would not be enough: where the
    rule is violated and ``-rho(c) > rho(b)`` the ``max`` selects the blocked side and nothing reaches the body.)
    """
    if bound not in ("lower", "upper"):
        raise ValueError("bound must be 'lower' or 'upper'")
    if future not in (None, "best", "worst"):
        raise ValueError("future must be None, 'best' or 'worst'")
    if smooth is not None and smooth <= 0:
        raise ValueError("smooth must be positive")
    ref = next(iter(signals.values()), None)
    if ref is None and horizon is None:
        raise ValueError("no signals given; pass horizon")
    T = ref.shape[-1] if ref is not None else horizon
    fut = {None: 0, "best": 1, "worst": -1}[future]
    return _Robustness(signals, smooth, T, ref, band, steer).at(f, 1 if bound == "lower" else -1, fut)


class _Robustness:
    def __init__(self, signals, smooth, T, ref, band=0.0, steer=False):
        self.band = band
        self.steer = steer
        self.signals = signals
        self.smooth = smooth
        self.T = T
        self.ref = ref
        self.memo: dict[tuple[int, int, int], Tensor] = {}

    def full(self, value: float, like: Tensor | None = None) -> Tensor:
        like = self.ref if like is None else like
        if like is None:
            return torch.full((self.T,), value)
        return torch.full_like(like, value)

    def at(self, f: Formula, sign: int, fut: int = 0) -> Tensor:
        """``sign=+1`` computes the lower bound over the band, ``-1`` the upper.

        ``fut`` says how windows cut off by the end of the signal count: ``0``
        the signal ends there, ``+1`` the best continuation, ``-1`` the worst.
        Both flip under a negation.
        """
        r = self.memo.get((id(f), sign, fut))
        if r is None:
            r = self._at(f, sign, fut)
            self.memo[(id(f), sign, fut)] = r
        return r

    def band_of(self, name: str) -> float:
        if isinstance(self.band, Mapping):
            return self.band.get(name, 0.0)
        return self.band

    # min / max over a dimension, exact or soft
    def reduce_max(self, x: Tensor, dim: int = -1) -> Tensor:
        if self.smooth is None:
            return x.amax(dim)
        return self.smooth * torch.logsumexp(x / self.smooth, dim)

    def reduce_min(self, x: Tensor, dim: int = -1) -> Tensor:
        return -self.reduce_max(-x, dim)

    def running_min(self, x: Tensor) -> Tensor:
        """out[..., j] = min of x[..., :j+1]."""
        if self.smooth is None:
            return x.cummin(-1).values
        return -self.smooth * torch.logcumsumexp(-x / self.smooth, -1)

    def _at(self, f: Formula, sign: int, fut: int) -> Tensor:
        if isinstance(f, Const):
            return self.full(BIG if f.value else -BIG)
        if isinstance(f, Atom):
            try:
                s = self.signals[f.name]
            except KeyError:
                raise KeyError(f"no signal for atom {f.name!r}") from None
            if s.shape[-1] != self.T:
                raise ValueError(f"signal {f.name!r} has length {s.shape[-1]}, expected {self.T}")
            if not f.differentiable and s.requires_grad:
                if f.polarity is None:
                    raise ValueError(
                        f"atom {f.name!r} is undeclared but its signal requires gradients; "
                        "declare it differentiable, or detach the signal"
                    )
                s = s.detach()
            b = self.band_of(f.name)
            return s - sign * b if b else s
        if isinstance(f, Not):
            return -self.at(f.child, -sign, -fut)
        if isinstance(f, Rule):
            c = self.at(f.condition, -sign, -fut)           # the condition stands where a negation would put it
            body = self.at(f.body, sign, fut)
            c, body = torch.broadcast_tensors(c, body)
            if not self.steer:
                return self.reduce_max(torch.stack((-c, body), dim=-1))
            c = c.detach()                                  # read, never steered
            return torch.where(c > 0, body, torch.maximum(-c, body))
        if isinstance(f, (And, Or)):
            xs = torch.broadcast_tensors(*(self.at(c, sign, fut) for c in f.children))
            stacked = torch.stack(xs, dim=-1)
            return self.reduce_min(stacked) if isinstance(f, And) else self.reduce_max(stacked)
        if isinstance(f, (Always, Eventually)):
            return self.window(self.at(f.child, sign, fut), f.interval.lo, f.interval.hi,
                               minimum=isinstance(f, Always), fut=fut)
        if isinstance(f, Until):
            return self.until(self.at(f.left, sign, fut), self.at(f.right, sign, fut),
                              f.interval.lo, f.interval.hi, fut)
        raise TypeError(f"not a formula: {f!r}")

    def window(self, x: Tensor, lo: int, hi: int | None, *, minimum: bool, fut: int = 0) -> Tensor:
        """out[t] = min/max of x[t+lo .. t+hi]; steps past the end are padded.

        The padding is the value of an empty window when the signal ends there
        (``fut=0``), and otherwise the best or worst a continuation could do.
        """
        T = self.T
        empty = fut * BIG if fut else (BIG if minimum else -BIG)
        if hi is None:
            # Reach the end; with a continuation, always one step past it.
            hi = max(T if fut else T - 1, lo)
        width = hi - lo + 1
        tail = x[..., lo:] if lo < T else x[..., :0]
        pad = self.full(empty, x[..., :1]).expand(*x.shape[:-1], width + T)
        padded = torch.cat([tail, pad], dim=-1)[..., : T + width - 1]
        windows = padded.unfold(-1, width, 1)  # (..., T, width)
        return self.reduce_min(windows) if minimum else self.reduce_max(windows)

    def until(self, left: Tensor, right: Tensor, lo: int, hi: int | None, fut: int = 0) -> Tensor:
        """out[t] = max over s in [t+lo, t+hi] of min(right[s], min left[t..s-1]).

        With ``fut=+1`` a window that reaches past the end adds the candidate
        "``right`` comes later": ``left`` holds from ``t`` to the end.
        """
        T = self.T
        left, right = torch.broadcast_tensors(left, right)
        idx = torch.arange(T, device=left.device)
        offset = idx - idx.unsqueeze(-1)                      # [t, s] = s - t
        # run[..., t, j] = min left[t..j]
        grid = left.unsqueeze(-2).expand(*left.shape[:-1], T, T)
        run = self.running_min(torch.where(offset < 0, BIG, grid))
        # prefix[..., t, s] = min left[t..s-1], empty (BIG) at s = t
        prefix = torch.cat([torch.full_like(run[..., :1], BIG), run[..., :-1]], dim=-1)
        cand = self.reduce_min(torch.stack([right.unsqueeze(-2).expand_as(prefix), prefix], -1))
        valid = offset >= lo
        if hi is not None:
            valid = valid & (offset <= hi)
        cand = torch.where(valid, cand, -BIG)
        if fut > 0:
            cut = torch.ones_like(idx, dtype=torch.bool) if hi is None else idx + hi > T - 1
            later = torch.where(cut, run[..., -1], -BIG)      # min left[t..T-1]
            cand = torch.cat([cand, later.unsqueeze(-1)], dim=-1)
        return self.reduce_max(cand)
