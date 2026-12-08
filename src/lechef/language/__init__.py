"""The rule language: temporal-logic formulas, their text, and what they mean.

* :mod:`~lechef.language.formula`: what a formula is (``Atom``, ``And``, ``Always``, ``Rule``, ...), built by
  smart constructors that simplify and intern it;
* :mod:`~lechef.language.parser`: the text syntax (``G clear & F[0,40] over``, ``while c: b``);
* :mod:`~lechef.language.semantics`: truth over a trace, in three values;
* :mod:`~lechef.language.robustness`: the margin by which a formula holds, differentiable;
* :mod:`~lechef.language.progression`: what a formula still requires after each step (the monitor).

Its semantics is written out in ``rules/core/temporal_logic.txt`` and checked by ``tests/test_core.py``. Nothing
here knows about robots: predicates, the world and the task layer are the rest of the package.
"""
