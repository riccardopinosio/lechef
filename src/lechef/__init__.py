"""lechef: rules around a frozen robot policy at inference time.

* **the logic**: a small temporal logic with Boolean, three-valued and quantitative (robustness) semantics,
  formula progression for online monitoring, and a linter for sampling safety;
* **the world**: a world-state interface, and the predicates that give atoms their values from it;
* **the task layer**: roles, fluents and events on the event calculus (:mod:`lechef.task.layer`), read from text files
  (:mod:`lechef.task.configuration`, :class:`Rulebook`);
* **enforcement**: guided sampling of flow-matching policies and a shield on the action about to go out
  (:func:`wrap`);
* **the interface**: :class:`Session`, and LeRobot's policies and LIBERO (:mod:`lechef.lerobot`, needs LeRobot);
* **records and fitting**: traces, their summary and viewer (:func:`view`), rollout calibration
  (:mod:`lechef.records.calibration`) and the advice's numbers (:mod:`lechef.records.fit`).
"""

from .world.advice import Approach, Funnel, Over
from .enforcement.flow import guided_sample, repair
from .enforcement.guided import GuidedPolicy, SamplerHook, SamplerPatch, UncheckedActions, wrap
from .enforcement.guidance import ChunkLoss, Clause, Goal, Objective, Routing, objective, route
from .enforcement.linter import LintIssue, Reach, UnguidedClause, lint, reach, reach_report, refinement_safe
from .language.parser import ParseError, parse
from .world.predicates import (
    Above,
    CarriedClearOf,
    ClearOf,
    Flag,
    GripperClosed,
    NotPerceived,
    Predicate,
    SpeedLimit,
    Vocabulary,
    WithinReach,
    cylinder_sdf,
    default_margin,
)
from .language.progression import Automaton, Monitor, explore, finalize, progress, progress_all, verdict
from .language.robustness import BIG, robustness
from .enforcement.rollout import DeltaEE, Rollout
from .task.rulebook import Rulebook, load_domain
from .session import Result, Session
from .language.semantics import Verdict, evaluate, evaluate3
from .world.sim import SimWorldState
from .language.formula import (
    FALSE,
    TRUE,
    Formula,
    Interval,
    Polarity,
    F,
    G,
    U,
    always,
    and_,
    atom,
    atoms_of,
    eventually,
    ground_name,
    implies,
    rule,
    not_,
    or_,
    until,
)
from .world.state import ObjectState, RobotState, Snapshot, WithObjects, WorldState, sphere, within_limits


def view(trace, **options) -> None:
    """Look at a trace in the browser (:func:`lechef.records.viewer.view`)."""
    from .records.viewer import view as _view
    _view(trace, **options)


__version__ = "0.1.0"
