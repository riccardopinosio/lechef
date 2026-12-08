"""What the robot sees, and what a rule can say about it.

* :mod:`~lechef.world.state`: the world at one step (``Snapshot``, ``RobotState``, ``ObjectState``) and where it comes from;
* :mod:`~lechef.world.sim`: the world read from a MuJoCo / robosuite simulator;
* :mod:`~lechef.world.predicates`: the atoms of a rule (``clear_of``, ``speed_limit``, ``within_reach``, ...) and the
  vocabulary that holds them;
* :mod:`~lechef.world.advice`: the advice's predicates (``funnel``, ``over``, ``approach``) and how an advice block
  is grounded for a task.
"""
