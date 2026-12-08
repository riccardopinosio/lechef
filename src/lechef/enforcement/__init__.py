"""Making a policy keep the rules.

* :mod:`~lechef.enforcement.rollout`: from an action chunk to the motion it predicts;
* :mod:`~lechef.enforcement.guidance`: the objective a chunk is scored by, and its repair;
* :mod:`~lechef.enforcement.flow`: guided sampling of a flow-matching policy;
* :mod:`~lechef.enforcement.retime`: speed limits kept by walking the planned path more slowly;
* :mod:`~lechef.enforcement.shield`: the check on the action about to go out;
* :mod:`~lechef.enforcement.guided`: ``wrap`` and ``GuidedPolicy``, one control step from the world read to the action;
* :mod:`~lechef.enforcement.linter`: which layer can act on each rule, said before a run.
"""
