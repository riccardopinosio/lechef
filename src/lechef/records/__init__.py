"""Records of a run, and what is fitted from them.

* :mod:`~lechef.records.trace`: what every layer computed at each step, written to a file;
* :mod:`~lechef.records.summary`: a trace read rule by rule;
* :mod:`~lechef.records.viewer`: ``lechef-view``, the summary and a replay in the browser;
* :mod:`~lechef.records.fit`: ``lechef-fit-advice``, the advice's numbers from episodes of a policy running alone;
* :mod:`~lechef.records.calibration`: ``lechef-calibrate``, the rollout's scale from recorded steps.
"""
