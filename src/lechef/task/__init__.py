"""The task layer and the files it is written in.

* :mod:`~lechef.task.layer`: the event calculus (``Domain``, ``Problem``, the plan) and the ``TaskLayer``, which
  tracks what is true and plans what comes next;
* :mod:`~lechef.task.recognisers`, :mod:`~lechef.task.observers`: how the library's events and fluents are known
  from the world;
* :mod:`~lechef.task.configuration`: the readers for the text files (the domain, advice blocks, calibration, a
  rules file);
* :mod:`~lechef.task.rulebook`: settings files and ``Rulebook.load``, a rules file read for a task.
"""
