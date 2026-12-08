"""A keep-out zone around a frozen policy: SmolVLA in LIBERO, one episode under the rules of zone.txt.

    python examples/keep_out_zone/quickstart.py

Needs LeRobot with LIBERO (``pip install "lerobot[libero]"``), a GPU, and this package. The zone is a sphere in
the path the policy takes from the bowl to the plate; it is not in the scene, so the policy cannot see it.

To try something else, change a line:
    session.chef(HERE / "zone.txt", enabled=False)                     the policy alone, the rules only measured
    session.chef(HERE / "zone_slow_nearby.txt", shield=True)           also: slow within 15 cm of the zone
    session.chef(HERE / "zone_carry_slowly.txt", shield=True)          also: slow while something is held
    session.chef(HERE / "zone_with_advice.txt", shield=True)           the same, its advice written out to change
"""

from pathlib import Path

from lechef import view
from lechef.lerobot import libero

HERE = Path(__file__).resolve().parent

# The simulator and the policy, built as lerobot-eval builds them.
session = libero(policy="lerobot/smolvla_libero", suite="libero_spatial", task_id=6)

# The policy under the rules: constraints outrank advice, and the shield checks every action.
chef = session.chef(HERE / "zone.txt", shield=True)
print(chef.report())                         # for each rule: does guidance, the shield, the monitor reach it?

# One episode (the starting state and seed of the README's video), traced.
result = session.run(chef, state=8, seed=2000, trace="zone.trace.jsonl.gz")
print(result)
print(result.summary())                      # rule by rule: kept or broken, as commanded and as measured
session.close()

view("zone.trace.jsonl.gz")                  # replay it in the browser (ctrl-c to stop)
