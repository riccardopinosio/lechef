import pytest

from lechef import ObjectState, RobotState, Snapshot
from lechef.task.layer import Domain, GripperSense, Narrative, TaskLayer, fluent, parse_bddl, plan
from lechef.task.observers import resting_on

SPATIAL = """
(define (problem LIBERO_Tabletop_Manipulation)
  (:language pick up the black bowl on the ramekin and place it on the plate)
  (:obj_of_interest
    akita_black_bowl_1
    plate_1
  )

  (:init
    (On akita_black_bowl_1 glazed_rim_porcelain_ramekin_1)
    (On plate_1 main_table_plate_region)
  )

  (:goal
    (And (On akita_black_bowl_1 plate_1))
  )

)
"""

CABINET = """
  (:init
    (On akita_black_bowl_1 kitchen_table_bowl_init_region)
  )

  (:goal
    (And (Close white_cabinet_1_bottom_region) (In akita_black_bowl_1 white_cabinet_1_bottom_region))
  )

)
"""

STOVE = """
  (:goal
    (And (Turnon flat_stove_1) (On moka_pot_1 flat_stove_1_cook_region))
  )

)
"""

BOWL, PLATE = "akita_black_bowl_1", "plate_1"


def names(steps):
    return [e.name for e in steps]


def test_bddl_goal_and_plan():
    p = parse_bddl(SPATIAL)
    assert p.goal == ((fluent("on", BOWL, PLATE), True),)
    assert p.language == "pick up the black bowl on the ramekin and place it on the plate"
    assert names(plan(p.initial(), p.goal, p.domain)) == [f"pick({BOWL})", f"place({BOWL},{PLATE})"]
    assert p.domain[f"pick({BOWL})"].instruction == "pick up the akita black bowl"


def test_a_closed_container_is_opened_first_and_closed_last():
    p = parse_bddl(CABINET)
    c = "white_cabinet_1_bottom_region"
    assert (fluent("open", c), False) in p.goal
    assert names(plan(p.initial(), p.goal, p.domain)) == [
        f"open({c})", f"pick({BOWL})", f"put_in({BOWL},{c})", f"close({c})"]


def test_two_goals_and_no_plan_on_a_guess():
    p = parse_bddl(STOVE)
    steps = names(plan(p.initial(), p.goal, p.domain))
    assert sorted(steps) == sorted(["turn_on(flat_stove_1)", "pick(moka_pot_1)",
                                    "place(moka_pot_1,flat_stove_1_cook_region)"])
    assert steps.index("pick(moka_pot_1)") < steps.index("place(moka_pot_1,flat_stove_1_cook_region)")
    state = p.initial()
    state["handempty"] = None                       # unknown: nothing can be planned on it
    assert plan(state, p.goal, p.domain) is None


def test_inertia_release_and_clipping():
    d = Domain(graspable=[BOWL], surfaces=[PLATE, "table"])
    n = Narrative(d.initial([fluent("on", BOWL, "table")]))
    n.happens.append((3, d[f"pick({BOWL})"]))
    n.happens.append((7, d[f"slip({BOWL})"]))
    on_table, held = fluent("on", BOWL, "table"), fluent("holding", BOWL)
    assert n.holds_at(on_table, 3) is True and n.holds_at(on_table, 4) is False     # effects from t + 1
    assert n.holds_at(held, 7) is True and n.holds_at(held, 8) is False
    assert n.holds_at(on_table, 8) is None                 # released: unknown until it is seen
    assert n.holds_at("handempty", 8) is True
    assert n.clipped(0, on_table, 4) and not n.clipped(4, held, 7)
    n.observed.append((10, on_table, True))
    assert n.holds_at(on_table, 9) is None and n.holds_at(on_table, 20) is True    # then inertia again


def test_gripper_sense():
    s = GripperSense()
    assert s.update(0.98) == "open"
    assert [s.update(v) for v in (0.5, 0.2, 0.08, 0.06, 0.06)] == [None] * 5       # moving
    for _ in range(5):
        last = s.update(0.06)
    assert last == "holding"
    for v in (0.03, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012):
        last = s.update(v)
    assert last == "empty"


def test_resting_on():
    plate = ObjectState(PLATE, (0.1, 0.2, 0.90), extent=(0.08, 0.08, 0.01))
    bowl = lambda x, z: ObjectState(BOWL, (x, 0.2, z), extent=(0.08, 0.08, 0.025))
    assert resting_on(bowl(0.12, 0.925), plate)
    assert not resting_on(bowl(0.30, 0.925), plate)        # beside it
    assert not resting_on(bowl(0.12, 1.10), plate)         # carried above it


def world(ee, opening, bowl_at, t=0.0):
    objects = {BOWL: ObjectState(BOWL, bowl_at, extent=(0.08, 0.08, 0.025)),
               PLATE: ObjectState(PLATE, (0.1, 0.2, 0.90), extent=(0.08, 0.08, 0.01))}
    return Snapshot(t, RobotState(ee, opening), objects)


def run(layer, frames):
    log = []
    for ee, opening, bowl in frames:
        tracked, step = layer.step(world(ee, opening, bowl))
        log += [e.name for e in tracked.happened]
    return step, log


def test_a_failed_grasp_keeps_the_plan_at_the_grasp_and_a_retry_completes_it():
    layer = TaskLayer(parse_bddl(SPATIAL))
    at_bowl, home, over_plate = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93), (0.1, 0.2, 1.0)
    # closes on nothing: the fingers meet
    step, log = run(layer, [(at_bowl, 0.98, home)] + [(at_bowl, 0.012, home)] * 8)
    assert log == [] and step.event.name == f"pick({BOWL})" and not step.done
    # moves to the plate with an empty hand: the plan does not advance
    step, log = run(layer, [(over_plate, 0.012, home)] * 5)
    assert step.event.name == f"pick({BOWL})"
    # reopens, grasps properly
    step, log = run(layer, [(at_bowl, 0.98, home)] + [(at_bowl, 0.06, home)] * 8)
    assert log == [f"pick({BOWL})"] and step.event.name == f"place({BOWL},{PLATE})"
    assert layer.flags()[fluent("holding", BOWL)] is True
    # carries and releases over the plate; the bowl is then seen on it
    step, log = run(layer, [(over_plate, 0.06, (0.1, 0.2, 0.97))] * 3 + [(over_plate, 0.98, (0.1, 0.2, 0.925))] * 7)
    assert log == [f"release({BOWL})"] and step.done and step.event is None
    assert layer.narrative.holds_at(fluent("on", BOWL, PLATE), layer.t) is True


def test_a_slip_is_inferred_and_the_plan_returns_to_the_grasp():
    layer = TaskLayer(parse_bddl(SPATIAL))
    at_bowl, home = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)
    step, _ = run(layer, [(at_bowl, 0.98, home)] + [(at_bowl, 0.06, home)] * 8)
    assert step.event.name == f"place({BOWL},{PLATE})"
    step, log = run(layer, [((0.0, 0.05, 1.0), 0.012, (0.0, 0.05, 0.93))] * 12)   # it falls on the table
    assert log == [f"slip({BOWL})"] and names(step.plan) == [f"pick({BOWL})", f"place({BOWL},{PLATE})"]


def test_a_grasp_far_from_every_object_is_doubted():
    layer = TaskLayer(parse_bddl(SPATIAL))
    far = (0.5, 0.5, 1.2)
    doubts = []
    for frame in [(far, 0.98, (0.0, 0.0, 0.93))] + [(far, 0.06, (0.0, 0.0, 0.93))] * 8:
        doubts += layer.track(world(*frame)).doubts
    assert len(doubts) == 1 and "cm from" in doubts[0]


def test_unknown_bddl_predicate():
    with pytest.raises(ValueError):
        parse_bddl("(:goal\n (And (Stacked a b))\n )\n\n)")


def test_numpy_positions_give_plain_booleans():
    np = pytest.importorskip("numpy")
    plate = ObjectState(PLATE, tuple(np.float32([0.1, 0.2, 0.90])), extent=(0.08, 0.08, 0.01))
    bowl = ObjectState(BOWL, tuple(np.float32([0.12, 0.2, 0.925])), extent=(0.08, 0.08, 0.025))
    assert resting_on(bowl, plate) is True


def grasped_layer():
    layer = TaskLayer(parse_bddl(SPATIAL))
    at_bowl, home = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)
    step, _ = run(layer, [(at_bowl, 0.98, home)] + [(at_bowl, 0.06, home)] * 8)
    assert step.event.name == f"place({BOWL},{PLATE})"
    return layer


def test_a_held_bowl_lowered_onto_the_plate_is_not_yet_on_it():
    layer = grasped_layer()
    over = (0.1, 0.2, 1.0)
    descending = [(over, 0.06, (0.1, 0.2, 0.97 - 0.005 * k)) for k in range(9)]     # down to the plate
    step, _ = run(layer, descending + [(over, 0.06, (0.1, 0.2, 0.925))] * 10)       # and resting there, still held
    assert not step.done and step.event.name == f"place({BOWL},{PLATE})"


def test_after_a_release_the_layer_waits_until_the_bowl_settles():
    layer = grasped_layer()
    over, on_plate = (0.1, 0.2, 1.0), fluent("on", BOWL, PLATE)
    falling = [(over, 0.98, (0.1, 0.2, 0.97 - 0.015 * k)) for k in range(4)]        # released, in mid-fall
    step, log = run(layer, falling)
    assert log == [f"release({BOWL})"]
    assert step.waiting == (on_plate,) and step.event is None and not step.done     # neither placed nor to be re-picked
    assert layer.flags()[on_plate] is None
    step, _ = run(layer, [(over, 0.98, (0.1, 0.2, 0.925))] * 6)
    assert step.done and step.waiting == ()


def test_a_bowl_released_beside_the_plate_is_picked_again():
    layer = grasped_layer()
    beside = (0.35, 0.2, 0.93)
    step, _ = run(layer, [((0.35, 0.2, 1.0), 0.98, beside)] * 8)
    assert names(step.plan) == [f"pick({BOWL})", f"place({BOWL},{PLATE})"]
    assert layer.flags()[fluent("on", BOWL, PLATE)] is False


def test_gripping_switches_on_at_the_close_before_holding_and_off_when_the_fingers_meet_or_open():
    layer = TaskLayer(parse_bddl(SPATIAL))
    at_bowl, rest = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)
    gripping, holding = fluent("gripping", BOWL), fluent("holding", BOWL)

    def frame(opening, ee=at_bowl, bowl=rest):
        layer.step(world(ee, opening, bowl))
        return layer.flags()[gripping], layer.flags()[holding]

    assert frame(0.98) == (False, False)                                   # open at the bowl
    assert frame(0.45) == (True, False)                                    # closing: on at once
    assert [frame(v) for v in (0.2, 0.1, 0.07)] == [(True, False)] * 3     # still moving: no pick yet
    states = [frame(0.06) for _ in range(6)]
    assert states[0] == (True, False) and states[-1] == (True, True)       # settled: the pick, still gripping
    lifted = (0.0, 0.0, 1.05)
    assert frame(0.06, ee=(0.0, 0.0, 1.07), bowl=lifted) == (True, True)   # carried: the bowl moves with the hand
    assert frame(0.98, ee=(0.0, 0.0, 1.07), bowl=lifted)[0] is False       # opened: off


def test_gripping_needs_the_object_within_reach_and_ends_when_the_fingers_meet():
    layer = TaskLayer(parse_bddl(SPATIAL))
    gripping = fluent("gripping", BOWL)
    layer.step(world((0.5, 0.5, 1.2), 0.3, (0.0, 0.0, 0.93)))              # part-closed far from the bowl
    assert layer.flags()[gripping] is False
    layer.step(world((0.0, 0.0, 0.95), 0.3, (0.0, 0.0, 0.93)))
    assert layer.flags()[gripping] is True
    layer.step(world((0.0, 0.0, 0.95), 0.012, (0.0, 0.0, 0.93)))           # closed on nothing: met
    assert layer.flags()[gripping] is False


def test_tracking_and_planning_are_apart():
    """track reads the world and plans nothing; plan reads the state alone; a planner of another kind
    replaces plan and the tracking is untouched."""
    from lechef.task.layer import Planned
    at_bowl, home = (0.0, 0.0, 0.95), (0.0, 0.0, 0.93)
    layer = TaskLayer(parse_bddl(SPATIAL))
    tracked = layer.track(world(at_bowl, 0.98, home))
    assert tracked.happened == () and layer.planned is None and layer.t == 1
    planned = layer.plan()
    assert planned.event.name == f"pick({BOWL})" and layer.plan() == planned and layer.t == 1      # no clock, no world

    class Idle(TaskLayer):
        def plan(self):
            self.planned = Planned(None, (), False)
            return self.planned

    idle = Idle(parse_bddl(SPATIAL))
    log = []
    for opening in [0.98] + [0.06] * 8:
        tracked, planned = idle.step(world(at_bowl, opening, home))
        log += [e.name for e in tracked.happened]
    assert log == [f"pick({BOWL})"] and idle.state[f"holding({BOWL})"] is True                    # tracked all the same
    assert planned.event is None and not any(v for k, v in idle.flags().items() if k.startswith("pending_"))
