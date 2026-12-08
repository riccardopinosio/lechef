# Lechef: your robot policy, under your rules

Logical constraints and advice for frozen VLA policies, enforced at inference time. No retraining.

## The framework

**Lechef** is a Python framework that steers and guardrails frozen VLA robotic policies by means of explainable and auditable logical rules. Given a VLA the user can specify a set of constraints that the policy ought to satisfy during a task, for instance:

"never go through the danger zone" 

or 

"if you are within 0.5 meters of a person, move slowly".

The VLA policy is then "steered" to achieve the task while simultaneously satisfying the constraints, without retraining. If the goal cannot be achieved while satisfying the constraints, the underlying control shield ensures safe failure of the task.

Lechef also provides a framework to steer the policy on the semantics of specific movements, such as "placing x on y". This can increase success on the task, particularly in the presence of constraints.

Lechef consists of four layers that interact to steer the policy at each control step:

- the **task layer** tracks what is true (what is held, what rests where) and, given a task goal (optional), what should happen next to achieve the goal (the next step of the plan). It is built on the *event calculus*, which provides the concepts of event, change and persistence
- the **rules** are then evaluated against that, so a conditional constraint or an advice is active whenever its condition holds
- the **guidance** layer then uses the rules to steer the policy's action, with constraints ranked above advice
- finally, the **shield** layer checks each resulting action against the constraints: an action that still violates one is drawn again and, if none passes, the arm holds still

The framework is currently experimental, so anything and everything is subject to change, and currently only tested in simulation with SmolVLA. Testing with more policies and a move to real perception is on the roadmap, and so is an arXiv paper.

### Basic example: keep out of the zone

Consider task 6 from LIBERO-Spatial: "pick up the black bowl next to the cookie box and place it on the plate". SmolVLA (`lerobot/smolvla_libero`) solves the task successfully as follows:

![The policy alone: the hand passes through the zone](https://raw.githubusercontent.com/riccardopinosio/lechef/main/docs/media/policy_alone.gif)

The red sphere is the "danger" or "avoidance" zone we are about to introduce, with its 5 cm margin in light red; the yellow line is the path of the hand. The zone is not in the scene, so the policy cannot see it: left alone, the hand passes through it.

Suppose we now want the policy to perform this task while avoiding this danger zone. To achieve this we can provide the avoidance instruction in the prompt, but in general this is not effective. Alternatively, we can retrain the policy, but this requires retraining for every new type of instruction we might want to capture as constraint.

With lechef, we can do the following:

```python
from lechef import view
from lechef.lerobot import libero

# The simulator and the policy, built as lerobot-eval builds them.
session = libero(policy="lerobot/smolvla_libero", suite="libero_spatial", task_id=6)

# The policy under the rules: constraints outrank advice, and the shield checks every action.
chef = session.chef("constraints.txt", shield=True)

# One episode, with the trace logged
result = session.run(chef, state=8, seed=2000, trace="zone.trace.jsonl.gz")
print(result.summary())                      # rule by rule: kept or broken
session.close()

view("zone.trace.jsonl.gz")                  # replay it in the browser with lechef viewer
```

the `constraints.txt` file in the code above points to the following file:

```
# First define a keep-out zone in the carry path for LIBERO-Spatial task 6
region zone: sphere, radius 3cm
    centre: 0.120, 0.080, 1.090      # defines the avoidance zone in meters

# Then define the constraint: the hand must stay 5cm clear of the zone at all times
clear: clear_of(zone, 5cm)
constraint: G clear

# Second constraint: what the hand carries must also stay 5 cm clear from the zone,
# from the moment the fingers close on it and while it is held.
constraint: forall x in graspable: while gripping(x) | holding(x): carried_clear_of(x, zone, 5cm)

# The hand must stay within 85 cm of the robot's base, measured horizontally.
workspace: within_reach(85cm)
constraint: G workspace
```

We define a keepout zone and formulate the `constraint` that the robot should always keep out of that zone. A constraint should always be satisfied: either the policy can complete the task while the constraint holds, or it should safely fail.

Lechef also implements `advice`. A piece of advice is a rule that serves as a recommendation: the policy should ensure it holds as much as possible, but constraints always win in case of conflict. In this example, for instance, the `domain` file (see below) uses the following advice:

```
# While x is carried to y: stay above a cone over y's centre, be over the centre or get closer to it,
# and open the fingers only over the centre.
advice for place(x, y):
    while holding(x) & pending_place(x, y): funnel(x, y) & (over(x, y) | approach(x, y)) & (closed | over(x, y))
```

This is the advice the library uses for `place` when a rules file gives none, so the code above already runs with it. Written in a rules file, an advice for an event replaces the library's for that event (`examples/keep_out_zone/zone_with_advice.txt`).

This advice rule improves performance on the task by steering how the concept of `placing` is executed by the policy. Advice is specified in the same formal language as constraints and is calibrated once per policy on successful runs. It is possible to add and calibrate new advice rules for any other predicate in the rule language.

The same task now executes as follows:

![With the keep-out zone: the hand goes around it](https://raw.githubusercontent.com/riccardopinosio/lechef/main/docs/media/zone.gif)

The robot now goes above the danger zone and still completes the task successfully.

| | the policy alone | with the constraints |
|---|---|---|
| task done | yes | yes |
| duration | 114 steps (5.7 s) | 161 steps (8.1 s) |
| the hand's closest approach to the zone | 0.5 cm inside it | 9.2 cm away |
| steps with the hand inside the 5 cm margin | 13 | 0 |
| the carried bowl's closest approach | 4.0 cm inside the zone | 7.1 cm away |

This is one episode so it is illustrative of the mechanism of the framework. Full numbers on LIBERO spatial are in the works.

### Conditional constraints

One advantage of lechef over alternative methods of policy constraints is that the declarative language allows for more complex forms of constraints without hand tuning or retraining. For instance, we can extend the set of constraints with one that specifies "go slow while holding something" as follows

```
slow: speed_limit(0.7cm)
# While holding something, the hand moves at most 0.7 cm per control step
# (it usually moves 1 to 1.4).
constraint: forall x in graspable: while holding(x): slow
```

Here is a video of the same task from LIBERO-Spatial with this additional constraint, next to the previous video:

![Left: the zone alone. Right: the zone, and slow while holding](https://raw.githubusercontent.com/riccardopinosio/lechef/main/docs/media/carry_slowly_compared.gif)

Both episodes start together: on the left the zone alone, on the right with the rule added. Once the bowl is held the arm on the right falls behind (the readout under each panel gives the hand's speed), and it finishes 0.9 s later.

Similarly, we can add the constraint "slow while within 15cm of the zone" as follows:

```
# Within 15 cm of the zone's surface, the hand moves at most 0.7 cm per control step.
slow: speed_limit(0.7cm)
constraint: while !clear_of(zone, 15cm): slow
```

Which yields the following episode, again next to the zone alone (the orange ring is the 15 cm band):

![Left: the zone alone. Right: the zone, and slow within 15 cm of it](https://raw.githubusercontent.com/riccardopinosio/lechef/main/docs/media/slow_nearby_compared.gif)

| | zone only | + slow while holding | + slow near the zone |
|---|---|---|---|
| task done | yes, 8.1 s | yes, 9.0 s | yes, 9.2 s |
| commanded steps over 0.7 cm, where the rule applies | 62 while holding, 70 in the band | 0 | 0 |
| measured step, where the rule applies | 0.93 cm mean while holding, 1.05 cm median in the band | 0.75 cm (mean) | 0.73 cm (median) |

The full files are `examples/keep_out_zone/zone_carry_slowly.txt` and `zone_slow_nearby.txt`.

**What is guaranteed.** A constraint is enforced on the motion the library commands: the step each action asks for, as its model of the arm predicts it. The arm then follows that with a small error of its own. A constraint with a margin absorbs the error: in the three episodes run under the rules, the hand and the bowl stay clear of the zone as measured, not only as commanded. A speed limit has no margin, so the error shows: in both episodes above no commanded step is over 0.7 cm, and most measured steps are, by at most 0.2 cm, because the arm carries a little of each move into the next. If you need the measured speed under a number, set the limit lower. The library reports both readings for every rule, so the difference is never hidden.

The full rule language and the available predicates are under [Writing constraints](#writing-constraints).

## Diagnostics

Every traced episode can be read back rule by rule, in the words of its rules file. `view("zone.trace.jsonl.gz")` opens the viewer in the browser. Here is its summary table for the keep-out episode of the basic example:

![The viewer's summary: what happened to each rule](https://raw.githubusercontent.com/riccardopinosio/lechef/main/docs/media/viewer.png)

The table gives, for each rule, whether it was kept, at how many steps guidance changed the policy's plan for it, and whether the shield refused an action for it. *As commanded* is what the library answers for: the step the action asks for. *As measured* is what the arm then did (see *What is guaranteed* above for when the two differ).

The rest of the page is a debugging tool: it shows everything a trace holds (the scene, the task layer's facts, each rule step by step, what guidance and the shield did), and the episode can be replayed along its timeline.

## Installation

```
pip install lechef
pip install "lerobot[libero]"        # for the LIBERO example; needs a GPU
python examples/keep_out_zone/quickstart.py
```

## General VLA policies

A lechef `session` consists of:

- the policy
- the rollout (the model that predicts where an action takes the hand)
- the world (where the hand and the objects are)
- the task and the settings 

`libero(...)` builds all of them for LIBERO and can run an episode. For another simulator or a real robot the pieces must be provided to lechef, after which it can be used in the control loop:

```python
from lechef import Session

session = Session(policy, rollout, world, settings="my_robot.txt")
chef = session.chef("zone_with_task.txt", shield=True)
chef.reset()

while not done:
    batch = preprocess(robot.observe())      # the policy's own input: cameras, joint state, instruction
    action = chef.select_action(batch)       # reads world.snapshot() itself, then samples under the rules
    robot.act(postprocess(action))
```

In this example, the task is stated in the rules file (`examples/keep_out_zone/zone_with_task.txt`):

```
object akita_black_bowl_1: graspable
object plate_1: surfaces
goal: on(akita_black_bowl_1, plate_1)
```

Note also that a snapshot can be passed per call instead: `chef.select_action(batch, snapshot=...)`.

The settings file holds the numbers that are the robot's and not a rule's, one line each. For instance (`rules/settings/libero.txt` is the one for LIBERO):

```
speed_limit: dt 0.05s               # the control step
within_reach: base -0.66 0.0        # where the robot's base is
gripper: empty_below 0.03, open_above 0.5, rest 0.01, window 5, reach 5cm
```

The `gripper` line says how the fingers are read, on an opening that runs from 0 (closed) to 1 (open): above `open_above` they are open; at rest and below `empty_below` they have met on nothing; at rest in between, they hold something. A pick, a release and a slip are recognised from that. `reach` is how far from an object's surface a grasp is still believed.

This path is tested on LIBERO only. A generic session's own loop has not yet been tested on a robot or on a second simulator.

## Writing constraints

A rules file names its regions, objects and predicates, then states its constraints over them, each announced with `constraint:`.

| you write | it means | example |
|---|---|---|
| `region NAME: sphere, radius R` and `centre: x, y, z` | a fixed region, in metres, world frame | `region zone: sphere, radius 3cm` |
| `object NAME: ROLE` | an object the world supplies, by the world's name | `object plate_1: surfaces` |
| `goal: ...` | what the task is to bring about | `goal: on(akita_black_bowl_1, plate_1)` |
| `NAME: predicate(...)` | a name for a predicate with its arguments | `clear: clear_of(zone, 5cm)` |
| `constraint: RULE` | a rule that must hold; `constraint NAME: RULE` also names it, for the reports | `constraint keep_out: G clear` |
| `G p` | `p` holds at every step | `G clear` |
| `F p` | `p` holds at some step | `F above(ee, plate_1, 8cm, 10cm)` |
| `p U q` | `p` holds until `q` does, and `q` comes | `closed U above(ee, plate_1, 8cm, 10cm)` |
| `while c: b` | at every step at which `c` holds, `b` holds (a rule: `c` is read, never steered) | `while !clear_of(zone, 15cm): slow` |
| `forall x in ROLE: ...` | the rule, for every object with that role | `forall x in graspable: while holding(x): slow` |
| `!`, `&`, `\|`, `->` | not, and, or, implies | `G (holding(akita_black_bowl_1) -> clear_of(zone, 10cm))` |
| `advice for EVENT(x, y): ...` | advice for a step of the task, instead of a constraint | `advice for place(x, y): while holding(x): funnel(x, y)` |

#### Roles

A role is a tag on an object that says what can be done with it. The world only supplies names and positions; the roles are yours to give, to any object, in the rules file. The roles that exist are declared in the domain file (`rules/domain.txt`), together with the fluents (facts that last over time, such as `holding(x)`) and the events each one takes part in. By default, the domain declares:

| role | what it is | the fluents it takes part in |
|---|---|---|
| `graspable` | can be picked up | `holding(x)`, `gripping(x)` |
| `surfaces` | things can be placed on it | `on(x, y)`, `pending_place(x, y)` |
| `containers` | things can be put in it | `inside(x, c)` |
| `openable` | has a door or a drawer | `open(o)` |
| `switches` | can be turned on | `turned_on(s)` |

`forall x in ROLE: ...` writes the rule once for every object with that role. You can state the roles of an object in the rules file:

```
object akita_black_bowl_1: graspable
object tray_1: graspable, surfaces        # an object can have several roles
object lamp                               # or none: rules can still name it
```

LIBERO is the one shortcut: there the session already reads the roles of the task's own objects from LIBERO's task file (the bowl to be moved is `graspable`, the cookie box beside it has no role), so a rules file for LIBERO need not state them, and may not contradict them. It may add to them: `object cookies_1: graspable` gives the cookie box its `holding` and `gripping` fluents like the bowl's.

#### Extending the domain

The domain is what a rules file may speak of. It has four kinds of thing:

- a **role** is a tag on objects (`graspable`, `people`): it says which objects a fluent or an event is about
- a **predicate** is a measurement on the arm's motion, with a margin: `clear_of(zone, 5cm)` says how far the hand is from the zone. Guidance steers by that margin and the shield checks it
- a **fluent** is a fact that lasts over time and that events can change, true or false at each step: `holding(bowl)`, `approaching(person_1)`. The task layer keeps track of it. The arm cannot be steered to change a fluent, so in a rule a fluent is a switch: it says *when* a rule applies (`while holding(x): ...`), and the predicates say *what* is asked
- an **event** is what changes fluents: `pick(x)` makes `holding(x)` true

Which to write, a predicate or a fluent? If it is geometry of the hand as it is now (a distance, a height, a speed), write a predicate: it is then read along the motion the policy plans, so a rule can act before the hand gets there, and guidance can steer by it. If it depends on what happened before (an event, the previous step), write a fluent: only a fluent has memory. "Near a person" is geometry, so it needs nothing new: it is `!clear_of(p, 50cm)`. "A person is coming closer" compares two steps, so it is a fluent.

You extend the domain by giving a domain file of your own beside the library's (`rules/domain.txt`). It has the same kinds of line. Suppose people can walk into the robot's cell. We build that up piece by piece in one file, `people.txt`.

**A role.** One line. On its own it is already a set to write rules over (`forall p in people: ...`):

```
role people
```

**A fluent that is observed.** A fluent names the Python that observes it:

```
fluent approaching(p) for p in people:    observed by mypackage.Approaching
```

That Python is called at every control step with the world state and the fluent's objects, and returns `True`, `False`, or `None` when it cannot tell. It is a function, or, as here, a class when the answer needs memory:

```python
import math

class Approaching:                                    # one instance is made per episode
    def __init__(self):
        self.last = {}

    def __call__(self, world, person):
        p = world.object(person)
        if p is None:
            return None                               # not seen at this step
        d = math.dist(world.robot.ee_position, p.position)
        before, self.last[person] = self.last.get(person), d
        return None if before is None else d < before  # closer than at the previous control step?
```

**Events, and a fluent they change.** A fluent need not be observed: it can be false at the start and changed by events. An event says what it requires, what it makes true (`initiates`) or false (`terminates`), and how it is known:

```
fluent present(p) for p in people

exogenous event arrive(p) for p in people:
    requires !present(p)
    initiates present(p)
    recognised by mypackage.arrived

exogenous event leave(p) for p in people:
    requires present(p)
    terminates present(p)
    recognised by mypackage.left
```

`exogenous` means the event happens to the robot: it is never planned. The recogniser is a function of the world and the event's objects that returns true when the event has happened. It is asked only while the event's requirements hold, so it need not check them:

```python
def arrived(world, person):                           # asked only while the person is not present
    return world.object(person) is not None

def left(world, person):                              # asked only while the person is present
    return world.object(person) is None
```

**A predicate.** A line in the domain file, and a class. The line gives the name, the arguments with their kinds (`object`, `distance`, `duration`, `number`) and the class:

```
predicate below(height: distance): by mypackage.Below
```

The class computes the margin, positive when the predicate holds: on the world as it is (for the monitor), and along a predicted path of the hand (for guidance and the shield):

```python
from lechef import Polarity, Predicate

class Below(Predicate):
    """The hand below a height (metres, world frame)."""
    polarity = Polarity.THROUGHOUT                    # a state: it holds over a stretch of time
    differentiable = True                             # it has a margin along a predicted path
    moves_with_arm = True                             # the margin changes by at most what the hand moves
    unit = "m"

    def __init__(self, name, height):
        self.name, self.height = name, height

    def margin(self, world):                          # one state
        return self.height - world.robot.ee_position[2]

    def margin_tensor(self, ee, gripper, world):      # a predicted path: ee is (..., T, 3)
        return self.height - ee[..., 2]
```

**Advice.** Advice for an event goes in the domain file too, next to the event it is for. The library's own advice for `place` is written this way at the end of `rules/domain.txt`. For instance, to come in slowly for a pick:

```
advice for pick(x):
    while pending_pick(x): speed_limit(1cm)
```

A rules file that writes advice for an event replaces the domain's for that event.

**Using it.** A rules file gives the role to objects and uses the new fluents and predicates like the built-in ones:

```
object person_1: people
object person_2: people

constraint: forall p in people: G clear_of(p, 50cm)
constraint: forall p in people: while !clear_of(p, 1m): speed_limit(0.7cm)     # near: read along the planned motion
constraint: forall p in people: while approaching(p): speed_limit(0.7cm)       # a fluent: on once it is observed
constraint: forall p in people: while present(p): below(1.2m)
```

```python
session = Session(policy, rollout, world, settings="my_robot.txt", domain="people.txt")
```

#### What the domain already has

The predicates (`python -m lechef.task.rulebook` prints this table from `rules/domain.txt`):

| predicate | meaning | example |
|---|---|---|
| `clear_of(obj, distance)` | the hand at least a distance from an object's bounding sphere | `G clear_of(zone, 5cm)` |
| `carried_clear_of(carried, obj, distance)` | what the hand carries at least a distance from an object | `while holding(x): carried_clear_of(x, zone, 5cm)` |
| `within_reach(radius)` | the hand within a horizontal distance of the robot's base | `G within_reach(85cm)` |
| `speed_limit(max_step)` | the hand moves at most this far per control step | `while holding(x): speed_limit(0.7cm)` |
| `above(subject, target, xy_tolerance, min_height)` | a subject above a target: within a horizontal tolerance and at least a height higher | `F above(ee, plate_1, 8cm, 10cm)` |
| `closed` | the fingers commanded closed | `closed U above(ee, plate_1, 8cm, 10cm)` |
| `funnel(held, target)` | advice: the carried object stays above a cone over the target's centre | `funnel(x, y)` |
| `over(held, target)` | advice: the carried object over the target's centre | `closed \| over(x, y)` |
| `approach(held, target)` | advice: the carried object getting closer to the target's centre | `over(x, y) \| approach(x, y)` |

The fluents:

| fluent | meaning | how it is known |
|---|---|---|
| `handempty` | nothing is held | true unless something is held |
| `holding(x)` | `x` is held | changed by `pick`, `place`, `put_in`, `release`, `slip` |
| `gripping(x)` | the fingers are closing on `x` or holding it: on earlier than `holding`, the switch for constraints on a carried load | observed: the fingers and the nearest graspable object |
| `on(x, y)` | `x` rests on `y` | observed from the bounding boxes, once `x` is released and at rest |
| `inside(x, c)` | `x` is in `c` | observed, as `on` |
| `open(o)` | `o` is open | observed by a sensor function you supply |
| `turned_on(s)` | `s` is on | observed by a sensor function you supply |

The events:

| event | what it does | how it is known |
|---|---|---|
| `pick(x)` | the hand takes `x` | recognised: the fingers come to rest apart |
| `place(x, y)` | `x` is put on `y` | by its effect: `on(x, y)` is observed |
| `put_in(x, c)` | `x` is put in `c` (its door open) | by its effect: `inside(x, c)` is observed |
| `open(o)`, `close(o)`, `turn_on(s)` | as named | by its effect on `open(o)`, `turned_on(s)` |
| `release(x)` | the fingers opened while holding `x` (happens to the robot) | recognised: the fingers open |
| `slip(x)` | the fingers met while holding `x` (happens to the robot) | recognised: the fingers meet |

Each event also gives rules an atom of its own: `pending_<event>` for an event the robot does, true while it is the next step of the plan (`pending_place(x, y)`), and `happens_<event>` for a recognised one, true at the step it is recognised (`happens_pick(x)`).

The logic's operators are fixed (their semantics: `rules/core/temporal_logic.txt`); the library is extended through the domain.

#### What a rule can use

What a rule can use depends on what the rules file states about the task:

| the rules file states | what you can write |
|---|---|
| nothing | regions and plain predicates: `G clear_of(zone, 5cm)` |
| the objects and their roles | `forall x in graspable`, and rules switched by `holding(x)` and `gripping(x)` |
| the goal as well | the plan's next step, `pending_place(x, y)`, and with it the advice |

A rule can refer to an object of the scene with no region at all (`G clear_of(cookies_1, 10cm)`), to a region at fixed coordinates as in the example, or to something your application supplies at run time (declared `object person`, and put in the world by your code: until the world has it, the rules about it are unknown).

**Current limitation: objects are named, not described.** An object is picked out by its name, not by a predicate that recognises it ("anything that is a person"). A role applies to the names the rules file gives it, and the world must supply each object under exactly that name: a rule covers only the objects that are named, and an object that appears under no declared name gets no rule. Lifting this is on the [roadmap](#roadmap).

### A rule is not an "or"

`while c: b` is a rule (`G (c => b)`), not the material conditional (`c -> b`). The condition is read along the planned motion and never steered, so the robot cannot comply by escaping the condition. Written as the disjunction "far from the zone, or slow" (`G (clear_of(zone, 15cm) | slow)`), the same requirement made the task fail: guidance met it from the cheaper side, kept the hand 16 cm away, stood off, and timed out. For "either side will do", write `c -> b`.

## Calibrating advice for another policy

The numbers of an advice (the cone, the release radius, the approach rate) are the policy's own, read off traces of the policy succeeding alone. No reward is written by hand or by a language model, and nothing is trained:

```
lechef-fit-advice traces/ -o my_policy.txt
```

The shipped numbers are for SmolVLA in LIBERO (`calibration/smolvla_libero.txt`). No other policy has been fitted yet.

## Limitations

- **Not real time.** A guided call takes about 0.35 to 0.5 s in our runs, against a control step of 0.05 s. The policy is called at every control step, executing one action of each chunk: SmolVLA's own setting for LIBERO, and the only one tested. Executing several actions per call would leave more time for each; see the roadmap.
- **The shield's guarantee has conditions.** It holds up to the error of the shield's model of the arm, for a load that moves with the hand, and for an arm within its physical limits. A loosely held object can still slip. See *What is guaranteed* above for commanded against measured motion.

## Roadmap

- Paper publication with method numbers for LIBERO-Spatial and SmolVLA
- Extend experiments to other policies and to LIBERO-Long
- Measure the method when several actions of a chunk are executed per policy call (5, 10, 15) instead of one, with the shield checking each before it goes out: what it costs in success and in constraints kept, and what it gains in speed
- A better model of the arm. Today the predicted motion is the step the action asks for; the arm carries part of each move into the next, so the measured motion can run slightly past what was commanded (see *What is guaranteed*). A model of that carry would let a rule be kept as measured, starting with speed limits
- Lift the named-object limitation. Today a rule covers only the objects the rules file names, and the world must supply them under those names. The set is also fixed when the rules are loaded: a named object may arrive later (`object person`), but `forall x in people` is expanded once, over the names known at loading, so a second person nobody named gets no rule. For now, declare as many names as can arrive (`object person_1: people`, `object person_2: people`, ..., with `role people` in a domain file of your own) and let perception fill them. The goal is objects picked out by a predicate, and `forall` following them as they appear and leave.
- The big one: move from simulation to real perception by grounding positions, events and fluents on the output of vision models
- Put a language model in the loop for the task: from the prompt it proposes the goal and the plan in the domain's vocabulary, the task layer checks them and tracks their progress, and a step that fails gets a prompt of its own to recover. The planner is replaceable; the task layer that checks it is not

## Licence

Apache 2.0. An independent project: it works with LeRobot and is not affiliated with Hugging Face. A paper is in preparation.
