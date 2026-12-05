"""The task in words: the bench, the two arms and the 14 rules.

``task_text()`` is what a model is told about the job before it is told how it works with the bench.
Everything in it is generated from the same objects the simulator uses (``CellLayout``, ``RuleSpec``,
the labware and the robot bodies), so the words cannot drift from the benchmark. It says what the
bench is and what the rules are. It does not say how to do the job.

The camera loop (``model_runner/vision_loop.py``) puts its own section after this text: which
commands there are and what comes back. Change a word here and every run made before the change was
made from different words; ``tests/test_camera_loop.py`` holds a fingerprint of the whole prompt so
that this cannot happen by accident.
"""

from __future__ import annotations

import math

from wetlab_bench.rules import RULES, RuleSpec
from wetlab_bench.workcell import CellLayout

# The four places where the words depend on how the model works with the bench.
#   "camera":  the model is in the loop itself and gets pictures, never object positions.
#   "program": the earlier track, where a model writes a program that reads object positions.
WORDS = {
    "camera": {
        "who": "You control two robot arms at a lab bench, live, from camera pictures.",
        "runs": "carries out your motions and",
        "places": "In this track the dish and the flask are NOT at the nominal places: each is moved by up to about 2 cm,\ndifferently in every experiment, and the amount of agar varies by 3%. Nobody gives you their\npositions; the cameras show them.",
        "start": "At the start of every episode (in this track each hand starts up to 3 cm away from the place\ndescribed here, differently every time; the arm reports where it really is):",
    },
    "program": {
        "who": "You write the controller for two robot arms at a lab bench.",
        "runs": "runs your controller and",
        "places": "The dish and the flask start within {jitter_mm:.0f} mm of the nominal places, and the amount of agar\nvaries by 3%, differently for every seed. Read the actual poses from the observation.",
        "start": "At the start of every episode:",
    },
}


def task_text(layout: CellLayout | None = None, rules: RuleSpec | None = None, robot: str = "panda", track: str = "camera") -> str:
    """The title, the bench, the robots and the rules, as one Markdown text without a trailing newline."""
    from wetlab_arena.spec import WetlabSpec
    from wetlab_bench import labware, robots

    if track not in WORDS:
        raise ValueError(f"no track {track!r}; there are {', '.join(WORDS)}")
    layout, rules = layout or CellLayout(), rules or RuleSpec()
    words = {key: text.format(jitter_mm=layout.jitter_m * 1000) for key, text in WORDS[track].items()}
    body = robots.BODIES[robot]
    spec = WetlabSpec()
    dish, flask = spec.dish, spec.flask
    texts = rules.texts()
    mm = lambda metres: f"{metres * 1000:.1f} mm"  # noqa: E731
    rule_lines = "\n".join(f"{index}. `{rule}` ({'watched all through' if when == 'during' else 'judged on the finished plate'}): {texts[rule]}" for index, (rule, when, _) in enumerate(RULES, 1))
    lamp_gap = math.hypot(layout.dish_xy[0] - layout.flame_xy[0], layout.dish_xy[1] - layout.flame_xy[1]) - labware.LAMP_RADIUS_M - dish.lid_outer_radius_m
    return f"""# Pour one agar plate with two robot arms

{words["who"]} The job is one step of a real
microbiology protocol: pour molten agar from a flask into a Petri dish, under the rules of sterile
technique. A physics simulation (MuJoCo, plus a liquid model for the agar) {words["runs"]}
a rule monitor judges the result. The plate is accepted only if all {len(RULES)} rules hold.

## The bench

Bench frame: origin on the bench top at the middle of the near edge, **+X away from you, +Y to the
left, +Z up**. Metres. Quaternions are w, x, y, z. The bench top is z = 0.

| Thing | Where (nominal x, y) | What it is |
|---|---|---|
| Petri dish | {layout.dish_xy} | base {mm(2 * dish.base_outer_radius_m)} across and {mm(dish.base_height_m)} tall, inner radius {mm(dish.inner_radius_m)}; lid {mm(2 * dish.lid_outer_radius_m)} across and {mm(dish.lid_height_m)} tall, resting on the base like a cap: seated, its rim hangs to {mm(dish.lid_seat_offset_m)} above the bench, with {mm(dish.lid_inner_radius_m - dish.base_outer_radius_m)} of play around the base |
| Spirit lamp (the flame) | {layout.flame_xy} | a glass cylinder {mm(2 * labware.LAMP_RADIUS_M)} across and {mm(labware.LAMP_HEIGHT_M)} tall with the flame above it; fixed to the bench |
| Flask | {layout.flask_xy} | {flask.nominal_ml:g} mL Erlenmeyer, {mm(flask.height_m)} tall, base {mm(flask.base_outer_diameter_m)} across, neck {mm(flask.neck_outer_diameter_m)} across starting {mm(flask.shoulder_z_m)} above its foot; holds about 150 mL of molten agar at about 55 C, cooling slowly |

{words["places"]}

Agar leaves the flask when it is tipped far enough, from the lowest point of its rim, and falls as
a stream. What lands inside the dish's inner radius is in the dish; the rest is spilled. Agar in
the dish spreads over the floor by itself over a few seconds; nobody swirls the dish, and in this
liquid model about 21 mL or more is needed for the agar to reach the whole floor (20 mL covers
about 96%). The gap between the rim of the seated lid and the lamp is {(lamp_gap - layout.jitter_m) * 1000:.0f} to {(lamp_gap + layout.jitter_m) * 1000:.0f} mm, depending on
where the dish stands.

## The robots

Two **{body.title}** arms (7 joints each) with the Franka Hand, as published in MuJoCo
Menagerie. Each hand has task fingertips:

| Arm | Stands at (x, y), facing | Fingertips | Grip force |
|---|---|---|---|
| `pour` | {layout.pour_base[:2]}, yaw {layout.pour_base[2]:g} deg | a 120 degree V on each finger, made to hold the flask by its neck | {robots.VEE.grip_force_n:g} N per finger |
| `lid` | {layout.lid_base[:2]}, yaw {layout.lid_base[2]:g} deg | flat pads, set back so that the open hand spans the {mm(2 * dish.lid_outer_radius_m)} lid | {robots.WIDE.grip_force_n:g} N per finger |

The **tool point** of an arm is the point midway between its fingertips. The tool frame's **z axis
points out of the hand** (from the wrist through the tool point) and the **fingers close along the
tool's y axis**. `grip` is the distance of each finger from the centre line, 0 (closed) to 0.04 m
(open); the fingers are force-limited, so commanding a `grip` smaller than the object closes on it
with the grip force. `info["arms"][name]["grip_at_contact_m"]` is the `grip` at which the tips just
touch the thing that arm is made to hold.

The hand is solid and collides with whatever it meets. It is roughly a box 21 cm wide along the
tool's y axis and 6.5 cm thick along the tool's x axis, reaching 16 cm behind the tool point along
the tool's z axis; the wrist and forearm continue behind it. The fingertips reach beyond the tool
point: {robots.VEE.reach_m * 1000:.0f} mm on `pour` and {robots.WIDE.reach_m * 1000:.0f} mm on `lid` (they are {robots.VEE.width_m * 1000:.0f} and {robots.WIDE.width_m * 1000:.0f} mm wide). So when the `lid` hand
points down, its pads hang {robots.WIDE.reach_m * 1000:.0f} mm below the tool point, on either side of whatever it holds.

{words["start"]}

* `pour`: hand horizontal, tool z along +Y, fingers closing along X, open (`grip` 0.035), with the
  tool point level with the flask's neck and 10 cm to the right (-Y) of the flask's axis.
* `lid`: hand pointing straight down, fingers closing along Y, open (`grip` 0.04), tool point 12 cm
  above the centre of the dish.

## Rules

{rule_lines}

"Open" means the lid is off its seat: more than 2.5 mm sideways or 2 mm up from where it rests on
the base. Distances to the flame are horizontal: from the flame to the centre of the dish, and to
the pouring lip of the flask while agar flows."""


__all__ = ["WORDS", "task_text"]
