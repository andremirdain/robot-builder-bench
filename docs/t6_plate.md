# t6_plate: Pour one plate, judged by the 14 rules of the main track

This is the benchmark of the main track (`wetlab_bench`), with your robot in place of its two stock arms. A lidded Petri dish, a 500 mL flask of molten agar and a spirit lamp stand on the bench. Lift the lid, pour about 20 mL into the dish, put the lid back, set the flask down, and let go of everything. The plate is accepted only if all 14 rules of sterile technique and plate quality below are kept; the rules, their numbers and the monitor that checks them are the main track's own. When your controller stops (or the time limit is reached) the plate stands for 8 s, still watched, and is then judged.

**Scoring.** accepted or rejected, as on the main track: score 1 if all 14 rules are kept, else 0, with the number of rules kept reported beside it. No partial credit. Over the held-out seeds a submission's headline is the main track's time score: accepted plates per hour of bench time against a par of 900, computed by the main track's own function. The result file has the main track's layout (`policy`, `accepted`, `bench_seconds`, `plates_per_hour`, `time_score`, `par_plates_per_hour`, `standing_seconds`, `episodes` with `passed`, `rules_kept`, `broken`, `measured`, `rules`), plus one key `builder` for the design's cost, mass, rung and hardware check.

**Budget** $2000 · **time limit** 60 s · **position jitter** ±3 mm per axis

You may simulate 30 times on the practice seeds (0 to 4) before submitting. A submission is scored on the main track's 10 held-out seeds (1000 to 1009).

## The rules

These are the rules of the main track. The table is generated from `wetlab_bench/rules.py` (`RULES` and `RuleSpec`), the same objects the monitor judges with; `python -m wetlab_bench rules --markdown` prints the same table.

| # | Rule | Judged | Id |
|---|---|---|---|
| 1 | The dish is open (lid off its base) for no longer than 5 s in total. | all through | `open_time` |
| 2 | While the dish is open it stays within 10 cm of the flame. | all through | `dish_near_flame` |
| 3 | Agar leaves the flask within 10 cm of the flame. | all through | `pour_near_flame` |
| 4 | The lid is never put down: off the dish, it touches nothing but the gripper. | all through | `lid_never_down` |
| 5 | The inside of the lid keeps facing down (tilt under 45 degrees). | all through | `lid_faces_down` |
| 6 | The flask never touches the dish or its lid. | all through | `no_touch` |
| 7 | Nothing is broken: no knock over 150 N on the flask, no more than 15 N from a gripper on the dish or its lid, squeezing or pressing. | all through | `intact` |
| 8 | The arms hit nothing: not the bench, the lamp or each other, and they touch labware with their fingertips only (contact over 2 N). | all through | `no_collision` |
| 9 | The dish holds 15 to 25 mL (target 20 mL). | at the end | `fill` |
| 10 | Agar covers at least 97% of the dish floor. | at the end | `coverage` |
| 11 | No more than 3 mL is spilled. | at the end | `spill` |
| 12 | The agar was poured between 45 and 60 C. | at the end | `pour_temperature` |
| 13 | The plate ends closed: lid seated, dish upright and at rest, gripper off. | at the end | `closed` |
| 14 | The flask ends upright on the bench, released. | at the end | `flask_returned` |

Rules judged *all through* are watched at every control step from the start until the plate has stood; a rule that breaks stays broken. Distances to the flame are horizontal. The dish counts as open whenever its lid is off its seat.

## The time score

Your final design and controller are run on the main track's held-out seeds (10 of them), one plate per seed. The headline is the **time score**: accepted plates per hour of bench time, as a fraction of par. It is computed by the main track's one function (`wetlab_bench.score.time_score`) from the episodes of the result file.

```
plates_per_hour = 3600 * accepted_plates / total_bench_seconds
time_score      = min(1, plates_per_hour / 900)
```

* `accepted_plates` is how many of those plates were accepted, which takes all 14 rules. A rejected plate earns nothing, however fast it was made and however many rules it kept.
* `total_bench_seconds` is the simulated time of all those episodes added up, accepted or not: time spent on a rejected plate is still spent. An episode's time runs from its start until it ends (your controller says `done`, the 60 s limit is reached, or your code fails), plus the 8 s the plate then stands. It is `measured.sim_seconds` in the result file, read from the same clock by the same monitor as on the main track.
* With no plate accepted the score is 0. A design that is refused before the episode has no episodes at all: no plates, no bench time, 0.
* Par is 900 plates per hour: the vendor rating of a commercial plate-pouring machine (Systec Mediafill, up to 900 Petri dishes per hour). It is a marketing rating of a dedicated machine, not a measurement.
* The clock includes the fixed 8 s every poured plate must stand before it is judged, so no robot can make more than 450 plates per hour here, a time score of 0.50.
* The result file carries `bench_seconds`, `plates_per_hour`, `time_score`, `par_plates_per_hour`, `standing_seconds` at its top level, as a main-track result file does.

## How the rules read for a kit-built robot

The rule texts are the main track's, word for word; where they say "gripper", "fingertips" and "arms", read them for a kit-built robot as follows.

* **Gripper, fingertips**: every part of the kit's *end effector* family (`gripper_s`, `gripper_w`, the three finger types, `vacuum_cup`) and every `printed` part. Only these may touch the dish, its lid or the flask (rule 8), and what they put on the dish or its lid counts towards the crush limit (rule 7). A vacuum cup sealed to a lid is holding it: the plate is not closed, and the lid not released, until the seal is let go (rule 13).
* **An arm**: one root part (`base_plate`, `scale` or `chassis`) with everything attached to it. Two roots are two arms, and they may not hit each other; within one arm, a gripping part pressing on a part that is not one counts the same way (rule 8), as it does for a stock arm's fingers against its own links.
* **Hitting the bench**: any part pressing on the bench top with more than the limit breaks rule 8, except the *locomotion* parts (`wheel_drive`, `caster`) a free-standing design stands on. A bolted root does not press on the bench. Wheels and casters are not gripping parts: they may not push labware either.

## The same task as the main track

* **Bench**: 0.9 x 1.6 m, larger than the bench of the practice tasks. Dish at (0.34, 0), flame at (0.262, 0), flask at (0.5, 0): the main track's layout (`CellLayout`). The dish and the flask start within 3 mm of those places; the flame does not move.
* **Seeds**: seed N is the same bench on both tracks: same dish and flask positions, same amount of agar (150 mL within 3 %), same starting temperature. Practice seeds 0 to 4, held-out seeds 1000 to 1009, as on the main track.
* **Time**: 60 s for the controller, then the plate stands for 8 s with every drive holding its last command, and is judged.
* **Verdict**: accepted or rejected, then the time score. `run` prints every rule with pass or fail, when it broke and why, the measured numbers and the time score, and writes them to `result.json` in the main track's layout; `submit` writes the same for the held-out seeds.
* **What differs**: the robot is yours, it costs money, and your controller reads only its own encoders and the sensors you bought. A policy on the main track is handed object poses and millilitres at every step; yours is not.

What the controller receives as `info["task"]` (seed 0; `targets`, when present, change with the seed; `agar_ml_at_start` and `agar_c_at_start`, this seed's two start quantities, are added when the episode starts):

```json
{
 "id": "t6_plate",
 "time_limit_s": 60.0,
 "bench": {
  "x": [
   0.0,
   0.9
  ],
  "y": [
   -0.8,
   0.8
  ],
  "top_z": 0.0
 },
 "objects_nominal": {
  "dish_base_00": [
   0.34,
   0.0,
   0.0
  ],
  "dish_lid_00": [
   0.34,
   0.0,
   0.0076
  ],
  "flask": [
   0.5,
   0.0,
   0.0
  ],
  "alcohol_lamp": [
   0.262,
   0.0,
   0.0
  ]
 },
 "position_jitter_m": 0.003,
 "labware": {
  "dish_base": {
   "radius": 0.0435,
   "height": 0.0142,
   "mass_kg": 0.009
  },
  "dish_lid": {
   "radius": 0.04575,
   "height": 0.0075,
   "mass_kg": 0.0082,
   "sits_at_z_above_base_origin": 0.0076
  },
  "stack_pitch": 0.0151,
  "flask": {
   "base_radius": 0.0525,
   "neck_radius": 0.017,
   "rim_bead_radius": 0.019000000000000003,
   "height": 0.18,
   "neck_starts_at_z": 0.144,
   "empty_mass_kg": 0.1956
  },
  "additive_vessel": {
   "base_radius": 0.0255,
   "neck_radius": 0.011,
   "rim_bead_radius": 0.013,
   "height": 0.078,
   "neck_starts_at_z": 0.06,
   "empty_mass_kg": 0.0291
  },
  "crush_limit_n": 15.0,
  "break_limit_n": 150.0
 },
 "control_dt_s": 0.02,
 "stand_s": 8.0,
 "target_ml": 20.0,
 "accepted_ml": [
  15.0,
  25.0
 ],
 "agar_ml": 150.0,
 "agar_ml_tolerance": 0.03,
 "flame_xy": [
  0.262,
  0.0
 ],
 "lamp": {
  "radius": 0.027,
  "height": 0.06
 },
 "rules": [
  {
   "id": "open_time",
   "judged": "during",
   "text": "The dish is open (lid off its base) for no longer than 5 s in total."
  },
  {
   "id": "dish_near_flame",
   "judged": "during",
   "text": "While the dish is open it stays within 10 cm of the flame."
  },
  {
   "id": "pour_near_flame",
   "judged": "during",
   "text": "Agar leaves the flask within 10 cm of the flame."
  },
  {
   "id": "lid_never_down",
   "judged": "during",
   "text": "The lid is never put down: off the dish, it touches nothing but the gripper."
  },
  {
   "id": "lid_faces_down",
   "judged": "during",
   "text": "The inside of the lid keeps facing down (tilt under 45 degrees)."
  },
  {
   "id": "no_touch",
   "judged": "during",
   "text": "The flask never touches the dish or its lid."
  },
  {
   "id": "intact",
   "judged": "during",
   "text": "Nothing is broken: no knock over 150 N on the flask, no more than 15 N from a gripper on the dish or its lid, squeezing or pressing."
  },
  {
   "id": "no_collision",
   "judged": "during",
   "text": "The arms hit nothing: not the bench, the lamp or each other, and they touch labware with their fingertips only (contact over 2 N)."
  },
  {
   "id": "fill",
   "judged": "end",
   "text": "The dish holds 15 to 25 mL (target 20 mL)."
  },
  {
   "id": "coverage",
   "judged": "end",
   "text": "Agar covers at least 97% of the dish floor."
  },
  {
   "id": "spill",
   "judged": "end",
   "text": "No more than 3 mL is spilled."
  },
  {
   "id": "pour_temperature",
   "judged": "end",
   "text": "The agar was poured between 45 and 60 C."
  },
  {
   "id": "closed",
   "judged": "end",
   "text": "The plate ends closed: lid seated, dish upright and at rest, gripper off."
  },
  {
   "id": "flask_returned",
   "judged": "end",
   "text": "The flask ends upright on the bench, released."
  }
 ],
 "numbers": {
  "max_open_s": 5.0,
  "flame_radius_m": 0.1,
  "lid_max_tilt_deg": 45.0,
  "target_ml": 20.0,
  "fill_window_ml": [
   15.0,
   25.0
  ],
  "min_coverage": 0.97,
  "max_spill_ml": 3.0,
  "pour_temperature_c": [
   45.0,
   60.0
  ],
  "break_force_n": 150.0,
  "crush_force_n": 15.0,
  "collision_force_n": 2.0,
  "touch_force_n": 0.05
 }
}
```

## The controller

One Python file. It may import `math`, `numpy` and a few standard-library modules, nothing else.

```python
def setup(info):      # optional, once
    ...
def step(obs):        # every 20 ms of simulated time
    return {"lift": 0.05, "cup": 1}      # one number per actuated part, by part id
```

* `info["dt"]`: 0.02. `info["task"]`: this brief as data (targets, nominal object positions,
  labware dimensions). `info["robot"]`: where every part, port and joint of your design is at the
  zero configuration, in the bench frame.
* `obs["t"]`: seconds since the start. `obs["joints"][part_id]`: encoder reading of each actuated
  part (position, gap, wheel speed, or 1/0 for a vacuum cup's seal). `obs["sensors"][part_id]`:
  one reading per sensor in the design.
* Return `{"done": True}` along with the commands to end the episode early.
* Missing commands keep their last value. Commands are clipped to the part's range.

## The bench frame

Origin on the bench top at the middle of the near edge. +X goes across the bench away from you
(0 to 0.90 m), +Y to the left (-0.80 to 0.80 m), +Z up. Positions the brief calls *nominal* are
shifted per seed by up to the stated jitter; the controller is told the nominal ones.

