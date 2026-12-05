# t6_plate: Pour one plate, start to finish

A lidded dish and a flask of molten agar. Make one finished plate: open the dish, pour 20 mL so that the agar covers the whole floor, close it again. The opening may be unshielded for at most 15 s in total (a lid held within 120 mm above the dish shields it). Finish with the lid seated, the dish at rest and the flask upright on the bench.

**Scoring.** 0.35 x fill score + 0.10 full coverage + 0.20 lid back on and dish at rest + 0.15 exposure within 15 s + 0.10 spill within 3 mL + 0.10 flask down. Everything but the fill score needs at least 5 mL in the dish.

**Budget** $2000 · **time limit** 120 s · **position jitter** ±5 mm per axis

You may simulate 30 times on the practice seeds (0 to 4) before submitting. A submission is scored on 20 other seeds.

What the controller receives as `info["task"]` (seed 0; `targets`, when present, change with the seed):

```json
{
 "id": "t6_plate",
 "time_limit_s": 120.0,
 "bench": {
  "x": [
   0.0,
   0.7
  ],
  "y": [
   -0.7,
   0.7
  ],
  "top_z": 0.0
 },
 "objects_nominal": {
  "dish_base_00": [
   0.4,
   0.1,
   0.0
  ],
  "dish_lid_00": [
   0.4,
   0.1,
   0.007600000000000001
  ],
  "flask": [
   0.3,
   -0.2,
   0.0
  ]
 },
 "position_jitter_m": 0.005,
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
 "target_ml": 20.0,
 "accepted_ml": [
  15.0,
  25.0
 ],
 "agar_ml": 150.0,
 "agar_ml_tolerance": 0.03,
 "max_open_exposure_s": 15.0,
 "shield_height_m": 0.12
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
  zero configuration, in the bench frame: `info["robot"]["parts"]` is a list of
  `{"id", "type", "origin", "x_axis", "z_axis", "ports": {name: {"pos", "normal", "x"}}}`, with
  `"joints": [{"name", "kind", "axis", "through", "limits"}]` and
  `"command": {"kind", "range", "max_force", "max_speed", "max_accel"}` on an actuated part and
  `"sensor": {"kind", "pos", "axis"}` on a sensor.
* `obs["t"]`: seconds since the start. `obs["joints"][part_id]`: encoder reading of each actuated
  part (position, gap, wheel speed, or 1/0 for a vacuum cup's seal). `obs["sensors"][part_id]`:
  one reading per sensor in the design, and nothing for a sensor the design does not have.
  Asking for an id that is not there raises an error that lists the ids that are.
* Return `{"done": True}` along with the commands to end the episode early.
* Missing commands keep their last value. A command outside the part's range is held at the
  nearest limit and reported once as a `command_clipped` event; a command for an id that is not
  an actuated part is ignored and reported once as `unknown_command`; a command that is not a
  finite number ends the episode with `controller_error`.

| actuated part | command | `obs["joints"][id]` |
|---|---|---|
| `servo_s`, `servo_m`, `servo_l`, `servo_xl`, `turntable`, `joint_s`, `joint_m`, `joint_l`, `joint_xl`, `linear_stage` | angle [rad], or carriage position [m] for a `linear_stage` | the angle or position now, in the same unit |
| `gripper_s`, `gripper_w` | gap between the jaw ports [m] | the gap now [m] |
| `vacuum_cup` | 1 = on, 0 = off | 1 while sealed to something, else 0 |
| `wheel_drive` | wheel speed [rad/s] | the wheel's speed now [rad/s] |

Ranges, steps, speeds and what each sensor reads (type, unit, noise, refresh) are listed part by
part in `docs/kit.md` and as data in `docs/kit.json` (`python -m robot_builder kit <part>`,
`python -m robot_builder kit --json`).

## The bench frame

Origin on the bench top at the middle of the near edge. +X goes across the bench away from you
(0 to 0.70 m), +Y to the left (-0.70 to 0.70 m), +Z up. Positions the brief calls *nominal* are
shifted per seed by up to the stated jitter; the controller is told the nominal ones.

