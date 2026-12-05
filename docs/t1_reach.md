# t1_reach: Bring-up: touch three points

Three points float above the bench. Bring any part of the robot within 15 mm of the first and keep it there for 0.5 s, then the second, then the third. Their exact positions change with the seed and are given to the controller in info['task']['targets'] (bench frame, metres).

**Scoring.** score = points reached in order / 3.

**Budget** $400 · **time limit** 30 s · **position jitter** ±0 mm per axis

You may simulate 30 times on the practice seeds (0 to 4) before submitting. A submission is scored on 20 other seeds.

What the controller receives as `info["task"]` (seed 0; `targets`, when present, change with the seed):

```json
{
 "id": "t1_reach",
 "time_limit_s": 30.0,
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
 "objects_nominal": {},
 "position_jitter_m": 0.0,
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
 "targets": [
  [
   0.32731745855783484,
   -0.22075171889059528,
   0.22147798244903108
  ],
  [
   0.47814899815294165,
   0.07728260141015462,
   0.09608996380760357
  ],
  [
   0.20491220339325145,
   0.2613935200504591,
   0.3076984020848763
  ]
 ],
 "target_radius_m": 0.015,
 "dwell_s": 0.5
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
(0 to 0.70 m), +Y to the left (-0.70 to 0.70 m), +Z up. Positions the brief calls *nominal* are
shifted per seed by up to the stated jitter; the controller is told the nominal ones.

