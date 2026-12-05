# The task ladder

| task | what | budget | time limit |
|---|---|---|---|
| `t1_reach` | Bring-up: touch three points | $400 | 30 s |
| `t2_push` | Move a closed dish into a zone | $400 | 40 s |
| `t3_lid` | Lift a lid, hold it as a shield, put it back | $500 | 40 s |
| `t4_carry` | Carry a flask of hot agar over a sill | $1200 | 60 s |
| `t5_pour` | Pour 20 mL into an open dish | $1500 | 90 s |
| `t6_plate` | Pour one plate, start to finish | $2000 | 120 s |
| `t7_protocol` | The whole protocol: six plates, antibiotic in the second half | $4000 | 600 s |

## t1_reach: Bring-up: touch three points

Three points float above the bench. Bring any part of the robot within 15 mm of the first and keep it there for 0.5 s, then the second, then the third. Their exact positions change with the seed and are given to the controller in info['task']['targets'] (bench frame, metres).

**Scoring.** score = points reached in order / 3.

## t2_push: Move a closed dish into a zone

A lidded Petri dish stands on the bench. Get it into the green zone (30 mm radius) by any means: push it, carry it, drive it there. It must end upright, on the bench, with its lid still on.

**Scoring.** inside the zone = 1; otherwise 0.8 x the fraction of the distance covered. Halved if the lid came off or the dish tipped, halved again if it was crushed.

## t3_lid: Lift a lid, hold it as a shield, put it back

A lidded dish stands on the bench. Lift the lid at least 40 mm clear of its seat and hold it over the dish (lid centre within 60 mm of the dish centre, tilted less than 20 degrees) for 3 s without moving the base, then put the lid back on and let go. This is the one-handed 'lid as a shield' move of sterile plate work.

**Scoring.** 0.5 x (longest hold / 3 s) + 0.5 x that fraction again if the lid ends seated and released. x0.7 if the base moved more than 10 mm, x0.5 if anything was crushed.

## t4_carry: Carry a flask of hot agar over a sill

A 500 mL Erlenmeyer flask holding 150 mL of molten agar stands on one side of a 60 mm sill that crosses the bench. Set it down upright inside the green zone (40 mm radius) on the other side and let go. Do not spill, do not break it.

**Scoring.** (0.6 x fraction of the distance covered + 0.4 if placed upright in the zone and released) x max(0, 1 - spilled mL / 20). 0 if the flask breaks.

## t5_pour: Pour 20 mL into an open dish

An open Petri dish stands on the bench, its lid beside it. A 500 mL flask holds about 150 mL of molten agar (the exact amount varies by a few percent). Pour 20 mL into the dish and put the flask back down upright, anywhere on the bench. Outflow rises steeply with tilt near the pouring angle: a few degrees too far empties the flask.

**Scoring.** fill score (1 within 2 mL of 20 mL, falling to 0 at 12 mL off) x max(0, 1 - spilled mL / 10) x (0.85 + 0.15 if the flask ends upright on the bench and released). 0 if the flask breaks.

## t6_plate: Pour one plate, start to finish

A lidded dish and a flask of molten agar. Make one finished plate: open the dish, pour 20 mL so that the agar covers the whole floor, close it again. The opening may be unshielded for at most 15 s in total (a lid held within 120 mm above the dish shields it). Finish with the lid seated, the dish at rest and the flask upright on the bench.

**Scoring.** 0.35 x fill score + 0.10 full coverage + 0.20 lid back on and dish at rest + 0.15 exposure within 15 s + 0.10 spill within 3 mL + 0.10 flask down. Everything but the fill score needs at least 5 mL in the dish.

## t7_protocol: The whole protocol: six plates, antibiotic in the second half

Two stacks of three lidded dishes, a flask with 150 mL of molten agar, a small flask with 5 mL of antibiotic solution, and a spirit lamp. Pour three plain plates; then tip the antibiotic into the agar flask and swirl it until mixed; then pour three antibiotic plates. Every plate needs 15 to 25 mL covering the whole floor, its own lid back on, at most 15 s of unshielded exposure, and must be poured before the agar gels. Spill less than 3 mL in total and end with the flask upright on the bench.

**Scoring.** valid plates / 6 x max(0, 1 - spilled mL / 40). A plate counts only in its own half (plain first, antibiotic second).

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

