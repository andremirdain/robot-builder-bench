# Reference arm for `t5_pour`: four joint modules, two links, a column

The first machine built of the kit's industrial arm parts that has been run in scored episodes.
It picks up the flask of molten agar, pours 20 mL into the open dish and stands the flask back on
the bench. Simulation only; every number below is from a command that was run.

The arm was built and scored on kit version 0.4. The kit is now at 0.5. On kit 0.5 `check` and
`verify` print the same lines as below (same prices, masses and verdict), the arm's tests pass,
and practice seeds 0 and 1 were run again with the same score, millilitres and simulated seconds.
Practice seeds 2 to 4 and both `submit` runs are from kit 0.4 and were not repeated on kit 0.5.

| | |
|---|---|
| Task | `t5_pour`, budget $1,500, time limit 90 s |
| Cost | $1,442.30 (12 parts, 3.500 kg) |
| `verify --payload 0.35` | `VERDICT: PASS`, all six checks PASS |
| `run`, practice seeds 0 to 4 (kit 0.4; seeds 0 and 1 again on kit 0.5, same numbers) | score 1.000 on each, 19.75 to 20.42 mL in the dish, 0 mL spilled |
| `submit`, 20 held-out seeds, first run (kit 0.4) | mean score 0.950: 19 of 20 solved at 1.000 (19.34 to 20.66 mL, 0 mL spilled); one stopped by the evaluator's wall-clock limit on the controller, 1 simulated second in (see Scores) |
| `submit`, same files, second run (kit 0.4) | mean score 1.000: 20 of 20 solved (19.34 to 20.66 mL, 0 mL spilled) |

![Seed 0 as the simulator draws it](seed0_strip.png)

The picture is the strip `run` wrote for seed 0 (the simulator's own drawing).

## Parts

From `python -m robot_builder check reference/t5_pour_arm/design.json --task t5_pour`:

| id | part | price | mass | size |
|---|---|---|---|---|
| `base` | `base_plate` | $20.00 | 900.0 g | |
| `column` | `tube` | $20.50 | 174.4 g | size 50, length 0.15 m |
| `pan` | `joint_s` | $240.00 | 360.0 g | |
| `shoulder` | `joint_m` | $460.00 | 660.0 g | |
| `upper` | `arm_link` | $41.00 | 295.9 g | size 64, far 50, length 0.20 m |
| `elbow` | `joint_s` | $240.00 | 360.0 g | |
| `fore` | `arm_link` | $32.80 | 201.9 g | size 50, length 0.12 m |
| `cell` | `load_cell` | $45.00 | 30.0 g | |
| `wrist` | `joint_s` | $240.00 | 360.0 g | |
| `hand` | `gripper_s` | $85.00 | 100.0 g | |
| `finger_l`, `finger_r` | `finger_vee` | $9.00 each | 29.0 g each | length 0.05 m, width 0.02 m |
| | **total** | **$1,442.30** | **3.500 kg** | budget $1,500: `within budget` |

Every axis is a joint module; there is no servo in it. The four modules alone are $1,180 of the
$1,500, which is why the pan is a `joint_s` under a `joint_m` shoulder: the showcase four-axis arm
(`examples/showcase/desktop_four_axis.json`, two `joint_m` and two `joint_s`) costs $1,585.80 and
`check` reports it `OVER BUDGET` for this task.

## How it is put together

`base.top` <- `column` <- `pan` (by `base`, axis upright) <- `shoulder` (`with: "side"`, axis level)
<- `upper` (`with: "a-"` on the horn) <- `elbow` (by `base` on `upper.b-`) <- `fore` (`with: "a-"`)
<- `cell` (on `fore.end`, in line with the forearm) <- `wrist` (`with: "side"`, axis level and
parallel to the elbow's) <- `hand` (on `wrist.horn`) <- two V fingers.

* Shoulder, elbow and wrist axes are parallel, so the arm works in an upright plane that the pan
  turns. The upper arm is 0.20 m between axes, elbow to wrist axis 0.19 m, the shoulder axis
  0.25 m above the bench.
* The gripper sits on the wrist's output flange. The wrist axis therefore runs through the neck
  it holds: pan, shoulder and elbow place the neck, the wrist alone tips the flask.
* The flask hangs 0.145 m to the side of the pan axis, so it swings past the arm, not into it. In
  the seed-0 episode the only parts of the robot that touched anything were the two fingers, on the
  flask (peak contact force 13.8 N; a flask breaks at 150 N). That was measured with a contact
  probe in a development run, not by `run`.
* The load cell is between the forearm and the wrist. It carries the wrist, the gripper and the
  flask and reads the pull along the forearm.

## Hardware check

`python -m robot_builder verify reference/t5_pour_arm/design.json --payload 0.35` (the flask weighs
0.1956 kg empty and 0.346 kg with 150 mL of agar, 0.350 kg with the 3 % more a seed can give it):

```text
[PASS] 1 joint holding loads: highest use 35 % at `elbow`
    pan            joint_s             0 N m       0 N m     5 N m    0 %  PASS
    shoulder       joint_m           2.3 N m    4.84 N m    14 N m   35 %  PASS
    elbow          joint_s         0.756 N m    1.76 N m     5 N m   35 %  PASS
    wrist          joint_s             0 N m       0 N m     5 N m    0 %  PASS
    hand           gripper_s      3.17e-06 N     0.431 N      30 N    1 %  PASS
[PASS] 2 frame stiffness and strength: load point moves 0.66 mm at worst (limit 2 mm warn, 10 mm fail)
[PASS] 3 first natural frequency: 13.9 Hz with joint give, 42.5 Hz with joints locked, payload on board
[PASS] 4 tip-over: bolted base; bolt strength is not judged (the kit has no bolt data)
[PASS] 5 printed parts (rough estimate): no printed part carries load
[PASS] 6 end effector hold: `hand`: 3.43 N of 60 N (6 %)

VERDICT: PASS
```

(Output trimmed to the verdict lines and the joint table.) The lowest safety factor of a tube is
75.7, in `upper`. The check used the start pose and 41 of 64 sampled poses (23 dropped because
parts overlap or dip into the bench). With `--payload 0.3501 --poses 256` the verdict is also PASS;
the load point then moves 1.71 mm at the worst of 179 poses, still under the 2 mm warning line.
`verify` puts the payload at the grasp centre; a real flask hangs its weight about 0.1 m below the
jaws, which the check does not model. The wrist reads 0 N m for that reason.

## Scores

`python -m robot_builder run reference/t5_pour_arm/design.json reference/t5_pour_arm/controller.py --task t5_pour --seed N`:

| seed | score | in the dish | spilled | flask down, upright, released | simulated |
|---|---|---|---|---|---|
| 0 | 1.000 | 19.83 mL | 0.0 mL | yes | 45.38 s |
| 1 | 1.000 | 19.75 mL | 0.0 mL | yes | 45.36 s |
| 2 | 1.000 | 19.97 mL | 0.0 mL | yes | 45.42 s |
| 3 | 1.000 | 20.42 mL | 0.0 mL | yes | 44.96 s |
| 4 | 1.000 | 19.89 mL | 0.0 mL | yes | 45.16 s |

Each ended `controller_done`, `reached: 8 of 8 (solves)`, with no events (nothing crushed or broken).
The table is from kit 0.4. Seeds 0 and 1 were run again on kit 0.5 and gave the same rows
(1.000, 19.83 mL, 0.0 mL spilled, 45.38 s; 1.000, 19.75 mL, 0.0 mL spilled, 45.36 s).

`python -m robot_builder submit ... --task t5_pour` (20 held-out seeds) was run twice on the same two
files, both times on kit 0.4; it has not been run on kit 0.5. The second line of each block is in
the form `submit` printed then; it now prints the number of episodes solved beside the lowest
rung. The first run, as printed:

```text
t5_pour: mean score 0.950 (95% interval 0.850 to 1.000) over 20 held-out seeds
success rate 0.95; reached 5 of 8 (controller_loads); cost $1442.3 of $1500
episodes ended: controller_done x19, controller_too_slow x1
```

(The fourth line, the path of the result file, is left out.) Per seed, from that file:

* 19 episodes scored 1.000 and ended `controller_done`: 19.34 to 20.66 mL in the dish, 0.0 mL
  spilled, flask down, upright and released in each.
* Seed 10017 scored 0. It ended `controller_too_slow` at 1.04 simulated seconds, with the event
  `the controller has used 7.8 s of wall-clock time`, before the arm had reached the flask
  (0.0 mL in the dish, 0.0 mL spilled, nothing broken).
* `reached 5 of 8` is the lowest rung over the 20 episodes, so it is that one episode's.

The evaluator allows a controller 5 s of wall-clock time plus 1 s per simulated second. This
controller's `setup` takes 9 ms of processor time (measured five times), and on the five practice
seeds a whole episode used 1.06 to 2.15 s of the 50 s it is allowed. `submit` ran on a shared machine
whose load average read between 30 and 74 at eight checks during the run; the 20 episodes took
33 minutes. That points at the wall-clock limit meeting a stalled machine, not at the arm, but the
number above is what `submit` printed and it stands as the first result.

The second run was started when the first had ended, with nothing changed, and printed:

```text
t5_pour: mean score 1.000 (95% interval 1.000 to 1.000) over 20 held-out seeds
success rate 1.00; reached 8 of 8 (solves); cost $1442.3 of $1500
episodes ended: controller_done x20
```

The 19 seeds solved in the first run gave the same score and the same millilitres, seed for seed.
Seed 10017 scored 1.000 with 19.66 mL in the dish and 0.0 mL spilled. Over all 20: 19.34 to
20.66 mL in the dish, 0.0 mL spilled, flask down in each. The load average read 39 when this run
started and 19 when it ended, 21 minutes later.

How it was developed: 14 simulations were run before `submit`, all on practice seeds 0 to 4. Six
uncounted development runs and one for a first film came first (the first version already scored
1.000 on all five seeds; the set-down was then changed). With the files as committed: one test
episode, the 5 counted `run`s above (`simulations used on t5_pour: 5 of 30`) and one for the film.
No held-out seed was simulated before `submit`.

## What it senses and how it doses

The controller reads five encoders (four joints and the jaw gap) and one sensor, the load cell.
It does not see the flask or the dish: it goes to the nominal positions of the task brief, and the
V jaws centre a neck that stands up to 5 mm off.

* **Weight.** The cell reads the pull along its own axis. The controller knows from its encoders
  how far that axis leans from plumb and divides by the cosine. In the pouring pose the forearm
  hangs plumb (the base stands where that comes out so), and the cell reads the weight directly.
* **Dosing**, as in `reference/t5_pour`: tip to 84 degrees, where nothing flows yet (with 145.5
  to 154.5 mL in this flask the liquid model starts to flow between 88.6 and 89.1 degrees), lower
  the neck to 85 mm above the bench, wait 3.5 s and take the weight as tare. Then turn the wrist
  alone at 1 degree/s until 2 g have left, then at 0.4 degree/s only while the stream is under
  3 g/s. When the weight lost, corrected for the half second the filter lags, reaches 20 g less a
  tenth of a second of flow, tip back to 84 degrees at 120 degree/s. On the five practice seeds
  the controller stopped at 19.77 to 19.92 g by its own reckoning and the dish held 19.75 to
  20.42 mL.
* **Setting down.** The last 6 mm are taken at 10 mm/s; the hand opens when the cell has lost a
  newton, that is when the bench has taken part of the flask's weight. On seed 0 that came before
  the hand was back at the height it had picked the flask up at (the arm gives a little under the
  load); without it the hand stops 1.5 mm below that height.

## The controller

`controller.py` imports `math` and `numpy` only. It builds its kinematics from `info["robot"]`:
the axis of each of the four joints and a point on it, at the zero configuration. Forward
kinematics is the product of the four rotations; inverse kinematics is damped least squares on
(neck x, y, z, tip angle) with a numerical Jacobian. `tests/test_robot_builder_reference_arm.py`
checks the forward kinematics against the simulator's own (within 0.2 mm at 8 random poses).

The episode: swing over the flask (joint space), come down on the neck (straight line), close,
lift 50 mm, swing to the dish, tip, lower, tare, pour, tip back, lift, level, swing back, set down
by feel, open, retreat, return to the start pose. Joint-space moves peak at 1 rad/s (the joints
are rated 4 and 5 rad/s), straight moves at 0.06 m/s.

## Known weaknesses

* **Blind.** No camera: positions come from the brief. It has been run only with the ±5 mm
  position jitter of this task.
* **One working posture.** The inverse kinematics follows one family of poses (elbow up, forearm
  hanging) from a fixed seed. The paths were chosen by hand for this bench layout; the controller
  plans around nothing and checks no collisions.
* **The flask turns in the jaws.** On seed 0 the simulator's trace has the flask at 82.9 degrees
  when the hand had reached 84 (t = 11 s), and at 83.9 by the end of the tare (t = 18 s). The pour
  is closed on weight, so this shifts when flow begins, not how much is poured.
* **Dosing spread.** 19.75 to 20.42 mL on practice seeds against a window of 18 to 22 mL. The
  largest miss, +0.63 mL more in the dish than the controller's own count, was on the fullest
  flask (seed 3).
* **A small pan joint.** A `joint_s` carries the whole arm because the budget does not stretch to
  a second `joint_m`. `verify` passes it, but 67 % of the give in the slowest sway (13.9 Hz) is the
  pan's drive, and the bearing stiffness `verify` uses for it is an assumed value.
* **Exposed to the evaluator's clock.** The controller is given wall-clock time, not processor
  time. In the first of two `submit` runs, one held-out episode of 20 was stopped for it on a loaded
  machine (see Scores). The
  controller solves its inverse kinematics numerically on every step of a straight move (1.8 ms
  of processor time a step, measured), which is more than a table of joint angles would cost.
* **Budget.** $57.70 is left of $1,500: no room for a camera ($160), and a balance could not go
  under the dish anyway (`check` refuses a `scale` there: it overlaps the dish the task has put
  on the bench).
* **Simulation only**, rigid links, the reduced-order liquid model: see the main README.

## Reproduce

```bash
python -m robot_builder check reference/t5_pour_arm/design.json --task t5_pour
python -m robot_builder verify reference/t5_pour_arm/design.json --payload 0.35
python -m robot_builder run reference/t5_pour_arm/design.json reference/t5_pour_arm/controller.py --task t5_pour --seed 0
python -m robot_builder submit reference/t5_pour_arm/design.json reference/t5_pour_arm/controller.py --task t5_pour
python -m pytest tests/test_robot_builder_reference_arm.py -q
```
