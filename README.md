# Robot Builder Bench: design the robot, then run it

Most robot benchmarks hand a model a finished arm and ask it to drive it. This one hands the model
a kit of 36 priced part types and a job at a lab bench (steps of pouring agar plates), and the
model has to design the machine as a JSON file and write the controller for it. The result is
scored in simulation (MuJoCo physics) on the physical outcome (millilitres in the dish, spills,
broken glass), under a cost budget.

Why this is a harder and more honest test than driving a given arm:

- **The design is part of the test.** Reach, payload, gripper and sensors are not chosen by a
  person beforehand. The model chooses them, and every choice has a price that counts against the
  task budget.
- **Sensing is bought.** The controller reads the encoders of its own actuators and the sensors in
  its design, nothing else. No object positions, no liquid volumes, unless a sensor measures them.
- **Catalogue numbers are enforced.** Mass loads the joints, drives saturate at their rated force
  and speed, commands and encoder readings are quantised, sensor readings carry their rated noise.
- **The score is physical.** It comes from the simulated outcome, never from what the model says
  it did. Every result also names the rung it reached, from 0 (unreadable design) to 8 (solves
  the task), so "did not assemble" and "ran and missed" are different results.
- **It has to carry over.** Object positions shift by a few millimetres per seed (one random
  variation of the scene), and the record is scored on 20 held-out seeds the designer never ran.

![The part types of the kit, path-traced](media/robot_builder/kit_parts.jpg)

![Nine machines assembled from the one kit](media/robot_builder/robots_studio.jpg)

![The hardware check on a six-axis arm, and its verdict for every machine](media/robot_builder/hardware_check.jpg)

![A six-axis arm built from joint modules, links and a column, path-traced](media/robot_builder/stills/six_axis_arm_pathtraced.png)

**Films and more stills** are in [`media/robot_builder/`](media/robot_builder/README.md): every part of the kit and its
ports, one arm assembled and re-assembled, 48 machines from the one kit, the hardware check on a weak
and a stiff arm, and the two reference machines doing their tasks. That page says for each file how
it was made and what it does not show.

**Branches.** `main` holds the bench itself (`wetlab_bench`: two stock arms, same protocol), `eval`
its evaluation bench. This branch is the robot-assembly track: `robot_builder/` plus `wetlab_arena/`.

Simulation only so far. Read [What is and is not verified](#what-is-and-is-not-verified) before
quoting a number.

## The thought behind it

```mermaid
flowchart TD
    Q["Can a model engineer a machine for a job,<br/>not just drive one it was handed?"]

    subgraph GIVEN["What the model is given"]
        direction LR
        TASK["A lab task<br/>pour 20 mL of agar, lift a lid, run a protocol"]
        KIT["A parts kit<br/>36 part types: mass, price, limits, noise<br/>printed parts of any shape, sensors chosen for the job"]
        BUDGET["A budget<br/>dollars for parts, a fixed number of simulation runs"]
    end

    subgraph DOES["What the model does"]
        direction LR
        DESIGN["Designs the machine<br/>one JSON file, parts bolted port to port"]
        CHECK["Checks it assembles<br/>check"]
        VERIFY["Checks the hardware<br/>verify: joint loads, beam FEA,<br/>natural frequency, tip-over"]
        PROGRAM["Writes the controller<br/>it sees only its own encoders and the sensors it paid for"]
        DESIGN --> CHECK --> VERIFY --> PROGRAM
    end

    subgraph JUDGED["How it is judged"]
        direction LR
        SIM["Physics simulation<br/>rated torques and speeds, sensor noise,<br/>liquid, glass that breaks"]
        SCORE["Score is the physical outcome<br/>millilitres in the dish, spills, breakage, cost"]
        LADDER["Rung reached, 0 to 8<br/>then 20 held-out seeds"]
        SIM --> SCORE --> LADDER
    end

    Q --> GIVEN
    GIVEN --> DESIGN
    PROGRAM --> SIM
    VERIFY -. "too weak: redesign, costs nothing" .-> DESIGN
    SCORE -. "missed: redesign or reprogram, costs a run" .-> DESIGN
    LADDER --> REAL["Every part stands for a real part,<br/>so a design is also a shopping list.<br/>Next step: build one. Not done yet."]

    classDef question fill:#16181c,stroke:#16181c,color:#ffffff
    classDef next fill:#fff4ec,stroke:#d65c1e,color:#16181c
    class Q question
    class REAL next
```

## Quick start

```bash
git checkout robot-assembly
pip install "mujoco==3.12.0" numpy torch pillow imageio imageio-ffmpeg pytest
```

Run everything from the repository root as `python -m robot_builder`. No script is installed
(`pyproject.toml` packages only `wetlab_arena`); the tool's own messages and `docs/` name every
command as `python -m robot_builder ...`. Tested with Python 3.12, MuJoCo 3.12.0 and torch 2.15 on
a laptop CPU. `torch` is needed only by the tasks with liquid (t4 to t7), `imageio` only by
`--video`.

```bash
python -m robot_builder kit                                            # the parts catalogue
python -m robot_builder task t3_lid                                    # one task brief
python -m robot_builder check reference/t3_lid/design.json --task t3_lid
python -m robot_builder run reference/t3_lid/design.json reference/t3_lid/controller.py --task t3_lid --seed 0
```

The last command simulates one episode in about a second, writes `runs/t3_lid_seed0/`
(`result.json`, `strip.png`, `final.png`), counts the run in `.rbb/ledger.json` (both in the
current folder; change it with `--workdir`) and prints:

```text
task t3_lid seed 0: score 1.000  success True  ended controller_done  (6.76 s simulated)
reached: 8 of 8 (solves)
```

## The loop a model follows

| Step | Command | What it gives |
|---|---|---|
| 1. Read the kit | `python -m robot_builder kit [PART] [--json]` | every part: price, mass, parameters, ports (mounting faces), limits |
| 2. Read the task | `python -m robot_builder tasks`, `python -m robot_builder task TASK [--json]` | goal, scoring, budget, what the controller is told |
| 3. Write `design.json` | | see [The design file](#the-design-file) |
| 4. Check it | `python -m robot_builder check design.json [--task TASK] [--seed N] [--render PNG]` | every error at once, bill of materials, where each part, port and joint axis ended up; with `--task`: budget and start-pose overlaps; `--render`: a four-view picture |
| 5. Verify the hardware | `python -m robot_builder verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed N] [--json]` | PASS, WARN or FAIL for joint loads, flex, stress, natural frequency, tip-over; no simulation, not counted. See [Hardware verification](#hardware-verification) |
| 6. Write `controller.py`, practise | `python -m robot_builder run design.json controller.py --task TASK [--seed N] [--video] [--out DIR] [--no-pictures] [--workdir DIR]` | one episode on a practice seed (0 to 4): score, rung, events, a ground-truth trace once per simulated second, pictures. At most 30 simulated runs per task |
| 7. Submit | `python -m robot_builder submit design.json controller.py --task TASK [--seeds N] [--out FILE] [--workdir DIR]` | mean score with a 95 % interval on 20 held-out seeds, how many episodes solved and the lowest rung over them, written to `submission_TASK.json` with every episode's score, ending, rung and simulated seconds |

`run --no-ledger` does not count the run and accepts any seed (for maintainers).
`python -m robot_builder docs` regenerates `docs/` (kit and task briefs) from the code; a test
fails when the committed files differ. `docs/kit.md` opens with the conventions (units, the design
file, how ports mate, what the simulation enforces), a side-by-side table of the servo and joint
module ladders and a guide, "Building an arm", with a complete six-line arm.

`result.json` and the `submit` summary record the kit version, the task, the seed, the design cost
and SHA-256 hashes of the design and of the controller, so a result can be traced to what produced
it. The same design, controller, task and seed give the same result. The kit is at version 0.5;
`docs/kit.md` lists what each version changed.

The controller is one Python file. It may import `math`, `numpy` and a few standard-library
modules, and it is called every 20 ms of simulated time (physics runs at 500 Hz):

```python
def setup(info):      # optional, once: info["task"] is the brief as data, info["robot"] the assembled design
    ...
def step(obs):        # obs["t"], obs["joints"][part_id], obs["sensors"][part_id]
    return {"lift": 0.05, "cup": 1}      # one number per actuated part, by part id; add "done": True to stop
```

Rungs, reported with every result: 0 unreadable, 1 parses, 2 assembles, 3 within budget, 4 stands
on the bench, 5 controller loads, 6 runs to the end, 7 scores above zero, 8 solves the task. A
design over budget stops at rung 2 and is not simulated. The rung of a `submit` is the lowest over
its episodes, so one failed episode sets it; `submit` prints the number of episodes solved beside
it.

## The kit

36 part types in six families. `python -m robot_builder kit` prints the full catalogue and
`python -m robot_builder kit servo_m` one part; that output is the source of truth. Lengths are in
metres, prices in notional US dollars.

| Family | Parts | Main figures |
|---|---|---|
| Structure | `base_plate`, `chassis`, `beam`, `plate`, `printed`, `arm_link`, `tube` | T-slot beam in 20, 30 or 40 mm section, cut to 0.03 to 1 m ($3 + $20/m, $4 + $32/m, $5 + $48/m); plate and chassis cut to size; steel base plate $20; round arm links and flanged columns in four sizes (below) |
| Actuators | `servo_s`, `servo_m`, `servo_l`, `servo_xl`, `joint_s`, `joint_m`, `joint_l`, `joint_xl`, `turntable`, `linear_stage` | servos 1.5, 4, 10, 30 N m stall at $22, $70, $190, $480; robot joint modules 5, 14, 36, 80 N m at $240, $460, $820, $1,350 (below); linear stage 80 N, 0.30 m/s, travel 0.05 to 0.8 m, $80 + $260/m; turntable 8 N m, continuous |
| Passive joint | `hinge` | free bearing with optional damping, travel limits and return spring |
| End effectors | `gripper_s`, `gripper_w`, `finger_flat`, `finger_vee`, `finger_tactile`, `vacuum_cup` | jaw gap 0 to 70 mm at 30 N per jaw, or 30 to 140 mm at 10 N; grippers are sold without fingers; the tactile finger reads its own grip force (it counts as a sensor); the cup holds 6 N |
| Locomotion | `wheel_drive`, `caster` | gearmotor with a 70 mm wheel, 0.8 N m, 15 rad/s |
| Sensors | `camera`, `load_cell`, `scale`, `distance`, `bumper`, `lidar`, `depth_camera`, `imu`, `force_torque`, `level` | tracking camera (positions of tagged labware, 10 Hz, about 1 mm noise); load cell (50 N, 1 gram-force noise); balance (2 kg, 0.01 g steps); range sensor (10 mm to 1 m, 1 mm noise); contact switch; and the six below |

**Two ways to build an arm from the same kit.** The cheap way is a hobby build: servos on T-slot
beams. The industrial way uses three part types that go together like the arm of a collaborative
robot:

| Part | What it is | Figures |
|---|---|---|
| `joint_s`, `joint_m`, `joint_l`, `joint_xl` | robot joint module: motor, strain-wave gear, output bearing, encoder and drive in one cast housing, cables through the hollow shaft | 50, 64, 80, 100 mm across; 5, 14, 36, 80 N m; 0.36 to 2.1 kg; $240 to $1,350; a full turn each way; full torque at 0.5 degrees of error (a servo: 2 degrees) |
| `arm_link` | round aluminium tube with a cast joint seat at each end, cut to length; the far seat may be a size smaller | tube 36, 46, 58 or 72 mm across; seats as wide as the joint they carry, so joint and link read as one housing |
| `tube` | round column with a bolt flange at each end | pedestals, SCARA columns, in-line forearms |

A joint mounts by its back (`base`: its axis stands on the parent face) or by its side boss
(`side`: its axis lies along it); a link bolts onto the joint's output by a seat face and carries
the next joint on its far seat. Six joints, two links and a pedestal make a six-axis arm, in one
JSON file, and any of them can be swapped for another size. What the extra money buys shows in the
hardware check, on the two six-axis arms in `examples/showcase/`: `six_axis_arm.json`, built of
joint modules, passes with 0.3 kg in its gripper (tool sag 1.85 mm at worst, first natural
frequency 14.2 Hz), where `six_axis_arm_servo.json`, the servo-and-beam build, gets a warning
(7.37 mm, 6.03 Hz); the two arms are not the same size or price ($3,234 against a few hundred
dollars), so read this as the class of result, not a controlled comparison. The verdict covers the
start pose and the sampled poses, not every pose the arm can reach. `verify` bends
arm links and columns as round tubes (closed thin-walled section).

**Sensors chosen for the job.** Six parts answer the questions a plate-pouring robot keeps asking:

| Question | Part | What it reads |
|---|---|---|
| How much agar is in the dish? | `level` ($320) | laser displacement along its beam, 30 to 300 mm, 0.1 mm noise. It sees the agar surface: 1 mL in a 90 mm dish raises it 0.17 mm, so the drop in the reading times the dish area is the volume poured |
| How hard am I squeezing? | `finger_tactile` ($38) | force on its pad, 0 to 50 N, 0.05 N noise. A dish cracks at 15 N |
| What is the wrist feeling? | `force_torque` ($780) | three forces and three torques between its two faces, 150 N and 5 N m range |
| How far is the flask tipped? | `imu` ($25) | acceleration, turn rate, and its own estimate of "up" and of its tilt in degrees |
| What is where, without tags? | `depth_camera` ($270) | a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz |
| What is around the machine? | `lidar` ($90) | 180 ranges around its axis, 30 mm to 4 m, 10 Hz |

Each is tested against a scene with a known answer (`tests/test_robot_builder_sensors.py`): a post at
a known distance for the lidar and the depth camera, 20 mL put in a dish for the level sensor
(read back as 20 mL within 0.5 mL), a gripper closing on a post for the tactile fingers, a known
weight and lever arm for the force/torque sensor, gravity for the inertial unit.

**Printed parts** (`printed`) can have any shape: up to 16 solids per part, each a box, cylinder,
sphere, convex hull of 4 to 32 points, extruded outline (concave allowed) or profile revolved about
Z. The material is PLA (rigid, friction 0.4, $0.12 per cm3) or TPU (rubbery, friction 1.0, $0.20
per cm3), plus $2 per part, with up to 6 extra ports where you put them. Walls under 1.5 mm are
refused. Use them for fingers, hooks, scoops, cradles and funnels.

**Limits per robot:** 64 parts, 16 actuated parts, 8 sensors, 10 printed parts. The robot must
start within 0.15 m of the bench edges (bench 0.70 x 1.40 m) and below 1.2 m. A dish or lid
squeezed or struck with more than 15 N cracks, a flask hit with more than 150 N breaks; both are
scored.

## The design file

A design is a tree of kit parts. Each part is either mounted on the bench or attached by one of
its ports to a port of another part. A **port** is a mounting face: a point, an outward normal and
a reference direction. This is the shipped lid lifter, `reference/t3_lid/design.json`, complete:

```json
{
  "name": "reference lid lifter",
  "parts": [
    {"id": "base", "type": "base_plate", "mount": {"xy": [0.30, -0.185], "yaw": 0}},
    {"id": "lift", "type": "linear_stage", "travel": 0.10, "attach": {"to": "base.top", "with": "end_a", "roll": 90}, "init": 0.05},
    {"id": "boom", "type": "beam", "length": 0.17, "attach": {"to": "lift.carriage"}},
    {"id": "cup", "type": "vacuum_cup", "attach": {"to": "boom.-x", "offset": [0.0730, 0.0]}}
  ]
}
```

| Key | Meaning |
|---|---|
| `id` | your name for the part (lower-case letters, digits, underscores). Commands and readings use it |
| `type` and parameters | a kit part and its cut-to-size parameters, here `travel` and `length` |
| `mount` | `{"xy": [x, y], "yaw": degrees}` puts a root part on the bench. Roots are `base_plate` and `scale` (bolted down) and `chassis` (free to move). A design needs at least one |
| `attach.to` | `"<parent id>.<port>"`: the parent's port this part goes on |
| `attach.with` | which of this part's own ports meets it; `base` if omitted. The two normals end up opposed |
| `attach.roll` | degrees about the parent port's normal. At 0 the two ports' reference directions line up |
| `attach.offset` | `[u, v]` in metres: slides the mate along the parent port, within the span the kit lists (a beam's side faces accept an offset along the beam). `with_offset` does the same on the child's port |
| `init` | start position of an actuated part: metres for a stage, radians for a servo, gap for a gripper |

Here the stage is mounted by its `end_a` port, so the rail stands on end; the beam grows out of
the carriage; the cup hangs from the beam's underside 73 mm from the middle of that face. Positions
are in the bench frame: origin on the bench top at the middle of the near edge, +X away from you,
+Y to the left, +Z up. `check` shows where everything ended up (output trimmed: the list of port
positions is left out):

```text
$ python -m robot_builder check reference/t3_lid/design.json --task t3_lid

reference lid lifter: 4 parts, 1.635 kg, $172.40

bill of materials
  base             base_plate     $   20.00    900.0 g
  lift             linear_stage   $  106.00    610.0 g  travel=0.1
  boom             beam           $    6.40     85.0 g  length=0.17
  cup              vacuum_cup     $   40.00     40.0 g

part             type           origin (x, y, z)           +Z axis             +X axis
base             base_plate     [0.3, -0.185, 0.0]         [0.0, 0.0, 1.0]     [1.0, 0.0, 0.0]
lift             linear_stage   [0.3, -0.2, 0.098]         [0.0, 1.0, 0.0]     [-0.0, 0.0, 1.0]
boom             beam           [0.3, -0.158, 0.048]       [0.0, 1.0, 0.0]     [-0.0, 0.0, 1.0]
cup              vacuum_cup     [0.3, -0.0, 0.038]         [0.0, -0.0, -1.0]   [0.0, 1.0, 0.0]

joints (bench frame): axis, a point on it, limits, command range
  lift: prismatic axis [-0.0, 0.0, 1.0] through [0.3, -0.2, 0.098] limits [0.0, 0.1] | command position [0.0, 0.1]

against t3_lid: budget $500, design $172.40 -> within budget
start pose: inside the workspace, nothing overlapping.
```

A wrong design gets every problem listed once, each naming the part and the fix, for example

```text
error (assembly): [boom] linear_stage "lift" has no port "slider"; its ports are: base, end_a, end_b, carriage.
note (assembly): [boom] not placed until this is fixed: cup (1 part attached to it, directly or through others)
```

A misspelt name gets a `Did you mean ...?`; a joint module wider than the seat or flange it bolts
to gets a warning with the two ways to make them pair.

## The tasks

Seven tasks at one bench, each scored 0 to 1 with partial credit. `python -m robot_builder tasks`
prints the goals and scoring rules; `python -m robot_builder task t5_pour` adds what the controller
is told.

| Task | What | Budget | Time limit |
|---|---|---|---|
| `t1_reach` | Bring-up: touch three points | $400 | 30 s |
| `t2_push` | Move a closed dish into a zone | $400 | 40 s |
| `t3_lid` | Lift a lid, hold it as a shield, put it back | $500 | 40 s |
| `t4_carry` | Carry a flask of hot agar over a sill | $1200 | 60 s |
| `t5_pour` | Pour 20 mL into an open dish | $1500 | 90 s |
| `t6_plate` | Pour one plate, start to finish | $2000 | 120 s |
| `t7_protocol` | The whole protocol: six plates, antibiotic in the second half | $4000 | 600 s |

The controller is told nominal object positions; the real ones are shifted per seed (up to 5 mm
per axis in `t5_pour`). Liquid is a reduced-order model (`LiquidSim` in `wetlab_arena`, also used
by the bench on `main`): it computes volumes, outflow and spills from how the vessels are held and
tilted. It is not a fluid simulation.

## Hardware verification

The simulation treats every part as rigid, so a thin beam and a thick one behave the same there.
`verify` asks the separate question: would this machine hold up as hardware? It runs statics and a
small frame analysis on the design. It simulates nothing, takes a fraction of a second and does
not count against the 30 practice runs. `--payload` is the mass carried, `--at` where it hangs
(default: the design's gripper or vacuum cup), `--poses` how many random poses within the joint
limits are checked besides the start pose (default 64).

| Check | How it is computed | WARN / FAIL |
|---|---|---|
| 1 Joint holding loads | statics of the compiled MuJoCo model at rest: gravity plus payload at every joint, against the actuator's limit | above 60 % / 100 % of the limit |
| 2 Frame stiffness and strength | beam-element frame analysis (finite elements, FEA): beams flex, other parts are rigid, every joint is a spring. Gives the droop of the load point, bending stress and the safety factor against yield | droop above 2 mm / 10 mm; safety factor below 4 / 1.5 |
| 3 First natural frequency | the same model with its masses | below 8 Hz / 3 Hz |
| 4 Tip-over | centre of mass against the support polygon of a free root; overturning moment at a bolted base (reported, not judged) | margin below 20 mm / 0 mm |
| 5 Printed parts | rough stress estimate on sliced cross-sections | safety factor below 4 / 1.5 |
| 6 End effector hold | payload weight against what the cup's seal or the grip friction holds | above 60 % / 100 % |

The pour reference carrying 0.35 kg (the flask with 150 mL of agar), output trimmed:

```text
$ python -m robot_builder verify reference/t5_pour/design.json --payload 0.35

hardware check of "reference pourer": 9 parts, 2.818 kg, payload 0.35 kg
load point: `hand` (grasp centre, carried by the palm); picked: the design's end effector

[PASS] 1 joint holding loads: highest use 11 % at `lift`
    lift           linear_stage       8.52 N      8.52 N      80 N   11 %  PASS
[PASS] 2 frame stiffness and strength: load point moves 0.465 mm at worst (limit 2 mm warn, 10 mm fail)
      `hand` under self-weight + 0.35 kg: moves 0.465 mm (0.459 mm down); beams alone, joints locked: 0.0201 mm
      beam `boom` 20 mm x 0.1 m: peak stress 1.48 MPa, safety factor 98.2 against yield  PASS
[PASS] 3 first natural frequency: 19.2 Hz with joint give, 64.5 Hz with joints locked, payload on board
[PASS] 4 tip-over: bolted base; bolt strength is not judged (the kit has no bolt data)
[PASS] 5 printed parts (rough estimate): no printed part carries load
[PASS] 6 end effector hold: `hand`: 3.43 N of 60 N (6 %)

VERDICT: PASS
```

A WARN or FAIL comes with a `fix:` line. The three-servo arm in `reference/t1_reach` with the same
payload gets `VERDICT: FAIL (frame)`: its load point moves 16.7 mm at the hardest sampled pose and
its first natural frequency is 3.99 Hz. Nearly all of that is the servos giving way under load,
which the report says, with the joint to upsize.

## Detailed part models

Each of the 36 part types has a detailed visual model in `robot_builder/cad/`, modelled on real
hardware of its class (T-slot extrusion, smart servo, belt stage, S-beam load cell, lab balance).
The models are drawn over the simple shapes that collide and have mass, and looks never change
physics: the tests compare bodies, joints, masses, inertias, colliders and the reference robots'
scores with the models on and off. `RBB_CAD=0` in the environment turns the models off.

```bash
python -m robot_builder.cad.preview servo_l out.png                # one part, four views, ports marked
python -m robot_builder.cad.preview servo_l out.png --plain        # its collision shapes instead
python -m robot_builder.cad.preview --design reference/t5_pour/design.json out.png
python -m robot_builder.cad.preview --all out_dir                  # every part type, one picture each
```

A part's parameters go in `--params '{"length": 0.3}'`. The single-part preview also prints how far
the model sticks out of its collision shapes (the tests allow 2.5 mm) and its triangle count.

## Reference robots

Four shipped machines have working controllers. Numbers are from `run` (seed 0) and `submit`
(20 held-out seeds) with the current kit, except the 20-seed result of `reference/t5_pour_arm`,
which was measured on kit 0.4 and has not been run again on kit 0.5.

| Folder | Machine | Cost of budget | Seed 0 | 20 held-out seeds |
|---|---|---|---|---|
| `reference/t5_pour` | two linear stages, servo wrist, gripper with V fingers, load cell; 9 parts, 2.818 kg | $533.00 of $1500 | 19.85 mL in the dish, 0 mL spilled, score 1.000 | mean score 1.000, 20 of 20 solved, 18.96 to 20.31 mL in the dish, 0 mL spilled |
| `reference/t3_lid` | vertical stage, beam, vacuum cup; 4 parts, 1.635 kg | $172.40 of $500 | lid held 3.9 s, lifted 66 mm, reseated, score 1.000 | mean score 1.000, 20 of 20 solved |
| `reference/t1_reach` | three servos (pan, shoulder, elbow) and two beams; 7 parts, 1.820 kg | $373.40 of $400 | 3 of 3 points reached, score 1.000 | mean score 1.000, 20 of 20 solved |
| `reference/t5_pour_arm` | arm of four joint modules (`joint_s` pan, `joint_m` shoulder, `joint_s` elbow and wrist) on a column, two arm links, gripper with V fingers, load cell; 12 parts, 3.500 kg | $1442.30 of $1500 | 19.83 mL in the dish, 0 mL spilled, score 1.000 | measured on kit 0.4, run twice on the same files. First: mean score 0.950, 19 of 20 solved, the other episode stopped 1 simulated second in by the wall-clock limit on the controller, on a loaded machine. Second: mean score 1.000, 20 of 20 solved, 19.34 to 20.66 mL in the dish, 0 mL spilled |

The pourer meters by weight: its load cell carries the wrist, gripper and flask, and the controller
tips back when 20 g have left the flask. The lid lifter uses only the stage encoder and the cup's
vacuum switch. The arm doses the same way as the pourer, with its load cell between forearm and
wrist; it is the first machine of joint modules that has been scored, and
`reference/t5_pour_arm/README.md` has its parts, `verify` numbers, scores and weaknesses. The arm
was built and scored on kit 0.4. On kit 0.5 `check` and `verify` print the same lines for it
($1,442.30, 3.500 kg, `VERDICT: PASS`), its tests pass, and practice seeds 0 and 1 give the same
results as before (score 1.000 with 19.83 and 19.75 mL in the dish, 0 mL spilled); its 20-seed
`submit` was not repeated. One `t5_pour` episode (38 simulated seconds) took about 10 s on a laptop CPU, the
20-seed `submit` about 2 minutes. To reproduce, use the Quick start commands with `t5_pour`, then
`submit` with the same arguments (without `--seed`).

![The same machines at the lab bench](media/robot_builder/robots_lab.jpg)

The other machines in the pictures are showcase designs made from the same kit (six-axis arm,
SCARA, gantry, two-arm cell, carousel, weighing station, turntable tower, printed end effectors).
Each assembles and passes the start-pose check on the empty bench of `t1_reach`. None has a
controller and none has been scored. Their design files are in `examples/showcase/`. The arms there are built of joint modules,
links and columns; the earlier servo-and-beam builds of the same machines are kept beside them as
`*_servo.json`. More designs that are in no picture above: a wheeled rover;
`sensing_pour_station.json`, a pour station that carries all six of the job sensors (level gauge
over the dish, tactile fingers, wrist force/torque, IMU on the tilting link, depth camera and lidar
on a mast; $1,943, passes `verify` with 0.35 kg); a long-reach seven-axis arm; a six-axis arm
riding a linear axis; a mobile manipulator (arm on a wheeled base); and a four-axis desktop
pick-and-place arm. These four pass `verify` with 0.3 kg. `tests/test_robot_builder_showcase.py` checks that each still assembles.

## Tests

```bash
python -m pytest tests/test_robot_builder*.py -q
```

Use `python -m pytest` from the repository root; plain `pytest` does not find `robot_builder`
because the package is not installed. The tests cover:

- every part type has a detailed model that stays within 2.5 mm of its collision shapes;
- models on or off: same bodies, joints, masses, inertias, colliders and joint positions after 200
  physics steps for three designs in `reference/` (`t1_reach`, `t3_lid`, `t5_pour`), and the same
  score and metrics for the `t3_lid` and `t5_pour` robots, which both solve their task on seed 0;
- beam sections weigh and cost more as they get bigger; an unused beam end is capped inside its
  envelope;
- printed parts: mass and price by volume, concave outlines cut into convex pieces that add up,
  unprintable shapes refused with the reason, a printed cup is hollow for collisions too;
- `verify`: the frame analysis against closed-form answers (cantilever, L-frame, first natural
  frequency), servo holding torque, joint give against MuJoCo, tip-over margin, a printed jaw as a
  cantilever, and that it never touches the simulation allowance;
- the industrial arm parts: sizes, weights and prices, a link as a round-tube cantilever against the
  closed-form answer, a six-axis arm of joint modules that assembles, holds still for a simulated
  second and passes `verify`, and that it sags less than the same arm on a servo;
- the reference arm (`reference/t5_pour_arm`): built of joint modules only, within the budget of
  `t5_pour`, no FAIL in `verify` with a full flask, its controller's own kinematics within 0.2 mm
  of the simulator's, and one episode on seed 0 that pours the plate;
- bench readiness (`tests/test_robot_builder_bench_ready.py`): `docs/` is what the code generates;
  every part type is documented with ports, parameters, price and mass formulas, limits, what the
  controller gets and a smallest design, and every design printed in the docs passes `check`;
  every limit in the docs is the constant the simulation uses; each servo, joint module, the
  turntable, the stage, both grippers, the vacuum cup and the drive wheel is driven in an episode
  and reaches its command within its documented speed, force and travel; each of the 11 sensors
  returns its documented fields, units and noise and nothing unless bought; the ten likeliest
  design and controller mistakes each get a message naming the part and the fix; the same design,
  controller, task and seed give the identical result twice; `verify` and the simulation use the
  same masses and torque limits;
- the command line (`tests/test_robot_builder_cli.py`): `run` and `submit` leave a result file that
  loads when a score holds numpy values (a camera and a depth camera design on `t2_push`); every
  message and every page of `docs/` names the command as `python -m robot_builder`; `submit`
  prints how many episodes solved beside the lowest rung and records each episode's simulated
  seconds;
- the six job sensors, each against a scene with a known answer: the lidar ranges a post and turns
  with its mount, the depth camera images a post, the bench and empty air, the IMU reads gravity
  in its own axes, the wrist sensor reads a known weight and moment, the level gauge reads 20 mL
  back within 0.5 mL, the tactile fingers read the squeeze on a post.

## What is and is not verified

Verified by running the code: the four reference robots (numbers in the table above; the arm's
20 held-out seeds on kit 0.4 only); part models
change looks only (the tests above); the showcase designs assemble with the current kit.

Not verified, or known limits:

- **Simulation only.** No machine from this kit has been built. Prices are notional: ordered like
  real components, not quotes.
- **No model has been run through this track yet.** This branch has no model runner and no model
  results. The 30-run allowance is a counter in a local file, and the controller sandbox stops
  accidents and casual shortcuts; it is not a security boundary.
- **Only t1_reach, t3_lid and t5_pour have a working reference.** For t2, t4, t6 and t7 nothing
  here shows that the task can be solved within its budget.
- **Joint modules do not fit the three cheapest tasks.** The cheapest joint module is $240 and the
  budgets of t1 to t3 are $400 to $500, so an arm of joint modules is an option from t4 on
  (`docs/kit.md`, "Building an arm", has the costs against every budget). A three-servo arm fits
  the cheapest budget (the t1 reference, $373.40), and `verify` fails its frame (16.7 mm of give
  under 0.35 kg); a `verify` result does not change a score.
- **Rigid bodies.** Beam section and print material change mass, price and friction in simulation,
  not stiffness. `verify` is a separate calculation and does not feed the score.
- **`verify` rests on assumptions.** Joint loads, reactions and tip-over are rigid-body statics;
  beam flex and stress are linear beam theory. The bearing stiffness of every joint off its driven
  axis is an assumed value, not kit data. Plates, brackets and printed parts are rigid in the
  frame. Bolts and port faces are not checked. Printed-part stress is a rough estimate (no
  infill, layer direction or stress concentration). Nothing has been compared with a measurement.
- **Simplified sensing, liquid and suction.** The camera reports noisy positions of tagged
  labware, not images. The lidar and the depth camera cast rays at the collision shapes, so they
  see a dish as a solid puck and glass as opaque; the level gauge reads dishes only, not what is
  left in the flask; there is no temperature model, so no thermometer. Sensor ranges and noise
  are typical figures for parts of that class, set by hand: not one maker's data sheet, not measured. Liquid is the reduced-order model above. A suction seal is a weld that
  forms within 1 mm and 10 degrees of a flat face and breaks above 6 N or 0.04 N m.
- **Test coverage has gaps.** The tests cover part models, printed shapes, sensors, drives, the
  loader's error messages, `verify` and the generated docs. The task scoring is exercised only
  through the four reference robots, and the sandbox only through them and two error cases.

## Credits

- Lab scene assets: NVIDIA SimReady and Isaac assets, referenced by URL and not redistributed
  here, under the NVIDIA Omniverse licence.
- Reference photo: "Foothill-microbiology-01.jpg", Wikimedia Commons, public domain.
