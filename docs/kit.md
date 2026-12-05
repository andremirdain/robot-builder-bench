# The parts kit

Kit version 0.5. Everything a design may use. A design is a tree of these parts, each attached by
one of its ports to a port of a part that is already there. Prices are notional US dollars and are
charged against the task budget.

**Units.** Metres, kilograms, seconds, newtons, newton-metres. Joint commands and readings are in
radians (metres for a linear stage and for a gripper's gap, rad/s for a wheel). Angles written in
a design file are in degrees: `roll`, `yaw`, `euler`, `tilt`, `range_deg`, `rest_deg`. Three
parameters name a catalogue size in millimetres, the way the part is sold: a beam's `section`
(20, 30, 40) and the `size` and `far` of an arm link or a column (50, 64, 80, 100). `size` on a
plate or a chassis is `[x, y]` in metres.

## The design file

One JSON object: a `name` and a list of `parts`. This one is complete (it is the machine in
`reference/t3_lid`, which solves `t3_lid`):

```json
{"name": "reference lid lifter", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.3, -0.185], "yaw": 0}},
  {"id": "lift", "type": "linear_stage", "travel": 0.1, "attach": {"to": "base.top", "with": "end_a", "roll": 90}, "init": 0.05},
  {"id": "boom", "type": "beam", "length": 0.17, "attach": {"to": "lift.carriage"}},
  {"id": "cup", "type": "vacuum_cup", "attach": {"to": "boom.-x", "offset": [0.073, 0.0]}}
]}
```

The stage is mounted by its `end_a` port, so the rail stands on end; the beam grows out of the
carriage; the cup hangs from the beam's `-x` face, 73 mm from the middle of that face.

| key | meaning |
|---|---|
| `id` | your name for the part: lower-case letters, digits and underscores, starting with a letter, at most 24 long. Commands and readings use it |
| `type` and its parameters | a part of this kit and the parameters its section lists, written next to `type` (here `travel` and `length`). A parameter left out takes its default |
| `mount` | `{"xy": [x, y], "yaw": degrees}`: stands a **root** part on the bench at that point of the bench frame, turned by `yaw` about the vertical. Roots are `base_plate` (bolted down), `chassis` (free to move), `scale` (bolted down). A design needs at least one and may have several |
| `attach` | `{"to": "<parent id>.<port>", "with": "<own port>", "roll": degrees, "offset": [u, v]}`: bolts the part to a port of a part listed anywhere in the file. Every part has `mount` or `attach`, never both |
| `init` | where an actuated part (or a hinge) stands when the episode starts, in the unit of its command; default 0, or fully open for a gripper |
| `note` | free text, ignored |

## How parts connect

A **port** is a mounting face: a point, an outward normal (the port's Z) and a reference direction
in the face (the port's X). The port's Y completes a right-handed frame: Y = Z x X. Attaching is
always the same operation:

> put the child's port on the parent's port, normals opposed; with `roll` 0 the child's port X lies
> along the parent's port X; `roll` turns the child about the parent port's normal.

```json
{"id": "upper", "type": "beam", "length": 0.30,
 "attach": {"to": "shoulder.arm", "with": "base", "roll": 0, "offset": [0, 0]}}
```

* `to`: `<parent id>.<port>`. `with`: the child's own port, `base` if omitted.
* A part attached by its `base` port grows out of the parent along the parent port's normal: its
  own +Z is that normal, and at roll 0 its own +X is the parent port's X.
* `roll` is counter-clockwise seen from outside the parent face, looking back along its normal
  (right-hand rule about the outward normal): at roll 90 the child's port X lies along the parent
  port's Y.
* `offset: [u, v]` slides the mate u metres along the parent port's X and v along its Y, within
  that port's offset span (a beam's side faces, for example, accept an offset along the beam).
  A port with span "none" takes no offset. `with_offset` does the same on the child's port.
  On a face whose normal points down, such as `under` of a chassis (normal -Z, X = +X), the
  port's Y is the chassis's -Y: `"offset": [0, 0.05]` there lands on the chassis's -Y side.
* A port takes one child unless the table says it takes several.
* A design has one or more **root** parts, placed with `"mount": {"xy": [x, y], "yaw": degrees}`
  instead of `attach`. Fixed roots are bolted to the bench; free roots rest on it.
* A part with a joint has ports on both sides of the joint (the column "on" of its port table
  says which side). Whatever is attached to the moving side moves. The command keeps its meaning
  whichever side is mounted.
* A positive command turns the moving side counter-clockwise about the joint's axis, seen from
  the tip of the axis arrow (right-hand rule), or slides it along the axis.
  `python -m robot_builder check` prints every axis in the bench frame.
* `"init"` on an actuated part sets its position at the start of the episode.

**Port names.** `base` is the face a part is normally mounted by, at its origin; `end` or `top`
is the opposite face. Rotary drives (servos, joint modules, the hinge) have `base` and `side` on
the fixed case and `horn` on the turning output; servos and the hinge also have `arm`, a bracket
on the output that points radially. Side faces of a beam and edges of a plate are named by the
direction of their normal: `+x`, `-x`, `+y`, `-y`. The four seat faces of an arm link are named
by the seat and the side: `a` is the near seat, `b` the far seat, `+` the link's +X side, `-`
its -X side (`a+`, `a-`, `b+`, `b-`).

`python -m robot_builder check design.json` prints where every part, port and joint axis ended up
in the bench frame, which is the quickest way to find a wrong roll.

## What the simulation enforces

* Every drive saturates at its rated force or torque and takes commands and reports positions in
  steps of its resolution. A position command is followed along a trapezoidal profile: no faster
  than the rated speed, accelerating and braking no harder than the rated acceleration. Ramps you
  generate yourself in 20 ms steps are followed smoothly.
* A command outside a part's range is held at the nearest limit, and the first time that happens
  to a part the result lists a `command_clipped` event naming it.
* The controller reads its own actuators and the sensors in the design. Nothing else: no object
  poses, no liquid volumes, unless a sensor measures them. A sensor that is not in the design
  costs nothing and reads nothing: `obs["sensors"]` holds the ids of the design's sensors only.
* Mass is real. A long arm on a small servo sags or stalls.
* Parts of the robot collide with each other, the bench and the labware. Two parts joined at a
  port, and the two sides of a joint, do not collide with each other.
* A dish or lid squeezed or struck with more than 15 N cracks; a flask hit with more than 150 N
  breaks. Both are scored.
* At most 64 parts, 16 actuated parts, 8 sensors and 10 printed parts per design.
* The robot must start inside the workspace: 0.15 m beyond the bench edges, 1.2 m above it.
  Every root is mounted on the bench top itself (x 0 to 0.7, y -0.7 to 0.7).
* The same design, controller, task and seed give the same result every time.

## Building an arm

An arm of joint modules is a chain: column, joint, joint, link, joint, link, joint, hand. Six lines
give three driven axes (it passes `python -m robot_builder check` and `python -m robot_builder
verify` as it stands; in the rest of this guide `check`, `verify` and `run` are short for
`python -m robot_builder check` and so on):

```json
{"name": "three-axis arm of joint modules", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.1, 0.0], "yaw": 0}},
  {"id": "column", "type": "tube", "size": 64, "length": 0.1, "attach": {"to": "base.top"}},
  {"id": "pan", "type": "joint_m", "attach": {"to": "column.end"}},
  {"id": "shoulder", "type": "joint_m", "attach": {"to": "pan.horn", "with": "side"}},
  {"id": "upper", "type": "arm_link", "size": 64, "far": 50, "length": 0.25, "attach": {"to": "shoulder.horn", "with": "a-"}},
  {"id": "elbow", "type": "joint_s", "attach": {"to": "upper.b-"}}
]}
```

What each line does:

* `column` is a `tube` standing on the base plate: it lifts the shoulder off the bench.
* `pan` is mounted by its `base` on the column: its axis stands on that face, (0, 0, 1) in the
  bench frame, so it swings the whole arm about the vertical.
* `shoulder` is mounted by its `side` on the turning face of `pan`: its axis lies along that face,
  (1, 0, 0). A joint mounted by `base` continues the line of its parent; a joint mounted by
  `side` turns across it.
* `upper` is an `arm_link` bolted by its near seat face `a-` to the shoulder's `horn`: it swings
  about the shoulder's axis. At roll 0 and joint angle 0 it points along the horn's X, here
  straight up.
* `elbow` is mounted by its `base` on the far seat face `b-` of the link: its axis is parallel to
  the shoulder's but points the other way, (-1, 0, 0).

To go on: the next link by `a-` on `elbow.horn`, the next joint by `base` on that link's `b-`, and
a hand on the last `horn`:

```json
{"id": "fore", "type": "arm_link", "size": 50, "length": 0.2, "attach": {"to": "elbow.horn", "with": "a-"}},
{"id": "wrist", "type": "joint_s", "attach": {"to": "fore.b-"}},
{"id": "hand", "type": "gripper_s", "attach": {"to": "wrist.horn"}},
{"id": "left", "type": "finger_flat", "attach": {"to": "hand.jaw_l"}},
{"id": "right", "type": "finger_flat", "attach": {"to": "hand.jaw_r"}}
```

At the zero configuration every link of this pattern lies in one line: the six-line arm stands
straight up, and with the five lines more its hand is 0.66 m above the bench. Fold it at the start
with `"init"` on the joints (radians).

**Signs.** With `a-` and `b-` each bending axis points opposite to the one before, so equal
positive commands bend the arm in a zigzag; opposite signs curl it. Put the next joint on `b+`
instead and its axis points the same way as the one before, with the next link stepping to the
other side. `check` prints every axis; trust that table over a picture in your head.

**Sizes.** `joint_s` 50 mm, `joint_m` 64 mm, `joint_l` 80 mm, `joint_xl` 100 mm. An `arm_link` has a near seat of diameter `size` (faces `a+`, `a-`) and a far
seat of diameter `far` (faces `b+`, `b-`; `far` 0 means the same as `size`), so a link can step
down from a large shoulder joint to a small elbow joint. A `tube` has one `size` for both
flanges. Give each seat or flange the diameter of the joint module bolted to it. A joint module
wider than its seat or flange still assembles and simulates, and `check` prints a
`warning (assembly)` that says which parameter to change; a joint module on a wider face draws
no warning. Any other part (a servo, a gripper, a beam, a sensor, a linear stage) bolts to any
of these faces, and joint modules bolt to plates, beams and carriages, so the families mix
freely: a servo wrist on a link's `end`, or an arm standing on a linear stage's `carriage`.

**Cost.** The six-line arm costs $1247.50 and weighs 3.11 kg: within the budget of `t5_pour`, `t6_plate`, `t7_protocol`; over that of `t1_reach` ($400), `t2_push` ($400), `t3_lid` ($500), `t4_carry` ($1200). With the forearm,
wrist and hand it costs $1618.50: within the budget of `t6_plate`, `t7_protocol`; over that of `t1_reach` ($400), `t2_push` ($400), `t3_lid` ($500), `t4_carry` ($1200), `t5_pour` ($1500). The cheapest joint module is $240;
a servo of similar torque costs a fraction of that (see "Rotary drives side by side").

**Reading `check`.** Lines that start `error` stop the design from being used; fix them
first. A `note` under an error lists the parts that could not be placed because of it; they are
not errors of their own. A `warning` does not stop anything. Then come the bill of materials
(price and mass of every part as cut), a table with each part's origin and the directions of its
+Z and +X in the bench frame, every port's position and outward normal, every joint's axis with
a point on it and its limits, and every sensor's position and sensing axis. With `--task` it adds
the budget line and the start-pose test: every part inside the workspace and no part overlapping
another part, the bench or the labware.

**Reading `verify`.** Six checks, each `PASS`, `WARN` or `FAIL`, and one `VERDICT` line. For an
arm the two that matter first are check 1 (each joint's holding torque against its limit: `at
start` is the start pose, `worst pose` the hardest sampled one) and check 2 (how far the load
point sags; "drive give" is the part of the sag you will also see in the simulation). Every
WARN and FAIL has a `fix:` line. Give the payload you mean to carry: `--payload 0.35` is the
flask with its agar.

**What `verify` does not cover.**

* It judges the start pose and the sampled poses (`--poses`, default 64), not every pose the
  controller may command. Poses in which parts overlap or dip into the bench are dropped from the
  sample, and the report says how many.
* Bearing stiffness is assumed, not measured: how much each joint gives across its axis comes
  from a table of plausible values by actuator size.
* A machine held at two places (a portal, a gantry, a beam on two rails) is analysed as a tree:
  each part hangs from the one it is attached to, and a second support is not modelled, so such
  a machine is reported as more flexible than it would be.
* Nothing dynamic: no loads from acceleration, braking or impact.
* It never moves anything: whether the arm reaches the task is for `check` (poses) and `run` (an
  episode) to show.

## Check the hardware before you simulate

`python -m robot_builder verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed S] [--json]`
answers "would this machine hold up as hardware?" by calculation. It needs no controller, runs no episode,
takes a fraction of a second and is free: it never counts against the simulation allowance.
`--payload` is the mass carried and `--at` where it hangs (default: the design's gripper or vacuum
cup; without one, the part at the end of the chain). The report says which point it used.

| check | what it reports | WARN | FAIL |
|---|---|---|---|
| 1 joint holding loads | the force or torque each driven joint must hold against gravity and the payload, at the start pose and at `--poses` sampled poses (default 64), against that actuator's limit | above 60 % of the limit | above 100 % |
| 2 frame stiffness and strength | how far the load point moves under self-weight plus payload, with the joints giving and with the joints locked; the stiffness at the tool in N/mm; peak stress and safety factor of every beam; the reaction at every root | moves more than 2 mm, or a safety factor below 4 | more than 10 mm, or below 1.5 |
| 3 first natural frequency | the slowest sway of the machine in Hz, and what gives most in it | below 8 Hz | below 3 Hz |
| 4 tip-over | free root: how far the centre of mass (payload on board) stays inside the polygon of its wheels and feet, worst over the poses. Bolted root: the overturning moment, reported and not judged | less than 20 mm inside | outside |
| 5 printed parts | a rough nominal stress in each printed part that carries something; for a printed jaw also its bend under the gripper's full force | safety factor below 4, or a jaw bending more than 2 mm | safety factor below 1.5 |
| 6 end effector hold | payload weight against what the vacuum cup's seal or the grip friction holds | above 60 % | above 100 % |

Every WARN and FAIL comes with a `fix:` line, such as "servo_m at `shoulder` holds 2.6 N m of its
4 N m (65 %): use servo_l (10 N m) or shorten the arm". The last line is one overall verdict.

How far to trust it:

* **Exact** for the model: joint loads, base reactions and tip-over are rigid-body statics of the
  same compiled model the simulator runs. Beam deflection and stress are linear beam theory
  (Euler-Bernoulli elements, the section values in the catalogue, 6063-T5 aluminium).
* **As the simulator does it**: a driven joint gives like a spring of its position gain (its force
  limit over its error band). That share of the drop ("drive give") is the sag you will see in an
  episode, less a little joint friction. Beams and bearings are rigid in the simulator: beam flex
  and bearing give are what the real machine would add.
* **Assumed**: the stiffness of each joint's bearing in the five directions its drive does not
  control (1000 to 200000 N m/rad against tilting, by actuator size). Plates, brackets and
  printed parts are rigid in the frame. Free hinges and wheels are locked, and a chassis is held
  to the bench, for the frame solve.
* **Rough**: the printed-part check slices the part and applies beam formulas to solid sections.
  No infill, layer direction or stress concentration. Use it to catch a jaw that is far too thin.
* **Not checked**: bolted connections and port faces, torsion and shear stress in beams, plates
  bending, anything dynamic (the loads of acceleration, braking and impact).

## Price list

| part | family | price | what it is |
|---|---|---|---|
| `base_plate` | structure | $20 | Steel plate bolted to the bench. A fixed root. |
| `chassis` | structure | $13.76 at the default size: `8 + 300 * size[0] * size[1]` | Aluminium deck that rests on the bench, free to move. A free root for wheeled machines. |
| `beam` | structure | $7 at the default size: `CUT[section] + PER_M[section] * length` | Aluminium T-slot extrusion, cut to length: 20 x 20 mm, or 30 or 40 mm square for arms and masts that carry weight. |
| `plate` | structure | $7 at the default size: `4 + 300 * size[0] * size[1]` | 5 mm aluminium plate, cut to size. |
| `printed` | structure | $2.48 at the default size: `2 + PER_CM3[material] * volume_cm3` | A 3D-printed part of any shape: up to 16 solids (boxes, cylinders, spheres, convex hulls of points, extruded outlines, turned profiles), with ports where you put them. Make your own fingers, hooks, scoops, cradles and funnels. |
| `servo_s` | actuator | $22 | Position servo, 1.5 N m stall, 6 rad/s, +/-150 deg, 0.29 deg steps. |
| `servo_m` | actuator | $70 | Position servo, 4 N m stall, 5 rad/s, +/-150 deg, 0.088 deg steps. |
| `servo_l` | actuator | $190 | Position servo, 10 N m stall, 4 rad/s, +/-150 deg, 0.088 deg steps. |
| `servo_xl` | actuator | $480 | Position servo, 30 N m stall, 3 rad/s, +/-150 deg, 0.022 deg steps. |
| `turntable` | actuator | $150 | Slewing stage, continuous rotation, 8 N m, 1 rad/s. |
| `joint_s` | actuator | $240 | Robot joint module, 50 mm: 5 N m, 5 rad/s, +/-360 deg, 0.02 deg steps, 0.36 kg. |
| `joint_m` | actuator | $460 | Robot joint module, 64 mm: 14 N m, 4 rad/s, +/-360 deg, 0.01 deg steps, 0.66 kg. |
| `joint_l` | actuator | $820 | Robot joint module, 80 mm: 36 N m, 3.3 rad/s, +/-360 deg, 0.005 deg steps, 1.2 kg. |
| `joint_xl` | actuator | $1350 | Robot joint module, 100 mm: 80 N m, 3 rad/s, +/-360 deg, 0.005 deg steps, 2.1 kg. |
| `arm_link` | structure | $53.75 at the default size: `CUT[min(size, far or size)] + PER_M[min(size, far or size)] * length + END[size] + END[far or size]` | Arm link: a round aluminium tube with a cast joint seat at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules. |
| `tube` | structure | $30 at the default size: `CUT[size] + PER_M[size] * length + 0.5 * END[size]` | Round aluminium column with a bolt flange at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules. |
| `linear_stage` | actuator | $132 at the default size: `80 + 260 * travel` | Belt-driven linear rail with a carriage, cut to travel. 80 N, 0.30 m/s, 0.02 mm steps. |
| `hinge` | passive | $6 | Free-turning bearing with the same ports as a servo. Optional damping, travel limits and return spring. |
| `gripper_s` | end effector | $85 | Parallel jaw actuator, gap 0 to 70 mm, 30 N per jaw. Sold without fingers. |
| `gripper_w` | end effector | $120 | Parallel jaw actuator, gap 30 to 140 mm, 10 N per jaw. Sold without fingers. |
| `finger_flat` | end effector | $5 | Flat finger with a rubber pad on its +X face. |
| `finger_vee` | end effector | $9 | Rubber-lined 120 degree V block for gripping cylinders. |
| `vacuum_cup` | end effector | $40 | Suction cup with its own pump and vacuum switch, 26 mm across. Command 1 = on. Holds 6 N. |
| `wheel_drive` | locomotion | $30 | Gearmotor with a 70 mm rubber wheel, 0.8 N m, 15 rad/s. Command = wheel speed in rad/s. |
| `caster` | locomotion | $5 | Ball caster, 69 mm tall: 1 mm shorter than the drive wheel, so the wheels keep their grip. |
| `camera` | sensor | $160 | Fiducial tracking camera: reports where tagged labware is, 10 Hz, about 1 mm noise, 70 degree cone, 1.5 m range. |
| `load_cell` | sensor | $45 | Inline force sensor: axial force between its two faces, 1 gram-force noise, 50 N range. |
| `scale` | sensor | $140 | Bench balance with a 130 mm pan 28 mm above the bench, 0.01 g steps, 2 kg range. A fixed root. |
| `distance` | sensor | $12 | Time-of-flight range sensor along its +Z, 10 mm to 1 m, 1 mm noise. |
| `bumper` | sensor | $4 | Contact switch with a 22 mm paddle. Reads 1 while something presses it. |
| `lidar` | sensor | $90 | Scanning lidar: 180 ranges around its +Z every 2 degrees, 30 mm to 4 m, 10 Hz, 8 mm noise. |
| `depth_camera` | sensor | $270 | Depth camera: a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz, noise 0.5 mm + 4 mm per metre squared. |
| `imu` | sensor | $25 | Inertial unit: acceleration and turn rate on three axes, every control period. |
| `force_torque` | sensor | $780 | Six-axis force and torque sensor between its two faces: 150 N and 5 N m range, 0.05 N and 0.002 N m noise. |
| `level` | sensor | $320 | Laser displacement sensor along its +Z, 30 to 300 mm, 0.1 mm noise. It sees the surface of the liquid in a dish. |
| `finger_tactile` | end effector | $38 | Flat finger whose rubber pad measures how hard it presses: 0 to 50 N, 0.05 N noise. Counts as a sensor. |

A formula gives the price in dollars from the part's parameters (metres; `section`, `size` and `far` in millimetres); the lookup tables it names are printed in the part's own section. `python -m robot_builder check` prints the price and mass of every part as cut.

## Rotary drives side by side

Two families turn a joint. A **servo** is light and cheap; a **joint module** is the joint of an industrial arm:
heavier and dearer for its torque, but it holds position more stiffly, steps finer and turns a full circle each way.
The letters s, m, l, xl order each family by size. They do not name the same torque in both.

| part | torque N m | speed rad/s | accel rad/s^2 | travel deg | step deg | full torque at error deg | stiffness N m/rad | mass g | price | ports |
|---|---|---|---|---|---|---|---|---|---|---|
| `servo_s` | 1.5 | 6 | 60 | +/-150 | 0.29 | 2 | 43 | 60 | $22 | `base`, `side`, `horn`, `arm` |
| `servo_m` | 4 | 5 | 50 | +/-150 | 0.088 | 2 | 115 | 130 | $70 | `base`, `side`, `horn`, `arm` |
| `servo_l` | 10 | 4 | 40 | +/-150 | 0.088 | 2 | 286 | 300 | $190 | `base`, `side`, `horn`, `arm` |
| `servo_xl` | 30 | 3 | 25 | +/-150 | 0.022 | 2 | 859 | 850 | $480 | `base`, `side`, `horn`, `arm` |
| `joint_s` | 5 | 5 | 40 | +/-360 | 0.02 | 0.5 | 573 | 360 | $240 | `base`, `side`, `horn` |
| `joint_m` | 14 | 4 | 30 | +/-360 | 0.01 | 0.5 | 1604 | 660 | $460 | `base`, `side`, `horn` |
| `joint_l` | 36 | 3.3 | 25 | +/-360 | 0.005 | 0.5 | 4125 | 1200 | $820 | `base`, `side`, `horn` |
| `joint_xl` | 80 | 3 | 20 | +/-360 | 0.005 | 0.5 | 9167 | 2100 | $1350 | `base`, `side`, `horn` |
| `turntable` | 8 | 1 | 5 | unlimited | 0.05 | 1 | 458 | 900 | $150 | `base`, `top` |

By torque: `joint_s` (5 N m) is nearest in torque to `servo_m` (4 N m); `joint_m` (14 N m) is nearest in torque to `servo_l` (10 N m); `joint_l` (36 N m) is nearest in torque to `servo_xl` (30 N m); `joint_xl` (80 N m) is nearest in torque to `servo_xl` (30 N m).

Both families share the port names `base`, `side` and `horn`, with the same meaning: mounted by `base` the axis stands on the parent face, mounted by `side` it lies along the parent port's X, and `horn` is the turning output face. Only servos and the hinge have `arm`. The stage of a `turntable` is called `top` because it takes several parts and an offset.

## Structure

### `base_plate`

Steel plate bolted to the bench. A fixed root.

**$20** · 900 g · root part (bolted to the bench)

Root part: give "mount": {"xy": [x, y], "yaw": degrees}.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `top` | (0, 0, 0.008) | (0, 0, 1) | (1, 0, 0) | body | ±0.05, ±0.05 | yes |

Smallest design that uses it:

```json
{"name": "base_plate example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.3, 0.0], "yaw": 0}}
]}
```

### `chassis`

Aluminium deck that rests on the bench, free to move. A free root for wheeled machines.

**$13.76 at the default size** · 311 g at the default size · root part (rests on the bench, free to move)

Root part. It is set down so that its lowest attached part just touches the bench.

Price [$] = `8 + 300 * size[0] * size[1]`. Mass [kg] = `16.2 * size[0] * size[1]`.

| parameter | values | default | |
|---|---|---|---|
| `size` | list of 2 numbers, 0.06 to 0.4 | `[0.16, 0.12]` | [length x, width y] |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `top` | (0, 0, 0.006) | (0, 0, 1) | (1, 0, 0) | body | ±0.08, ±0.06 | yes |
| `under` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | ±0.08, ±0.06 | yes |

Smallest design that uses it:

```json
{"name": "chassis example", "parts": [
  {"id": "deck", "type": "chassis", "size": [0.16, 0.12], "mount": {"xy": [0.3, 0.0], "yaw": 0}}
]}
```

### `beam`

Aluminium T-slot extrusion, cut to length: 20 x 20 mm, or 30 or 40 mm square for arms and masts that carry weight.

**$7 at the default size** · 100 g at the default size

Everything is rigid in simulation, so a heavier section buys no stiffness there; it is what a real arm of that reach and load would need, and its weight and price count.

Price [$] = `CUT[section] + PER_M[section] * length`. Mass [kg] = `KG_PER_M[section] * length`, with CUT = {20: 3, 30: 4, 40: 5}; PER_M = {20: 20, 30: 32, 40: 48}; KG_PER_M = {20: 0.5, 30: 0.9, 40: 1.6}.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.03 to 1 | `0.2` |  |
| `section` | `20` \| `30` \| `40` | `20` | side of the square section in mm: 20 (0.5 kg/m, $20/m), 30 (0.9 kg/m, $32/m) or 40 (1.6 kg/m, $48/m) |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `end` | (0, 0, 0.2) | (0, 0, 1) | (1, 0, 0) | body | none | no |
| `+x` | (0.01, 0, 0.1) | (1, 0, 0) | (0, 0, 1) | body | ±0.1, ±0 | yes |
| `-x` | (-0.01, 0, 0.1) | (-1, 0, 0) | (0, 0, 1) | body | ±0.1, ±0 | yes |
| `+y` | (0, 0.01, 0.1) | (0, 1, 0) | (0, 0, 1) | body | ±0.1, ±0 | yes |
| `-y` | (0, -0.01, 0.1) | (0, -1, 0) | (0, 0, 1) | body | ±0.1, ±0 | yes |

Smallest design that uses it:

```json
{"name": "beam example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "mast", "type": "beam", "length": 0.2, "section": 20, "attach": {"to": "base.top"}}
]}
```

### `plate`

5 mm aluminium plate, cut to size.

**$7 at the default size** · 135 g at the default size

Price [$] = `4 + 300 * size[0] * size[1]`. Mass [kg] = `13.5 * size[0] * size[1]`.

| parameter | values | default | |
|---|---|---|---|
| `size` | list of 2 numbers, 0.03 to 0.4 | `[0.1, 0.1]` | [x, y] |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | ±0.05, ±0.05 | yes |
| `top` | (0, 0, 0.005) | (0, 0, 1) | (1, 0, 0) | body | ±0.05, ±0.05 | yes |
| `+x` | (0.05, 0, 0.0025) | (1, 0, 0) | (0, 1, 0) | body | ±0.05, ±0 | yes |
| `-x` | (-0.05, 0, 0.0025) | (-1, 0, 0) | (0, 1, 0) | body | ±0.05, ±0 | yes |
| `+y` | (0, 0.05, 0.0025) | (0, 1, 0) | (1, 0, 0) | body | ±0.05, ±0 | yes |
| `-y` | (0, -0.05, 0.0025) | (0, -1, 0) | (1, 0, 0) | body | ±0.05, ±0 | yes |

Smallest design that uses it:

```json
{"name": "plate example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "shelf", "type": "plate", "size": [0.1, 0.1], "attach": {"to": "base.top"}}
]}
```

### `printed`

A 3D-printed part of any shape: up to 16 solids (boxes, cylinders, spheres, convex hulls of points, extruded outlines, turned profiles), with ports where you put them. Make your own fingers, hooks, scoops, cradles and funnels.

**$2.48 at the default size** · 1.8 g at the default size

Rigid in simulation whatever the material. Overlapping shapes are charged twice. Collisions use convex pieces: an outline is cut into convex polygons, a turned profile into 16 wedges per turn (an inner wall is flat across each wedge, up to 2 % of its radius inside the true surface); a part may have 96 pieces in all. Walls under 1.5 mm do not print.

Price [$] = `2 + PER_CM3[material] * volume_cm3`. Mass [kg] = `max(KG_PER_CM3[material] * volume_cm3, 0.001)`, with PER_CM3 = {pla: 0.12, tpu: 0.2}; KG_PER_CM3 = {pla: 0.00045, tpu: 0.0006}. (volume_cm3 is the summed volume of the shapes; where two shapes overlap the overlap counts twice.)

| parameter | values | default | |
|---|---|---|---|
| `shapes` | see below |  | list of {"type": "box", "size": [x, y, z]} \| {"type": "cylinder", "radius": r, "length": l} \| {"type": "sphere", "radius": r} \| {"type": "hull", "points": [[x, y, z], ...]} (the convex hull of 4 to 32 points) \| {"type": "extrude", "outline": [[x, y], ...], "height": h} (any outline that does not cross itself, concave allowed, raised from z = 0 to h) \| {"type": "revolve", "profile": [[r, z], ...], "angle": 360} (a closed profile turned about Z; keep it off the axis for a hollow cup, funnel or ring), each with optional "pos" and "euler" (degrees); a cylinder lies along its own Z |
| `material` | `pla` \| `tpu` | `"pla"` | pla is rigid and slippery (friction 0.4); tpu is rubbery (friction 1.0) |
| `ports` | see below |  | optional list of {"name", "pos", "z" (outward normal), "x" (optional reference)} where children attach |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "printed example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hook", "type": "printed", "shapes": [{"type": "box", "size": [0.04, 0.02, 0.005]}], "material": "pla", "attach": {"to": "base.top"}}
]}
```

### `arm_link`

Arm link: a round aluminium tube with a cast joint seat at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.

**$53.75 at the default size** · 465.1 g at the default size

How an industrial arm is built: joint.horn -> link `a-` or `a+` (the link swings about the joint's axis), then the next joint's `base` on `b+` or `b-` (its axis parallel to the first) and so on. The seat faces are as wide as the joint, so joint and link read as one housing. Rigid in simulation; the hardware check bends it as a round tube.

Price [$] = `CUT[min(size, far or size)] + PER_M[min(size, far or size)] * length + END[size] + END[far or size]`. Mass [kg] = `TUBE_KG_PER_M[min(size, far or size)] * length + 675 * pi * (TUBE_M[min(size, far or size)] + 0.008) * ((size / 2000) ** 2 + ((far or size) / 2000) ** 2)`, with CUT = {50: 10, 64: 12, 80: 14, 100: 16}; PER_M = {50: 40, 64: 55, 80: 75, 100: 100}; END = {50: 9, 64: 14, 80: 22, 100: 34}; TUBE_KG_PER_M = {50: 0.710393, 64: 0.92245, 80: 1.39958, 100: 1.75584}; TUBE_M = {50: 0.036, 64: 0.046, 80: 0.058, 100: 0.072}. (the tube is that of the smaller seat; each seat is a cast end of its own size.)

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.08 to 0.8 | `0.25` | between the centres of the two seats |
| `size` | `50` \| `64` \| `80` \| `100` | `64` | diameter of the near seat in mm: the joint module it carries (joint_s 50, joint_m 64, joint_l 80, joint_xl 100) |
| `far` | `0` \| `50` \| `64` \| `80` \| `100` | `0` | diameter of the far seat; 0 = same as size. The tube is that of the smaller seat (36, 46, 58 or 72 mm across) |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, -0.032) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `end` | (0, 0, 0.282) | (0, 0, 1) | (1, 0, 0) | body | none | no |
| `a+` | (0.027, 0, 0) | (1, 0, 0) | (0, 0, 1) | body | none | no |
| `a-` | (-0.027, 0, 0) | (-1, 0, 0) | (0, 0, 1) | body | none | no |
| `b+` | (0.027, 0, 0.25) | (1, 0, 0) | (0, 0, 1) | body | none | no |
| `b-` | (-0.027, 0, 0.25) | (-1, 0, 0) | (0, 0, 1) | body | none | no |

Round faces: `a+` 64 mm, `a-` 64 mm, `b+` 64 mm, `b-` 64 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "arm_link example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "shoulder", "type": "joint_m", "attach": {"to": "base.top"}},
  {"id": "upper", "type": "arm_link", "length": 0.25, "size": 64, "far": 0, "attach": {"to": "shoulder.horn", "with": "a-"}}
]}
```

### `tube`

Round aluminium column with a bolt flange at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.

**$30 at the default size** · 295.7 g at the default size

A pedestal, a column or an in-line forearm. Rigid in simulation; the hardware check bends it as a round tube.

Price [$] = `CUT[size] + PER_M[size] * length + 0.5 * END[size]`. Mass [kg] = `TUBE_KG_PER_M[size] * length + 34.56 * pi * (size / 2000) ** 2`, with CUT = {50: 10, 64: 12, 80: 14, 100: 16}; PER_M = {50: 40, 64: 55, 80: 75, 100: 100}; END = {50: 9, 64: 14, 80: 22, 100: 34}; TUBE_KG_PER_M = {50: 0.710393, 64: 0.92245, 80: 1.39958, 100: 1.75584}.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.04 to 0.8 | `0.2` |  |
| `size` | `50` \| `64` \| `80` \| `100` | `64` | flange diameter in mm; the tube is 36, 46, 58 or 72 mm across |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `end` | (0, 0, 0.2) | (0, 0, 1) | (1, 0, 0) | body | none | no |

Round faces: `base` 64 mm, `end` 64 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "tube example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "column", "type": "tube", "length": 0.2, "size": 64, "attach": {"to": "base.top"}}
]}
```

## Actuator

### `servo_s`

Position servo, 1.5 N m stall, 6 rad/s, +/-150 deg, 0.29 deg steps.

**$22** · 60 g

Command: position, -2.618 to 2.618 rad, in steps of 0.005061 rad. Up to 1.5 N m, 6 rad/s and 60 rad/s^2. Full torque at 2 deg of error (42.97 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -2.61799 to 2.61799 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.00506145 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.016, 0, 0.02) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.044) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.03, 0, 0.02) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

Smallest design that uses it:

```json
{"name": "servo_s example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "servo", "type": "servo_s", "attach": {"to": "base.top"}}
]}
```

### `servo_m`

Position servo, 4 N m stall, 5 rad/s, +/-150 deg, 0.088 deg steps.

**$70** · 130 g

Command: position, -2.618 to 2.618 rad, in steps of 0.001536 rad. Up to 4 N m, 5 rad/s and 50 rad/s^2. Full torque at 2 deg of error (114.6 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -2.61799 to 2.61799 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.00153589 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.02, 0, 0.025) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.054) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.035, 0, 0.025) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

Smallest design that uses it:

```json
{"name": "servo_m example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "servo", "type": "servo_m", "attach": {"to": "base.top"}}
]}
```

### `servo_l`

Position servo, 10 N m stall, 4 rad/s, +/-150 deg, 0.088 deg steps.

**$190** · 300 g

Command: position, -2.618 to 2.618 rad, in steps of 0.001536 rad. Up to 10 N m, 4 rad/s and 40 rad/s^2. Full torque at 2 deg of error (286.5 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -2.61799 to 2.61799 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.00153589 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.025, 0, 0.031) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.066) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.042, 0, 0.031) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

Smallest design that uses it:

```json
{"name": "servo_l example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "servo", "type": "servo_l", "attach": {"to": "base.top"}}
]}
```

### `servo_xl`

Position servo, 30 N m stall, 3 rad/s, +/-150 deg, 0.022 deg steps.

**$480** · 850 g

Command: position, -2.618 to 2.618 rad, in steps of 0.000384 rad. Up to 30 N m, 3 rad/s and 25 rad/s^2. Full torque at 2 deg of error (859.4 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -2.61799 to 2.61799 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.000383972 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.033, 0, 0.04) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.084) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.0526, 0, 0.04) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

Smallest design that uses it:

```json
{"name": "servo_xl example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "servo", "type": "servo_xl", "attach": {"to": "base.top"}}
]}
```

### `turntable`

Slewing stage, continuous rotation, 8 N m, 1 rad/s.

**$150** · 900 g

Command: position, -1000 to 1000 rad, in steps of 0.0008727 rad. Up to 8 N m, 1 rad/s and 5 rad/s^2. Full torque at 1 deg of error (458.4 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -1000 to 1000 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.000872665 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), unlimited; moves `top` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `top` | (0, 0, 0.04) | (0, 0, 1) | (1, 0, 0) | top | ±0.04, ±0.04 | yes |

Smallest design that uses it:

```json
{"name": "turntable example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "table", "type": "turntable", "attach": {"to": "base.top"}}
]}
```

### `joint_s`

Robot joint module, 50 mm: 5 N m, 5 rad/s, +/-360 deg, 0.02 deg steps, 0.36 kg.

**$240** · 360 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 0.0003491 rad. Up to 5 N m, 5 rad/s and 40 rad/s^2. Full torque at 0.5 deg of error (573 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -6.28319 to 6.28319 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.000349066 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.031, 0, 0.023) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.054) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

Round faces: `base` 50 mm, `horn` 50 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "joint_s example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "joint", "type": "joint_s", "attach": {"to": "base.top"}}
]}
```

### `joint_m`

Robot joint module, 64 mm: 14 N m, 4 rad/s, +/-360 deg, 0.01 deg steps, 0.66 kg.

**$460** · 660 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 0.0001745 rad. Up to 14 N m, 4 rad/s and 30 rad/s^2. Full torque at 0.5 deg of error (1604 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -6.28319 to 6.28319 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 0.000174533 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.038, 0, 0.028) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.064) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

Round faces: `base` 64 mm, `horn` 64 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "joint_m example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "joint", "type": "joint_m", "attach": {"to": "base.top"}}
]}
```

### `joint_l`

Robot joint module, 80 mm: 36 N m, 3.3 rad/s, +/-360 deg, 0.005 deg steps, 1.2 kg.

**$820** · 1200 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 8.727e-05 rad. Up to 36 N m, 3.3 rad/s and 25 rad/s^2. Full torque at 0.5 deg of error (4125 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -6.28319 to 6.28319 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 8.72665e-05 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.046, 0, 0.034) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.076) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

Round faces: `base` 80 mm, `horn` 80 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "joint_l example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "joint", "type": "joint_l", "attach": {"to": "base.top"}}
]}
```

### `joint_xl`

Robot joint module, 100 mm: 80 N m, 3 rad/s, +/-360 deg, 0.005 deg steps, 2.1 kg.

**$1350** · 2100 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 8.727e-05 rad. Up to 80 N m, 3 rad/s and 20 rad/s^2. Full torque at 0.5 deg of error (9167 N m/rad).
Controller: send `{"<id>": value}`: angle of the output, -6.28319 to 6.28319 rad. `obs["joints"]["<id>"]` is the angle of the output now, in steps of 8.72665e-05 rad [rad]. `"init"`: angle of the output at the start of the episode [rad]; default 0.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.056, 0, 0.041) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.09) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

Round faces: `base` 100 mm, `horn` 100 mm. A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face.

Smallest design that uses it:

```json
{"name": "joint_xl example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "joint", "type": "joint_xl", "attach": {"to": "base.top"}}
]}
```

### `linear_stage`

Belt-driven linear rail with a carriage, cut to travel. 80 N, 0.30 m/s, 0.02 mm steps.

**$132 at the default size** · 720 g at the default size

Command and encoder are the carriage position in metres from end_a, 0 to travel.

Price [$] = `80 + 260 * travel`. Mass [kg] = `0.5 + 1.1 * travel`.

| parameter | values | default | |
|---|---|---|---|
| `travel` | number, 0.05 to 0.8 | `0.2` |  |

Command: position, 0 to 0.2 m, in steps of 2e-05 m. Up to 80 N, 0.3 m/s and 3 m/s^2. Full force at 2 mm of error (4e+04 N/m).
Controller: send `{"<id>": value}`: carriage position, 0 to 0.2 m. `obs["joints"]["<id>"]` is the carriage position now, in steps of 2e-05 m [m]. `"init"`: carriage position at the start of the episode [m]; default 0.
Joint: prismatic, axis (1, 0, 0) through (0, 0, 0), 0 to 0.2; moves `carriage` relative to `rail`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | rail | ±0.14, ±0 | yes |
| `end_a` | (-0.14, 0, 0.015) | (-1, 0, 0) | (0, 0, 1) | rail | none | no |
| `end_b` | (0.14, 0, 0.015) | (1, 0, 0) | (0, 0, 1) | rail | none | no |
| `carriage` | (-0.1, 0, 0.042) | (0, 0, 1) | (1, 0, 0) | carriage | ±0.02, ±0.02 | yes |

Smallest design that uses it:

```json
{"name": "linear_stage example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "slide", "type": "linear_stage", "travel": 0.2, "attach": {"to": "base.top"}}
]}
```

## Passive

### `hinge`

Free-turning bearing with the same ports as a servo. Optional damping, travel limits and return spring.

**$6** · 35 g

| parameter | values | default | |
|---|---|---|---|
| `damping` | number, 0 to 1 | `0.002` | N m s/rad |
| `range_deg` | list of 2 numbers, -180 to 180 | `[-170.0, 170.0]` |  |
| `spring` | number, 0 to 20 | `0.0` | N m/rad towards rest_deg |
| `rest_deg` | number, -180 to 180 | `0.0` |  |
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.967 to 2.967; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.015, 0, 0.015) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.034) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.0312, 0, 0.015) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

Smallest design that uses it:

```json
{"name": "hinge example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "pivot", "type": "hinge", "damping": 0.002, "range_deg": [-170.0, 170.0], "spring": 0.0, "rest_deg": 0.0, "attach": {"to": "base.top"}}
]}
```

## End effector

### `gripper_s`

Parallel jaw actuator, gap 0 to 70 mm, 30 N per jaw. Sold without fingers.

**$85** · 100 g

Command and encoder are the gap between the two jaw ports in metres. Grip force rises by the full force per millimetre of commanded squeeze.

Command: gap between the jaw ports, 0 to 0.07 m, in steps of 0.0001 m. Up to 30 N per jaw, 0.1 m/s and 1 m/s^2. Full force at 1 mm of error (3e+04 N/m).
Controller: send `{"<id>": value}`: gap between the two jaw ports, 0 to 0.07 m. `obs["joints"]["<id>"]` is the gap between the two jaw ports now, in steps of 0.0001 m [m]. `"init"`: gap between the two jaw ports at the start of the episode [m]; default 0.07.
Joint `l`: prismatic, axis (0, 1, 0) through (0, 0, 0), 0 to 0.035; moves `jaw_l` relative to `palm`.
Joint `r`: prismatic, axis (0, -1, 0) through (0, 0, 0), 0 to 0.035; moves `jaw_r` relative to `palm`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | palm | none | no |
| `jaw_l` | (0, 0, 0.045) | (0, 0, 1) | (0, -1, 0) | jaw_l | none | no |
| `jaw_r` | (0, -0, 0.045) | (0, 0, 1) | (0, 1, 0) | jaw_r | none | no |

Smallest design that uses it:

```json
{"name": "gripper_s example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}}
]}
```

### `gripper_w`

Parallel jaw actuator, gap 30 to 140 mm, 10 N per jaw. Sold without fingers.

**$120** · 160 g

Command and encoder are the gap between the two jaw ports in metres. Grip force rises by the full force per millimetre of commanded squeeze.

Command: gap between the jaw ports, 0.03 to 0.14 m, in steps of 0.0001 m. Up to 10 N per jaw, 0.1 m/s and 1 m/s^2. Full force at 1 mm of error (1e+04 N/m).
Controller: send `{"<id>": value}`: gap between the two jaw ports, 0.03 to 0.14 m. `obs["joints"]["<id>"]` is the gap between the two jaw ports now, in steps of 0.0001 m [m]. `"init"`: gap between the two jaw ports at the start of the episode [m]; default 0.14.
Joint `l`: prismatic, axis (0, 1, 0) through (0, 0, 0), 0 to 0.055; moves `jaw_l` relative to `palm`.
Joint `r`: prismatic, axis (0, -1, 0) through (0, 0, 0), 0 to 0.055; moves `jaw_r` relative to `palm`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | palm | none | no |
| `jaw_l` | (0, 0.015, 0.045) | (0, 0, 1) | (0, -1, 0) | jaw_l | none | no |
| `jaw_r` | (0, -0.015, 0.045) | (0, 0, 1) | (0, 1, 0) | jaw_r | none | no |

Smallest design that uses it:

```json
{"name": "gripper_w example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hand", "type": "gripper_w", "attach": {"to": "base.top"}}
]}
```

### `finger_flat`

Flat finger with a rubber pad on its +X face.

**$5** · 20.5 g at the default size

The pad face is the finger's X = 0 plane, so two of them on a gripper are exactly the commanded gap apart.

Price [$] = `5`. Mass [kg] = `0.008 + 0.25 * length * width / 0.016`.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.015 to 0.15 | `0.05` |  |
| `width` | number, 0.006 to 0.08 | `0.016` |  |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `tip` | (-0.0045, 0, 0.05) | (0, 0, 1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "finger_flat example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}},
  {"id": "left", "type": "finger_flat", "length": 0.05, "width": 0.016, "attach": {"to": "hand.jaw_l"}},
  {"id": "right", "type": "finger_flat", "length": 0.05, "width": 0.016, "attach": {"to": "hand.jaw_r"}}
]}
```

### `finger_vee`

Rubber-lined 120 degree V block for gripping cylinders.

**$9** · 29 g at the default size

The V vertex is 10 mm behind the X = 0 plane: two of them hold a cylinder of radius r at a gap of 2 * (1.155 * r - 0.010) m, for radii from about 9 to 28 mm. With groove "across" the centre of the V is (length - 0.0213) m from the finger's base. The V centres the cylinder between the jaws.

Price [$] = `9`. Mass [kg] = `0.014 + 0.3 * length`.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.03 to 0.15 | `0.05` |  |
| `width` | number, 0.01 to 0.06 | `0.02` |  |
| `groove` | `across` \| `along` | `"across"` | across: cylinder axis along the finger's Y; along: along the finger's Z |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "finger_vee example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}},
  {"id": "left", "type": "finger_vee", "length": 0.05, "width": 0.02, "groove": "across", "attach": {"to": "hand.jaw_l"}},
  {"id": "right", "type": "finger_vee", "length": 0.05, "width": 0.02, "groove": "across", "attach": {"to": "hand.jaw_r"}}
]}
```

### `vacuum_cup`

Suction cup with its own pump and vacuum switch, 26 mm across. Command 1 = on. Holds 6 N.

**$40** · 40 g

The cup face is 33 mm from the mount. While on, it seals to a flat smooth face at least as wide as the cup when its face is within 1 mm of that face and square to it within 10 degrees: on this bench that means the top of a dish lid or the underside of a dish base, not the flask. A sealed object is held rigidly against the cup until the command goes to 0, or the pull exceeds 6 N, or the peeling moment exceeds 0.04 N m (the seal then breaks). Its reading in obs["joints"] is 1 while sealed and 0 otherwise.

Command: 0 (off) or 1 (on).
Controller: send `{"<id>": value}`: 0 = off, 1 = on (0.5 or more counts as on). `obs["joints"]["<id>"]` is 1 while the cup is sealed to something, else 0 [0 or 1]. `"init"`: not used.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | stem | none | no |

Smallest design that uses it:

```json
{"name": "vacuum_cup example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "cup", "type": "vacuum_cup", "attach": {"to": "base.top"}}
]}
```

### `finger_tactile`

Flat finger whose rubber pad measures how hard it presses: 0 to 50 N, 0.05 N noise. Counts as a sensor.

**$38** · 22.5 g at the default size

Reads the force in N pressing on its pad, as the mean over the last control period (20 ms). Close a gripper until both pads read a few newtons and the dish is held without cracking it (a dish cracks at 15 N).

Price [$] = `38`. Mass [kg] = `0.010 + 0.25 * length * width / 0.016`.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.02 to 0.1 | `0.05` | finger length along +Z |
| `width` | number, 0.008 to 0.04 | `0.016` | pad width along Y |

Controller: `obs["sensors"]["<id>"]` is a number [N]: force pressing on the pad; the mean over the last control period (20 ms). Refreshed every control period (20 ms). Noise (one standard deviation): 0.05 N. Limits: 0 to 50 N.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `tip` | (-0.0045, 0, 0.05) | (0, 0, 1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "finger_tactile example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}},
  {"id": "left", "type": "finger_tactile", "length": 0.05, "width": 0.016, "attach": {"to": "hand.jaw_l"}},
  {"id": "right", "type": "finger_tactile", "length": 0.05, "width": 0.016, "attach": {"to": "hand.jaw_r"}}
]}
```

## Locomotion

### `wheel_drive`

Gearmotor with a 70 mm rubber wheel, 0.8 N m, 15 rad/s. Command = wheel speed in rad/s.

**$30** · 160 g

The wheel rolls along the part's X and stands 27 mm to the part's +Y side of the motor. Mounted under a chassis (`deck.under`, the part's +Z pointing down) its contact point is 70 mm below the deck, and a positive speed drives the machine towards the part's -X at 35 mm per radian: at roll 0 that is the chassis's -X. Two drives at roll 0 take the same command to go straight; turn one by roll 180 to put both wheels outboard, and it then takes the opposite sign. The wheel speed read back is the speed of the wheel, not of the machine: a wheel that slips or spins in the air still reads its command.

Command: speed, -15 to 15 rad/s. Stall torque 0.8 N m; the speed changes by at most 60 rad/s^2.
Controller: send `{"<id>": value}`: wheel speed, -15 to 15 rad/s; positive turns the wheel counter-clockwise about the part's +Y, which rolls a machine standing on that wheel towards the part's -X. `obs["joints"]["<id>"]` is the wheel's speed now, not quantised [rad/s]. `"init"`: not used.
Joint: revolute, axis (0, 1, 0) through (0, 0, 0.035), unlimited; moves `wheel` relative to `motor`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | motor | none | no |

Smallest design that uses it:

```json
{"name": "wheel_drive example", "parts": [
  {"id": "deck", "type": "chassis", "mount": {"xy": [0.3, 0.0], "yaw": 0}},
  {"id": "left", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, -0.045]}},
  {"id": "right", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, 0.045]}},
  {"id": "front", "type": "caster", "attach": {"to": "deck.under", "offset": [0.06, 0.0]}},
  {"id": "rear", "type": "caster", "attach": {"to": "deck.under", "offset": [-0.06, 0.0]}}
]}
```

### `caster`

Ball caster, 69 mm tall: 1 mm shorter than the drive wheel, so the wheels keep their grip.

**$5** · 30 g

It slides in every direction (friction 0.05). Two drive wheels and one or two casters make a machine that steers by the difference of its wheel speeds.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "caster example", "parts": [
  {"id": "deck", "type": "chassis", "mount": {"xy": [0.3, 0.0], "yaw": 0}},
  {"id": "left", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, -0.045]}},
  {"id": "right", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, 0.045]}},
  {"id": "front", "type": "caster", "attach": {"to": "deck.under", "offset": [0.06, 0.0]}},
  {"id": "rear", "type": "caster", "attach": {"to": "deck.under", "offset": [-0.06, 0.0]}}
]}
```

## Sensor

### `camera`

Fiducial tracking camera: reports where tagged labware is, 10 Hz, about 1 mm noise, 70 degree cone, 1.5 m range.

**$160** · 80 g

It sees an object only if nothing blocks the line of sight to its tag.

| parameter | values | default | |
|---|---|---|---|
| `tilt` | number, 0 to 90 | `0.0` | degrees the view axis leans from the part's +Z towards its +X |

Controller: `obs["sensors"]["<id>"]` is a dict: `t`: time the frame was taken [s]; `objects`: one entry per tagged object in view, by name (dish_base_00, dish_lid_00, flask, additive_vessel, ...): {"pos": [x, y, z] of the object's origin in the bench frame [m], "up": the object's +Z as a unit vector in the bench frame}; an object out of view, out of range or hidden is absent. Refreshed every 100 ms (10 Hz); between frames the last one is repeated with its time `t`. Noise (one standard deviation): 0.5 mm + 1 mm per metre of distance, on each axis of pos; up is exact. Limits: tags between 0.08 and 1.5 m, within 35 degrees of the view axis, with a clear line of sight.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "camera example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "cam", "type": "camera", "tilt": 0.0, "attach": {"to": "base.top"}}
]}
```

### `load_cell`

Inline force sensor: axial force between its two faces, 1 gram-force noise, 50 N range.

**$45** · 30 g

Reads positive when the load pulls the two faces apart. Each reading is the mean force over the last control period (20 ms).

Controller: `obs["sensors"]["<id>"]` is a number [N]: axial force between the two faces, positive when the load pulls them apart; the mean over the last control period (20 ms). Its own load-side half (15 g) counts as load. Refreshed every control period (20 ms). Noise (one standard deviation): 0.01 N. Limits: clipped to +/-50 N.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | base | none | no |
| `out` | (0, 0, 0.014) | (0, 0, 1) | (1, 0, 0) | out | none | no |

Smallest design that uses it:

```json
{"name": "load_cell example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "cell", "type": "load_cell", "attach": {"to": "base.top"}}
]}
```

### `scale`

Bench balance with a 130 mm pan 28 mm above the bench, 0.01 g steps, 2 kg range. A fixed root.

**$140** · 680 g · root part (bolted to the bench)

Root part. Reads the mass resting on the pan in grams, averaged over the last control period (20 ms).

Controller: `obs["sensors"]["<id>"]` is a number [g]: mass resting on the pan, zeroed at the start of the episode; the mean over the last control period (20 ms). Refreshed every control period (20 ms). Noise (one standard deviation): 0.02 g, reported in steps of 0.01 g. Limits: clipped to +/-2000 g.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | housing | none | no |

Smallest design that uses it:

```json
{"name": "scale example", "parts": [
  {"id": "balance", "type": "scale", "mount": {"xy": [0.3, 0.0], "yaw": 0}}
]}
```

### `distance`

Time-of-flight range sensor along its +Z, 10 mm to 1 m, 1 mm noise.

**$12** · 5 g

Controller: `obs["sensors"]["<id>"]` is a number [m]: distance from the sensor to the first surface along the part's +Z. Refreshed every control period (20 ms). Noise (one standard deviation): 1 mm. Limits: reads 1 when nothing is within 1 m; nearer than 0.01 m reads 0.01.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "distance example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "range", "type": "distance", "attach": {"to": "base.top"}}
]}
```

### `bumper`

Contact switch with a 22 mm paddle. Reads 1 while something presses it.

**$4** · 4 g

Controller: `obs["sensors"]["<id>"]` is a number [0 or 1]: 1 while something presses the paddle, else 0. Refreshed every control period (20 ms). Noise (one standard deviation): none.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "bumper example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "touch", "type": "bumper", "attach": {"to": "base.top"}}
]}
```

### `lidar`

Scanning lidar: 180 ranges around its +Z every 2 degrees, 30 mm to 4 m, 10 Hz, 8 mm noise.

**$90** · 47 g

Reads {t, angle_step_deg, ranges}: ranges[k] is the distance in metres to the nearest surface in the direction k x 2 degrees from the part's +X, turning towards its +Y, in the plane 27 mm above its mounting face. 0 means no return. It sees the bench, the labware and the robot's own moving parts, but not the rigid assembly it is bolted to.

Controller: `obs["sensors"]["<id>"]` is a dict: `t`: time the scan was taken [s]; `angle_step_deg`: angle between neighbouring rays: 2 degrees; `ranges`: list of 180 distances [m]; ranges[k] looks k x 2 degrees from the part's +X towards its +Y; 0 = no return. Refreshed every 100 ms (10 Hz); between frames the last one is repeated with its time `t`. Noise (one standard deviation): 8 mm on each range. Limits: returns between 0.03 and 4 m.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "lidar example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "scan", "type": "lidar", "attach": {"to": "base.top"}}
]}
```

### `depth_camera`

Depth camera: a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz, noise 0.5 mm + 4 mm per metre squared.

**$270** · 75 g

Reads {t, columns, rows, depth}: depth[r][c] is the distance in metres along the view axis to the nearest surface seen by that pixel; 0 means no return. With tilt 90 the camera looks along the part's +X and the image is upright: row 0 is the top (the part's +Z side), column 0 the left as the camera sees it. It measures surfaces, not names: finding the dish in the image is the controller's job.

| parameter | values | default | |
|---|---|---|---|
| `tilt` | number, 0 to 90 | `0.0` | degrees the view axis leans from the part's +Z towards its +X |

Controller: `obs["sensors"]["<id>"]` is a dict: `t`: time the frame was taken [s]; `columns`: image width: 32; `rows`: image height: 24; `depth`: 24 rows of 32 distances along the view axis [m], row 0 at the top; 0 = no return. Refreshed every 100 ms (10 Hz); between frames the last one is repeated with its time `t`. Noise (one standard deviation): 0.5 mm + 4 mm x (depth in metres) squared, on each pixel. Limits: returns between 0.07 and 1.5 m; view 87 x 58 degrees.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "depth_camera example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "eye", "type": "depth_camera", "tilt": 0.0, "attach": {"to": "base.top"}}
]}
```

### `imu`

Inertial unit: acceleration and turn rate on three axes, every control period.

**$25** · 3 g

Reads {accel, gyro, up, tilt_deg}: accel in m/s^2 in the part's own axes, gravity included (at rest it reads 9.81 along whichever of its axes points up), noise 0.03 m/s^2; gyro in rad/s about the part's own axes, noise 0.003 rad/s; up is the unit's own fused estimate of which way is up, in the part's axes, and tilt_deg the angle between the part's +Z and straight up, good to about 0.3 degrees. On a gripper, tilt_deg is how far the flask is tipped.

Controller: `obs["sensors"]["<id>"]` is a dict: `accel`: [x, y, z] acceleration in the part's own axes, gravity included [m/s^2]; `gyro`: [x, y, z] turn rate about the part's own axes [rad/s]; `up`: which way is up, as a unit vector in the part's own axes; `tilt_deg`: angle between the part's +Z and straight up [degrees]. Refreshed every control period (20 ms). Noise (one standard deviation): accel 0.03 m/s^2, gyro 0.003 rad/s, up about 0.3 degrees. Limits: accel clipped to +/-156 m/s^2, gyro to +/-34.9 rad/s.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "imu example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "unit", "type": "imu", "attach": {"to": "base.top"}}
]}
```

### `force_torque`

Six-axis force and torque sensor between its two faces: 150 N and 5 N m range, 0.05 N and 0.002 N m noise.

**$780** · 92 g

Reads {force, torque}: what the load side applies to the sensor, in N and N m in the part's own axes, as the mean over the last control period (20 ms). force[2] is positive when the load pulls the two faces apart, negative when it presses them together.

Controller: `obs["sensors"]["<id>"]` is a dict: `force`: [x, y, z] force the load side applies to the sensor, in the part's own axes [N]; the mean over the last control period (20 ms). Its own load-side half (42 g) counts as load; `torque`: [x, y, z] torque the load side applies, about the middle of the sensor, in the part's own axes [N m]. Refreshed every control period (20 ms). Noise (one standard deviation): force 0.05 N, torque 0.002 N m. Limits: clipped to +/-150 N and +/-5 N m.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | base | none | no |
| `out` | (0, 0, 0.02) | (0, 0, 1) | (1, 0, 0) | out | none | no |

Smallest design that uses it:

```json
{"name": "force_torque example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "wrist", "type": "force_torque", "attach": {"to": "base.top"}}
]}
```

### `level`

Laser displacement sensor along its +Z, 30 to 300 mm, 0.1 mm noise. It sees the surface of the liquid in a dish.

**$320** · 35 g

Reads the distance in metres to the first surface along its beam (300 mm when nothing is in range). Held above an open dish it reads the agar surface: each millilitre poured into a 90 mm dish brings the reading 0.17 mm closer, so the volume in the dish is (empty reading - reading) x the dish's inner area. The beam leaves the sensor 12 mm towards its +Y from the centre of its top face.

Controller: `obs["sensors"]["<id>"]` is a number [m]: distance from the sensor to the first surface along its beam; the agar surface inside a dish counts. Refreshed every control period (20 ms). Noise (one standard deviation): 0.1 mm. Limits: reads 0.3 when nothing is within 0.3 m; nearer than 0.03 m reads 0.03.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

Smallest design that uses it:

```json
{"name": "level example", "parts": [
  {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}},
  {"id": "probe", "type": "level", "attach": {"to": "base.top"}}
]}
```

## Kit versions

* **0.5**: A caster is 69 mm tall, 1 mm shorter than a drive wheel (it was 70 mm): on two wheels and two casters the wheels now keep their grip and the machine moves at wheel radius x wheel speed. Design files are unchanged; a wheeled machine drives faster than under 0.4. Result files record the kit version and hashes of the design and the controller. A joint module wider than the seat or flange it is bolted to draws a warning.
* **0.4**: Robot joint modules (joint_s, joint_m, joint_l, joint_xl), arm links and columns.
* **0.3**: Lidar, depth camera, inertial unit, force/torque sensor, liquid level sensor and tactile finger.
* **0.2**: Printed parts of any shape.

