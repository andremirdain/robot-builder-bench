# The parts kit

Everything a design may use. A design is a tree of these parts, each attached by one of its ports
to a port of a part that is already there. Units: metres, kilograms, newtons, newton-metres,
radians for joint commands and readings, degrees for `roll`, `yaw`, `euler` and `tilt` in a design
file. Prices are notional US dollars and are charged against the task budget.

## How parts connect

A **port** is a mounting face: a point, an outward normal (the port's Z) and a reference direction
in the face (the port's X). Attaching is always the same operation:

> put the child's port on the parent's port, normals opposed; with `roll` 0 the child's port X lies
> along the parent's port X; `roll` turns the child about the parent port's normal.

```json
{"id": "upper", "type": "beam", "length": 0.30,
 "attach": {"to": "shoulder.arm", "with": "base", "roll": 0, "offset": [0, 0]}}
```

* `to`: `<parent id>.<port>`. `with`: the child's own port, `base` if omitted.
* A part attached by its `base` port grows out of the parent along the parent port's normal: its
  own +Z is that normal, and at roll 0 its own +X is the parent port's X.
* `offset: [u, v]` slides the mate along the parent port's X and Y, within that port's offset
  span (a beam's side faces, for example, accept an offset along the beam). `with_offset` does
  the same on the child's port.
* A port takes one child unless the table says it takes several.
* A design has one or more **root** parts, placed with `"mount": {"xy": [x, y], "yaw": degrees}`
  instead of `attach`. Fixed roots are bolted to the bench; free roots rest on it.
* A part with a joint has ports on both sides of the joint. Whatever is attached to the moving
  side moves. The command keeps its meaning whichever side is mounted.
* `"init"` on an actuated part sets its position at the start of the episode.

`rbb check design.json` prints where every part, port and joint axis ended up in the bench frame,
which is the quickest way to find a wrong roll.

## What the simulation enforces

* Every drive saturates at its rated force or torque and takes commands and reports positions in
  steps of its resolution. A position command is followed along a trapezoidal profile: no faster
  than the rated speed, accelerating and braking no harder than the rated acceleration. Ramps you
  generate yourself in 20 ms steps are followed smoothly.
* The controller reads its own actuators and the sensors in the design. Nothing else: no object
  poses, no liquid volumes, unless a sensor measures them.
* Mass is real. A long arm on a small servo sags or stalls.
* Parts of the robot collide with each other, the bench and the labware. Two parts joined at a
  port, and the two sides of a joint, do not collide with each other.
* A dish or lid squeezed or struck with more than 15 N cracks; a flask hit with more than 150 N
  breaks. Both are scored.
* At most 64 parts, 16 actuated parts, 8 sensors and 10 printed parts per design.
* The robot must start inside the workspace: 0.15 m beyond the bench edges, 1.2 m above it.

## Check the hardware before you simulate

`rbb verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed S] [--json]` answers
"would this machine hold up as hardware?" by calculation. It needs no controller, runs no episode,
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
| `chassis` | structure | $13.76+ | Aluminium deck that rests on the bench, free to move. A free root for wheeled machines. |
| `beam` | structure | $7+ | Aluminium T-slot extrusion, cut to length: 20 x 20 mm, or 30 or 40 mm square for arms and masts that carry weight. |
| `plate` | structure | $7+ | 5 mm aluminium plate, cut to size. |
| `printed` | structure | $2.48+ | A 3D-printed part of any shape: up to 16 solids (boxes, cylinders, spheres, convex hulls of points, extruded outlines, turned profiles), with ports where you put them. Make your own fingers, hooks, scoops, cradles and funnels. |
| `servo_s` | actuator | $22 | Position servo, 1.5 N m stall, 6 rad/s, +/-150 deg, 0.29 deg steps. |
| `servo_m` | actuator | $70 | Position servo, 4 N m stall, 5 rad/s, +/-150 deg, 0.088 deg steps. |
| `servo_l` | actuator | $190 | Position servo, 10 N m stall, 4 rad/s, +/-150 deg, 0.088 deg steps. |
| `servo_xl` | actuator | $480 | Position servo, 30 N m stall, 3 rad/s, +/-150 deg, 0.022 deg steps. |
| `turntable` | actuator | $150 | Slewing stage, continuous rotation, 8 N m, 1 rad/s. |
| `joint_s` | actuator | $240 | Robot joint module, 50 mm: 5 N m, 5 rad/s, +/-360 deg, 0.02 deg steps, 0.36 kg. |
| `joint_m` | actuator | $460 | Robot joint module, 64 mm: 14 N m, 4 rad/s, +/-360 deg, 0.01 deg steps, 0.66 kg. |
| `joint_l` | actuator | $820 | Robot joint module, 80 mm: 36 N m, 3.3 rad/s, +/-360 deg, 0.005 deg steps, 1.2 kg. |
| `joint_xl` | actuator | $1350 | Robot joint module, 100 mm: 80 N m, 3 rad/s, +/-360 deg, 0.005 deg steps, 2.1 kg. |
| `arm_link` | structure | $53.75+ | Arm link: a round aluminium tube with a cast joint seat at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules. |
| `tube` | structure | $30+ | Round aluminium column with a bolt flange at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules. |
| `linear_stage` | actuator | $132+ | Belt-driven linear rail with a carriage, cut to travel. 80 N, 0.30 m/s, 0.02 mm steps. |
| `hinge` | passive | $6 | Free-turning bearing with the same ports as a servo. Optional damping, travel limits and return spring. |
| `gripper_s` | end effector | $85 | Parallel jaw actuator, gap 0 to 70 mm, 30 N per jaw. Sold without fingers. |
| `gripper_w` | end effector | $120 | Parallel jaw actuator, gap 30 to 140 mm, 10 N per jaw. Sold without fingers. |
| `finger_flat` | end effector | $5 | Flat finger with a rubber pad on its +X face. |
| `finger_vee` | end effector | $9 | Rubber-lined 120 degree V block for gripping cylinders. |
| `vacuum_cup` | end effector | $40 | Suction cup with its own pump and vacuum switch, 26 mm across. Command 1 = on. Holds 6 N. |
| `wheel_drive` | locomotion | $30 | Gearmotor with a 70 mm rubber wheel, 0.8 N m, 15 rad/s. Command = wheel speed in rad/s. |
| `caster` | locomotion | $5 | Ball caster, 70 mm tall to match the drive wheel. |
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

A `+` means the price grows with size: a 20 mm beam is $3 + $20 per metre (30 mm: $4 + $32, 40 mm: $5 + $48), a plate $4 and a chassis deck $8, each + $300 per square metre, a linear stage $80 + $260 per metre of travel, a printed part $2 + $0.12 (PLA) or $0.20 (TPU) per cubic centimetre.

## Structure

### `base_plate`

Steel plate bolted to the bench. A fixed root.

**$20** · 900 g · root part (bolted to the bench)

Root part: give "mount": {"xy": [x, y], "yaw": degrees}.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `top` | (0, 0, 0.008) | (0, 0, 1) | (1, 0, 0) | body | ±0.05, ±0.05 | yes |

### `chassis`

Aluminium deck that rests on the bench, free to move. A free root for wheeled machines.

**$13.76 at the default size** · 311 g at the default size · root part (rests on the bench, free to move)

Root part. It is set down so that its lowest attached part just touches the bench.

| parameter | values | default | |
|---|---|---|---|
| `size` | list of 2 numbers, 0.06 to 0.4 | `[0.16, 0.12]` | [length x, width y] |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `top` | (0, 0, 0.006) | (0, 0, 1) | (1, 0, 0) | body | ±0.08, ±0.06 | yes |
| `under` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | ±0.08, ±0.06 | yes |

### `beam`

Aluminium T-slot extrusion, cut to length: 20 x 20 mm, or 30 or 40 mm square for arms and masts that carry weight.

**$7 at the default size** · 100 g at the default size

Everything is rigid in simulation, so a heavier section buys no stiffness there; it is what a real arm of that reach and load would need, and its weight and price count.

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

### `plate`

5 mm aluminium plate, cut to size.

**$7 at the default size** · 135 g at the default size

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

### `printed`

A 3D-printed part of any shape: up to 16 solids (boxes, cylinders, spheres, convex hulls of points, extruded outlines, turned profiles), with ports where you put them. Make your own fingers, hooks, scoops, cradles and funnels.

**$2.48 at the default size** · 1.8 g at the default size

Rigid in simulation whatever the material. Overlapping shapes are charged twice. Collisions use convex pieces: an outline is cut into convex polygons, a turned profile into 16 wedges per turn (an inner wall is flat across each wedge, up to 2 % of its radius inside the true surface); a part may have 96 pieces in all. Walls under 1.5 mm do not print.

| parameter | values | default | |
|---|---|---|---|
| `shapes` | see below |  | list of {"type": "box", "size": [x, y, z]} \| {"type": "cylinder", "radius": r, "length": l} \| {"type": "sphere", "radius": r} \| {"type": "hull", "points": [[x, y, z], ...]} (the convex hull of 4 to 32 points) \| {"type": "extrude", "outline": [[x, y], ...], "height": h} (any outline that does not cross itself, concave allowed, raised from z = 0 to h) \| {"type": "revolve", "profile": [[r, z], ...], "angle": 360} (a closed profile turned about Z; keep it off the axis for a hollow cup, funnel or ring), each with optional "pos" and "euler" (degrees); a cylinder lies along its own Z |
| `material` | `pla` \| `tpu` | `"pla"` | pla is rigid and slippery (friction 0.4); tpu is rubbery (friction 1.0) |
| `ports` | see below |  | optional list of {"name", "pos", "z" (outward normal), "x" (optional reference)} where children attach |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `arm_link`

Arm link: a round aluminium tube with a cast joint seat at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.

**$53.75 at the default size** · 465.1 g at the default size

How an industrial arm is built: joint.horn -> link `a-` or `a+` (the link swings about the joint's axis), then the next joint's `base` on `b+` or `b-` (its axis parallel to the first) and so on. The seat faces are as wide as the joint, so joint and link read as one housing. Rigid in simulation; the hardware check bends it as a round tube.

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

### `tube`

Round aluminium column with a bolt flange at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.

**$30 at the default size** · 295.7 g at the default size

A pedestal, a column or an in-line forearm. Rigid in simulation; the hardware check bends it as a round tube.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.04 to 0.8 | `0.2` |  |
| `size` | `50` \| `64` \| `80` \| `100` | `64` | flange diameter in mm; the tube is 36, 46, 58 or 72 mm across |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `end` | (0, 0, 0.2) | (0, 0, 1) | (1, 0, 0) | body | none | no |

## Actuator

### `servo_s`

Position servo, 1.5 N m stall, 6 rad/s, +/-150 deg, 0.29 deg steps.

**$22** · 60 g

Command: position, -2.618 to 2.618 rad, in steps of 0.005061 rad. Up to 1.5 N m, 6 rad/s and 60 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.016, 0, 0.02) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.044) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.03, 0, 0.02) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

### `servo_m`

Position servo, 4 N m stall, 5 rad/s, +/-150 deg, 0.088 deg steps.

**$70** · 130 g

Command: position, -2.618 to 2.618 rad, in steps of 0.001536 rad. Up to 4 N m, 5 rad/s and 50 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.02, 0, 0.025) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.054) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.035, 0, 0.025) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

### `servo_l`

Position servo, 10 N m stall, 4 rad/s, +/-150 deg, 0.088 deg steps.

**$190** · 300 g

Command: position, -2.618 to 2.618 rad, in steps of 0.001536 rad. Up to 10 N m, 4 rad/s and 40 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.025, 0, 0.031) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.066) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.042, 0, 0.031) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

### `servo_xl`

Position servo, 30 N m stall, 3 rad/s, +/-150 deg, 0.022 deg steps.

**$480** · 850 g

Command: position, -2.618 to 2.618 rad, in steps of 0.000384 rad. Up to 30 N m, 3 rad/s and 25 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -2.618 to 2.618; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.033, 0, 0.04) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.084) | (0, 0, 1) | (1, 0, 0) | horn | none | no |
| `arm` | (0.0526, 0, 0.04) | (1, 0, 0) | (0, 0, 1) | horn | none | no |

### `turntable`

Slewing stage, continuous rotation, 8 N m, 1 rad/s.

**$150** · 900 g

Command: position, -1000 to 1000 rad, in steps of 0.0008727 rad. Up to 8 N m, 1 rad/s and 5 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), unlimited; moves `top` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `top` | (0, 0, 0.04) | (0, 0, 1) | (1, 0, 0) | top | ±0.04, ±0.04 | yes |

### `joint_s`

Robot joint module, 50 mm: 5 N m, 5 rad/s, +/-360 deg, 0.02 deg steps, 0.36 kg.

**$240** · 360 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 0.0003491 rad. Up to 5 N m, 5 rad/s and 40 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.031, 0, 0.023) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.054) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

### `joint_m`

Robot joint module, 64 mm: 14 N m, 4 rad/s, +/-360 deg, 0.01 deg steps, 0.66 kg.

**$460** · 660 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 0.0001745 rad. Up to 14 N m, 4 rad/s and 30 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.038, 0, 0.028) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.064) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

### `joint_l`

Robot joint module, 80 mm: 36 N m, 3.3 rad/s, +/-360 deg, 0.005 deg steps, 1.2 kg.

**$820** · 1200 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 8.727e-05 rad. Up to 36 N m, 3.3 rad/s and 25 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.046, 0, 0.034) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.076) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

### `joint_xl`

Robot joint module, 100 mm: 80 N m, 3 rad/s, +/-360 deg, 0.005 deg steps, 2.1 kg.

**$1350** · 2100 g

The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.

Command: position, -6.283 to 6.283 rad, in steps of 8.727e-05 rad. Up to 80 N m, 3 rad/s and 20 rad/s^2.
Joint: revolute, axis (0, 0, 1) through (0, 0, 0), -6.283 to 6.283; moves `horn` relative to `case`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | case | none | no |
| `side` | (-0.056, 0, 0.041) | (-1, 0, 0) | (0, 0, 1) | case | none | no |
| `horn` | (0, 0, 0.09) | (0, 0, 1) | (1, 0, 0) | horn | none | no |

### `linear_stage`

Belt-driven linear rail with a carriage, cut to travel. 80 N, 0.30 m/s, 0.02 mm steps.

**$132 at the default size** · 720 g at the default size

Command and encoder are the carriage position in metres from end_a, 0 to travel.

| parameter | values | default | |
|---|---|---|---|
| `travel` | number, 0.05 to 0.8 | `0.2` |  |

Command: position, 0 to 0.2 m, in steps of 2e-05 m. Up to 80 N, 0.3 m/s and 3 m/s^2.
Joint: prismatic, axis (1, 0, 0) through (0, 0, 0), 0 to 0.2; moves `carriage` relative to `rail`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | rail | ±0.14, ±0 | yes |
| `end_a` | (-0.14, 0, 0.015) | (-1, 0, 0) | (0, 0, 1) | rail | none | no |
| `end_b` | (0.14, 0, 0.015) | (1, 0, 0) | (0, 0, 1) | rail | none | no |
| `carriage` | (-0.1, 0, 0.042) | (0, 0, 1) | (1, 0, 0) | carriage | ±0.02, ±0.02 | yes |

## Passive

### `hinge`

Free-turning bearing with the same ports as a servo. Optional damping, travel limits and return spring.

**$6 at the default size** · 35 g at the default size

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

## End effector

### `gripper_s`

Parallel jaw actuator, gap 0 to 70 mm, 30 N per jaw. Sold without fingers.

**$85** · 100 g

Command and encoder are the gap between the two jaw ports in metres. Grip force rises by the full force per millimetre of commanded squeeze.

Command: gap between the jaw ports, 0 to 0.07 m, in steps of 0.0001 m. Up to 30 N per jaw, 0.1 m/s and 1 m/s^2.
Joint `l`: prismatic, axis (0, 1, 0) through (0, 0, 0), 0 to 0.035; moves `jaw_l` relative to `palm`.
Joint `r`: prismatic, axis (0, -1, 0) through (0, 0, 0), 0 to 0.035; moves `jaw_r` relative to `palm`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | palm | none | no |
| `jaw_l` | (0, 0, 0.045) | (0, 0, 1) | (0, -1, 0) | jaw_l | none | no |
| `jaw_r` | (0, -0, 0.045) | (0, 0, 1) | (0, 1, 0) | jaw_r | none | no |

### `gripper_w`

Parallel jaw actuator, gap 30 to 140 mm, 10 N per jaw. Sold without fingers.

**$120** · 160 g

Command and encoder are the gap between the two jaw ports in metres. Grip force rises by the full force per millimetre of commanded squeeze.

Command: gap between the jaw ports, 0.03 to 0.14 m, in steps of 0.0001 m. Up to 10 N per jaw, 0.1 m/s and 1 m/s^2.
Joint `l`: prismatic, axis (0, 1, 0) through (0, 0, 0), 0 to 0.055; moves `jaw_l` relative to `palm`.
Joint `r`: prismatic, axis (0, -1, 0) through (0, 0, 0), 0 to 0.055; moves `jaw_r` relative to `palm`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | palm | none | no |
| `jaw_l` | (0, 0.015, 0.045) | (0, 0, 1) | (0, -1, 0) | jaw_l | none | no |
| `jaw_r` | (0, -0.015, 0.045) | (0, 0, 1) | (0, 1, 0) | jaw_r | none | no |

### `finger_flat`

Flat finger with a rubber pad on its +X face.

**$5 at the default size** · 20.5 g at the default size

The pad face is the finger's X = 0 plane, so two of them on a gripper are exactly the commanded gap apart.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.015 to 0.15 | `0.05` |  |
| `width` | number, 0.006 to 0.08 | `0.016` |  |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `tip` | (-0.0045, 0, 0.05) | (0, 0, 1) | (1, 0, 0) | body | none | no |

### `finger_vee`

Rubber-lined 120 degree V block for gripping cylinders.

**$9 at the default size** · 29 g at the default size

The V vertex is 10 mm behind the X = 0 plane: two of them hold a cylinder of radius r at a gap of 2 * (1.155 * r - 0.010) m, for radii from about 9 to 28 mm. With groove "across" the centre of the V is (length - 0.0213) m from the finger's base. The V centres the cylinder between the jaws.

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.03 to 0.15 | `0.05` |  |
| `width` | number, 0.01 to 0.06 | `0.02` |  |
| `groove` | `across` \| `along` | `"across"` | across: cylinder axis along the finger's Y; along: along the finger's Z |

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `vacuum_cup`

Suction cup with its own pump and vacuum switch, 26 mm across. Command 1 = on. Holds 6 N.

**$40** · 40 g

The cup face is 33 mm from the mount. While on, it seals to a flat smooth face at least as wide as the cup when its face is within 1 mm of that face and square to it within 10 degrees: on this bench that means the top of a dish lid or the underside of a dish base, not the flask. A sealed object is held rigidly against the cup until the command goes to 0, or the pull exceeds 6 N, or the peeling moment exceeds 0.04 N m (the seal then breaks). Its reading in obs["joints"] is 1 while sealed and 0 otherwise.

Command: 0 (off) or 1 (on).

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | stem | none | no |

### `finger_tactile`

Flat finger whose rubber pad measures how hard it presses: 0 to 50 N, 0.05 N noise. Counts as a sensor.

**$38 at the default size** · 22.5 g at the default size

Reads the force in N pressing on its pad, as the mean over the last control period (20 ms). Close a gripper until both pads read a few newtons and the dish is held without cracking it (a dish cracks at 15 N).

| parameter | values | default | |
|---|---|---|---|
| `length` | number, 0.02 to 0.1 | `0.05` | finger length along +Z |
| `width` | number, 0.008 to 0.04 | `0.016` | pad width along Y |

Sensor `tactile`: range_n 50.0, noise_n 0.05.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |
| `tip` | (-0.0045, 0, 0.05) | (0, 0, 1) | (1, 0, 0) | body | none | no |

## Locomotion

### `wheel_drive`

Gearmotor with a 70 mm rubber wheel, 0.8 N m, 15 rad/s. Command = wheel speed in rad/s.

**$30** · 160 g

The wheel rolls along the part's X. Mounted under a chassis its contact point is 70 mm below the deck.

Command: speed, -15 to 15 rad/s. Stall torque 0.8 N m; the speed changes by at most 60 rad/s^2.
Joint: revolute, axis (0, 1, 0) through (0, 0, 0.035), unlimited; moves `wheel` relative to `motor`.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | motor | none | no |

### `caster`

Ball caster, 70 mm tall to match the drive wheel.

**$5** · 30 g

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

## Sensor

### `camera`

Fiducial tracking camera: reports where tagged labware is, 10 Hz, about 1 mm noise, 70 degree cone, 1.5 m range.

**$160 at the default size** · 80 g at the default size

It sees an object only if nothing blocks the line of sight to its tag.

| parameter | values | default | |
|---|---|---|---|
| `tilt` | number, 0 to 90 | `0.0` | degrees the view axis leans from the part's +Z towards its +X |

Sensor `camera`: half_angle 0.6108652381980153, range (0.08, 1.5), rate_hz 10.0, noise_m 0.0005, noise_per_m 0.001.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `load_cell`

Inline force sensor: axial force between its two faces, 1 gram-force noise, 50 N range.

**$45** · 30 g

Reads positive when the load pulls the two faces apart. Each reading is the mean force over the last control period (20 ms).

Sensor `load_cell`: range_n 50.0, noise_n 0.01.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | base | none | no |
| `out` | (0, 0, 0.014) | (0, 0, 1) | (1, 0, 0) | out | none | no |

### `scale`

Bench balance with a 130 mm pan 28 mm above the bench, 0.01 g steps, 2 kg range. A fixed root.

**$140** · 680 g · root part (bolted to the bench)

Root part. Reads the mass resting on the pan in grams, averaged over the last control period (20 ms).

Sensor `scale`: range_g 2000.0, noise_g 0.02, resolution_g 0.01.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | housing | none | no |

### `distance`

Time-of-flight range sensor along its +Z, 10 mm to 1 m, 1 mm noise.

**$12** · 5 g

Sensor `distance`: range (0.01, 1.0), noise_m 0.001.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `bumper`

Contact switch with a 22 mm paddle. Reads 1 while something presses it.

**$4** · 4 g

Sensor `bumper`: .

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `lidar`

Scanning lidar: 180 ranges around its +Z every 2 degrees, 30 mm to 4 m, 10 Hz, 8 mm noise.

**$90** · 47 g

Reads {t, angle_step_deg, ranges}: ranges[k] is the distance in metres to the nearest surface in the direction k x 2 degrees from the part's +X, turning towards its +Y, in the plane 27 mm above its mounting face. 0 means no return. It sees the bench, the labware and the robot's own moving parts, but not the rigid assembly it is bolted to.

Sensor `lidar`: rays 180, range (0.03, 4.0), rate_hz 10.0, noise_m 0.008.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `depth_camera`

Depth camera: a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz, noise 0.5 mm + 4 mm per metre squared.

**$270 at the default size** · 75 g at the default size

Reads {t, columns, rows, depth}: depth[r][c] is the distance in metres along the view axis to the nearest surface seen by that pixel; 0 means no return. With tilt 90 the camera looks along the part's +X and the image is upright: row 0 is the top (the part's +Z side), column 0 the left as the camera sees it. It measures surfaces, not names: finding the dish in the image is the controller's job.

| parameter | values | default | |
|---|---|---|---|
| `tilt` | number, 0 to 90 | `0.0` | degrees the view axis leans from the part's +Z towards its +X |

Sensor `depth_camera`: columns 32, rows 24, half_angle_h 0.7592182246175333, half_angle_v 0.5061454830783556, range (0.07, 1.5), rate_hz 10.0, noise_m 0.0005, noise_per_m2 0.004.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `imu`

Inertial unit: acceleration and turn rate on three axes, every control period.

**$25** · 3 g

Reads {accel, gyro, up, tilt_deg}: accel in m/s^2 in the part's own axes, gravity included (at rest it reads 9.81 along whichever of its axes points up), noise 0.03 m/s^2; gyro in rad/s about the part's own axes, noise 0.003 rad/s; up is the unit's own fused estimate of which way is up, in the part's axes, and tilt_deg the angle between the part's +Z and straight up, good to about 0.3 degrees. On a gripper, tilt_deg is how far the flask is tipped.

Sensor `imu`: accel_noise 0.03, gyro_noise 0.003, accel_range 156.0, gyro_range 34.9.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

### `force_torque`

Six-axis force and torque sensor between its two faces: 150 N and 5 N m range, 0.05 N and 0.002 N m noise.

**$780** · 92 g

Reads {force, torque}: what the load side applies to the sensor, in N and N m in the part's own axes, as the mean over the last control period (20 ms). force[2] is positive when the load pulls the two faces apart, negative when it presses them together.

Sensor `force_torque`: range_n 150.0, range_nm 5.0, noise_n 0.05, noise_nm 0.002.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | base | none | no |
| `out` | (0, 0, 0.02) | (0, 0, 1) | (1, 0, 0) | out | none | no |

### `level`

Laser displacement sensor along its +Z, 30 to 300 mm, 0.1 mm noise. It sees the surface of the liquid in a dish.

**$320** · 35 g

Reads the distance in metres to the first surface along its beam (300 mm when nothing is in range). Held above an open dish it reads the agar surface: each millilitre poured into a 90 mm dish brings the reading 0.17 mm closer, so the volume in the dish is (empty reading - reading) x the dish's inner area. The beam leaves the sensor 12 mm towards its +Y from the centre of its top face.

Sensor `level`: range (0.03, 0.3), noise_m 0.0001.

| port | position | outward normal | reference x | on | offset span | several children |
|---|---|---|---|---|---|---|
| `base` | (0, 0, 0) | (0, 0, -1) | (1, 0, 0) | body | none | no |

