"""The catalogue and the task briefs as text, generated from the code so they cannot drift from it."""

from __future__ import annotations

import json

import numpy as np

from robot_builder import kit
from robot_builder.design import MAX_ACTUATORS, MAX_PARTS, MAX_PRINTED, MAX_SENSORS, load_design
from robot_builder.episode import BREAK_FORCE_N, CONTROL_DT, CRUSH_FORCE_N, WORKSPACE_HEIGHT_M, WORKSPACE_MARGIN_M
from robot_builder.evaluate import DEV_SEEDS, HELD_OUT_COUNT, SIMULATION_LIMIT
from robot_builder.tasks import BENCH, TASKS, Task

_EXAMPLE_PARAMS = {"printed": {"shapes": [{"type": "box", "size": [0.04, 0.02, 0.005]}]}}
FAMILIES = ("structure", "actuator", "passive", "end effector", "locomotion", "sensor")

_BASE = {"id": "base", "type": "base_plate", "mount": {"xy": [0.2, 0.0], "yaw": 0}}
_EXAMPLE_IDS = {
    "beam": "mast", "plate": "shelf", "printed": "hook", "turntable": "table", "arm_link": "upper", "tube": "column", "linear_stage": "slide", "hinge": "pivot",
    "vacuum_cup": "cup", "camera": "cam", "load_cell": "cell", "scale": "balance", "distance": "range", "bumper": "touch", "lidar": "scan", "depth_camera": "eye",
    "imu": "unit", "force_torque": "wrist", "level": "probe", "gripper_s": "hand", "gripper_w": "hand",
}  # fmt: skip


def example_design(name: str) -> dict:
    """The smallest complete design that uses part ``name``: what the catalogue prints as its example.
    Every one of them assembles and starts clean (the tests run them through ``check``)."""
    part_type = kit.CATALOGUE[name]
    params = dict(_EXAMPLE_PARAMS.get(name, {}))
    for key, param in part_type.params.items():  # spell the parameters out, at their defaults
        if param.kind in ("float", "choice"):
            params.setdefault(key, param.default)
        elif param.kind == "floats":
            params.setdefault(key, list(param.default))
    part_id = _EXAMPLE_IDS.get(name, name.split("_")[0] if name.split("_")[0] not in ("base", "finger") else "part")
    build = kit.build_part(name, _EXAMPLE_PARAMS.get(name, {}))
    if build.root:
        mount = {"xy": [0.3, 0.0], "yaw": 0}
        return {"name": f"{name} example", "parts": [{"id": "deck" if name == "chassis" else part_id if name != "base_plate" else "base", "type": name, **params, "mount": mount}]}
    if name in ("wheel_drive", "caster"):
        parts = [
            {"id": "deck", "type": "chassis", "mount": {"xy": [0.3, 0.0], "yaw": 0}},
            {"id": "left", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, -0.045]}},
            {"id": "right", "type": "wheel_drive", "attach": {"to": "deck.under", "offset": [0.0, 0.045]}},
            {"id": "front", "type": "caster", "attach": {"to": "deck.under", "offset": [0.06, 0.0]}},
            {"id": "rear", "type": "caster", "attach": {"to": "deck.under", "offset": [-0.06, 0.0]}},
        ]
        return {"name": f"{name} example", "parts": parts}
    if name.startswith("finger_"):
        parts = [
            _BASE,
            {"id": "hand", "type": "gripper_s", "attach": {"to": "base.top"}},
            {"id": "left", "type": name, **params, "attach": {"to": "hand.jaw_l"}},
            {"id": "right", "type": name, **params, "attach": {"to": "hand.jaw_r"}},
        ]
        return {"name": f"{name} example", "parts": parts}
    if name == "arm_link":
        parts = [_BASE, {"id": "shoulder", "type": "joint_m", "attach": {"to": "base.top"}}, {"id": part_id, "type": name, **params, "attach": {"to": "shoulder.horn", "with": "a-"}}]
        return {"name": f"{name} example", "parts": parts}
    return {"name": f"{name} example", "parts": [_BASE, {"id": part_id, "type": name, **params, "attach": {"to": "base.top"}}]}


def design_json(design: dict) -> str:
    """A design as it is printed in the docs: one part per line."""
    lines = [json.dumps(part) for part in design["parts"]]
    return '{"name": ' + json.dumps(design["name"]) + ', "parts": [\n  ' + ",\n  ".join(lines) + "\n]}"


def _g(value: float) -> str:
    return f"{value:.4g}"


def _vec(values) -> str:
    return "(" + ", ".join(_g(float(v)) for v in values) + ")"


def part_entry(name: str) -> dict:
    """One catalogue entry as data."""
    part_type = kit.CATALOGUE[name]
    build = kit.build_part(name, _EXAMPLE_PARAMS.get(name, {}))
    entry = {
        "type": name,
        "family": part_type.family,
        "summary": part_type.summary,
        "notes": part_type.notes,
        "root": build.root or None,
        "params": {},
        "ports": [],
        "mass_kg": round(build.mass, 4),
        "price": round(build.cost, 2),
    }
    for key, param in part_type.params.items():
        if param.kind == "float":
            entry["params"][key] = {"kind": "number", "min": param.low, "max": param.high, "default": param.default, "doc": param.doc}
        elif param.kind == "floats":
            entry["params"][key] = {"kind": f"list of {param.count} numbers", "min": param.low, "max": param.high, "default": list(param.default), "doc": param.doc}
        elif param.kind == "choice":
            entry["params"][key] = {"kind": "choice", "choices": list(param.choices), "default": param.default, "doc": param.doc}
        else:
            entry["params"][key] = {"kind": param.kind, "doc": param.doc}
    for port in build.ports:
        entry["ports"].append(
            {"name": port.name, "pos": [round(v, 4) for v in port.pos], "normal": [round(v, 3) for v in port.z], "x": [round(v, 3) for v in port.x], "offset_span": [round(v, 4) for v in port.span], "many": port.multi, "on": port.group, "doc": port.doc, "fits": port.fits or None}
        )
    joints = [j for j in build.joints if j.kind != "fixed"]
    if joints:
        entry["joints"] = [
            {"name": j.name, "kind": j.kind, "axis": list(j.axis), "through": [round(v, 4) for v in j.anchor], "limits": None if j.limits is None else [round(v, 4) for v in j.limits], "moves": j.child, "relative_to": j.parent}
            for j in joints
        ]
    if build.actuator is not None:
        a = build.actuator
        entry["actuator"] = {"kind": a.kind, "max_force": a.force, "max_speed": a.speed, "max_accel": a.accel, "resolution": a.resolution, "command_range": [round(v, 5) for v in a.command]}
        if a.stiffness_error > 0:
            entry["actuator"]["full_force_at_error"] = a.stiffness_error
            entry["actuator"]["stiffness"] = round(a.force / a.stiffness_error, 3)
        entry["controller"] = kit.actuator_interface(a, build.joints)
    if build.sensor is not None:
        entry["sensor"] = {"kind": build.sensor.kind, **{k: v for k, v in build.sensor.params.items()}}
        entry["controller"] = kit.sensor_reading(build.sensor.kind, build.sensor.params)
    formulas = kit.formulas(name)
    if formulas is not None:
        entry["price_formula"], entry["mass_formula"] = formulas["price"], formulas["mass"]
        if "tables" in formulas:
            entry["formula_tables"] = {key: {str(k): v for k, v in table.items()} for key, table in formulas["tables"].items()}
        if "note" in formulas:
            entry["formula_note"] = formulas["note"]
    else:
        entry["price_formula"], entry["mass_formula"] = f"{build.cost:g}", f"{build.mass:g}"
    entry["example"] = example_design(name)
    return entry


def kit_data() -> dict:
    return {
        "kit_version": kit.KIT_VERSION,
        "limits": {"parts": MAX_PARTS, "actuators": MAX_ACTUATORS, "sensors": MAX_SENSORS, "printed_parts": MAX_PRINTED},
        "control_period_s": CONTROL_DT,
        "workspace": {"bench_x": [0.0, BENCH[0]], "bench_y": [-BENCH[1] / 2, BENCH[1] / 2], "margin_m": WORKSPACE_MARGIN_M, "height_m": WORKSPACE_HEIGHT_M},
        "labware_limits": {"crush_n": CRUSH_FORCE_N, "break_n": BREAK_FORCE_N},
        "arm_example": ARM_EXAMPLE,
        "parts": [part_entry(name) for name in kit.CATALOGUE],
    }


def _part_markdown(entry: dict) -> str:
    lines = [f"### `{entry['type']}`", "", entry["summary"]]
    sized = kit.formulas(entry["type"]) is not None  # price or mass depends on how the part is cut
    price = f"${entry['price']:g}" if entry["type"] not in SIZED else f"${entry['price']:g} at the default size"
    facts = [f"**{price}**", f"{entry['mass_kg'] * 1000:g} g" + (" at the default size" if sized else "")]
    if entry["root"]:
        facts.append("root part (" + ("bolted to the bench" if entry["root"] == "fixed" else "rests on the bench, free to move") + ")")
    lines += ["", " · ".join(facts)]
    if entry["notes"]:
        lines += ["", entry["notes"]]
    if sized:
        tables = "".join(f"; {key} = {{" + ", ".join(f"{k}: {v:g}" for k, v in table.items()) + "}" for key, table in entry.get("formula_tables", {}).items())
        lines += ["", f"Price [$] = `{entry['price_formula']}`. Mass [kg] = `{entry['mass_formula']}`" + (f", with {tables[2:]}" if tables else "") + "." + (f" ({entry['formula_note']}.)" if entry.get("formula_note") else "")]
    if entry["params"]:
        lines += ["", "| parameter | values | default | |", "|---|---|---|---|"]
        for key, p in entry["params"].items():
            if "choices" in p:
                values = " \\| ".join(f"`{c}`" for c in p["choices"])
            elif "min" in p:
                values = f"{p['kind']}, {_g(p['min'])} to {_g(p['max'])}"
            else:
                values = "see below"
            default = "" if p.get("default") in (None, ()) else f"`{json.dumps(p['default'])}`"
            lines.append(f"| `{key}` | {values} | {default} | {p['doc'].replace('|', chr(92) + '|')} |")  # a bare | would end the table cell
    if entry.get("actuator"):
        a = entry["actuator"]
        linear = a["kind"] == "gripper" or any(j["kind"] == "prismatic" for j in entry.get("joints", []))
        length, force, speed = ("m", "N", "m/s") if linear else ("rad", "N m", "rad/s")
        low, high = _g(a["command_range"][0]), _g(a["command_range"][1])
        if a["kind"] == "suction":
            text = "Command: 0 (off) or 1 (on)."
        elif a["kind"] == "velocity":
            text = f"Command: speed, {low} to {high} rad/s. Stall torque {_g(a['max_force'])} N m; the speed changes by at most {_g(a['max_accel'])} rad/s^2."
        else:
            what = "gap between the jaw ports" if a["kind"] == "gripper" else "position"
            text = f"Command: {what}, {low} to {high} {length}, in steps of {_g(a['resolution'])} {length}. Up to {_g(a['max_force'])} {force}" + (" per jaw" if a["kind"] == "gripper" else "") + f", {_g(a['max_speed'])} {speed} and {_g(a['max_accel'])} {speed}^2."
            text += f" Full {'force' if linear else 'torque'} at {_g(a['full_force_at_error'] * (1000 if linear else 57.29577951308232))} {'mm' if linear else 'deg'} of error ({_g(a['stiffness'])} {force}/{length})."
        c = entry["controller"]
        lines += ["", text, f"Controller: send `{{\"<id>\": value}}`: {c['command']}. `obs[\"joints\"][\"<id>\"]` is {c['reads']} [{c['read_unit']}]. `\"init\"`: {c['init']}."]
    if entry.get("joints"):
        for j in entry["joints"]:
            limits = "unlimited" if j["limits"] is None else f"{_g(j['limits'][0])} to {_g(j['limits'][1])}"
            name = f" `{j['name']}`" if j["name"] else ""
            lines.append(f"Joint{name}: {j['kind']}, axis {_vec(j['axis'])} through {_vec(j['through'])}, {limits}; moves `{j['moves']}` relative to `{j['relative_to']}`.")
    if entry.get("sensor"):
        c = entry["controller"]
        if c["type"] == "number":
            what = f"`obs[\"sensors\"][\"<id>\"]` is a number [{c['unit']}]: {c['fields']['']}."
        else:
            what = "`obs[\"sensors\"][\"<id>\"]` is a dict: " + "; ".join(f"`{key}`: {meaning}" for key, meaning in c["fields"].items()) + "."
        limits = f" Limits: {c['limits']}." if c["limits"] else ""
        lines += ["", f"Controller: {what} Refreshed {c['refresh']}. Noise (one standard deviation): {c['noise']}.{limits}"]
    lines += ["", "| port | position | outward normal | reference x | on | offset span | several children |", "|---|---|---|---|---|---|---|"]
    for port in entry["ports"]:
        span = "none" if not any(port["offset_span"]) else f"±{_g(port['offset_span'][0])}, ±{_g(port['offset_span'][1])}"
        lines.append(f"| `{port['name']}` | {_vec(port['pos'])} | {_vec(port['normal'])} | {_vec(port['x'])} | {port['on']} | {span} | {'yes' if port['many'] else 'no'} |")
    fitted = [port for port in entry["ports"] if port.get("fits")]
    if fitted:
        lines += ["", "Round faces: " + ", ".join(f"`{port['name']}` {port['fits']} mm" for port in fitted) + ". A joint module bolts to a face of its own diameter or a larger one; any other part bolts to any face."]
    lines += ["", "Smallest design that uses it:", "", "```json", design_json(entry["example"]), "```"]
    return "\n".join(lines)


KIT_PREAMBLE = """# The parts kit

Kit version KIT_VERSION. Everything a design may use. A design is a tree of these parts, each attached by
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
DESIGN_EXAMPLE
```

The stage is mounted by its `end_a` port, so the rail stands on end; the beam grows out of the
carriage; the cup hangs from the beam's `-x` face, 73 mm from the middle of that face.

| key | meaning |
|---|---|
| `id` | your name for the part: lower-case letters, digits and underscores, starting with a letter, at most 24 long. Commands and readings use it |
| `type` and its parameters | a part of this kit and the parameters its section lists, written next to `type` (here `travel` and `length`). A parameter left out takes its default |
| `mount` | `{"xy": [x, y], "yaw": degrees}`: stands a **root** part on the bench at that point of the bench frame, turned by `yaw` about the vertical. Roots are ROOT_PARTS. A design needs at least one and may have several |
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
  generate yourself in CONTROL_MS ms steps are followed smoothly.
* A command outside a part's range is held at the nearest limit, and the first time that happens
  to a part the result lists a `command_clipped` event naming it.
* The controller reads its own actuators and the sensors in the design. Nothing else: no object
  poses, no liquid volumes, unless a sensor measures them. A sensor that is not in the design
  costs nothing and reads nothing: `obs["sensors"]` holds the ids of the design's sensors only.
* Mass is real. A long arm on a small servo sags or stalls.
* Parts of the robot collide with each other, the bench and the labware. Two parts joined at a
  port, and the two sides of a joint, do not collide with each other.
* A dish or lid squeezed or struck with more than CRUSH_N N cracks; a flask hit with more than BREAK_N N
  breaks. Both are scored.
* At most MAX_PARTS parts, MAX_ACTUATORS actuated parts, MAX_SENSORS sensors and MAX_PRINTED printed parts per design.
* The robot must start inside the workspace: WORKSPACE_MARGIN m beyond the bench edges, WORKSPACE_HEIGHT m above it.
  Every root is mounted on the bench top itself (x 0 to BENCH_X, y -BENCH_Y to BENCH_Y).
* The same design, controller, task and seed give the same result every time.
"""

# The shipped lid lifter, reference/t3_lid/design.json (a test keeps the two the same).
DESIGN_EXAMPLE = {
    "name": "reference lid lifter",
    "parts": [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.30, -0.185], "yaw": 0}},
        {"id": "lift", "type": "linear_stage", "travel": 0.10, "attach": {"to": "base.top", "with": "end_a", "roll": 90}, "init": 0.05},
        {"id": "boom", "type": "beam", "length": 0.17, "attach": {"to": "lift.carriage"}},
        {"id": "cup", "type": "vacuum_cup", "attach": {"to": "boom.-x", "offset": [0.0730, 0.0]}},
    ],
}

# The cobot pattern, one part per line: column, pan joint, shoulder joint on its side, link, elbow joint.
ARM_EXAMPLE = {
    "name": "three-axis arm of joint modules",
    "parts": [
        {"id": "base", "type": "base_plate", "mount": {"xy": [0.10, 0.0], "yaw": 0}},
        {"id": "column", "type": "tube", "size": 64, "length": 0.10, "attach": {"to": "base.top"}},
        {"id": "pan", "type": "joint_m", "attach": {"to": "column.end"}},
        {"id": "shoulder", "type": "joint_m", "attach": {"to": "pan.horn", "with": "side"}},
        {"id": "upper", "type": "arm_link", "size": 64, "far": 50, "length": 0.25, "attach": {"to": "shoulder.horn", "with": "a-"}},
        {"id": "elbow", "type": "joint_s", "attach": {"to": "upper.b-"}},
    ],
}
# ... and how it goes on to a hand: forearm, wrist joint, gripper, two fingers.
ARM_EXTENSION = [
    {"id": "fore", "type": "arm_link", "size": 50, "length": 0.20, "attach": {"to": "elbow.horn", "with": "a-"}},
    {"id": "wrist", "type": "joint_s", "attach": {"to": "fore.b-"}},
    {"id": "hand", "type": "gripper_s", "attach": {"to": "wrist.horn"}},
    {"id": "left", "type": "finger_flat", "attach": {"to": "hand.jaw_l"}},
    {"id": "right", "type": "finger_flat", "attach": {"to": "hand.jaw_r"}},
]


def _fits_budgets(cost: float) -> str:
    fits = [task.id for task in TASKS.values() if cost <= task.budget]
    if not fits:
        return "more than the budget of any task"
    if len(fits) == len(TASKS):
        return "within the budget of every task"
    return "within the budget of " + ", ".join(f"`{t}`" for t in fits) + "; over that of " + ", ".join(f"`{task.id}` (${task.budget:g})" for task in TASKS.values() if cost > task.budget)


def ladder_markdown() -> str:
    """The two rotary families side by side, from the catalogue's own numbers."""
    lines = [
        "## Rotary drives side by side",
        "",
        "Two families turn a joint. A **servo** is light and cheap; a **joint module** is the joint of an industrial arm:",
        "heavier and dearer for its torque, but it holds position more stiffly, steps finer and turns a full circle each way.",
        "The letters s, m, l, xl order each family by size. They do not name the same torque in both.",
        "",
        "| part | torque N m | speed rad/s | accel rad/s^2 | travel deg | step deg | full torque at error deg | stiffness N m/rad | mass g | price | ports |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = [*kit.SERVOS, *kit.JOINTS, "turntable"]
    for name in names:
        build = kit.build_part(name, {})
        a = build.actuator
        travel = "unlimited" if build.joints[0].limits is None else f"+/-{np.degrees(a.command[1]):g}"
        lines.append(
            f"| `{name}` | {a.force:g} | {a.speed:g} | {a.accel:g} | {travel} | {np.degrees(a.resolution):.3g} | {np.degrees(a.stiffness_error):g} | {a.force / a.stiffness_error:.0f} | {build.mass * 1000:g} | ${build.cost:g} | "
            + ", ".join(f"`{port.name}`" for port in build.ports)
            + " |"
        )
    pairs = []
    for joint in kit.JOINTS:
        torque = kit.build_part(joint, {}).actuator.force
        nearest = min(kit.SERVOS, key=lambda servo: abs(np.log(kit.build_part(servo, {}).actuator.force / torque)))
        pairs.append(f"`{joint}` ({torque:g} N m) is nearest in torque to `{nearest}` ({kit.build_part(nearest, {}).actuator.force:g} N m)")
    lines += ["", "By torque: " + "; ".join(pairs) + ".", ""]
    lines.append(
        "Both families share the port names `base`, `side` and `horn`, with the same meaning: mounted by `base` the axis stands on the parent face, mounted by `side` it lies along the parent port's X, and `horn` is the turning output face. "
        "Only servos and the hinge have `arm`. The stage of a `turntable` is called `top` because it takes several parts and an offset."
    )
    return "\n".join(lines) + "\n"


def arm_markdown() -> str:
    """The "Building an arm" section. The example is assembled here, so its cost and axes are the kit's own."""
    design, issues = load_design(ARM_EXAMPLE)
    assert design is not None and not issues, issues
    full, issues = load_design({"name": "arm with a hand", "parts": ARM_EXAMPLE["parts"] + ARM_EXTENSION})
    assert full is not None and not issues, issues
    pose = {part.id: part for part in design.parts.values()}
    axis = lambda name: _vec(np.round(pose[name].pose[0] @ np.asarray(pose[name].build.joints[0].axis, dtype=float), 3) + 0.0)  # noqa: E731
    top = full.parts["hand"].pose[1][2]
    sizes = ", ".join(f"`{name}` {row[0] * 1000:g} mm" for name, row in kit.JOINTS.items())
    return f"""## Building an arm

An arm of joint modules is a chain: column, joint, joint, link, joint, link, joint, hand. Six lines
give three driven axes (it passes `python -m robot_builder check` and `python -m robot_builder
verify` as it stands; in the rest of this guide `check`, `verify` and `run` are short for
`python -m robot_builder check` and so on):

```json
{design_json(ARM_EXAMPLE)}
```

What each line does:

* `column` is a `tube` standing on the base plate: it lifts the shoulder off the bench.
* `pan` is mounted by its `base` on the column: its axis stands on that face, {axis('pan')} in the
  bench frame, so it swings the whole arm about the vertical.
* `shoulder` is mounted by its `side` on the turning face of `pan`: its axis lies along that face,
  {axis('shoulder')}. A joint mounted by `base` continues the line of its parent; a joint mounted by
  `side` turns across it.
* `upper` is an `arm_link` bolted by its near seat face `a-` to the shoulder's `horn`: it swings
  about the shoulder's axis. At roll 0 and joint angle 0 it points along the horn's X, here
  straight up.
* `elbow` is mounted by its `base` on the far seat face `b-` of the link: its axis is parallel to
  the shoulder's but points the other way, {axis('elbow')}.

To go on: the next link by `a-` on `elbow.horn`, the next joint by `base` on that link's `b-`, and
a hand on the last `horn`:

```json
{chr(10).join(json.dumps(part) + ',' for part in ARM_EXTENSION).rstrip(',')}
```

At the zero configuration every link of this pattern lies in one line: the six-line arm stands
straight up, and with the five lines more its hand is {top:.2f} m above the bench. Fold it at the start
with `"init"` on the joints (radians).

**Signs.** With `a-` and `b-` each bending axis points opposite to the one before, so equal
positive commands bend the arm in a zigzag; opposite signs curl it. Put the next joint on `b+`
instead and its axis points the same way as the one before, with the next link stepping to the
other side. `check` prints every axis; trust that table over a picture in your head.

**Sizes.** {sizes}. An `arm_link` has a near seat of diameter `size` (faces `a+`, `a-`) and a far
seat of diameter `far` (faces `b+`, `b-`; `far` 0 means the same as `size`), so a link can step
down from a large shoulder joint to a small elbow joint. A `tube` has one `size` for both
flanges. Give each seat or flange the diameter of the joint module bolted to it. A joint module
wider than its seat or flange still assembles and simulates, and `check` prints a
`warning (assembly)` that says which parameter to change; a joint module on a wider face draws
no warning. Any other part (a servo, a gripper, a beam, a sensor, a linear stage) bolts to any
of these faces, and joint modules bolt to plates, beams and carriages, so the families mix
freely: a servo wrist on a link's `end`, or an arm standing on a linear stage's `carriage`.

**Cost.** The six-line arm costs ${design.cost:.2f} and weighs {design.mass:.2f} kg: {_fits_budgets(design.cost)}. With the forearm,
wrist and hand it costs ${full.cost:.2f}: {_fits_budgets(full.cost)}. The cheapest joint module is ${min(row[6] for row in kit.JOINTS.values()):g};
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
"""


# part types whose price depends on the size they are cut, or printed, to
SIZED = ("beam", "plate", "chassis", "printed", "linear_stage", "arm_link", "tube")


def verify_markdown() -> str:
    """The "Check the hardware before you simulate" section, with the thresholds verify.py uses."""
    from robot_builder import verify  # here, not at the top: only this section needs it

    t = verify.THRESHOLDS
    low, high = min(v[1] for v in verify.ASSUMED_BEARINGS.values()), max(v[1] for v in verify.ASSUMED_BEARINGS.values())
    return f"""## Check the hardware before you simulate

`python -m robot_builder verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed S] [--json]`
answers "would this machine hold up as hardware?" by calculation. It needs no controller, runs no episode,
takes a fraction of a second and is free: it never counts against the simulation allowance.
`--payload` is the mass carried and `--at` where it hangs (default: the design's gripper or vacuum
cup; without one, the part at the end of the chain). The report says which point it used.

| check | what it reports | WARN | FAIL |
|---|---|---|---|
| 1 joint holding loads | the force or torque each driven joint must hold against gravity and the payload, at the start pose and at `--poses` sampled poses (default 64), against that actuator's limit | above {t['joint_use'][0] * 100:g} % of the limit | above {t['joint_use'][1] * 100:g} % |
| 2 frame stiffness and strength | how far the load point moves under self-weight plus payload, with the joints giving and with the joints locked; the stiffness at the tool in N/mm; peak stress and safety factor of every beam; the reaction at every root | moves more than {t['droop_mm'][0]:g} mm, or a safety factor below {t['safety_factor'][0]:g} | more than {t['droop_mm'][1]:g} mm, or below {t['safety_factor'][1]:g} |
| 3 first natural frequency | the slowest sway of the machine in Hz, and what gives most in it | below {t['frequency_hz'][0]:g} Hz | below {t['frequency_hz'][1]:g} Hz |
| 4 tip-over | free root: how far the centre of mass (payload on board) stays inside the polygon of its wheels and feet, worst over the poses. Bolted root: the overturning moment, reported and not judged | less than {t['tip_margin_mm'][0]:g} mm inside | outside |
| 5 printed parts | a rough nominal stress in each printed part that carries something; for a printed jaw also its bend under the gripper's full force | safety factor below {t['safety_factor'][0]:g}, or a jaw bending more than {t['printed_bend_mm'][0]:g} mm | safety factor below {t['safety_factor'][1]:g} |
| 6 end effector hold | payload weight against what the vacuum cup's seal or the grip friction holds | above {t['hold_use'][0] * 100:g} % | above {t['hold_use'][1] * 100:g} % |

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
  control ({low:g} to {high:g} N m/rad against tilting, by actuator size). Plates, brackets and
  printed parts are rigid in the frame. Free hinges and wheels are locked, and a chassis is held
  to the bench, for the frame solve.
* **Rough**: the printed-part check slices the part and applies beam formulas to solid sections.
  No infill, layer direction or stress concentration. Use it to catch a jaw that is far too thin.
* **Not checked**: bolted connections and port faces, torsion and shear stress in beams, plates
  bending, anything dynamic (the loads of acceleration, braking and impact).
"""


def _preamble() -> str:
    roots = [name for name in kit.CATALOGUE if kit.build_part(name, _EXAMPLE_PARAMS.get(name, {})).root]
    described = {"fixed": "bolted down", "free": "free to move"}
    root_text = ", ".join(f"`{name}` ({described[kit.build_part(name, {}).root]})" for name in roots)
    values = {
        "KIT_VERSION": kit.KIT_VERSION,
        "DESIGN_EXAMPLE": design_json(DESIGN_EXAMPLE),
        "ROOT_PARTS": root_text,
        "CONTROL_MS": f"{CONTROL_DT * 1000:g}",
        "CRUSH_N": f"{CRUSH_FORCE_N:g}",
        "BREAK_N": f"{BREAK_FORCE_N:g}",
        "MAX_PARTS": str(MAX_PARTS),
        "MAX_ACTUATORS": str(MAX_ACTUATORS),
        "MAX_SENSORS": str(MAX_SENSORS),
        "MAX_PRINTED": str(MAX_PRINTED),
        "WORKSPACE_MARGIN": f"{WORKSPACE_MARGIN_M:g}",
        "WORKSPACE_HEIGHT": f"{WORKSPACE_HEIGHT_M:g}",
        "BENCH_X": f"{BENCH[0]:g}",
        "BENCH_Y": f"{BENCH[1] / 2:g}",
    }
    text = KIT_PREAMBLE
    for key, value in values.items():
        text = text.replace(key, value)
    return text


def _price_text(entry: dict) -> str:
    """The price column of the price list: a figure, or the formula of a part cut to size."""
    if entry["type"] not in SIZED:
        return f"${entry['price']:g}"
    return f"${entry['price']:g} at the default size: `{entry['price_formula']}`"


def changes_markdown() -> str:
    lines = ["## Kit versions", ""]
    lines += [f"* **{version}**: {text}" for version, text in kit.KIT_CHANGES.items()]
    return "\n".join(lines) + "\n"


def kit_markdown() -> str:
    data = kit_data()
    out = [_preamble(), arm_markdown(), verify_markdown()]
    out.append("## Price list\n\n| part | family | price | what it is |\n|---|---|---|---|")
    for entry in data["parts"]:
        out.append(f"| `{entry['type']}` | {entry['family']} | {_price_text(entry)} | {entry['summary']} |")
    out.append("\nA formula gives the price in dollars from the part's parameters (metres; `section`, `size` and `far` in millimetres); the lookup tables it names are printed in the part's own section. `python -m robot_builder check` prints the price and mass of every part as cut.\n")
    out.append(ladder_markdown())
    for family in FAMILIES:
        entries = [e for e in data["parts"] if e["family"] == family]
        if not entries:
            continue
        out.append(f"## {family.capitalize()}\n")
        out += [_part_markdown(e) + "\n" for e in entries]
    out.append(changes_markdown())
    return "\n".join(out)


def _interface() -> str:
    kinds = {}
    for name in kit.CATALOGUE:
        build = kit.build_part(name, _EXAMPLE_PARAMS.get(name, {}))
        if build.actuator is not None:
            kinds.setdefault(build.actuator.kind, []).append(name)
    rows = []
    labels = {"position": "angle [rad], or carriage position [m] for a `linear_stage`", "gripper": "gap between the jaw ports [m]", "velocity": "wheel speed [rad/s]", "suction": "1 = on, 0 = off"}
    reads = {"position": "the angle or position now, in the same unit", "gripper": "the gap now [m]", "velocity": "the wheel's speed now [rad/s]", "suction": "1 while sealed to something, else 0"}
    for kind, names in kinds.items():
        rows.append(f"| {', '.join(f'`{n}`' for n in names)} | {labels[kind]} | {reads[kind]} |")
    return f"""## The controller

One Python file. It may import `math`, `numpy` and a few standard-library modules, nothing else.

```python
def setup(info):      # optional, once
    ...
def step(obs):        # every {CONTROL_DT * 1000:g} ms of simulated time
    return {{"lift": 0.05, "cup": 1}}      # one number per actuated part, by part id
```

* `info["dt"]`: {CONTROL_DT:g}. `info["task"]`: this brief as data (targets, nominal object positions,
  labware dimensions). `info["robot"]`: where every part, port and joint of your design is at the
  zero configuration, in the bench frame: `info["robot"]["parts"]` is a list of
  `{{"id", "type", "origin", "x_axis", "z_axis", "ports": {{name: {{"pos", "normal", "x"}}}}}}`, with
  `"joints": [{{"name", "kind", "axis", "through", "limits"}}]` and
  `"command": {{"kind", "range", "max_force", "max_speed", "max_accel"}}` on an actuated part and
  `"sensor": {{"kind", "pos", "axis"}}` on a sensor.
* `obs["t"]`: seconds since the start. `obs["joints"][part_id]`: encoder reading of each actuated
  part (position, gap, wheel speed, or 1/0 for a vacuum cup's seal). `obs["sensors"][part_id]`:
  one reading per sensor in the design, and nothing for a sensor the design does not have.
  Asking for an id that is not there raises an error that lists the ids that are.
* Return `{{"done": True}}` along with the commands to end the episode early.
* Missing commands keep their last value. A command outside the part's range is held at the
  nearest limit and reported once as a `command_clipped` event; a command for an id that is not
  an actuated part is ignored and reported once as `unknown_command`; a command that is not a
  finite number ends the episode with `controller_error`.

| actuated part | command | `obs["joints"][id]` |
|---|---|---|
{chr(10).join(rows)}

Ranges, steps, speeds and what each sensor reads (type, unit, noise, refresh) are listed part by
part in `docs/kit.md` and as data in `docs/kit.json` (`python -m robot_builder kit <part>`,
`python -m robot_builder kit --json`).

## The bench frame

Origin on the bench top at the middle of the near edge. +X goes across the bench away from you
(0 to {BENCH[0]:.2f} m), +Y to the left ({-BENCH[1] / 2:.2f} to {BENCH[1] / 2:.2f} m), +Z up. Positions the brief calls *nominal* are
shifted per seed by up to the stated jitter; the controller is told the nominal ones.
"""


INTERFACE = _interface()


def task_data(task: Task, seed: int = 0) -> dict:
    scene = task.scene(np.random.default_rng([task.tier, seed, 20261205]))
    return {
        "id": task.id,
        "title": task.title,
        "goal": task.goal,
        "scoring": task.scoring,
        "budget": task.budget,
        "time_limit_s": task.time_limit_s,
        "position_jitter_m": task.jitter_m,
        "info_task": {"id": task.id, "time_limit_s": task.time_limit_s, **scene.nominal},
    }


def task_markdown(task: Task) -> str:
    data = task_data(task)
    info = json.dumps(data["info_task"], indent=1)
    return "\n".join(
        [
            f"# {task.id}: {task.title}",
            "",
            task.goal,
            "",
            f"**Scoring.** {task.scoring}",
            "",
            f"**Budget** ${task.budget:g} · **time limit** {task.time_limit_s:g} s · **position jitter** ±{task.jitter_m * 1000:g} mm per axis",
            "",
            f"You may simulate {SIMULATION_LIMIT} times on the practice seeds ({DEV_SEEDS[0]} to {DEV_SEEDS[-1]}) before submitting. "
            f"A submission is scored on {HELD_OUT_COUNT} other seeds.",
            "",
            "What the controller receives as `info[\"task\"]` (seed 0; `targets`, when present, change with the seed):",
            "",
            "```json",
            info,
            "```",
            "",
            INTERFACE,
        ]
    )


def tasks_markdown() -> str:
    lines = ["# The task ladder", "", "| task | what | budget | time limit |", "|---|---|---|---|"]
    for task in TASKS.values():
        lines.append(f"| `{task.id}` | {task.title} | ${task.budget:g} | {task.time_limit_s:g} s |")
    lines.append("")
    for task in TASKS.values():
        lines += [f"## {task.id}: {task.title}", "", task.goal, "", f"**Scoring.** {task.scoring}", ""]
    lines.append(INTERFACE)
    return "\n".join(lines)
