"""The catalogue and the task briefs as text, generated from the code so they cannot drift from it."""

from __future__ import annotations

import json

import numpy as np

from robot_builder import kit, plate
from robot_builder.design import MAX_ACTUATORS, MAX_PARTS, MAX_PRINTED, MAX_SENSORS
from robot_builder.episode import BREAK_FORCE_N, CRUSH_FORCE_N
from robot_builder.evaluate import DEV_SEEDS, SIMULATION_LIMIT
from robot_builder.tasks import BENCH, TASKS, Task

_EXAMPLE_PARAMS = {"printed": {"shapes": [{"type": "box", "size": [0.04, 0.02, 0.005]}]}}
FAMILIES = ("structure", "actuator", "passive", "end effector", "locomotion", "sensor")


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
            {"name": port.name, "pos": [round(v, 4) for v in port.pos], "normal": [round(v, 3) for v in port.z], "x": [round(v, 3) for v in port.x], "offset_span": [round(v, 4) for v in port.span], "many": port.multi, "on": port.group, "doc": port.doc}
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
    if build.sensor is not None:
        entry["sensor"] = {"kind": build.sensor.kind, **{k: v for k, v in build.sensor.params.items()}}
    return entry


def kit_data() -> dict:
    return {
        "kit_version": kit.KIT_VERSION,
        "limits": {"parts": MAX_PARTS, "actuators": MAX_ACTUATORS, "sensors": MAX_SENSORS, "printed_parts": MAX_PRINTED},
        "parts": [part_entry(name) for name in kit.CATALOGUE],
    }


def _part_markdown(entry: dict) -> str:
    lines = [f"### `{entry['type']}`", "", entry["summary"]]
    price = f"${entry['price']:g}" if not entry["params"] else f"${entry['price']:g} at the default size"
    facts = [f"**{price}**", f"{entry['mass_kg'] * 1000:g} g" + (" at the default size" if entry["params"] else "")]
    if entry["root"]:
        facts.append("root part (" + ("bolted to the bench" if entry["root"] == "fixed" else "rests on the bench, free to move") + ")")
    lines += ["", " · ".join(facts)]
    if entry["notes"]:
        lines += ["", entry["notes"]]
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
        lines += ["", text]
    if entry.get("joints"):
        for j in entry["joints"]:
            limits = "unlimited" if j["limits"] is None else f"{_g(j['limits'][0])} to {_g(j['limits'][1])}"
            name = f" `{j['name']}`" if j["name"] else ""
            lines.append(f"Joint{name}: {j['kind']}, axis {_vec(j['axis'])} through {_vec(j['through'])}, {limits}; moves `{j['moves']}` relative to `{j['relative_to']}`.")
    if entry.get("sensor"):
        s = dict(entry["sensor"])
        kind = s.pop("kind")
        lines += ["", f"Sensor `{kind}`: " + ", ".join(f"{k} {v}" for k, v in s.items()) + "."]
    lines += ["", "| port | position | outward normal | reference x | on | offset span | several children |", "|---|---|---|---|---|---|---|"]
    for port in entry["ports"]:
        span = "none" if not any(port["offset_span"]) else f"±{_g(port['offset_span'][0])}, ±{_g(port['offset_span'][1])}"
        lines.append(f"| `{port['name']}` | {_vec(port['pos'])} | {_vec(port['normal'])} | {_vec(port['x'])} | {port['on']} | {span} | {'yes' if port['many'] else 'no'} |")
    return "\n".join(lines)


KIT_PREAMBLE = """# The parts kit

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
* A dish or lid squeezed or struck with more than CRUSH_N N cracks; a flask hit with more than BREAK_N N
  breaks. Both are scored.
* At most MAX_PARTS parts, MAX_ACTUATORS actuated parts, MAX_SENSORS sensors and MAX_PRINTED printed parts per design.
* The robot must start inside the workspace: 0.15 m beyond the bench edges, 1.2 m above it.
"""


# part types whose price depends on the size they are cut, or printed, to
SIZED = ("beam", "plate", "chassis", "printed", "linear_stage", "arm_link", "tube")


def verify_markdown() -> str:
    """The "Check the hardware before you simulate" section, with the thresholds verify.py uses."""
    from robot_builder import verify  # here, not at the top: only this section needs it

    t = verify.THRESHOLDS
    low, high = min(v[1] for v in verify.ASSUMED_BEARINGS.values()), max(v[1] for v in verify.ASSUMED_BEARINGS.values())
    return f"""## Check the hardware before you simulate

`rbb verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed S] [--json]` answers
"would this machine hold up as hardware?" by calculation. It needs no controller, runs no episode,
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


def kit_markdown() -> str:
    data = kit_data()
    limits = data["limits"]
    preamble = KIT_PREAMBLE
    for key, name in (("parts", "MAX_PARTS"), ("actuators", "MAX_ACTUATORS"), ("sensors", "MAX_SENSORS"), ("printed_parts", "MAX_PRINTED")):
        preamble = preamble.replace(name, str(limits[key]))
    preamble = preamble.replace("CRUSH_N", f"{CRUSH_FORCE_N:g}").replace("BREAK_N", f"{BREAK_FORCE_N:g}")  # the main track's two limits
    out = [preamble, verify_markdown()]
    out.append("## Price list\n\n| part | family | price | what it is |\n|---|---|---|---|")
    for entry in data["parts"]:
        price = f"${entry['price']:g}" + ("+" if entry["type"] in SIZED else "")
        out.append(f"| `{entry['type']}` | {entry['family']} | {price} | {entry['summary']} |")
    out.append("\nA `+` means the price grows with size: a 20 mm beam is $3 + $20 per metre (30 mm: $4 + $32, 40 mm: $5 + $48), a plate $4 and a chassis deck $8, each + $300 per square metre, a linear stage $80 + $260 per metre of travel, a printed part $2 + $0.12 (PLA) or $0.20 (TPU) per cubic centimetre.\n")
    for family in FAMILIES:
        entries = [e for e in data["parts"] if e["family"] == family]
        if not entries:
            continue
        out.append(f"## {family.capitalize()}\n")
        out += [_part_markdown(e) + "\n" for e in entries]
    return "\n".join(out)


INTERFACE = """## The controller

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
(0 to BENCH_X m), +Y to the left (-BENCH_Y to BENCH_Y m), +Z up. Positions the brief calls *nominal* are
shifted per seed by up to the stated jitter; the controller is told the nominal ones.
"""


def interface_markdown(bench=BENCH) -> str:
    """The controller interface and the bench frame, for a bench of this size."""
    return INTERFACE.replace("BENCH_X", f"{bench[0]:.2f}").replace("BENCH_Y", f"{bench[1] / 2:.2f}")


def _seeds_text(task: Task) -> str:
    seeds = task.held_out
    if getattr(task, "main_track", False):
        return f"A submission is scored on the main track's {len(seeds)} held-out seeds ({seeds[0]} to {seeds[-1]})."
    return f"A submission is scored on {len(seeds)} other seeds."


def plate_rules_markdown(heading: str = "##") -> str:
    """What the plate task adds to a brief: the main track's rules, in its words, and how they read for a kit-built robot."""
    layout, spec = plate.LAYOUT, plate.SPEC
    lines = [
        f"{heading} The rules",
        "",
        "These are the rules of the main track. The table is generated from `wetlab_bench/rules.py` (`RULES` and `RuleSpec`), the same "
        "objects the monitor judges with; `python -m wetlab_bench rules --markdown` prints the same table.",
        "",
        plate.rules_markdown(spec),
        "",
        "Rules judged *all through* are watched at every control step from the start until the plate has stood; a rule that breaks "
        "stays broken. Distances to the flame are horizontal. The dish counts as open whenever its lid is off its seat.",
        "",
        f"{heading} The time score",
        "",
        plate.time_score_markdown(),
        "",
        f"{heading} How the rules read for a kit-built robot",
        "",
        plate.KIT_READING[0],
        "",
        *[f"* {line}" for line in plate.KIT_READING[1:]],
        "",
        f"{heading} The same task as the main track",
        "",
        f"* **Bench**: {layout.bench_size[0]:g} x {layout.bench_size[1]:g} m, larger than the bench of the practice tasks. Dish at ({layout.dish_xy[0]:g}, {layout.dish_xy[1]:g}), "
        f"flame at ({layout.flame_xy[0]:g}, {layout.flame_xy[1]:g}), flask at ({layout.flask_xy[0]:g}, {layout.flask_xy[1]:g}): the main track's layout "
        f"(`CellLayout`). The dish and the flask start within {layout.jitter_m * 1000:g} mm of those places; the flame does not move.",
        f"* **Seeds**: seed N is the same bench on both tracks: same dish and flask positions, same amount of agar ({plate.AGAR_ML:g} mL within "
        f"{plate.AGAR_TOLERANCE * 100:g} %), same starting temperature. Practice seeds {plate.DEV_SEEDS[0]} to {plate.DEV_SEEDS[-1]}, held-out seeds "
        f"{plate.HELD_OUT_SEEDS[0]} to {plate.HELD_OUT_SEEDS[-1]}, as on the main track.",
        f"* **Time**: {plate.TIME_LIMIT_S:g} s for the controller, then the plate stands for {plate.STAND_S:g} s with every drive holding its last command, and is judged.",
        "* **Verdict**: accepted or rejected, then the time score. `run` prints every rule with pass or fail, when it broke and why, the measured numbers "
        "and the time score, and writes them to `result.json` in the main track's layout; `submit` writes the same for the held-out seeds.",
        "* **What differs**: the robot is yours, it costs money, and your controller reads only its own encoders and the sensors you bought. "
        "A policy on the main track is handed object poses and millilitres at every step; yours is not.",
    ]
    return "\n".join(lines)


def task_data(task: Task, seed: int = 0) -> dict:
    scene = task.scene_for(seed, np.random.default_rng([task.tier, seed, 20261205]))
    return {
        "id": task.id,
        "version": task.version,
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
            + _seeds_text(task),
            "",
            *([plate_rules_markdown(), ""] if getattr(task, "main_track", False) else []),
            "What the controller receives as `info[\"task\"]` (seed 0; `targets`, when present, change with the seed"
            + ("; `agar_ml_at_start` and `agar_c_at_start`, this seed's two start quantities, are added when the episode starts" if getattr(task, "main_track", False) else "")
            + "):",
            "",
            "```json",
            info,
            "```",
            "",
            interface_markdown(task.bench),
        ]
    )


def tasks_markdown() -> str:
    lines = ["# The task ladder", "", "| task | what | budget | time limit |", "|---|---|---|---|"]
    for task in TASKS.values():
        lines.append(f"| `{task.id}` | {task.title} | ${task.budget:g} | {task.time_limit_s:g} s |")
    lines.append("")
    for task in TASKS.values():
        lines += [f"## {task.id}: {task.title}", "", task.goal, "", f"**Scoring.** {task.scoring}", ""]
        if getattr(task, "main_track", False):
            lines += [plate_rules_markdown("###"), ""]
    lines.append(interface_markdown())
    lines.append(f"The bench of `t6_plate` is the main track's: {plate.LAYOUT.bench_size[0]:g} m deep and {plate.LAYOUT.bench_size[1]:g} m wide.")
    return "\n".join(lines)
