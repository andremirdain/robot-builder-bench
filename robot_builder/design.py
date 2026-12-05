"""A robot design: a JSON list of kit parts, each attached to a port of another or mounted on the bench.

    {
      "name": "lid lifter",
      "parts": [
        {"id": "base",  "type": "base_plate", "mount": {"xy": [0.10, -0.30], "yaw": 0}},
        {"id": "mast",  "type": "beam", "length": 0.30, "attach": {"to": "base.top"}},
        {"id": "lift",  "type": "linear_stage", "travel": 0.20,
         "attach": {"to": "mast.+x", "with": "base", "roll": 0, "offset": [0.0, 0.0]}, "init": 0.05}
      ]
    }

``load_design`` checks everything that can be checked without a simulator and reports every
problem it finds, not only the first: a model fixing its design should see the whole list.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_builder import transforms as tf
from robot_builder.kit import CATALOGUE, KitError, PartBuild, PortSpec, build_part

ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
RESERVED_KEYS = {"id", "type", "attach", "mount", "init", "note"}
MAX_PARTS = 64
MAX_ACTUATORS = 16
MAX_SENSORS = 8
MAX_PRINTED = 10


@dataclass(frozen=True)
class Issue:
    """One problem with a design. ``stage`` says how far the design got: schema, assembly, kit, geometry, physics."""

    stage: str
    part: str
    message: str
    severity: str = "error"

    def __str__(self) -> str:
        where = f"[{self.part}] " if self.part else ""
        return f"{self.severity} ({self.stage}): {where}{self.message}"


@dataclass
class Attach:
    parent: str
    port: str
    with_port: str = "base"
    roll_deg: float = 0.0
    offset: tuple = (0.0, 0.0)
    with_offset: tuple = (0.0, 0.0)


@dataclass
class Mount:
    xy: tuple
    yaw_deg: float = 0.0


@dataclass
class PartInstance:
    id: str
    type: str
    params: dict
    build: PartBuild
    attach: Attach | None = None
    mount: Mount | None = None
    init: float | None = None
    pose: tf.Transform | None = None  # part frame in the world at the zero configuration
    children: list = field(default_factory=list)

    def port_world(self, port: PortSpec, offset=(0.0, 0.0)) -> tf.Transform:
        return tf.compose(self.pose, port_frame(port, offset))


@dataclass
class Design:
    name: str
    parts: dict  # id -> PartInstance, in file order
    source: dict

    @property
    def roots(self) -> list:
        return [p for p in self.parts.values() if p.mount is not None]

    @property
    def cost(self) -> float:
        return sum(p.build.cost for p in self.parts.values())

    @property
    def mass(self) -> float:
        return sum(p.build.mass for p in self.parts.values())

    @property
    def actuators(self) -> list:
        return [p for p in self.parts.values() if p.build.actuator is not None]

    @property
    def sensors(self) -> list:
        return [p for p in self.parts.values() if p.build.sensor is not None]

    def root_of(self, part: PartInstance) -> PartInstance:
        while part.attach is not None:
            part = self.parts[part.attach.parent]
        return part


def port_frame(port: PortSpec, offset=(0.0, 0.0)) -> tf.Transform:
    rotation, position = tf.frame(port.pos, port.z, port.x)
    return rotation, position + rotation[:, 0] * offset[0] + rotation[:, 1] * offset[1]


def _meant(name: str, options) -> str:
    """' Did you mean "x"?' when ``name`` is close to one of ``options``, else nothing."""
    close = difflib.get_close_matches(str(name), [str(o) for o in options], n=1, cutoff=0.6)
    return f' Did you mean "{close[0]}"?' if close else ""


def _pair(value, what: str, issues: list, part: str, default=(0.0, 0.0)) -> tuple:
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (float(value), 0.0)
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return (float(value[0]), float(value[1]))
    issues.append(Issue("schema", part, f"{what} must be a number or a list of two numbers, got {value!r}"))
    return default


def _number(value, what: str, issues: list, part: str, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    issues.append(Issue("schema", part, f"{what} must be a number, got {value!r}"))
    return default


def load_design(source) -> tuple[Design | None, list[Issue]]:
    """Parse and assemble a design given as a dict, a JSON string or a path. Returns ``(design, issues)``;
    ``design`` is None when it could not be assembled at all."""
    issues: list[Issue] = []
    if isinstance(source, (str, Path)):
        text = Path(source).read_text() if isinstance(source, Path) or not str(source).lstrip().startswith("{") else str(source)
        try:
            source = json.loads(text)
        except json.JSONDecodeError as error:
            return None, [Issue("schema", "", f"not valid JSON: {error}")]
    if not isinstance(source, dict) or not isinstance(source.get("parts"), list):
        return None, [Issue("schema", "", 'a design is one JSON object {"name": "...", "parts": [{"id": ..., "type": ..., "mount" or "attach": ...}, ...]}; the "parts" list is missing')]
    unknown = set(source) - {"name", "parts", "note"}
    if unknown:
        issues.append(Issue("schema", "", f'unknown top-level field(s) {sorted(unknown)}; a design has "name", "parts" and an optional "note"'))
    raw_parts = source["parts"]
    if not raw_parts:
        return None, [Issue("schema", "", "the design has no parts")]

    parts: dict[str, PartInstance] = {}
    rejected: set[str] = set()  # ids of parts that have an error of their own: what hangs from them is not reported again
    for index, raw in enumerate(raw_parts):
        if isinstance(raw, dict) and isinstance(raw.get("id"), str) and raw["id"] not in parts:
            rejected.add(raw["id"])  # taken off again at the end of the loop body, when the part is accepted
        if not isinstance(raw, dict):
            issues.append(Issue("schema", f"#{index}", "each part is an object"))
            continue
        part_id = raw.get("id")
        if not isinstance(part_id, str) or not ID_PATTERN.match(part_id):
            issues.append(Issue("schema", f"#{index}", f'"id" must be lower-case letters, digits and underscores, starting with a letter, at most 24 long; got {part_id!r}'))
            continue
        if part_id in parts:
            issues.append(Issue("schema", part_id, "this id is used twice; every part needs its own id"))
            continue
        type_name = raw.get("type")
        if not isinstance(type_name, str):
            issues.append(Issue("schema", part_id, '"type" is missing; it names a part of the kit, such as "beam" (the list: python -m robot_builder kit)'))
            continue
        try:
            build = build_part(type_name, {k: v for k, v in raw.items() if k not in RESERVED_KEYS})
        except KitError as error:
            message = str(error)
            if type_name not in CATALOGUE:
                message = f'unknown part type "{type_name}".{_meant(type_name, CATALOGUE)} The kit has: {", ".join(CATALOGUE)}'
            elif "unknown parameter" in message:
                message += "".join(f'.{_meant(key, CATALOGUE[type_name].params)}' for key in raw if key not in RESERVED_KEYS and key not in CATALOGUE[type_name].params and _meant(key, CATALOGUE[type_name].params))
                message += f" (parameters and their ranges: python -m robot_builder kit {type_name})"
            issues.append(Issue("kit", part_id, message))
            continue
        instance = PartInstance(part_id, type_name, {k: v for k, v in raw.items() if k not in RESERVED_KEYS}, build)

        has_attach, has_mount = "attach" in raw, "mount" in raw
        if has_attach == has_mount:
            issues.append(Issue("schema", part_id, 'give exactly one of "attach" (onto another part) or "mount" (onto the bench)'))
            continue
        if has_mount:
            mount = raw["mount"]
            if not build.root:
                roots = ", ".join(name for name, t in CATALOGUE.items() if t.build is not None and _is_root(name))
                issues.append(Issue("assembly", part_id, f"{type_name} cannot stand on the bench by itself; root parts are: {roots}"))
                continue
            if not isinstance(mount, dict) or "xy" not in mount:
                issues.append(Issue("schema", part_id, '"mount" needs {"xy": [x, y], "yaw": degrees}'))
                continue
            unknown = set(mount) - {"xy", "yaw"}
            if unknown:
                issues.append(Issue("schema", part_id, f"unknown mount field(s) {sorted(unknown)}"))
            instance.mount = Mount(_pair(mount.get("xy"), "mount.xy", issues, part_id), _number(mount.get("yaw"), "mount.yaw", issues, part_id))
        else:
            attach = raw["attach"]
            if not isinstance(attach, dict) or not isinstance(attach.get("to"), str) or "." not in attach["to"]:
                got = attach.get("to") if isinstance(attach, dict) else attach
                issues.append(Issue("schema", part_id, f'"attach" needs {{"to": "<part id>.<port>"}}, for example {{"to": "base.top"}}; got {got!r}'))
                continue
            unknown = set(attach) - {"to", "with", "roll", "offset", "with_offset"}
            if unknown:
                issues.append(Issue("schema", part_id, f"unknown attach field(s) {sorted(unknown)}; allowed: to, with, roll, offset, with_offset"))
            parent, port = attach["to"].split(".", 1)
            with_port = attach.get("with", "base")
            if not isinstance(with_port, str):
                issues.append(Issue("schema", part_id, '"with" must be the name of one of this part\'s ports'))
                continue
            instance.attach = Attach(
                parent,
                port,
                with_port,
                _number(attach.get("roll"), "attach.roll", issues, part_id),
                _pair(attach.get("offset"), "attach.offset", issues, part_id),
                _pair(attach.get("with_offset"), "attach.with_offset", issues, part_id),
            )
        if "init" in raw:
            if build.actuator is None and not build.joints:
                issues.append(Issue("schema", part_id, f'"init" only applies to parts with a joint; {type_name} has none'))
            else:
                instance.init = _number(raw["init"], "init", issues, part_id)
        parts[part_id] = instance
        rejected.discard(part_id)

    if any(i.severity == "error" for i in issues):
        # Still try to report assembly problems of the parts that parsed, but do not return a design.
        _assemble(parts, issues, rejected)
        return None, issues

    design = Design(str(source.get("name", "unnamed")), parts, source)
    _assemble(parts, issues)
    _kit_limits(design, issues)
    if any(i.severity == "error" for i in issues):
        return None, issues
    return design, issues


def _is_root(type_name: str) -> bool:
    try:
        params = {"shapes": [{"type": "box", "size": [0.02, 0.02, 0.02]}]} if type_name == "printed" else {}
        return bool(build_part(type_name, params).root)
    except KitError:
        return False


def _face_name(part: PartInstance, port: PortSpec) -> str:
    if part.type.startswith("joint_"):
        return f"the {part.type} `{part.id}`"
    return f"the {'seat' if part.type == 'arm_link' else 'flange'} `{part.id}.{port.name}`"


def _size_fix(joint: PartInstance, other: PartInstance, other_port: PortSpec, wanted: int) -> str:
    """How to make a seat or flange as wide as the joint module bolted to it."""
    from robot_builder.kit import JOINTS  # here: only this message needs the table

    fitting = next((name for name, row in JOINTS.items() if round(row[0] * 1000) == other_port.fits), None)
    swap = f", or use {fitting} ({other_port.fits} mm) in place of `{joint.id}`" if fitting else ""
    if other.type == "arm_link":
        key = "size" if other_port.name.startswith("a") else "far"
        return f'set "{key}": {wanted} on `{other.id}`{swap}'
    if other.type == "tube":
        return f'set "size": {wanted} on `{other.id}`{swap}'
    return f"use a joint module of {other_port.fits} mm on one side or of {wanted} mm on the other"


def _assemble(parts: dict, issues: list, rejected: frozenset | set = frozenset()) -> None:
    """Resolve every part's world pose at the zero configuration, checking ports as it goes.
    ``rejected``: ids of parts already reported with an error of their own."""
    used: dict[tuple, str] = {}
    taken = {(p.attach.parent, p.attach.port) for p in parts.values() if p.attach is not None}
    orphans: dict[str, str] = {}  # part that could not be placed -> the part with the error it hangs from
    for part in parts.values():
        if part.attach is None:
            continue
        a = part.attach
        if a.parent in rejected:
            orphans[part.id] = a.parent
            continue
        if a.parent not in parts:
            issues.append(Issue("assembly", part.id, f'attaches to "{a.parent}", but no part of this design has that id; the ids are: {", ".join(parts)}.{_meant(a.parent, parts)}'))
            orphans[part.id] = part.id
            continue
        if a.parent == part.id:
            issues.append(Issue("assembly", part.id, "attaches to itself; \"to\" names a port of another part"))
            orphans[part.id] = part.id
            continue
        parent = parts[a.parent]
        parent_port = parent.build.port(a.port)
        if parent_port is None:
            names = [p.name for p in parent.build.ports]
            issues.append(Issue("assembly", part.id, f'{parent.type} "{a.parent}" has no port "{a.port}"; its ports are: {", ".join(names)}.{_meant(a.port, names)}'))
            orphans[part.id] = part.id
            continue
        child_port = part.build.port(a.with_port)
        if child_port is None:
            names = [p.name for p in part.build.ports]
            issues.append(Issue("assembly", part.id, f'"with": "{a.with_port}" is not a port of {part.type}; "with" names the port of this part that goes onto "{a.parent}.{a.port}", one of: {", ".join(names)}.{_meant(a.with_port, names)}'))
            orphans[part.id] = part.id
            continue
        for port, offset, owner, label in ((parent_port, a.offset, a.parent, "offset"), (child_port, a.with_offset, part.id, "with_offset")):
            for value, limit, axis in ((offset[0], port.span[0], "first"), (offset[1], port.span[1], "second")):
                if abs(value) > limit + 1e-9:
                    if limit <= 0.0:
                        fix = f'port "{owner}.{port.name}" takes no {label} along its {"X" if axis == "first" else "Y"}: leave that value at 0, or mount on a face with an offset span (a plate, a beam side, a chassis)'
                    else:
                        fix = f'port "{owner}.{port.name}" allows +/-{limit:g} m there: move within it, or cut "{owner}" larger'
                    issues.append(Issue("assembly", part.id, f"{label} {axis} value {value:g} m is out of reach; {fix}"))
        key = (a.parent, a.port)
        if not parent_port.multi:
            if key in used:
                own = parent.attach.with_port if parent.attach is not None else parent.build.ports[0].name
                free = [p.name for p in parent.build.ports if (p.multi or (a.parent, p.name) not in taken) and p.name != own]
                issues.append(
                    Issue("assembly", part.id, f'port "{a.parent}.{a.port}" already carries "{used[key]}" and takes only one part; ' + (f'free ports of "{a.parent}": {", ".join(free)}' if free else f'"{a.parent}" has no free port left') + "; to hang several parts from one face put a plate or a beam there first")
                )
            used[key] = part.id
        if parent_port.fits and child_port.fits and parent_port.fits != child_port.fits:
            # a joint module wider than the seat or flange it is bolted to overhangs it; the other way round is an adapter flange
            joint, other, other_port = (part, parent, parent_port) if part.type.startswith("joint_") else (parent, part, child_port)
            joint_port = child_port if joint is part else parent_port
            if joint.type.startswith("joint_") and joint_port.fits > other_port.fits:
                issues.append(
                    Issue("assembly", part.id, f"{joint.type} `{joint.id}` is {joint_port.fits} mm across but {_face_name(other, other_port)} it bolts to is {other_port.fits} mm: {_size_fix(joint, other, other_port, joint_port.fits)}", "warning")
                )
        parent.children.append(part.id)

    # A parent port that a part itself uses to attach is no longer free.
    for part in parts.values():
        if part.attach is None:
            continue
        own = part.build.port(part.attach.with_port)
        if own is not None and not own.multi and (part.id, own.name) in used:
            issues.append(Issue("assembly", used[(part.id, own.name)], f'port "{part.id}.{own.name}" is the face "{part.id}" is mounted by; nothing else fits there'))

    resolved: set[str] = set()
    for part in parts.values():
        if part.mount is not None:
            part.pose = (tf.rot_z(math.radians(part.mount.yaw_deg)), np.array([part.mount.xy[0], part.mount.xy[1], 0.0]))
            resolved.add(part.id)
    frontier = list(resolved)
    while frontier:
        parent = parts[frontier.pop()]
        for child_id in parent.children:
            child = parts[child_id]
            a = child.attach
            parent_port, child_port = parent.build.port(a.port), child.build.port(a.with_port)
            if parent_port is None or child_port is None or child_id in resolved:
                continue
            mate = tf.compose(parent.port_world(parent_port, a.offset), (tf.rot_z(math.radians(a.roll_deg)) @ tf.rot_x(math.pi), np.zeros(3)))
            child.pose = tf.compose(mate, tf.inverse(port_frame(child_port, a.with_offset)))
            resolved.add(child_id)
            frontier.append(child_id)
    # What hangs from a part with an error is not an error of its own: say once what was left out.
    changed = True
    while changed:
        changed = False
        for part in parts.values():
            if part.id not in resolved and part.id not in orphans and part.attach is not None and part.attach.parent in orphans:
                orphans[part.id] = orphans[part.attach.parent]
                changed = True
    for part in parts.values():
        if part.id not in resolved and part.id not in orphans and part.attach is not None:
            chain, seen = [part.id], {part.id}
            while parts[chain[-1]].attach is not None and parts[chain[-1]].attach.parent in parts and parts[chain[-1]].attach.parent not in seen:
                chain.append(parts[chain[-1]].attach.parent)
                seen.add(chain[-1])
            issues.append(Issue("assembly", part.id, f'is not connected to the bench: its attachments ({" -> ".join(chain)}) go round in a loop and never reach a part with "mount"'))
    for culprit in dict.fromkeys(orphans.values()):
        hanging = [part_id for part_id, cause in orphans.items() if cause == culprit and part_id != culprit]
        if hanging:
            issues.append(Issue("assembly", culprit, f"not placed until this is fixed: {', '.join(hanging)} ({len(hanging)} part{'s' if len(hanging) != 1 else ''} attached to it, directly or through others)", "note"))
    if not any(p.mount is not None for p in parts.values()) and parts and not rejected:
        issues.append(Issue("assembly", "", 'no root: at least one part needs "mount": {"xy": [x, y], "yaw": degrees} in place of "attach" (a base_plate, chassis or scale)'))


def _kit_limits(design: Design, issues: list) -> None:
    if len(design.parts) > MAX_PARTS:
        issues.append(Issue("kit", "", f"{len(design.parts)} parts; a design may use at most {MAX_PARTS}"))
    if len(design.actuators) > MAX_ACTUATORS:
        issues.append(Issue("kit", "", f"{len(design.actuators)} actuators; a design may use at most {MAX_ACTUATORS}"))
    if len(design.sensors) > MAX_SENSORS:
        issues.append(Issue("kit", "", f"{len(design.sensors)} sensors; a design may use at most {MAX_SENSORS}"))
    printed = sum(1 for p in design.parts.values() if p.type == "printed")
    if printed > MAX_PRINTED:
        issues.append(Issue("kit", "", f"{printed} printed parts; a design may use at most {MAX_PRINTED}"))
    for part in design.parts.values():
        if part.init is None:
            continue
        actuator = part.build.actuator
        if actuator is not None and actuator.kind in ("position", "gripper"):
            low, high = actuator.command
        elif part.build.joints and part.build.joints[0].limits is not None:
            low, high = part.build.joints[0].limits
        else:
            issues.append(Issue("kit", part.id, f'"init" has no meaning for a {part.type}'))
            continue
        if not low - 1e-9 <= part.init <= high + 1e-9:
            issues.append(Issue("kit", part.id, f'"init": {part.init:g} is outside the range of {part.type}, {low:g} to {high:g} (the same unit as its command: radians, or metres for a linear stage or a gripper gap)'))


# -- reporting -------------------------------------------------------------------------------------


def bill_of_materials(design: Design) -> list[dict]:
    rows = []
    for part in design.parts.values():
        params = ", ".join(f"{k}={_short(v)}" for k, v in part.params.items() if k not in ("shapes", "ports"))
        rows.append({"id": part.id, "type": part.type, "params": params, "cost": round(part.build.cost, 2), "mass_kg": round(part.build.mass, 4)})
    return rows


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_short(v) for v in value) + "]"
    return str(value)


def describe(design: Design) -> dict:
    """World poses of every part, port and joint at the zero configuration, for a designer to check."""
    out = {"name": design.name, "cost": round(design.cost, 2), "mass_kg": round(design.mass, 3), "parts": []}
    for part in design.parts.values():
        rotation, position = part.pose
        entry = {
            "id": part.id,
            "type": part.type,
            "origin": [round(float(v), 4) for v in position],
            "x_axis": [round(float(v), 3) for v in rotation[:, 0]],
            "z_axis": [round(float(v), 3) for v in rotation[:, 2]],
            "ports": {},
        }
        for port in part.build.ports:
            r, p = part.port_world(port)
            entry["ports"][port.name] = {"pos": [round(float(v), 4) for v in p], "normal": [round(float(v), 3) for v in r[:, 2]], "x": [round(float(v), 3) for v in r[:, 0]]}
        for joint in part.build.joints:
            if joint.kind == "fixed":
                continue
            entry.setdefault("joints", []).append(
                {
                    "name": part.id + (f".{joint.name}" if joint.name else ""),
                    "kind": joint.kind,
                    "axis": [round(float(v), 3) for v in rotation @ np.asarray(joint.axis, dtype=float)],
                    "through": [round(float(v), 4) for v in tf.apply(part.pose, joint.anchor)],
                    "limits": None if joint.limits is None else [round(float(v), 4) for v in joint.limits],
                }
            )
        actuator = part.build.actuator
        if actuator is not None:
            entry["command"] = {"kind": actuator.kind, "range": [round(float(v), 4) for v in actuator.command], "max_force": actuator.force, "max_speed": actuator.speed, "max_accel": actuator.accel}
        if part.build.sensor is not None:
            sensor = part.build.sensor
            entry["sensor"] = {
                "kind": sensor.kind,
                "pos": [round(float(v), 4) for v in tf.apply(part.pose, sensor.pos)],
                "axis": [round(float(v), 3) for v in rotation @ np.asarray(sensor.z, dtype=float)],
            }
        out["parts"].append(entry)
    return out
