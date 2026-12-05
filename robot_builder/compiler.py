"""Compile an assembled ``Design`` to MuJoCo bodies, joints, actuators and sensor sites.

Deterministic: the same design gives the same MJCF text. Parts joined port-to-port become one rigid
body; a new body starts at every joint. Whichever side of an actuator is mounted, its command keeps
its catalogue meaning (the ``child`` group moves by +q relative to the ``parent`` group).

Every MJCF name of the robot starts with ``r:`` so that it cannot collide with labware names.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from robot_builder import cad
from robot_builder import transforms as tf
from robot_builder.design import Design, PartInstance
from robot_builder.kit import MATERIALS, SUCTION_REACH_M, ActuatorSpec, GeomSpec, JointSpec

PREFIX = "r:"


@dataclass
class ActuatorInfo:
    part: str
    kind: str
    spec: ActuatorSpec
    mj_actuators: list
    mj_joints: list
    init: float
    face_site: str = ""  # suction only: site at the centre of the cup face, +Z out of the cup


@dataclass
class SensorInfo:
    part: str
    kind: str
    site: str
    body: str
    params: dict
    geoms: list = field(default_factory=list)
    mj_sensor: str = ""


@dataclass
class CompiledRobot:
    bodies_xml: str
    extras_xml: str
    actuators: dict  # part id -> ActuatorInfo
    sensors: dict  # part id -> SensorInfo
    joint_init: dict  # MJCF joint name -> start value
    free_roots: list  # (free joint name, start position)
    geom_part: dict  # MJCF geom name -> part id
    body_parts: dict  # MJCF body name -> list of part ids welded into it
    root_body: dict  # MJCF body name -> root part id


def _geom_world(part: PartInstance, geom: GeomSpec) -> tf.Transform:
    return tf.compose(part.pose, (tf.euler_xyz_deg(geom.euler), np.asarray(geom.pos, dtype=float)))


def _lowest_point(part: PartInstance, geom: GeomSpec) -> float:
    rotation, centre = _geom_world(part, geom)
    if geom.shape == "box":
        return float(centre[2] - sum(0.5 * geom.size[i] * abs(rotation[2, i]) for i in range(3)))
    if geom.shape == "cylinder":
        az = abs(rotation[2, 2])
        return float(centre[2] - 0.5 * geom.size[1] * az - geom.size[0] * math.sqrt(max(0.0, 1.0 - az * az)))
    if geom.shape == "hull":
        return float((np.asarray(geom.points, dtype=float) @ rotation.T + centre)[:, 2].min())
    return float(centre[2] - geom.size[0])


def compile_robot(design: Design) -> CompiledRobot:
    parts = design.parts
    order = {part_id: i for i, part_id in enumerate(parts)}

    # Rigid bodies: union of (part, group) nodes over port-to-port attachments.
    leader = {(p.id, g): (p.id, g) for p in parts.values() for g in p.build.groups}

    def find(node):
        while leader[node] != node:
            leader[node] = leader[leader[node]]
            node = leader[node]
        return node

    for part in parts.values():
        if part.attach is not None:
            parent = parts[part.attach.parent]
            a = find((parent.id, parent.build.port(part.attach.port).group))
            b = find((part.id, part.build.port(part.attach.with_port).group))
            leader[max(a, b, key=lambda n: (order[n[0]], n[1]))] = min(a, b, key=lambda n: (order[n[0]], n[1]))

    members = defaultdict(list)
    for node in leader:
        members[find(node)].append(node)
    for nodes in members.values():
        nodes.sort(key=lambda n: (order[n[0]], list(parts[n[0]].build.groups).index(n[1])))

    links = defaultdict(list)  # body -> [(other body, part, joint, direction)]
    for part in parts.values():
        for joint in part.build.joints:
            a, b = find((part.id, joint.parent)), find((part.id, joint.child))
            links[a].append((b, part, joint, 1.0))
            links[b].append((a, part, joint, -1.0))

    # Free roots are set down so that their lowest geometry just clears the bench.
    root_lift: dict[str, float] = {}
    for root in design.roots:
        if root.build.root == "free":
            subtree = [p for p in parts.values() if design.root_of(p) is root]
            lowest = min(_lowest_point(p, g) for p in subtree for g in p.build.geoms)
            root_lift[root.id] = -lowest + 0.0005

    compiled = CompiledRobot("", "", {}, {}, {}, [], {}, {}, {})
    actuator_xml: list[str] = []
    sensor_xml: list[str] = []
    exclude_xml: list[str] = []
    visited: set = set()
    cad_meshes: dict = {}  # asset name -> mesh; identical parts share theirs
    cad_materials: set = set()
    looks_cache: dict = {}
    hull_meshes: dict = {}  # asset name -> corner points of a free-form printed piece

    used_ports: dict = defaultdict(set)  # part id -> names of its ports that something is attached to
    for part in design.parts.values():
        if part.attach is not None:
            used_ports[part.id].add(part.attach.with_port)
            used_ports[part.attach.parent].add(part.attach.port)
        elif part.build.ports:
            used_ports[part.id].add(part.build.ports[0].name)  # a root stands on its first port

    def free_ports(part: PartInstance) -> tuple:
        return tuple(sorted(port.name for port in part.build.ports if port.name not in used_ports[part.id]))

    def part_looks(part: PartInstance) -> dict:
        if part.id not in looks_cache:
            looks_cache[part.id] = cad.visuals(part.type, part.params, part.build, free_ports(part))
        return looks_cache[part.id]

    def joint_name(part: PartInstance, joint: JointSpec) -> str:
        return PREFIX + part.id + (f".{joint.name}" if joint.name else "")

    def emit_body(body, frame: tf.Transform, parent_frame: tf.Transform, name: str, joint_xml: str, indent: str) -> str:
        visited.add(body)
        relative = tf.compose(tf.inverse(parent_frame), frame)
        lines = [f'{indent}<body name="{name}" pos="{tf.fmt(relative[1])}" quat="{tf.fmt(tf.quat_wxyz(relative[0]))}">']
        inner = indent + "  "
        if joint_xml:
            lines.append(inner + joint_xml)
        compiled.body_parts[name] = sorted({node[0] for node in members[body]}, key=order.get)
        to_body = tf.inverse(frame)
        for part_id, group in members[body]:
            part = parts[part_id]
            looks = part_looks(part).get(group, []) if cad.enabled() else []
            hidden = ' group="3"' if looks else ""  # still collides and still stops a sensor's ray; only no longer drawn
            if looks:
                rotation, position = tf.compose(to_body, part.pose)
                for mesh in looks:
                    asset = cad.asset_name(part.type, part.params, group, mesh.material, free_ports(part))
                    cad_meshes.setdefault(asset, mesh)
                    cad_materials.add(mesh.material)
                    lines.append(f'{inner}<geom class="visual" type="mesh" mesh="{asset}" material="cad_{mesh.material}" pos="{tf.fmt(position)}" quat="{tf.fmt(tf.quat_wxyz(rotation))}"/>')
            group_geoms = [g for g in part.build.geoms if g.group == group]
            volume = sum(g.volume for g in group_geoms) or 1.0
            for index, geom in enumerate(part.build.geoms):
                if geom.group != group:
                    continue
                rotation, position = tf.compose(to_body, _geom_world(part, geom))
                rgba, friction = MATERIALS[geom.material]
                grippy = geom.material in ("rubber", "tpu", "wheel")
                if geom.shape == "box":
                    shape = f'type="box" size="{tf.fmt([s / 2 for s in geom.size])}"'
                elif geom.shape == "cylinder":
                    shape = f'type="cylinder" size="{tf.fmt([geom.size[0], geom.size[1] / 2])}"'
                elif geom.shape == "hull":
                    asset = "hull_" + hashlib.sha1(repr(geom.points).encode()).hexdigest()[:12]
                    hull_meshes.setdefault(asset, geom.points)
                    shape = f'type="mesh" mesh="{asset}"'
                else:
                    shape = f'type="sphere" size="{tf.fmt([geom.size[0]])}"'
                geom_name = f"{PREFIX}{part_id}/{index}"
                compiled.geom_part[geom_name] = part_id
                lines.append(
                    f'{inner}<geom name="{geom_name}" class="robot"{hidden} {shape} pos="{tf.fmt(position)}" quat="{tf.fmt(tf.quat_wxyz(rotation))}" '
                    f'mass="{tf.fmt([part.build.groups[group] * geom.volume / volume], 7)}" rgba="{tf.fmt(rgba, 3)}" '
                    f'friction="{tf.fmt([friction, 0.02 if grippy else 0.004, 0.0002 if grippy else 0.0001])}"/>'
                )
            if part.build.actuator is not None and part.build.actuator.kind == "suction" and group == "cup":
                rotation, position = tf.compose(to_body, tf.compose(part.pose, tf.frame((0.0, 0.0, SUCTION_REACH_M), (0, 0, 1), (1, 0, 0))))
                lines.append(f'{inner}<site name="{PREFIX}{part_id}:face" pos="{tf.fmt(position)}" quat="{tf.fmt(tf.quat_wxyz(rotation))}" size="0.002" rgba="0.9 0.5 0.1 0.6"/>')
            sensor = part.build.sensor
            if sensor is not None and sensor.group == group:
                rotation, position = tf.compose(to_body, tf.compose(part.pose, tf.frame(sensor.pos, sensor.z, sensor.x)))
                site = PREFIX + part_id
                lines.append(f'{inner}<site name="{site}" pos="{tf.fmt(position)}" quat="{tf.fmt(tf.quat_wxyz(rotation))}" size="0.003" rgba="0.1 0.9 0.3 0.6"/>')
                info = SensorInfo(part_id, sensor.kind, site, name, dict(sensor.params))
                info.geoms = [f"{PREFIX}{part_id}/{i}" for i, g in enumerate(part.build.geoms) if g.tag in ("bumper", "tactile")]
                if sensor.kind in ("load_cell", "scale", "force_torque"):
                    info.mj_sensor = site
                    sensor_xml.append(f'    <force name="{site}" site="{site}"/>')
                if sensor.kind == "force_torque":
                    sensor_xml.append(f'    <torque name="{site}:torque" site="{site}"/>')
                compiled.sensors[part_id] = info
        for other, part, joint, direction in links[body]:
            if other in visited:
                continue
            distal = joint.child if direction > 0 else joint.parent
            child_name = f"{PREFIX}{part.id}.{distal}"
            if joint.kind == "fixed":
                xml = ""
            else:
                name_j = joint_name(part, joint)
                axis = np.asarray(joint.axis, dtype=float) * direction
                kind = "hinge" if joint.kind == "revolute" else "slide"
                limits = f' range="{tf.fmt(joint.limits)}"' if joint.limits is not None else ""
                spring = f' stiffness="{tf.fmt([joint.stiffness])}" springref="{tf.fmt([joint.springref])}"' if joint.stiffness > 0 else ""
                xml = (
                    f'<joint name="{name_j}" type="{kind}" pos="{tf.fmt(joint.anchor)}" axis="{tf.fmt(axis)}"{limits} '
                    f'armature="{tf.fmt([joint.armature], 7)}" damping="{tf.fmt([joint.damping])}" frictionloss="{tf.fmt([joint.frictionloss])}"{spring}/>'
                )
            # Two bodies joined by a joint never collide with each other. MuJoCo applies this by itself
            # only when the parent can move, so it is stated for every pair.
            exclude_xml.append(f'    <exclude body1="{name}" body2="{child_name}"/>')
            lines.append(emit_body(other, part.pose, frame, child_name, xml, inner))
        lines.append(f"{indent}</body>")
        return "\n".join(lines)

    world = tf.identity()
    body_xml = []
    for root in design.roots:
        group = root.build.ports[0].group if root.build.ports else next(iter(root.build.groups))
        body = find((root.id, group))
        if body in visited:
            continue
        frame = root.pose
        name = f"{PREFIX}{root.id}.{group}"
        joint_xml = ""
        if root.build.root == "free":
            frame = (frame[0], frame[1] + np.array([0.0, 0.0, root_lift[root.id]]))
            for part in parts.values():
                if design.root_of(part) is root:
                    part.pose = (part.pose[0], part.pose[1] + np.array([0.0, 0.0, root_lift[root.id]]))
            joint_xml = f'<freejoint name="{PREFIX}{root.id}"/>'
            compiled.free_roots.append((PREFIX + root.id, name))
        compiled.root_body[name] = root.id
        body_xml.append(emit_body(body, frame, world, name, joint_xml, "    "))
    compiled.bodies_xml = "\n".join(body_xml)

    for part in parts.values():
        spec = part.build.actuator
        for joint in part.build.joints:
            if joint.kind != "fixed" and spec is None and part.init is not None:
                compiled.joint_init[joint_name(part, joint)] = part.init
        if spec is None:
            continue
        low, high = spec.command
        if spec.kind == "position":
            joint = part.build.joints[0]
            name = joint_name(part, joint)
            init = part.init if part.init is not None else min(max(0.0, low), high)
            ctrl = f' ctrlrange="{tf.fmt(spec.command)}"' if joint.limits is not None else ""
            actuator_xml.append(
                f'    <position name="{name}" joint="{name}" kp="{tf.fmt([spec.force / spec.stiffness_error])}" dampratio="1" '
                f'forcerange="{tf.fmt([-spec.force, spec.force])}"{ctrl}/>'
            )
            compiled.joint_init[name] = init
            compiled.actuators[part.id] = ActuatorInfo(part.id, spec.kind, spec, [name], [name], init)
        elif spec.kind == "gripper":
            init = part.init if part.init is not None else high
            names = [joint_name(part, j) for j in part.build.joints]
            for name, joint in zip(names, part.build.joints):
                actuator_xml.append(
                    f'    <position name="{name}" joint="{name}" kp="{tf.fmt([spec.force / spec.stiffness_error])}" dampratio="1" '
                    f'forcerange="{tf.fmt([-spec.force, spec.force])}" ctrlrange="{tf.fmt(joint.limits)}"/>'
                )
                compiled.joint_init[name] = (init - low) / 2
            compiled.actuators[part.id] = ActuatorInfo(part.id, spec.kind, spec, names, names, init)
        elif spec.kind == "velocity":
            name = joint_name(part, part.build.joints[0])
            actuator_xml.append(f'    <velocity name="{name}" joint="{name}" kv="{tf.fmt([spec.force])}" forcerange="{tf.fmt([-spec.force, spec.force])}" ctrlrange="{tf.fmt(spec.command)}"/>')
            compiled.actuators[part.id] = ActuatorInfo(part.id, spec.kind, spec, [name], [name], 0.0)
        elif spec.kind == "suction":
            # Suction is not a MuJoCo actuator: the episode forms and breaks the seal (see Episode._update_seals).
            compiled.actuators[part.id] = ActuatorInfo(part.id, spec.kind, spec, [], [], 0.0, face_site=f"{PREFIX}{part.id}:face")

    extras = []
    if cad_meshes or hull_meshes:
        # a free-form piece is given by its corners alone; MuJoCo takes their convex hull
        hulls = [f'    <mesh name="{name}" vertex="{" ".join(f"{v:.6f}" for point in points for v in point)}"/>' for name, points in hull_meshes.items()]
        extras.append("  <asset>\n" + "\n".join(cad.materials_xml(cad_materials) + [cad.mesh_xml(name, mesh) for name, mesh in cad_meshes.items()] + hulls) + "\n  </asset>")
    if actuator_xml:
        extras.append("  <actuator>\n" + "\n".join(actuator_xml) + "\n  </actuator>")
    if sensor_xml:
        extras.append("  <sensor>\n" + "\n".join(sensor_xml) + "\n  </sensor>")
    if exclude_xml:
        extras.append("  <contact>\n" + "\n".join(exclude_xml) + "\n  </contact>")
    compiled.extras_xml = "\n".join(extras)
    return compiled
