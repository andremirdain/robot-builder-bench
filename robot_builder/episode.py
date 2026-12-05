"""Run one episode: a compiled robot, its controller, the bench, and the liquid model that scores it.

The loop is: physics at 500 Hz, controller at 50 Hz. Between the two sits the part of the kit that
is not geometry: setpoints move no faster than the actuator's rated speed, commands and encoder
readings are quantised to its resolution, drives saturate at their rated force, and the controller
sees only what the design's sensors measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from robot_builder import labware
from robot_builder.compiler import PREFIX, CompiledRobot, compile_robot
from robot_builder.design import Design, Issue, describe
from robot_builder.kit import CONTROL_PERIOD_S, SUCTION_ALIGN_DEG, SUCTION_CAPTURE_M, SUCTION_PEEL_NM, SUCTION_RADIUS_M
from robot_builder.sandbox import ControllerError, LoadedController, Readings, describe_error
from wetlab_arena.spec import GRAVITY_M_S2, ML

CONTROL_DT = CONTROL_PERIOD_S  # one source: the kit's sensor and actuator descriptions quote it
TIMESTEP = 0.002
SETTLE_S = 0.5
CRUSH_FORCE_N = 15.0  # a polystyrene dish or lid squeezed or struck harder than this cracks
BREAK_FORCE_N = 150.0  # a borosilicate flask hit harder than this breaks
PENETRATION_M = 0.0015
WORKSPACE_MARGIN_M = 0.15
WORKSPACE_HEIGHT_M = 1.2
CONTROLLER_SECONDS_PER_SIM_SECOND = 1.0  # average wall-clock budget of the controller
CONTROLLER_GRACE_S = 5.0
LID_SEAT_RADIAL_M, LID_SEAT_VERTICAL_M = 0.0025, 0.0020
SEAL_PRESS_M = 0.0015  # a cup pressed this far into a face still seals
SEAL_BREAK_STEPS = 5  # the limit has to be exceeded for this many physics steps (10 ms) to break a seal


@dataclass
class TaskScene:
    """Everything a task fixes for one episode."""

    spec: object  # WetlabSpec
    layout: labware.SceneLayout
    nominal: dict  # what the controller is told: nominal object positions, targets, constants
    markers: str = ""  # extra visual-only MJCF for targets and zones
    uses_liquid: bool = False
    agar_scale: float = 1.0
    friction_scale: float = 1.0


@dataclass
class Result:
    task: str
    seed: int
    score: float = 0.0
    success: bool = False
    components: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    ended: str = ""
    sim_seconds: float = 0.0
    controller_seconds: float = 0.0
    issues: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    def to_dict(self, with_trace: bool = True) -> dict:
        out = {
            "task": self.task,
            "seed": self.seed,
            "score": round(float(self.score), 4),
            "success": bool(self.success),
            "ended": self.ended,
            "components": self.components,
            "metrics": self.metrics,
            "events": self.events,
            "sim_seconds": round(self.sim_seconds, 2),
            "controller_seconds": round(self.controller_seconds, 3),
            "issues": [str(i) for i in self.issues],
        }
        if with_trace:
            out["trace"] = self.trace
        return out


def tf_frame(normal) -> np.ndarray:
    """Rotation whose +Z is ``normal`` (any fixed choice of X)."""
    from robot_builder import transforms

    return transforms.frame((0.0, 0.0, 0.0), tuple(normal))[0]


def _xyzw(quat_wxyz) -> list:
    return [float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]), float(quat_wxyz[0])]


class Episode:
    def __init__(self, task, design: Design, seed: int = 0, controller: LoadedController | None = None, recorder=None):
        self.task = task
        self.design = design
        self.seed = seed
        self.controller = controller
        self.recorder = recorder
        self.rng = np.random.default_rng([task.tier, seed, 20261205])
        self.scene: TaskScene = task.scene(self.rng)
        self.compiled: CompiledRobot = compile_robot(design)
        self.faces = labware.sealable_faces(self.scene.spec, self.scene.layout)
        self.xml = labware.scene_xml(
            self.scene.spec, self.scene.layout, self.compiled.bodies_xml, self.compiled.extras_xml + self._seal_xml(), TIMESTEP, self.scene.markers
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.result = Result(task.id, seed)
        self.time = 0.0
        self.events: list = []
        self._index_model()
        self._reset_state()
        self.liquid = None
        if self.scene.uses_liquid:
            self._init_liquid()

    # -- model bookkeeping -------------------------------------------------------------------------

    def _seal_xml(self) -> str:
        """One dormant weld per (suction cup, sealable face); the episode switches them on and off."""
        welds = [
            f'    <weld name="seal:{info.part}:{index}" body1="{PREFIX}{info.part}.cup" body2="{face["body"]}" active="false" solref="0.004 1"/>'
            for info in self.compiled.actuators.values()
            if info.kind == "suction"
            for index, face in enumerate(self.faces)
        ]
        return "\n  <equality>\n" + "\n".join(welds) + "\n  </equality>" if welds else ""

    def _index_model(self) -> None:
        m = self.model
        self.geom_owner: list = []  # ("robot", part) | ("base", k) | ("lid", k) | ("flask", name) | ("world", name)
        self.robot_geoms: list = []
        for g in range(m.ngeom):
            name = m.geom(g).name
            body = m.body(m.geom_bodyid[g]).name
            if name.startswith(PREFIX):
                self.geom_owner.append(("robot", self.compiled.geom_part.get(name, "")))
                self.robot_geoms.append(g)
            elif body.startswith("dish_base_"):
                self.geom_owner.append(("base", int(body[-2:])))
            elif body.startswith("dish_lid_"):
                self.geom_owner.append(("lid", int(body[-2:])))
            elif body in ("flask", "additive_vessel"):
                self.geom_owner.append(("flask", body))
            else:
                self.geom_owner.append(("world", name))
        self.dish_ids = [d.index for d in self.scene.layout.dishes]
        self.base_body = {k: m.body(labware.base_name(k)).id for k in self.dish_ids}
        self.lid_body = {k: m.body(labware.lid_name(k)).id for k in self.dish_ids}
        self.flask_body = m.body("flask").id if self.scene.layout.flask_xy is not None else -1
        self.flask_contents = m.body(labware.contents_name("flask")).id if self.flask_body >= 0 else -1
        self.base_contents = {k: m.body(labware.contents_name(labware.base_name(k))).id for k in self.dish_ids}
        self.additive_body = m.body("additive_vessel").id if self.scene.layout.additive_xy is not None else -1
        self.agar_geom = {k: m.geom(labware.base_name(k) + "_agar").id for k in self.dish_ids}
        self.ray_groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        # The solid "grip" pucks that stand in for a dish or flask when fingers close on it are not surfaces a
        # fine range sensor should see: they move to a group of their own, which only the coarse sensors include.
        for g in range(m.ngeom):
            if m.geom(g).name.endswith("_grip") and m.geom_group[g] == 3:
                m.geom_group[g] = 4
        self.ray_groups = np.array([1, 0, 0, 1, 1, 0], dtype=np.uint8)
        self.surface_groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        if self.scene.friction_scale != 1.0:
            for g in range(m.ngeom):
                if self.geom_owner[g][0] in ("base", "lid", "flask"):
                    m.geom_friction[g, 0] *= self.scene.friction_scale
        # actuator tables
        self.drives = []
        for info in self.compiled.actuators.values():
            entry = {"info": info, "ids": [m.actuator(n).id for n in info.mj_actuators], "target": info.init, "setpoint": info.init}
            entry["qadr"] = [int(m.joint(n).qposadr[0]) for n in info.mj_joints]
            self.drives.append(entry)
        self.cups = []
        if self.faces:
            self.face_body = np.array([m.body(f["body"]).id for f in self.faces])
            self.face_pos = np.array([f["pos"] for f in self.faces], dtype=float)
            self.face_normal = np.array([f["normal"] for f in self.faces], dtype=float)
            self.face_radius = np.array([f["radius"] for f in self.faces], dtype=float)
        for drive in self.drives:
            if drive["info"].kind == "suction":
                site = m.site(drive["info"].face_site).id
                welds = [m.equality(f"seal:{drive['info'].part}:{i}").id for i in range(len(self.faces))]
                self.cups.append({"drive": drive, "site": site, "body": int(m.site_bodyid[site]), "welds": welds, "sealed": None, "over": 0, "pull": 0.0})
        self.sensor_sites = {pid: m.site(info.site).id for pid, info in self.compiled.sensors.items()}
        self.sensor_state: dict = {}
        self._force_totals = {pid: (int(m.sensor(info.mj_sensor).adr[0]), [0.0, 0.0]) for pid, info in self.compiled.sensors.items() if info.kind in ("load_cell", "scale")}
        # a six-axis sensor averages all of force and torque over the control period, as the load cell does its axis
        self._wrench_totals = {
            pid: (int(m.sensor(info.mj_sensor).adr[0]), int(m.sensor(info.mj_sensor + ":torque").adr[0]), np.zeros(6), [0.0])
            for pid, info in self.compiled.sensors.items()
            if info.kind == "force_torque"
        }
        # a tactile pad reads the mean force pressing on it over the control period
        self._pad_totals = {pid: ({m.geom(g).id for g in info.geoms}, [0.0, 0.0]) for pid, info in self.compiled.sensors.items() if info.kind == "tactile"}
        self.crushed: set = set()
        self.broken: set = set()
        self.robot_touch: set = set()
        self._clipped: set = set()  # actuators whose out-of-range command has been reported

    def _reset_state(self) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for name, value in self.compiled.joint_init.items():
            d.qpos[m.joint(name).qposadr[0]] = value
        for drive in self.drives:
            self._write_ctrl(drive, drive["info"].init)
        for cup in self.cups:
            cup["sealed"], cup["over"], cup["pull"] = None, 0, 0.0
        mujoco.mj_forward(m, d)

    def _init_liquid(self) -> None:
        import torch  # the liquid model is torch-based; tasks without liquid do not need it

        from wetlab_arena.physics.liquid_sim import LiquidSim

        self._torch = torch
        self.liquid = LiquidSim(self.scene.spec, 1, seed=int(self.rng.integers(1 << 30)))
        # Dish k of the scene is plate k of the liquid model; plates beyond the scene's dishes are parked (see _scene_state).
        assert len(self.dish_ids) <= self.liquid.num_plates, f"{self.task.id} puts {len(self.dish_ids)} dishes on the bench but its protocol has {self.liquid.num_plates} plates"
        self.liquid.flask_volume *= self.scene.agar_scale
        self._previous_state = None
        self._flask_mass_written = None
        self._base_mass_written = {}

    # -- start checks ------------------------------------------------------------------------------

    def start_issues(self) -> list[Issue]:
        """Geometry problems of the design at its start pose in this scene."""
        m, d = self.model, self.data
        issues = []
        depth, width, _ = self.scene.layout.bench_size
        off_bench = set()
        for root in self.design.roots:
            x, y = root.mount.xy
            if not (0.0 <= x <= depth and abs(y) <= width / 2):
                off_bench.add(root.id)
                issues.append(Issue("geometry", root.id, f'is mounted at ({x:g}, {y:g}), which is not on the bench top: give "mount": {{"xy": [x, y]}} with x from 0 to {depth:g} and y from {-width / 2:g} to {width / 2:g}'))
        outside = {}
        for g in self.robot_geoms:
            # The box around the shape, turned with it: a 1 m mast is 1 m tall and as wide as its section.
            turned = d.geom_xmat[g].reshape(3, 3)
            pos = d.geom_xpos[g] + turned @ m.geom_aabb[g, :3]
            reach = np.abs(turned) @ m.geom_aabb[g, 3:]
            part = self.geom_owner[g][1]
            beyond = max(-WORKSPACE_MARGIN_M - (pos[0] - reach[0]), pos[0] + reach[0] - depth - WORKSPACE_MARGIN_M, abs(pos[1]) + reach[1] - width / 2 - WORKSPACE_MARGIN_M, pos[2] + reach[2] - WORKSPACE_HEIGHT_M)
            if beyond > 0:
                outside[part] = max(outside.get(part, 0.0), float(beyond))
        for part, beyond in outside.items():
            if self.design.root_of(self.design.parts[part]).id in off_bench:
                continue  # said once, at the root
            issues.append(
                Issue("geometry", part, f"starts up to {beyond * 1000:.0f} mm outside the workspace (x {-WORKSPACE_MARGIN_M:g} to {depth + WORKSPACE_MARGIN_M:g}, y {-width / 2 - WORKSPACE_MARGIN_M:g} to {width / 2 + WORKSPACE_MARGIN_M:g}, z up to {WORKSPACE_HEIGHT_M:g} m): move the root, shorten the machine, or fold it with \"init\"")
            )
        seen = set()
        for i in range(d.ncon):
            contact = d.contact[i]
            if contact.dist > -PENETRATION_M:
                continue
            a, b = self.geom_owner[contact.geom1], self.geom_owner[contact.geom2]
            if a[0] != "robot" and b[0] != "robot":
                continue
            if a[0] != "robot":
                a, b = b, a
            if b[0] == "robot":
                key = tuple(sorted((a[1], b[1])))
                message = f'overlaps part "{key[1] if key[0] == a[1] else key[0]}" by {-contact.dist * 1000:.1f} mm at the start pose: change a "roll", an "offset", a length or an "init" so the two clear each other (parts joined at a port may touch; these two are not)'
            elif b[0] == "world":
                key = (a[1], b[1])
                message = f'is {-contact.dist * 1000:.1f} mm inside the {b[1]} at the start pose: raise it (a longer column, another "init"), or move the root clear'
            else:
                key = (a[1], str(b))
                name = b[1] if b[0] == "flask" else (labware.base_name(b[1]) if b[0] == "base" else labware.lid_name(b[1]))
                message = f'overlaps {name} by {-contact.dist * 1000:.1f} mm at the start pose: the labware stands at the positions in the task brief; move the root or change an "init" to start clear of it'
            if key not in seen:
                seen.add(key)
                issues.append(Issue("geometry", a[1], message))
        return issues

    # -- actuation ---------------------------------------------------------------------------------

    def _write_ctrl(self, drive: dict, setpoint: float) -> None:
        info, d = drive["info"], self.data
        if info.kind == "suction":
            return
        if info.kind == "gripper":
            half = (setpoint - info.spec.command[0]) / 2
            for i in drive["ids"]:
                d.ctrl[i] = half
        else:
            d.ctrl[drive["ids"][0]] = setpoint

    def _apply_commands(self, commands: dict) -> None:
        for drive in self.drives:
            info = drive["info"]
            if info.part not in commands:
                continue
            value = commands[info.part]
            low, high = info.spec.command
            if info.kind == "suction":
                value = 1.0 if value >= 0.5 else 0.0
            else:
                if not low - 1e-9 <= value <= high + 1e-9 and info.part not in self._clipped:
                    self._clipped.add(info.part)
                    self.events.append({"t": round(self.time, 2), "event": "command_clipped", "detail": f"command {value:g} for `{info.part}` is outside its range {low:g} to {high:g}; it was held at {min(max(value, low), high):g} (reported once per part)"})
                value = min(max(value, low), high)
                if info.spec.resolution > 0:
                    value = round(value / info.spec.resolution) * info.spec.resolution
            drive["target"] = value
        unknown = set(commands) - {d["info"].part for d in self.drives} - {"done"}
        if unknown and not getattr(self, "_warned_unknown", False):
            self._warned_unknown = True
            self.events.append({"t": round(self.time, 2), "event": "unknown_command", "detail": f"no actuator named {sorted(unknown)}; actuators are {sorted(d['info'].part for d in self.drives)}"})

    def _advance_setpoints(self) -> None:
        """Move every drive's setpoint towards its commanded target along a trapezoidal profile:
        no faster than the rated speed, accelerating and braking no harder than the rated acceleration."""
        for drive in self.drives:
            info = drive["info"]
            spec = info.spec
            if info.kind in ("position", "gripper"):
                error = drive["target"] - drive["setpoint"]
                accel = spec.accel if spec.accel > 0 else 1e9
                # fastest speed from which the drive can still stop at the target
                wanted = math.copysign(min(spec.speed, math.sqrt(2.0 * accel * abs(error))), error)
                change = accel * TIMESTEP
                velocity = drive.get("velocity", 0.0)
                velocity += min(max(wanted - velocity, -change), change)
                if abs(error) <= abs(velocity) * TIMESTEP or (abs(error) < 1e-7 and abs(velocity) <= change):
                    drive["setpoint"], velocity = drive["target"], 0.0
                else:
                    drive["setpoint"] += velocity * TIMESTEP
                drive["velocity"] = velocity
            elif info.kind == "velocity":
                change = (spec.accel if spec.accel > 0 else 1e9) * TIMESTEP
                drive["setpoint"] += min(max(drive["target"] - drive["setpoint"], -change), change)
            else:
                drive["setpoint"] = drive["target"]
            self._write_ctrl(drive, drive["setpoint"])

    # -- suction -----------------------------------------------------------------------------------

    def _owner_of_face(self, index: int) -> tuple:
        name = self.faces[index]["body"]
        return ("lid" if name.startswith("dish_lid_") else "base", int(name[-2:]))

    def _update_seals(self) -> None:
        """Form, hold and break suction seals. Called every physics step while any cup exists."""
        m, d = self.model, self.data
        for cup in self.cups:
            on = cup["drive"]["target"] >= 0.5
            part = cup["drive"]["info"].part
            if cup["sealed"] is not None:
                index = cup["sealed"]
                weld = cup["welds"][index]
                if not on:
                    d.eq_active[weld] = 0
                    cup["sealed"], cup["over"], cup["pull"] = None, 0, 0.0
                    self.events.append({"t": round(self.time, 2), "event": "released", "detail": f"{part} let go of {self.faces[index]['body']}"})
                    continue
                rows = np.flatnonzero((d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[: d.nefc] == weld))
                if len(rows) < 6:
                    continue
                force = d.efc_force[rows]
                axis = d.site_xmat[cup["site"]].reshape(3, 3)[:, 2]
                pull = float(force[:3] @ axis)  # > 0: the object is pulling away from the cup
                peel = 0.5 * float(np.linalg.norm(force[3:6]))
                cup["pull"] = pull
                limit = cup["drive"]["info"].spec.force
                cup["over"] = cup["over"] + 1 if (pull > limit or peel > SUCTION_PEEL_NM) else 0
                if cup["over"] >= SEAL_BREAK_STEPS:
                    d.eq_active[weld] = 0
                    cup["sealed"], cup["over"], cup["pull"] = None, 0, 0.0
                    cup["cooldown"] = self.data.time + 0.2
                    why = f"pull {pull:.1f} N (holds {limit:g} N)" if pull > limit else f"peeling moment {peel:.3f} N m (holds {SUCTION_PEEL_NM:g} N m)"
                    self.events.append({"t": round(self.time, 2), "event": "seal_broken", "detail": f"{part} lost {self.faces[index]['body']}: {why}"})
                elif -pull > CRUSH_FORCE_N:
                    owner = self._owner_of_face(index)
                    if owner not in self.crushed:
                        self.crushed.add(owner)
                        self.events.append({"t": round(self.time, 2), "event": "crushed", "detail": f"{self.faces[index]['body']} took {-pull:.0f} N from {part} (limit {CRUSH_FORCE_N:g} N)"})
                continue
            if not on or not self.faces or d.time < cup.get("cooldown", 0.0):
                continue
            taken = {c["sealed"] for c in self.cups if c["sealed"] is not None}
            cup_rot = d.site_xmat[cup["site"]].reshape(3, 3)
            cup_pos = d.site_xpos[cup["site"]]
            rot = d.xmat[self.face_body].reshape(-1, 3, 3)
            centre = d.xpos[self.face_body] + np.einsum("nij,nj->ni", rot, self.face_pos)
            normal = np.einsum("nij,nj->ni", rot, self.face_normal)
            offset = cup_pos - centre
            gap = np.einsum("ni,ni->n", offset, normal)
            lateral = np.linalg.norm(offset - gap[:, None] * normal, axis=1)
            square = -(normal @ cup_rot[:, 2])
            ok = (gap <= SUCTION_CAPTURE_M) & (gap >= -SEAL_PRESS_M) & (lateral <= self.face_radius - 0.5 * SUCTION_RADIUS_M) & (square >= math.cos(math.radians(SUCTION_ALIGN_DEG)))
            candidates = [int(i) for i in np.flatnonzero(ok) if int(i) not in taken]
            if not candidates:
                continue
            index = min(candidates, key=lambda i: abs(gap[i]))
            self._seal(cup, index)

    def _seal(self, cup: dict, index: int) -> None:
        """Weld the face to the cup: flat against it, keeping where on the face the cup landed."""
        m, d = self.model, self.data
        body, obj = cup["body"], int(self.face_body[index])
        body_rot, body_pos = d.xmat[body].reshape(3, 3), d.xpos[body]
        cup_rot, cup_pos = d.site_xmat[cup["site"]].reshape(3, 3), d.site_xpos[cup["site"]]
        obj_rot, obj_pos = d.xmat[obj].reshape(3, 3), d.xpos[obj]
        face_rot_local = tf_frame(self.face_normal[index])
        face_pos_local = self.face_pos[index]
        # the object's face frame seen from the cup-face frame, then flattened onto the cup
        rel_rot = cup_rot.T @ obj_rot @ face_rot_local
        rel_pos = cup_rot.T @ (obj_pos + obj_rot @ face_pos_local - cup_pos)
        x_axis = np.array([rel_rot[0, 0], rel_rot[1, 0], 0.0])
        x_axis /= np.linalg.norm(x_axis)
        z_axis = np.array([0.0, 0.0, -1.0])
        flat_rot = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        flat_pos = np.array([rel_pos[0], rel_pos[1], 0.0])
        # object body in the cup-face frame, then in the cup body frame
        obj_in_face_rot = flat_rot @ face_rot_local.T
        obj_in_face_pos = flat_pos - obj_in_face_rot @ face_pos_local
        site_rot, site_pos = body_rot.T @ cup_rot, body_rot.T @ (cup_pos - body_pos)
        rot = site_rot @ obj_in_face_rot
        pos = site_rot @ obj_in_face_pos + site_pos
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        weld = cup["welds"][index]
        m.eq_data[weld, 0:3] = rot.T @ (site_pos - pos)  # the cup-face centre in the object's frame
        m.eq_data[weld, 3:6] = site_pos  # ... and in the cup body's frame
        m.eq_data[weld, 6:10] = quat
        m.eq_data[weld, 10] = 1.0
        d.eq_active[weld] = 1
        cup["sealed"], cup["over"] = index, 0
        self.events.append({"t": round(self.time, 2), "event": "sealed", "detail": f"{cup['drive']['info'].part} sealed to {self.faces[index]['body']}"})

    def _encoder(self, drive: dict) -> float:
        info, d = drive["info"], self.data
        if info.kind == "suction":
            return float(any(c["sealed"] is not None for c in self.cups if c["drive"] is drive))
        if info.kind == "gripper":
            value = info.spec.command[0] + sum(float(d.qpos[a]) for a in drive["qadr"])
        elif info.kind == "position":
            value = float(d.qpos[drive["qadr"][0]])
        elif info.kind == "velocity":
            return float(d.qvel[self.model.joint(info.mj_joints[0]).dofadr[0]])
        else:
            return float(drive["setpoint"])
        if info.spec.resolution > 0:
            value = round(value / info.spec.resolution) * info.spec.resolution
        return value

    # -- sensors -----------------------------------------------------------------------------------

    def _tags(self) -> dict:
        """Tracked objects: name -> (body id, tag point in the body frame, body ids that do not occlude it)."""
        dish = self.scene.spec.dish
        tags = {}
        for k in self.dish_ids:
            tags[labware.base_name(k)] = (self.base_body[k], (0, 0, dish.base_height_m), (self.base_body[k], self.lid_body[k]))
            tags[labware.lid_name(k)] = (self.lid_body[k], (0, 0, dish.lid_height_m), (self.lid_body[k],))
        if self.flask_body >= 0:
            tags["flask"] = (self.flask_body, (0, 0, self.scene.spec.flask.height_m), (self.flask_body,))
        if self.additive_body >= 0:
            tags["additive_vessel"] = (self.additive_body, (0, 0, self.scene.spec.additive_vessel.height_m), (self.additive_body,))
        return tags

    def _line_of_sight(self, origin: np.ndarray, target: np.ndarray, transparent: tuple, own_body: int) -> bool:
        m, d = self.model, self.data
        direction = target - origin
        distance = float(np.linalg.norm(direction))
        if distance < 1e-6:
            return True
        direction = direction / distance
        start, travelled = origin.copy(), 0.0
        geom = np.zeros(1, dtype=np.int32)
        for _ in range(6):
            hit = mujoco.mj_ray(m, d, start, direction, self.ray_groups, 1, own_body, geom)
            if hit < 0 or travelled + hit >= distance - 1e-4:
                return True
            if m.geom_bodyid[geom[0]] not in transparent:
                return False
            travelled += hit + 1e-4
            start = origin + direction * travelled
        return False

    def _read_sensors(self) -> dict:
        m, d = self.model, self.data
        out = {}
        for part, info in self.compiled.sensors.items():
            site = self.sensor_sites[part]
            pos, rot = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3)
            state = self.sensor_state.setdefault(part, {})
            if info.kind == "camera":
                period = 1.0 / info.params["rate_hz"]
                if "frame" not in state or self.time - state["t"] >= period - 1e-9:
                    axis, seen = rot[:, 2], {}
                    low, high = info.params["range"]
                    for name, (body, tag, transparent) in self._tags().items():
                        body_rot = d.xmat[body].reshape(3, 3)
                        tag_world = d.xpos[body] + body_rot @ np.asarray(tag, dtype=float)
                        offset = tag_world - pos
                        distance = float(np.linalg.norm(offset))
                        if not low <= distance <= high or float(offset @ axis) / distance < math.cos(info.params["half_angle"]):
                            continue
                        if not self._line_of_sight(pos, tag_world, transparent, int(m.site_bodyid[site])):
                            continue
                        sigma = info.params["noise_m"] + info.params["noise_per_m"] * distance
                        measured = d.xpos[body] + self.rng.normal(0.0, sigma, 3)
                        seen[name] = {"pos": [round(float(v), 5) for v in measured], "up": [round(float(v), 4) for v in body_rot[:, 2]]}
                    state["frame"], state["t"] = seen, self.time
                out[part] = {"t": round(state["t"], 3), "objects": state["frame"]}
            elif info.kind in ("load_cell", "scale"):
                # A force reading is the mean over the control period, as an integrating converter gives:
                # one instantaneous sample every 20 ms would alias the robot's own vibration into it.
                address, total = self._force_totals[part]
                axial = -(total[0] / total[1] if total[1] else float(d.sensordata[address + 2]))
                total[0] = total[1] = 0.0
                if info.kind == "load_cell":
                    value = axial + self.rng.normal(0.0, info.params["noise_n"])
                    out[part] = round(float(np.clip(value, -info.params["range_n"], info.params["range_n"])), 4)
                else:
                    if "tare" not in state:
                        state["tare"] = axial
                    grams = -(axial - state["tare"]) / GRAVITY_M_S2 * 1000.0 + self.rng.normal(0.0, info.params["noise_g"])
                    step = info.params["resolution_g"]
                    out[part] = float(np.clip(round(grams / step) * step, -info.params["range_g"], info.params["range_g"]))
            elif info.kind == "distance":
                low, high = info.params["range"]
                geom = np.zeros(1, dtype=np.int32)
                hit = mujoco.mj_ray(m, d, pos, rot[:, 2], self.ray_groups, 1, int(m.site_bodyid[site]), geom)
                value = high if hit < 0 or hit > high else max(hit, low) + self.rng.normal(0.0, info.params["noise_m"])
                out[part] = round(float(value), 4)
            elif info.kind == "bumper":
                out[part] = 1 if state.get("pressed") else 0
            elif info.kind == "lidar":
                if "scan" not in state or self.time - state["t"] >= 1.0 / info.params["rate_hz"] - 1e-9:
                    count = int(info.params["rays"])
                    low, high = info.params["range"]
                    angles = np.arange(count) * (2.0 * math.pi / count)
                    directions = np.outer(np.cos(angles), rot[:, 0]) + np.outer(np.sin(angles), rot[:, 1])
                    hits = self._cast(pos, directions, int(m.site_bodyid[site]))
                    noisy = hits + self.rng.normal(0.0, info.params["noise_m"], count)
                    seen = (hits >= low) & (hits <= high)
                    state["scan"], state["t"] = [round(float(v), 4) if ok else 0.0 for v, ok in zip(noisy, seen)], self.time
                out[part] = {"t": round(state["t"], 3), "angle_step_deg": 360.0 / info.params["rays"], "ranges": state["scan"]}
            elif info.kind == "depth_camera":
                columns, rows = int(info.params["columns"]), int(info.params["rows"])
                if "image" not in state or self.time - state["t"] >= 1.0 / info.params["rate_hz"] - 1e-9:
                    low, high = info.params["range"]
                    # pixel centres; the site's x axis is "down" in the image, minus its y axis is "right"
                    across = (np.arange(columns) + 0.5) / columns * 2.0 - 1.0
                    down = (np.arange(rows) + 0.5) / rows * 2.0 - 1.0
                    u, v = np.meshgrid(across * math.tan(info.params["half_angle_h"]), down * math.tan(info.params["half_angle_v"]))
                    rays = rot[:, 2][None, :] - u.reshape(-1, 1) * rot[:, 1][None, :] + v.reshape(-1, 1) * rot[:, 0][None, :]
                    lengths = np.linalg.norm(rays, axis=1)
                    hits = self._cast(pos, rays / lengths[:, None], int(m.site_bodyid[site]))
                    depth = hits / lengths  # distance along the view axis, as a depth camera reports it
                    sigma = info.params["noise_m"] + info.params["noise_per_m2"] * depth**2
                    noisy = depth + self.rng.normal(0.0, 1.0, depth.shape) * sigma
                    seen = (hits >= 0) & (depth >= low) & (depth <= high)
                    image = np.where(seen, np.round(noisy, 4), 0.0).reshape(rows, columns)
                    state["image"], state["t"] = image.tolist(), self.time
                out[part] = {"t": round(state["t"], 3), "columns": columns, "rows": rows, "depth": state["image"]}
            elif info.kind == "imu":
                # Turn rate and velocity of the unit itself; acceleration is the change of its velocity since the
                # last reading, with gravity as an accelerometer feels it (9.81 along "up" at rest).
                local, world = np.zeros(6), np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, site, local, 1)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, site, world, 0)
                elapsed = d.time - state.get("t_v", d.time)
                change = (world[3:] - state["v"]) / elapsed if elapsed > 1e-9 else np.zeros(3)
                state["v"], state["t_v"] = world[3:].copy(), d.time
                accel = rot.T @ (change - m.opt.gravity) + self.rng.normal(0.0, info.params["accel_noise"], 3)
                gyro = local[:3] + self.rng.normal(0.0, info.params["gyro_noise"], 3)
                up = rot.T @ np.array([0.0, 0.0, 1.0]) + self.rng.normal(0.0, 0.004, 3)
                up /= np.linalg.norm(up)
                out[part] = {
                    "accel": [round(float(v), 3) for v in np.clip(accel, -info.params["accel_range"], info.params["accel_range"])],
                    "gyro": [round(float(v), 4) for v in np.clip(gyro, -info.params["gyro_range"], info.params["gyro_range"])],
                    "up": [round(float(v), 4) for v in up],
                    "tilt_deg": round(math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0)))), 2),
                }
            elif info.kind == "level":
                low, high = info.params["range"]
                geom = np.zeros(1, dtype=np.int32)
                own = int(m.site_bodyid[site])
                hit = mujoco.mj_ray(m, d, pos, rot[:, 2], self.surface_groups, 1, own, geom)
                for k in self.dish_ids:  # the floor of each dish, and the agar on it, are surfaces too
                    surface = self._ray_into_dish(pos, rot[:, 2], k)
                    if surface >= 0 and (hit < 0 or surface < hit):
                        hit = surface
                value = high if hit < 0 or hit > high else max(hit, low) + self.rng.normal(0.0, info.params["noise_m"])
                out[part] = round(float(value), 5)
            elif info.kind == "tactile":
                _, total = self._pad_totals[part]
                mean = total[0] / total[1] if total[1] else 0.0
                total[0] = total[1] = 0.0
                value = mean + self.rng.normal(0.0, info.params["noise_n"]) if mean > 0 else abs(self.rng.normal(0.0, info.params["noise_n"]))
                out[part] = round(float(np.clip(value, 0.0, info.params["range_n"])), 3)
            elif info.kind == "force_torque":
                force_at, torque_at, total, count = self._wrench_totals[part]
                if count[0]:
                    wrench = -total / count[0]
                else:
                    wrench = -np.concatenate([d.sensordata[force_at : force_at + 3], d.sensordata[torque_at : torque_at + 3]])
                total[:] = 0.0
                count[0] = 0.0
                force = wrench[:3] + self.rng.normal(0.0, info.params["noise_n"], 3)
                torque = wrench[3:] + self.rng.normal(0.0, info.params["noise_nm"], 3)
                out[part] = {
                    "force": [round(float(v), 3) for v in np.clip(force, -info.params["range_n"], info.params["range_n"])],
                    "torque": [round(float(v), 4) for v in np.clip(torque, -info.params["range_nm"], info.params["range_nm"])],
                }
        return out

    def _ray_into_dish(self, origin: np.ndarray, direction: np.ndarray, k: int) -> float:
        """Distance along a ray to what it meets inside dish k: the top of the agar where there is agar, the
        floor elsewhere. -1 if the ray does not come down inside the dish."""
        d = self.data
        dish = self.scene.spec.dish
        body = self.base_body[k]
        frame, centre = d.xmat[body].reshape(3, 3), d.xpos[body]
        start, along = frame.T @ (origin - centre), frame.T @ direction  # in the dish's own frame
        if along[2] > -1e-6 or start[2] < dish.base_floor_m:
            return -1.0  # the inside of a dish is seen from above only
        index = self.dish_ids.index(k)
        volume = float(self.liquid.dish_volume[0, index]) if self.liquid is not None else 0.0
        if volume >= 0.05 * ML:
            travelled = (dish.base_floor_m + volume / dish.inner_area_m2 - start[2]) / along[2]
            point = start + travelled * along
            if travelled > 0 and math.hypot(point[0], point[1]) <= dish.inner_radius_m * max(0.05, math.sqrt(float(self.liquid.coverage[0, index]))):
                return float(travelled)
        travelled = (dish.base_floor_m - start[2]) / along[2]
        point = start + travelled * along
        return float(travelled) if math.hypot(point[0], point[1]) <= dish.inner_radius_m else -1.0

    def _add_pad_forces(self) -> None:
        m, d = self.model, self.data
        pressed = {part: 0.0 for part in self._pad_totals}
        wrench = np.zeros(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            for part, (geoms, _) in self._pad_totals.items():
                if contact.geom1 in geoms or contact.geom2 in geoms:
                    mujoco.mj_contactForce(m, d, i, wrench)
                    pressed[part] += max(float(wrench[0]), 0.0)
        for part, (_, total) in self._pad_totals.items():
            total[0] += pressed[part]
            total[1] += 1.0

    def _cast(self, origin: np.ndarray, directions: np.ndarray, own_body: int) -> np.ndarray:
        """Distance to the nearest surface along each unit direction, -1 where a ray meets nothing."""
        m, d = self.model, self.data
        geom = np.zeros(1, dtype=np.int32)
        return np.array([mujoco.mj_ray(m, d, origin, direction, self.ray_groups, 1, own_body, geom) for direction in np.ascontiguousarray(directions, dtype=float)])

    def _observe(self) -> dict:
        return {
            "t": round(self.time, 4),
            "joints": Readings({drive["info"].part: self._encoder(drive) for drive in self.drives}, "joints", "Only actuated parts have an encoder reading; a sensor is read from obs[\"sensors\"]."),
            "sensors": Readings(self._read_sensors(), "sensors", "A sensor is read only if it is a part of the design: add one (python -m robot_builder kit lists them with what each reads) and use its part id."),
        }

    # -- contacts and rules ------------------------------------------------------------------------

    def _scan_contacts(self) -> None:
        m, d = self.model, self.data
        self.robot_touch = set()
        bumper_geoms = {m.geom(g).id: part for part, info in self.compiled.sensors.items() if info.kind == "bumper" for g in info.geoms}
        pressed = set()
        force = np.zeros(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            if contact.efc_address < 0:
                continue
            g1, g2 = contact.geom1, contact.geom2
            a, b = self.geom_owner[g1], self.geom_owner[g2]
            if g1 in bumper_geoms or g2 in bumper_geoms:
                pressed.add(bumper_geoms.get(g1) or bumper_geoms.get(g2))
            if (a[0] == "robot") == (b[0] == "robot"):
                # labware against world or labware: only flasks can break
                if "flask" in (a[0], b[0]):
                    mujoco.mj_contactForce(m, d, i, force)
                    if force[0] > BREAK_FORCE_N:
                        self._break(a[1] if a[0] == "flask" else b[1], force[0])
                continue
            other = b if a[0] == "robot" else a
            if other[0] == "world":
                continue
            self.robot_touch.add(other)
            mujoco.mj_contactForce(m, d, i, force)
            if other[0] in ("base", "lid") and force[0] > CRUSH_FORCE_N and other not in self.crushed:
                self.crushed.add(other)
                name = labware.base_name(other[1]) if other[0] == "base" else labware.lid_name(other[1])
                self.events.append({"t": round(self.time, 2), "event": "crushed", "detail": f"{name} took {force[0]:.0f} N from the robot (limit {CRUSH_FORCE_N:g} N)"})
            if other[0] == "flask" and force[0] > BREAK_FORCE_N:
                self._break(other[1], force[0])
        for cup in self.cups:
            if cup["sealed"] is not None:
                self.robot_touch.add(self._owner_of_face(cup["sealed"]))
        for part in self.sensor_state:
            if part in bumper_geoms.values():
                self.sensor_state[part]["pressed"] = part in pressed
        for part in pressed:
            self.sensor_state.setdefault(part, {})["pressed"] = True

    def _break(self, name: str, force: float) -> None:
        if name not in self.broken:
            self.broken.add(name)
            self.events.append({"t": round(self.time, 2), "event": "broken", "detail": f"{name} took {force:.0f} N (limit {BREAK_FORCE_N:g} N)"})

    # -- labware state helpers (ground truth, for tasks and feedback) --------------------------------

    def pos(self, body: int) -> np.ndarray:
        return self.data.xpos[body].copy()

    def up(self, body: int) -> np.ndarray:
        return self.data.xmat[body].reshape(3, 3)[:, 2].copy()

    def tilt_deg(self, body: int) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, float(self.up(body)[2])))))

    def speed(self, body: int) -> float:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        return float(np.linalg.norm(velocity[3:]))

    def lid_seated(self, k: int) -> bool:
        dish = self.scene.spec.dish
        base_rot = self.data.xmat[self.base_body[k]].reshape(3, 3)
        offset = base_rot.T @ (self.pos(self.lid_body[k]) - self.pos(self.base_body[k]))
        return bool(math.hypot(offset[0], offset[1]) <= LID_SEAT_RADIAL_M and abs(offset[2] - dish.lid_seat_offset_m) <= LID_SEAT_VERTICAL_M)

    def touching(self, kind: str, key) -> bool:
        return (kind, key) in self.robot_touch

    # -- liquid ------------------------------------------------------------------------------------

    def _scene_state(self):
        from wetlab_arena.physics.liquid_sim import SceneState

        torch, d = self._torch, self.data

        def pose(body, default):
            if body < 0:
                return default, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            return d.xpos[body].tolist(), _xyzw(d.xquat[body]), velocity[3:].tolist()

        flask = pose(self.flask_body, [9.0, 9.0, 0.0])
        additive = pose(self.additive_body, [9.0, 8.0, 0.0])
        bases = [pose(self.base_body[k], None) for k in self.dish_ids]
        lids = [pose(self.lid_body[k], None) for k in self.dish_ids]
        # The liquid model carries every plate of the protocol, and a protocol has at least one. A plate with no
        # dish in this scene (t4_carry has none) stands closed and far off the bench, like the flask, the small
        # vessel and the lamp of a scene without them. Left out, the dish tensors would have no pose axis at all.
        for spare in range(self.liquid.num_plates - len(self.dish_ids)):
            parked = [9.0 + 0.2 * spare, 6.0, 0.0]
            bases.append(pose(-1, parked))
            lids.append(pose(-1, [parked[0], parked[1], self.scene.spec.dish.lid_seat_offset_m]))
        lamp = self.scene.layout.lamp_xy or (9.0, 7.0)
        tensor = lambda value: torch.tensor(value, dtype=torch.float32)  # noqa: E731
        return SceneState(
            flask_pos=tensor([flask[0]]),
            flask_quat=tensor([flask[1]]),
            flask_lin_vel=tensor([flask[2]]),
            additive_pos=tensor([additive[0]]),
            additive_quat=tensor([additive[1]]),
            base_pos=tensor([[b[0] for b in bases]]),
            base_quat=tensor([[b[1] for b in bases]]),
            base_lin_vel=tensor([[b[2] for b in bases]]),
            lid_pos=tensor([[b[0] for b in lids]]),
            lid_quat=tensor([[b[1] for b in lids]]),
            flame_pos=tensor([[lamp[0], lamp[1], labware.LAMP_HEIGHT_M]]),
            bench_z=tensor([0.0]),
        )

    def _write_contents(self, body: int, inertia) -> None:
        """Set what a vessel holds. Only the contents body changes; see ``labware._contents_body``."""
        mass, com, ixx, izz = inertia
        self.model.body_mass[body] = mass
        self.model.body_pos[body] = (0.0, 0.0, com)
        self.model.body_inertia[body] = (ixx, ixx, izz)

    def _step_liquid(self) -> None:
        state = self._scene_state()
        self.liquid.advance(self._previous_state, state, CONTROL_DT)
        self._previous_state = state
        m = self.model
        spec = self.scene.spec
        flask_ml = float(self.liquid.flask_volume[0]) / ML
        if self.flask_body >= 0 and (self._flask_mass_written is None or abs(flask_ml - self._flask_mass_written) > 0.2):
            self._write_contents(self.flask_contents, labware.flask_contents_inertia(spec.flask, flask_ml))
            self._flask_mass_written = flask_ml
        for index, k in enumerate(self.dish_ids):
            dish_ml = float(self.liquid.dish_volume[0, index]) / ML
            if abs(dish_ml - self._base_mass_written.get(k, 0.0)) > 0.1:
                self._write_contents(self.base_contents[k], labware.dish_contents_inertia(spec.dish, dish_ml))
                self._base_mass_written[k] = dish_ml
                depth = max(dish_ml * ML / spec.dish.inner_area_m2, 0.0002)
                coverage = float(self.liquid.coverage[0, index])
                geom = self.agar_geom[k]
                m.geom_size[geom] = (spec.dish.inner_radius_m * max(0.05, math.sqrt(coverage)), depth / 2, 0.0)
                m.geom_pos[geom] = (0.0, 0.0, spec.dish.base_floor_m + depth / 2)

    # -- the loop ----------------------------------------------------------------------------------

    def _physics(self, steps: int) -> bool:
        for _ in range(steps):
            self._advance_setpoints()
            mujoco.mj_step(self.model, self.data)
            for address, total in self._force_totals.values():
                total[0] += self.data.sensordata[address + 2]
                total[1] += 1.0
            for force_at, torque_at, total, count in self._wrench_totals.values():
                total[:3] += self.data.sensordata[force_at : force_at + 3]
                total[3:] += self.data.sensordata[torque_at : torque_at + 3]
                count[0] += 1.0
            if self._pad_totals:
                self._add_pad_forces()
            if self.cups:
                self._update_seals()
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(self.data.qpos)):
            return False
        return True

    def run(self) -> Result:
        result, task = self.result, self.task
        steps = round(CONTROL_DT / TIMESTEP)
        issues = self.start_issues()
        result.issues = issues
        if any(i.severity == "error" for i in issues):
            result.ended = "invalid_design"
            return result
        # Let the labware settle with the robot holding its start pose; the controller does not run yet.
        labware_start = {b: self.pos(b) for b in [*self.base_body.values(), *self.lid_body.values()] + [x for x in (self.flask_body, self.additive_body) if x >= 0]}
        if not self._physics(round(SETTLE_S / TIMESTEP)):
            result.ended = "physics_unstable"
            result.issues.append(Issue("physics", "", "the simulation became unstable while the robot was only holding its start pose"))
            return result
        moved = [self.model.body(b).name for b, start in labware_start.items() if np.linalg.norm(self.pos(b) - start) > 0.004]
        if moved:
            result.ended = "invalid_design"
            result.issues.append(Issue("physics", "", f"the robot disturbs the labware before the task starts: {', '.join(moved)} moved"))
            return result
        self._scan_contacts()
        self._read_sensors()  # tare
        info = {"dt": CONTROL_DT, "task": {"id": task.id, "time_limit_s": task.time_limit_s, **self.scene.nominal}, "robot": describe(self.design)}
        ended = "time_limit"
        task.begin(self)
        try:
            if self.controller is not None:
                self.controller.setup(info)
            next_trace = 0.0
            total = round(task.time_limit_s / CONTROL_DT)
            for step_index in range(total):
                self.time = step_index * CONTROL_DT
                commands = self.controller.step(self._observe()) if self.controller is not None else {}
                self._apply_commands(commands)
                if not self._physics(steps):
                    ended = "physics_unstable"
                    self.events.append({"t": round(self.time, 2), "event": "physics_unstable", "detail": "the simulation diverged; the episode stops and is scored as it stands"})
                    break
                self.time = (step_index + 1) * CONTROL_DT
                self._scan_contacts()
                if self.liquid is not None:
                    self._step_liquid()
                task.update(self)
                if self.time >= next_trace - 1e-9:
                    result.trace.append(self._trace_row())
                    next_trace += 1.0
                if self.recorder is not None:
                    self.recorder.capture(self)
                if commands.get("done"):
                    ended = "controller_done"
                    break
                if self.controller is not None and self.controller.seconds > CONTROLLER_GRACE_S + CONTROLLER_SECONDS_PER_SIM_SECOND * self.time:
                    ended = "controller_too_slow"
                    self.events.append({"t": round(self.time, 2), "event": "controller_too_slow", "detail": f"the controller has used {self.controller.seconds:.1f} s of wall-clock time"})
                    break
                if any(self.data.xpos[self.model.geom_bodyid[g]][2] < -0.3 for g in self.robot_geoms[:: max(1, len(self.robot_geoms) // 8)]):
                    ended = "robot_fell_off_bench"
                    self.events.append({"t": round(self.time, 2), "event": "robot_fell_off_bench", "detail": "part of the robot dropped below the bench"})
                    break
        except ControllerError as error:
            ended = "controller_error"
            self.events.append({"t": round(self.time, 2), "event": "controller_error", "detail": str(error)})
        except Exception as error:  # noqa: BLE001 - a contestant's controller may raise anything
            ended = "controller_error"
            self.events.append({"t": round(self.time, 2), "event": "controller_error", "detail": describe_error(error)})
        score = task.finish(self)
        result.score, result.success = float(score["score"]), bool(score["success"])
        result.components, result.metrics = score.get("components", {}), score.get("metrics", {})
        result.ended, result.events = ended, self.events
        result.sim_seconds = self.time
        result.controller_seconds = self.controller.seconds if self.controller is not None else 0.0
        return result

    def _trace_row(self) -> dict:
        row = {"t": round(self.time, 2), "joints": {}, "objects": {}}
        for drive in self.drives:
            info = drive["info"]
            if info.kind == "suction":
                cup = next(c for c in self.cups if c["drive"] is drive)
                row["joints"][info.part] = {"cmd": drive["target"], "holding": self.faces[cup["sealed"]]["body"] if cup["sealed"] is not None else None}
            else:
                row["joints"][info.part] = {"cmd": round(float(drive["target"]), 4), "at": round(self._encoder(drive), 4)}
        for k in self.dish_ids:
            row["objects"][labware.base_name(k)] = [round(float(v), 3) for v in self.pos(self.base_body[k])]
            row["objects"][labware.lid_name(k)] = [round(float(v), 3) for v in self.pos(self.lid_body[k])]
        for name, body in (("flask", self.flask_body), ("additive_vessel", self.additive_body)):
            if body >= 0:
                row["objects"][name] = [round(float(v), 3) for v in self.pos(body)] + [round(self.tilt_deg(body), 1)]
        if self.liquid is not None:
            row["liquid"] = {
                "flask_ml": round(float(self.liquid.flask_volume[0]) / ML, 1),
                "dish_ml": [round(float(v) / ML, 1) for v in self.liquid.dish_volume[0, : len(self.dish_ids)]],
                "spilled_ml": round(float(self.liquid.total_spill[0]) / ML, 1),
            }
        return row
