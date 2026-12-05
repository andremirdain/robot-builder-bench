"""The parts kit: every part a design may use, with its geometry, ports, physics and price.

Design rules of the kit (they are what makes it different from a brick set or free-form MJCF):

1. **No decorative numbers.** Every figure in the catalogue changes the simulation or the score:
   mass loads the joints, torque and speed limits are enforced, resolution quantises commands and
   encoder readings, friction decides grasps, price is charged against the task budget.
2. **Parametric where real parts are cut to size** (beam length, plate size, rail travel, finger
   length, printed shapes) and **discrete where real parts come in classes** (motors, grippers).
3. **One mating rule.** Every connection is "a port of the child onto a port of the parent".
   A port is a frame: origin on the mounting face, +Z the outward normal, +X a reference
   direction. The child port is placed on the parent port with the normals opposed, then turned
   by ``roll`` about the parent port's normal. A part attached by its ``base`` port therefore
   grows out of the parent port along its own +Z, with its +X on the parent port's +X at roll 0.
4. **Sensing is bought.** A controller sees its own actuator encoders and nothing else unless the
   design includes a sensor.
5. **Custom parts are allowed and priced.** ``printed`` takes a handful of primitives, so a model
   can invent a fork, a cradle or a funnel instead of choosing from a list.

All lengths are metres, masses kilograms, forces newtons, torques newton-metres, angles in the
catalogue radians (designs give ``roll``, ``yaw`` and ``euler`` in degrees). Prices are notional
US dollars: ordered like real components, not quotes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from robot_builder import shapes as free
from robot_builder import transforms as tf

KIT_VERSION = "0.5"  # 0.5: the caster is 1 mm shorter than the drive wheel (the wheels keep their grip); 0.4: joint modules, arm links, columns; 0.3: lidar, depth camera, inertial unit, force/torque, liquid level and tactile finger; 0.2: printed parts of any shape
KIT_CHANGES = {
    # version: what changed for a design or a controller written against the version before
    "0.5": "A caster is 69 mm tall, 1 mm shorter than a drive wheel (it was 70 mm): on two wheels and two casters the wheels now keep their grip and the machine moves at wheel radius x wheel speed. Design files are unchanged; a wheeled machine drives faster than under 0.4. Result files record the kit version and hashes of the design and the controller. A joint module wider than the seat or flange it is bolted to draws a warning.",
    "0.4": "Robot joint modules (joint_s, joint_m, joint_l, joint_xl), arm links and columns.",
    "0.3": "Lidar, depth camera, inertial unit, force/torque sensor, liquid level sensor and tactile finger.",
    "0.2": "Printed parts of any shape.",
}

# -- materials -------------------------------------------------------------------------------------

MATERIALS = {
    # name: (rgba, sliding friction)
    "aluminium": ((0.78, 0.80, 0.83, 1.0), 0.40),
    "steel": ((0.55, 0.57, 0.60, 1.0), 0.40),
    "housing": ((0.13, 0.14, 0.16, 1.0), 0.35),
    "rubber": ((0.10, 0.10, 0.10, 1.0), 1.00),
    "pla": ((0.95, 0.55, 0.15, 1.0), 0.40),
    "tpu": ((0.20, 0.55, 0.85, 1.0), 1.00),
    "sensor": ((0.10, 0.45, 0.25, 1.0), 0.35),
    "wheel": ((0.08, 0.08, 0.08, 1.0), 1.00),
    "glide": ((0.92, 0.92, 0.90, 1.0), 0.05),
}

PRINT_MATERIALS = {
    # name: (density of the printed part including infill [kg/m^3], price per cm^3 [$])
    "pla": (450.0, 0.12),
    "tpu": (600.0, 0.20),
}


# -- building blocks -------------------------------------------------------------------------------


@dataclass(frozen=True)
class GeomSpec:
    """One convex solid. ``size``: box = full extents (x, y, z); cylinder = (radius, length) along
    its local Z; sphere = (radius,); hull = (radius of the sphere about its own origin that holds
    it,), with ``points`` the corners whose convex hull it is, in its own frame."""

    shape: str
    size: tuple
    pos: tuple = (0.0, 0.0, 0.0)
    euler: tuple = (0.0, 0.0, 0.0)  # degrees, intrinsic x-y-z
    group: str = "body"
    material: str = "aluminium"
    tag: str = ""  # "cup", "bumper": geometry with a function
    points: tuple = ()  # hull only
    source: int = -1  # printed parts: which entry of "shapes" this piece was cut from

    @property
    def volume(self) -> float:
        if self.shape == "box":
            return self.size[0] * self.size[1] * self.size[2]
        if self.shape == "cylinder":
            return math.pi * self.size[0] ** 2 * self.size[1]
        if self.shape == "sphere":
            return 4.0 / 3.0 * math.pi * self.size[0] ** 3
        if self.shape == "hull":
            return free.hull_volume(self.points)
        raise ValueError(self.shape)


@dataclass(frozen=True)
class PortSpec:
    name: str
    group: str
    pos: tuple
    z: tuple  # outward normal
    x: tuple  # reference direction for roll and for the first offset coordinate
    span: tuple = (0.0, 0.0)  # half-extents along port x and y within which ``offset`` may move the mate
    multi: bool = False  # more than one child may attach
    doc: str = ""
    fits: int = 0  # diameter [mm] of a round arm-family face (joint module, link seat, column flange); 0 = any part bolts here


@dataclass(frozen=True)
class JointSpec:
    """A joint between two groups of one part. ``q`` moves ``child`` relative to ``parent`` along or
    about ``axis``; this stays true whichever side of the part is mounted."""

    name: str  # "" for a part's only joint
    kind: str  # "revolute" | "prismatic" | "fixed"
    parent: str
    child: str
    axis: tuple = (0.0, 0.0, 1.0)
    anchor: tuple = (0.0, 0.0, 0.0)
    limits: tuple | None = None
    armature: float = 0.0
    damping: float = 0.0
    frictionloss: float = 0.0
    stiffness: float = 0.0
    springref: float = 0.0


@dataclass(frozen=True)
class ActuatorSpec:
    """How a part is driven. One command per actuated part.

    kind "position": command = joint position [rad or m]. kind "velocity": command = joint speed
    [rad/s]. kind "gripper": command = gap between the jaw ports [m]. kind "suction": command 0 or 1.
    """

    kind: str
    joints: tuple = ()  # joint names within the part
    force: float = 0.0  # stall torque [N m] or force [N]; holding force for suction
    speed: float = 0.0  # no-load speed [rad/s or m/s]; for a gripper, of the gap
    resolution: float = 0.0  # command and encoder quantum [rad or m]
    command: tuple = (0.0, 0.0)  # allowed command range
    stiffness_error: float = 0.0  # position error at which the drive reaches full force
    accel: float = 0.0  # the drive's motion profile accelerates no harder than this [rad/s^2 or m/s^2]


@dataclass(frozen=True)
class SensorSpec:
    kind: str  # "camera" | "load_cell" | "scale" | "distance" | "bumper" | "lidar" | "depth_camera" | "imu" | "force_torque" | "level" | "tactile"
    group: str
    pos: tuple = (0.0, 0.0, 0.0)
    z: tuple = (0.0, 0.0, 1.0)  # sensing axis
    x: tuple = (1.0, 0.0, 0.0)
    params: dict = field(default_factory=dict)


@dataclass
class PartBuild:
    """A part type instantiated with parameters."""

    type: str
    groups: dict  # group name -> mass [kg]
    geoms: list
    ports: list
    joints: list = field(default_factory=list)
    actuator: ActuatorSpec | None = None
    sensor: SensorSpec | None = None
    cost: float = 0.0
    root: str = ""  # "" = cannot be a root; "fixed" = bolted to the bench; "free" = rests on the bench

    @property
    def mass(self) -> float:
        return sum(self.groups.values())

    def port(self, name: str) -> PortSpec | None:
        return next((p for p in self.ports if p.name == name), None)


@dataclass(frozen=True)
class Param:
    kind: str  # "float" | "floats" | "choice" | "shapes" | "ports"
    low: float = 0.0
    high: float = 0.0
    default: object = None
    count: int = 1
    choices: tuple = ()
    doc: str = ""


@dataclass(frozen=True)
class PartType:
    name: str
    family: str
    summary: str
    params: dict
    build: Callable[..., PartBuild]
    notes: str = ""


class KitError(ValueError):
    """A part was requested with parameters the kit does not offer."""


# -- structure -------------------------------------------------------------------------------------

BEAM_SECTION_M = 0.020
PLATE_THICKNESS_M = 0.005
CHASSIS_THICKNESS_M = 0.006
ALUMINIUM_KG_M3 = 2700.0
PLATE_PRICE = (4.0, 300.0)  # a cut [$], per square metre [$]
CHASSIS_PRICE = (8.0, 300.0)
STAGE_PRICE = (80.0, 260.0)  # drive, ends and carriage [$], per metre of travel [$]
STAGE_MASS = (0.35, 1.1, 0.15)  # rail ends and drive [kg], rail per metre of travel [kg/m], carriage [kg]
PRINT_BASE_PRICE = 2.0  # a print job [$], before material


def _base_port(group: str = "body", span=(0.0, 0.0), multi: bool = False) -> PortSpec:
    return PortSpec("base", group, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), span, multi, "underside, at the part origin")


def build_base_plate() -> PartBuild:
    size, t = 0.12, 0.008
    return PartBuild(
        "base_plate",
        {"body": 0.90},
        [GeomSpec("box", (size, size, t), (0, 0, t / 2), material="steel")],
        [
            _base_port(),
            PortSpec("top", "body", (0, 0, t), (0, 0, 1), (1, 0, 0), (0.05, 0.05), True, "top face"),
        ],
        cost=20.0,
        root="fixed",
    )


def build_chassis(size=(0.16, 0.12)) -> PartBuild:
    lx, ly = size
    t = CHASSIS_THICKNESS_M
    return PartBuild(
        "chassis",
        {"body": lx * ly * t * ALUMINIUM_KG_M3},
        [GeomSpec("box", (lx, ly, t), (0, 0, t / 2))],
        [
            PortSpec("top", "body", (0, 0, t), (0, 0, 1), (1, 0, 0), (lx / 2, ly / 2), True, "top face"),
            PortSpec("under", "body", (0, 0, 0), (0, 0, -1), (1, 0, 0), (lx / 2, ly / 2), True, "underside; parts attached here point down"),
        ],
        cost=CHASSIS_PRICE[0] + CHASSIS_PRICE[1] * lx * ly,
        root="free",
    )


BEAM_SECTIONS = {
    # side of the square section [mm]: mass per metre [kg], price of a cut and per metre [$], and what
    # the section resists with: metal area [m^2], second moment of area about either face axis
    # [m^4], torsion constant [m^4]. Bending values are typical of catalogue T-slot profiles of this
    # size and weight. The 40 mm torsion constant lies between a catalogue's light and standard 40 mm
    # profile; the 20 and 30 mm ones are estimated with the same ratio to the bending value (open
    # slotted sections are weak in torsion).
    20: {"kg_per_m": 0.50, "cut": 3.0, "per_m": 20.0, "area": 1.85e-4, "inertia": 0.70e-8, "torsion": 0.10e-8},
    30: {"kg_per_m": 0.90, "cut": 4.0, "per_m": 32.0, "area": 3.33e-4, "inertia": 2.80e-8, "torsion": 0.42e-8},
    40: {"kg_per_m": 1.60, "cut": 5.0, "per_m": 48.0, "area": 5.93e-4, "inertia": 10.0e-8, "torsion": 1.5e-8},
}
# What the structural check in verify.py takes the materials to be.
STRUCTURAL = {
    "aluminium": {"youngs": 69e9, "shear": 26e9, "yield": 145e6},  # 6063-T5 extrusion
    "steel": {"youngs": 200e9, "shear": 77e9, "yield": 250e6},
    "pla": {"youngs": 2.3e9, "shear": 0.9e9, "yield": 30e6},  # printed, loaded across its layers
    "tpu": {"youngs": 0.03e9, "shear": 0.01e9, "yield": 8e6},
}


def build_beam(length: float = 0.2, section: float = 20) -> PartBuild:
    spec = BEAM_SECTIONS[int(section)]
    per_metre, cut, price = spec["kg_per_m"], spec["cut"], spec["per_m"]
    s, half = int(section) / 1000.0, int(section) / 2000.0
    sides = [
        PortSpec(name, "body", (nx * half, ny * half, length / 2), (nx, ny, 0), (0, 0, 1), (length / 2, 0.0), True, f"side face {name}; offset slides along the beam")
        for name, nx, ny in (("+x", 1, 0), ("-x", -1, 0), ("+y", 0, 1), ("-y", 0, -1))
    ]
    return PartBuild(
        "beam",
        {"body": per_metre * length},
        [GeomSpec("box", (s, s, length), (0, 0, length / 2))],
        [_base_port(), PortSpec("end", "body", (0, 0, length), (0, 0, 1), (1, 0, 0), doc="far end face"), *sides],
        cost=cut + price * length,
    )


def build_plate(size=(0.10, 0.10)) -> PartBuild:
    lx, ly = size
    t = PLATE_THICKNESS_M
    edges = [
        PortSpec(name, "body", (nx * lx / 2, ny * ly / 2, t / 2), (nx, ny, 0), (0, 1, 0) if nx else (1, 0, 0), ((ly if nx else lx) / 2, 0.0), True, f"edge face {name}; offset slides along the edge")
        for name, nx, ny in (("+x", 1, 0), ("-x", -1, 0), ("+y", 0, 1), ("-y", 0, -1))
    ]
    return PartBuild(
        "plate",
        {"body": lx * ly * t * ALUMINIUM_KG_M3},
        [GeomSpec("box", (lx, ly, t), (0, 0, t / 2))],
        [
            _base_port(span=(lx / 2, ly / 2), multi=True),
            PortSpec("top", "body", (0, 0, t), (0, 0, 1), (1, 0, 0), (lx / 2, ly / 2), True, "top face"),
            *edges,
        ],
        cost=PLATE_PRICE[0] + PLATE_PRICE[1] * lx * ly,
    )


PRINT_REACH_M = 0.20  # every shape of a printed part must lie within this distance of its origin
PRINT_MAX_SHAPES = 16
PRINT_MAX_PORTS = 6
PRINT_MAX_POINTS = 32  # corners of one hull, of one outline, of one profile
PRINT_MAX_PIECES = 96  # convex pieces one printed part may be cut into for collisions
PRINT_MIN_WALL_M = 0.0015
PRINT_SHAPES = ("box", "cylinder", "sphere", "hull", "extrude", "revolve")


def _points(value, width: int, low: int, what: str) -> list:
    if not isinstance(value, (list, tuple)) or not low <= len(value) <= PRINT_MAX_POINTS:
        raise KitError(f"{what} must be a list of {low} to {PRINT_MAX_POINTS} points")
    return [_vector(point, width, what) for point in value]


def _free_form(shape: dict, what: str) -> list:
    """The convex pieces (lists of corner points, in the shape's own frame) of a hull, an extruded
    outline or a turned profile."""
    kind = shape["type"]
    if kind == "hull":
        cloud = _points(shape.get("points"), 3, 4, f"{what} points")
        if free.hull_width(cloud) < PRINT_MIN_WALL_M:
            raise KitError(f"{what} is thinner than 1.5 mm, which does not print")
        return [cloud]
    if kind == "extrude":
        height = _number(shape.get("height"), f"{what} height")
        pieces, _, outline = free.extrusion(_points(shape.get("outline"), 2, 3, f"{what} outline"), height)
        if height < PRINT_MIN_WALL_M or free.outline_thickness(outline) < PRINT_MIN_WALL_M / 2:
            raise KitError(f"{what} is thinner than 1.5 mm, which does not print")
        return pieces
    angle = _number(shape.get("angle", 360.0), f"{what} angle")
    if not 30.0 <= angle <= 360.0:
        raise KitError(f"{what} angle must be 30 to 360 degrees, got {angle:g}")
    pieces, _, profile = free.revolution(_points(shape.get("profile"), 2, 3, f"{what} profile"), angle)
    if free.outline_thickness(profile) < PRINT_MIN_WALL_M / 2:
        raise KitError(f"{what} is thinner than 1.5 mm, which does not print")
    return pieces


def build_printed(shapes=(), material: str = "pla", ports=()) -> PartBuild:
    if material not in PRINT_MATERIALS:
        raise KitError(f"printed: material must be one of {sorted(PRINT_MATERIALS)}, got {material!r}")
    if not 1 <= len(shapes) <= PRINT_MAX_SHAPES:
        raise KitError(f"printed: needs 1 to {PRINT_MAX_SHAPES} shapes, got {len(shapes)}")
    if len(ports) > PRINT_MAX_PORTS:
        raise KitError(f"printed: at most {PRINT_MAX_PORTS} extra ports")
    density, price = PRINT_MATERIALS[material]
    geoms = []
    for i, shape in enumerate(shapes):
        if not isinstance(shape, dict) or shape.get("type") not in PRINT_SHAPES:
            raise KitError(f"printed: shape {i} needs \"type\": " + " | ".join(f'"{name}"' for name in PRINT_SHAPES))
        pos = _vector(shape.get("pos", (0, 0, 0)), 3, f"printed shape {i} pos")
        euler = _vector(shape.get("euler", (0, 0, 0)), 3, f"printed shape {i} euler")
        centre = math.sqrt(sum(v * v for v in pos))
        if shape["type"] in ("hull", "extrude", "revolve"):
            try:
                pieces = _free_form(shape, f"printed shape {i}")
            except free.ShapeError as problem:
                raise KitError(f"printed shape {i}: {problem}") from None
            rotation = tf.euler_xyz_deg(euler)
            for cloud in pieces:
                corners = np.asarray(cloud, dtype=float)
                reach = float(np.linalg.norm(corners @ rotation.T + np.asarray(pos), axis=1).max())
                if reach > PRINT_REACH_M:
                    raise KitError(f"printed: shape {i} reaches {reach:.3f} m from the part origin; the limit is {PRINT_REACH_M} m")
                geoms.append(GeomSpec("hull", (float(np.linalg.norm(corners, axis=1).max()),), tuple(pos), tuple(euler), material=material, points=tuple(tuple(float(v) for v in point) for point in cloud), source=i))
            continue
        if shape["type"] == "box":
            size = _vector(shape.get("size"), 3, f"printed shape {i} size")
            reach = centre + 0.5 * math.sqrt(sum(v * v for v in size))
        elif shape["type"] == "cylinder":
            size = (_number(shape.get("radius"), f"printed shape {i} radius"), _number(shape.get("length"), f"printed shape {i} length"))
            reach = centre + math.hypot(size[0], size[1] / 2)
        else:
            size = (_number(shape.get("radius"), f"printed shape {i} radius"),)
            reach = centre + size[0]
        if min(size) < 0.0015:
            raise KitError(f"printed: shape {i} is thinner than 1.5 mm, which does not print")
        if reach > PRINT_REACH_M:
            raise KitError(f"printed: shape {i} reaches {reach:.3f} m from the part origin; the limit is {PRINT_REACH_M} m")
        geoms.append(GeomSpec(shape["type"], tuple(size), tuple(pos), tuple(euler), material=material, source=i))
    if len(geoms) > PRINT_MAX_PIECES:
        raise KitError(f"printed: these shapes cut into {len(geoms)} convex pieces; a part may have {PRINT_MAX_PIECES}. Use fewer or simpler outlines and profiles.")
    extra = []
    for i, port in enumerate(ports):
        if not isinstance(port, dict) or not isinstance(port.get("name"), str) or port["name"] == "base" or "." in port["name"]:
            raise KitError(f"printed: port {i} needs a \"name\" other than \"base\", without dots")
        z = _vector(port.get("z", (0, 0, 1)), 3, f"printed port {port['name']} z")
        x = port.get("x")
        x = _vector(x, 3, f"printed port {port['name']} x") if x is not None else ((1.0, 0.0, 0.0) if abs(z[0]) < 0.9 * math.sqrt(sum(v * v for v in z)) else (0.0, 1.0, 0.0))
        if sum(v * v for v in z) < 1e-12:
            raise KitError(f"printed: port {port['name']} has a zero normal")
        extra.append(PortSpec(port["name"], "body", _vector(port.get("pos", (0, 0, 0)), 3, f"printed port {port['name']} pos"), z, x, doc="custom port"))
    if len({p.name for p in extra}) != len(extra):
        raise KitError("printed: port names must be unique")
    volume = sum(g.volume for g in geoms)
    if volume > 1.2e-3:
        raise KitError(f"printed: {volume * 1e6:.0f} cm^3 is more than the 1200 cm^3 a part may use")
    return PartBuild("printed", {"body": max(volume * density, 0.001)}, geoms, [_base_port(), *extra], cost=PRINT_BASE_PRICE + price * volume * 1e6)


# -- rotary actuators ------------------------------------------------------------------------------

SERVO_RANGE_RAD = math.radians(150.0)

SERVOS = {
    # name: (width x, depth y, height z, mass, stall torque, speed, resolution deg, price, armature, acceleration)
    "servo_s": (0.032, 0.024, 0.040, 0.06, 1.5, 6.0, 0.29, 22.0, 0.0006, 60.0),
    "servo_m": (0.040, 0.030, 0.050, 0.13, 4.0, 5.0, 0.088, 70.0, 0.0025, 50.0),
    "servo_l": (0.050, 0.040, 0.062, 0.30, 10.0, 4.0, 0.088, 190.0, 0.010, 40.0),
    "servo_xl": (0.066, 0.054, 0.080, 0.85, 30.0, 3.0, 0.022, 480.0, 0.040, 25.0),
}


def _rotary_geometry(w: float, d: float, h: float, case_material: str):
    """Case, output disc and the L-bracket that carries the radial ``arm`` port."""
    horn_t = 0.006
    radial = math.hypot(w / 2, d / 2) + 0.006  # the bracket clears the case corners as it turns
    geoms = [
        GeomSpec("box", (w, d, h - horn_t), (0, 0, (h - horn_t) / 2), group="case", material=case_material),
        GeomSpec("cylinder", (min(w, d) * 0.45, horn_t), (0, 0, h - horn_t / 2), group="horn", material="steel"),
        GeomSpec("box", (radial + 0.004, min(w, d) * 0.7, 0.004), ((radial + 0.004) / 2, 0, h + 0.002), group="horn", material="steel"),
        GeomSpec("box", (0.004, min(w, d) * 0.7, h / 2 + 0.004), (radial + 0.002, 0, h * 0.75 + 0.002), group="horn", material="steel"),
    ]
    ports = [
        _base_port("case"),
        PortSpec("side", "case", (-w / 2, 0, h / 2), (-1, 0, 0), (0, 0, 1), doc="side of the case; mounting here lays the rotation axis parallel to the parent face (along the parent port's +X at roll 0)"),
        PortSpec("horn", "horn", (0, 0, h + 0.004), (0, 0, 1), (1, 0, 0), doc="output face; the child turns about this port's normal"),
        PortSpec("arm", "horn", (radial + 0.004, 0, h / 2), (1, 0, 0), (0, 0, 1), doc="output bracket pointing radially; the child swings like a forearm"),
    ]
    return geoms, ports


def build_servo(name: str) -> Callable[[], PartBuild]:
    w, d, h, mass, torque, speed, resolution_deg, price, armature, accel = SERVOS[name]

    def build() -> PartBuild:
        geoms, ports = _rotary_geometry(w, d, h, "housing")
        return PartBuild(
            name,
            {"case": mass * 0.85, "horn": mass * 0.15},
            geoms,
            ports,
            [JointSpec("", "revolute", "case", "horn", (0, 0, 1), (0, 0, 0), (-SERVO_RANGE_RAD, SERVO_RANGE_RAD), armature, 0.02 * torque, 0.01 * torque)],
            ActuatorSpec("position", ("",), torque, speed, math.radians(resolution_deg), (-SERVO_RANGE_RAD, SERVO_RANGE_RAD), math.radians(2.0), accel),
            cost=price,
        )

    return build


def build_turntable() -> PartBuild:
    radius, h, top_t = 0.060, 0.040, 0.008
    return PartBuild(
        "turntable",
        {"case": 0.70, "top": 0.20},
        [
            GeomSpec("cylinder", (radius, h - top_t), (0, 0, (h - top_t) / 2), group="case", material="housing"),
            GeomSpec("cylinder", (radius, top_t), (0, 0, h - top_t / 2), group="top", material="steel"),
        ],
        [_base_port("case"), PortSpec("top", "top", (0, 0, h), (0, 0, 1), (1, 0, 0), (0.04, 0.04), True, "rotating top face")],
        [JointSpec("", "revolute", "case", "top", (0, 0, 1), (0, 0, 0), None, 0.02, 0.2, 0.05)],
        ActuatorSpec("position", ("",), 8.0, 1.0, math.radians(0.05), (-1.0e3, 1.0e3), math.radians(1.0), 5.0),
        cost=150.0,
    )


def build_hinge(damping: float = 0.002, range_deg=(-170.0, 170.0), spring: float = 0.0, rest_deg: float = 0.0) -> PartBuild:
    geoms, ports = _rotary_geometry(0.030, 0.030, 0.030, "aluminium")
    low, high = (math.radians(v) for v in range_deg)
    if not low < high:
        raise KitError("hinge: range_deg must be [low, high] with low < high")
    return PartBuild(
        "hinge",
        {"case": 0.025, "horn": 0.010},
        geoms,
        ports,
        [JointSpec("", "revolute", "case", "horn", (0, 0, 1), (0, 0, 0), (low, high), 0.00002, damping, 0.0, spring, math.radians(rest_deg))],
        cost=6.0,
    )


# -- industrial arm modules: joint modules, round links, flanged columns ------------------------------

JOINT_RANGE_RAD = 2.0 * math.pi

JOINTS = {
    # name: (diameter, height along the axis, mass, peak torque, speed, resolution deg, price, armature, acceleration).
    # Integrated robot joint: frameless motor, strain-wave gear, crossed-roller output bearing, absolute
    # encoder and drive in one cast housing with a hollow shaft for the cables. Sizes and weights are
    # typical of such modules of this torque class; stiffer, more precise, heavier and dearer than a
    # servo of the same torque.
    "joint_s": (0.050, 0.054, 0.36, 5.0, 5.0, 0.02, 240.0, 0.008, 40.0),
    "joint_m": (0.064, 0.064, 0.66, 14.0, 4.0, 0.01, 460.0, 0.022, 30.0),
    "joint_l": (0.080, 0.076, 1.20, 36.0, 3.3, 0.005, 820.0, 0.057, 25.0),
    "joint_xl": (0.100, 0.090, 2.10, 80.0, 3.0, 0.005, 1350.0, 0.126, 20.0),
}
JOINT_FLANGE_M = 0.008  # thickness of the turning output flange
JOINT_BOSS_M = 0.006  # how far the side mounting boss stands out of the housing
JOINT_STIFFNESS_ERROR_RAD = math.radians(0.5)  # a strain-wave joint gives a quarter of what a servo does

ARM_SIZES = {
    # joint diameter it seats [mm]: tube outside diameter, wall, price of a cut, per metre, per cast end [$]
    50: {"tube": 0.036, "wall": 0.0025, "cut": 10.0, "per_m": 40.0, "end": 9.0},
    64: {"tube": 0.046, "wall": 0.0025, "cut": 12.0, "per_m": 55.0, "end": 14.0},
    80: {"tube": 0.058, "wall": 0.0030, "cut": 14.0, "per_m": 75.0, "end": 22.0},
    100: {"tube": 0.072, "wall": 0.0030, "cut": 16.0, "per_m": 100.0, "end": 34.0},
}
ARM_SEAT_FILL = 0.25  # a cast joint seat is this much metal of its outline
ARM_FLANGE_M = 0.008
ARM_FLANGE_FILL = 0.8  # a column's bolt flange is this much metal of its disc
ARM_SEAT_MARGIN_M = 0.008  # a seat is this much wider than the tube, flat face to flat face
TUBE_FLANGES_PRICE = 0.5  # a column's two bolt flanges cost this share of one cast end of its size


def tube_section(size: int) -> dict:
    """What the round tube of an arm size resists with, in the terms of BEAM_SECTIONS (closed
    thin-walled circle: exact formulas)."""
    spec = ARM_SIZES[int(size)]
    outer, inner = spec["tube"], spec["tube"] - 2 * spec["wall"]
    area = math.pi / 4 * (outer**2 - inner**2)
    inertia = math.pi / 64 * (outer**4 - inner**4)
    return {"kg_per_m": area * ALUMINIUM_KG_M3, "area": area, "inertia": inertia, "torsion": 2 * inertia, "half": outer / 2}


def flex_section(part_type: str, params: dict) -> dict | None:
    """The section a part bends with, if it is a long member the hardware check treats as a beam:
    ``kg_per_m`` (everything the part weighs, spread along its length), ``area``, ``inertia``,
    ``torsion``, ``half`` (extreme fibre), ``label``. None for every other part."""
    if part_type == "beam":
        side = int(params.get("section", 20))
        return {**{k: BEAM_SECTIONS[side][k] for k in ("kg_per_m", "area", "inertia", "torsion")}, "half": side / 2000.0, "label": f"{side} mm", "length": float(params.get("length", 0.2))}
    if part_type in ("arm_link", "tube"):
        size = int(params.get("size", 64))
        far = int(params.get("far", 0) or size) if part_type == "arm_link" else size
        section = tube_section(min(size, far))
        length = float(params.get("length", 0.25 if part_type == "arm_link" else 0.2))
        build = build_arm_link(length, size, far) if part_type == "arm_link" else build_tube(length, size)
        return {**section, "kg_per_m": build.mass / length, "label": f"{section['half'] * 2000:.0f} mm tube", "length": length}
    return None


def build_joint(name: str) -> Callable[[], PartBuild]:
    diameter, h, mass, torque, speed, resolution_deg, price, armature, accel = JOINTS[name]

    def build() -> PartBuild:
        r, hc = diameter / 2, h - JOINT_FLANGE_M
        mm = round(diameter * 1000)
        reach = r + JOINT_BOSS_M
        boss = min(0.8 * r, hc / 2 - 0.003)
        return PartBuild(
            name,
            {"case": mass * 0.82, "horn": mass * 0.18},
            [
                GeomSpec("cylinder", (r, hc), (0, 0, hc / 2), group="case"),
                GeomSpec("cylinder", (boss, reach), (-reach / 2, 0, hc / 2), (0, 90, 0), group="case"),
                GeomSpec("cylinder", (0.86 * r, JOINT_FLANGE_M), (0, 0, hc + JOINT_FLANGE_M / 2), group="horn", material="steel"),
            ],
            [
                PortSpec("base", "case", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), doc="back of the housing, at the part origin; mounting here stands the rotation axis on the parent face", fits=mm),
                PortSpec("side", "case", (-reach, 0, hc / 2), (-1, 0, 0), (0, 0, 1), doc="mounting boss on the side of the housing; mounting here lays the rotation axis parallel to the parent face (along the parent port's +X at roll 0)"),
                PortSpec("horn", "horn", (0, 0, h), (0, 0, 1), (1, 0, 0), doc="output flange; the child turns about this port's normal", fits=mm),
            ],
            [JointSpec("", "revolute", "case", "horn", (0, 0, 1), (0, 0, 0), (-JOINT_RANGE_RAD, JOINT_RANGE_RAD), armature, 0.02 * torque, 0.01 * torque)],
            ActuatorSpec("position", ("",), torque, speed, math.radians(resolution_deg), (-JOINT_RANGE_RAD, JOINT_RANGE_RAD), JOINT_STIFFNESS_ERROR_RAD, accel),
            cost=price,
        )

    return build


def _seat_mass(size: int, width: float) -> float:
    return math.pi * (size / 2000.0) ** 2 * width * ARM_SEAT_FILL * ALUMINIUM_KG_M3


def build_arm_link(length: float = 0.25, size: float = 64, far: float = 0) -> PartBuild:
    size = int(size)
    far = int(far) or size
    if size not in ARM_SIZES or far not in ARM_SIZES:
        raise KitError(f"arm_link: size and far must be one of {sorted(ARM_SIZES)} (far 0 = same as size)")
    spec = ARM_SIZES[min(size, far)]
    ra, rb = size / 2000.0, far / 2000.0
    if length < ra + rb + 0.02:
        raise KitError(f"arm_link: length {length:g} m is too short for seats of {size} and {far} mm; at least {ra + rb + 0.02:.3f} m")
    width = spec["tube"] + ARM_SEAT_MARGIN_M  # across the seat, flat face to flat face
    section = tube_section(min(size, far))
    mass = section["kg_per_m"] * length + _seat_mass(size, width) + _seat_mass(far, width)
    faces = [
        PortSpec(name, "body", (sign * width / 2, 0, z), (sign, 0, 0), (0, 0, 1), doc=doc, fits=seat)
        for name, sign, z, doc, seat in (
            ("a+", 1, 0.0, "flat face of the near joint seat, on the link's +X side; a joint bolted here turns about an axis across the link", size),
            ("a-", -1, 0.0, "the opposite face of the near seat, on the link's -X side", size),
            ("b+", 1, length, "flat face of the far joint seat, on the link's +X side", far),
            ("b-", -1, length, "the opposite face of the far seat, on the link's -X side", far),
        )
    ]
    return PartBuild(
        "arm_link",
        {"body": mass},
        [
            GeomSpec("cylinder", (spec["tube"] / 2, length), (0, 0, length / 2)),
            GeomSpec("cylinder", (ra, width), (0, 0, 0), (0, 90, 0)),
            GeomSpec("cylinder", (rb, width), (0, 0, length), (0, 90, 0)),
        ],
        [
            PortSpec("base", "body", (0.0, 0.0, -ra), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), doc="rim of the near seat, in line with the tube"),
            PortSpec("end", "body", (0, 0, length + rb), (0, 0, 1), (1, 0, 0), doc="rim of the far seat, in line with the tube"),
            *faces,
        ],
        cost=spec["cut"] + spec["per_m"] * length + ARM_SIZES[size]["end"] + ARM_SIZES[far]["end"],
    )


def build_tube(length: float = 0.2, size: float = 64) -> PartBuild:
    size = int(size)
    if size not in ARM_SIZES:
        raise KitError(f"tube: size must be one of {sorted(ARM_SIZES)}")
    spec = ARM_SIZES[size]
    r, t = size / 2000.0, ARM_FLANGE_M
    flange = math.pi * r * r * t * ARM_FLANGE_FILL * ALUMINIUM_KG_M3
    return PartBuild(
        "tube",
        {"body": tube_section(size)["kg_per_m"] * length + 2 * flange},
        [
            GeomSpec("cylinder", (spec["tube"] / 2, length), (0, 0, length / 2)),
            GeomSpec("cylinder", (r, t), (0, 0, t / 2)),
            GeomSpec("cylinder", (r, t), (0, 0, length - t / 2)),
        ],
        [
            PortSpec("base", "body", (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), doc="near flange, at the part origin", fits=size),
            PortSpec("end", "body", (0, 0, length), (0, 0, 1), (1, 0, 0), doc="far flange", fits=size),
        ],
        cost=spec["cut"] + spec["per_m"] * length + TUBE_FLANGES_PRICE * spec["end"],
    )


# -- linear actuator -------------------------------------------------------------------------------

STAGE_RAIL = (0.040, 0.030)  # width (y), height (z)
STAGE_CARRIAGE = (0.060, 0.050, 0.012)
STAGE_END_M = 0.040  # rail beyond the travel at each end


def build_linear_stage(travel: float = 0.2) -> PartBuild:
    length = travel + 2 * STAGE_END_M
    rail_w, rail_h = STAGE_RAIL
    cx, cy, cz = STAGE_CARRIAGE
    return PartBuild(
        "linear_stage",
        {"rail": STAGE_MASS[0] + STAGE_MASS[1] * travel, "carriage": STAGE_MASS[2]},
        [
            GeomSpec("box", (length, rail_w, rail_h), (0, 0, rail_h / 2), group="rail"),
            GeomSpec("box", (cx, cy, cz), (-travel / 2, 0, rail_h + cz / 2), group="carriage", material="steel"),
        ],
        [
            _base_port("rail", span=(length / 2, 0.0), multi=True),
            PortSpec("end_a", "rail", (-length / 2, 0, rail_h / 2), (-1, 0, 0), (0, 0, 1), doc="rail end where the carriage sits at position 0; mount here to stand the rail on end"),
            PortSpec("end_b", "rail", (length / 2, 0, rail_h / 2), (1, 0, 0), (0, 0, 1), doc="rail end at full travel"),
            PortSpec("carriage", "carriage", (-travel / 2, 0, rail_h + cz), (0, 0, 1), (1, 0, 0), (0.02, 0.02), True, "moving carriage face; +X is the direction of travel"),
        ],
        [JointSpec("", "prismatic", "rail", "carriage", (1, 0, 0), (0, 0, 0), (0.0, travel), 0.6, 8.0, 1.0)],
        ActuatorSpec("position", ("",), 80.0, 0.30, 0.00002, (0.0, travel), 0.002, 3.0),
        cost=STAGE_PRICE[0] + STAGE_PRICE[1] * travel,
    )


# -- end effectors ---------------------------------------------------------------------------------

GRIPPERS = {
    # name: (min gap, max gap, force, gap speed, mass, price)
    "gripper_s": (0.000, 0.070, 30.0, 0.10, 0.10, 85.0),
    "gripper_w": (0.030, 0.140, 10.0, 0.10, 0.16, 120.0),
}


def build_gripper(name: str) -> Callable[[], PartBuild]:
    gap_min, gap_max, force, speed, mass, price = GRIPPERS[name]

    def build() -> PartBuild:
        palm = (0.030, gap_max + 0.036, 0.035)
        jaw = (0.022, 0.014, 0.010)
        stroke = (gap_max - gap_min) / 2
        geoms = [GeomSpec("box", palm, (0, 0, palm[2] / 2), group="palm", material="housing")]
        ports = [_base_port("palm")]
        joints = []
        for side, sign in (("l", 1.0), ("r", -1.0)):
            y = sign * (gap_min / 2 + jaw[1] / 2)
            geoms.append(GeomSpec("box", jaw, (0, y, palm[2] + jaw[2] / 2), group=f"jaw_{side}", material="steel"))
            ports.append(
                PortSpec(f"jaw_{side}", f"jaw_{side}", (0, sign * gap_min / 2, palm[2] + jaw[2]), (0, 0, 1), (0, -sign, 0), doc="jaw carriage; a finger grows along +Z and its +X points at the other jaw")
            )
            joints.append(JointSpec(side, "prismatic", "palm", f"jaw_{side}", (0, sign, 0), (0, 0, 0), (0.0, stroke), 0.05, 4.0, 0.3))
        return PartBuild(
            name,
            {"palm": mass * 0.7, "jaw_l": mass * 0.15, "jaw_r": mass * 0.15},
            geoms,
            ports,
            joints,
            ActuatorSpec("gripper", ("l", "r"), force, speed, 0.0001, (gap_min, gap_max), 0.001, 1.0),
            cost=price,
        )

    return build


def build_finger_flat(length: float = 0.05, width: float = 0.016) -> PartBuild:
    spine, pad = 0.005, 0.002
    pad_len = min(length, 0.030)
    return PartBuild(
        "finger_flat",
        {"body": 0.008 + 0.25 * length * width / 0.016},
        [
            GeomSpec("box", (spine, width, length), (-pad - spine / 2, 0, length / 2)),
            GeomSpec("box", (pad, width, pad_len), (-pad / 2, 0, length - pad_len / 2), material="rubber"),
        ],
        [_base_port(), PortSpec("tip", "body", (-pad - spine / 2, 0, length), (0, 0, 1), (1, 0, 0), doc="finger tip")],
        cost=5.0,
    )


VEE_DEPTH_M = 0.010  # the V vertex lies this far behind the finger's X = 0 plane
VEE_FACE_DEG = 60.0  # each face of the V makes this angle with the closing direction (a 120 degree V)


def vee_gap(radius: float) -> float:
    """Gap between the jaw ports at which two V fingers just hold a cylinder of ``radius``."""
    return 2.0 * (radius / math.sin(math.radians(VEE_FACE_DEG)) - VEE_DEPTH_M)


def build_finger_vee(length: float = 0.05, width: float = 0.020, groove: str = "across") -> PartBuild:
    """A 120 degree V block. A 90 degree V lined with rubber wedges a cylinder fast (friction 1.0
    against a 45 degree face is self-locking); 120 degrees centres it and lets go again."""
    if groove not in ("across", "along"):
        raise KitError('finger_vee: groove must be "across" (cylinder axis along the finger\'s Y) or "along" (along its Z)')
    spine, pad_t, pad_l, depth = 0.005, 0.004, 0.020, VEE_DEPTH_M
    cos_f, sin_f = math.cos(math.radians(VEE_FACE_DEG)), math.sin(math.radians(VEE_FACE_DEG))
    # Each pad is a slab whose rubber face lies in one plane of the V: its centre is half a pad
    # length from the vertex along that plane and half a pad thickness behind it.
    x_pad = -depth + (pad_l / 2) * cos_f - (pad_t / 2) * sin_f
    side = (pad_l / 2) * sin_f + (pad_t / 2) * cos_f
    back = -depth - 0.006 - spine / 2
    geoms = [GeomSpec("box", (spine, width, length), (back, 0, length / 2))]
    if groove == "across":
        zc = length - pad_l * sin_f - 0.004
        for sign in (1.0, -1.0):
            geoms.append(GeomSpec("box", (pad_l, width, pad_t), (x_pad, 0, zc + sign * side), (0, -sign * VEE_FACE_DEG, 0), material="rubber"))
        geoms.append(GeomSpec("box", (0.006 + spine / 2, width, 0.008), (-depth - (0.006 + spine / 2) / 2, 0, zc)))
    else:
        if width < 0.036:
            width = 0.036
            geoms[0] = GeomSpec("box", (spine, width, length), (back, 0, length / 2))
        pad_len = min(length, 0.030)
        for sign in (1.0, -1.0):
            geoms.append(GeomSpec("box", (pad_l, pad_t, pad_len), (x_pad, sign * side, length - pad_len / 2), (0, 0, sign * VEE_FACE_DEG), material="rubber"))
        geoms.append(GeomSpec("box", (0.006 + spine / 2, 0.008, pad_len), (-depth - (0.006 + spine / 2) / 2, 0, length - pad_len / 2)))
    return PartBuild("finger_vee", {"body": 0.014 + 0.3 * length}, geoms, [_base_port()], cost=9.0)


SUCTION_HOLD_N = 6.0  # pull that breaks the seal
SUCTION_PEEL_NM = 0.04  # peeling moment that breaks the seal
SUCTION_REACH_M = 0.033  # cup face above the part origin
SUCTION_RADIUS_M = 0.013
SUCTION_CAPTURE_M = 0.001  # the seal forms when the cup face is this close to a flat face
SUCTION_ALIGN_DEG = 10.0  # ... and square to it within this angle


def build_vacuum_cup() -> PartBuild:
    return PartBuild(
        "vacuum_cup",
        {"stem": 0.030, "cup": 0.010},
        [
            GeomSpec("cylinder", (0.006, 0.025), (0, 0, 0.0125), group="stem", material="housing"),
            GeomSpec("cylinder", (SUCTION_RADIUS_M, 0.008), (0, 0, SUCTION_REACH_M - 0.004), group="cup", material="rubber", tag="cup"),
        ],
        [_base_port("stem")],
        [JointSpec("", "fixed", "stem", "cup")],
        ActuatorSpec("suction", (), SUCTION_HOLD_N, 0.0, 0.0, (0.0, 1.0)),
        cost=40.0,
    )


# -- locomotion ------------------------------------------------------------------------------------

WHEEL_RADIUS_M = 0.035
WHEEL_AXLE_M = 0.035  # axle below the mounting face
WHEEL_OFFSET_M = 0.027  # the wheel's mid-plane, to the +Y side of the motor
ROLLING_HEIGHT_M = WHEEL_AXLE_M + WHEEL_RADIUS_M
CASTER_CLEARANCE_M = 0.001  # a caster is this much shorter than a drive wheel: on four points of equal height the wheels unload and slip
CASTER_HEIGHT_M = ROLLING_HEIGHT_M - CASTER_CLEARANCE_M


def build_wheel_drive() -> PartBuild:
    return PartBuild(
        "wheel_drive",
        {"motor": 0.11, "wheel": 0.05},
        [
            GeomSpec("box", (0.045, 0.028, 0.045), (0, 0, 0.0225), group="motor", material="housing"),
            GeomSpec("cylinder", (WHEEL_RADIUS_M, 0.020), (0, WHEEL_OFFSET_M, WHEEL_AXLE_M), (-90.0, 0, 0), group="wheel", material="wheel"),
        ],
        [_base_port("motor")],
        [JointSpec("", "revolute", "motor", "wheel", (0, 1, 0), (0, 0, WHEEL_AXLE_M), None, 0.0002, 0.002, 0.002)],
        ActuatorSpec("velocity", ("",), 0.8, 15.0, 0.0, (-15.0, 15.0), 0.0, 60.0),
        cost=30.0,
    )


def build_caster() -> PartBuild:
    ball = 0.0125
    return PartBuild(
        "caster",
        {"body": 0.03},
        [
            GeomSpec("cylinder", (0.010, CASTER_HEIGHT_M - ball), (0, 0, (CASTER_HEIGHT_M - ball) / 2), material="steel"),
            GeomSpec("sphere", (ball,), (0, 0, CASTER_HEIGHT_M - ball), material="glide"),
        ],
        [_base_port()],
        cost=5.0,
    )


# -- sensors ---------------------------------------------------------------------------------------


def build_camera(tilt: float = 0.0) -> PartBuild:
    if not 0.0 <= tilt <= 90.0:
        raise KitError("camera: tilt must be between 0 and 90 degrees")
    a = math.radians(tilt)
    axis = (math.sin(a), 0.0, math.cos(a))
    return PartBuild(
        "camera",
        {"body": 0.08},
        [
            GeomSpec("box", (0.030, 0.030, 0.024), (0, 0, 0.012), material="sensor"),
            GeomSpec("cylinder", (0.009, 0.012), (0.012 * axis[0], 0, 0.014 + 0.012 * axis[2]), (0, tilt, 0), material="housing"),
        ],
        [_base_port()],
        sensor=SensorSpec(
            "camera",
            "body",
            (0.020 * axis[0], 0, 0.014 + 0.020 * axis[2]),
            axis,
            (math.cos(a), 0.0, -math.sin(a)),
            {"half_angle": math.radians(35.0), "range": (0.08, 1.5), "rate_hz": 10.0, "noise_m": 0.0005, "noise_per_m": 0.001},
        ),
        cost=160.0,
    )


def build_load_cell() -> PartBuild:
    return PartBuild(
        "load_cell",
        {"base": 0.015, "out": 0.015},
        [
            GeomSpec("box", (0.022, 0.022, 0.007), (0, 0, 0.0035), group="base", material="sensor"),
            GeomSpec("box", (0.022, 0.022, 0.007), (0, 0, 0.0105), group="out", material="steel"),
        ],
        [_base_port("base"), PortSpec("out", "out", (0, 0, 0.014), (0, 0, 1), (1, 0, 0), doc="load side")],
        [JointSpec("", "fixed", "base", "out")],
        sensor=SensorSpec("load_cell", "out", (0, 0, 0.007), params={"range_n": 50.0, "noise_n": 0.01}),
        cost=45.0,
    )


SCALE_PAN_M = 0.130
SCALE_HEIGHT_M = 0.028


def build_scale() -> PartBuild:
    return PartBuild(
        "scale",
        {"housing": 0.60, "pan": 0.08},
        [
            GeomSpec("box", (0.160, 0.160, 0.022), (0, 0, 0.011), group="housing", material="housing"),
            GeomSpec("box", (SCALE_PAN_M, SCALE_PAN_M, 0.004), (0, 0, SCALE_HEIGHT_M - 0.002), group="pan", material="steel"),
        ],
        [_base_port("housing")],
        [JointSpec("", "fixed", "housing", "pan")],
        sensor=SensorSpec("scale", "pan", (0, 0, 0.024), params={"range_g": 2000.0, "noise_g": 0.02, "resolution_g": 0.01}),
        cost=140.0,
        root="fixed",
    )


def build_distance() -> PartBuild:
    return PartBuild(
        "distance",
        {"body": 0.005},
        [GeomSpec("box", (0.016, 0.012, 0.006), (0, 0, 0.003), material="sensor")],
        [_base_port()],
        sensor=SensorSpec("distance", "body", (0, 0, 0.0065), params={"range": (0.01, 1.0), "noise_m": 0.001}),
        cost=12.0,
    )


def build_bumper() -> PartBuild:
    return PartBuild(
        "bumper",
        {"body": 0.004},
        [
            GeomSpec("box", (0.014, 0.014, 0.006), (0, 0, 0.003), material="sensor"),
            GeomSpec("box", (0.022, 0.022, 0.003), (0, 0, 0.0075), material="rubber", tag="bumper"),
        ],
        [_base_port()],
        sensor=SensorSpec("bumper", "body", (0, 0, 0.009)),
        cost=4.0,
    )


LIDAR_RAYS = 180
DEPTH_IMAGE = (32, 24)  # columns, rows


def build_lidar() -> PartBuild:
    """A small 360 degree scanning lidar of the kind used on desktop and floor robots."""
    return PartBuild(
        "lidar",
        {"body": 0.047},
        [
            GeomSpec("box", (0.038, 0.038, 0.020), (0, 0, 0.010), material="housing"),
            GeomSpec("cylinder", (0.0175, 0.014), (0, 0, 0.027), material="housing"),
        ],
        [_base_port()],
        sensor=SensorSpec(
            "lidar",
            "body",
            (0, 0, 0.027),
            params={"rays": LIDAR_RAYS, "range": (0.03, 4.0), "rate_hz": 10.0, "noise_m": 0.008},
        ),
        cost=90.0,
    )


def build_depth_camera(tilt: float = 0.0) -> PartBuild:
    """A close-range stereo depth camera on a tilt bracket."""
    if not 0.0 <= tilt <= 90.0:
        raise KitError("depth_camera: tilt must be between 0 and 90 degrees")
    a = math.radians(tilt)
    axis = (math.sin(a), 0.0, math.cos(a))
    centre = (0.0, 0.0, 0.037)
    return PartBuild(
        "depth_camera",
        {"body": 0.075},
        [
            GeomSpec("box", (0.044, 0.030, 0.012), (0, 0, 0.006), material="aluminium"),
            GeomSpec("box", (0.042, 0.042, 0.023), centre, (0, tilt, 0), material="housing"),
        ],
        [_base_port()],
        sensor=SensorSpec(
            "depth_camera",
            "body",
            (centre[0] + 0.0115 * axis[0], 0.0, centre[2] + 0.0115 * axis[2]),
            axis,
            (math.cos(a), 0.0, -math.sin(a)),
            {
                "columns": DEPTH_IMAGE[0],
                "rows": DEPTH_IMAGE[1],
                "half_angle_h": math.radians(43.5),
                "half_angle_v": math.radians(29.0),
                "range": (0.07, 1.5),
                "rate_hz": 10.0,
                "noise_m": 0.0005,
                "noise_per_m2": 0.004,
            },
        ),
        cost=270.0,
    )


def build_imu() -> PartBuild:
    """A six-axis inertial unit on a small board: accelerometer and gyroscope."""
    return PartBuild(
        "imu",
        {"body": 0.003},
        [GeomSpec("box", (0.020, 0.016, 0.004), (0, 0, 0.002), material="sensor")],
        [_base_port()],
        sensor=SensorSpec("imu", "body", (0, 0, 0.002), params={"accel_noise": 0.03, "gyro_noise": 0.003, "accel_range": 156.0, "gyro_range": 34.9}),
        cost=25.0,
    )


def build_force_torque() -> PartBuild:
    """A six-axis force and torque sensor that sits between two parts, usually at a wrist."""
    return PartBuild(
        "force_torque",
        {"base": 0.050, "out": 0.042},
        [
            GeomSpec("cylinder", (0.0225, 0.010), (0, 0, 0.005), group="base", material="aluminium"),
            GeomSpec("cylinder", (0.0225, 0.010), (0, 0, 0.015), group="out", material="aluminium"),
        ],
        [_base_port("base"), PortSpec("out", "out", (0, 0, 0.020), (0, 0, 1), (1, 0, 0), doc="load side")],
        [JointSpec("", "fixed", "base", "out")],
        sensor=SensorSpec("force_torque", "out", (0, 0, 0.010), params={"range_n": 150.0, "range_nm": 5.0, "noise_n": 0.05, "noise_nm": 0.002}),
        cost=780.0,
    )


def build_level() -> PartBuild:
    """A laser displacement sensor: a fine range reading that also sees the surface of a liquid."""
    return PartBuild(
        "level",
        {"body": 0.035},
        [GeomSpec("box", (0.020, 0.044, 0.025), (0, 0, 0.0125), material="housing")],
        [_base_port()],
        sensor=SensorSpec("level", "body", (0, 0.012, 0.0255), params={"range": (0.03, 0.30), "noise_m": 0.0001}),
        cost=320.0,
    )


def build_finger_tactile(length: float = 0.05, width: float = 0.016) -> PartBuild:
    """A flat finger whose rubber pad measures how hard it presses."""
    spine, pad = 0.005, 0.002
    pad_len = min(length, 0.030)
    return PartBuild(
        "finger_tactile",
        {"body": 0.010 + 0.25 * length * width / 0.016},
        [
            GeomSpec("box", (spine, width, length), (-pad - spine / 2, 0, length / 2)),
            GeomSpec("box", (pad, width, pad_len), (-pad / 2, 0, length - pad_len / 2), material="rubber", tag="tactile"),
        ],
        [_base_port(), PortSpec("tip", "body", (-pad - spine / 2, 0, length), (0, 0, 1), (1, 0, 0), doc="finger tip")],
        sensor=SensorSpec("tactile", "body", (0.0, 0, length - pad_len / 2), (1, 0, 0), (0, 0, 1), params={"range_n": 50.0, "noise_n": 0.05}),
        cost=38.0,
    )


# -- parameter checking ----------------------------------------------------------------------------


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise KitError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _vector(value, count: int, what: str) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise KitError(f"{what} must be a list of {count} numbers, got {value!r}")
    return tuple(_number(v, what) for v in value)


CATALOGUE: dict[str, PartType] = {}


def _register(name, family, summary, params, build, notes=""):
    CATALOGUE[name] = PartType(name, family, summary, params, build, notes)


_register("base_plate", "structure", "Steel plate bolted to the bench. A fixed root.", {}, build_base_plate, "Root part: give \"mount\": {\"xy\": [x, y], \"yaw\": degrees}.")
_register(
    "chassis",
    "structure",
    "Aluminium deck that rests on the bench, free to move. A free root for wheeled machines.",
    {"size": Param("floats", 0.06, 0.40, (0.16, 0.12), 2, doc="[length x, width y]")},
    build_chassis,
    "Root part. It is set down so that its lowest attached part just touches the bench.",
)
_register(
    "beam",
    "structure",
    "Aluminium T-slot extrusion, cut to length: 20 x 20 mm, or 30 or 40 mm square for arms and masts that carry weight.",
    {
        "length": Param("float", 0.03, 1.00, 0.2),
        "section": Param("choice", default=20, choices=(20, 30, 40), doc="side of the square section in mm: 20 (0.5 kg/m, $20/m), 30 (0.9 kg/m, $32/m) or 40 (1.6 kg/m, $48/m)"),
    },
    build_beam,
    "Everything is rigid in simulation, so a heavier section buys no stiffness there; it is what a real arm of that reach and load would need, and its weight and price count.",
)
_register("plate", "structure", "5 mm aluminium plate, cut to size.", {"size": Param("floats", 0.03, 0.40, (0.10, 0.10), 2, doc="[x, y]")}, build_plate)
_register(
    "printed",
    "structure",
    "A 3D-printed part of any shape: up to 16 solids (boxes, cylinders, spheres, convex hulls of points, extruded outlines, turned profiles), with ports where you put them. Make your own fingers, hooks, scoops, cradles and funnels.",
    {
        "shapes": Param("shapes", doc='list of {"type": "box", "size": [x, y, z]} | {"type": "cylinder", "radius": r, "length": l} | {"type": "sphere", "radius": r} | {"type": "hull", "points": [[x, y, z], ...]} (the convex hull of 4 to 32 points) | {"type": "extrude", "outline": [[x, y], ...], "height": h} (any outline that does not cross itself, concave allowed, raised from z = 0 to h) | {"type": "revolve", "profile": [[r, z], ...], "angle": 360} (a closed profile turned about Z; keep it off the axis for a hollow cup, funnel or ring), each with optional "pos" and "euler" (degrees); a cylinder lies along its own Z'),
        "material": Param("choice", default="pla", choices=("pla", "tpu"), doc="pla is rigid and slippery (friction 0.4); tpu is rubbery (friction 1.0)"),
        "ports": Param("ports", default=(), doc='optional list of {"name", "pos", "z" (outward normal), "x" (optional reference)} where children attach'),
    },
    build_printed,
    "Rigid in simulation whatever the material. Overlapping shapes are charged twice. Collisions use convex pieces: an outline is cut into convex polygons, a turned profile into 16 wedges per turn (an inner wall is flat across each wedge, up to 2 % of its radius inside the true surface); a part may have 96 pieces in all. Walls under 1.5 mm do not print.",
)
for _name in SERVOS:
    _w, _d, _h, _mass, _torque, _speed, _res, _price, _, _accel = SERVOS[_name]
    _register(_name, "actuator", f"Position servo, {_torque:g} N m stall, {_speed:g} rad/s, +/-150 deg, {_res:g} deg steps.", {}, build_servo(_name))
_register("turntable", "actuator", "Slewing stage, continuous rotation, 8 N m, 1 rad/s.", {}, build_turntable)
for _name in JOINTS:
    _d, _h, _mass, _torque, _speed, _res, _price, _, _accel = JOINTS[_name]
    _register(
        _name,
        "actuator",
        f"Robot joint module, {_d * 1000:g} mm: {_torque:g} N m, {_speed:g} rad/s, +/-360 deg, {_res:g} deg steps, {_mass:g} kg.",
        {},
        build_joint(_name),
        "The joint of an industrial arm as one part: motor, strain-wave gear, output bearing, encoder and drive in a cast housing, cables through the hollow shaft. It holds position four times as stiffly as a servo (full torque at 0.5 deg of error instead of 2) and turns a full circle each way, and it weighs and costs more than a servo of the same torque. Mount it by its back (`base`: the axis stands on the parent face) or by its side boss (`side`: the axis lies along the parent face). Its diameter matches the joint seats of `arm_link` and the flanges of `tube` of the same size.",
    )
_register(
    "arm_link",
    "structure",
    "Arm link: a round aluminium tube with a cast joint seat at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.",
    {
        "length": Param("float", 0.08, 0.80, 0.25, doc="between the centres of the two seats"),
        "size": Param("choice", default=64, choices=(50, 64, 80, 100), doc="diameter of the near seat in mm: the joint module it carries (joint_s 50, joint_m 64, joint_l 80, joint_xl 100)"),
        "far": Param("choice", default=0, choices=(0, 50, 64, 80, 100), doc="diameter of the far seat; 0 = same as size. The tube is that of the smaller seat (36, 46, 58 or 72 mm across)"),
    },
    build_arm_link,
    "How an industrial arm is built: joint.horn -> link `a-` or `a+` (the link swings about the joint's axis), then the next joint's `base` on `b+` or `b-` (its axis parallel to the first) and so on. The seat faces are as wide as the joint, so joint and link read as one housing. Rigid in simulation; the hardware check bends it as a round tube.",
)
_register(
    "tube",
    "structure",
    "Round aluminium column with a bolt flange at each end, cut to length. Sizes 50, 64, 80, 100 mm match the joint modules.",
    {
        "length": Param("float", 0.04, 0.80, 0.2),
        "size": Param("choice", default=64, choices=(50, 64, 80, 100), doc="flange diameter in mm; the tube is 36, 46, 58 or 72 mm across"),
    },
    build_tube,
    "A pedestal, a column or an in-line forearm. Rigid in simulation; the hardware check bends it as a round tube.",
)
_register(
    "linear_stage",
    "actuator",
    "Belt-driven linear rail with a carriage, cut to travel. 80 N, 0.30 m/s, 0.02 mm steps.",
    {"travel": Param("float", 0.05, 0.80, 0.2)},
    build_linear_stage,
    "Command and encoder are the carriage position in metres from end_a, 0 to travel.",
)
_register(
    "hinge",
    "passive",
    "Free-turning bearing with the same ports as a servo. Optional damping, travel limits and return spring.",
    {
        "damping": Param("float", 0.0, 1.0, 0.002, doc="N m s/rad"),
        "range_deg": Param("floats", -180.0, 180.0, (-170.0, 170.0), 2),
        "spring": Param("float", 0.0, 20.0, 0.0, doc="N m/rad towards rest_deg"),
        "rest_deg": Param("float", -180.0, 180.0, 0.0),
    },
    build_hinge,
)
for _name in GRIPPERS:
    _gmin, _gmax, _force, _speed, _mass, _price = GRIPPERS[_name]
    _register(
        _name,
        "end effector",
        f"Parallel jaw actuator, gap {_gmin * 1000:g} to {_gmax * 1000:g} mm, {_force:g} N per jaw. Sold without fingers.",
        {},
        build_gripper(_name),
        "Command and encoder are the gap between the two jaw ports in metres. Grip force rises by the full force per millimetre of commanded squeeze.",
    )
_register(
    "finger_flat",
    "end effector",
    "Flat finger with a rubber pad on its +X face.",
    {"length": Param("float", 0.015, 0.15, 0.05), "width": Param("float", 0.006, 0.08, 0.016)},
    build_finger_flat,
    "The pad face is the finger's X = 0 plane, so two of them on a gripper are exactly the commanded gap apart.",
)
_register(
    "finger_vee",
    "end effector",
    "Rubber-lined 120 degree V block for gripping cylinders.",
    {
        "length": Param("float", 0.03, 0.15, 0.05),
        "width": Param("float", 0.010, 0.06, 0.020),
        "groove": Param("choice", default="across", choices=("across", "along"), doc="across: cylinder axis along the finger's Y; along: along the finger's Z"),
    },
    build_finger_vee,
    "The V vertex is 10 mm behind the X = 0 plane: two of them hold a cylinder of radius r at a gap of 2 * (1.155 * r - 0.010) m, for radii from about "
    "9 to 28 mm. With groove \"across\" the centre of the V is (length - 0.0213) m from the finger's base. The V centres the cylinder between the jaws.",
)
_register(
    "vacuum_cup",
    "end effector",
    "Suction cup with its own pump and vacuum switch, 26 mm across. Command 1 = on. Holds 6 N.",
    {},
    build_vacuum_cup,
    "The cup face is 33 mm from the mount. While on, it seals to a flat smooth face at least as wide as the cup when its face is within 1 mm of that face "
    "and square to it within 10 degrees: on this bench that means the top of a dish lid or the underside of a dish base, not the flask. A sealed object "
    "is held rigidly against the cup until the command goes to 0, or the pull exceeds 6 N, or the peeling moment exceeds 0.04 N m (the seal then breaks). "
    "Its reading in obs[\"joints\"] is 1 while sealed and 0 otherwise.",
)
_register(
    "wheel_drive",
    "locomotion",
    f"Gearmotor with a {2000 * WHEEL_RADIUS_M:g} mm rubber wheel, 0.8 N m, 15 rad/s. Command = wheel speed in rad/s.",
    {},
    build_wheel_drive,
    f"The wheel rolls along the part's X and stands {1000 * WHEEL_OFFSET_M:g} mm to the part's +Y side of the motor. Mounted under a chassis (`deck.under`, the part's +Z pointing down) its contact point is "
    f"{1000 * ROLLING_HEIGHT_M:g} mm below the deck, and a positive speed drives the machine towards the part's -X at {1000 * WHEEL_RADIUS_M:g} mm per radian: at roll 0 that is the chassis's -X. "
    "Two drives at roll 0 take the same command to go straight; turn one by roll 180 to put both wheels outboard, and it then takes the opposite sign. "
    "The wheel speed read back is the speed of the wheel, not of the machine: a wheel that slips or spins in the air still reads its command.",
)
_register(
    "caster",
    "locomotion",
    f"Ball caster, {1000 * CASTER_HEIGHT_M:g} mm tall: {1000 * CASTER_CLEARANCE_M:g} mm shorter than the drive wheel, so the wheels keep their grip.",
    {},
    build_caster,
    f"It slides in every direction (friction {MATERIALS['glide'][1]:g}). Two drive wheels and one or two casters make a machine that steers by the difference of its wheel speeds.",
)
_register(
    "camera",
    "sensor",
    "Fiducial tracking camera: reports where tagged labware is, 10 Hz, about 1 mm noise, 70 degree cone, 1.5 m range.",
    {"tilt": Param("float", 0.0, 90.0, 0.0, doc="degrees the view axis leans from the part's +Z towards its +X")},
    build_camera,
    "It sees an object only if nothing blocks the line of sight to its tag.",
)
_register("load_cell", "sensor", "Inline force sensor: axial force between its two faces, 1 gram-force noise, 50 N range.", {}, build_load_cell, "Reads positive when the load pulls the two faces apart. Each reading is the mean force over the last control period (20 ms).")
_register("scale", "sensor", "Bench balance with a 130 mm pan 28 mm above the bench, 0.01 g steps, 2 kg range. A fixed root.", {}, build_scale, "Root part. Reads the mass resting on the pan in grams, averaged over the last control period (20 ms).")
_register("distance", "sensor", "Time-of-flight range sensor along its +Z, 10 mm to 1 m, 1 mm noise.", {}, build_distance)
_register("bumper", "sensor", "Contact switch with a 22 mm paddle. Reads 1 while something presses it.", {}, build_bumper)
_register(
    "lidar",
    "sensor",
    "Scanning lidar: 180 ranges around its +Z every 2 degrees, 30 mm to 4 m, 10 Hz, 8 mm noise.",
    {},
    build_lidar,
    "Reads {t, angle_step_deg, ranges}: ranges[k] is the distance in metres to the nearest surface in the direction k x 2 degrees from the part's +X, "
    "turning towards its +Y, in the plane 27 mm above its mounting face. 0 means no return. It sees the bench, the labware and the robot's own moving parts, "
    "but not the rigid assembly it is bolted to.",
)
_register(
    "depth_camera",
    "sensor",
    "Depth camera: a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz, noise 0.5 mm + 4 mm per metre squared.",
    {"tilt": Param("float", 0.0, 90.0, 0.0, doc="degrees the view axis leans from the part's +Z towards its +X")},
    build_depth_camera,
    "Reads {t, columns, rows, depth}: depth[r][c] is the distance in metres along the view axis to the nearest surface seen by that pixel; 0 means no return. "
    "With tilt 90 the camera looks along the part's +X and the image is upright: row 0 is the top (the part's +Z side), column 0 the left as the camera sees it. "
    "It measures surfaces, not names: finding the dish in the image is the controller's job.",
)
_register(
    "imu",
    "sensor",
    "Inertial unit: acceleration and turn rate on three axes, every control period.",
    {},
    build_imu,
    "Reads {accel, gyro, up, tilt_deg}: accel in m/s^2 in the part's own axes, gravity included (at rest it reads 9.81 along whichever of its axes points up), "
    "noise 0.03 m/s^2; gyro in rad/s about the part's own axes, noise 0.003 rad/s; up is the unit's own fused estimate of which way is up, in the part's axes, "
    "and tilt_deg the angle between the part's +Z and straight up, good to about 0.3 degrees. On a gripper, tilt_deg is how far the flask is tipped.",
)
_register(
    "force_torque",
    "sensor",
    "Six-axis force and torque sensor between its two faces: 150 N and 5 N m range, 0.05 N and 0.002 N m noise.",
    {},
    build_force_torque,
    "Reads {force, torque}: what the load side applies to the sensor, in N and N m in the part's own axes, as the mean over the last control period (20 ms). "
    "force[2] is positive when the load pulls the two faces apart, negative when it presses them together.",
)
_register(
    "level",
    "sensor",
    "Laser displacement sensor along its +Z, 30 to 300 mm, 0.1 mm noise. It sees the surface of the liquid in a dish.",
    {},
    build_level,
    "Reads the distance in metres to the first surface along its beam (300 mm when nothing is in range). Held above an open dish it reads the agar surface: "
    "each millilitre poured into a 90 mm dish brings the reading 0.17 mm closer, so the volume in the dish is (empty reading - reading) x the dish's inner area. "
    "The beam leaves the sensor 12 mm towards its +Y from the centre of its top face.",
)
_register(
    "finger_tactile",
    "end effector",
    "Flat finger whose rubber pad measures how hard it presses: 0 to 50 N, 0.05 N noise. Counts as a sensor.",
    {"length": Param("float", 0.02, 0.10, 0.05, doc="finger length along +Z"), "width": Param("float", 0.008, 0.04, 0.016, doc="pad width along Y")},
    build_finger_tactile,
    "Reads the force in N pressing on its pad, as the mean over the last control period (20 ms). Close a gripper until both pads read a few newtons "
    "and the dish is held without cracking it (a dish cracks at 15 N).",
)


def build_part(type_name: str, params: dict) -> PartBuild:
    """Instantiate ``type_name`` with ``params``, checking them against the catalogue."""
    if type_name not in CATALOGUE:
        raise KitError(f"unknown part type {type_name!r}; the kit has: {', '.join(CATALOGUE)}")
    part_type = CATALOGUE[type_name]
    unknown = set(params) - set(part_type.params)
    if unknown:
        allowed = ", ".join(part_type.params) or "none"
        raise KitError(f"{type_name}: unknown parameter(s) {sorted(unknown)}; it takes: {allowed}")
    checked = {}
    for name, spec in part_type.params.items():
        if name not in params:
            if spec.default is None and spec.kind == "shapes":
                raise KitError(f"{type_name}: \"{name}\" is required")
            continue
        value = params[name]
        if spec.kind == "float":
            value = _number(value, f"{type_name}.{name}")
            if not spec.low - 1e-12 <= value <= spec.high + 1e-12:
                raise KitError(f"{type_name}: {name} = {value:g} is outside {spec.low:g} to {spec.high:g}")
        elif spec.kind == "floats":
            value = _vector(value, spec.count, f"{type_name}.{name}")
            for v in value:
                if not spec.low - 1e-12 <= v <= spec.high + 1e-12:
                    raise KitError(f"{type_name}: {name} value {v:g} is outside {spec.low:g} to {spec.high:g}")
        elif spec.kind == "choice":
            if value not in spec.choices:
                raise KitError(f"{type_name}: {name} must be one of {list(spec.choices)}, got {value!r}")
        elif spec.kind in ("shapes", "ports"):
            if not isinstance(value, (list, tuple)):
                raise KitError(f"{type_name}: {name} must be a list")
        checked[name] = value
    return part_type.build(**checked)


# -- what the catalogue says about itself: one source for the docs, the checks and the tests ----------

CONTROL_PERIOD_S = 0.02  # the controller runs, and every sensor is read, once per period


def formulas(type_name: str) -> dict | None:
    """Price [$] and mass [kg] of a part that is cut or printed to size, as Python expressions of its
    parameters (a parameter left out takes its default) and of the lookup ``tables`` given with
    them. Built from the constants the builders use; the tests evaluate them against the builders.
    None for a part with one fixed price and mass."""
    small = "min(size, far or size)"
    tube_kg = {size: round(tube_section(size)["kg_per_m"], 6) for size in ARM_SIZES}
    arm_tables = {
        "CUT": {size: spec["cut"] for size, spec in ARM_SIZES.items()},
        "PER_M": {size: spec["per_m"] for size, spec in ARM_SIZES.items()},
        "END": {size: spec["end"] for size, spec in ARM_SIZES.items()},
        "TUBE_KG_PER_M": tube_kg,
        "TUBE_M": {size: spec["tube"] for size, spec in ARM_SIZES.items()},
    }
    seat = f"{ARM_SEAT_FILL * ALUMINIUM_KG_M3:g} * pi * (TUBE_M[{small}] + {ARM_SEAT_MARGIN_M:g})"
    table = {
        "chassis": {
            "price": f"{CHASSIS_PRICE[0]:g} + {CHASSIS_PRICE[1]:g} * size[0] * size[1]",
            "mass": f"{CHASSIS_THICKNESS_M * ALUMINIUM_KG_M3:g} * size[0] * size[1]",
        },
        "plate": {
            "price": f"{PLATE_PRICE[0]:g} + {PLATE_PRICE[1]:g} * size[0] * size[1]",
            "mass": f"{PLATE_THICKNESS_M * ALUMINIUM_KG_M3:g} * size[0] * size[1]",
        },
        "beam": {
            "price": "CUT[section] + PER_M[section] * length",
            "mass": "KG_PER_M[section] * length",
            "tables": {
                "CUT": {side: spec["cut"] for side, spec in BEAM_SECTIONS.items()},
                "PER_M": {side: spec["per_m"] for side, spec in BEAM_SECTIONS.items()},
                "KG_PER_M": {side: spec["kg_per_m"] for side, spec in BEAM_SECTIONS.items()},
            },
        },
        "printed": {
            "price": f"{PRINT_BASE_PRICE:g} + PER_CM3[material] * volume_cm3",
            "mass": "max(KG_PER_CM3[material] * volume_cm3, 0.001)",
            "tables": {
                "PER_CM3": {name: price for name, (_, price) in PRINT_MATERIALS.items()},
                "KG_PER_CM3": {name: density * 1e-6 for name, (density, _) in PRINT_MATERIALS.items()},
            },
            "note": "volume_cm3 is the summed volume of the shapes; where two shapes overlap the overlap counts twice",
        },
        "arm_link": {
            "price": f"CUT[{small}] + PER_M[{small}] * length + END[size] + END[far or size]",
            "mass": f"TUBE_KG_PER_M[{small}] * length + {seat} * ((size / 2000) ** 2 + ((far or size) / 2000) ** 2)",
            "tables": arm_tables,
            "note": "the tube is that of the smaller seat; each seat is a cast end of its own size",
        },
        "tube": {
            "price": f"CUT[size] + PER_M[size] * length + {TUBE_FLANGES_PRICE:g} * END[size]",
            "mass": f"TUBE_KG_PER_M[size] * length + {2 * ARM_FLANGE_FILL * ARM_FLANGE_M * ALUMINIUM_KG_M3:g} * pi * (size / 2000) ** 2",
            "tables": {key: arm_tables[key] for key in ("CUT", "PER_M", "END", "TUBE_KG_PER_M")},
        },
        "linear_stage": {
            "price": f"{STAGE_PRICE[0]:g} + {STAGE_PRICE[1]:g} * travel",
            "mass": f"{STAGE_MASS[0] + STAGE_MASS[2]:g} + {STAGE_MASS[1]:g} * travel",
        },
        "finger_flat": {"price": "5", "mass": "0.008 + 0.25 * length * width / 0.016"},
        "finger_vee": {"price": "9", "mass": "0.014 + 0.3 * length"},
        "finger_tactile": {"price": "38", "mass": "0.010 + 0.25 * length * width / 0.016"},
    }
    return table.get(type_name)


def evaluate_formula(expression: str, params: dict, tables: dict | None = None) -> float:
    """Evaluate one of the ``formulas`` expressions for a set of parameters."""
    names = {"pi": math.pi, "min": min, "max": max, **(tables or {}), **params}
    return float(eval(expression, {"__builtins__": {}}, names))  # noqa: S307 - the kit's own expressions


def sensor_reading(kind: str, params: dict) -> dict:
    """What ``obs["sensors"][part id]`` is for a sensor of ``kind``: the type of the value, its unit,
    every key of a dict reading, how often it refreshes and its noise (one standard deviation).
    ``sigma`` holds the noise figures as numbers, by field, for the tests."""
    period_ms = CONTROL_PERIOD_S * 1000
    every = f"every control period ({period_ms:g} ms)"
    frame = lambda: f"every {1000.0 / params['rate_hz']:g} ms ({params['rate_hz']:g} Hz); between frames the last one is repeated with its time `t`"  # noqa: E731
    mean = f"the mean over the last control period ({period_ms:g} ms)"
    if kind == "camera":
        low, high = params["range"]
        return {
            "type": "dict",
            "fields": {
                "t": "time the frame was taken [s]",
                "objects": 'one entry per tagged object in view, by name (dish_base_00, dish_lid_00, flask, additive_vessel, ...): {"pos": [x, y, z] of the object\'s origin in the bench frame [m], "up": the object\'s +Z as a unit vector in the bench frame}; an object out of view, out of range or hidden is absent',
            },
            "refresh": frame(),
            "noise": f"{params['noise_m'] * 1000:g} mm + {params['noise_per_m'] * 1000:g} mm per metre of distance, on each axis of pos; up is exact",
            "limits": f"tags between {low:g} and {high:g} m, within {math.degrees(params['half_angle']):g} degrees of the view axis, with a clear line of sight",
            "sigma": {},
        }
    if kind == "load_cell":
        return {
            "type": "number",
            "unit": "N",
            "fields": {"": f"axial force between the two faces, positive when the load pulls them apart; {mean}. Its own load-side half ({build_load_cell().groups['out'] * 1000:g} g) counts as load"},
            "refresh": every,
            "noise": f"{params['noise_n']:g} N",
            "limits": f"clipped to +/-{params['range_n']:g} N",
            "sigma": {"": params["noise_n"]},
        }
    if kind == "scale":
        return {
            "type": "number",
            "unit": "g",
            "fields": {"": f"mass resting on the pan, zeroed at the start of the episode; {mean}"},
            "refresh": every,
            "noise": f"{params['noise_g']:g} g, reported in steps of {params['resolution_g']:g} g",
            "limits": f"clipped to +/-{params['range_g']:g} g",
            "sigma": {"": params["noise_g"]},
        }
    if kind in ("distance", "level"):
        low, high = params["range"]
        what = "first surface along the part's +Z" if kind == "distance" else "first surface along its beam; the agar surface inside a dish counts"
        return {
            "type": "number",
            "unit": "m",
            "fields": {"": f"distance from the sensor to the {what}"},
            "refresh": every,
            "noise": f"{params['noise_m'] * 1000:g} mm",
            "limits": f"reads {high:g} when nothing is within {high:g} m; nearer than {low:g} m reads {low:g}",
            "sigma": {"": params["noise_m"]},
        }
    if kind == "bumper":
        return {"type": "number", "unit": "0 or 1", "fields": {"": "1 while something presses the paddle, else 0"}, "refresh": every, "noise": "none", "limits": "", "sigma": {}}
    if kind == "lidar":
        low, high = params["range"]
        step = 360.0 / params["rays"]
        return {
            "type": "dict",
            "fields": {
                "t": "time the scan was taken [s]",
                "angle_step_deg": f"angle between neighbouring rays: {step:g} degrees",
                "ranges": f"list of {params['rays']} distances [m]; ranges[k] looks k x {step:g} degrees from the part's +X towards its +Y; 0 = no return",
            },
            "refresh": frame(),
            "noise": f"{params['noise_m'] * 1000:g} mm on each range",
            "limits": f"returns between {low:g} and {high:g} m",
            "sigma": {"ranges": params["noise_m"]},
        }
    if kind == "depth_camera":
        low, high = params["range"]
        return {
            "type": "dict",
            "fields": {
                "t": "time the frame was taken [s]",
                "columns": f"image width: {params['columns']}",
                "rows": f"image height: {params['rows']}",
                "depth": f"{params['rows']} rows of {params['columns']} distances along the view axis [m], row 0 at the top; 0 = no return",
            },
            "refresh": frame(),
            "noise": f"{params['noise_m'] * 1000:g} mm + {params['noise_per_m2'] * 1000:g} mm x (depth in metres) squared, on each pixel",
            "limits": f"returns between {low:g} and {high:g} m; view {2 * math.degrees(params['half_angle_h']):g} x {2 * math.degrees(params['half_angle_v']):g} degrees",
            "sigma": {},
        }
    if kind == "imu":
        return {
            "type": "dict",
            "fields": {
                "accel": "[x, y, z] acceleration in the part's own axes, gravity included [m/s^2]",
                "gyro": "[x, y, z] turn rate about the part's own axes [rad/s]",
                "up": "which way is up, as a unit vector in the part's own axes",
                "tilt_deg": "angle between the part's +Z and straight up [degrees]",
            },
            "refresh": every,
            "noise": f"accel {params['accel_noise']:g} m/s^2, gyro {params['gyro_noise']:g} rad/s, up about 0.3 degrees",
            "limits": f"accel clipped to +/-{params['accel_range']:g} m/s^2, gyro to +/-{params['gyro_range']:g} rad/s",
            "sigma": {"accel": params["accel_noise"], "gyro": params["gyro_noise"]},
        }
    if kind == "force_torque":
        return {
            "type": "dict",
            "fields": {
                "force": f"[x, y, z] force the load side applies to the sensor, in the part's own axes [N]; {mean}. Its own load-side half ({build_force_torque().groups['out'] * 1000:g} g) counts as load",
                "torque": "[x, y, z] torque the load side applies, about the middle of the sensor, in the part's own axes [N m]",
            },
            "refresh": every,
            "noise": f"force {params['noise_n']:g} N, torque {params['noise_nm']:g} N m",
            "limits": f"clipped to +/-{params['range_n']:g} N and +/-{params['range_nm']:g} N m",
            "sigma": {"force": params["noise_n"], "torque": params["noise_nm"]},
        }
    if kind == "tactile":
        return {
            "type": "number",
            "unit": "N",
            "fields": {"": f"force pressing on the pad; {mean}"},
            "refresh": every,
            "noise": f"{params['noise_n']:g} N",
            "limits": f"0 to {params['range_n']:g} N",
            "sigma": {"": params["noise_n"]},
        }
    raise KitError(f"no reading is described for a sensor of kind {kind!r}")


def actuator_interface(spec: ActuatorSpec, joints: list) -> dict:
    """What the controller sends to, and reads back from, one actuated part: ``obs["joints"][part id]``."""
    linear = spec.kind == "gripper" or any(j.kind == "prismatic" for j in joints)
    unit = "m" if linear else "rad"
    low, high = spec.command
    if spec.kind == "suction":
        return {"command": "0 = off, 1 = on (0.5 or more counts as on)", "command_unit": "0 or 1", "reads": "1 while the cup is sealed to something, else 0", "read_unit": "0 or 1", "init": "not used"}
    if spec.kind == "velocity":
        return {
            "command": f"wheel speed, {low:g} to {high:g} rad/s; positive turns the wheel counter-clockwise about the part's +Y, which rolls a machine standing on that wheel towards the part's -X",
            "command_unit": "rad/s",
            "reads": "the wheel's speed now, not quantised",
            "read_unit": "rad/s",
            "init": "not used",
        }
    what = "gap between the two jaw ports" if spec.kind == "gripper" else ("carriage position" if linear else "angle of the output")
    return {
        "command": f"{what}, {low:g} to {high:g} {unit}",
        "command_unit": unit,
        "reads": f"the {what} now, in steps of {spec.resolution:g} {unit}",
        "read_unit": unit,
        "init": f"{what} at the start of the episode [{unit}]; default {(high if spec.kind == 'gripper' else min(max(0.0, low), high)):g}",
    }
