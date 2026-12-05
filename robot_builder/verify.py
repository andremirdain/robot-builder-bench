"""``python -m robot_builder verify``: will this hardware hold up? Hand calculations and a small frame analysis of a
design, before any simulation time is spent on it.

    result = verify(design, payload_kg=0.2)     # a plain dict
    print(report(result))                       # PASS / WARN / FAIL per check, with numbers

What is computed, and how far to trust it:

1. **Joint holding loads** (exact statics of the compiled MuJoCo model): gravity on every joint
   from ``qfrc_bias`` at rest, plus the payload through the Jacobian transpose, against the force
   or torque limit the compiler gives the actuator. Start pose and sampled poses.
2. **Frame analysis** (linear beam theory, direct stiffness method): every ``beam`` is a row of 3-D
   Euler-Bernoulli elements; every other part is rigid; a joint is a 6 x 6 spring whose stiffness
   along its driven axis is the actuator's position gain and whose other five stiffnesses are
   *assumed* (``ASSUMED_BEARINGS``). Deflection of the load point, stress in the beams, reactions
   at the base. A second solve with the joints locked separates beam flex from joint give.
3. **First natural frequency** of that model (consistent beam masses, lumped part masses).
4. **Tip-over**: centre of mass against the support polygon of a free root; overturning moment at
   a bolted one.
5. **Printed parts**: a rough nominal stress on sliced cross-sections. An estimate, labelled so.
6. **End effector hold**: payload weight against what the vacuum cup or the grip friction holds.

Nothing here steps the simulator or touches the simulation allowance. numpy and mujoco only.
"""

from __future__ import annotations

import math
import os

import mujoco
import numpy as np

from robot_builder import kit, labware
from robot_builder import shapes as free
from robot_builder import transforms as tf
from robot_builder.compiler import PREFIX, compile_robot
from robot_builder.design import Design, load_design

# -- thresholds: every PASS / WARN / FAIL in the report comes from this table ----------------------

THRESHOLDS = {
    # check: (warn, fail)
    "joint_use": (0.60, 1.00),  # holding load / actuator limit: warn above, fail above
    "droop_mm": (2.0, 10.0),  # deflection of the load point under self-weight plus payload: warn above, fail above
    "safety_factor": (4.0, 1.5),  # yield / peak stress, beams and printed parts: warn below, fail below
    "frequency_hz": (8.0, 3.0),  # first natural frequency: warn below, fail below
    "tip_margin_mm": (20.0, 0.0),  # centre of mass inside the support polygon by: warn below, fail below
    "hold_use": (0.60, 1.00),  # payload weight / what the cup or the grip holds: warn above, fail above
    "printed_bend_mm": (2.0, math.inf),  # estimated bend of a printed jaw under full grip force: warn above
}

# -- assumptions: values the kit does not give. They are NOT measured. -----------------------------

ASSUMED_BEARINGS = {
    # part type: (stiffness across and along the axis [N/m], tilting stiffness of the bearing [N m/rad]).
    # Plausible orders of magnitude for small servo output bearings, slewing rings and profile
    # rails; assumptions, not kit data. They only enter the "with joint give" results.
    "servo_s": (1.0e6, 1.0e3),
    "servo_m": (2.0e6, 2.0e3),
    "servo_l": (4.0e6, 4.0e3),
    "servo_xl": (8.0e6, 8.0e3),
    "turntable": (1.0e7, 1.0e4),
    "joint_s": (2.0e7, 1.5e4),  # crossed-roller output bearings: an order of magnitude stiffer than a servo's
    "joint_m": (4.0e7, 4.0e4),
    "joint_l": (7.0e7, 9.0e4),
    "joint_xl": (1.2e8, 2.0e5),
    "hinge": (1.0e6, 1.0e3),
    "linear_stage": (5.0e6, 5.0e3),
    "gripper_s": (2.0e6, 1.0e3),
    "gripper_w": (2.0e6, 1.0e3),
    "wheel_drive": (2.0e6, 1.0e3),
    "": (2.0e6, 2.0e3),  # any other part with a joint
}
ASSUMED_GRIP_FRICTION = {"finger_flat": 1.0, "finger_vee": 1.0, "pla": 0.4, "tpu": 1.0, "": 0.4}  # the kit's MATERIALS friction of the pad, bare jaws are steel
STATION_MERGE_M = 0.002  # attachments closer than this along a beam share one station
POSE_OVERLAP_M = 0.0015  # a sampled pose is dropped when parts overlap, or dip into the bench, by more than this
GRASP_BACK_M = 0.015  # the grasp centre of a gripper is taken this far back from the finger tips
MAX_LOAD_POINTS = 6
SERVO_ORDER = ("servo_s", "servo_m", "servo_l", "servo_xl")
JOINT_ORDER = ("joint_s", "joint_m", "joint_l", "joint_xl")
ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


class VerifyError(ValueError):
    """The design could not be verified (it does not assemble, or ``at`` names nothing)."""


class LoadPointError(VerifyError):
    """``at`` names a part or a port the design does not have."""


# -- small helpers ---------------------------------------------------------------------------------


def _skew(r) -> np.ndarray:
    x, y, z = (float(v) for v in r)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _offset(r) -> np.ndarray:
    """6 x 6 map from the motion (u, theta) of a rigid node to the motion of a point at ``r`` from it."""
    t = np.eye(6)
    t[:3, 3:] = -_skew(r)
    return t


def _sig(value, digits: int = 5):
    """Round for the result dict: plain floats, stable to print."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_sig(v, digits) for v in value]
    value = float(value)
    if not math.isfinite(value):
        return None
    if abs(value) < 1e-9:  # rounding noise of the solve, in any unit used here
        return 0.0
    return round(value, digits - 1 - int(math.floor(math.log10(abs(value)))))


def _worse(a: str, b: str) -> str:
    return a if ORDER[a] >= ORDER[b] else b


def _grade_high(value: float, key: str) -> str:
    warn, fail = THRESHOLDS[key]
    return "FAIL" if value > fail else "WARN" if value > warn else "PASS"


def _grade_low(value: float, key: str) -> str:
    warn, fail = THRESHOLDS[key]
    return "FAIL" if value < fail else "WARN" if value < warn else "PASS"


# -- the frame model: direct stiffness method ------------------------------------------------------


def beam_stiffness(length: float, ea: float, ei_y: float, ei_z: float, gj: float) -> np.ndarray:
    """12 x 12 stiffness of a 3-D Euler-Bernoulli beam element along its local x. Degrees of
    freedom: (u, v, w, rx, ry, rz) at each end."""
    k = np.zeros((12, 12))

    def put(i, j, value):
        k[i, j] = k[j, i] = value

    put(0, 0, ea / length), put(0, 6, -ea / length), put(6, 6, ea / length)
    put(3, 3, gj / length), put(3, 9, -gj / length), put(9, 9, gj / length)
    a, L = ei_z / length**3, length
    put(1, 1, 12 * a), put(1, 5, 6 * a * L), put(1, 7, -12 * a), put(1, 11, 6 * a * L)
    put(5, 5, 4 * a * L * L), put(5, 7, -6 * a * L), put(5, 11, 2 * a * L * L)
    put(7, 7, 12 * a), put(7, 11, -6 * a * L), put(11, 11, 4 * a * L * L)
    b = ei_y / length**3
    put(2, 2, 12 * b), put(2, 4, -6 * b * L), put(2, 8, -12 * b), put(2, 10, -6 * b * L)
    put(4, 4, 4 * b * L * L), put(4, 8, 6 * b * L), put(4, 10, 2 * b * L * L)
    put(8, 8, 12 * b), put(8, 10, 6 * b * L), put(10, 10, 4 * b * L * L)
    return k


def beam_mass(length: float, per_metre: float, gyration2: float) -> np.ndarray:
    """Consistent 12 x 12 mass matrix of the same element. ``gyration2``: polar radius of gyration
    of the section, squared (for the twisting inertia)."""
    m = np.zeros((12, 12))

    def put(i, j, value):
        m[i, j] = m[j, i] = value

    L, total = length, per_metre * length
    put(0, 0, total / 3), put(0, 6, total / 6), put(6, 6, total / 3)
    put(3, 3, total * gyration2 / 3), put(3, 9, total * gyration2 / 6), put(9, 9, total * gyration2 / 3)
    c = total / 420.0
    put(1, 1, 156 * c), put(1, 5, 22 * L * c), put(1, 7, 54 * c), put(1, 11, -13 * L * c)
    put(5, 5, 4 * L * L * c), put(5, 7, 13 * L * c), put(5, 11, -3 * L * L * c)
    put(7, 7, 156 * c), put(7, 11, -22 * L * c), put(11, 11, 4 * L * L * c)
    put(2, 2, 156 * c), put(2, 4, -22 * L * c), put(2, 8, 54 * c), put(2, 10, 13 * L * c)
    put(4, 4, 4 * L * L * c), put(4, 8, -13 * L * c), put(4, 10, -3 * L * L * c)
    put(8, 8, 156 * c), put(8, 10, 22 * L * c), put(10, 10, 4 * L * L * c)
    return m


def beam_uniform_load(length: float, q) -> np.ndarray:
    """Nodal forces equivalent to a uniform load ``q`` [N/m] (local components). With these, the
    nodal deflections of a prismatic Euler-Bernoulli element are exact."""
    qx, qy, qz = (float(v) for v in q)
    L = length
    f = np.zeros(12)
    f[0] = f[6] = qx * L / 2
    f[1] = f[7] = qy * L / 2
    f[5], f[11] = qy * L * L / 12, -qy * L * L / 12
    f[2] = f[8] = qz * L / 2
    f[4], f[10] = -qz * L * L / 12, qz * L * L / 12
    return f


class Frame:
    """A linear static frame: rigid 6-DOF nodes, beam elements between points fixed to nodes,
    6 x 6 springs between nodes, lumped masses and point loads at points fixed to nodes.

    The first load case is always self-weight under ``gravity``; ``load`` adds named cases.
    """

    def __init__(self, gravity=(0.0, 0.0, -9.81)):
        self.gravity = np.asarray(gravity, dtype=float)
        self.points: list = []  # reference point of each node
        self.fixed: list = []
        self.beams: list = []
        self.springs: list = []
        self.masses: list = []
        self.cases: dict = {"gravity": []}

    def node(self, point, fixed: bool = False) -> int:
        self.points.append(np.asarray(point, dtype=float))
        self.fixed.append(bool(fixed))
        return len(self.points) - 1

    def fix(self, node: int) -> None:
        self.fixed[node] = True

    def beam(self, node_a: int, point_a, node_b: int, point_b, side, section: dict, material: dict, name: str = "", half: float = 0.0) -> None:
        """A beam element from ``point_a`` (fixed to ``node_a``) to ``point_b`` (fixed to ``node_b``).
        ``side``: a direction across the beam (its local y after squaring up). ``section``: area,
        inertia, torsion, kg_per_m. ``half``: distance of the extreme fibre from the axis."""
        a, b = np.asarray(point_a, dtype=float), np.asarray(point_b, dtype=float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-9 or node_a == node_b:
            return
        x = (b - a) / length
        y = np.asarray(side, dtype=float)
        y = y - x * float(y @ x)
        y = y / np.linalg.norm(y)
        axes = np.vstack([x, y, np.cross(x, y)])
        turn = np.zeros((12, 12))
        for i in range(4):
            turn[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = axes
        rigid = np.zeros((12, 12))
        rigid[:6, :6] = _offset(a - self.points[node_a])
        rigid[6:, 6:] = _offset(b - self.points[node_b])
        e, g = material["youngs"], material["shear"]
        stiffness = beam_stiffness(length, e * section["area"], e * section["inertia"], e * section["inertia"], g * section["torsion"])
        mass = beam_mass(length, section["kg_per_m"], 2.0 * section["inertia"] / section["area"])
        load = beam_uniform_load(length, axes @ (section["kg_per_m"] * self.gravity))
        self.beams.append({"name": name, "nodes": (node_a, node_b), "length": length, "map": turn @ rigid, "k": stiffness, "m": mass, "load": load, "section": section, "half": half, "start": a, "axis": x})

    def spring(self, node_a: int, node_b: int, anchor, k_move, k_turn, name: str = "", axis=None, driven: str = "", inertia_move=None, inertia_turn=None) -> None:
        """A 6 x 6 spring at ``anchor`` between two nodes: 3 x 3 stiffness against relative movement
        [N/m] and against relative turning [N m/rad], in the world frame. ``inertia_*``: reflected
        rotor inertia of the drive, acting on the same relative motion."""
        anchor = np.asarray(anchor, dtype=float)
        relative = np.hstack([-_offset(anchor - self.points[node_a]), _offset(anchor - self.points[node_b])])
        k = np.zeros((6, 6))
        k[:3, :3], k[3:, 3:] = k_move, k_turn
        m = np.zeros((6, 6))
        if inertia_move is not None:
            m[:3, :3] = inertia_move
        if inertia_turn is not None:
            m[3:, 3:] = inertia_turn
        self.springs.append({"name": name, "nodes": (node_a, node_b), "map": relative, "k": k, "m": m, "axis": None if axis is None else np.asarray(axis, dtype=float), "driven": driven})

    def mass(self, node: int, point, mass: float, inertia=None) -> None:
        """A rigid mass with its centre at ``point``; ``inertia`` about that centre, world axes."""
        self.masses.append((node, np.asarray(point, dtype=float), float(mass), np.zeros((3, 3)) if inertia is None else np.asarray(inertia, dtype=float)))

    def load(self, case: str, node: int, point, force, moment=(0.0, 0.0, 0.0)) -> None:
        self.cases.setdefault(case, []).append((node, np.asarray(point, dtype=float), np.asarray(force, dtype=float), np.asarray(moment, dtype=float)))

    @staticmethod
    def _dofs(nodes) -> np.ndarray:
        return np.concatenate([np.arange(6 * n, 6 * n + 6) for n in nodes])

    def assemble(self) -> tuple:
        size = 6 * len(self.points)
        k, m = np.zeros((size, size)), np.zeros((size, size))
        names = list(self.cases)
        f = np.zeros((size, len(names)))
        for beam in self.beams:
            dofs = self._dofs(beam["nodes"])
            k[np.ix_(dofs, dofs)] += beam["map"].T @ beam["k"] @ beam["map"]
            m[np.ix_(dofs, dofs)] += beam["map"].T @ beam["m"] @ beam["map"]
            f[dofs, 0] += beam["map"].T @ beam["load"]
        for spring in self.springs:
            dofs = self._dofs(spring["nodes"])
            k[np.ix_(dofs, dofs)] += spring["map"].T @ spring["k"] @ spring["map"]
            m[np.ix_(dofs, dofs)] += spring["map"].T @ spring["m"] @ spring["map"]
        for node, point, mass, inertia in self.masses:
            dofs = self._dofs([node])
            rigid = _offset(point - self.points[node])
            local = np.zeros((6, 6))
            local[:3, :3], local[3:, 3:] = mass * np.eye(3), inertia
            m[np.ix_(dofs, dofs)] += rigid.T @ local @ rigid
            f[dofs, 0] += rigid.T @ np.concatenate([mass * self.gravity, np.zeros(3)])
        for index, name in enumerate(names):
            for node, point, force, moment in self.cases[name]:
                f[self._dofs([node]), index] += _offset(point - self.points[node]).T @ np.concatenate([force, moment])
        return k, m, f

    def solve(self) -> "Solution":
        k, m, f = self.assemble()
        free_dofs = np.array([6 * n + i for n in range(len(self.points)) if not self.fixed[n] for i in range(6)], dtype=int)
        u = np.zeros_like(f)
        if free_dofs.size:
            kff = k[np.ix_(free_dofs, free_dofs)]
            scale = 1.0 / np.sqrt(np.diag(kff))  # metres and radians side by side: scale before solving
            scaled = kff * scale[:, None] * scale[None, :]
            x = np.linalg.solve(scaled, f[free_dofs] * scale[:, None])
            x += np.linalg.solve(scaled, f[free_dofs] * scale[:, None] - scaled @ x)  # one refinement step
            u[free_dofs] = x * scale[:, None]
        return Solution(self, k, m, f, u, free_dofs)


class Solution:
    def __init__(self, frame: Frame, k, m, f, u, free_dofs):
        self.frame, self.k, self.m, self.f, self.u, self.free = frame, k, m, f, u, free_dofs
        self.names = list(frame.cases)

    def combine(self, weights: dict) -> np.ndarray:
        """Displacements of a weighted sum of load cases, e.g. ``combine({"gravity": 1, "tip": 4.9})``."""
        return sum(weight * self.u[:, self.names.index(name)] for name, weight in weights.items())

    def moved(self, u: np.ndarray, node: int, point) -> np.ndarray:
        """Translation of a point fixed to ``node``."""
        return (_offset(np.asarray(point, dtype=float) - self.frame.points[node]) @ u[6 * node : 6 * node + 6])[:3]

    def reaction(self, node: int, about, weights: dict) -> tuple:
        """Force and moment the support at fixed ``node`` puts on the frame, moment taken about ``about``."""
        total = np.zeros(6)
        for name, weight in weights.items():
            index = self.names.index(name)
            total += weight * (self.k[6 * node : 6 * node + 6] @ self.u[:, index] - self.f[6 * node : 6 * node + 6, index])
        force, moment = total[:3], total[3:]
        return force, moment + np.cross(self.frame.points[node] - np.asarray(about, dtype=float), force)

    def beam_stress(self, u: np.ndarray, self_weight: float = 1.0, samples: int = 9) -> list:
        """Per beam element: the largest normal stress over ``samples`` sections, as
        (name, stress, distance of that section from the element's first end, axial force, bending
        moment, torque). Stress = (|My| + |Mz|) c / I + |N| / A: the corner fibre of a square section."""
        out = []
        for beam in self.frame.beams:
            ends = beam["k"] @ (beam["map"] @ u[self.frame._dofs(beam["nodes"])]) - self_weight * beam["load"]
            force, moment = ends[:3], ends[3:6]
            q = self_weight * beam["load"][[0, 1, 2]] * 2.0 / beam["length"]  # the uniform load back from its nodal forces
            section, best = beam["section"], None
            for x in np.linspace(0.0, beam["length"], samples):
                cut_force = -(force + q * x)
                cut_moment = -(moment + np.array([0.0, x * force[2], -x * force[1]]) + np.array([0.0, x * x * q[2] / 2, -x * x * q[1] / 2]))
                bending = abs(cut_moment[1]) + abs(cut_moment[2])
                stress = bending * beam["half"] / section["inertia"] + abs(cut_force[0]) / section["area"]
                if best is None or stress > best[1]:
                    best = (beam["name"], float(stress), float(x), float(cut_force[0]), float(math.hypot(cut_moment[1], cut_moment[2])), float(cut_moment[0]))
            out.append(best)
        return out

    def energies(self, u: np.ndarray) -> dict:
        """Strain energy by where it sits: ("beam", name), ("drive", name), ("bearing", name)."""
        out: dict = {}
        for beam in self.frame.beams:
            local = beam["map"] @ u[self.frame._dofs(beam["nodes"])]
            out[("beam", beam["name"])] = out.get(("beam", beam["name"]), 0.0) + 0.5 * float(local @ beam["k"] @ local)
        for spring in self.frame.springs:
            gap = spring["map"] @ u[self.frame._dofs(spring["nodes"])]
            total = 0.5 * float(gap @ spring["k"] @ gap)
            drive = 0.0
            if spring["axis"] is not None:
                part = gap[3:] if spring["driven"] == "turn" else gap[:3]
                block = spring["k"][3:, 3:] if spring["driven"] == "turn" else spring["k"][:3, :3]
                along = float(part @ spring["axis"])
                drive = 0.5 * float(spring["axis"] @ block @ spring["axis"]) * along * along
            out[("drive", spring["name"])] = out.get(("drive", spring["name"]), 0.0) + drive
            out[("bearing", spring["name"])] = out.get(("bearing", spring["name"]), 0.0) + max(0.0, total - drive)
        return out

    def shares(self, u: np.ndarray, unit: np.ndarray) -> dict:
        """How much of a point's movement each flexible member accounts for (unit-load method).
        ``unit``: the displacements under a unit force at that point, in the direction asked about.
        The values add up to the point's movement in that direction under ``u`` [m]."""
        out: dict = {}
        for beam in self.frame.beams:
            dofs = self.frame._dofs(beam["nodes"])
            a, b = beam["map"] @ unit[dofs], beam["map"] @ u[dofs]
            out[("beam", beam["name"])] = out.get(("beam", beam["name"]), 0.0) + float(a @ beam["k"] @ b)
        for spring in self.frame.springs:
            dofs = self.frame._dofs(spring["nodes"])
            a, b = spring["map"] @ unit[dofs], spring["map"] @ u[dofs]
            total, drive = float(a @ spring["k"] @ b), 0.0
            if spring["axis"] is not None:
                pick = slice(3, 6) if spring["driven"] == "turn" else slice(0, 3)
                drive = float(spring["axis"] @ spring["k"][pick, pick] @ spring["axis"]) * float(a[pick] @ spring["axis"]) * float(b[pick] @ spring["axis"])
            out[("drive", spring["name"])] = out.get(("drive", spring["name"]), 0.0) + drive
            out[("bearing", spring["name"])] = out.get(("bearing", spring["name"]), 0.0) + total - drive
        return out

    def frequency(self, extra=()) -> tuple:
        """Lowest natural frequency [Hz] and its mode shape (all degrees of freedom), or (None, None)
        when nothing can move. ``extra``: point masses (node, point, kg) added for this call only."""
        if not self.free.size:
            return None, None
        m = self.m
        if extra:
            m = m.copy()
            for node, point, mass in extra:
                dofs = Frame._dofs([node])
                rigid = _offset(np.asarray(point, dtype=float) - self.frame.points[node])[:3]
                m[np.ix_(dofs, dofs)] += mass * rigid.T @ rigid
        kff, mff = self.k[np.ix_(self.free, self.free)], m[np.ix_(self.free, self.free)]
        scale = 1.0 / np.sqrt(np.diag(kff))
        kff, mff = kff * scale[:, None] * scale[None, :], mff * scale[:, None] * scale[None, :]
        try:
            lower = np.linalg.cholesky(kff)
        except np.linalg.LinAlgError:
            return None, None
        half = np.linalg.solve(lower, mff)
        flexibility = np.linalg.solve(lower, half.T).T  # L^-1 M L^-T: its largest eigenvalue is 1 / omega_1^2
        values, vectors = np.linalg.eigh(0.5 * (flexibility + flexibility.T))
        if values[-1] <= 0.0:
            return None, None
        shape = np.zeros(self.k.shape[0])
        shape[self.free] = np.linalg.solve(lower.T, vectors[:, -1]) * scale
        return 1.0 / (2.0 * math.pi * math.sqrt(values[-1])), shape


# -- the design as a MuJoCo model ------------------------------------------------------------------


def _hull_inertia(points) -> tuple:
    """(centroid, inertia tensor about it for a unit mass) of the convex hull of ``points``, exact:
    the hull is cut into tetrahedra from its faces."""
    cloud = np.asarray(points, dtype=float)
    origin = cloud.mean(axis=0)
    volume, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for face in free.hull_faces(points):
        a = cloud[face[0]] - origin
        for i in range(1, len(face) - 1):
            b, c = cloud[face[i]] - origin, cloud[face[i + 1]] - origin
            piece = float(a @ np.cross(b, c)) / 6.0
            total = a + b + c
            volume += piece
            first += piece * total / 4.0
            second += piece / 20.0 * (np.outer(a, a) + np.outer(b, b) + np.outer(c, c) + np.outer(total, total))
    centre = first / volume
    second = second / volume - np.outer(centre, centre)
    return origin + centre, np.trace(second) * np.eye(3) - second


def _geom_lump(geom) -> tuple:
    """(centre, inertia tensor about it for a unit mass) of one kit solid, in its part's frame."""
    turn, shift = tf.euler_xyz_deg(geom.euler), np.asarray(geom.pos, dtype=float)
    if geom.shape == "hull":
        centre, inertia = _hull_inertia(geom.points)
        return turn @ centre + shift, turn @ inertia @ turn.T
    if geom.shape == "sphere":
        moments = np.full(3, 0.4 * geom.size[0] ** 2)
    elif geom.shape == "cylinder":
        across = geom.size[0] ** 2 / 4.0 + geom.size[1] ** 2 / 12.0
        moments = np.array([across, across, geom.size[0] ** 2 / 2.0])
    else:
        a, b, c = geom.size
        moments = np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 12.0
    return shift, (turn * moments) @ turn.T


class Robot:
    """A design compiled exactly as the package compiles it (collision bodies, joints, actuators),
    alone on an empty bench, with the bookkeeping the checks need."""

    def __init__(self, source):
        if isinstance(source, Design):
            source = source.source
        design, issues = load_design(source)
        if design is None:
            raise VerifyError("The design does not assemble, so there is nothing to verify:\n" + "\n".join("  " + str(i) for i in issues))
        self.design, self.issues = design, issues
        previous = os.environ.get("RBB_CAD")
        os.environ["RBB_CAD"] = "0"  # the drawn meshes weigh nothing and touch nothing: leave them out
        try:
            self.compiled = compile_robot(design)
        finally:
            if previous is None:
                del os.environ["RBB_CAD"]
            else:
                os.environ["RBB_CAD"] = previous
        xml = (
            '<mujoco model="rbb_verify">\n  <compiler angle="radian" autolimits="true"/>\n' + labware.defaults_xml() + "\n  <worldbody>\n"
            '    <geom name="bench" class="world" type="plane" size="3 3 0.1"/>\n' + self.compiled.bodies_xml + "\n  </worldbody>\n" + self.compiled.extras_xml + "\n</mujoco>\n"
        )
        self.model = model = mujoco.MjModel.from_xml_string(xml)
        self.data = data = mujoco.MjData(model)
        self.gravity = np.array(model.opt.gravity, dtype=float)
        self.g = float(np.linalg.norm(self.gravity))
        parts = design.parts

        # where every (part, group) is, and what it weighs: the compiler's own split of the mass
        self.group_body: dict = {}
        self.group_geoms: dict = {}
        self.lumps: dict = {}  # (part, group) -> (mass, centre, inertia about the centre), in the part's frame
        for part in parts.values():
            for group, group_mass in part.build.groups.items():
                indices = [i for i, geom in enumerate(part.build.geoms) if geom.group == group]
                volume = sum(part.build.geoms[i].volume for i in indices) or 1.0
                masses = [group_mass * part.build.geoms[i].volume / volume for i in indices]
                pieces = [_geom_lump(part.build.geoms[i]) for i in indices]
                centre = sum(m * c for m, (c, _) in zip(masses, pieces)) / group_mass
                inertia = sum(m * (unit + float((c - centre) @ (c - centre)) * np.eye(3) - np.outer(c - centre, c - centre)) for m, (c, unit) in zip(masses, pieces))
                self.lumps[(part.id, group)] = (float(group_mass), centre, inertia)
                self.group_geoms[(part.id, group)] = [model.geom(f"{PREFIX}{part.id}/{i}").id for i in indices]
                self.group_body[(part.id, group)] = int(model.geom_bodyid[self.group_geoms[(part.id, group)][0]])
        self.root_body = {root: model.body(name).id for name, root in self.compiled.root_body.items()}

        # joints and what drives them
        drive_of = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu) if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.joints: list = []
        for part in parts.values():
            spec = part.build.actuator
            for joint in part.build.joints:
                if joint.kind == "fixed":
                    continue
                name = part.id + (f".{joint.name}" if joint.name else "")
                jid = model.joint(PREFIX + name).id
                actuator = drive_of.get(jid)
                entry = {
                    "name": name,
                    "part": part.id,
                    "type": part.type,
                    "jid": jid,
                    "dof": int(model.jnt_dofadr[jid]),
                    "qadr": int(model.jnt_qposadr[jid]),
                    "turns": joint.kind == "revolute",
                    "range": tuple(float(v) for v in model.jnt_range[jid]) if model.jnt_limited[jid] else None,
                    "kind": spec.kind if actuator is not None and spec is not None else "passive",
                    "limit": None,
                    "gain": 0.0,
                    "command": None,
                    "sides": ((part.id, joint.parent), (part.id, joint.child)),
                    "armature": float(model.dof_armature[model.jnt_dofadr[jid]]),
                }
                spring = float(model.jnt_stiffness[jid])
                if actuator is not None:
                    gear = abs(float(model.actuator_gear[actuator, 0]))
                    if model.actuator_forcelimited[actuator]:
                        entry["limit"] = gear * float(np.abs(model.actuator_forcerange[actuator]).min())
                    entry["gain"] = gear * gear * max(0.0, -float(model.actuator_biasprm[actuator, 1]))  # position gain kp, at the joint
                    if model.actuator_ctrllimited[actuator]:
                        entry["command"] = tuple(float(v) for v in model.actuator_ctrlrange[actuator])
                entry["stiffness"] = entry["gain"] + spring  # along the driven axis [N m/rad or N/m]
                self.joints.append(entry)

        # the reference configuration (what Design.pose describes) and the start pose
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        self.q_zero = data.qpos.copy()
        self._zero_pos, self._zero_mat = data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy()
        self.q_start = self.q_zero.copy()
        for name, value in self.compiled.joint_init.items():
            self.q_start[model.joint(name).qposadr[0]] = value
        self.mate = {part.id: parts[part.attach.parent].port_world(parts[part.attach.parent].build.port(part.attach.port), part.attach.offset)[1] for part in parts.values() if part.attach is not None}
        self.subtree = {part.id: self._subtree(part.id) for part in parts.values()}
        self.stations: dict = {}
        self.pose(self.q_start)

    def _subtree(self, part_id: str) -> list:
        out, frontier = [], [part_id]
        while frontier:
            current = frontier.pop()
            out.append(current)
            frontier.extend(self.design.parts[current].children)
        return out

    # -- kinematics -----------------------------------------------------------------------------

    def pose(self, qpos) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def carry(self, key, point) -> np.ndarray:
        """Where a point given in the world at the reference configuration is now, riding on (part, group)."""
        body = self.group_body[key]
        turn = self.data.xmat[body].reshape(3, 3) @ self._zero_mat[body].T
        return turn @ (np.asarray(point, dtype=float) - self._zero_pos[body]) + self.data.xpos[body]

    def turn(self, key) -> np.ndarray:
        body = self.group_body[key]
        return self.data.xmat[body].reshape(3, 3) @ self._zero_mat[body].T

    def lump(self, key) -> tuple:
        """(mass, centre, inertia about the centre in world axes) of one (part, group) at the current pose."""
        mass, centre, inertia = self.lumps[key]
        part = self.design.parts[key[0]]
        turn = self.turn(key) @ part.pose[0]
        return mass, self.carry(key, tf.apply(part.pose, centre)), turn @ inertia @ turn.T

    def overlap(self) -> float:
        """Deepest overlap [m] between two parts, or of a part with the bench, at the current pose."""
        count = self.data.ncon
        return float(max(0.0, -self.data.contact.dist[:count].min())) if count else 0.0

    # -- beams ----------------------------------------------------------------------------------

    def along(self, part, point) -> float:
        """Distance along a beam's axis of a reference-configuration world point."""
        return float((part.pose[0].T @ (np.asarray(point, dtype=float) - part.pose[1]))[2])

    def set_stations(self, load_points: list) -> None:
        """Cut every beam at its ends, at every attachment and at every load point on it."""
        parts = self.design.parts
        marks = {part.id: [0.0, section["length"]] for part in parts.values() if (section := kit.flex_section(part.type, part.params)) is not None}
        for part in parts.values():
            if part.attach is None:
                continue
            for owner in (part, parts[part.attach.parent]):
                if owner.id in marks:
                    marks[owner.id].append(self.along(owner, self.mate[part.id]))
        for point in load_points:
            if point["part"] in marks:
                marks[point["part"]].append(self.along(parts[point["part"]], point["zero"]))
        self.stations = {}
        for part_id, values in marks.items():
            length = marks[part_id][1]
            kept: list = []
            for z in sorted(min(max(v, 0.0), length) for v in values):
                z = 0.0 if z < STATION_MERGE_M else length if z > length - STATION_MERGE_M else z
                if not kept or z - kept[-1] >= STATION_MERGE_M:
                    kept.append(z)
            self.stations[part_id] = kept

    def item(self, part, group: str, point):
        """What a point on a part is rigidly part of: a station of a beam, or a (part, group)."""
        if part.id in self.stations:
            z = self.along(part, point)
            marks = self.stations[part.id]
            return ("station", part.id, min(range(len(marks)), key=lambda i: abs(marks[i] - z)))
        return (part.id, group)

    def where(self, item) -> np.ndarray:
        if item[0] == "station":
            part = self.design.parts[item[1]]
            return self.carry((part.id, "body"), part.pose[1] + part.pose[0][:, 2] * self.stations[part.id][item[2]])
        return self.lump(item)[1]


# -- load points -----------------------------------------------------------------------------------


def _reach_along(part, axis, origin) -> float:
    """How far the solids of a part reach along ``axis`` from ``origin`` (reference configuration)."""
    far = 0.0
    for geom in part.build.geoms:
        turn, shift = tf.compose(part.pose, (tf.euler_xyz_deg(geom.euler), np.asarray(geom.pos, dtype=float)))
        if geom.shape == "box":
            corners = np.array([[sx * geom.size[0] / 2, sy * geom.size[1] / 2, sz * geom.size[2] / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        elif geom.shape == "cylinder":
            corners = np.array([[sx * geom.size[0], sy * geom.size[0], sz * geom.size[1] / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        elif geom.shape == "hull":
            corners = np.asarray(geom.points, dtype=float)
        else:
            corners = np.array([[0.0, 0.0, s * geom.size[0]] for s in (-1, 1)])
        far = max(far, float(((corners @ turn.T + shift - origin) @ axis).max()))
    return far


def _tool_point(robot: Robot, part, port_name: str | None) -> dict:
    """The point of ``part`` a payload hangs from, in the world at the reference configuration."""
    parts = robot.design.parts
    if port_name is not None:
        port = part.build.port(port_name)
        if port is None:
            raise LoadPointError(f'{part.type} "{part.id}" has no port "{port_name}"; its ports are: {", ".join(p.name for p in part.build.ports)}')
        return {"at": f"{part.id}.{port_name}", "part": part.id, "group": port.group, "zero": part.port_world(port)[1], "what": f"port {port_name}"}
    if part.type == "vacuum_cup":
        return {"at": part.id, "part": part.id, "group": "cup", "zero": tf.apply(part.pose, (0.0, 0.0, kit.SUCTION_REACH_M)), "what": "cup face"}
    if part.type in kit.GRIPPERS:
        jaws = [part.port_world(part.build.port(name))[1] for name in ("jaw_l", "jaw_r")]
        middle, axis = 0.5 * (jaws[0] + jaws[1]), part.pose[0][:, 2]
        fingers = [parts[c] for c in part.children if parts[c].attach.port in ("jaw_l", "jaw_r")]
        reach = max([_reach_along(f, axis, middle) for f in fingers], default=0.0)
        return {"at": part.id, "part": part.id, "group": "palm", "zero": middle + axis * max(0.0, reach - GRASP_BACK_M), "what": "grasp centre, carried by the palm"}
    if part.type == "beam":  # the end it is not held by
        length = float(part.params.get("length", 0.2))
        held = robot.along(part, robot.mate[part.id]) if part.attach is not None else 0.0
        far = 0.0 if held > length / 2 else length
        return {"at": part.id, "part": part.id, "group": "body", "zero": tf.apply(part.pose, (0.0, 0.0, far)), "what": "far end of the beam"}
    if part.build.port("tip") is not None and part.type.startswith("finger"):
        return {"at": part.id, "part": part.id, "group": part.build.port("tip").group, "zero": part.port_world(part.build.port("tip"))[1], "what": "finger tip"}
    group = part.build.ports[0].group if part.build.ports else next(iter(part.build.groups))
    return {"at": part.id, "part": part.id, "group": group, "zero": tf.apply(part.pose, robot.lumps[(part.id, group)][1]), "what": "centre of the part"}


def _depth(robot: Robot, part) -> tuple:
    body, hops = robot.group_body[(part.id, next(iter(part.build.groups)))], 0
    while body > 0:
        body, hops = int(robot.model.body_parentid[body]), hops + 1
    chain, current = 0, part
    while current.attach is not None:
        current, chain = robot.design.parts[current.attach.parent], chain + 1
    return hops, chain


def load_points(robot: Robot, at: str | None) -> tuple:
    """The points a payload is hung from, and a sentence saying how they were chosen."""
    parts = robot.design.parts
    if at:
        part_id, _, port = at.partition(".")
        if part_id not in parts:
            raise LoadPointError(f'--at names "{part_id}", which is not a part of this design; parts are: {", ".join(parts)}')
        return [_tool_point(robot, parts[part_id], port or None)], "given with --at"
    tools = [p for p in parts.values() if p.type == "vacuum_cup" or p.type in kit.GRIPPERS]
    why = "every gripper and vacuum cup"
    if not tools:
        tools = [p for p in parts.values() if not p.children and (p.type == "printed" or p.type.startswith("finger"))]
        why = "every printed part or finger at the end of a chain (the design has no gripper or cup)"
    if not tools:
        leaves = [p for p in parts.values() if not p.children and p.attach is not None] or list(parts.values())
        working = [p for p in leaves if p.build.sensor is None] or leaves
        tools = [max(working, key=lambda p: _depth(robot, p))]
        why = "the part farthest down the chain from its root (the design has no end effector)"
    tools.sort(key=lambda p: tuple(-v for v in _depth(robot, p)))
    if len(tools) > MAX_LOAD_POINTS:
        why += f"; the {MAX_LOAD_POINTS} farthest down the chain of {len(tools)}"
        tools = tools[:MAX_LOAD_POINTS]
    if len(tools) == 1:
        why = {"every gripper and vacuum cup": "the design's end effector"}.get(why, why)
    return [_tool_point(robot, p, None) for p in tools], why


# -- check 1: joint holding loads ------------------------------------------------------------------


def _sample_poses(robot: Robot, count: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    spans = []
    for joint in robot.joints:
        if joint["kind"] in ("gripper", "velocity"):
            continue  # jaws stay at their start gap; wheels turn freely
        low, high = joint["range"] or (-math.pi, math.pi)
        if joint["kind"] == "position" and joint["command"] is not None:
            low, high = max(low, joint["command"][0]), min(high, joint["command"][1])
        spans.append((joint["qadr"], low, high))
    poses = []
    for _ in range(max(0, int(count))):
        q = robot.q_start.copy()
        for address, low, high in spans:
            q[address] = rng.uniform(low, high)
        poses.append(q)
    return poses


def _statics(robot: Robot, points: list, payload: float, poses: list) -> dict:
    """For the start pose and every sampled pose: the load on every joint, per load point; the
    overlap; the centre of mass of every root's tree; where the load points are."""
    model, data = robot.model, robot.data
    all_poses = [robot.q_start] + poses
    loads = np.zeros((len(all_poses), len(points), model.nv))
    overlap = np.zeros(len(all_poses))
    centres = {root: np.zeros((len(all_poses), 3)) for root in robot.root_body}
    spots = np.zeros((len(all_poses), len(points), 3))
    jac = np.zeros((3, model.nv))
    for index, q in enumerate(all_poses):
        robot.pose(q)
        overlap[index] = robot.overlap()
        hold = data.qfrc_bias - data.qfrc_passive  # what the drives must supply for gravity (and joint springs)
        for root, body in robot.root_body.items():
            centres[root][index] = data.subtree_com[body]
        for k, point in enumerate(points):
            now = robot.carry((point["part"], point["group"]), point["zero"])
            spots[index, k] = now
            mujoco.mj_jac(model, data, jac, None, now, robot.group_body[(point["part"], point["group"])])
            loads[index, k] = hold - jac.T @ (payload * robot.gravity)
    robot.pose(robot.q_start)
    kept = overlap <= POSE_OVERLAP_M
    kept[0] = True
    filtered = True
    if len(all_poses) > 1 and kept[1:].sum() == 0:
        kept[:], filtered = True, False
    return {"poses": all_poses, "loads": loads, "overlap": overlap, "kept": kept, "filtered": filtered, "centres": centres, "spots": spots}


def _bigger_servo(current: str, need: float) -> str | None:
    index = SERVO_ORDER.index(current)
    for name in SERVO_ORDER[index + 1 :]:
        if kit.SERVOS[name][4] * THRESHOLDS["joint_use"][0] >= need:
            return name
    return None


def _check_joints(robot: Robot, points: list, statics: dict) -> dict:
    loads, kept = np.abs(statics["loads"]), statics["kept"]
    rows, fixes, status = [], [], "PASS"
    by_part: dict = {}
    for joint in robot.joints:
        by_part.setdefault(joint["part"], []).append(joint)
    worst_pose, worst_use = 0, -1.0
    for part_id, joints in by_part.items():
        dofs = [j["dof"] for j in joints]
        table = loads[:, :, dofs].max(axis=2)  # pose x load point
        table = np.where(kept[:, None], table, -1.0)
        pose, point = np.unravel_index(int(table.argmax()), table.shape)
        joint = joints[0]
        unit = "N m" if joint["turns"] else "N"
        row = {"joint": part_id, "type": joint["type"], "drive": joint["kind"], "unit": unit, "start": _sig(table[0].max()), "worst": _sig(table[pose, point]), "worst_pose": int(pose), "worst_at": points[point]["at"], "limit": None, "use": None, "status": "-"}
        if joint["kind"] in ("position", "gripper") and joint["limit"]:
            use = float(table[pose, point]) / joint["limit"]
            row.update(limit=_sig(joint["limit"]), use=_sig(use), status=_grade_high(use, "joint_use"))
            status = _worse(status, row["status"])
            if use > worst_use:
                worst_pose, worst_use = int(pose), use
            if row["status"] != "PASS":
                held = f"{joint['type']} at `{part_id}` holds {table[pose, point]:.3g} {unit} of its {joint['limit']:g} {unit} ({use * 100:.0f} %)"
                if joint["type"] in SERVO_ORDER:
                    bigger = _bigger_servo(joint["type"], float(table[pose, point]))
                    fixes.append(held + (f": use {bigger} ({kit.SERVOS[bigger][4]:g} N m) or shorten the arm" if bigger else ": no servo in the kit holds this with margin; shorten the arm, lighten what it carries or balance it"))
                elif joint["type"] in JOINT_ORDER:
                    bigger = next((name for name in JOINT_ORDER[JOINT_ORDER.index(joint["type"]) + 1 :] if kit.JOINTS[name][3] * THRESHOLDS["joint_use"][0] >= float(table[pose, point])), None)
                    fixes.append(held + (f": use {bigger} ({kit.JOINTS[bigger][3]:g} N m) or shorten the arm" if bigger else ": no joint module in the kit holds this with margin; shorten the arm, lighten what it carries or balance it"))
                elif joint["type"] == "turntable":
                    fixes.append(held + ": balance the load over its axis, or keep the axis upright")
                elif joint["type"] == "linear_stage":
                    fixes.append(held + ": lighten what it lifts, or lay the stage so that it does not carry the weight along its travel")
                else:
                    fixes.append(held + ": lighten what it carries")
        elif joint["kind"] == "velocity":
            row.update(limit=_sig(joint["limit"]) if joint["limit"] else None, note="wheel drive: reported, not judged")
        else:
            row["note"] = "free joint: nothing holds it; it settles where this load is zero"
        rows.append(row)
    hardest = {joint["name"]: _sig(statics["poses"][worst_pose][joint["qadr"]]) for joint in robot.joints}
    return {"status": status, "rows": rows, "fixes": fixes, "worst_pose": worst_pose, "worst_use": _sig(max(worst_use, 0.0)), "worst_pose_joints": hardest}


# -- checks 2 and 3: the frame ---------------------------------------------------------------------


class _Union:
    def __init__(self):
        self.leader: dict = {}

    def add(self, item) -> None:
        self.leader.setdefault(item, item)

    def find(self, item):
        while self.leader[item] != item:
            self.leader[item] = self.leader[self.leader[item]]
            item = self.leader[item]
        return item

    def join(self, a, b) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.leader[b] = a


def build_frame(robot: Robot, points: list, lock_joints: bool) -> tuple:
    """The frame model of the design at the robot's current pose. Returns (frame, node of every
    item, list of joints that had to be locked because nothing holds them)."""
    design, data = robot.design, robot.data
    parts = design.parts
    union = _Union()
    for part in parts.values():
        if part.id in robot.stations:
            for index in range(len(robot.stations[part.id])):
                union.add(("station", part.id, index))
        else:
            for group in part.build.groups:
                union.add((part.id, group))
    for part in parts.values():
        if part.attach is not None:
            parent = parts[part.attach.parent]
            union.join(robot.item(parent, parent.build.port(part.attach.port).group, robot.mate[part.id]), robot.item(part, part.build.port(part.attach.with_port).group, robot.mate[part.id]))
        for joint in part.build.joints:
            if joint.kind == "fixed":
                union.join((part.id, joint.parent), (part.id, joint.child))
    sprung, locked = [], []
    for joint in robot.joints:
        if lock_joints or joint["stiffness"] <= 0.0:
            union.join(*joint["sides"])
            if joint["stiffness"] <= 0.0:
                locked.append(joint["name"])
        else:
            sprung.append(joint)

    frame = Frame(robot.gravity)
    nodes: dict = {}

    def node(item) -> int:
        leader = union.find(item)
        if leader not in nodes:
            nodes[leader] = frame.node(robot.where(leader))
        return nodes[leader]

    for item in list(union.leader):
        node(item)
    for root in design.roots:
        frame.fix(node((root.id, root.build.ports[0].group if root.build.ports else next(iter(root.build.groups)))))
    aluminium = kit.STRUCTURAL["aluminium"]
    for part in parts.values():
        if part.id in robot.stations:
            section = kit.flex_section(part.type, part.params)
            across = robot.turn((part.id, "body")) @ part.pose[0][:, 0]
            marks = robot.stations[part.id]
            for index in range(len(marks) - 1):
                a, b = ("station", part.id, index), ("station", part.id, index + 1)
                frame.beam(node(a), robot.where(a), node(b), robot.where(b), across, section, aluminium, part.id, section["half"])
        else:
            for group in part.build.groups:
                mass, centre, inertia = robot.lump((part.id, group))
                frame.mass(node((part.id, group)), centre, mass, inertia)
    for joint in sprung:
        axis = np.array(data.xaxis[joint["jid"]], dtype=float)
        across, tilt = ASSUMED_BEARINGS.get(joint["type"], ASSUMED_BEARINGS[""])
        along, off = np.outer(axis, axis), np.eye(3) - np.outer(axis, axis)
        if joint["turns"]:
            k_move, k_turn = across * np.eye(3), joint["stiffness"] * along + tilt * off
            frame.spring(node(joint["sides"][0]), node(joint["sides"][1]), data.xanchor[joint["jid"]], k_move, k_turn, joint["name"], axis, "turn", None, joint["armature"] * along)
        else:
            k_move, k_turn = joint["stiffness"] * along + across * off, tilt * np.eye(3)
            frame.spring(node(joint["sides"][0]), node(joint["sides"][1]), data.xanchor[joint["jid"]], k_move, k_turn, joint["name"], axis, "move", joint["armature"] * along, None)
    for index, point in enumerate(points):
        item = robot.item(parts[point["part"]], point["group"], point["zero"])
        frame.load(f"p{index}", node(item), robot.carry((point["part"], point["group"]), point["zero"]), (0.0, 0.0, -1.0))
    return frame, node, locked


def _analyse_pose(robot: Robot, points: list, payload: float, label: str) -> dict:
    """Both frame solves (with joint give, and joints locked) at the robot's current pose."""
    parts = robot.design.parts
    weight = payload * robot.g
    soft_frame, soft_node, locked = build_frame(robot, points, False)
    hard_frame, hard_node, _ = build_frame(robot, points, True)
    soft, hard = soft_frame.solve(), hard_frame.solve()
    out = {"pose": label, "points": [], "beams": [], "reactions": [], "locked_free_joints": locked}
    beams: dict = {}
    for index, point in enumerate(points):
        item = robot.item(parts[point["part"]], point["group"], point["zero"])
        now = robot.carry((point["part"], point["group"]), point["zero"])
        case = f"p{index}"
        moved = {}
        for name, solution, node in (("total", soft, soft_node), ("structure", hard, hard_node)):
            both = solution.combine({"gravity": 1.0, case: weight})
            moved[name] = solution.moved(both, node(item), now)
            moved[name + "_unit"] = solution.moved(solution.combine({case: 1.0}), node(item), now)
            for beam, stress, x, axial, bending, torque in solution.beam_stress(both):
                if name == "total" and (beam not in beams or stress > beams[beam]["stress"]):
                    beams[beam] = {"stress": stress, "axial": axial, "bending": bending, "torque": torque, "with_payload_at": point["at"]}
        unit, unit_hard = -float(moved["total_unit"][2]), -float(moved["structure_unit"][2])
        shares = soft.shares(soft.combine({"gravity": 1.0, case: weight}), soft.combine({case: 1.0}))  # of the drop: the unit load points down
        shares = {(_spring_kind(robot, kind, name), name): value for (kind, name), value in shares.items()}
        drop = -float(moved["total"][2])
        top = sorted(((value / drop, kind, name) for (kind, name), value in shares.items() if abs(drop) > 1e-9 and value / drop >= 0.05), reverse=True)[:4]
        drives = sum(value for (kind, _), value in shares.items() if kind == "drive")
        out["points"].append(
            {
                "at": point["at"],
                "position_m": _sig(now),
                "deflection_mm": _sig(1000 * np.linalg.norm(moved["total"])),
                "droop_mm": _sig(-1000 * moved["total"][2]),
                "deflection_structure_mm": _sig(1000 * np.linalg.norm(moved["structure"])),
                "droop_structure_mm": _sig(-1000 * moved["structure"][2]),
                "droop_drives_mm": _sig(1000 * drives),  # the part the simulator also shows: its beams and bearings are rigid
                "droop_per_newton_mm": _sig(1000 * unit),
                "droop_per_newton_structure_mm": _sig(1000 * unit_hard),
                "payload_droop_mm": _sig(1000 * unit * weight),
                "payload_droop_structure_mm": _sig(1000 * unit_hard * weight),
                "stiffness_n_per_mm": _sig(0.001 / unit) if unit > 1e-12 else None,
                "stiffness_structure_n_per_mm": _sig(0.001 / unit_hard) if unit_hard > 1e-12 else None,
                "from": [{"share": _sig(share, 3), "kind": kind, "part": name} for share, kind, name in top],
            }
        )
    yield_stress = kit.STRUCTURAL["aluminium"]["yield"]
    for beam, row in beams.items():
        factor = yield_stress / row["stress"] if row["stress"] > 0 else math.inf
        out["beams"].append(
            {
                "beam": beam,
                "section_mm": int(round(2000 * kit.flex_section(parts[beam].type, parts[beam].params)["half"])),
                "kind": "beam" if parts[beam].type == "beam" else "tube",
                "length_m": _sig(kit.flex_section(parts[beam].type, parts[beam].params)["length"]),
                "stress_mpa": _sig(row["stress"] / 1e6),
                "safety_factor": _sig(min(factor, 1e6)),
                "bending_nm": _sig(row["bending"]),
                "axial_n": _sig(row["axial"]),
                "torque_nm": _sig(row["torque"]),
                "with_payload_at": row["with_payload_at"],
                "status": _grade_low(factor, "safety_factor"),
            }
        )
    worst = max(range(len(points)), key=lambda i: out["points"][i]["deflection_mm"] or 0.0)
    out["governing"] = points[worst]["at"]
    for root in robot.design.roots:
        item = (root.id, root.build.ports[0].group if root.build.ports else next(iter(root.build.groups)))
        about = robot.carry(item, root.pose[1])
        force, moment = soft.reaction(soft_node(item), about, {"gravity": 1.0, f"p{worst}": weight})
        out["reactions"].append({"root": root.id, "fixed": root.build.root == "fixed", "force_n": _sig(force), "moment_nm": _sig(moment), "overturning_nm": _sig(math.hypot(moment[0], moment[1]))})
    # first natural frequency, with the payload on board at the governing load point
    item = robot.item(parts[points[worst]["part"]], points[worst]["group"], points[worst]["zero"])
    spot = robot.carry((points[worst]["part"], points[worst]["group"]), points[worst]["zero"])
    out["frequency"] = {}
    for name, solution, node in (("total", soft, soft_node), ("structure", hard, hard_node)):
        hertz, shape = solution.frequency([(node(item), spot, payload)] if payload > 0 else ())
        mover = None
        if shape is not None:
            # the part whose own centre swings farthest in the mode
            best = -1.0
            for part in parts.values():
                if part.id in robot.stations:
                    ends = [("station", part.id, 0), ("station", part.id, len(robot.stations[part.id]) - 1)]
                    swing = max(float(np.linalg.norm(solution.moved(shape, node(e), robot.where(e)))) for e in ends)
                else:
                    swing = max(float(np.linalg.norm(solution.moved(shape, node((part.id, g)), robot.lump((part.id, g))[1]))) for g in part.build.groups)
                if swing > best * 1.0001:
                    best, mover = swing, part.id
        gives = None
        if shape is not None:
            stored = solution.energies(shape)
            if stored:
                kind, where = max(stored, key=stored.get)
                gives = {"kind": _spring_kind(robot, kind, where), "part": where, "share": _sig(stored[(kind, where)] / (sum(stored.values()) or 1.0), 3)}
        out["frequency"][name] = {"hz": None if hertz is None else _sig(hertz), "moves_most": mover, "gives_most": gives}
    return out


def _spring_kind(robot: Robot, kind: str, name: str) -> str:
    """A "drive" that is really the return spring of a free hinge is called a spring."""
    if kind == "drive" and next(j for j in robot.joints if j["name"] == name)["kind"] not in ("position", "gripper"):
        return "spring"
    return kind


def _next_section(section: int, factor: float) -> int | None:
    """The smallest larger section that brings a bending safety factor above the warning level."""
    now = (section / 2000.0) / kit.BEAM_SECTIONS[section]["inertia"]
    for side in sorted(kit.BEAM_SECTIONS):
        if side > section and factor * now / ((side / 2000.0) / kit.BEAM_SECTIONS[side]["inertia"]) >= THRESHOLDS["safety_factor"][0]:
            return side
    return None


def _check_frame(robot: Robot, analyses: list, payload: float) -> dict:
    parts = robot.design.parts
    status, fixes = "PASS", []
    worst_droop, worst_point, worst_pose = 0.0, None, None
    for analysis in analyses:
        for point in analysis["points"]:
            if (point["deflection_mm"] or 0.0) >= worst_droop:
                worst_droop, worst_point, worst_pose = point["deflection_mm"] or 0.0, point, analysis["pose"]
    droop_status = _grade_high(worst_droop, "droop_mm")
    status = _worse(status, droop_status)
    if droop_status != "PASS" and worst_point is not None:
        said = f"the load point `{worst_point['at']}` moves {worst_droop:.3g} mm under self-weight" + (f" plus {payload:g} kg" if payload else "") + f" ({worst_pose})"
        if worst_point["from"]:
            top = worst_point["from"][0]
            if top["kind"] == "beam" and parts[top["part"]].type != "beam":
                fixes.append(said + f"; {top['share'] * 100:.0f} % of the give is bending of the tube of `{top['part']}`: use the next size up, or shorten it")
            elif top["kind"] == "beam":
                side = int(parts[top["part"]].params.get("section", 20))
                bigger = [s for s in sorted(kit.BEAM_SECTIONS) if s > side]
                fixes.append(said + f"; {top['share'] * 100:.0f} % of the give is bending of beam `{top['part']}`: " + (f"use a {bigger[0]} mm section for it, or shorten it" if bigger else "shorten it or brace it"))
            elif top["kind"] == "spring":
                joint = next(j for j in robot.joints if j["name"] == top["part"])
                fixes.append(said + f"; {top['share'] * 100:.0f} % of the give is the return spring of `{joint['part']}` ({joint['stiffness']:.3g} N m/rad): use a stiffer spring there, or a driven joint")
            elif top["kind"] == "drive":
                joint = next(j for j in robot.joints if j["name"] == top["part"])
                unit = "N m/rad" if joint["turns"] else "N/m"
                hint = "a larger servo holds position more stiffly, or shorten what hangs from it" if joint["type"] in SERVO_ORDER else "a larger joint module holds position more stiffly, or shorten what hangs from it" if joint["type"] in JOINT_ORDER else "lighten or shorten what hangs from it"
                fixes.append(said + f"; {top['share'] * 100:.0f} % of the give is the drive of `{joint['part']}` yielding ({joint['type']}, {joint['stiffness']:.3g} {unit}): {hint}, or correct for the sag in the controller")
            else:
                joint = next(j for j in robot.joints if j["name"] == top["part"])
                fixes.append(said + f"; {top['share'] * 100:.0f} % of the give is in the bearing of `{joint['part']}` (assumed stiffness): bring the load closer to that joint's axis")
        else:
            fixes.append(said + ": stiffen the chain that carries it")
    for analysis in analyses:
        for beam in analysis["beams"]:
            status = _worse(status, beam["status"])
            if beam["status"] != "PASS" and not any(f"`{beam['beam']}`" in fix and "safety factor" in fix for fix in fixes):
                if beam.get("kind") == "tube":
                    fixes.append(f"the tube of `{beam['beam']}` has safety factor {beam['safety_factor']:.3g} against yield ({beam['stress_mpa']:.3g} MPa): use the next size up, or shorten it")
                    continue
                bigger = _next_section(beam["section_mm"], beam["safety_factor"])
                fixes.append(f"beam `{beam['beam']}` has safety factor {beam['safety_factor']:.3g} against yield ({beam['stress_mpa']:.3g} MPa): " + (f"use a {bigger} mm beam for `{beam['beam']}`" if bigger else f"no section in the kit is enough; shorten `{beam['beam']}` or cut the load on it"))
    return {"status": status, "poses": analyses, "fixes": fixes, "worst_deflection_mm": _sig(worst_droop)}


def _check_frequency(analyses: list) -> dict:
    start = analyses[0]["frequency"]
    hertz, structure = start["total"]["hz"], start["structure"]["hz"]
    status, fixes = "PASS", []
    if hertz is not None:
        status = _grade_low(hertz, "frequency_hz")
        if status != "PASS":
            gives = start["total"]["gives_most"]
            what = {"beam": "the bending of beam `%s`: use a larger section or shorten it", "drive": "the drive of `%s` giving way: use a stiffer (larger) actuator there", "spring": "the return spring of `%s`: use a stiffer spring there, or a driven joint", "bearing": "the bearing of `%s` (assumed stiffness): bring the mass closer to its axis"}[gives["kind"]] % gives["part"]
            fixes.append(f"the slowest sway is {hertz:.3g} Hz, `{start['total']['moves_most']}` swings most and {gives['share'] * 100:.0f} % of the give in it is {what}, or take weight off the far end")
    return {"status": status, "hz": hertz, "structure_hz": structure, "moves_most": start["total"]["moves_most"], "gives_most": start["total"]["gives_most"], "structure_moves_most": start["structure"]["moves_most"], "fixes": fixes}


# -- check 4: tip-over -----------------------------------------------------------------------------


def _ground_points(robot: Robot, root_id: str) -> np.ndarray:
    """Where the tree of a free root touches the bench at the current pose: (n, 2) points."""
    model, data = robot.model, robot.data
    candidates = []
    for part_id in robot.subtree[root_id]:
        for group in robot.design.parts[part_id].build.groups:
            for g in robot.group_geoms[(part_id, group)]:
                centre, mat = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
                kind, size = int(model.geom_type[g]), model.geom_size[g]
                if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    candidates.append(centre - np.array([0.0, 0.0, size[0]]))
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    candidates.extend(centre + mat @ (size * np.array([sx, sy, sz])) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    axis = mat[:, 2]
                    down = np.array([0.0, 0.0, -1.0]) - axis * (-axis[2])
                    for end in (-1.0, 1.0):
                        middle = centre + end * size[1] * axis
                        if np.linalg.norm(down) > 1e-6:
                            candidates.append(middle + size[0] * down / np.linalg.norm(down))
                        else:
                            candidates.extend(middle + size[0] * (math.cos(a) * mat[:, 0] + math.sin(a) * mat[:, 1]) for a in np.linspace(0.0, 2 * math.pi, 12, endpoint=False))
                elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = int(model.geom_dataid[g])
                    vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                    candidates.extend(vertices @ mat.T + centre)
    cloud = np.array(candidates)
    return cloud[cloud[:, 2] <= cloud[:, 2].min() + 0.0015][:, :2]


def _hull_2d(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2-D points, counter-clockwise."""
    unique = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in points})
    if len(unique) < 3:
        return np.array(unique)

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in unique:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    for p in reversed(unique):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def support_margin(polygon: np.ndarray, point) -> float:
    """Signed distance [m] from a point to the nearest edge of a convex polygon (counter-clockwise):
    positive inside. For fewer than three corners: minus the distance to the line or point."""
    point = np.asarray(point, dtype=float)[:2]
    if len(polygon) == 0:
        return -math.inf
    if len(polygon) < 3:
        a, b = polygon[0], polygon[-1]
        span = b - a
        t = 0.0 if float(span @ span) < 1e-18 else min(1.0, max(0.0, float((point - a) @ span) / float(span @ span)))
        return -float(np.linalg.norm(point - (a + t * span)))
    margin = math.inf
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b - a
        margin = min(margin, float(edge[0] * (point[1] - a[1]) - edge[1] * (point[0] - a[0])) / float(np.linalg.norm(edge)))
    return margin


def _check_tip(robot: Robot, points: list, payload: float, statics: dict) -> dict:
    model = robot.model
    status, rows, fixes = "PASS", [], []
    kept = statics["kept"]
    for root in robot.design.roots:
        body = robot.root_body[root.id]
        mass = float(model.body_subtreemass[body])
        mine = [k for k, point in enumerate(points) if point["part"] in robot.subtree[root.id]]
        centre = robot.carry((root.id, root.build.ports[0].group if root.build.ports else next(iter(root.build.groups))), root.pose[1])
        # combined centre of mass per pose and load point (payload on board when the point is on this tree)
        combined = []
        for index in range(len(statics["poses"])):
            if not kept[index]:
                continue
            base = statics["centres"][root.id][index]
            options = [(mass * base + payload * statics["spots"][index, k]) / (mass + payload) for k in mine] if mine and payload > 0 else [base]
            combined.extend((index, option) for option in options)
        total = (mass + (payload if mine else 0.0)) * robot.g
        if root.build.root == "free":
            polygon = _hull_2d(_ground_points(robot, root.id))
            margins = [(support_margin(polygon, c), index) for index, c in combined]
            start = min(m for m, index in margins if index == 0)
            worst, pose = min(margins)
            row_status = "FAIL" if worst < THRESHOLDS["tip_margin_mm"][1] / 1000 else "WARN" if worst < THRESHOLDS["tip_margin_mm"][0] / 1000 else "PASS"
            rows.append({"root": root.id, "kind": "free", "contacts": len(polygon), "polygon_m": _sig(polygon.tolist(), 4), "margin_start_mm": _sig(1000 * start), "margin_worst_mm": _sig(1000 * worst), "worst_pose": int(pose), "mass_kg": _sig(mass), "status": row_status})
            if row_status != "PASS":
                where = "outside its wheels and feet" if worst < 0 else "close to the edge of its wheels and feet"
                fixes.append(f"with the arm at pose {pose} the centre of mass of `{root.id}` is {abs(worst) * 1000:.0f} mm {where}: move the arm's mount towards the middle, spread the wheels and casters wider, or add weight low on the far side")
            status = _worse(status, row_status)
        else:
            footprint = next((g.size for g in root.build.geoms if g.shape == "box"), None)
            reach = [(float(np.linalg.norm((c - centre)[:2])), index) for index, c in combined]
            start = max(r for r, index in reach if index == 0)
            worst, pose = max(reach)
            half = None if footprint is None else 0.5 * min(footprint[0], footprint[1])
            rows.append(
                {
                    "root": root.id,
                    "kind": "fixed",
                    "weight_n": _sig(total),
                    "overturning_start_nm": _sig(total * start),
                    "overturning_worst_nm": _sig(total * worst),
                    "worst_pose": int(pose),
                    "load_line_start_mm": _sig(1000 * start),
                    "load_line_worst_mm": _sig(1000 * worst),
                    "plate_half_width_mm": None if half is None else _sig(1000 * half),
                    "needs_bolts": None if half is None else bool(worst > half),
                    "status": "PASS",
                }
            )
    return {"status": status, "rows": rows, "fixes": fixes}


# -- check 5: printed parts (rough) ----------------------------------------------------------------

_BOX_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
_RING = 16


def _solids(part) -> list:
    """The convex pieces of a part in its own frame: ("poly", corners, edges) or ("ball", centre, radius)."""
    out = []
    for geom in part.build.geoms:
        turn, shift = tf.euler_xyz_deg(geom.euler), np.asarray(geom.pos, dtype=float)
        if geom.shape == "sphere":
            out.append(("ball", shift, float(geom.size[0])))
            continue
        if geom.shape == "box":
            corners = np.array([[(1 if i & 4 else -1) * geom.size[0] / 2, (1 if i & 2 else -1) * geom.size[1] / 2, (1 if i & 1 else -1) * geom.size[2] / 2] for i in range(8)])
            edges = _BOX_EDGES
        elif geom.shape == "cylinder":
            angles = np.linspace(0.0, 2 * math.pi, _RING, endpoint=False)
            ring = np.stack([geom.size[0] * np.cos(angles), geom.size[0] * np.sin(angles)], axis=1)
            corners = np.vstack([np.column_stack([ring, np.full(_RING, -geom.size[1] / 2)]), np.column_stack([ring, np.full(_RING, geom.size[1] / 2)])])
            edges = [(i, i + _RING) for i in range(_RING)] + [(i, (i + 1) % _RING) for i in range(_RING)] + [(i + _RING, (i + 1) % _RING + _RING) for i in range(_RING)]
        else:
            corners = np.asarray(geom.points, dtype=float)
            edges = sorted({tuple(sorted((face[i], face[(i + 1) % len(face)]))) for face in free.hull_faces(geom.points) for i in range(len(face))})
        out.append(("poly", corners @ turn.T + shift, np.array(edges, dtype=int)))
    return out


def _slice(solid, origin, normal, u, v) -> np.ndarray | None:
    """Cross-section of one convex piece by the plane through ``origin`` across ``normal``, as a
    polygon in (u, v) coordinates, counter-clockwise; None when the plane misses it."""
    if solid[0] == "ball":
        depth = float((solid[1] - origin) @ normal)
        if abs(depth) >= solid[2]:
            return None
        radius, middle = math.sqrt(solid[2] ** 2 - depth**2), solid[1] - origin
        angles = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)
        return np.stack([float(middle @ u) + radius * np.cos(angles), float(middle @ v) + radius * np.sin(angles)], axis=1)
    corners, edges = solid[1] - origin, solid[2]
    height = corners @ normal
    if height.min() >= 0.0 or height.max() <= 0.0:
        return None
    a, b = height[edges[:, 0]], height[edges[:, 1]]
    crossing = (a * b) < 0.0
    if crossing.sum() < 3:
        return None
    t = (a[crossing] / (a[crossing] - b[crossing]))[:, None]
    cut = corners[edges[crossing, 0]] * (1 - t) + corners[edges[crossing, 1]] * t
    flat = np.stack([cut @ u, cut @ v], axis=1)
    middle = flat.mean(axis=0)
    return flat[np.argsort(np.arctan2(flat[:, 1] - middle[1], flat[:, 0] - middle[0]))]


def section_properties(polygons: list) -> tuple | None:
    """Area, centroid and second-moment matrix (about the centroid) of a section made of polygons,
    plus all their corners relative to the centroid. Overlapping polygons count twice."""
    area, first, second, corners = 0.0, np.zeros(2), np.zeros((2, 2)), []
    for polygon in polygons:
        x, y = polygon[:, 0], polygon[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        piece = 0.5 * float(cross.sum())
        if abs(piece) < 1e-14:
            continue
        sign = 1.0 if piece > 0 else -1.0
        area += abs(piece)
        first += sign * np.array([float(((x + xn) * cross).sum()), float(((y + yn) * cross).sum())]) / 6.0
        xx = float(((x * x + x * xn + xn * xn) * cross).sum()) / 12.0
        yy = float(((y * y + y * yn + yn * yn) * cross).sum()) / 12.0
        xy = float(((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum()) / 24.0
        second += sign * np.array([[xx, xy], [xy, yy]])
        corners.append(polygon)
    if area < 1e-10:
        return None
    centroid = first / area
    second -= area * np.outer(centroid, centroid)
    return area, centroid, second, np.vstack(corners) - centroid


def _check_printed(robot: Robot, points: list, payload: float) -> dict:
    """Rough strength of printed parts that carry something, at the start pose."""
    design = robot.design
    parts = design.parts
    robot.pose(robot.q_start)
    rows, fixes, status, idle = [], [], "PASS", 0
    for part in parts.values():
        if part.type != "printed" or part.attach is None:
            continue
        material = part.params.get("material", "pla")
        parent = parts[part.attach.parent]
        on_jaw = parent.type in kit.GRIPPERS and part.attach.port in ("jaw_l", "jaw_r")
        carries = [points[k] for k in range(len(points)) if points[k]["part"] in robot.subtree[part.id]]
        if not part.children and not carries and not on_jaw:
            idle += 1
            continue
        key = (part.id, "body")
        turn = robot.turn(key) @ part.pose[0]
        origin = robot.carry(key, part.pose[1])
        base = robot.carry(key, robot.mate[part.id])
        # everything on the far side of this part: weights and their moment about the base
        force, moment = np.zeros(3), np.zeros(3)
        for member in robot.subtree[part.id]:
            for group in parts[member].build.groups:
                mass, centre, _ = robot.lump((member, group))
                force += mass * robot.gravity
                moment += np.cross(centre - base, mass * robot.gravity)
        if carries and payload > 0:
            spot = robot.carry((carries[0]["part"], carries[0]["group"]), carries[0]["zero"])
            force += payload * robot.gravity
            moment += np.cross(spot - base, payload * robot.gravity)
        grip, tip = np.zeros(3), base
        port_normal = robot.turn((parent.id, parent.build.port(part.attach.port).group)) @ parent.port_world(parent.build.port(part.attach.port))[0][:, 2]
        if on_jaw:
            joint = next(j for j in parent.build.joints if j.child == parent.build.port(part.attach.port).group)
            axis, reach = port_normal, _reach_along(part, parent.port_world(parent.build.port(part.attach.port))[0][:, 2], robot.mate[part.id])
            tip = base + axis * reach
            grip = (robot.turn((parent.id, "palm")) @ parent.pose[0] @ np.asarray(joint.axis, dtype=float)) * parent.build.actuator.force  # the grip pushes the jaw open
            far = tip
        else:
            targets = [robot.carry(key, robot.mate[c]) for c in part.children] + [robot.carry((p["part"], p["group"]), p["zero"]) for p in carries if p["part"] == part.id]
            far = max(targets, key=lambda t: float(np.linalg.norm(t - base))) if targets else base
            if np.linalg.norm(far - base) < 0.002:
                far = base + port_normal * max(0.002, _reach_along(part, parent.port_world(parent.build.port(part.attach.port))[0][:, 2], robot.mate[part.id]))
        length = float(np.linalg.norm(far - base))
        normal = (far - base) / length
        u = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        solids = [(kind, a @ turn.T + origin, b) if kind == "poly" else (kind, turn @ a + origin, b) for kind, a, b in _solids(part)]
        worst, bend, slices = None, 0.0, 16
        for step in range(slices + 1):  # just inside the mount, then the middle of each of 16 slices
            at = 0.0002 if step == 0 else length * (step - 0.5) / slices
            cut = base + normal * at
            section = section_properties([p for p in (_slice(s, cut, normal, u, v) for s in solids) if p is not None])
            if section is None:
                continue
            area, centroid, second, corners = section
            if np.linalg.det(second) < 1e-24:
                continue
            centre = cut + u * centroid[0] + v * centroid[1]
            here = moment - np.cross(centre - base, force) + np.cross(tip - centre, grip)
            total = force + grip
            curve = np.linalg.solve(second, np.array([-float(here @ v), float(here @ u)]))
            stress = float(np.abs(corners @ curve).max()) + abs(float(total @ normal)) / area
            if worst is None or stress > worst["stress"]:
                worst = {"stress": stress, "area": area, "at": at}
            if on_jaw and step:
                # unit-load method for the tip of a cantilever of changing section: sum of M m / (E I) ds
                push = np.array([float(grip @ u), float(grip @ v)]) / float(np.linalg.norm(grip))
                bend += float(np.linalg.norm(grip)) * (length - at) ** 2 * (length / slices) / (kit.STRUCTURAL[material]["youngs"] * float(push @ second @ push))
        if worst is None or worst["stress"] <= 0.0:
            rows.append({"part": part.id, "material": material, "status": "-", "note": "no solid cross-section found on the line from its mount to what it carries; not estimated"})
            continue
        factor = kit.STRUCTURAL[material]["yield"] / worst["stress"]
        row = {"part": part.id, "material": material, "case": "full grip force at the tip" if on_jaw else "weight it carries", "force_n": _sig(np.linalg.norm(force + grip)), "stress_mpa": _sig(worst["stress"] / 1e6), "section_mm2": _sig(worst["area"] * 1e6), "at_mm": _sig(worst["at"] * 1000), "safety_factor": _sig(min(factor, 1e6)), "status": _grade_low(factor, "safety_factor")}
        reasons = []
        if factor < THRESHOLDS["safety_factor"][0]:
            reasons.append(f"has an estimated safety factor of {factor:.3g} ({worst['stress'] / 1e6:.3g} MPa on {worst['area'] * 1e6:.3g} mm^2, {worst['at'] * 1000:.0f} mm from its mount)")
        if on_jaw:
            row["tip_bend_mm"] = _sig(1000 * bend)
            if 1000 * bend > THRESHOLDS["printed_bend_mm"][0]:
                row["status"] = _worse(row["status"], "WARN")
                reasons.append(f"would bend about {1000 * bend:.3g} mm at its tip under the gripper's full {np.linalg.norm(grip):g} N")
        if reasons:
            fixes.append(f"printed part `{part.id}` ({material}) " + " and ".join(reasons) + ": make it thicker" + (" in the closing direction" if on_jaw else " where it is thinnest") + (", or print it in pla" if material == "tpu" else ", or shorter"))
        status = _worse(status, row["status"])
        rows.append(row)
    return {"status": status, "rows": rows, "fixes": fixes, "carrying_nothing": idle}


# -- check 6: can the end effector hold the payload ------------------------------------------------


def _check_hold(robot: Robot, points: list, payload: float) -> dict:
    parts = robot.design.parts
    rows, fixes, status = [], [], "PASS"
    weight = payload * robot.g
    for point in points:
        part = parts[point["part"]]
        if part.type == "vacuum_cup" and point["at"] == part.id:
            holds, how = kit.SUCTION_HOLD_N, f"the cup's seal holds {kit.SUCTION_HOLD_N:g} N of straight pull"
        elif part.type in kit.GRIPPERS and point["at"] == part.id:
            fingers = [parts[c] for c in part.children if parts[c].attach.port in ("jaw_l", "jaw_r")]
            grips = [ASSUMED_GRIP_FRICTION.get(f.params.get("material", "pla") if f.type == "printed" else f.type, ASSUMED_GRIP_FRICTION[""]) for f in fingers] or [ASSUMED_GRIP_FRICTION[""]]
            friction = min(grips)
            holds = 2.0 * friction * part.build.actuator.force
            how = f"two jaws at {part.build.actuator.force:g} N with friction {friction:g} hold {holds:g} N by friction alone"
        else:
            continue
        use = weight / holds
        row = {"at": point["at"], "weight_n": _sig(weight), "holds_n": _sig(holds), "use": _sig(use), "how": how, "status": _grade_high(use, "hold_use")}
        if row["status"] != "PASS":
            fixes.append(f"`{point['at']}` carries {weight:.3g} N and {how} ({use * 100:.0f} %): " + ("use a gripper or more than one cup" if part.type == "vacuum_cup" else "use rubber-lined fingers, a stronger gripper, or fingers that cradle the object from below"))
        status = _worse(status, row["status"])
        rows.append(row)
    return {"status": status, "rows": rows, "fixes": fixes}


# -- the whole verification ------------------------------------------------------------------------

ASSUMPTIONS = [
    "Joint loads are exact statics of the compiled model at rest: no acceleration, no contact forces, no friction helping.",
    "Beams are Euler-Bernoulli elements (no shear deflection) of 6063-T5 aluminium with the kit's section values; every other part is rigid, plates and printed parts included.",
    "Joint give along the driven axis is the actuator's position gain (force limit / error band), as the simulator applies it. The other five stiffnesses of each joint are assumed values (ASSUMED_BEARINGS), not kit data.",
    "Free joints (hinges without a spring, wheels) are locked for the frame solve. A chassis is taken as held to the bench for the frame solve.",
    "Beam stress is bending at the corner fibre plus axial; torsion and transverse shear stress are not in the safety factor. Bolted connections and port faces are not checked.",
    "Natural frequency is undamped and linear about the start pose; the drives' reflected rotor inertia is included.",
    "Tip-over is static: no acceleration of the arm or the chassis.",
    "Printed parts are a rough estimate: nominal beam stress on sliced solid sections, no infill, layer direction or stress concentration.",
]


def verify(design, payload_kg: float = 0.0, at: str | None = None, poses: int = 64, seed: int = 0) -> dict:
    """Check the hardware of a design (a dict, as in a design file). Returns a plain dict; see ``report``."""
    payload = float(payload_kg)
    if not math.isfinite(payload) or payload < 0:
        raise VerifyError("the payload must be zero or more kilograms")
    robot = Robot(design)
    points, picked = load_points(robot, at)
    robot.set_stations(points)
    statics = _statics(robot, points, payload, _sample_poses(robot, poses, seed))
    joints = _check_joints(robot, points, statics)
    analyses = [_analyse_pose(robot, points, payload, "start pose")]
    if joints["worst_pose"] > 0:
        robot.pose(statics["poses"][joints["worst_pose"]])
        analyses.append(_analyse_pose(robot, points, payload, f"sampled pose {joints['worst_pose']}, the hardest on the joints"))
        robot.pose(robot.q_start)
    kept = statics["kept"]
    result = {
        "design": robot.design.name,
        "parts": len(robot.design.parts),
        "mass_kg": _sig(robot.design.mass),
        "payload_kg": payload,
        "load_points": [{"at": p["at"], "what": p["what"], "position_m": _sig(robot.carry((p["part"], p["group"]), p["zero"]))} for p in points],
        "load_points_picked": picked,
        "poses": {"sampled": len(statics["poses"]) - 1, "kept": int(kept[1:].sum()), "seed": int(seed), "filtered": bool(statics["filtered"]), "start_pose_overlap_mm": _sig(1000 * statics["overlap"][0])},
        "checks": {
            "joints": joints,
            "frame": _check_frame(robot, analyses, payload),
            "frequency": _check_frequency(analyses),
            "tip": _check_tip(robot, points, payload, statics),
            "printed": _check_printed(robot, points, payload),
            "hold": _check_hold(robot, points, payload),
        },
        "thresholds": {key: [warn, fail if math.isfinite(fail) else None] for key, (warn, fail) in THRESHOLDS.items()},
        "assumptions": list(ASSUMPTIONS),
    }
    verdict = "PASS"
    for check in result["checks"].values():
        verdict = _worse(verdict, check["status"])
    result["verdict"] = verdict
    return result


# -- the report ------------------------------------------------------------------------------------


def _num(value, unit: str = "") -> str:
    if value is None:
        return "n/a"
    text = "0" if abs(value) < 5e-7 else f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"
    return f"{text} {unit}".strip()


def _factor(value: float) -> str:
    return "over 100" if value > 100 else f"{value:.3g}"


def report(result: dict) -> str:
    """The result of ``verify`` as plain text: one PASS / WARN / FAIL line per check, the numbers
    behind it, and for every WARN or FAIL what would fix it."""
    checks = result["checks"]
    payload = result["payload_kg"]
    lines = [f"hardware check of \"{result['design']}\": {result['parts']} parts, {result['mass_kg']:g} kg, payload {payload:g} kg"]
    where = ", ".join(f"`{p['at']}` ({p['what']})" for p in result["load_points"])
    lines.append(f"load point: {where}; picked: {result['load_points_picked']}")
    poses = result["poses"]
    if poses["sampled"]:
        dropped = poses["sampled"] - poses["kept"]
        lines.append(
            f"poses: the start pose and {poses['sampled']} sampled within the joint limits (seed {poses['seed']}); "
            + (f"{dropped} dropped because parts overlap or dip into the bench, {poses['kept']} used" if poses["filtered"] else "every one has parts overlapping, so they are used unfiltered")
        )
    else:
        lines.append("poses: the start pose only")
    if poses["start_pose_overlap_mm"] and poses["start_pose_overlap_mm"] > 1.5:
        lines.append(f"note: parts overlap by {poses['start_pose_overlap_mm']:.3g} mm at the start pose (see python -m robot_builder check)")
    lines.append("")

    def head(key: str, title: str, text: str) -> None:
        lines.append(f"[{checks[key]['status']}] {title}: {text}")

    def fixes(key: str) -> None:
        lines.extend(f"    fix: {fix}" for fix in checks[key]["fixes"])

    # 1
    joints = checks["joints"]
    judged = [r for r in joints["rows"] if r["use"] is not None]
    top = max(judged, key=lambda r: r["use"], default=None)
    head("joints", "1 joint holding loads", f"highest use {top['use'] * 100:.0f} % at `{top['joint']}`" if top else "no driven joints to hold")
    if joints["rows"]:
        lines.append(f"    {'joint':<14} {'part':<13} {'at start':>11} {'worst pose':>11} {'limit':>9} {'used':>6}")
        for row in joints["rows"]:
            used = f"{row['use'] * 100:.0f} %" if row["use"] is not None else "-"
            tail = f"  {row['status']}" if row["use"] is not None else f"  ({row.get('note', '')})"
            lines.append(f"    {row['joint']:<14} {row['type']:<13} {_num(row['start'], row['unit']):>11} {_num(row['worst'], row['unit']):>11} {_num(row['limit'], row['unit']) if row['limit'] else '-':>9} {used:>6}{tail}")
    fixes("joints")

    # 2
    frame = checks["frame"]
    head("frame", "2 frame stiffness and strength", f"load point moves {_num(frame['worst_deflection_mm'], 'mm')} at worst (limit {THRESHOLDS['droop_mm'][0]:g} mm warn, {THRESHOLDS['droop_mm'][1]:g} mm fail)")
    for analysis in frame["poses"]:
        lines.append(f"    {analysis['pose']}:")
        for point in analysis["points"]:
            load = "self-weight" + (f" + {payload:g} kg" if payload else "")
            lines.append(f"      `{point['at']}` under {load}: moves {_num(point['deflection_mm'], 'mm')} ({_num(point['droop_mm'], 'mm')} down); beams alone, joints locked: {_num(point['deflection_structure_mm'], 'mm')}")
            stiff = f"{_num(point['stiffness_n_per_mm'], 'N/mm')}" if point["stiffness_n_per_mm"] else "rigid"
            stiff_hard = f"{_num(point['stiffness_structure_n_per_mm'], 'N/mm')}" if point["stiffness_structure_n_per_mm"] else "rigid"
            extra = f"; the payload alone lowers it {_num(point['payload_droop_mm'], 'mm')}" if payload else ""
            lines.append(f"        stiffness at the tool, vertical: {stiff} (beams alone: {stiff_hard}){extra}")
            if point["from"]:
                names = {"beam": "bending of beam", "drive": "drive give of", "spring": "spring of", "bearing": "bearing of"}
                tubes = {row["beam"] for row in analysis["beams"] if row.get("kind") == "tube"}
                lines.append("        where the drop comes from: " + ", ".join(f"{part['share'] * 100:.0f} % {'bending of tube' if part['kind'] == 'beam' and part['part'] in tubes else names[part['kind']]} `{part['part']}`" + (" (assumed stiffness)" if part["kind"] == "bearing" else "") for part in point["from"]))
        first = analysis is frame["poses"][0]
        for beam in analysis["beams"]:
            if first or beam["status"] != "PASS":
                lines.append(f"      {beam.get('kind', 'beam')} `{beam['beam']}` {beam['section_mm']} mm x {beam['length_m']:g} m: peak stress {_num(beam['stress_mpa'], 'MPa')}, safety factor {_factor(beam['safety_factor'])} against yield  {beam['status']}")
        if not first and analysis["beams"]:
            weakest = min(analysis["beams"], key=lambda b: b["safety_factor"])
            lines.append(f"      beams: lowest safety factor {_factor(weakest['safety_factor'])}, in `{weakest['beam']}` ({_num(weakest['stress_mpa'], 'MPa')})")
        for reaction in analysis["reactions"] if first else []:
            f, m = reaction["force_n"], reaction["moment_nm"]
            lines.append(f"      base reaction at `{reaction['root']}`: force ({f[0]:.3g}, {f[1]:.3g}, {f[2]:.3g}) N, moment ({m[0]:.3g}, {m[1]:.3g}, {m[2]:.3g}) N m")
        if analysis["locked_free_joints"]:
            lines.append("      free joints locked for this solve: " + ", ".join(f"`{name}`" for name in analysis["locked_free_joints"]))
    fixes("frame")

    # 3
    frequency = checks["frequency"]
    if frequency["hz"] is None:
        head("frequency", "3 first natural frequency", "nothing in the model can flex (no beams, no sprung joints)")
    else:
        structure = f"{_num(frequency['structure_hz'], 'Hz')}" if frequency["structure_hz"] else "rigid"
        names = {"beam": "bending of beam", "drive": "drive give of", "spring": "spring of", "bearing": "bearing of"}
        gives = frequency["gives_most"] or {"kind": "beam", "part": "", "share": 0.0}
        head("frequency", "3 first natural frequency", f"{_num(frequency['hz'], 'Hz')} with joint give, {structure} with joints locked" + (", payload on board" if payload else ""))
        lines.append(f"    in the slowest sway `{frequency['moves_most']}` swings most; {gives['share'] * 100:.0f} % of the give in it is the {names[gives['kind']]} `{gives['part']}`" + (" (assumed stiffness)" if gives["kind"] == "bearing" else ""))
    fixes("frequency")

    # 4
    tip = checks["tip"]
    free_rows = [r for r in tip["rows"] if r["kind"] == "free"]
    if free_rows:
        worst = min(free_rows, key=lambda r: r["margin_worst_mm"])
        head("tip", "4 tip-over", f"centre of mass of `{worst['root']}` stays {_num(worst['margin_worst_mm'], 'mm')} inside its support at worst" if worst["margin_worst_mm"] >= 0 else f"centre of mass of `{worst['root']}` is {_num(-worst['margin_worst_mm'], 'mm')} outside its support")
    else:
        head("tip", "4 tip-over", "bolted base" + ("s" if len(tip["rows"]) > 1 else "") + "; bolt strength is not judged (the kit has no bolt data)")
    for row in tip["rows"]:
        if row["kind"] == "free":
            lines.append(f"    `{row['root']}` rests on {row['contacts']} points; margin {_num(row['margin_start_mm'], 'mm')} at the start pose, {_num(row['margin_worst_mm'], 'mm')} at worst (pose {row['worst_pose']})")
        else:
            stands = "" if row["needs_bolts"] is None else (" -> the bolts must hold it down" if row["needs_bolts"] else " -> it would stand even unbolted")
            lines.append(
                f"    `{row['root']}`: overturning moment {_num(row['overturning_start_nm'], 'N m')} at the start pose, {_num(row['overturning_worst_nm'], 'N m')} at worst (pose {row['worst_pose']}); "
                f"the weight acts {_num(row['load_line_worst_mm'], 'mm')} from the plate centre" + (f" (plate half-width {_num(row['plate_half_width_mm'], 'mm')})" if row["plate_half_width_mm"] else "") + stands
            )
    fixes("tip")

    # 5
    printed = checks["printed"]
    if printed["rows"]:
        head("printed", "5 printed parts (rough estimate)", f"{len(printed['rows'])} carrying load" + (f", {printed['carrying_nothing']} carrying only themselves" if printed["carrying_nothing"] else ""))
        for row in printed["rows"]:
            if row["status"] == "-":
                lines.append(f"    `{row['part']}` ({row['material']}): {row['note']}")
                continue
            bend = f", tip bends about {_num(row['tip_bend_mm'], 'mm')}" if "tip_bend_mm" in row else ""
            lines.append(f"    `{row['part']}` ({row['material']}), {row['case']}: about {_num(row['stress_mpa'], 'MPa')} on {_num(row['section_mm2'], 'mm^2')}, safety factor {_factor(row['safety_factor'])}{bend}  {row['status']}")
    else:
        head("printed", "5 printed parts (rough estimate)", "no printed part carries load" + (f" ({printed['carrying_nothing']} carry only themselves)" if printed["carrying_nothing"] else ""))
    fixes("printed")

    # 6
    hold = checks["hold"]
    if hold["rows"] and payload:
        head("hold", "6 end effector hold", "; ".join(f"`{row['at']}`: {row['weight_n']:.3g} N of {row['holds_n']:g} N ({row['use'] * 100:.0f} %)" for row in hold["rows"]))
        lines.extend(f"    `{row['at']}`: {row['how']}" for row in hold["rows"])
    else:
        head("hold", "6 end effector hold", "no payload given" if not payload else "the load point is not a gripper or a vacuum cup; not judged")
    fixes("hold")

    lines.append("")
    reasons = [name for name, check in checks.items() if check["status"] == result["verdict"] and result["verdict"] != "PASS"]
    lines.append(f"VERDICT: {result['verdict']}" + (f" ({', '.join(reasons)})" if reasons else ""))
    lines.append("")
    lines.append("exact: joint loads, reactions and tip-over (rigid-body statics); beam deflection and stress (linear beam theory).")
    lines.append("assumed: bearing stiffness of every joint off its driven axis; plates, brackets and printed parts rigid in the frame; printed-part stress is a rough estimate.")
    lines.append("in the simulator only the drives give: beam flex and bearing give are what real hardware adds to its sag.")
    return "\n".join(lines)
