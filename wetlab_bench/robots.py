"""Generic robot arms for the lab bench.

The arm is the Franka Emika Panda from MuJoCo Menagerie, used as published: links, joints, joint
limits, torque limits and arm servo gains are untouched. It is the body most vision-language-action
models have been trained on (DROID, LIBERO, Open X-Embodiment).

Two things are changed, both at the fingers, and both are what a lab would do to a stock arm:

* **Fingertips.** The stock Franka Hand opens to 80 mm and has flat pads. A 90 mm Petri dish lid is
  91.5 mm across, and a flask held by its neck between flat pads swings like a pendulum when it is
  tipped. So each hand carries printed fingertips bolted beyond the stock ones (Franka fingertips
  are made to be swapped): a 120 degree V notch for the flask neck, or flat pads set back 12 mm for
  the lid.
* **Grip force.** The Menagerie hand is a soft 100 N/m spring (about 2 N on a flask neck). Here the
  finger servo is stiff and its force is capped: 40 N per finger for the flask, 3 N for the lid
  (a real Franka Hand gives 30 to 70 N).

The model files are not in this repository. ``python -m wetlab_bench fetch`` clones the pinned
Menagerie commit (Apache-2.0 for the Panda) into a cache folder.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from wetlab_bench import labware

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_MODELS = ("franka_emika_panda",)

ROBOT_CONTYPE, ROBOT_CONAFFINITY = labware.COLLISION_CLASSES["robot"]
FINGER_BASE_Z = 0.0584  # finger frames sit this far along the hand axis from the hand origin
FINGER_MAX_Q = 0.04  # travel of each finger from the centre line


def menagerie_dir() -> Path:
    """Where the Menagerie checkout is expected (``WETLAB_MENAGERIE`` overrides the cache folder)."""
    override = os.environ.get("WETLAB_MENAGERIE")
    return Path(override) if override else Path.home() / ".cache" / "wetlab_bench" / "mujoco_menagerie"


def fetch_menagerie(target: Path | None = None) -> Path:
    """Sparse-clone the robot models this package uses, at the pinned commit."""
    target = Path(target) if target else menagerie_dir()
    if (target / MENAGERIE_MODELS[0]).is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    run = lambda *args, cwd=None: subprocess.run(args, cwd=cwd, check=True)  # noqa: E731
    run("git", "clone", "--filter=blob:none", "--sparse", "--no-checkout", MENAGERIE_URL, str(target))
    run("git", "sparse-checkout", "set", *MENAGERIE_MODELS, cwd=target)
    run("git", "checkout", MENAGERIE_COMMIT, cwd=target)
    return target


def panda_path() -> Path:
    path = menagerie_dir() / "franka_emika_panda" / "panda.xml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `python -m wetlab_bench fetch` first (it clones the robot model from MuJoCo Menagerie).")
    return path


# -- fingertips ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fingertips:
    """Printed fingertips for the Franka Hand. Geometry is in the finger frame: the stock pad face is
    the plane y = 0, the finger body lies at y > 0, and z runs from the finger base to its tip."""

    name: str
    tcp_z: float  # where the held object's centre sits, along the hand axis from the hand origin
    grip_force_n: float  # per finger
    boxes: tuple  # (name, pos, half_size, rotation about x in degrees, rgba)

    def contact_q(self, radius: float) -> float:
        """Finger travel at which the tips meet a cylinder of this radius."""
        raise NotImplementedError


VEE_DEPTH, VEE_PAD_LENGTH, VEE_PAD_THICKNESS, VEE_HALF_WIDTH, VEE_CENTRE_Z = 0.010, 0.020, 0.004, 0.010, 0.075
WIDE_SETBACK, WIDE_CENTRE_Z = 0.012, 0.072
_DARK, _PAD = (0.13, 0.13, 0.14, 1.0), (0.85, 0.45, 0.10, 1.0)


def _vee_boxes() -> tuple:
    cos60, sin60 = 0.5, math.sqrt(3) / 2
    face_y = VEE_DEPTH - (VEE_PAD_LENGTH / 2) * cos60  # centre of each face
    face_z = (VEE_PAD_LENGTH / 2) * sin60
    y = face_y + (VEE_PAD_THICKNESS / 2) * sin60
    dz = face_z + (VEE_PAD_THICKNESS / 2) * cos60
    half = (VEE_HALF_WIDTH, VEE_PAD_THICKNESS / 2, VEE_PAD_LENGTH / 2)
    spine_y = VEE_DEPTH + 0.006
    spine_low, spine_high = 0.040, VEE_CENTRE_Z + 0.022
    return (
        ("vee_a", (0.0, y, VEE_CENTRE_Z + dz), half, 30.0, _PAD),
        ("vee_b", (0.0, y, VEE_CENTRE_Z - dz), half, -30.0, _PAD),
        ("vee_spine", (0.0, spine_y, (spine_low + spine_high) / 2), (VEE_HALF_WIDTH, 0.003, (spine_high - spine_low) / 2), 0.0, _DARK),
    )


def _wide_boxes() -> tuple:
    pad_half = (0.011, 0.002, 0.011)
    spine_low, spine_high = 0.040, WIDE_CENTRE_Z + 0.011
    return (
        ("wide_pad", (0.0, WIDE_SETBACK + pad_half[1], WIDE_CENTRE_Z), pad_half, 0.0, _PAD),
        ("wide_spine", (0.0, WIDE_SETBACK + 0.007, (spine_low + spine_high) / 2), (0.011, 0.003, (spine_high - spine_low) / 2), 0.0, _DARK),
    )


class _Vee(Fingertips):
    def contact_q(self, radius: float) -> float:
        return radius / math.sin(math.radians(60.0)) - VEE_DEPTH


class _Wide(Fingertips):
    def contact_q(self, radius: float) -> float:
        return radius - WIDE_SETBACK


VEE = _Vee("vee", FINGER_BASE_Z + VEE_CENTRE_Z, 40.0, _vee_boxes())
WIDE = _Wide("wide", FINGER_BASE_Z + WIDE_CENTRE_Z, 3.0, _wide_boxes())
FINGERTIPS = {"vee": VEE, "wide": WIDE}


# -- building the arm into a scene -----------------------------------------------------------------


def attach_panda(spec: mujoco.MjSpec, name: str, pos, yaw_deg: float, tips: Fingertips) -> None:
    """Add a Panda with ``tips`` to ``spec``, standing at ``pos`` and facing ``yaw_deg``. Names get the prefix ``name/``."""
    child = mujoco.MjSpec.from_file(str(panda_path()))
    for key in list(child.keys):
        child.delete(key)
    for geom in child.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFFINITY
    for body in child.bodies:
        body.gravcomp = 1.0  # the real arm's controller cancels its own weight; the Menagerie servos alone sag by millimetres
    for finger in ("left_finger", "right_finger"):
        body = child.body(finger)
        for box_name, box_pos, half, about_x, rgba in tips.boxes:
            geom = body.add_geom()
            geom.name = f"{finger}_{box_name}"
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = [*half]
            geom.pos = [*box_pos]
            angle = math.radians(about_x)
            geom.quat = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
            geom.contype, geom.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFFINITY
            geom.friction = [1.0, 0.005, 0.0001]
            geom.condim = 4
            geom.solref = [0.004, 1.0]
            geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
            geom.mass = 0.004
            geom.rgba = [*rgba]
            geom.group = 2
    site = child.body("hand").add_site()
    site.name = "tcp"
    site.pos = [0.0, 0.0, tips.tcp_z]
    site.size = [0.004, 0.004, 0.004]
    site.rgba = [0.1, 0.8, 0.9, 0.0]
    # A wrist camera, as on the arms the public manipulation datasets were recorded with: on the side of the
    # hand, looking past the fingers at what they hold.
    camera = child.body("hand").add_camera()
    camera.name = "wrist"
    eye = np.array([0.060, 0.0, 0.025])
    back = eye - np.array([0.0, 0.0, tips.tcp_z])
    back /= np.linalg.norm(back)  # a camera looks along its own -Z
    across = np.array([0.0, 1.0, 0.0])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([across, np.cross(back, across), back]).reshape(9))
    camera.pos, camera.quat, camera.fovy = [*eye], [*quat], 80.0
    gripper = child.actuator("actuator8")
    stiffness = 20000.0
    gripper.gainprm[0] = stiffness
    gripper.biasprm[0], gripper.biasprm[1], gripper.biasprm[2] = 0.0, -stiffness, -120.0
    gripper.ctrlrange = [0.0, FINGER_MAX_Q]
    gripper.forcerange = [-2.0 * tips.grip_force_n, 2.0 * tips.grip_force_n]  # the tendon gives each finger half
    frame = spec.worldbody.add_frame()
    frame.pos = [*pos]
    yaw = math.radians(yaw_deg)
    frame.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    spec.attach(child, prefix=f"{name}/", frame=frame)


class Arm:
    """Handles to one attached Panda, and its inverse kinematics."""

    HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785])  # hand pointing down
    FORWARD = np.array([0.0, 0.2, 0.0, -2.0, 0.0, 3.5, 0.785])  # hand pointing ahead

    def __init__(self, model: mujoco.MjModel, name: str, tips: Fingertips):
        self.model, self.name, self.tips = model, name, tips
        joints = [model.joint(f"{name}/joint{i}") for i in range(1, 8)]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.low = np.array([j.range[0] for j in joints]) + 0.02
        self.high = np.array([j.range[1] for j in joints]) - 0.02
        self.actuators = np.array([model.actuator(f"{name}/actuator{i}").id for i in range(1, 8)])
        self.gripper = model.actuator(f"{name}/actuator8").id
        self.fingers = [model.joint(f"{name}/finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.site = model.site(f"{name}/tcp").id
        self.hand = model.body(f"{name}/hand").id
        self.bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(f"{name}/")}
        self.finger_bodies = {model.body(f"{name}/left_finger").id, model.body(f"{name}/right_finger").id}
        self.rest = self.HOME.copy()  # the posture the arm drifts towards when the task leaves it free

    def follow(self, plan: mujoco.MjData, q, path) -> tuple[np.ndarray, float] | None:
        """Track tool poses ``path`` from joint angles ``q``. Returns the last angles and the smallest margin to a joint limit, or None if a pose is lost."""
        q = np.array(q, dtype=float)
        margin = np.inf
        for pos, quat in path:
            q = self.solve(plan, q, pos, quat, iterations=30, max_step=0.1)
            position_error, rotation_error = self.pose_error(plan, q, pos, quat)
            if position_error > 2e-3 or rotation_error > 2e-2:
                return None
            margin = min(margin, float(np.min(np.minimum(q - self.low, self.high - q))))
        return q, margin

    def find(self, plan: mujoco.MjData, pos, quat, rng: np.random.Generator | None = None, path=()) -> np.ndarray:
        """Joint angles that reach a tool pose in a natural posture, and from which ``path`` (later tool poses) can be followed."""
        model = self.model
        mujoco.mj_kinematics(model, plan)
        base = model.body(f"{self.name}/link0").id
        to_target = plan.xmat[base].reshape(3, 3).T @ (np.asarray(pos, dtype=float) - plan.xpos[base])
        yaw = math.atan2(to_target[1], to_target[0])
        middle, span = (self.low + self.high) / 2, (self.high - self.low) / 2
        seeds = []
        for posture in (self.HOME, self.FORWARD):
            for roll in (-2.3, -0.785, 0.785, 2.3):
                seed = posture.copy()
                seed[0], seed[6] = yaw, roll
                seeds.append(seed)
        if rng is not None:
            seeds += [middle + rng.uniform(-0.7, 0.7, 7) * span for _ in range(16)]
        best, best_cost = None, np.inf
        for seed in seeds:
            q = seed.copy()
            for _ in range(200):
                q = self.solve(plan, q, pos, quat, iterations=1, rest=seed)
            position_error, rotation_error = self.pose_error(plan, q, pos, quat)
            if position_error > 1e-3 or rotation_error > 1e-2:
                continue
            margin = float(np.min(np.minimum(q - self.low, self.high - q)))
            if path:
                saved, self.rest = self.rest, q.copy()
                followed = self.follow(plan, q, path)
                self.rest = saved
                if followed is None:
                    continue
                margin = min(margin, followed[1])
            cost = abs(q[2]) + abs(q[4]) - 2.0 * min(margin, 0.3)
            if cost < best_cost:
                best, best_cost = q, cost
        if best is None:
            raise ValueError(f"arm {self.name!r} cannot reach the tool pose {np.round(pos, 3)} and follow its path")
        return best

    def tcp(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site])
        return data.site_xpos[self.site].copy(), quat

    def opening(self, data: mujoco.MjData) -> float:
        """Mean finger travel from the centre line, in metres."""
        return float(0.5 * (data.qpos[self.fingers[0]] + data.qpos[self.fingers[1]]))

    def solve(self, plan: mujoco.MjData, q: np.ndarray, pos, quat, iterations: int = 3, rest=None, max_step: float = 0.15) -> np.ndarray:
        """Damped least-squares steps from joint angles ``q`` towards the tool pose (``plan`` is scratch data)."""
        model = self.model
        q = np.array(q, dtype=float)
        rest = self.rest if rest is None else rest
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        current, inverse, delta, error = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(6)
        for _ in range(iterations):
            plan.qpos[self.qadr] = q
            mujoco.mj_kinematics(model, plan)
            mujoco.mj_comPos(model, plan)
            error[:3] = np.asarray(pos) - plan.site_xpos[self.site]
            mujoco.mju_mat2Quat(current, plan.site_xmat[self.site])
            mujoco.mju_negQuat(inverse, current)
            mujoco.mju_mulQuat(delta, np.asarray(quat, dtype=float), inverse)
            mujoco.mju_quat2Vel(error[3:], delta, 1.0)
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                break
            mujoco.mj_jacSite(model, plan, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dofs], jacr[:, self.dofs]])
            gram = jac @ jac.T + 1e-4 * np.eye(6)
            step = jac.T @ np.linalg.solve(gram, error)
            null = np.eye(7) - jac.T @ np.linalg.solve(gram, jac)
            step += null @ (0.05 * (rest - q))
            largest = float(np.max(np.abs(step)))
            if largest > max_step:
                step *= max_step / largest
            q = np.clip(q + step, self.low, self.high)
        return q

    def pose_error(self, plan: mujoco.MjData, q, pos, quat) -> tuple[float, float]:
        plan.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, plan)
        current, inverse, delta, rot = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(current, plan.site_xmat[self.site])
        mujoco.mju_negQuat(inverse, current)
        mujoco.mju_mulQuat(delta, np.asarray(quat, dtype=float), inverse)
        mujoco.mju_quat2Vel(rot, delta, 1.0)
        return float(np.linalg.norm(np.asarray(pos) - plan.site_xpos[self.site])), float(np.linalg.norm(rot))
