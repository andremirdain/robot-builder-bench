"""A scripted two-arm reference for pouring one agar plate, and deliberate ways of getting it wrong.

The reference reads simulator state a real robot would have to estimate (where the dish and the
flask are, how much agar has landed), so it is an upper bound to compare policies against, not a
contestant. Each ``VARIANTS`` entry changes one thing so that one rule breaks; the rule monitor,
not the script, decides what failed.

The motion, in the bench frame (+X away from the viewer, +Y left):

* The pour arm holds the flask by the neck in V fingertips, hand horizontal, and tips it about the
  hand's own axis, towards the viewer. It waits, already tipped to just short of pouring, 8 cm
  behind the dish.
* The lid arm lifts the lid 35 mm and carries it 13.5 cm to the left, inside facing down.
* The flask moves in over the dish, pours under volume feedback, tips back and withdraws.
* The lid goes back on. Only then is the flask set down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from wetlab_bench.robots import VEE, WIDE
from wetlab_bench.workcell import CONTROL_DT, CellLayout, Workcell, quat_from_matrix

# Hand axis along +Y, fingers closing along X. Of the two ways round the hand can be, this one leaves
# the last joint room to tip the flask by 112 degrees.
R_POUR = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
R_LID = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # hand axis down, fingers closing along Y


def _about_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _about_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def pour_quat(tilt: float) -> np.ndarray:
    """Tool orientation of the pour arm with the flask tipped ``tilt`` radians towards -X."""
    return quat_from_matrix(_about_y(-tilt) @ R_POUR)


def spill_tilt(vessel, volume_ml: float) -> float:
    """The tilt [rad] at which a vessel holding ``volume_ml`` starts to pour, from the liquid model's own table."""
    import torch

    low, high = 0.0, math.radians(150.0)
    for _ in range(40):
        middle = 0.5 * (low + high)
        if float(vessel.hold_volume(torch.tensor(middle))) > volume_ml * 1.0e-6:
            low = middle
        else:
            high = middle
    return high


def lid_quat(tilt: float) -> np.ndarray:
    return quat_from_matrix(_about_x(tilt) @ R_LID)


def _smooth(x: float) -> float:
    """Minimum-jerk progress for x in 0..1."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


@dataclass(frozen=True)
class Variant:
    name: str
    title: str
    expect: tuple = ()  # rules this variant is meant to break
    target_ml: float = 22.0  # 20 mL does not quite cover the floor in the liquid model without a swirl; 22 mL does
    linger_open_s: float = 0.0  # extra time with the lid off
    flame_xy: tuple | None = None
    lid_on_bench: bool = False
    lid_tilt_deg: float = 0.0
    return_lid: bool = True
    pour_offset_xy: tuple = (0.0, 0.0)  # where the flask stops, relative to the right place over the dish
    flask_return_xy: tuple | None = None  # relative to the dish
    release_flask: bool = True
    flask_temp_c: float | None = None
    lid_grip_n: float | None = None
    pour_z: float | None = None  # height of the neck axis while pouring


VARIANTS = {
    v.name: v
    for v in (
        Variant("pass", "Reference run: every rule kept"),
        Variant("slow", "Lid left off too long", ("open_time",), linger_open_s=3.0),
        Variant("far_from_flame", "Working away from the flame", ("dish_near_flame", "pour_near_flame"), flame_xy=(0.14, 0.02)),
        Variant("lid_on_bench", "Lid put down on the bench", ("lid_never_down",), lid_on_bench=True),
        Variant("lid_tilted", "Lid turned on its side", ("lid_faces_down",), lid_tilt_deg=55.0),
        Variant("overfill", "Too much agar", ("fill",), target_ml=31.0),
        Variant("underfill", "Too little agar", ("fill",), target_ml=9.0),
        Variant("miss", "Poured beside the dish", ("spill",), pour_offset_xy=(0.0, -0.062)),
        Variant("no_lid", "Lid never put back", ("open_time", "closed"), return_lid=False),
        Variant("bump", "Flask set down against the dish", ("no_touch",), flask_return_xy=(0.086, 0.0)),
        Variant("hold_flask", "Flask never put down", ("flask_returned",), release_flask=False),
        Variant("cold", "Agar poured too cold", ("pour_temperature",), flask_temp_c=41.0),
        Variant("crush", "Lid gripped too hard", ("intact",), lid_grip_n=45.0),
        Variant("low_pour", "Pouring too low: the hand hits the bench", ("no_collision",), pour_z=0.098),
    )
}


@dataclass
class Command:
    pos: np.ndarray
    tilt: float
    grip: float


class Scripted:
    GRIP_ABOVE_SHOULDER = 0.018  # where on the neck the V fingertips close
    CARRY_Z = 0.26
    POUR_Z = 0.12  # height of the neck axis while pouring: the hand, turned on edge, just clears the bench
    READY = math.radians(84.0)  # no flow yet at this tilt with 150 mL in the flask
    NEARLY = math.radians(88.0)
    LIMIT = math.radians(112.0)
    STREAM_AHEAD = 0.028  # the neck axis stops this far behind the dish centre; the stream lands a few centimetres ahead of it
    WAIT_BACK = 0.08
    LID_LIFT, LID_ASIDE = 0.035, 0.135
    LID_GRIP_Z = 0.018  # the pads cover the lid's skirt and stay clear of the bench
    FLOW_ML_S = 11.0

    def __init__(self, cell: Workcell | None = None, variant: Variant | str = "pass"):
        self.variant = VARIANTS[variant] if isinstance(variant, str) else variant
        self._routines = None
        if cell is not None:
            self.bind(cell)

    def bind(self, cell: Workcell) -> None:
        """Attach to a workcell. The reference reads the simulator directly; see the module docstring."""
        self.cell = cell
        self._routines = None  # a new bench is a new episode
        flask = cell.spec.flask
        self.grip_z = flask.shoulder_z_m + self.GRIP_ABOVE_SHOULDER
        self.dish = np.array(cell.dish_xy)
        self.flask = np.array(cell.flask_xy)
        self.flags: dict = {}
        self.phase = {"pour": "start", "lid": "start"}
        self.cmd = {
            "pour": Command(np.array([self.flask[0], self.flask[1] - 0.10, self.grip_z]), 0.0, 0.035),
            "lid": Command(np.array([self.dish[0], self.dish[1], 0.12]), 0.0, 0.04),
        }
        # The two waiting tilts were set for 150 mL in the 500 mL flask, where agar starts to leave at
        # 88.8 degrees. With another flask or another amount they keep the same margins below the
        # tilt at which that flask starts to pour.
        filled = cell.spec.protocol.agar_volume_ml
        if (flask.nominal_ml, filled) != (500, 150.0):
            starts = spill_tilt(cell.liquid.flask_vessel, filled)
            self.READY, self.NEARLY = starts - math.radians(4.8), starts - math.radians(0.8)
        self.neck_closed = VEE.contact_q(flask.neck_outer_diameter_m / 2) - 0.004  # 4 mm short of contact: full grip force
        self.lid_closed = WIDE.contact_q(cell.spec.dish.lid_outer_radius_m) - 0.004

    # -- plumbing ----------------------------------------------------------------------------------

    def start_poses(self) -> tuple[dict, dict, dict]:
        poses = {"pour": (self.cmd["pour"].pos, pour_quat(0.0)), "lid": (self.cmd["lid"].pos, lid_quat(0.0))}
        fx, fy = self.flask
        dx, dy = self.dish
        over = np.array([dx + self.STREAM_AHEAD, dy, self.POUR_Z])
        carry = np.array([fx, fy, self.CARRY_Z])
        tilts = [math.radians(a) for a in range(0, 113, 8)]
        pour_path = [(np.array([fx, fy, self.grip_z]), pour_quat(0.0)), (carry, pour_quat(0.0))]
        pour_path += [(carry + (over + [self.WAIT_BACK, 0, self.CARRY_Z - self.POUR_Z] - carry) * min(1.0, t / self.READY), pour_quat(min(t, self.READY))) for t in tilts]
        pour_path += [(over + [self.WAIT_BACK, 0, 0], pour_quat(self.READY))] + [(over, pour_quat(t)) for t in tilts if t >= self.READY] + [(over, pour_quat(self.LIMIT))]
        lid_path = [(np.array([dx, dy, self.LID_GRIP_Z]), lid_quat(0.0)), (np.array([dx, dy + self.LID_ASIDE, self.LID_GRIP_Z + self.LID_LIFT]), lid_quat(0.0))]
        return poses, {name: command.grip for name, command in self.cmd.items()}, {"pour": pour_path, "lid": lid_path}

    def act(self, obs: dict) -> dict | None:
        """One control step as a policy: advance both arms' routines; None when both have finished."""
        if self._routines is None:
            self._routines = [self.pour_arm(), self.lid_arm()]
        for routine in list(self._routines):
            try:
                next(routine)
            except StopIteration:
                self._routines.remove(routine)
        return self.action() if self._routines else None

    def action(self) -> dict:
        pour, lid = self.cmd["pour"], self.cmd["lid"]
        return {
            "pour": {"pos": pour.pos, "quat": pour_quat(pour.tilt), "grip": pour.grip},
            "lid": {"pos": lid.pos, "quat": lid_quat(lid.tilt), "grip": lid.grip},
        }

    def _move(self, arm: str, seconds: float, pos=None, tilt=None, grip=None):
        command = self.cmd[arm]
        pos0, tilt0, grip0 = command.pos.copy(), command.tilt, command.grip
        steps = max(1, round(seconds / CONTROL_DT))
        for i in range(1, steps + 1):
            s = _smooth(i / steps)
            if pos is not None:
                command.pos = pos0 + s * (np.asarray(pos, dtype=float) - pos0)
            if tilt is not None:
                command.tilt = tilt0 + s * (tilt - tilt0)
            if grip is not None:
                command.grip = grip0 + (i / steps) * (grip - grip0)
            yield

    def _wait(self, seconds: float):
        for _ in range(max(1, round(seconds / CONTROL_DT))):
            yield

    def _arrive(self, arm: str, tolerance: float = 0.0008, timeout: float = 1.0):
        """Wait until the tool is where it was told to be (fast moves lag the command)."""
        for _ in range(round(timeout / CONTROL_DT)):
            actual, _ = self.cell.arms[arm].tcp(self.cell.data)
            if np.linalg.norm(actual - self.cmd[arm].pos) < tolerance:
                return
            yield

    def _until(self, flag: str, timeout: float = 60.0):
        for _ in range(round(timeout / CONTROL_DT)):
            if self.flags.get(flag):
                return
            yield

    # -- the two arms ------------------------------------------------------------------------------

    def pour_arm(self):
        cell, v = self.cell, self.variant
        fx, fy = self.flask
        dx, dy = self.dish
        over = np.array([dx + self.STREAM_AHEAD + v.pour_offset_xy[0], dy + v.pour_offset_xy[1], self.POUR_Z if v.pour_z is None else v.pour_z])
        behind = over + np.array([self.WAIT_BACK, 0.0, 0.0])
        self.phase["pour"] = "grasp the flask"
        yield from self._move("pour", 1.2, pos=[fx, fy, self.grip_z])
        yield from self._arrive("pour")
        yield from self._move("pour", 0.5, grip=self.neck_closed)
        yield from self._wait(0.3)
        self.phase["pour"] = "carry"
        yield from self._move("pour", 1.0, pos=[fx, fy, self.CARRY_Z])
        yield from self._move("pour", 1.4, pos=[behind[0], behind[1], self.CARRY_Z], tilt=self.READY)
        yield from self._move("pour", 1.0, pos=behind)
        yield from self._move("pour", 0.4, tilt=self.NEARLY)
        yield from self._wait(0.4)
        self.flags["flask_ready"] = True
        self.phase["pour"] = "wait for the lid"
        yield from self._until("lid_clear")
        self.phase["pour"] = "pour"
        yield from self._move("pour", 0.45, pos=over)
        command = self.cmd["pour"]
        flask_before = cell.flask_ml
        for _ in range(round(20.0 / CONTROL_DT)):
            flow, volume = cell.flow_ml_s, cell.dish_ml
            if volume + 0.12 * flow >= v.target_ml:  # what is in the air and what leaves while tipping back
                break
            if flask_before - cell.flask_ml >= v.target_ml + 1.0:  # that much has left the flask, wherever it went
                break
            rate = 12.0 if flow < 0.5 else max(-15.0, min(15.0, 1.2 * (self.FLOW_ML_S - flow)))
            command.tilt = min(self.LIMIT, command.tilt + math.radians(rate) * CONTROL_DT)
            yield
        self.phase["pour"] = "withdraw"
        yield from self._move("pour", 0.25, tilt=self.READY)
        self.flags["pour_done"] = True
        for _ in self._move("pour", 0.45, pos=behind):
            if self.cmd["pour"].pos[0] > over[0] + 0.05:
                self.flags["flask_clear"] = True  # the hand is out of the lid's way
            yield
        self.flags["flask_clear"] = True
        yield from self._until("lid_done")
        self.phase["pour"] = "put the flask back"
        yield from self._move("pour", 1.0, pos=[behind[0], behind[1], self.CARRY_Z])
        back = np.array([fx, fy]) if v.flask_return_xy is None else self.dish + np.array(v.flask_return_xy)
        yield from self._move("pour", 1.4, pos=[back[0], back[1], self.CARRY_Z], tilt=0.0)
        if not v.release_flask:
            self.phase["pour"] = "holding the flask"
            yield from self._wait(1.5)
            return
        yield from self._move("pour", 1.2, pos=[back[0], back[1], self.grip_z + 0.0005])
        yield from self._wait(0.3)
        yield from self._move("pour", 0.5, grip=0.035)
        yield from self._move("pour", 1.0, pos=[back[0], back[1] - 0.10, self.grip_z + 0.0005])
        self.phase["pour"] = "done"

    def lid_arm(self):
        cell, v = self.cell, self.variant
        dx, dy = self.dish
        self.phase["lid"] = "grasp the lid"
        yield from self._move("lid", 1.2, pos=[dx, dy, self.LID_GRIP_Z])
        yield from self._arrive("lid")
        yield from self._move("lid", 0.5, grip=self.lid_closed)
        yield from self._until("flask_ready")
        self.phase["lid"] = "open the dish"
        aside = np.array([dx, dy + self.LID_ASIDE, self.LID_GRIP_Z + self.LID_LIFT])
        yield from self._move("lid", 0.2, pos=[dx, dy, self.LID_GRIP_Z + 0.012])
        for _ in self._move("lid", 0.5, pos=aside):
            if self.cmd["lid"].pos[1] > dy + 0.07 and not v.lid_on_bench:
                self.flags["lid_clear"] = True  # far enough aside for the flask to start moving in
            yield
        if v.lid_tilt_deg:
            self.phase["lid"] = "turn the lid over"
            yield from self._move("lid", 0.7, pos=aside + [0.0, 0.09, 0.06], tilt=math.radians(v.lid_tilt_deg))  # far enough aside that the hand, turning, stays clear of the flask
            yield from self._until("pour_done")
            yield from self._move("lid", 0.6, pos=aside, tilt=0.0)
        if v.lid_on_bench:
            self.phase["lid"] = "put the lid down"
            down = np.array([dx, dy + self.LID_ASIDE, self.LID_GRIP_Z - 0.0072])
            yield from self._move("lid", 0.5, pos=down)
            yield from self._move("lid", 0.3, grip=0.04)
            yield from self._move("lid", 0.4, pos=aside)
        self.flags["lid_clear"] = True
        self.phase["lid"] = "hold the lid"
        yield from self._until("flask_clear")
        if v.linger_open_s:
            yield from self._wait(v.linger_open_s)
        if not v.return_lid:
            self.flags["lid_done"] = True
            yield from self._wait(8.0)
            return
        if v.lid_on_bench:
            yield from self._move("lid", 0.5, pos=down)
            yield from self._move("lid", 0.4, grip=self.lid_closed)
            yield from self._move("lid", 0.3, pos=aside)
        self.phase["lid"] = "close the dish"
        base = cell.pos(cell.base_body)
        yield from self._move("lid", 0.55, pos=[base[0], base[1], self.LID_GRIP_Z + 0.012], tilt=0.0)
        yield from self._arrive("lid")
        yield from self._move("lid", 0.2, pos=[base[0], base[1], self.LID_GRIP_Z])
        yield from self._move("lid", 0.25, grip=0.04)
        self.flags["lid_done"] = True
        yield from self._move("lid", 0.8, pos=[base[0], base[1], 0.12])
        if v.flask_return_xy is not None:  # out of the way of a flask that is coming to the dish
            yield from self._move("lid", 0.7, pos=[base[0], base[1] + self.LID_ASIDE, 0.12])
        self.phase["lid"] = "done"


def make_cell(variant: Variant, seed: int = 0, robot: str = "panda") -> Workcell:
    layout = CellLayout() if variant.flame_xy is None else replace(CellLayout(), flame_xy=variant.flame_xy)
    tips = None if variant.lid_grip_n is None else {"lid": replace(WIDE, grip_force_n=variant.lid_grip_n)}
    cell = Workcell(seed=seed, layout=layout, tips=tips, robot=robot)
    if variant.flask_temp_c is not None:
        cell.liquid.flask_temp[:] = variant.flask_temp_c
    return cell


def as_expected(report: dict) -> bool:
    """True if a variant broke every rule it was meant to (a pass must break none). Other rules may fall with them."""
    expected = set(report["expected_to_break"])
    return expected <= set(report["broken"]) if expected else not report["broken"]


def run(variant: str | Variant = "pass", seed: int = 0, recorder=None, time_limit_s: float = 60.0, robot: str = "panda") -> dict:
    """Run the scripted reference (or one of its deliberate failures) and return the rule report."""
    from wetlab_bench.policy import run_policy

    variant = VARIANTS[variant] if isinstance(variant, str) else variant
    report = run_policy(Scripted(variant=variant), seed, cell=make_cell(variant, seed, robot), recorder=recorder, time_limit_s=time_limit_s)
    if report["ended"] == "policy_finished":
        report["ended"] = "script_finished"
    report.update({"variant": variant.name, "title": variant.title, "expected_to_break": list(variant.expect)})
    return report
