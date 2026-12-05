"""Move the labware by hand, in the scene of either track, and let that track's own grader judge it.

A "physical outcome" here is what the dish, its lid and the flask did: their poses at every control
step, plus the liquid model that follows from those poses. ``Puppet`` puts the three bodies where a
script says, 50 times a second, in the main track's ``Workcell`` (two stock arms standing by) or in
the builder track's ``Episode`` (a bolted plate standing by), and steps the liquid model and the rule
monitor exactly as that track's episode loop does. No robot touches anything, so whatever the two
reports say, they say it about the same outcome.

Not a test file: tests/test_robot_builder_parity.py uses it.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

CONTROL_DT = 0.02
BYSTANDER = {"name": "bystander", "parts": [{"id": "plate", "type": "base_plate", "mount": {"xy": [0.80, 0.70], "yaw": 0}}]}  # a kit "robot" that touches nothing


def tilted(deg: float) -> np.ndarray:
    """Quaternion (w, x, y, z) of a vessel tipped ``deg`` degrees towards -X (towards the flame)."""
    half = -math.radians(deg) / 2
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0])


def rolled(deg: float) -> np.ndarray:
    """Quaternion of a lid turned ``deg`` degrees about the X axis."""
    half = math.radians(deg) / 2
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0])


class Puppet:
    """The labware of one seed in one track's scene, moved by hand."""

    def __init__(self, track: str, seed: int):
        self.track, self.seed = track, seed
        if track == "main":
            from wetlab_bench.workcell import Workcell

            self.cell = cell = Workcell(seed=seed)
            cell.start()  # arms in their start posture, scene settled, monitor begun
            self.model, self.data, self.liquid = cell.model, cell.data, cell.liquid
            self.bodies = {"base": cell.base_body, "lid": cell.lid_body, "flask": cell.flask_body}
        elif track == "builder":
            from robot_builder.design import load_design
            from robot_builder.episode import SETTLE_S, TIMESTEP, Episode
            from robot_builder.tasks import get_task

            design, issues = load_design(BYSTANDER)
            assert not [i for i in issues if i.severity == "error"], issues
            self.task = get_task("t6_plate")
            self.episode = ep = Episode(self.task, design, seed)
            assert not ep.start_issues()
            assert ep._physics(round(SETTLE_S / TIMESTEP))  # as Episode.run does before the controller starts
            ep._scan_contacts()
            self.task.begin(ep)
            self.model, self.data, self.liquid = ep.model, ep.data, ep.liquid
            self.bodies = {"base": ep.base_body[0], "lid": ep.lid_body[0], "flask": ep.flask_body}
        else:
            raise ValueError(track)
        self.qpos = {name: int(self.model.jnt_qposadr[self.model.body_jntadr[body]]) for name, body in self.bodies.items()}
        self.qvel = {name: int(self.model.jnt_dofadr[self.model.body_jntadr[body]]) for name, body in self.bodies.items()}
        self._take_hold()

    def _take_hold(self) -> None:
        """Wake the labware, in either track, before anything is played.

        Both scenes let bodies at rest go to sleep (the same MuJoCo option in both), and a sleeping body reads no contact
        force. A pose that differs from the current one in its last bit wakes it; the very same pose does not. So the
        track whose own start poses are played back would keep its labware asleep longer than the other, and report a
        different largest force on a flask that only stood there. A hand that takes hold of something wakes it.
        """
        for lift in (1.0e-7, -1.0e-7):  # up by a tenth of a micrometre and back: the poses end as they were
            for adr in self.qpos.values():
                self.data.qpos[adr + 2] += lift
            mujoco.mj_forward(self.model, self.data)

    def poses(self) -> dict:
        return {name: (self.data.qpos[adr : adr + 3].copy(), self.data.qpos[adr + 3 : adr + 7].copy()) for name, adr in self.qpos.items()}

    def step(self, poses: dict) -> None:
        """Put each body at its pose, at rest, and advance one control period the way the track's loop does after physics."""
        for name, (pos, quat) in poses.items():
            adr, dof = self.qpos[name], self.qvel[name]
            self.data.qpos[adr : adr + 3], self.data.qpos[adr + 3 : adr + 7] = pos, quat
            self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        if self.track == "main":
            cell = self.cell
            cell.time += CONTROL_DT
            cell._scan_contacts()
            cell._step_liquid()
            cell.rules.update()
        else:
            ep = self.episode
            ep.time += CONTROL_DT
            ep._scan_contacts()
            ep._step_liquid()
            self.task.update(ep)

    def report(self) -> dict:
        if self.track == "main":
            report = self.cell.rules.report()
            report["rules_kept"] = sum(rule["ok"] for rule in report["rules"])  # as wetlab_bench.policy.run_policy adds it
            self.cell.close()
            return report
        return self.task.finish(self.episode)["report"]


def play(puppet: Puppet, start: dict, script: list, before=None) -> dict:
    """Play ``script`` from the poses ``start`` and return the track's report.

    ``script`` is a list of ``(seconds, {body: (pos, quat)})``: each body moves in a straight line (and turns evenly) to
    its pose over those seconds; a body that is not named stays where it is. ``before(puppet)`` may change the liquid first.
    """
    if before is not None:
        before(puppet)
    now = {name: (np.array(pos, dtype=float), np.array(quat, dtype=float)) for name, (pos, quat) in start.items()}
    puppet.step(now)
    for seconds, targets in script:
        steps = max(1, round(seconds / CONTROL_DT))
        begun = dict(now)
        for k in range(1, steps + 1):
            s = k / steps
            for name, (pos, quat) in targets.items():
                pos0, quat0 = begun[name]
                quat1 = np.array(quat, dtype=float)
                quat1 = quat1 if float(quat0 @ quat1) >= 0 else -quat1
                mixed = quat0 + s * (quat1 - quat0)
                now[name] = (pos0 + s * (np.array(pos, dtype=float) - pos0), mixed / np.linalg.norm(mixed))
            puppet.step(now)
    return puppet.report()
