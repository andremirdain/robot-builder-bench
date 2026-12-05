"""A harness that puts a vision-language-action model in the loop, after X-Harness.

X-Harness (arXiv 2611.34778, "Toward Agentic Robotics: A Large-Scale Study of Harness Design for
Robot-Use Agents") does not let the reasoning model drive the robot step by step. The reasoning model
writes policy code; the code calls a VLA as a tool, with a sub-goal in words and a step limit; and
the code checks for itself whether the sub-goal was reached and what to do if it was not. This file
is that arrangement on this bench:

    from wetlab_bench.harness import EndEffectorVLA, Harness, Stage, flask_lifted, smolvla_libero
    from wetlab_bench.policy import run_policy
    from wetlab_bench.scripted import Scripted

    stage = Stage("grasp", "pick up the flask", reached=flask_lifted(), limit_s=8.0)
    policy = Harness(EndEffectorVLA(smolvla_libero()), [stage], then=Scripted())
    report = run_policy(policy, seed=1000)
    policy.log          # per stage: reached or not, seconds, model calls

    python -m wetlab_bench harness --model smolvla_libero --mode subgoal --seeds 1000 1001 1002

The VLA gets camera pictures, its own arm's state and one sentence. It never gets object poses or
millilitres. The check (``reached``) is code, and may read what any policy code may read. If the
sub-goal is not reached in time, the code takes the arm back to where it started and does the job
itself (``then``); every rule the VLA broke on the way still counts.

``model(images, state, instruction)`` is any callable that returns one end-effector step or a chunk
of them, as rows of (dx, dy, dz, rx, ry, rz, gripper). Two are wired up here; neither is needed to
import this file. ``smolvla_libero()`` runs lerobot's SmolVLA checkpoint fine-tuned on LIBERO, a
simulated Panda, on this machine. ``openvla_http()`` asks an OpenVLA server
(``scripts/serve_openvla.py``) over HTTP.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from wetlab_bench.vla import INSTRUCTION

OPEN_M = 0.04
# The box the harness lets a VLA command the tool into, in the bench frame (x, y, z in metres).
# Outside it the command is clipped: a refused action, in X-Harness's terms.
WORKSPACE = ((0.10, 0.80), (-0.45, 0.45), (0.02, 0.55))


def _matrix(quat) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, dtype=float))
    return out.reshape(3, 3)


def _quat(matrix) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(matrix, dtype=float).reshape(9))
    return out


def _rotation(vector) -> np.ndarray:
    """The rotation by ``|vector|`` radians about ``vector``."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-9:
        return np.eye(3)
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(vector, dtype=float) / angle, angle)
    return _matrix(out)


def _vector(matrix) -> np.ndarray:
    """A rotation as axis times angle."""
    quat = _quat(matrix)
    if quat[0] < 0:
        quat = -quat
    sine = float(np.linalg.norm(quat[1:]))
    return np.zeros(3) if sine < 1e-9 else quat[1:] / sine * 2.0 * math.atan2(sine, quat[0])


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rotation([0, 0, yaw]) @ _rotation([0, pitch, 0]) @ _rotation([roll, 0, 0])


class EndEffectorVLA:
    """One arm of the bench, driven by a model that answers pictures and a sentence with end-effector steps."""

    def __init__(self, model, arm: str = "pour", cameras: tuple = (("front", (256, 256)), ("wrist", (256, 256))), hold: int = 5, pos_scale: float = 0.05, rot_scale: float = 0.5, gain: float = 0.5, rotation: str = "axis_angle", closes: Callable[[float], bool] = lambda g: g > 0.0, max_chunk: int | None = None):
        """``hold``: control periods per model step (the bench runs at 50 Hz, so 5 is 10 Hz).

        A row's first three numbers times ``pos_scale`` are metres, the next three times ``rot_scale``
        are radians (``rotation``: "axis_angle" or "rpy"), both in the arm's base frame and both added
        to where the tool is now, as a robot's Cartesian controller does. ``gain`` scales both: 1.0
        asks for the whole step. ``closes`` says whether the last number means "close the fingers".
        The defaults are LIBERO's conventions; for OpenVLA use ``OPENVLA``.
        """
        self.model, self.arm, self.cameras, self.hold, self.max_chunk = model, arm, tuple(cameras), int(hold), max_chunk
        self.pos_scale, self.rot_scale, self.gain, self.rotation, self.closes = pos_scale, rot_scale, gain, rotation, closes
        self.cell, self.calls = None, 0

    def bind(self, cell) -> None:
        self.cell = cell
        robot = cell.arms[self.arm]
        base = cell.model.body(f"{self.arm}/{robot.body.base}").id
        self.base_pos, self.base = cell.data.xpos[base].copy(), cell.data.xmat[base].reshape(3, 3).copy()

    def start(self, info: dict) -> None:
        """Before a sub-goal: forget what was planned for the last one."""
        self.closed = info["arms"][self.arm]["grip_at_contact_m"] - 0.004
        self.queue, self.steps, self.command = [], 0, None
        if hasattr(self.model, "reset"):
            self.model.reset()

    def state(self, obs: dict) -> np.ndarray:
        """Where the tool is in the arm's base frame, how it is turned (axis times angle), and the two fingers."""
        arm = obs["arms"][self.arm]
        pos = self.base.T @ (np.asarray(arm["tool_pos"]) - self.base_pos)
        return np.concatenate([pos, _vector(self.base.T @ _matrix(arm["tool_quat"])), [arm["opening"], -arm["opening"]]])

    def step(self, obs: dict, instruction: str) -> dict:
        if self.steps % self.hold == 0:
            if not self.queue:
                images = {name: self.cell.render(f"wrist_{self.arm}" if name == "wrist" else name, size) for name, size in self.cameras}
                rows = np.atleast_2d(np.asarray(self.model(images, self.state(obs), instruction), dtype=float))
                if rows.ndim != 2 or rows.shape[1] != 7 or not len(rows) or not np.all(np.isfinite(rows)):
                    raise ValueError(f"the model must return (7,) or (steps, 7) finite numbers; got shape {rows.shape}")
                self.queue = list(rows[: self.max_chunk])
                self.calls += 1
            row = self.queue.pop(0)
            arm = obs["arms"][self.arm]
            turn = row[3:6] * self.rot_scale * self.gain
            turn = _rpy(*turn) if self.rotation == "rpy" else _rotation(turn)
            pos = np.asarray(arm["tool_pos"]) + self.base @ (row[:3] * self.pos_scale * self.gain)
            pos = np.array([min(max(value, low), high) for value, (low, high) in zip(pos, WORKSPACE)])
            self.command = {"pos": pos, "quat": _quat(self.base @ turn @ self.base.T @ _matrix(arm["tool_quat"])), "grip": self.closed if self.closes(float(row[6])) else OPEN_M}
        self.steps += 1
        return self.command


OPENVLA = {"cameras": (("front", (224, 224)),), "hold": 10, "pos_scale": 1.0, "rot_scale": 1.0, "gain": 1.0, "rotation": "rpy", "closes": lambda g: g < 0.5}


# -- checks the code makes for itself -----------------------------------------------------------------


def flask_lifted(by_m: float = 0.03) -> Callable[[dict, dict], bool]:
    """True once the flask is ``by_m`` higher than when the stage began, and still upright."""

    def check(obs: dict, began: dict) -> bool:
        flask = obs["objects"]["flask"]
        return bool(flask["pos"][2] - began["objects"]["flask"]["pos"][2] > by_m and flask["up"][2] > 0.95)

    return check


def never(obs: dict, began: dict) -> bool:
    return False


@dataclass
class Stage:
    """One call of the VLA as a tool: a sub-goal in words, a time limit, and the check the code makes itself."""

    name: str
    goal: str
    reached: Callable[[dict, dict], bool] = never  # (observation now, observation when the stage began)
    limit_s: float = 8.0


class Harness:
    """Policy code that calls a VLA for some sub-goals and does the rest itself."""

    LEG_S = 0.8  # each of the three moves that take the arm back to where it started

    def __init__(self, vla: EndEffectorVLA, stages: list, then=None):
        """``then`` is the code that finishes the job (a policy with ``act``), or None to stop after the stages.

        ``then`` starts from the standard start posture, so the VLA's arm is taken back there first:
        up, across, down, fingers open.
        """
        self.vla, self.stages, self.then = vla, list(stages), then
        self.cell = None

    def bind(self, cell) -> None:
        self.cell = cell
        self.vla.bind(cell)
        if hasattr(self.then, "bind"):
            self.then.bind(cell)

    def reset(self, info: dict) -> None:
        self.info, self.log = info, []
        self.mode, self.index, self.began, self.home, self.path = "vla", 0, None, None, None
        self._phase = {"pour": "", "lid": ""}
        if hasattr(self.then, "reset"):
            self.then.reset(info)

    @property
    def phase(self) -> dict:  # shown in the video
        return self.then.phase if self.mode == "code" and isinstance(getattr(self.then, "phase", None), dict) else self._phase

    def act(self, obs: dict) -> dict | None:
        arm = self.vla.arm
        if self.home is None:
            self.home = (np.array(obs["arms"][arm]["tool_pos"]), np.array(obs["arms"][arm]["tool_quat"]))
        if self.mode == "vla":
            if self.index >= len(self.stages):
                return self._hand_over(obs, back=False)
            stage = self.stages[self.index]
            if self.began is None:
                self.began, self.calls_before = obs, self.vla.calls
                self.vla.start(self.info)
                self._phase[arm] = f"VLA: {stage.goal}"
            seconds = obs["t"] - self.began["t"]
            reached = bool(stage.reached(obs, self.began))
            if reached or seconds >= stage.limit_s:
                self.log.append({"stage": stage.name, "goal": stage.goal, "reached": reached, "seconds": round(seconds, 2), "model_calls": self.vla.calls - self.calls_before})
                self.index, self.began = self.index + 1, None
                if not reached:
                    return self._hand_over(obs, back=True)
                return self.act(obs)
            return {arm: self.vla.step(obs, stage.goal)}
        if self.mode == "back":
            (start_pos, start_quat), (end_pos, end_quat), t0 = self.path[0][0], self.path[0][1], self.path[1]
            x = min(1.0, (obs["t"] - t0) / self.LEG_S)
            s = 3 * x * x - 2 * x * x * x
            quat = start_quat + s * ((end_quat if float(np.dot(start_quat, end_quat)) >= 0 else -end_quat) - start_quat)
            command = {arm: {"pos": start_pos + s * (end_pos - start_pos), "quat": quat / np.linalg.norm(quat), "grip": OPEN_M}}
            if x >= 1.0:
                self.legs.pop(0)
                if self.legs:
                    self.path = (((end_pos, end_quat), self.legs[0]), obs["t"])
                else:
                    self.mode = "code"
            return command
        return None if self.then is None else self.then.act(obs)

    def _hand_over(self, obs: dict, back: bool) -> dict | None:
        arm = self.vla.arm
        if self.then is None:
            return None
        if not back:  # every sub-goal was reached; the code that follows has to start from here
            self.mode = "code"
            return self.then.act(obs)
        now_pos, now_quat = np.array(obs["arms"][arm]["tool_pos"]), np.array(obs["arms"][arm]["tool_quat"])
        home_pos, home_quat = self.home
        high = max(now_pos[2], home_pos[2]) + 0.12
        self.legs = [(np.array([now_pos[0], now_pos[1], high]), now_quat), (np.array([home_pos[0], home_pos[1], high]), home_quat), (home_pos, home_quat)]
        self.path = (((now_pos, now_quat), self.legs[0]), obs["t"])
        self.mode = "back"
        self._phase[arm] = "code takes over: back to the start"
        return self.act(obs)


# -- models ----------------------------------------------------------------------------------------


def smolvla_libero(checkpoint: str = "lerobot/smolvla_libero", device: str | None = None):
    """SmolVLA (450 M parameters) fine-tuned on LIBERO: a Panda in simulation, two cameras, end-effector steps.

    Needs ``pip install "lerobot[smolvla]"`` and downloads the checkpoint (about 1 GB) the first time.
    It expects an 8-number state and pictures from an outside camera and a wrist camera, which is
    what ``EndEffectorVLA`` gives it by default.
    """
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    policy = SmolVLAPolicy.from_pretrained(checkpoint)
    policy.config.device = device
    policy = policy.to(device).eval()
    before, after = make_pre_post_processors(policy.config, checkpoint, preprocessor_overrides={"device_processor": {"device": device}})
    keys = [key for key in policy.config.input_features if "images" in key]

    def model(images: dict, state: np.ndarray, instruction: str) -> np.ndarray:
        batch = {"observation.state": torch.as_tensor(np.asarray(state), dtype=torch.float32)[None], "task": [instruction]}
        for key, picture in zip(keys, images.values()):
            batch[key] = torch.as_tensor(np.ascontiguousarray(picture)).permute(2, 0, 1)[None].float() / 255.0
        with torch.inference_mode():
            return after(policy.select_action(before(batch))).float().cpu().numpy().reshape(-1)

    model.reset = policy.reset
    model.name = checkpoint
    return model


def openvla_http(url: str = "http://127.0.0.1:8765", unnorm_key: str = "bridge_orig", timeout_s: float = 120.0):
    """Ask an OpenVLA server (``scripts/serve_openvla.py``) for one step at a time. Use with ``EndEffectorVLA(model, **OPENVLA)``."""
    import base64
    import io
    import urllib.request

    from PIL import Image

    def model(images: dict, state: np.ndarray, instruction: str) -> np.ndarray:
        buffer = io.BytesIO()
        Image.fromarray(next(iter(images.values()))).save(buffer, format="JPEG", quality=92)
        body = json.dumps({"image_jpeg_b64": base64.b64encode(buffer.getvalue()).decode(), "instruction": instruction, "unnorm_key": unnorm_key}).encode()
        request = urllib.request.Request(f"{url}/act", data=body, headers={"Content-Type": "application/json"})
        answer = json.loads(urllib.request.urlopen(request, timeout=timeout_s).read())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return np.asarray(answer["action"], dtype=float)

    model.name = f"openvla over {url} ({unnorm_key})"
    return model


def hold_still(images: dict, state: np.ndarray, instruction: str) -> np.ndarray:
    """A stand-in that never moves and keeps the fingers open: for tests, and to see what the take-over alone costs."""
    return np.array([0, 0, 0, 0, 0, 0, -1.0])


# -- command line -------------------------------------------------------------------------------------

MODES = {
    # the VLA is asked for one sub-goal; code checks it, and finishes the job either way
    "subgoal": lambda limit_s: [Stage("grasp", "pick up the flask", reached=flask_lifted(), limit_s=limit_s)],
    # the VLA is given the whole instruction for one arm and nothing takes over
    "alone": lambda limit_s: [Stage("everything", INSTRUCTION, reached=never, limit_s=limit_s)],
}


def build(model_name: str, mode: str, limit_s: float | None = None, url: str = "http://127.0.0.1:8765", unnorm_key: str = "bridge_orig") -> Harness:
    from wetlab_bench.scripted import Scripted

    if model_name == "smolvla_libero":
        vla = EndEffectorVLA(smolvla_libero())
    elif model_name == "openvla":
        vla = EndEffectorVLA(openvla_http(url, unnorm_key), **OPENVLA)
    elif model_name == "hold_still":
        vla = EndEffectorVLA(hold_still)
    else:
        raise ValueError(f"no model {model_name!r}; there are smolvla_libero, openvla and hold_still")
    limit_s = limit_s or (8.0 if mode == "subgoal" else 45.0)
    return Harness(vla, MODES[mode](limit_s), then=Scripted() if mode == "subgoal" else None)


def main(args) -> int:
    from wetlab_bench.policy import run_policy
    from wetlab_bench.score import RESULT_KEYS, in_words, time_score

    policy = build(args.model, args.mode, args.limit, args.url, args.unnorm_key)
    rows = []
    for seed in args.seeds:
        film = None
        if args.video:
            from wetlab_bench.video import Film

            path = Path(args.video)
            film = Film(path.with_name(f"{path.stem}_{seed}{path.suffix}") if len(args.seeds) > 1 else path, f"{args.model}: {args.mode}", f"a VLA in the loop; seed {seed}", note=f"VLA in the loop: {args.model}")
        report = run_policy(policy, seed, recorder=film, robot=args.robot)
        if film is not None:
            film.verdict(report)
            film.still(Path(film.path).with_suffix(".jpg"), width=960)
            film.close()
        row = {"seed": seed, "model": args.model, "mode": args.mode, "passed": bool(report["passed"]), "rules_kept": report["rules_kept"], "broken": list(report["broken"]), "ended": report["ended"], "error": report["error"], "stages": policy.log, "measured": report["measured"], "wall_seconds": report["wall_seconds"]}
        rows.append(row)
        stages = "; ".join(f"{s['stage']}: {'reached' if s['reached'] else 'not reached'} in {s['seconds']} s, {s['model_calls']} model calls" for s in policy.log) or "no stage finished"
        print(f"seed {seed}: {'PLATE ACCEPTED' if row['passed'] else 'plate rejected'}, {row['rules_kept']} of {len(report['rules'])} rules kept; {stages}" + ("" if row["passed"] else f"; broke {', '.join(row['broken'])}") + (f"; {row['error']}" if row["error"] else ""), flush=True)
    reached = sum(all(s["reached"] for s in row["stages"]) and bool(row["stages"]) for row in rows)
    print(f"{args.model}, {args.mode}: sub-goals reached in {reached} of {len(rows)} episodes; {sum(row['passed'] for row in rows)} of {len(rows)} plates accepted")
    score = time_score(rows)
    print(in_words(score))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"model": getattr(policy.vla.model, "name", args.model), "mode": args.mode, **{key: score[key] for key in RESULT_KEYS}, "episodes": rows}, indent=1))
    return 0
