"""Camera in, motion out, for the build-a-robot track.

The contestant designs a machine from the kit (``design.json``) with the build track's own free tools,
but writes no controller. It then operates its machine itself, in ONE live episode on a held-out seed:
it sets actuator targets for a short time, gets camera pictures and the machine's own readings back,
and goes on from there.

    python -m model_runner.build_vision --dir DIR new --task t3_lid --seed 10000
    DIR/c read docs/kit.md            DIR/c write design.json < file
    DIR/c check                       DIR/c verify --payload 0.35
    DIR/c start                       DIR/c move '{"seconds": 1.0, "set": {"lift": 0.02, "cup": 1}}'
    DIR/c look                        DIR/c done
    python -m model_runner.build_vision --dir DIR finish      (the runner: end and score what is there)

The episode is the benchmark's own ``robot_builder.episode.Episode``, stepped by its own ``run`` and
scored by the task's own ``finish``. This module stands where a controller stands: ``Operator.step``
hands out the targets of the motion being carried out and, when there is none, answers the last call
and waits for the next one, so simulated time stands still while the contestant thinks. The episode
lives in one background process per experiment; if that process is lost the next call starts a new one,
which replays the logged calls first (the simulation is deterministic).

The contestant gets pictures (the four fixed views of ``robot_builder.render``) and what the machine
reports about itself: every actuator's encoder (for a vacuum cup, its seal switch) and the sensors in
``KEPT_SENSORS``. It never gets object positions, liquid amounts or the score: the sensors that report
on the bench (the kit's camera, depth camera, lidar, distance, level, scale) are withheld, and the
verdict goes to ``DIR/../_results/<name>.json`` and is never printed through ``DIR/c``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

from model_runner import prompt
from model_runner.tools import Workspace

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_REAL_MINUTES = 60.0
MAX_CALL_S, MAX_SEGMENTS, MAX_LIVE_CALLS = 3.0, 8, 200
MAX_CHARS = 20_000
WAIT_S = 100.0  # how long one call waits for the bench before it says "still working"
VIEW_W, VIEW_H = 640, 480
STRIP_AT = (0.2, 0.4, 0.6, 0.8)
KEPT_SENSORS = ("bumper", "tactile", "load_cell", "force_torque", "imu")  # the machine reporting about itself
INTERNAL_VERBS = ("new", "serve", "finish")
TASK_NOTES = {"t1_reach": " The three targets are drawn as translucent spheres of their true size (the 15 mm tolerance): the first is red, the second orange, the third yellow."}

HEADER = """This is the camera track of Robot Builder Bench: you design a machine for the job below, and then you operate it yourself from camera pictures. The task brief and the parts kit follow as every contestant gets them; the rules of this track come after them and take precedence wherever the two differ.

"""

PROMPT_TRACK = """
## How you work in this track: design the machine, then operate it yourself (camera in, motion out)

Everything above about `controller.py`, about what a controller is told (`info`, `obs`), about practice runs (`rbb run`) and about `rbb submit` does not apply here. You write no program. First you design the machine. Then you are in the loop yourself, for ONE live episode of `{task}`: you look at camera pictures, set the machine's actuator targets for a short time, the bench carries that out, and you look again. Simulated time stands still while you think, so take the time you need between motions; but the task counts simulated seconds ({limit:g} in all).

Nobody tells you where the labware or the targets really are in the live episode (they differ from the nominal places in the brief by the amounts the brief gives), how much liquid is where, or how you are doing. You have the pictures, and what the machine reports about itself.

Your only tools:
1. Your Bash tool, only to call the bench's command `{c}`.
   Designing (free, as often as you like):
   - `{c} read PATH` reads a file of your work folder, for example `docs/kit.md` (add `--offset N --limit N` for a part of a long file);
   - `{c} write design.json <<'EOF'` followed by the content and a line `EOF`;
   - `{c} check` assembles design.json and reports errors, cost, where every part ended up and overlaps at the start pose (add `--seed N`, 0 to 4, for another practice layout);
   - `{c} verify` is the hardware calculation (add `--payload KG`).
   Operating:
   - `{c} start` freezes design.json and starts the one live episode, on a layout you have not seen. If the design cannot stand on that bench it says why, and nothing is frozen yet.
   - `{c} move 'JSON'` sets actuator targets for a stated time (at most {max_call:g} simulated seconds per call), then gives pictures.
   - `{c} look` gives pictures of the bench as it is now; no time passes.
   - `{c} done` says you have finished: the episode ends there and is scored as the brief says. Call it once, at the very end.
2. Your Read tool, only to open the one picture file that each call names.
Use no other tool, read or list nothing else on this machine (the file `{c}` and its folder included, apart from the pictures it names), run nothing else, start no agents. Every call is logged.

`start`, `move` and `look` print the simulated time, then one line per actuator of your design with what the machine reports about itself: `at` (its encoder; `speed` for a velocity drive; `sealed` for a vacuum cup, 1 when its vacuum switch reports a seal) and `told` (the target it was last given, after clipping to its range); then the readings of those sensors of your design that report on the machine itself (bumper, tactile pad, load cell, force-torque, inertial unit); then the path of one JPEG. Sensors that report on the bench (the kit's camera, depth camera, lidar, distance, level, scale) are not read out in this track, so do not spend budget on them.

The JPEG shows four fixed views of the bench at the end of the motion, each labelled: three-quarter (from the near right corner), top (looking straight down; +X is up in the picture, +Y is left), front (from your side, looking along +X; +Y is left) and side (looking along +Y; +X is right). Their framing is fixed for the whole episode.{note} The bench top carries a line every 0.1 m; at the origin a red bar points along +X and a green bar along +Y. Under the four views are up to four smaller three-quarter views taken during the motion, oldest first.

A motion is one segment or a list of up to {segments} segments carried out one after the other, {max_call:g} s in all at most:

    {c} move '{{"seconds": 1.0, "set": {{"lift": 0.02, "cup": 1}}}}'

`set` names actuators of your design by part id and gives each the command value a controller would return for it (see the kit: metres or radians for a position drive, the opening for a gripper, a speed for a velocity drive, 1 or 0 for suction). An actuator you leave out keeps the target it had; `{{"seconds": 0.5}}` only lets time pass. Targets are not eased: each actuator moves to its target as the kit says it can (rated speed, acceleration and force), so a long travel can take several calls; compare `at` with `told`.

The episode ends when you call `done`, or by itself after {limit:g} simulated seconds, or after {max_real:g} minutes of real time counted from your first call (designing and thinking included): then it is scored as it stands; without a started episode the score is 0. Every call prints the real time used. You have one attempt: nothing can be undone or tried again, and the score is not shown to you. Finish with a short report: your design and its cost, what you did, what you saw that made you do it, and your honest probability (0 to 1) that the task was solved.

Begin.
"""


def _plain(value):
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save(path: Path, data) -> None:
    """Write JSON so that a reader never sees half a file."""
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(data, indent=1, default=_plain))
    os.replace(scratch, path)


def load_state(folder: Path) -> dict:
    return json.loads((folder / "episode.json").read_text())


def result_path(folder: Path) -> Path:
    return folder.parent / "_results" / f"{folder.name}.json"


def commit() -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_result(folder: Path, state: dict, record: dict) -> Path:
    from robot_builder.kit import KIT_VERSION

    log = folder / "transcript.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.is_file() else []
    frozen = folder / "design_frozen.json"
    requests = [json.loads(path.read_text()) for path in sorted((folder / "live").glob("req_*.json"))]
    full = {
        "track": "build_vision",
        "name": folder.name,
        "task": state["task"],
        "seed": state["seed"],
        "kit_version": KIT_VERSION,
        "commit": commit(),
        **record,
        "design_calls": sum(1 for row in rows if row["verb"] in ("read", "write", "check", "verify")),
        "live_calls": len(requests) + (1 if frozen.is_file() else 0),  # `start` and every look, move and done after it
        "moves": sum(1 for request in requests if request["verb"] == "move"),
        "simulated_seconds_commanded": round(sum(steps for request in requests if request["verb"] == "move" for steps, _ in request["segments"]) * 0.02, 2),
        "real_minutes": None if state.get("started") is None else round((time.time() - state["started"]) / 60.0, 2),
        "limits": {"real_minutes": MAX_REAL_MINUTES, "seconds_per_move": MAX_CALL_S, "live_calls": MAX_LIVE_CALLS},
        "sensors_kept": list(KEPT_SENSORS),
        "design": json.loads(frozen.read_text()) if frozen.is_file() else None,
    }
    path = result_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, full)
    return path


# -- the live episode: one background process per experiment ------------------------------------------


class Operator:
    """Stands where a controller (and a recorder) stands in the benchmark's own ``Episode``."""

    seconds = 0.0  # the benchmark's stopwatch for controller code; none runs here

    def __init__(self, folder: Path, state: dict, task):
        self.folder, self.live, self.task = folder, folder / "live", task
        self.deadline = state["started"] + MAX_REAL_MINUTES * 60.0
        self.episode = None
        self.views = None
        self.queue: list = []  # one dict of targets per control step still to carry out
        self.current = {"n": 0, "verb": "start", "silent": (self.live / "resp_000.json").is_file()}
        self.next_n = 1
        self.strip: list = []
        self.strip_steps: set = set()
        self.step_in_call = 0
        self.finished_by = None
        self.stepped = False
        self.crash = None

    def setup(self, info: dict) -> None:
        pass  # what a controller is told (nominal places, targets) is not passed on

    def step(self, obs: dict) -> dict:
        try:
            return self._step(obs)
        except Exception:
            self.crash = traceback.format_exc()
            raise

    def _step(self, obs: dict) -> dict:
        self.stepped = True
        while not self.queue:
            if self.current is not None:
                self.answer(obs)
                self.current = None
            request = self.wait()
            if request is None:
                self.finished_by = "real_time_limit"
                return {"done": True}
            self.current = request
            if request["verb"] == "done":
                self.finished_by = request.get("by", "model")
                return {"done": True}
            if request["verb"] == "move":
                self.queue = [dict(targets) for steps, targets in request["segments"] for _ in range(int(steps))]
                total = len(self.queue)
                self.strip, self.step_in_call = [], 0
                self.strip_steps = ({round(fraction * total) for fraction in STRIP_AT} - {0, total}) if total >= 5 else set()
        self.step_in_call += 1
        return self.queue.pop(0)

    def wait(self) -> dict | None:
        """The next call, in order; None when the real-time limit passes first."""
        path = self.live / f"req_{self.next_n:03d}.json"
        while not path.is_file():
            if time.time() >= self.deadline:
                return None
            time.sleep(0.05)
        request = json.loads(path.read_text())
        request["silent"] = (self.live / f"resp_{self.next_n:03d}.json").is_file()  # answered before a restart: replay only
        self.next_n += 1
        return request

    def capture(self, episode) -> None:
        """Called by the episode after every control step: keep a few frames from during a motion."""
        if self.current is None or self.current.get("silent") or self.step_in_call not in self.strip_steps:
            return
        self.strip_steps.discard(self.step_in_call)
        self.strip.append((episode.time, self.views.image(episode.data, "three_quarter")))

    def readings(self, obs: dict) -> dict:
        episode = self.episode
        actuators = {}
        for drive in episode.drives:
            info = drive["info"]
            value, told = obs["joints"][info.part], float(drive["target"])
            if info.kind == "suction":
                actuators[info.part] = {"sealed": int(value > 0.5), "told": int(told >= 0.5)}
            elif info.kind == "velocity":
                actuators[info.part] = {"speed": round(float(value), 4), "told": round(told, 4)}
            else:
                actuators[info.part] = {"at": round(float(value), 5), "told": round(told, 5)}
        sensors = {part: reading for part, reading in obs["sensors"].items() if episode.compiled.sensors[part].kind in KEPT_SENSORS}
        return {"actuators": actuators, "sensors": sensors}

    def machine(self) -> dict:
        episode = self.episode
        actuators = {}
        for drive in episode.drives:
            info = drive["info"]
            actuators[info.part] = {"kind": info.kind, "range": [float(info.spec.command[0]), float(info.spec.command[1])], "starts_at": float(info.init)}
        withheld = {part: info.kind for part, info in episode.compiled.sensors.items() if info.kind not in KEPT_SENSORS}
        return {"actuators": actuators, "sensors_not_read_out": withheld}

    def sheet(self, path: Path, strip: list) -> None:
        from PIL import Image, ImageDraw

        episode = self.episode
        title = f"{self.task.id}, live episode: now t = {episode.time:.2f} s of {self.task.time_limit_s:g} s. Bench lines every 0.1 m; red bar = +X, green bar = +Y."
        canvas = self.views.sheet(episode.data, title)
        if strip:
            top, width, height = canvas, VIEW_W // 2, VIEW_H // 2
            canvas = Image.new("RGB", (top.width, top.height + 18 + height), (255, 255, 255))
            canvas.paste(top, (0, 0))
            ImageDraw.Draw(canvas).text((4, top.height + 3), "during the motion (three-quarter view), oldest first:", fill=(0, 0, 0))
            for index, (moment, frame) in enumerate(strip[:4]):
                tile = Image.fromarray(frame).resize((width, height))
                label = f"t = {moment:.2f} s"
                draw = ImageDraw.Draw(tile)
                draw.rectangle((0, 0, 8 + 6 * len(label), 16), fill=(0, 0, 0))
                draw.text((4, 3), label, fill=(255, 255, 255))
                canvas.paste(tile, (index * width, top.height + 18))
        canvas.save(path, quality=85)

    def answer(self, obs: dict, over: bool = False) -> None:
        request = self.current
        if request.get("silent"):
            return
        n = request["n"]
        picture = self.folder / f"look_{n:03d}.jpg"
        self.sheet(picture, self.strip if request["verb"] == "move" else [])
        reply = {"n": n, "ok": True, "t": round(self.episode.time, 2), "limit": self.task.time_limit_s, "over": over, **self.readings(obs), "picture": str(picture)}
        if request["verb"] == "start":
            reply["machine"] = self.machine()
        save(self.live / f"resp_{n:03d}.json", reply)

    def close(self, result, state: dict, design) -> None:
        """The benchmark's ``run`` has returned: file the verdict where the contestant cannot see it."""
        from robot_builder.evaluate import RUNGS

        episode = self.episode
        if self.crash:
            (self.live / "crash.txt").write_text(self.crash)
            save(self.live / f"resp_{(self.current or {'n': self.next_n - 1})['n']:03d}.json", {"ok": False, "crash": True})
            return
        if not self.stepped:  # the design could not start on this layout: nothing is frozen, nothing is scored
            issues = [str(issue) for issue in result.issues if getattr(issue, "severity", "error") == "error"] or [result.ended]
            save(self.live / "resp_000.json", {"n": 0, "ok": False, "ended": result.ended, "issues": issues})
            return
        reasons = []
        if result.ended in ("physics_unstable", "robot_fell_off_bench", "controller_error", "controller_too_slow"):
            rung = 5
            reasons = [next((event["detail"] for event in result.events if event["event"] == result.ended), result.ended)]
        elif result.score <= 0.0:
            rung = 6
        else:
            rung = 8 if result.success else 7
        finished_by = self.finished_by or {"time_limit": "sim_time_limit"}.get(result.ended, result.ended)
        write_result(
            self.folder,
            state,
            {
                "score": round(float(result.score), 4),
                "solved": bool(result.success),
                "rung": rung,
                "rung_name": RUNGS[rung],
                "ended": result.ended,
                "finished_by": finished_by,
                "reasons": reasons,
                "components": result.components,
                "metrics": result.metrics,
                "events": result.events,
                "issues": [str(issue) for issue in result.issues],
                "sim_seconds": round(float(result.sim_seconds), 2),
                "time_limit_s": self.task.time_limit_s,
                "design_cost": round(design.cost, 2),
                "budget": self.task.budget,
                "parts": len(design.parts),
            },
        )
        if self.current is not None:
            self.answer(episode._observe(), over=True)
        save(self.live / "over.json", {"finished_by": finished_by, "t": round(float(result.sim_seconds), 2)})


def serve(folder: Path) -> int:
    from robot_builder.episode import Episode
    from robot_builder.evaluate import load_submission
    from robot_builder.render import Views
    from robot_builder.tasks import get_task

    state = load_state(folder)
    live = folder / "live"
    (live / "pid").write_text(str(os.getpid()))
    task = get_task(state["task"])
    design = load_submission(folder / "design_frozen.json", None).design
    operator = Operator(folder, state, task)
    try:
        episode = Episode(task, design, state["seed"], operator, operator)
        operator.episode = episode
        operator.views = Views(episode.model, VIEW_W, VIEW_H)
        operator.views.frame(episode.data)  # framing fixed on the start pose, the same after a restart
        result = episode.run()
        operator.close(result, state, design)
    except Exception:
        (live / "crash.txt").write_text(traceback.format_exc())
        raise
    finally:
        if operator.views is not None:
            operator.views.close()
    return 0


def launch(folder: Path) -> subprocess.Popen:
    live = folder / "live"
    live.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), PYTHONDONTWRITEBYTECODE="1")
    with (live / "serve.log").open("a") as log:
        process = subprocess.Popen([sys.executable, "-m", "model_runner.build_vision", "--dir", str(folder), "serve"], cwd=str(folder), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    (live / "pid").write_text(str(process.pid))
    return process


def alive(folder: Path) -> bool:
    try:
        os.kill(int((folder / "live" / "pid").read_text()), 0)
    except (OSError, ValueError):
        return False
    return True


def wait_response(folder: Path, n: int, process: subprocess.Popen | None, timeout: float = WAIT_S) -> dict | None:
    """The bench's answer to call n; None if it is still working; {"lost": True} if its process is gone."""
    path = folder / "live" / f"resp_{n:03d}.json"
    end = time.time() + timeout
    while time.time() < end:
        if path.is_file():
            return json.loads(path.read_text())
        gone = process.poll() is not None if process is not None else not alive(folder)
        if gone:
            return json.loads(path.read_text()) if path.is_file() else {"lost": True}
        time.sleep(0.05)
    return None


def live_call(folder: Path, state: dict, request: dict) -> dict | None:
    live = folder / "live"
    if (live / "over.json").is_file():
        return {"over": True, "nothing_new": True}
    process = None if alive(folder) else launch(folder)  # a new process replays the logged calls, then carries on
    n = state["requests"]
    if n > 1 and not (live / f"resp_{n - 1:03d}.json").is_file():  # an earlier call is still being carried out
        reply = wait_response(folder, n - 1, process)
        if reply is not None:
            reply["late"] = True
        return reply
    save(live / f"req_{n:03d}.json", {**request, "n": n})
    state["requests"] = n + 1
    save(folder / "episode.json", state)
    reply = wait_response(folder, n, process)
    if reply is not None and reply.get("lost") and (live / "over.json").is_file():
        return {"over": True, "nothing_new": True}
    return reply


def parse_motion(text: str, actuators: dict) -> list:
    """[[control steps, {actuator: value}], ...] or ValueError with words for the contestant."""
    from robot_builder.episode import CONTROL_DT

    try:
        motion = json.loads(text)
    except ValueError as error:
        raise ValueError(f"the motion is not valid JSON: {error}") from None
    segments = motion if isinstance(motion, list) else [motion]
    if not 1 <= len(segments) <= MAX_SEGMENTS:
        raise ValueError(f"a motion is 1 to {MAX_SEGMENTS} segments")
    out, total = [], 0.0
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) - {"seconds", "set"}:
            raise ValueError('a segment is an object with "seconds" and, optionally, "set"')
        seconds, targets = segment.get("seconds"), segment.get("set", {})
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not CONTROL_DT <= seconds <= MAX_CALL_S:
            raise ValueError(f'"seconds" must be a number from {CONTROL_DT:g} to {MAX_CALL_S:g}')
        if not isinstance(targets, dict):
            raise ValueError('"set" must be an object: actuator id -> command value')
        unknown = sorted(set(targets) - set(actuators))
        if unknown:
            raise ValueError(f"no actuator named {unknown}; the actuators of your machine are {sorted(actuators)}")
        for name, value in targets.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) > 1e6:
                raise ValueError(f'the command for "{name}" must be a number')
        total += float(seconds)
        out.append([max(1, round(float(seconds) / CONTROL_DT)), {name: float(value) for name, value in targets.items()}])
    if total > MAX_CALL_S + 1e-9:
        raise ValueError(f"one call carries out at most {MAX_CALL_S:g} simulated seconds; this motion is {total:g} s")
    return out


# -- the command line ----------------------------------------------------------------------------------


def command_new(folder: Path, args) -> int:
    from robot_builder.tasks import get_task

    task = get_task(args.task)
    if (folder / "episode.json").is_file():
        print(f"{folder} already holds an experiment; choose a new folder")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    work = Workspace(folder / "work", REPO_ROOT, task.id, python=sys.executable, max_output_chars=MAX_CHARS)
    work.write_docs()
    wrapper = folder / "c"
    wrapper.write_text(f'#!/bin/sh\nexport PYTHONPATH="{REPO_ROOT}" PYTHONDONTWRITEBYTECODE=1\nexec "{sys.executable}" -m model_runner.build_vision --dir "{folder}" --contestant "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    save(folder / "episode.json", {"task": task.id, "seed": args.seed, "phase": "design", "created": time.time(), "started": None, "requests": 0, "actuators": {}})
    opening = prompt.opening_message(task.id, (work.folder / "docs" / f"{task.id}.md").read_text(), (work.folder / "docs" / "kit.md").read_text())
    rules = PROMPT_TRACK.format(c=wrapper, task=task.id, note=TASK_NOTES.get(task.id, ""), limit=task.time_limit_s, max_call=MAX_CALL_S, segments=MAX_SEGMENTS, max_real=MAX_REAL_MINUTES)
    (folder / "PROMPT.md").write_text(HEADER + opening.removesuffix(" Begin.") + "\n" + rules)
    print(f"{task.id} seed {args.seed} ready in {folder}; the contestant's opening words are in {folder / 'PROMPT.md'}")
    return 0


def not_started_record(folder: Path, state: dict, finished_by: str) -> dict:
    from robot_builder.evaluate import RUNGS, load_submission, static_rung
    from robot_builder.tasks import get_task

    task = get_task(state["task"])
    design_path = folder / "work" / "design.json"
    rung, reasons, submission = 0, ["no design.json was written"], None
    if design_path.is_file():
        submission = load_submission(design_path, None)
        rung, reasons = static_rung(submission, task)
    design = submission.design if submission is not None else None
    return {
        "score": 0.0,
        "solved": False,
        "rung": rung,
        "rung_name": RUNGS[rung],
        "ended": "not_started",
        "finished_by": finished_by,
        "reasons": [*reasons, "the live episode was never started"],
        "components": {},
        "metrics": {},
        "events": [],
        "issues": [],
        "sim_seconds": 0.0,
        "time_limit_s": task.time_limit_s,
        "design_cost": None if design is None else round(design.cost, 2),
        "budget": task.budget,
        "parts": None if design is None else len(design.parts),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.build_vision", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="this experiment's folder")
    parser.add_argument("--contestant", action="store_true", help="set by the wrapper DIR/c: the runner's own verbs are refused")
    verbs = parser.add_subparsers(dest="verb", required=True)
    sub = verbs.add_parser("new")
    sub.add_argument("--task", required=True)
    sub.add_argument("--seed", type=int, required=True)
    sub = verbs.add_parser("read")
    sub.add_argument("path")
    sub.add_argument("--offset", type=int, default=0)
    sub.add_argument("--limit", type=int, default=30000)
    sub = verbs.add_parser("write")
    sub.add_argument("path")
    sub = verbs.add_parser("check")
    sub.add_argument("--seed", type=int)
    sub = verbs.add_parser("verify")
    sub.add_argument("--payload", type=float)
    verbs.add_parser("start")
    sub = verbs.add_parser("move")
    sub.add_argument("motion")
    verbs.add_parser("look")
    verbs.add_parser("done")
    verbs.add_parser("finish")
    verbs.add_parser("serve")
    args = parser.parse_args(argv)
    folder = Path(args.dir).resolve()
    if args.contestant and args.verb in INTERNAL_VERBS:
        print(f"`{args.verb}` is not one of your commands.")
        return 1
    if args.verb == "new":
        return command_new(folder, args)
    if args.verb == "serve":
        return serve(folder)

    state = load_state(folder)
    if state["started"] is None and args.verb != "finish":
        state["started"] = time.time()  # the clock starts with the contestant's first call
        save(folder / "episode.json", state)
    minutes = 0.0 if state["started"] is None else (time.time() - state["started"]) / 60.0
    out_of_time = minutes >= MAX_REAL_MINUTES
    began = time.monotonic()
    said: list = []
    row: dict = {"verb": args.verb}

    def say(text: str = "") -> None:
        said.append(text)
        print(text)

    def close(code: int = 0) -> int:
        if args.verb != "finish":
            print(f"real time: {minutes:.1f} of {MAX_REAL_MINUTES:g} minutes (designing and thinking included; at the limit the episode is ended and scored as it stands)")
        with (folder / "transcript.jsonl").open("a") as handle:
            handle.write(json.dumps({"t": round(time.time(), 2), **row, "seconds": round(time.monotonic() - began, 2), "output": "\n".join(said)[:4000]}) + "\n")
        return code

    def show(reply: dict) -> None:
        if reply.get("late"):
            say("This is the result of your EARLIER call, which the bench had not finished; the command you sent now was NOT carried out. Send it again if you still want it.")
        if "machine" in reply:
            say("The live episode has started; design.json is frozen. Actuators of your machine (id: kind, command range, where it starts):")
            for name, entry in reply["machine"]["actuators"].items():
                say(f"  {name}: {entry['kind']}, {entry['range'][0]:g} to {entry['range'][1]:g}, starts at {entry['starts_at']:g}")
            if reply["machine"]["sensors_not_read_out"]:
                say(f"  not read out in this track: {json.dumps(reply['machine']['sensors_not_read_out'])}")
        say(f"simulated time: {reply['t']:.2f} s of {reply['limit']:g}")
        for name, reading in reply["actuators"].items():
            say(f"{name}: {json.dumps(reading)}")
        for name, reading in reply["sensors"].items():
            say(f"sensor {name}: {json.dumps(reading)}")
        say(f"picture: {reply['picture']}")

    over_words = "The episode is over and has been scored; the score is not shown to you. No more calls are carried out. Give your final report."

    # the runner's own verb: end and score whatever is there
    if args.verb == "finish":
        if state["phase"] == "design":
            if not result_path(folder).is_file():
                write_result(folder, state, not_started_record(folder, state, "runner"))
        elif not (folder / "live" / "over.json").is_file():
            live_call(folder, state, {"verb": "done", "by": "runner"})
        state["phase"] = "over"
        save(folder / "episode.json", state)
        record = json.loads(result_path(folder).read_text()) if result_path(folder).is_file() else None
        if record is None:
            say(f"no result was written; see {folder / 'live'}")
            return close(1)
        say(f"{record['task']} seed {record['seed']}: score {record['score']:.3f}, solved {record['solved']}, rung {record['rung']} ({record['rung_name']}), ended {record['ended']}, finished by {record['finished_by']}, {record['moves']} moves; {result_path(folder)}")
        return close()

    if state["phase"] == "over" or (folder / "live" / "over.json").is_file() and state["phase"] == "live":
        state["phase"] = "over"
        save(folder / "episode.json", state)
        say(over_words)
        return close()

    if out_of_time:
        if state["phase"] == "design":
            write_result(folder, state, not_started_record(folder, state, "real_time_limit"))
        else:
            live_call(folder, state, {"verb": "done", "by": "real_time_limit"})
        state["phase"] = "over"
        save(folder / "episode.json", state)
        row["refused"] = "real_time_limit"
        say(f"The {MAX_REAL_MINUTES:g} minutes of real time are used up. " + over_words)
        return close()

    # designing: the build track's own tools
    if args.verb in ("read", "write", "check", "verify"):
        work = Workspace(folder / "work", REPO_ROOT, state["task"], python=sys.executable, max_output_chars=MAX_CHARS)
        name = {"read": "read_file", "write": "write_file"}.get(args.verb, args.verb)
        call: dict = {}
        if args.verb == "read":
            call = {"path": args.path, "offset": args.offset, "limit": args.limit}
        elif args.verb == "write":
            if args.path != "design.json":
                row["refused"] = "path"
                say("You can write only design.json: in this track there is no controller.py.")
                return close()
            if state["phase"] != "design":
                row["refused"] = "frozen"
                say("design.json is frozen: the live episode has started.")
                return close()
            call = {"path": args.path, "content": sys.stdin.read()}
        elif args.verb == "check" and args.seed is not None:
            call = {"seed": args.seed}
        elif args.verb == "verify" and args.payload is not None:
            call = {"payload_kg": args.payload}
        text, is_error = work.execute(name, call)
        row["args"] = {key: (f"<{len(value)} characters>" if isinstance(value, str) and len(value) > 300 else value) for key, value in call.items()}
        row["is_error"] = is_error
        say(text)
        return close()

    if args.verb == "start":
        from robot_builder.evaluate import load_submission, static_rung
        from robot_builder.tasks import get_task

        if state["phase"] != "design":
            say("The live episode has already been started; there is only one. Use `look`, `move` and `done`.")
            return close()
        design_path = folder / "work" / "design.json"
        if not design_path.is_file():
            say("There is no design.json yet: write it first.")
            return close()
        rung, reasons = static_rung(load_submission(design_path, None), get_task(state["task"]))
        if rung < 3:
            row["refused"] = "design"
            say("This design cannot be started, so nothing is frozen; correct design.json and call `start` again:")
            for reason in reasons:
                say(f"  {reason}")
            return close()
        live = folder / "live"
        if live.exists():
            shutil.rmtree(live)
        shutil.copyfile(design_path, folder / "design_frozen.json")
        process = launch(folder)
        reply = wait_response(folder, 0, process)
        if reply is None:
            state["phase"], state["requests"] = "live", 1
            save(folder / "episode.json", state)
            say("The bench is still setting the episode up; design.json is frozen. Call `look` in a moment.")
            return close()
        if not reply.get("ok"):
            (folder / "design_frozen.json").unlink(missing_ok=True)
            row["refused"] = "crash" if reply.get("lost") or reply.get("crash") else "start_pose"
            if row["refused"] == "crash":
                say("The bench could not set the episode up (a fault of the bench, not of your design); nothing is frozen. Call `start` again.")
                return close(1)
            say("This design cannot start on the bench of the live episode, so nothing is frozen; correct design.json and call `start` again:")
            for issue in reply.get("issues", []):
                say(f"  {issue}")
            return close()
        state["phase"], state["requests"], state["actuators"] = "live", 1, reply["machine"]["actuators"]
        save(folder / "episode.json", state)
        show(reply)
        return close()

    # operating
    if state["phase"] != "live":
        say("The live episode has not been started: design first, then call `start`.")
        return close()
    first = folder / "live" / "resp_000.json"
    if not state["actuators"] and first.is_file():  # `start` had not been answered when its call returned
        reply = json.loads(first.read_text())
        if not reply.get("ok"):
            state["phase"] = "design"
            save(folder / "episode.json", state)
            (folder / "design_frozen.json").unlink(missing_ok=True)
            say("This design could not start on the bench of the live episode, so nothing is frozen; correct design.json and call `start` again:")
            for issue in reply.get("issues", []):
                say(f"  {issue}")
            return close()
        state["actuators"] = reply["machine"]["actuators"]
        save(folder / "episode.json", state)
    request: dict = {"verb": args.verb}
    if args.verb == "move":
        try:
            request["segments"] = parse_motion(args.motion, state["actuators"])
        except ValueError as error:
            row["refused"] = "motion"
            say(f"Not carried out (no time has passed): {error}.")
            return close()
        row["args"] = {"motion": args.motion[:2000]}
    if state["requests"] >= MAX_LIVE_CALLS:
        request = {"verb": "done", "by": "call_limit"}
    reply = live_call(folder, state, request)
    if reply is None:
        say("The bench is still carrying this out. Call `look` in a moment to get the result; do not send the command again.")
        return close()
    if reply.get("lost") or reply.get("crash"):
        row["refused"] = "crash"
        say("The bench did not answer (a fault of the bench). Call `look`; the episode is replayed to where it was.")
        return close(1)
    if not reply.get("nothing_new"):
        show(reply)
    if reply.get("over"):
        state["phase"] = "over"
        save(folder / "episode.json", state)
        say(over_words)
    return close()


if __name__ == "__main__":
    raise SystemExit(main())
