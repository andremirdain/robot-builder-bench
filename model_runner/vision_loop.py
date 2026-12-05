"""Camera in, motion out: a model in the loop on the main task (pour an agar plate, two prebuilt arms).

The model writes no program. It gets pictures from the bench's cameras and what the arms report about
themselves, commands a short motion, the bench carries it out, and it gets new pictures; simulated
time stands still while it thinks. It never gets object positions, millilitres or the state of the
rules. The episode is stepped by the benchmark's own ``Workcell`` and judged by its own 14 rules.

    python -m model_runner.vision_loop --dir DIR new --seed 3     # a randomised bench, PROMPT.md, the command DIR/v
    DIR/v look                                                    # pictures, no time passes
    DIR/v move '{"duration": 1.0, "lid": {"delta": [0, 0, -0.05]}}'
    DIR/v done                                                    # the plate stands 8 s and is judged

Every experiment moves the dish and the flask by up to about 2 cm from their nominal places and
starts each hand up to 3 cm from its usual start, from the experiment's seed. The episode is kept as
the list of commands and replayed from the start for every call (the simulation is deterministic and
takes a few seconds), so no process has to stay alive between calls.

When the episode is over its result is written next to the experiment's folder, never into it:
``DIR/../_results/<name of DIR>.json``. It is the record ``wetlab_bench.score.result_record`` makes
(the episode with its rules and measurements, and the time-score fields every track writes) with what
the camera loop knows on top: sensors, backdrop, where things stood, how many calls, real minutes.
The model is shown none of it.

``new --backdrop lab`` puts the pictures of the lab room around the bench (``wetlab_bench.workcell``);
the physics and the rules are the same. With it the grid on the bench top is gone, although the
prompt goes on saying that the bench top carries lines.

This file needs one checkout and nothing else: ``wetlab_bench`` is the package next to it, and the
command ``DIR/v`` it writes starts this same file with this same interpreter. Written on the branch
``llm-bench`` and brought here with the time score added.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # the checkout: the folder that holds model_runner and wetlab_bench
ARMS = ("pour", "lid")
MAX_CALL_S, MIN_SEGMENT_S, MAX_CALLS = 3.0, 0.1, 150
MAX_REAL_MINUTES = 60.0  # of real time per experiment, thinking included; then the episode is judged as it stands
VIEW, STRIP = 400, 200
GLASS_NOTE = "Clear plastic and glass read as surfaces like anything else (on the lid you get the top of the lid). A line that starts with WARNING about depth accuracy can be ignored: readings on the bench top are good to about a millimetre."


# -- small rotation helpers ----------------------------------------------------------------------------


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_axis(axis, deg: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    half = math.radians(deg) / 2.0
    return np.array([math.cos(half), *(math.sin(half) * axis / np.linalg.norm(axis))])


def turn(quat, vector) -> np.ndarray:
    w, x, y, z = quat
    matrix = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return matrix @ np.asarray(vector, dtype=float)


def slerp(a, b, s: float) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + s * (b - a)
        return out / np.linalg.norm(out)
    angle = math.acos(dot)
    return (math.sin((1 - s) * angle) * a + math.sin(s * angle) * b) / math.sin(angle)


def ease(u: float) -> float:
    return 10 * u**3 - 15 * u**4 + 6 * u**5


# -- commands ------------------------------------------------------------------------------------------


def numbers(value, size: int, what: str) -> list:
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise ValueError(f"{what} must be {size} numbers")
    return [float(v) for v in value]


def check(call) -> list:
    """A command as the model wrote it -> a list of clean segments; ValueError says what is wrong."""
    segments = call if isinstance(call, list) else [call]
    if not segments or not all(isinstance(segment, dict) for segment in segments):
        raise ValueError("a motion is one segment {...} or a list of segments [{...}, {...}]")
    clean, total = [], 0.0
    for segment in segments:
        unknown = set(segment) - {"duration", *ARMS}
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}; a segment has duration, pour, lid")
        duration = segment.get("duration")
        if not isinstance(duration, (int, float)) or not MIN_SEGMENT_S <= duration <= MAX_CALL_S:
            raise ValueError(f"every segment needs a duration between {MIN_SEGMENT_S} and {MAX_CALL_S} seconds")
        total += duration
        entry = {"duration": round(float(duration), 3)}
        for arm in ARMS:
            command = segment.get(arm)
            if command is None:
                continue
            if not isinstance(command, dict) or set(command) - {"pos", "delta", "rotate", "quat", "grip"}:
                raise ValueError(f"{arm}: a command has keys from pos, delta, rotate, quat, grip")
            if "pos" in command and "delta" in command:
                raise ValueError(f"{arm}: give pos or delta, not both")
            if "rotate" in command and "quat" in command:
                raise ValueError(f"{arm}: give rotate or quat, not both")
            item = {}
            for key in ("pos", "delta"):
                if key in command:
                    item[key] = numbers(command[key], 3, f"{arm}.{key}")
            if "quat" in command:
                item["quat"] = numbers(command["quat"], 4, f"{arm}.quat")
                if np.linalg.norm(item["quat"]) < 1e-6:
                    raise ValueError(f"{arm}.quat is zero")
            if "rotate" in command:
                rotate = command["rotate"]
                if not isinstance(rotate, dict) or set(rotate) - {"axis", "deg", "about"} or "axis" not in rotate or "deg" not in rotate:
                    raise ValueError(f'{arm}.rotate is {{"axis": [x, y, z], "deg": angle}} with an optional "about": [x, y, z]')
                item["rotate"] = {"axis": numbers(rotate["axis"], 3, f"{arm}.rotate.axis"), "deg": float(rotate["deg"])}
                if np.linalg.norm(item["rotate"]["axis"]) < 1e-6:
                    raise ValueError(f"{arm}.rotate.axis is zero")
                if rotate.get("about") is not None:
                    item["rotate"]["about"] = numbers(rotate["about"], 3, f"{arm}.rotate.about")
            if "grip" in command:
                if not isinstance(command["grip"], (int, float)) or not 0.0 <= command["grip"] <= 0.04:
                    raise ValueError(f"{arm}.grip is between 0 and 0.04")
                item["grip"] = float(command["grip"])
            entry[arm] = item
        clean.append(entry)
    if total > MAX_CALL_S + 1e-9:
        raise ValueError(f"one call may cover at most {MAX_CALL_S:g} simulated seconds; this one asks for {total:g}. Send less, look, then send the rest.")
    return clean


def path_of(command: dict | None, start: tuple):
    """What an arm is told along one segment: a function of progress 0..1, and where it ends."""
    p0, q0, g0 = start
    if not command:
        return (lambda s: (p0, q0, g0)), start
    move = np.asarray(command["pos"]) - p0 if "pos" in command else np.asarray(command.get("delta", (0.0, 0.0, 0.0)))
    g1 = command.get("grip", g0)
    rotate, q1 = command.get("rotate"), command.get("quat")
    if q1 is not None:
        q1 = np.asarray(q1) / np.linalg.norm(q1)

    def at(s: float):
        pos, quat = p0 + s * move, q0
        if rotate:
            spin = quat_axis(rotate["axis"], s * rotate["deg"])
            quat = quat_mul(spin, q0)
            if rotate.get("about") is not None:
                pivot = np.asarray(rotate["about"])
                pos = pivot + turn(spin, pos - pivot)
        elif q1 is not None:
            quat = slerp(q0, q1, s)
        return pos, quat / np.linalg.norm(quat), g0 + s * (g1 - g0)

    return at, at(1.0)


# -- cameras -------------------------------------------------------------------------------------------

NOMINAL_DISH = (0.34, 0.0)  # the cameras are fixed to the bench: they do not follow where the dish really stands
CAMERAS = ("front", "top", "wrist_pour", "wrist_lid")


def view_of(cell, camera: str):
    import mujoco

    if camera.startswith("wrist_"):
        return cell.model.camera(f"{camera[6:]}/wrist").id
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FREE
    dx, dy = NOMINAL_DISH
    if camera == "front":
        view.lookat[:], view.distance, view.azimuth, view.elevation = (dx + 0.06, dy, 0.06), 0.9, 15.0, -40.0
    elif camera == "top":
        view.lookat[:], view.distance, view.azimuth, view.elevation = (dx + 0.04, dy, 0.0), 0.75, 0.0, -89.0
    else:
        raise ValueError(f"no camera {camera!r}; there are {', '.join(CAMERAS)}")
    return view


def _renderer(cell, size: tuple, depth: bool = False):
    import mujoco

    key = (*size, "depth") if depth else tuple(size)
    renderer = cell._renderers.get(key)
    if renderer is None:
        renderer = cell._renderers[key] = mujoco.Renderer(cell.model, height=size[0], width=size[1])
        if depth:
            renderer.enable_depth_rendering()
    return renderer


def picture(cell, camera: str, size: tuple) -> np.ndarray:
    renderer = _renderer(cell, size)
    renderer.update_scene(cell.data, view_of(cell, camera))
    return renderer.render().copy()


def points(cell, camera: str, pixels: list) -> list:
    """What a calibrated depth camera measures at pixels (u, v) of a VIEW x VIEW picture: points in the bench frame."""
    renderer = _renderer(cell, (VIEW, VIEW), depth=True)
    view = view_of(cell, camera)
    renderer.update_scene(cell.data, view)
    depth = renderer.render()
    eyes = renderer.scene.camera
    pos = (np.array(eyes[0].pos) + np.array(eyes[1].pos)) / 2.0
    forward = np.array(eyes[0].forward) + np.array(eyes[1].forward)
    up = np.array(eyes[0].up) + np.array(eyes[1].up)
    forward, up = forward / np.linalg.norm(forward), up / np.linalg.norm(up)
    right = np.cross(forward, up)
    fovy = float(cell.model.cam_fovy[view]) if isinstance(view, (int, np.integer)) else float(cell.model.vis.global_.fovy)
    focal = 0.5 * VIEW / math.tan(math.radians(fovy) / 2.0)
    out = []
    for u, v in pixels:
        z = float(depth[int(v), int(u)])
        point = pos + forward * z + right * ((u + 0.5 - VIEW / 2.0) / focal * z) - up * ((v + 0.5 - VIEW / 2.0) / focal * z)
        out.append({"u": int(u), "v": int(v), "xyz": np.round(point, 4).tolist(), "depth_m": round(z, 4)})
    return out


# -- the episode ---------------------------------------------------------------------------------------


def randomise(seed: int) -> dict:
    """Where this experiment's dish, flask and hands start, away from the usual places."""
    rng = np.random.default_rng(100_003 * seed + 17)
    return {
        "dish_xy": [round(0.34 + rng.uniform(0.0, 0.008), 4), round(0.0 + rng.uniform(-0.015, 0.015), 4)],  # never towards the lamp, and inside the 10 cm rule
        "flask_xy": [round(0.50 + rng.uniform(-0.02, 0.02), 4), round(0.0 + rng.uniform(-0.02, 0.02), 4)],
        "hand_offset": {"pour": [round(rng.uniform(-0.02, 0.02), 4), round(rng.uniform(-0.03, 0.01), 4), round(rng.uniform(-0.015, 0.015), 4)], "lid": [round(rng.uniform(-0.025, 0.025), 4), round(rng.uniform(-0.025, 0.025), 4), round(rng.uniform(0.0, 0.03), 4)]},
    }


def replay(state: dict, pictures: bool = True, finish: bool = False, film: list | None = None, probe: tuple | None = None) -> dict:
    """Run the episode's commands from the start. Returns what the arms report, pictures, and the verdict if finished."""
    from wetlab_bench.policy import STAND_S, TIME_LIMIT_S, _clean
    from wetlab_bench.scripted import VARIANTS, Scripted
    from wetlab_bench.workcell import CONTROL_DT, CellLayout, Workcell

    layout = state["layout"]
    cell = Workcell(seed=state["seed"], layout=CellLayout(dish_xy=tuple(layout["dish_xy"]), flask_xy=tuple(layout["flask_xy"])), backdrop=state.get("backdrop"))
    cell.images = ()
    poses, grips, paths = Scripted(cell, VARIANTS["pass"]).start_poses()
    poses = {arm: (np.asarray(pos, dtype=float) + np.asarray(layout["hand_offset"][arm]), quat) for arm, (pos, quat) in poses.items()}
    cell.place_arms(poses, grips, paths)
    obs = cell.observe()
    told = {arm: (obs["arms"][arm]["tool_pos"].copy(), obs["arms"][arm]["tool_quat"].copy(), float(cell.grip_cmd[arm])) for arm in ARMS}
    ended, strip, steps_done = None, [], 0
    calls = state["calls"]
    for index, call in enumerate(calls):
        newest = index == len(calls) - 1
        counts = [max(1, round(segment["duration"] / CONTROL_DT)) for segment in call]
        marks = {round(sum(counts) * fraction) for fraction in (0.2, 0.4, 0.6, 0.8)} if newest and pictures else set()
        k = 0
        for segment, count in zip(call, counts):
            plans = {arm: path_of(segment.get(arm), told[arm]) for arm in ARMS}
            for i in range(count):
                s = ease((i + 1) / count)
                action = {}
                for arm in ARMS:
                    pos, quat, grip = plans[arm][0](s)
                    action[arm] = {"pos": pos, "quat": quat, "grip": float(np.clip(grip, 0.0, 0.04))}
                obs = cell.step(_clean(action, cell.arms))
                k += 1
                steps_done += 1
                if film is not None and steps_done % 2 == 0:
                    film.append(picture(cell, "front", (480, 640)))
                if k in marks:
                    strip.append((cell.time, picture(cell, "front", (STRIP, STRIP))))
                if cell.unstable():
                    ended = "physics_unstable"
                elif cell.time >= TIME_LIMIT_S:
                    ended = "time_limit"
                if ended:
                    break
            told = {arm: plans[arm][1] for arm in ARMS}
            if ended:
                break
        if ended:
            break
    out = {"t": round(float(cell.time), 2), "ended": ended, "arms": {}}
    for arm in ARMS:
        quat = obs["arms"][arm]["tool_quat"]
        out["arms"][arm] = {
            "tool_pos": np.round(obs["arms"][arm]["tool_pos"], 4).tolist(),
            "told_pos": np.round(told[arm][0], 4).tolist(),
            "tool_z": np.round(turn(quat, (0, 0, 1)), 3).tolist(),
            "tool_y": np.round(turn(quat, (0, 1, 0)), 3).tolist(),
            "tool_quat": np.round(quat, 4).tolist(),
            "opening": round(float(obs["arms"][arm]["opening"]), 4),
            "told_grip": round(float(told[arm][2]), 4),
        }
    if pictures:
        out["views"] = {name: picture(cell, name, (VIEW, VIEW)) for name in CAMERAS}
        out["strip"] = strip
    if probe is not None:
        out["points"] = points(cell, probe[0], probe[1])
    if finish or ended:
        if ended != "physics_unstable":
            cell.finish(STAND_S)
            if film is not None:
                film.extend([picture(cell, "front", (480, 640))] * 25)
        report = cell.rules.report()
        report.update({"seed": state["seed"], "ended": ended or "policy_finished", "error": ""})
        report["rules_kept"] = sum(rule["ok"] for rule in report["rules"])
        out["report"] = report
    cell.close()
    return out


def sheet(result: dict, path: Path, ticks: bool = False) -> None:
    """One JPEG: four views at the end of the motion, and under them the front view during the motion."""
    from PIL import Image, ImageDraw

    names = [("front", "FRONT camera"), ("top", "TOP camera (up = +X, left = +Y)"), ("wrist_pour", "wrist camera of POUR hand"), ("wrist_lid", "wrist camera of LID hand")]
    rows = 2 * VIEW + (STRIP + 0 if result["strip"] else 0)
    canvas = Image.new("RGB", (2 * VIEW, rows), (20, 20, 22))
    draw = ImageDraw.Draw(canvas)
    for index, (name, label) in enumerate(names):
        x, y = (index % 2) * VIEW, (index // 2) * VIEW
        canvas.paste(Image.fromarray(result["views"][name]), (x, y))
        draw.rectangle([x, y, x + 8 + 6.2 * len(label), y + 15], fill=(0, 0, 0))
        draw.text((x + 4, y + 2), label, fill=(255, 255, 255))
        if ticks:  # pixel coordinates inside this view, for the depth readout
            for mark in range(50, VIEW, 50):
                long = mark % 100 == 0
                draw.line([x + mark, y + VIEW - (9 if long else 5), x + mark, y + VIEW - 1], fill=(255, 255, 0))
                draw.line([x, y + mark, x + (9 if long else 5), y + mark], fill=(255, 255, 0))
                if long:
                    draw.text((x + mark - 9, y + VIEW - 21), str(mark), fill=(255, 255, 0))
                    draw.text((x + 12, y + mark - 6), str(mark), fill=(255, 255, 0))
    for index, (when, picture) in enumerate(result["strip"][:4]):
        x, y = index * STRIP, 2 * VIEW
        canvas.paste(Image.fromarray(picture), (x, y))
        label = f"front, during the motion, t={when:.2f}s"
        draw.rectangle([x, y, x + STRIP, y + 13], fill=(0, 0, 0))
        draw.text((x + 3, y + 1), label, fill=(255, 220, 120))
    draw.rectangle([2 * VIEW - 118, 0, 2 * VIEW, 15], fill=(0, 0, 0))
    draw.text((2 * VIEW - 114, 2), f"now: t={result['t']:.2f}s", fill=(120, 255, 160))
    canvas.save(path, quality=88)


PROMPT_LOOP = """
## How you work: camera in, motion out

You write no program. You are in the loop yourself: you look at camera pictures, command a short motion, the bench carries it out, and you look again. Simulated time stands still while you think, so take the time you need between motions; but the rules count simulated seconds (the dish may be open for 5 s in all).

Nobody tells you where the dish, the lid or the flask are, how much agar is where, or whether a rule is broken. You have the pictures, and what the arms report about themselves.

Your only tools:
1. Your Bash tool, only to call the bench's command `{v}`:
   - `{v} look` gives pictures of the bench as it is now; no time passes.
   - `{v} move 'JSON'` carries out a motion (at most {max_call:g} simulated seconds per call), then gives pictures.
   - `{v} done` says you have finished: the plate stands for 8 s and is judged. Call it once, at the very end.
2. Your Read tool, only to open the one picture file that each call names.
Use no other tool, read or list nothing else on this machine (the file `{v}` and its folder included, apart from the pictures it names), run nothing else, start no agents. Every call is logged.

Each call prints the simulated time, then for each arm what it reports about itself: `tool_pos` (where the tool point is), `told_pos` (where you last told it to be), `tool_z` (the direction the hand points), `tool_y` (the direction the fingers close along), `opening` (finger distance from the centre line) and `told_grip`; and the path of one JPEG. The JPEG shows four camera views at the end of the motion, and under them up to four smaller front views taken during the motion, oldest first.

The cameras:
- FRONT: stands on your side of the bench (low x), about 40 degrees above the bench top, looking towards +X. +Y is on the left of the picture.
- TOP: looks straight down from 0.75 m above a point 4 cm beyond the dish's nominal place. Up in the picture is +X, left is +Y. Things that stand higher above the bench look bigger and are pushed outwards from the centre of the picture.
- One wrist camera on each hand, looking along the fingers.
The bench top carries thin lines every 10 cm in x and in y; at the origin a red bar points along +X and a green bar along +Y.

A motion is one segment or a list of segments carried out one after the other:

    {v} move '{{"duration": 1.0, "lid": {{"delta": [0, 0, -0.05]}}, "pour": {{"grip": 0.012}}}}'

For each arm, any of:
- `"pos": [x, y, z]`: where the tool point should end, bench frame, metres; or `"delta": [dx, dy, dz]`: relative to where the arm was last told to be;
- `"rotate": {{"axis": [ax, ay, az], "deg": 30}}`: turn the hand by that angle about that bench-frame axis (right-hand rule), on top of the orientation it was last told. With `"about": [x, y, z]` the tool point also swings around that point, which is how you tip a flask about its lip. Or `"quat": [w, x, y, z]` for an absolute orientation;
- `"grip": 0 to 0.04`.
An arm you leave out holds still. Each segment lasts `duration` seconds ({min_seg:g} to {max_call:g}) and is eased in and out, both arms moving together. The arms are real: joint speed limits, joint limits, and the tool trails its command a little; compare `tool_pos` with `told_pos`.

The episode ends when you call `done`, or by itself after 60 simulated seconds, or after {max_real:g} minutes of real time (your thinking included): then it is judged as it stands. Every call prints the real time used. You have one attempt: nothing can be undone or tried again. Finish with a short report: what you did, what you saw that made you do it, and your honest probability (0 to 1) that the plate is accepted.
"""


PROMPT_DEPTH = """
## Depth cameras

In this experiment every camera is a calibrated depth camera as well. `{v} point CAMERA U V [U V ...]` returns, for each pixel, the point in the bench frame (metres) that the camera measures there, on the bench as it is now; no time passes. CAMERA is `front`, `top`, `wrist_pour` or `wrist_lid`. U and V are pixels inside that camera's own 400 x 400 view of the last picture: U counted from the view's left edge, V from its top edge. The views carry yellow tick marks every 50 pixels, numbered every 100. {glass} Up to 20 pixels per call. Check a reading against a second pixel or a second camera before you trust it.
"""


def prompt(wrapper: Path | str, sensors: str = "rgb") -> str:
    """Everything the model is told: the task (``wetlab_bench.task``), then how the camera loop works."""
    from wetlab_bench.task import task_text

    text = task_text(robot="panda", track="camera") + "\n" + PROMPT_LOOP.format(v=wrapper, max_call=MAX_CALL_S, min_seg=MIN_SEGMENT_S, max_real=MAX_REAL_MINUTES)
    if sensors == "rgbd":
        text = text.replace("\nA motion is one segment", PROMPT_DEPTH.format(v=wrapper, glass=GLASS_NOTE) + "\nA motion is one segment", 1)
    return text


def write_prompt(folder: Path, wrapper: Path, sensors: str = "rgb") -> None:
    (folder / "PROMPT.md").write_text(prompt(wrapper, sensors))


def experiment_record(name: str, state: dict, report: dict, out_of_time: bool) -> dict:
    """What is kept of a finished experiment: the benchmark's result record, and what only this loop knows."""
    from wetlab_bench.score import result_record

    record = result_record(name, [report])
    record.update(
        {
            "track": "camera_loop",
            "seed": state["seed"],
            "sensors": state.get("sensors", "rgb"),
            "backdrop": state.get("backdrop"),
            "layout": state["layout"],
            "calls": len(state["calls"]),
            "looks": len(state["log"]),
            "wall_minutes": round((time.time() - state["created"]) / 60.0, 1),
            "stopped_by_real_time_limit": out_of_time,
        }
    )
    return record


def say(result: dict, picture: Path | None) -> None:
    print(f"simulated time: {result['t']:.2f} s of 60")
    for arm in ARMS:
        print(f"{arm}: " + json.dumps(result["arms"][arm]))
    if picture is not None:
        print(f"picture: {picture}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.vision_loop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True)
    verbs = parser.add_subparsers(dest="verb", required=True)
    sub = verbs.add_parser("new")
    sub.add_argument("--seed", type=int, required=True)
    sub.add_argument("--sensors", choices=("rgb", "rgbd"), default="rgb", help="rgbd adds a depth readout at chosen pixels of any camera")
    sub.add_argument("--backdrop", choices=("plain", "lab"), help="what the cameras see around the bench; default: WETLAB_BACKDROP, else the package's default. It is kept with the experiment and written into its result")
    verbs.add_parser("look")
    sub = verbs.add_parser("point")
    sub.add_argument("camera")
    sub.add_argument("pixels", nargs="+")
    sub = verbs.add_parser("move")
    sub.add_argument("motion")
    verbs.add_parser("done")
    sub = verbs.add_parser("film")
    sub.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    folder = Path(args.dir).resolve()
    state_file, private = folder / "episode.json", folder.parent / "_results"

    if args.verb == "new":
        folder.mkdir(parents=True, exist_ok=True)
        from wetlab_bench.workcell import DEFAULT_BACKDROP

        backdrop = args.backdrop or os.environ.get("WETLAB_BACKDROP") or DEFAULT_BACKDROP
        state = {"seed": args.seed, "sensors": args.sensors, "backdrop": backdrop, "layout": randomise(args.seed), "calls": [], "finished": False, "created": time.time(), "log": []}
        wrapper = folder / "v"
        wrapper.write_text(f'#!/bin/sh\nexport PYTHONPATH="{ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" PYTHONDONTWRITEBYTECODE=1\nexec "{sys.executable}" -m model_runner.vision_loop --dir "{folder}" "$@"\n')
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
        state_file.write_text(json.dumps(state))
        write_prompt(folder, wrapper, args.sensors)
        print(f"experiment ready in {folder}")
        return 0

    state = json.loads(state_file.read_text())
    if args.verb == "film":
        import imageio.v2 as imageio

        frames: list = []
        replay(state, pictures=False, finish=True, film=frames)
        imageio.mimsave(args.out, frames, fps=25, quality=7)
        print(f"wrote {args.out} ({len(frames)} frames)")
        return 0
    if state["finished"]:
        print("The episode is over; no more commands are carried out. Give your final report.")
        return 0
    real_minutes = (time.time() - state["created"]) / 60.0
    out_of_time = real_minutes >= state.get("max_real_minutes", MAX_REAL_MINUTES)
    if out_of_time:
        args.verb = "done"
    if args.verb == "point" and not out_of_time:
        try:
            if state.get("sensors") != "rgbd":
                raise ValueError("this experiment has no depth cameras")
            if args.camera not in CAMERAS:
                raise ValueError(f"no camera {args.camera!r}; there are {', '.join(CAMERAS)}")
            values = [int(float(value)) for value in args.pixels]
            if len(values) % 2 or not 2 <= len(values) <= 40 or not all(0 <= value < VIEW for value in values):
                raise ValueError(f"give U V pairs, each from 0 to {VIEW - 1}, at most 20 pairs")
        except ValueError as problem:
            print(f"not carried out: {problem}")
            return 0
        result = replay(state, pictures=False, probe=(args.camera, list(zip(values[0::2], values[1::2]))))
        state["log"].append({"verb": "point", "camera": args.camera, "at": round(time.time() - state["created"], 1), "t": result["t"], "pixels": len(values) // 2})
        state_file.write_text(json.dumps(state))
        for item in result["points"]:
            print(f"{args.camera} pixel ({item['u']}, {item['v']}): x={item['xyz'][0]:.4f} y={item['xyz'][1]:.4f} z={item['xyz'][2]:.4f}  (depth {item['depth_m']:.3f} m)")
        print(f"real time: {real_minutes:.0f} of {state.get('max_real_minutes', MAX_REAL_MINUTES):g} minutes")
        return 0
    if args.verb == "move":
        try:
            call = check(json.loads(args.motion))
        except (ValueError, json.JSONDecodeError) as problem:
            print(f"not carried out: {problem}")
            return 0
        if len(state["calls"]) >= MAX_CALLS:
            print("not carried out: the limit on calls is reached. Call done.")
            return 0
        state["calls"].append(call)
    started = time.monotonic()
    result = replay(state, pictures=args.verb != "done", finish=args.verb == "done")
    state["log"].append({"verb": args.verb, "at": round(time.time() - state["created"], 1), "t": result["t"], "seconds": round(time.monotonic() - started, 1)})
    picture = None
    if "views" in result:
        picture = folder / f"look_{len(state['log']):03d}.jpg"
        sheet(result, picture, ticks=state.get("sensors") == "rgbd")
    if "report" in result:
        state["finished"] = True
        private.mkdir(parents=True, exist_ok=True)
        record = experiment_record(folder.name, state, result["report"], out_of_time)
        (private / f"{folder.name}.json").write_text(json.dumps(record, indent=1, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)))
    state_file.write_text(json.dumps(state))
    say(result, picture)
    print(f"real time: {real_minutes:.0f} of {state.get('max_real_minutes', MAX_REAL_MINUTES):g} minutes (thinking included; at the limit the episode is ended and judged as it stands)")
    if out_of_time:
        print("The real-time limit is reached, so this call was not carried out.")
    if state["finished"]:
        print("The episode is over" + (f" ({result['ended']})" if result["ended"] else "") + ": the plate has been judged. Give your final report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
