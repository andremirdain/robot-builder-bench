"""Run any policy on the workcell and judge the plate it makes.

A policy is anything with ``act(observation) -> action`` (and optionally ``reset(info)``): a class
instance, or a Python file with those two functions. It is called 50 times a second of simulated
time. Returning ``None`` (or ``{"done": True}``) ends the episode; so does the time limit. The
plate then stands for a few seconds and the rule monitor judges it.

    report = run_policy(my_policy, seed=0)
    report["passed"], report["broken"], report["measured"]

The scripted reference, a controller a language model wrote, and a vision-language-action model
behind a small wrapper all go through this one function and are judged by the same rules.
"""

from __future__ import annotations

import importlib.util
import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from wetlab_bench.rules import RULES, RuleSpec
from wetlab_bench.score import STANDING_SECONDS
from wetlab_bench.workcell import CONTROL_DT, CellLayout, Workcell

TIME_LIMIT_S = 60.0
STAND_S = STANDING_SECONDS  # kept with the time score (wetlab_bench/score.py), which counts it in every episode
DEV_SEEDS = (0, 1, 2, 3, 4)
HELD_OUT_SEEDS = tuple(range(1000, 1010))


def describe(cell: Workcell, time_limit_s: float = TIME_LIMIT_S) -> dict:
    """Everything fixed about the task that a policy may know before it starts: plain numbers, lists and strings."""
    spec, layout = cell.spec, cell.layout
    dish, flask = spec.dish, spec.flask
    texts = cell.rules.spec.texts()
    arms = {}
    for name, arm in cell.arms.items():
        base = layout.pour_base if name == "pour" else layout.lid_base
        holds, radius = ("the flask, by its neck", flask.neck_outer_diameter_m / 2) if name == "pour" else ("the dish lid, by its rim", dish.lid_outer_radius_m)
        arms[name] = {
            "robot": f"{arm.body.title}, 7 joints, with the Franka Hand",
            "base_xy": list(base[:2]),
            "base_yaw_deg": base[2],
            "fingertips": arm.tips.name,
            "made_to_hold": holds,
            "grip_force_n_per_finger": arm.tips.grip_force_n,
            "grip_range_m": [0.0, 0.04],
            "grip_at_contact_m": round(arm.tips.contact_q(radius), 4),
            "joint_speed_limit_rad_s": arm.speed.tolist(),
            "joint_limits_rad": [[round(float(low), 4), round(float(high), 4)] for low, high in zip(arm.low, arm.high)],
            "fingertips_reach_beyond_tool_point_m": round(arm.tips.reach_m, 4),
            "fingertips_width_m": round(arm.tips.width_m, 4),
        }
    return {
        "control_dt_s": CONTROL_DT,
        "time_limit_s": time_limit_s,
        "stand_s": STAND_S,
        "arms": arms,
        "nominal": {"dish_xy": list(layout.dish_xy), "flask_xy": list(layout.flask_xy), "flame_xy": list(layout.flame_xy), "jitter_m": layout.jitter_m},
        "labware": {
            "dish": {
                "base_outer_radius_m": dish.base_outer_radius_m,
                "inner_radius_m": dish.inner_radius_m,
                "base_height_m": dish.base_height_m,
                "lid_outer_radius_m": dish.lid_outer_radius_m,
                "lid_height_m": dish.lid_height_m,
                "seated_lid_underside_above_bench_m": round(dish.lid_seat_offset_m, 4),
                "lid_play_on_base_m": round(dish.lid_inner_radius_m - dish.base_outer_radius_m, 5),
            },
            "flask": {
                "height_m": flask.height_m,
                "base_radius_m": flask.base_outer_diameter_m / 2,
                "neck_outer_radius_m": flask.neck_outer_diameter_m / 2,
                "neck_inner_radius_m": flask.neck_inner_radius_m,
                "neck_starts_at_z_m": flask.shoulder_z_m,
                "agar_ml_at_start": round(cell.flask_ml, 1),
                "agar_c_at_start": round(float(cell.liquid.flask_temp[0]), 1),
            },
        },
        "rules": [{"id": rule, "judged": when, "text": texts[rule]} for rule, when, _ in RULES],
        "numbers": asdict(cell.rules.spec),
    }


class FilePolicy:
    """A policy written as a Python file with ``act(obs)`` and, optionally, ``reset(info)``.

    The file is ordinary Python and runs with this process's rights. Run code you did not write (a
    model's submission, say) inside a container or another sandbox you trust.
    """

    ALLOWED_IMPORTS = ("math", "numpy", "dataclasses", "typing", "collections", "itertools", "functools", "enum", "__future__")

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._check_imports(self.path.read_text())
        spec = importlib.util.spec_from_file_location(f"policy_{self.path.stem}", self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        if not callable(getattr(self.module, "act", None)):
            raise ValueError(f"{self.path} has no act(obs) function")

    def _check_imports(self, source: str) -> None:
        """Refuse a file that imports anything but arithmetic. This keeps a submission honest (it cannot
        import the reference); it is not a security sandbox."""
        import ast

        for node in ast.walk(ast.parse(source, str(self.path))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                if name.split(".")[0] not in self.ALLOWED_IMPORTS:
                    raise ValueError(f"{self.path.name} imports {name!r}; a policy may import only {', '.join(self.ALLOWED_IMPORTS[:-1])}")
            if isinstance(node, ast.Name) and node.id in ("open", "exec", "eval", "__import__", "compile"):
                raise ValueError(f"{self.path.name} uses {node.id}(); a policy may not read files or build code")

    def reset(self, info: dict) -> None:
        if callable(getattr(self.module, "reset", None)):
            self.module.reset(info)

    def act(self, obs: dict):
        return self.module.act(obs)


def _clean(action, arms) -> dict | None:
    """Check an action's shape; raise ValueError with a message a policy's author can act on."""
    if action is None:
        return None
    if not isinstance(action, dict):
        raise ValueError(f"act() must return a dict or None, not {type(action).__name__}")
    if action.get("done"):
        return None
    cleaned = {}
    for name, command in action.items():
        if name == "done":
            continue
        if name not in arms:
            raise ValueError(f"no arm called {name!r}; the arms are {sorted(arms)}")
        if not isinstance(command, dict) or not set(command) <= {"pos", "quat", "q", "grip"}:
            raise ValueError(f"the command for arm {name!r} must be a dict with keys from pos, quat, q, grip")
        entry = {}
        for key, size in (("pos", 3), ("quat", 4), ("q", 7)):
            if key in command:
                value = np.asarray(command[key], dtype=float)
                if value.shape != (size,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"{name}.{key} must be {size} finite numbers")
                entry[key] = value
        if ("pos" in entry) != ("quat" in entry):
            raise ValueError(f"{name}: give pos and quat together")
        if "quat" in entry:
            norm = np.linalg.norm(entry["quat"])
            if norm < 1e-6:
                raise ValueError(f"{name}.quat is zero")
            entry["quat"] = entry["quat"] / norm
        if "grip" in command:
            entry["grip"] = float(command["grip"])
        cleaned[name] = entry
    return cleaned


def run_policy(policy, seed: int = 0, cell: Workcell | None = None, recorder=None, time_limit_s: float = TIME_LIMIT_S, images: tuple = (), trace: list | None = None, trace_every_s: float = 0.2, robot: str = "panda") -> dict:
    """One episode. Never raises for a policy's mistake: the report says how the episode ended.

    ``images`` adds camera pictures to every observation, as ``(name, (height, width))`` pairs.
    ``trace``, if a list, is filled with a compact observation every ``trace_every_s``.
    """
    cell = cell or Workcell(seed=seed, robot=robot)
    cell.images = tuple(images)
    if hasattr(policy, "bind"):  # the scripted reference reads the simulator directly
        policy.bind(cell)
    obs = cell.start()
    ended, error = "policy_finished", ""
    started = time.time()
    try:
        if hasattr(policy, "reset"):
            policy.reset(describe(cell, time_limit_s))
    except Exception as problem:  # noqa: BLE001 - a policy may raise anything
        ended, error = "policy_error", f"reset() raised {type(problem).__name__}: {problem}"
    every = max(1, round(trace_every_s / CONTROL_DT))
    steps = 0
    while ended == "policy_finished":
        try:
            action = _clean(policy.act(obs), cell.arms)
        except Exception as problem:  # noqa: BLE001
            ended, error = "policy_error", f"act() raised {type(problem).__name__}: {problem}"
            break
        if action is None:
            break
        obs = cell.step(action)
        steps += 1
        if recorder is not None:
            recorder.capture(cell, policy)
        if trace is not None and steps % every == 0:
            trace.append(compact(obs, cell))
        if cell.unstable():
            ended = "physics_unstable"
        elif cell.time >= time_limit_s:
            ended = "time_limit"
    if ended != "physics_unstable":
        cell.finish(STAND_S, recorder, _Standing())
    report = cell.rules.report()
    report.update({"seed": seed, "robot": cell.robot.key, "ended": ended, "error": error, "wall_seconds": round(time.time() - started, 1), "mujoco": mujoco.__version__})
    report["rules_kept"] = sum(rule["ok"] for rule in report["rules"])
    cell.close()
    return report


class _Standing:
    phase = {"pour": "plate standing", "lid": "plate standing"}


def compact(obs: dict, cell: Workcell) -> dict:
    """An observation as short plain lists, for a trace file."""
    r = lambda value, digits=4: np.round(np.asarray(value, dtype=float), digits).tolist()  # noqa: E731
    return {
        "t": round(obs["t"], 2),
        "arms": {name: {"tool_pos": r(arm["tool_pos"]), "tool_quat": r(arm["tool_quat"]), "opening": round(float(arm["opening"]), 4)} for name, arm in obs["arms"].items()},
        "objects": {name: ({"pos": r(thing["pos"]), "up": r(thing["up"], 3)} if isinstance(thing, dict) else r(thing)) for name, thing in obs["objects"].items()},
        "liquid": {key: round(float(value), 2) for key, value in obs["liquid"].items()},
        "lid_seated": bool(obs["lid_seated"]),
        "pressing_n": cell.pressing(),
        "dish_open_s": round(cell.rules.open_s, 2),
        "broken_so_far": sorted(cell.rules.violations),
    }


def evaluate(make_policy, seeds=DEV_SEEDS, time_limit_s: float = TIME_LIMIT_S, robot: str = "panda") -> dict:
    """Run a fresh policy from ``make_policy()`` on every seed and summarise."""
    from wetlab_bench.score import RESULT_KEYS, time_score

    reports = [run_policy(make_policy(), seed, time_limit_s=time_limit_s, robot=robot) for seed in seeds]
    score = time_score(reports)
    count = len(RULES)
    broken: dict = {}
    for report in reports:
        for rule in report["broken"]:
            broken[rule] = broken.get(rule, 0) + 1
    return {
        "seeds": list(seeds),
        "plates_accepted": sum(report["passed"] for report in reports),
        **{key: score[key] for key in RESULT_KEYS},
        "success_rate": round(float(np.mean([report["passed"] for report in reports])), 3),
        "mean_rules_kept": round(float(np.mean([report["rules_kept"] for report in reports])), 2),
        "rules": count,
        "times_each_rule_broke": dict(sorted(broken.items(), key=lambda item: -item[1])),
        "episodes": [{key: report[key] for key in ("seed", "passed", "rules_kept", "broken", "ended", "error", "measured")} for report in reports],
    }


def save(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=1))


__all__ = ["CellLayout", "DEV_SEEDS", "FilePolicy", "HELD_OUT_SEEDS", "RuleSpec", "describe", "evaluate", "run_policy", "save"]
