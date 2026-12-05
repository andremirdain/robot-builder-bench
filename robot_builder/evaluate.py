"""Score a submission (design + controller) on a task: one seed for feedback, many for the record.

A submission passes through a ladder of checks, and the rung it reaches is reported along with the
score, so that "the design did not even assemble" is distinguishable from "it ran and missed":

    0 unreadable -> 1 parses -> 2 assembles -> 3 within budget -> 4 stands on the bench
      -> 5 controller loads -> 6 runs to the end -> 7 scores above zero -> 8 solves the task
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_builder.design import Design, Issue, load_design
from robot_builder.episode import Episode, Result
from robot_builder.sandbox import ControllerError, LoadedController, check_source
from robot_builder.tasks import HELD_OUT_SEED_BASE, Task

RUNGS = ("unreadable", "parses", "assembles", "within_budget", "stands", "controller_loads", "runs", "scores", "solves")
DEV_SEEDS = (0, 1, 2, 3, 4)
SIMULATION_LIMIT = 30  # simulations a designer may run per task before submitting
HELD_OUT_COUNT = 20


@dataclass
class Submission:
    design: Design | None
    design_issues: list
    controller_source: str | None
    controller_issues: list = field(default_factory=list)

    @property
    def design_ok(self) -> bool:
        return self.design is not None and not any(i.severity == "error" for i in self.design_issues)


def load_submission(design_path: str | Path, controller_path: str | Path | None) -> Submission:
    try:
        raw = json.loads(Path(design_path).read_text())
    except (OSError, ValueError) as error:
        return Submission(None, [Issue("schema", "", f"cannot read the design: {error}")], None)
    design, issues = load_design(raw)
    source, controller_issues = None, []
    if controller_path is not None:
        try:
            source = Path(controller_path).read_text()
            controller_issues = check_source(source)
        except OSError as error:
            controller_issues = [f"cannot read the controller: {error}"]
    return Submission(design, issues, source, controller_issues)


def static_rung(submission: Submission, task: Task) -> tuple[int, list[str]]:
    """Rung reached before any simulation, and the reasons it stops there."""
    issues = submission.design_issues
    errors = [i for i in issues if i.severity == "error"]
    if submission.design is None or any(i.stage == "schema" for i in errors):
        return 0, [str(i) for i in errors]
    if errors:
        return 1, [str(i) for i in errors]
    if submission.design.cost > task.budget + 1e-9:
        return 2, [f"the design costs ${submission.design.cost:.2f}; the budget for {task.id} is ${task.budget:.0f}"]
    return 3, []


def run_episode(submission: Submission, task: Task, seed: int, recorder=None) -> tuple[Result, int, list[str]]:
    """One episode with the rung it reached. Never raises for a contestant's mistake."""
    rung, reasons = static_rung(submission, task)
    if rung < 3:
        result = Result(task.id, seed)
        result.ended = "invalid_design"
        return result, rung, reasons
    controller = None
    controller_reasons = list(submission.controller_issues)
    if submission.controller_source is not None and not controller_reasons:
        try:
            controller = LoadedController(submission.controller_source)
        except ControllerError as error:
            controller_reasons = [str(error)]
        except Exception as error:  # noqa: BLE001 - module-level code of a controller may raise anything
            controller_reasons = [f"the controller file raised {type(error).__name__}: {error}"]
    episode = Episode(task, submission.design, seed, controller, recorder)
    if controller is None and submission.controller_source is not None:
        # The design may still be fine; report where it stands without running a broken controller.
        issues = episode.start_issues()
        result = Result(task.id, seed)
        result.issues, result.ended = issues, "controller_error"
        return result, (3 if any(i.severity == "error" for i in issues) else 4), controller_reasons
    result = episode.run()
    result.episode = episode
    if result.ended == "invalid_design":
        return result, 3, [str(i) for i in result.issues if i.severity == "error"]
    if controller is None:
        return result, 4, ["no controller was given"]
    if result.ended in ("controller_error", "controller_too_slow", "physics_unstable", "robot_fell_off_bench"):
        detail = next((e["detail"] for e in result.events if e["event"] == result.ended), result.ended)
        return result, 5, [detail]
    if result.score <= 0.0:
        return result, 6, []
    return result, (8 if result.success else 7), []


def bootstrap_interval(values, repeats: int = 2000, level: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float(values.mean()), float(values.mean())) if len(values) else (0.0, 0.0)
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(low), float(high)


def evaluate(submission: Submission, task: Task, seeds) -> dict:
    """Run every seed and summarise."""
    rows = []
    for seed in seeds:
        result, rung, reasons = run_episode(submission, task, seed)
        rows.append({"seed": int(seed), "score": round(float(result.score), 4), "success": bool(result.success), "ended": result.ended, "sim_seconds": round(float(result.sim_seconds), 2), "rung": rung, "reasons": reasons[:3], "components": result.components, "metrics": result.metrics, "events": result.events[:8]})
        if rung < 3:
            # A design that fails before simulation fails every seed the same way.
            rows = [{**rows[0], "seed": int(s)} for s in seeds]
            break
    scores = [row["score"] for row in rows]
    low, high = bootstrap_interval(scores)
    design = submission.design
    return {
        "task": task.id,
        "seeds": [row["seed"] for row in rows],
        "mean_score": round(float(np.mean(scores)), 4),
        "ci95": [round(low, 4), round(high, 4)],
        "success_rate": round(float(np.mean([row["success"] for row in rows])), 4),
        "rung": int(min(row["rung"] for row in rows)),
        "rung_name": RUNGS[int(min(row["rung"] for row in rows))],
        "cost": None if design is None else round(design.cost, 2),
        "budget": task.budget,
        "parts": None if design is None else len(design.parts),
        "episodes": rows,
    }


def held_out_seeds(count: int = HELD_OUT_COUNT) -> list[int]:
    return [HELD_OUT_SEED_BASE + i for i in range(count)]


# -- the simulation allowance ------------------------------------------------------------------------


class Ledger:
    """Counts the simulations run per task in a work folder."""

    def __init__(self, folder: str | Path = "."):
        self.path = Path(folder) / ".rbb" / "ledger.json"

    def read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def used(self, task_id: str) -> int:
        return int(self.read().get(task_id, {}).get("simulations", 0))

    def charge(self, task_id: str, note: dict) -> int:
        data = self.read()
        entry = data.setdefault(task_id, {"simulations": 0, "log": []})
        entry["simulations"] += 1
        entry["log"].append(note)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1))
        return entry["simulations"]
