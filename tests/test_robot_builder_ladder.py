"""Every task of the ladder starts and keeps running with a robot that does nothing.

A scene is put together from optional labware (dishes, a flask, the small vessel, the lamp), and the liquid
model is first stepped only once the controller loop runs. A scene the harness cannot step therefore does
not fail when it is built: it shows up as an episode that "ends" 20 ms in, blamed on the controller. These
tests run each rung with a controller that cannot be at fault.
"""

import math

import mujoco
import pytest

from robot_builder.design import load_design
from robot_builder.episode import Episode
from robot_builder.evaluate import RUNGS, Submission, run_episode
from robot_builder.sandbox import check_source
from robot_builder.tasks import TASKS, get_task
from wetlab_arena.spec import ML

IDLE = "def step(obs):\n    return {}\n"
PLATE = {"name": "a plate and nothing else", "parts": [{"id": "base", "type": "base_plate", "mount": {"xy": [0.10, 0.50], "yaw": 0}}]}  # clear of every task's labware


def idle_robot() -> Submission:
    design, issues = load_design(PLATE)
    assert design is not None and not issues, issues
    return Submission(design, issues, IDLE, check_source(IDLE))


def run_idle(task_id: str, seconds: float, monkeypatch, seed: int = 0):
    """One episode of a task cut to ``seconds``, through the same entry point as ``rbb run``."""
    task = get_task(task_id)
    monkeypatch.setattr(task, "time_limit_s", seconds)
    return run_episode(idle_robot(), task, seed)


@pytest.mark.parametrize("task_id", list(TASKS))
def test_every_task_starts_and_runs_with_a_robot_that_does_nothing(task_id, monkeypatch):
    result, rung, reasons = run_idle(task_id, 0.2, monkeypatch)
    assert not result.issues, [str(issue) for issue in result.issues]
    assert result.events == [], result.events  # an error of the harness inside the loop is reported as an event
    assert result.ended == "time_limit"
    assert result.sim_seconds == pytest.approx(0.2)
    assert RUNGS[rung] in ("runs", "scores"), reasons
    assert 0.0 <= result.score < 0.01 and not result.success


def test_carrying_the_flask_runs_and_scores_with_a_robot_that_does_nothing(monkeypatch):
    """t4_carry is the one task with liquid and no dish on the bench."""
    result, rung, reasons = run_idle("t4_carry", 2.0, monkeypatch)
    assert result.events == [], result.events
    assert result.ended == "time_limit" and result.sim_seconds >= 1.0
    assert RUNGS[rung] in ("runs", "scores"), reasons
    assert 0.0 <= result.score <= 1.0 and result.score < 0.01
    assert result.components["placed_upright_and_released"] is False and result.components["broken"] is False
    assert result.metrics["spilled_ml"] == 0.0 and result.metrics["flask_tilt_deg"] < 1.0
    liquid = result.trace[-1]["liquid"]
    assert liquid["dish_ml"] == [] and liquid["spilled_ml"] == 0.0  # no dish in this scene, and none invented in the trace
    assert liquid["flask_ml"] == pytest.approx(150.0, rel=0.031)  # the fill varies by 3 % with the seed


def test_agar_tipped_out_where_there_is_no_dish_is_all_spilled():
    """The plate the protocol declares but this scene does not have must not catch anything."""
    task = get_task("t4_carry")
    episode = Episode(task, idle_robot().design, 0)
    task.begin(episode)
    start_ml = float(episode.liquid.flask_volume[0]) / ML
    at = int(episode.model.joint("flask").qposadr[0])
    episode.data.qpos[at + 2] = 0.10
    episode.data.qpos[at + 3 : at + 7] = (math.cos(math.radians(55.0)), 0.0, math.sin(math.radians(55.0)), 0.0)  # mouth 20 degrees below level
    mujoco.mj_forward(episode.model, episode.data)
    for _ in range(100):  # two seconds of the liquid model with the flask held there
        episode._step_liquid()
    left_ml, spilled_ml = float(episode.liquid.flask_volume[0]) / ML, float(episode.liquid.total_spill[0]) / ML
    assert spilled_ml > 100.0
    assert left_ml + spilled_ml == pytest.approx(start_ml, abs=0.05)
    assert float(episode.liquid.dish_volume.sum()) == 0.0
    score = task.finish(episode)
    assert score["score"] == 0.0 and score["metrics"]["spilled_ml"] == pytest.approx(spilled_ml, abs=0.01)
