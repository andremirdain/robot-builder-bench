"""The command line a contestant uses: `run` and `submit` always leave a result file that loads."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from robot_builder import cli, docs
from robot_builder.design import load_design
from robot_builder.evaluate import SIMULATION_LIMIT, Submission, run_episode
from robot_builder.tasks import Reach, get_task

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "python -m robot_builder"

BASE = {"id": "base", "type": "base_plate", "mount": {"xy": [0.1, -0.3], "yaw": 0}}
WITH_CAMERA = {"name": "camera on a plate", "parts": [BASE, {"id": "cam", "type": "camera", "tilt": 0.0, "attach": {"to": "base.top"}}]}
WITH_DEPTH_CAMERA = {"name": "depth camera on a plate", "parts": [BASE, {"id": "eye", "type": "depth_camera", "tilt": 0.0, "attach": {"to": "base.top"}}]}
# Reads its camera at every step and stops after a fifth of a second: nothing on the bench is touched.
WATCHER = 'def step(obs):\n    frame = obs["sensors"]["{sensor}"]\n    return {{"done": frame["t"] >= 0.0 and obs["t"] > 0.2}}\n'


@pytest.fixture(autouse=True)
def no_drawn_models(monkeypatch):
    monkeypatch.setenv("RBB_CAD", "0")  # looks never change physics (test_robot_builder_cad); without them a model compiles faster


def _files(tmp_path, design: dict, sensor: str):
    design_path, controller_path = tmp_path / "design.json", tmp_path / "controller.py"
    design_path.write_text(json.dumps(design))
    controller_path.write_text(WATCHER.format(sensor=sensor))
    return str(design_path), str(controller_path)


def _plain_json(value, where="result"):
    """Every value is what json itself reads back: no numpy scalar or array has been turned into text."""
    if isinstance(value, dict):
        for key, item in value.items():
            _plain_json(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _plain_json(item, f"{where}[{index}]")
    else:
        assert value is None or type(value) in (bool, int, float, str), (where, type(value))


@pytest.mark.parametrize("design, sensor", [(WITH_CAMERA, "cam"), (WITH_DEPTH_CAMERA, "eye")], ids=["camera", "depth_camera"])
def test_run_with_a_camera_writes_a_result_that_loads(design, sensor, tmp_path, capsys):
    """t2_push scores "lid on and upright" from numpy positions, so the value reaches the result as a
    numpy bool. `run` used to stop with "Object of type bool is not JSON serializable" while printing
    it, before result.json was written and before the run was counted."""
    design_path, controller_path = _files(tmp_path, design, sensor)
    assert cli.main(["run", design_path, controller_path, "--task", "t2_push", "--seed", "0", "--no-pictures", "--workdir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    result_path = tmp_path / "runs" / "t2_push_seed0" / "result.json"
    assert f"result: {result_path}" in out
    record = json.loads(result_path.read_text())
    _plain_json(record)
    assert record["ended"] == "controller_done" and record["events"] == [] and record["trace"]
    assert record["components"]["lid_on_and_upright"] is True and record["components"]["in_zone"] is False
    assert 'components: {"in_zone": false, "progress": ' in out and '"lid_on_and_upright": true' in out
    assert "simulations used on t2_push: 1 of 30" in out  # the run was counted, so the episode was not lost after it ran
    assert json.loads((tmp_path / ".rbb" / "ledger.json").read_text())["t2_push"]["simulations"] == 1


def test_submit_with_a_camera_writes_a_summary_that_loads(tmp_path, capsys):
    design_path, controller_path = _files(tmp_path, WITH_CAMERA, "cam")
    assert cli.main(["submit", design_path, controller_path, "--task", "t2_push", "--seeds", "2", "--workdir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    summary_path = tmp_path / "submission_t2_push.json"
    assert f"written to {summary_path}" in out
    summary = json.loads(summary_path.read_text())
    _plain_json(summary)
    assert len(summary["episodes"]) == 2
    assert [row["components"]["lid_on_and_upright"] for row in summary["episodes"]] == [True, True]


def test_numpy_values_from_a_task_are_written_as_plain_numbers(tmp_path, capsys, monkeypatch):
    """Whatever a task's scoring hands back (numpy bool, float32, integer, array), `run` prints it and
    both result files hold plain JSON values."""

    def finish(self, ep):
        return {
            "score": np.float32(0.5),
            "success": np.bool_(False),
            "components": {"flag": np.bool_(True), "count": np.int64(3), "ratio": np.float32(0.25)},
            "metrics": {"vector": np.array([1.0, 2.5]), "matrix": np.eye(2, dtype=np.int32), "nested": {"flag": np.False_}},
        }

    monkeypatch.setattr(Reach, "finish", finish)
    design_path, controller_path = _files(tmp_path, WITH_CAMERA, "cam")
    out_dir = tmp_path / "out"
    assert cli.main(["run", design_path, controller_path, "--task", "t1_reach", "--no-pictures", "--no-ledger", "--out", str(out_dir), "--workdir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'components: {"flag": true, "count": 3, "ratio": 0.25}' in out
    assert 'metrics: {"vector": [1.0, 2.5], "matrix": [[1, 0], [0, 1]], "nested": {"flag": false}}' in out
    record = json.loads((out_dir / "result.json").read_text())
    _plain_json(record)
    assert record["components"] == {"flag": True, "count": 3, "ratio": 0.25}
    assert record["metrics"] == {"vector": [1.0, 2.5], "matrix": [[1, 0], [0, 1]], "nested": {"flag": False}}
    assert cli.main(["submit", design_path, controller_path, "--task", "t1_reach", "--seeds", "1", "--workdir", str(tmp_path)]) == 0
    capsys.readouterr()
    summary = json.loads((tmp_path / "submission_t1_reach.json").read_text())
    _plain_json(summary)
    assert summary["episodes"][0]["components"] == record["components"] and summary["episodes"][0]["metrics"] == record["metrics"]


# -- the tool names itself by the command that exists ---------------------------------------------------


def test_no_message_and_no_doc_names_a_command_that_is_not_installed():
    """Nothing installs an `rbb` script, so a message that says `rbb kit` sends its reader to a command
    that is not there. (`.rbb/` is the ledger's folder and `RBB_CAD` an environment variable: not commands.)"""
    assert cli.COMMAND == COMMAND
    files = [*(ROOT / "robot_builder").rglob("*.py"), *(ROOT / "docs").iterdir(), ROOT / "README.md", *(ROOT / "reference").rglob("*.md")]
    assert len(files) > 20
    named = [f"{path.relative_to(ROOT)}:{number}: {line.strip()[:120]}" for path in files for number, line in enumerate(path.read_text().splitlines(), 1) if re.search(r"(?<![.\w])rbb(?!\w)", line)]
    assert not named, named


def test_usage_and_hints_name_python_m_robot_builder(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main([])
    assert capsys.readouterr().err.startswith(f"usage: {COMMAND} ")

    design_path, controller_path = _files(tmp_path, docs.ARM_EXAMPLE, "cam")  # an arm of joint modules: over the $400 of t1_reach
    assert cli.main(["check", design_path, "--task", "t1_reach"]) == 1
    assert f": use smaller or fewer of them (the price list: {COMMAND} kit)" in capsys.readouterr().out

    ledger = tmp_path / ".rbb" / "ledger.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"t1_reach": {"simulations": SIMULATION_LIMIT, "log": []}}))
    assert cli.main(["run", design_path, controller_path, "--task", "t1_reach", "--workdir", str(tmp_path)]) == 3
    assert capsys.readouterr().out.strip().endswith(f"Submit with: {COMMAND} submit {design_path} {controller_path} --task t1_reach")


def test_design_and_controller_hints_name_python_m_robot_builder():
    issues = [str(i) for i in load_design({"name": "mistakes", "parts": [BASE, {"id": "a", "attach": {"to": "base.top"}}, {"id": "b", "type": "beam", "lenght": 0.2, "attach": {"to": "base.top"}}]})[1]]
    assert any(text.endswith(f"(the list: {COMMAND} kit)") for text in issues), issues
    assert any(text.endswith(f"(parameters and their ranges: {COMMAND} kit beam)") for text in issues), issues
    design, problems = load_design(WITH_CAMERA)
    assert design is not None and not problems
    source = 'def step(obs):\n    return {"done": obs["sensors"]["eye"]["t"] > 1.0}\n'
    result, rung, reasons = run_episode(Submission(design, [], source), get_task("t1_reach"), 0)
    assert rung == 5 and f"add one ({COMMAND} kit lists them with what each reads)" in reasons[0], reasons


# -- what submit prints and records ----------------------------------------------------------------------

# Stops a little later the higher the first target hangs, so every seed runs for its own length of time.
TIMED = 'def setup(info):\n    global stop\n    stop = 0.1 + 10.0 * (info["task"]["targets"][0][2] - 0.15)\n\n\ndef step(obs):\n    return {"done": obs["t"] >= stop}\n'


def test_submit_prints_how_many_episodes_solved_beside_the_lowest_rung_and_records_simulated_seconds(tmp_path, capsys, monkeypatch):
    """One episode that fails used to be all the rung line showed ("reached 6 of 8") even when the
    others solved; and the summary had no simulated time per episode, which a time score needs."""

    def finish(self, ep):
        solved = ep.seed != 10001  # the second held-out seed misses, the others solve
        return {"score": 1.0 if solved else 0.0, "success": solved, "components": {}, "metrics": {}}

    monkeypatch.setattr(Reach, "finish", finish)
    design_path, controller_path = tmp_path / "design.json", tmp_path / "controller.py"
    design_path.write_text(json.dumps(WITH_CAMERA))
    controller_path.write_text(TIMED)
    assert cli.main(["submit", str(design_path), str(controller_path), "--task", "t1_reach", "--seeds", "3", "--workdir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "t1_reach: mean score 0.667 (95% interval 0.000 to 1.000) over 3 held-out seeds"
    assert lines[1] == "success rate 0.67: 2 of 3 episodes solved; lowest rung over the episodes 6 of 8 (runs); cost $180.0 of $400"
    assert lines[2] == "episodes ended: controller_done x3"
    summary = json.loads((tmp_path / "submission_t1_reach.json").read_text())
    assert (summary["rung"], summary["rung_name"], summary["success_rate"]) == (6, "runs", 0.6667)
    rows = summary["episodes"]
    assert [(row["seed"], row["rung"], row["success"]) for row in rows] == [(10000, 8, True), (10001, 6, False), (10002, 8, True)]
    times = [row["sim_seconds"] for row in rows]
    assert all(type(t) is float and 0.1 < t < 4.0 for t in times) and len(set(times)) == 3, times
    # the same episode through `run` reports the same simulated time
    out_dir = tmp_path / "one"
    assert cli.main(["run", str(design_path), str(controller_path), "--task", "t1_reach", "--seed", "10001", "--no-ledger", "--no-pictures", "--out", str(out_dir), "--workdir", str(tmp_path)]) == 0
    assert f"({times[1]} s simulated)" in capsys.readouterr().out
    assert json.loads((out_dir / "result.json").read_text())["sim_seconds"] == times[1]


def test_submit_of_a_design_that_is_never_simulated_records_no_simulated_time(tmp_path, capsys):
    design_path, controller_path = _files(tmp_path, docs.ARM_EXAMPLE, "cam")  # over the budget of t1_reach
    assert cli.main(["submit", design_path, controller_path, "--task", "t1_reach", "--seeds", "3", "--workdir", str(tmp_path)]) == 0
    assert "success rate 0.00: 0 of 3 episodes solved; lowest rung over the episodes 2 of 8 (assembles); cost $" in capsys.readouterr().out
    rows = json.loads((tmp_path / "submission_t1_reach.json").read_text())["episodes"]
    assert [(row["seed"], row["sim_seconds"], row["ended"]) for row in rows] == [(10000, 0.0, "invalid_design"), (10001, 0.0, "invalid_design"), (10002, 0.0, "invalid_design")]
