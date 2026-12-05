"""The command line a contestant uses: `run` and `submit` always leave a result file that loads."""

import json

import numpy as np
import pytest

from robot_builder import cli
from robot_builder.tasks import Reach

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
