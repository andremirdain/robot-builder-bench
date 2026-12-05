"""The camera loop, offline: no key, no network, no model.

A scripted stand-in plays the model's part (look, one motion, done). These are checks of the loop
itself and never a model result. They need the robot model (``python -m wetlab_bench fetch``) and a
MuJoCo that can draw pictures; they are skipped where the model has not been fetched.
"""

import hashlib
import json
import os
import re
import subprocess
import types
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("PIL")

from model_runner import vision_api, vision_loop  # noqa: E402
from model_runner.backends.base import ToolCall, Turn, Usage  # noqa: E402
from wetlab_bench import robots  # noqa: E402
from wetlab_bench.rules import RULES  # noqa: E402
from wetlab_bench.score import EPISODE_KEYS, RESULT_KEYS, STANDING_SECONDS, time_score  # noqa: E402

pytestmark = pytest.mark.skipif(not robots.available("panda"), reason="robot model not fetched: python -m wetlab_bench fetch")

REPO = Path(__file__).resolve().parents[1]
MOVE = {"duration": 0.5, "lid": {"delta": [0, 0, -0.02]}}
# What an arm may say about itself, and nothing else.
ARM_KEYS = {"tool_pos", "told_pos", "tool_z", "tool_y", "tool_quat", "opening", "told_grip"}
# Words that would mean the bench told the model where things are, how much agar is where, or how the rules stand.
PRIVILEGED = ("dish_base", "dish_lid", "flask", "flame", "objects", "liquid", "dish_ml", "flask_ml", "spilled", "flow_ml", "coverage", " mL", "lid_seated", "open_s", "passed", "accepted", "rejected", "broken", "rules_kept", "violation", "measured", "layout", "dish_xy", "hand_offset", "time_score", "plates_per_hour")


def new(folder: Path, seed: int = 1000, sensors: str = "rgb") -> Path:
    assert vision_loop.main(["--dir", str(folder), "new", "--seed", str(seed), "--sensors", sensors]) == 0
    return folder


def call(folder: Path, *args: str) -> str:
    """One call of the experiment's own command, as a model in an agent session makes it: from another folder, with no PYTHONPATH."""
    bare = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run([str(folder / "v"), *args], capture_output=True, text=True, cwd=folder.parent, env=bare, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def assert_nothing_privileged(text: str, where: str) -> None:
    for word in PRIVILEGED + tuple(rule for rule, _, _ in RULES):
        assert word not in text, f"{where} mentions {word!r}"


def test_look_move_done_is_judged_by_the_14_rules_and_carries_the_time_score(tmp_path):
    folder = new(tmp_path / "plate")
    assert {path.name for path in folder.iterdir()} == {"PROMPT.md", "episode.json", "v"}
    looked = call(folder, "look")
    moved = call(folder, "move", json.dumps(MOVE))
    ended = call(folder, "done")
    assert "simulated time: 0.00 s of 60" in looked and "simulated time: 0.50 s of 60" in moved
    assert "The episode is over: the plate has been judged." in ended
    assert "no more commands are carried out" in call(folder, "move", json.dumps(MOVE)), "a judged episode takes no more motions"

    record = json.loads((tmp_path / "_results" / "plate.json").read_text())  # next to the experiment's folder, never in it
    assert {path.name for path in folder.iterdir()} == {"PROMPT.md", "episode.json", "v", "look_001.jpg", "look_002.jpg"}, "the verdict is not in the folder the model works in"
    assert all(key in record for key in ("accepted", "episodes", *RESULT_KEYS)), "the same score fields every track writes"
    (episode,) = record["episodes"]
    assert set(episode) == set(EPISODE_KEYS)
    assert [rule["rule"] for rule in episode["rules"]] == [rule for rule, _, _ in RULES] and len(episode["rules"]) == 14
    # Nothing was poured, so the plate is rejected for what is missing at the end and for nothing else.
    assert not episode["passed"] and episode["broken"] == ["fill", "coverage"] and episode["rules_kept"] == 12
    assert episode["seed"] == 1000 and episode["ended"] == "policy_finished"
    assert episode["measured"]["sim_seconds"] == pytest.approx(0.5 + STANDING_SECONDS), "the motion, then the plate stands"
    score = time_score(record["episodes"])
    assert {key: record[key] for key in RESULT_KEYS} == {key: score[key] for key in RESULT_KEYS}
    assert record["accepted"] == 0 and record["time_score"] == 0.0 and record["bench_seconds"] == 8.5 and record["par_plates_per_hour"] == 900.0
    assert record["track"] == "camera_loop" and record["sensors"] == "rgb" and record["calls"] == 1 and record["looks"] == 3
    assert record["layout"] == vision_loop.randomise(1000) and record["stopped_by_real_time_limit"] is False


def test_what_the_model_is_handed_holds_no_object_position_volume_or_rule_state(tmp_path):
    folder = new(tmp_path / "plate")
    outputs = [call(folder, "look"), call(folder, "move", json.dumps(MOVE)), call(folder, "done")]
    layout = vision_loop.randomise(1000)
    for index, output in enumerate(outputs):
        told = output.replace(str(folder), "DIR")
        lines = told.splitlines()
        assert lines[0].startswith("simulated time: ")
        for arm, line in zip(("pour", "lid"), lines[1:3]):
            name, _, reading = line.partition(": ")
            assert name == arm and set(json.loads(reading)) == ARM_KEYS
        rest = [line for line in lines[3:] if not line.startswith(("picture: DIR/look_", "real time: "))]
        assert rest == ([] if index < 2 else ["The episode is over: the plate has been judged. Give your final report."])
        # The only uses of the arms' names are the two labels; with them gone, nothing names an object or a rule.
        assert_nothing_privileged(re.sub(r"^(pour|lid): ", "", told, flags=re.M), f"the output of call {index + 1}")
        for where in (layout["dish_xy"], layout["flask_xy"]):
            assert not any(f"{value:.4f}" in told or str(value) in told for value in where if value), "where the dish and the flask stand is never printed"
    # The same from the inside: a replay hands back the clock, the arms and pictures, and a verdict only once the episode is over.
    state = json.loads((folder / "episode.json").read_text())
    seen = vision_loop.replay(state, pictures=True)
    assert set(seen) == {"t", "ended", "arms", "views", "strip"} and set(seen["views"]) == set(vision_loop.CAMERAS)
    assert all(set(reading) == ARM_KEYS for reading in seen["arms"].values())
    assert all(view.shape == (vision_loop.VIEW, vision_loop.VIEW, 3) for view in seen["views"].values())
    # Depth is asked for pixel by pixel and only in an experiment that has it.
    assert "this experiment has no depth cameras" in call(new(tmp_path / "colour_only"), "point", "top", "200", "200")


def test_the_prompt_has_not_changed_by_accident(tmp_path):
    """The words are a part of the benchmark. Change one on purpose and say so with the results; never by accident.

    The fingerprints are of the prompt with the experiment's own folder written as DIR. They were taken from the
    camera loop as it stood on the branch llm-bench (9109972), which built its task text from this package's brief;
    the prompt made here was compared with that one byte for byte. The first stored batch (colour cameras) was
    given an earlier wording that said 40 real minutes, not 60: see results/camera_loop/README.md.
    """
    prints = {"rgb": "7bb3194e2a1853cfeca61b603379ebc7ea0d8a5f46971e89969042712a13ade5", "rgbd": "bdb872f4ebca565a5359db90b0fbe208d0bddff84fe94e5bb4853e3e415a7bcb"}
    for sensors, fingerprint in prints.items():
        folder = new(tmp_path / sensors, sensors=sensors)
        text = (folder / "PROMPT.md").read_text()
        assert hashlib.sha256(text.replace(str(folder), "DIR").encode()).hexdigest() == fingerprint
        assert ("point CAMERA U V" in text) == (sensors == "rgbd")
        assert "Nobody tells you where the dish, the lid or the flask are, how much agar is where, or whether a rule is broken." in text
        assert "## What you write" not in text and "act(obs)" not in text, "the camera loop's model writes no program"
        # For a model behind an API the same words, with the command replaced by functions and no local path left.
        spoken = vision_api.api_prompt(folder, sensors)
        assert str(tmp_path) not in spoken and "look()" in spoken and ("point(camera, pixels)" in spoken) == (sensors == "rgbd")
        assert [tool["name"] for tool in vision_api.tools(sensors)] == (["look", "move", "done"] if sensors == "rgb" else ["look", "move", "point", "done"])


def test_a_motion_is_checked_before_anything_moves(tmp_path):
    assert vision_loop.check(MOVE) == [{"duration": 0.5, "lid": {"delta": [0.0, 0.0, -0.02]}}]
    for bad in ({"duration": 9}, {"duration": 1, "arm": {}}, {"duration": 1, "lid": {"pos": [0, 0, 0], "delta": [0, 0, 0]}}, [{"duration": 2}, {"duration": 2}], {"duration": 1, "lid": {"grip": 1}}, "up"):
        with pytest.raises(ValueError):
            vision_loop.check(bad)
    folder = new(tmp_path / "plate")
    assert "not carried out" in call(folder, "move", '{"duration": 9}')
    assert json.loads((folder / "episode.json").read_text())["calls"] == [], "a refused motion is not part of the episode"


class Scripted:
    """Plays the model behind an API: look, one motion, done, then a final report. Keeps what it was sent."""

    provider = "scripted"
    script = [("look", {}), ("move", {"segments": [MOVE]}), ("done", {})]

    def __init__(self, model, max_output_tokens, reasoning_effort=None):
        self.model, self.step = model, 0

    def settings(self) -> dict:
        return {"scripted": True}

    def start(self, system, tools) -> None:
        self.messages = [{"role": "system", "content": system}]

    def send(self, user_text=None, results=None) -> Turn:
        if results is None:
            self.messages.append({"role": "user", "content": user_text})
        if self.step == len(self.script):
            return Turn("I moved the lid hand down a little and stopped. Probability of an accepted plate: 0.", [], Usage(), "end", served_model="scripted")
        name, args = self.script[self.step]
        self.step += 1
        return Turn("", [ToolCall(f"call_{self.step}", name, args)], Usage(reported_cost_usd=0.0), "tool_calls", served_model="scripted")


def test_a_model_behind_an_api_gets_the_same_bench_and_its_record_carries_the_score(tmp_path, monkeypatch):
    made = []

    def scripted(*args, **kwargs):
        made.append(Scripted(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(vision_api, "OpenRouterBackend", scripted)
    args = types.SimpleNamespace(label="standin", root=str(tmp_path / "experiments"), out=str(tmp_path / "records"), model="scripted/stand-in", effort=None, max_output_tokens=1000, max_usd=1.0, max_usd_per_episode=1.0, max_minutes=10.0)
    record = vision_api.episode(args, 1000, "rgb")

    assert record["ended"] == "final_report" and record["done_called_by"] == "model" and record["tool_calls"] == 3 and record["error"] is None
    assert record["seed"] == 1000 and record["sensors"] == "rgb" and record["cost_usd"] == 0.0
    verdict = record["verdict"]
    assert all(key in verdict for key in ("accepted", "episodes", *RESULT_KEYS)) and verdict["accepted"] == 0 and verdict["bench_seconds"] == 8.5
    assert len(verdict["episodes"][0]["rules"]) == 14 and verdict["episodes"][0]["broken"] == ["fill", "coverage"]
    stored = json.loads((tmp_path / "records" / "openrouter_scripted_stand-in_default" / "standin_1000" / "run.json").read_text())
    assert stored == record

    # Everything that went to the provider: the task, then for each call its text and one picture. No path, no state.
    (backend,) = made
    sent = backend.messages
    assert [message["role"] for message in sent] == ["system", "user", "tool", "user", "tool", "user", "tool"]
    pictures = 0
    for message in sent:
        parts = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        for part in parts:
            if part["type"] == "image_url":
                assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
                pictures += 1
                continue
            text = part["text"]
            assert str(tmp_path) not in text and str(REPO) not in text and str(Path.home()) not in text, "no local path reaches a provider"
            if message["role"] == "tool":
                assert_nothing_privileged(re.sub(r"^(pour|lid): ", "", text, flags=re.M), "a function result")
    assert pictures == 2, "one picture after look and one after the motion; done shows none"
    transcript = (tmp_path / "records" / "openrouter_scripted_stand-in_default" / "standin_1000" / "transcript.jsonl").read_text()
    assert str(tmp_path) not in transcript
    with pytest.raises(RuntimeError, match="never run twice"):
        vision_api.episode(args, 1000, "rgb")


def test_the_scripted_reference_makes_an_accepted_plate_on_a_bench_of_the_camera_loop():
    """The solvability check: the benchmark's own reference, which reads simulator state no model gets, on the bench of seed 1000.

    The stored record (five seeds) is what ``scripts/reference_results.py --bench camera`` wrote; its score fields are
    computed again here and one of its episodes is run again. The record of the standard bench is checked the same way.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("reference_results", REPO / "scripts" / "reference_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stored = json.loads((REPO / "results" / "reference" / "camera_benches.json").read_text())
    score = time_score(stored["episodes"])
    assert {key: stored[key] for key in ("accepted", *RESULT_KEYS)} == {key: score[key] for key in ("accepted", *RESULT_KEYS)}
    assert [episode["seed"] for episode in stored["episodes"]] == [1000, 1001, 1002, 1003, 1004]
    assert all(stored["layouts"][str(seed)] == vision_loop.randomise(seed) for seed in range(1000, 1005))

    report = module.episode(1000)
    assert report["passed"] and report["rules_kept"] == 14 and report["layout"] == vision_loop.randomise(1000)
    again = {key: report[key] for key in EPISODE_KEYS}
    assert json.loads(json.dumps(again)) == stored["episodes"][0], "the stored episode is reproduced exactly"
    standard = json.loads((REPO / "results" / "reference" / "standard_bench.json").read_text())
    score = time_score(standard["episodes"])
    assert {key: standard[key] for key in ("accepted", *RESULT_KEYS)} == {key: score[key] for key in ("accepted", *RESULT_KEYS)}
    assert standard["accepted"] == len(standard["episodes"]) == 10 and [episode["seed"] for episode in standard["episodes"]] == list(range(1000, 1010))
    fresh = module.standard_episode(1000)
    assert json.loads(json.dumps({key: fresh[key] for key in EPISODE_KEYS})) == standard["episodes"][0]
