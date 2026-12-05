"""The model runner, proven offline with scripted stand-ins for a model (no network, no key).

``fake:reference`` replays the hand-written reference solution through the same tools a model
gets and must reach the top rung; ``fake:idle`` and ``fake:broken`` must end as rung 0 records,
not as crashes. These are pipeline checks and never a model result. The reference runs simulate
20 held-out seeds each and take a couple of minutes.
"""

import json
import sys
from pathlib import Path

import pytest

from model_runner import backends
from model_runner.loop import Limits, run_attempt
from model_runner.tools import Workspace

ROOT = Path(__file__).resolve().parents[1]


def attempt(tmp_path, script: str, task: str) -> dict:
    backend = backends.make(f"fake:{script}", task, ROOT, 0)
    return run_attempt(backend, task, tmp_path / "attempt", ROOT, limits=Limits(max_turns=12, max_minutes=30), python=sys.executable)


@pytest.mark.parametrize("task", ["t5_pour", "t3_lid"])
def test_reference_reaches_the_top_rung(tmp_path, task):
    record = attempt(tmp_path, "reference", task)
    assert record["ended"] == "submitted" and record["submitted_by"] == "model"
    assert record["rung"] == 8 and record["rung_name"] == "solves"
    assert record["held_out_seeds"] == 20 and record["practice_runs_used"] == 1
    assert record["design_cost"] <= record["budget"]
    assert record["verify_verdict"]
    assert record["cost_usd"] == 0.0 and record["provider"] == "fake"
    transcript = (tmp_path / "attempt" / "transcript.jsonl").read_text()
    kinds = [json.loads(line)["kind"] for line in transcript.splitlines()]
    assert kinds[0] == "meta" and kinds[-1] == "final" and "tool" in kinds
    assert str(ROOT) not in transcript and str(Path.home()) not in transcript  # no local path reaches a provider


def test_a_model_that_never_calls_a_tool_is_rung_zero(tmp_path):
    record = attempt(tmp_path, "idle", "t3_lid")
    assert record["ended"] == "stopped_calling_tools" and record["submitted_by"] == "runner"
    assert record["rung"] == 0 and record["score"] == 0.0 and not record["design_written"]


def test_a_design_that_is_not_json_is_rung_zero(tmp_path):
    record = attempt(tmp_path, "broken", "t3_lid")
    assert record["ended"] == "submitted" and record["rung"] == 0 and record["design_written"]


def test_tools_stay_inside_the_work_folder(tmp_path):
    work = Workspace(tmp_path / "work", ROOT, "t3_lid", python=sys.executable)
    assert work.execute("write_file", {"path": "../escape.py", "content": "x"})[1]
    assert work.execute("write_file", {"path": "notes.txt", "content": "x"})[1]
    assert work.execute("read_file", {"path": "/etc/hosts"})[1]
    assert work.execute("run", {"seed": 9})[1]
    assert work.execute("no_such_tool", {})[1]
    text, is_error = work.execute("write_file", {"path": "design.json", "content": "{}"})
    assert not is_error and (tmp_path / "work" / "design.json").read_text() == "{}"
