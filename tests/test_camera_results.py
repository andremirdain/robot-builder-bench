"""The stored camera-loop results, and the collector that writes them.

The first tests need nothing but the files in ``results/camera_loop``: every row of the summary is
computed again from the per-run files with ``wetlab_bench.score.time_score``, and the README of the
results and the repository's README have to say the same numbers. The last test runs the collector
on a scripted stand-in (never a model result); it needs the robot model and is skipped without it.
"""

import json
import re
from pathlib import Path

import pytest

from wetlab_bench.rules import RULES
from wetlab_bench.score import STANDING_SECONDS, ScoreSpec, time_score

REPO = Path(__file__).resolve().parents[1]
STORED = REPO / "results" / "camera_loop"
SCORE_KEYS = ("bench_seconds", "plates_per_hour", "time_score", "par_plates_per_hour", "standing_seconds")


def stored():
    runs = [json.loads(path.read_text()) for path in sorted((STORED / "per_run").glob("*.json"))]
    return runs, json.loads((STORED / "summary.json").read_text()), json.loads((STORED / "void.json").read_text())


def rows(runs) -> dict:
    groups: dict = {}
    for run in runs:
        groups.setdefault((run["model_name"], run["sensors"]), []).append(run)
    return groups


def test_every_stored_run_is_one_judged_plate_with_all_14_rules():
    runs, _, void = stored()
    assert len(runs) == 11 and len(void) == 28
    assert len({run["run"] for run in runs} | {row["run"] for row in void}) == 39, "no run is both judged and void, and none is listed twice"
    for run in runs:
        assert (STORED / "per_run" / f"{run['run']}.json").is_file()
        assert [rule["rule"] for rule in run["rules"]] == [rule for rule, _, _ in RULES] and run["rules_total"] == 14
        broken = [rule["rule"] for rule in run["rules"] if not rule["ok"]]
        assert run["broken"] == broken and run["rules_kept"] == 14 - len(broken)
        assert run["accepted"] is run["passed"] is (not broken), "a plate is accepted only if every rule is kept"
        assert run["sim_seconds"] == run["measured"]["sim_seconds"] > STANDING_SECONDS, "the clock includes the stand"
        assert run["attempts_allowed"] == 1 and run["real_minutes"] <= run["real_minute_limit"] == 60 and not run["stopped_by_real_time_limit"]
        assert set(run["layout"]) == {"dish_xy", "flask_xy", "hand_offset"}
    assert all("reason" in row and "accepted" not in row and "passed" not in row for row in void), "a run that was never judged has a reason and no verdict"


def test_the_stored_summary_is_what_time_score_gives_the_stored_runs():
    runs, summary, void = stored()
    groups = rows(runs)
    judged = [row for row in summary["summary"] if row["plates"]]
    assert {(row["model_name"], row["sensors"]) for row in judged} == set(groups)
    for row in judged:
        group = groups[(row["model_name"], row["sensors"])]
        score = time_score(group)  # reads ``passed`` and ``measured.sim_seconds`` of each run and nothing else
        assert {key: row[key] for key in SCORE_KEYS} == {key: score[key] for key in SCORE_KEYS}
        assert (row["plates"], row["plates_accepted"]) == (score["episodes"], score["accepted"]) == (len(group), sum(run["accepted"] for run in group))
        assert row["rules_kept_per_plate"] == [run["rules_kept"] for run in group] and row["seeds"] == [run["seed"] for run in group]
        costs = [run["cost_usd"] for run in group]
        assert row["cost_usd"] == (round(sum(costs), 4) if all(cost is not None for cost in costs) else None)
    for row in summary["summary"]:
        assert row["void_episodes"] == sum(1 for item in void if (item["model_name"], item["sensors"]) == (row["model_name"], row["sensors"]))
        if not row["plates"]:
            assert row["time_score"] is None and row["plates_per_hour"] is None, "nothing judged is no score, not a score of zero"
    assert summary["brief_mentions_time"] is False and summary["attempts_per_plate"] == 1
    assert ScoreSpec().par_plates_per_hour == 900.0 == judged[0]["par_plates_per_hour"]
    # The rows as they are quoted, so that a change in the files cannot go unnoticed here.
    quoted = {(row["model_name"], row["sensors"]): (row["plates_accepted"], row["plates"], row["bench_seconds"], row["plates_per_hour"], row["time_score"]) for row in judged}
    assert quoted == {
        ("Claude Fable 5.2", "colour"): (1, 5, 123.82, 29.07, 0.0323),
        ("Claude Fable 5.2", "colour and depth"): (0, 5, 142.1, 0.0, 0.0),
        ("GPT-6.2 Astra", "colour"): (0, 1, 20.74, 0.0, 0.0),
    }


def cells(line: str) -> list:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def test_the_tables_in_both_readmes_say_what_the_summary_says():
    runs, summary, void = stored()
    results_readme, readme = (STORED / "README.md").read_text(), (REPO / "README.md").read_text()
    for row in summary["summary"]:
        if row["plates"]:
            line = f"| {row['model_name']} | {row['sensors']} | {row['reasoning_setting']} | **{row['plates_accepted']} of {row['plates']}** | {', '.join(str(n) for n in row['rules_kept_per_plate'])} of 14 | {row['time_score'] * 100:.1f}% | {row['plates_per_hour']:.1f} | {row['bench_seconds']:.1f} |"
        else:
            line = f"| {row['model_name']} | {row['sensors']} | {row['reasoning_setting']} | no judged plate |"
        assert line in results_readme, line
        # The repository's README: a row for whatever has a judged plate, with the same figures in it, and no row for the rest.
        mine = [cells(text) for text in readme.splitlines() if text.startswith(f"| {row['model_name']} | {row['sensors']} |")]
        if row["plates"]:
            ((_, _, _, accepted, score, per_hour, seconds, never),) = mine
            assert accepted == f"**{row['plates_accepted']} of {row['plates']}**" and score == f"**{row['time_score'] * 100:.1f}%**"
            assert per_hour == f"{row['plates_per_hour']:.1f}" and seconds == f"{row['bench_seconds']:.1f}" and never == str(row["void_episodes"])
        else:
            assert mine == [], "nothing judged is no row; the README says in words how many runs were started"
    for run in runs:
        assert f"| `{run['run']}` | {run['model_name']} | {run['sensors']} | {run['seed']} | {'accepted' if run['accepted'] else 'rejected'} | {run['rules_kept']} of 14 | {', '.join(run['broken']) or 'none'} | {run['sim_seconds']:.2f} |" in results_readme
    assert all(f"| `{row['run']}` |" in results_readme for row in void)
    assert f"{len(runs)} judged plates, {sum(run['accepted'] for run in runs)} accepted" in readme and f"{len(void)} more runs were started and never judged" in readme
    started = {(row["model_name"], row["sensors"]): row["void_episodes"] for row in summary["summary"]}
    assert f"GPT-6.2 Astra: {started[('GPT-6.2 Astra', 'colour')]} with\n  colour cameras and {started[('GPT-6.2 Astra', 'colour and depth')]} with colour and depth" in readme
    assert f"Claude Opus 5.5: {started[('Claude Opus 5.5', 'colour')]} and {started[('Claude Opus 5.5', 'colour and depth')]}, stopped by the operator" in readme
    # A clip for every judged run, named by its verdict.
    for run in runs:
        name = run["run"]
        assert (REPO / "media" / "videos" / "vision_loop" / "per_run" / f"camera_loop_{name}_{'accepted' if run['accepted'] else 'rejected'}.mp4").is_file()
    assert len(list((REPO / "media" / "videos" / "vision_loop" / "per_run").glob("*.mp4"))) == len(runs)


def test_the_collector_reads_what_the_loop_writes_and_lists_what_was_never_judged(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from model_runner import camera_results, vision_loop
    from wetlab_bench import robots

    if not robots.available("panda"):
        pytest.skip("robot model not fetched: python -m wetlab_bench fetch")
    who = {"model": "scripted/stand-in", "model_name": "Scripted stand-in", "harness": "a test", "reasoning_setting": "none"}
    monkeypatch.setattr(camera_results, "WHO", {"standin": who})
    monkeypatch.setattr(camera_results, "STOPPED", {"standin": "stopped by the test"})
    root = tmp_path / "experiments"
    # One episode through the loop itself: a motion, then done. Its verdict is the record the loop writes now.
    live = root / "standin_1000"
    for call in (["new", "--seed", "1000"], ["move", json.dumps({"duration": 0.5, "lid": {"delta": [0, 0, -0.02]}})], ["done"]):
        assert vision_loop.main(["--dir", str(live), *call]) == 0
    # One verdict in the form the stored runs were written in, as a file: the rule report with the loop's fields beside it.
    old = root / "standin_rgbd_1001"
    old.mkdir()
    (old / "episode.json").write_text(json.dumps({"log": [{"verb": "look"}, {"verb": "move"}, {"verb": "done"}]}))
    rules = [{"rule": rule, "ok": True, "detail": ""} for rule, _, _ in RULES]
    (root / "_results" / "standin_rgbd_1001.json").write_text(json.dumps({"passed": True, "rules_kept": 14, "rules": rules, "ended": "policy_finished", "sim_seconds": 20.0, "measured": {"sim_seconds": 20.0}, "calls": 1, "looks": 3, "wall_minutes": 2.0, "stopped_by_real_time_limit": False, "layout": vision_loop.randomise(1001)}))
    # And one that was never judged.
    never = root / "standin_1002"
    never.mkdir()
    (never / "episode.json").write_text(json.dumps({"log": [{"verb": "look", "t": 0.0}, {"verb": "move", "t": 1.5}]}))

    out = tmp_path / "out"
    assert camera_results.main(["--root", str(root), "--runs", str(tmp_path / "none"), "--out", str(out), "--bench-commit", "test"]) == 0
    assert sorted(path.name for path in (out / "per_run").iterdir()) == ["standin_1000.json", "standin_rgbd_1001.json"]
    run = json.loads((out / "per_run" / "standin_1000.json").read_text())
    assert run["accepted"] is False and run["broken"] == ["fill", "coverage"] and run["sim_seconds"] == run["measured"]["sim_seconds"] == 8.5
    assert run["motions"] == 1 and run["done_called_by"] == "model" and run["sensors"] == "colour" and run["backdrop"] in ("plain", "lab")
    summary = {(row["sensors"]): row for row in json.loads((out / "summary.json").read_text())["summary"]}
    assert (summary["colour"]["plates"], summary["colour"]["plates_accepted"], summary["colour"]["time_score"], summary["colour"]["void_episodes"]) == (1, 0, 0.0, 1)
    depth = summary["colour and depth"]
    assert (depth["plates_accepted"], depth["bench_seconds"], depth["plates_per_hour"], depth["time_score"]) == (1, 20.0, 180.0, 0.2)
    (void,) = json.loads((out / "void.json").read_text())
    assert void["run"] == "standin_1002" and void["motions"] == 1 and void["reason"] == "stopped by the test" and void["simulated_seconds_reached"] == 1.5
    text = (out / "README.md").read_text()
    assert "| Scripted stand-in | colour and depth | none | **1 of 1** | 14 of 14 | 20.0% | 180.0 | 20.0 |" in text and "| `standin_1002` |" in text
    assert not re.search(str(tmp_path), text + (out / "summary.json").read_text()), "no local path in what is published"
