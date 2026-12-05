"""The time score, and the tables made from it. No simulator is needed for any of this."""

import importlib.util
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from wetlab_bench.score import EPISODE_KEYS, RESULT_KEYS, STANDING_SECONDS, ScoreSpec, ceiling, result_record, time_score

REPO = Path(__file__).resolve().parent.parent
STORED = REPO / "results" / "models"


def episode(passed: bool, seconds: float) -> dict:
    """An episode record with only what the score reads."""
    return {"passed": passed, "measured": {"sim_seconds": seconds}}


def report(seed: int, passed: bool, seconds: float) -> dict:
    """An episode report as ``run_policy`` builds it: everything a result file keeps, and more that it drops."""
    broken = [] if passed else ["fill"]
    rules = [{"rule": "fill", "judged": "end", "text": "", "ok": passed, "t": None if passed else seconds, "detail": ""}]
    return {"seed": seed, "passed": passed, "rules_kept": int(passed), "broken": broken, "ended": "policy_finished", "error": "", "measured": {"dish_ml": 21.9, "sim_seconds": seconds}, "rules": rules, "robot": "panda", "wall_seconds": 3.1, "mujoco": "x"}


def summariser():
    spec = importlib.util.spec_from_file_location("summarize_models", REPO / "scripts" / "summarize_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the function ------------------------------------------------------------------------------------


def test_par_is_one_number_in_one_frozen_place():
    spec = ScoreSpec()
    assert spec.par_plates_per_hour == 900.0
    with pytest.raises(FrozenInstanceError):
        spec.par_plates_per_hour = 1.0
    episodes = [episode(True, 20.0)] * 10
    assert time_score(episodes)["time_score"] == pytest.approx(0.2)
    assert time_score(episodes, ScoreSpec(par_plates_per_hour=360.0))["time_score"] == pytest.approx(0.5), "changing par changes the score"
    assert time_score(episodes, ScoreSpec(par_plates_per_hour=360.0))["par_plates_per_hour"] == 360.0
    with pytest.raises(ValueError):
        time_score(episodes, ScoreSpec(par_plates_per_hour=0.0))


def test_no_plate_accepted_scores_zero_however_fast():
    score = time_score([episode(False, 0.5)] * 10)
    assert score["accepted"] == 0 and score["episodes"] == 10
    assert score["plates_per_hour"] == 0.0 and score["time_score"] == 0.0
    assert score["bench_seconds"] == 5.0 and score["seconds_per_accepted_plate"] is None and score["mean_seconds_of_accepted_episode"] is None
    nothing = time_score([])
    assert nothing["time_score"] == 0.0 and nothing["plates_per_hour"] == 0.0 and nothing["bench_seconds"] == 0.0


def test_every_plate_accepted():
    score = time_score([episode(True, 24.0)] * 10)
    assert score["accepted"] == 10 and score["bench_seconds"] == 240.0
    assert score["seconds_per_accepted_plate"] == 24.0 == score["mean_seconds_of_accepted_episode"], "with no plate rejected the two are the same"
    assert score["plates_per_hour"] == 150.0  # 3600 * 10 / 240
    assert score["time_score"] == pytest.approx(150.0 / 900.0, abs=5e-5)


def test_mixed_plates_and_the_time_spent_on_rejected_ones_still_counts():
    score = time_score([episode(True, 10.0), episode(False, 50.0)])
    assert score["accepted"] == 1 and score["bench_seconds"] == 60.0, "the rejected plate's 50 s are bench time too"
    assert score["plates_per_hour"] == 60.0, "3600 * 1 / 60, not the 360 per hour of the accepted plate alone"
    assert score["seconds_per_accepted_plate"] == 60.0, "bench seconds per accepted plate: all 60 s for the one plate that counted"
    assert score["mean_seconds_of_accepted_episode"] == 10.0, "the accepted episode itself took 10 s"
    assert score["time_score"] == pytest.approx(60.0 / 900.0, abs=5e-5)
    alone = time_score([episode(True, 10.0)])
    assert alone["plates_per_hour"] == 360.0 and score["time_score"] < alone["time_score"]
    faster_failure = time_score([episode(True, 10.0), episode(False, 5.0)])
    assert score["time_score"] < faster_failure["time_score"] < alone["time_score"], "a rejected plate always costs; a quicker one costs less"


def test_the_score_is_capped_at_one():
    score = time_score([episode(True, 2.0)] * 5)  # 1800 per hour, twice par
    assert score["plates_per_hour"] == 1800.0, "the rate itself is reported as it is"
    assert score["time_score"] == 1.0
    assert time_score([episode(True, 4.0)] * 5)["time_score"] == 1.0, "exactly par is 1"
    assert time_score([episode(True, 4.02)] * 5)["time_score"] < 1.0


def test_the_standing_time_is_in_the_clock_so_the_ceiling_is_half_of_par():
    """Every episode's seconds include the time the poured plate stands; a plate that took nothing else is the most there can be."""
    assert STANDING_SECONDS == 8.0
    least = time_score([episode(True, STANDING_SECONDS)])
    assert least["plates_per_hour"] == 450.0 and least["time_score"] == 0.5, "an episode of exactly the standing time scores 50%"
    assert least["standing_seconds"] == STANDING_SECONDS
    assert ceiling() == least and ceiling()["time_score"] < 1.0, "the cap at 1 cannot be reached on this track"
    assert time_score([episode(True, STANDING_SECONDS)] * 10)["time_score"] == 0.5
    assert time_score([episode(True, STANDING_SECONDS + 0.02)])["time_score"] < 0.5, "one control step more is already under it"
    assert ceiling(ScoreSpec(par_plates_per_hour=300.0))["time_score"] == 1.0, "with a par under the ceiling the cap is what binds"


def test_only_passed_and_seconds_are_read_and_bad_records_are_refused():
    assert time_score([{"passed": True, "measured": {"sim_seconds": 30.0}, "rules_kept": 3, "broken": ["fill"]}])["accepted"] == 1, "passed decides, nothing else"
    for bad in ({"passed": True, "measured": {}}, {"passed": True}, {"passed": True, "measured": {"sim_seconds": -1.0}}, {"passed": True, "measured": {"sim_seconds": float("nan")}}):
        with pytest.raises(ValueError):
            time_score([bad])
    with pytest.raises(ValueError):
        time_score([episode(True, 0.0)])


# -- stored files and fresh records ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["practice/opus_2", "first_try/opus_5", "practice/haiku_3", "first_try/sonnet_8"])
def test_a_stored_file_and_freshly_built_records_give_identical_numbers(name):
    stored = json.loads((STORED / f"{name}.json").read_text())
    fresh = [report(old["seed"], old["passed"], old["measured"]["sim_seconds"]) for old in stored["episodes"]]
    assert time_score(stored["episodes"]) == time_score(fresh)
    assert time_score(fresh)["accepted"] == stored["accepted"]


def test_the_stored_numbers_are_the_ones_worked_out_by_hand():
    opus_2 = time_score(json.loads((STORED / "practice" / "opus_2.json").read_text())["episodes"])  # nine plates of ten, 23.06 to 23.10 s each
    assert opus_2["accepted"] == 9 and opus_2["bench_seconds"] == 230.78
    assert opus_2["plates_per_hour"] == round(3600 * 9 / 230.78, 2) == 140.39
    assert opus_2["time_score"] == round(3600 * 9 / 230.78 / 900, 4) == 0.156
    limit = time_score(json.loads((STORED / "first_try" / "sonnet_8.json").read_text())["episodes"])  # ten episodes ended by the time limit, none accepted
    assert limit["bench_seconds"] == 680.0 and limit["time_score"] == 0.0


def test_a_new_result_file_carries_the_score_of_its_own_episodes(tmp_path):
    fresh = [report(1000 + index, index != 3, 21.5 + 0.02 * index) for index in range(10)]
    record = result_record("policy.py", fresh)
    assert list(record) == ["policy", "accepted", *RESULT_KEYS, "episodes"]
    assert all(set(kept) == set(EPISODE_KEYS) for kept in record["episodes"])
    path = tmp_path / "new.json"
    path.write_text(json.dumps(record, indent=1))
    stored = json.loads(path.read_text())
    again = time_score(stored["episodes"])
    assert again == time_score(fresh), "the file's episodes score exactly as the fresh records did"
    assert {key: stored[key] for key in RESULT_KEYS} == {key: again[key] for key in RESULT_KEYS}
    assert stored["accepted"] == again["accepted"] == 9 and stored["par_plates_per_hour"] == ScoreSpec().par_plates_per_hour
    assert stored["standing_seconds"] == STANDING_SECONDS, "the file says what fixed time its clock includes"
    assert {"plates_per_hour", "time_score", "bench_seconds", "par_plates_per_hour", "standing_seconds"} <= set(stored)


def test_every_stored_result_file_scores_from_its_episodes():
    """Files written before time was scored carry no time score and need none; a file that carries one must agree with its episodes."""
    paths = sorted(STORED.glob("*/*.json"))
    assert len(paths) >= 45
    for path in paths:
        stored = json.loads(path.read_text())
        score = time_score(stored["episodes"])
        assert score["accepted"] == stored["accepted"], path.name
        for key in RESULT_KEYS:
            if key in stored:
                assert stored[key] == score[key], f"{path.name}: {key}"


# -- the tables --------------------------------------------------------------------------------------


@pytest.fixture
def small(tmp_path):
    """Five runs by two models in one table, one of them with no result file, and one run from the timed brief."""
    runs = [
        {"track": "first_try", "wave": 2, "name": "none", "model": "Model B", "self_estimate": 0.1},
        {"track": "first_try", "wave": 2, "name": "slow", "model": "Model A", "self_estimate": 0.3},
        {"track": "first_try", "wave": 2, "name": "absent", "model": "Model B", "self_estimate": 0.2, "note": "still running"},
        {"track": "first_try", "wave": 2, "name": "mixed", "model": "Model B", "self_estimate": 0.2},
        {"track": "first_try", "wave": 2, "name": "fast", "model": "Model A", "self_estimate": 0.4},
        {"track": "practice", "wave": 3, "name": "timed", "model": "Model A", "practice_episodes": 4, "first_accepted_at_episode": 2},
    ]
    episodes = {
        "none": [(False, 5.0), (False, 5.0)],
        "slow": [(True, 40.0), (True, 40.0)],
        "mixed": [(True, 10.0), (False, 50.0)],
        "fast": [(True, 20.0), (True, 20.0)],
        "timed": [(True, 12.0), (True, 12.0)],
    }
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    for run in runs:
        if run["name"] in episodes:
            folder = tmp_path / run["track"]
            folder.mkdir(exist_ok=True)
            reports = [report(1000 + index, passed, seconds) for index, (passed, seconds) in enumerate(episodes[run["name"]])]
            (folder / f"{run['name']}.json").write_text(json.dumps(result_record(f"{run['name']}.py", reports)))
    return tmp_path


def test_the_table_shows_the_time_columns_sorted_by_time_score(small):
    module = summariser()
    text = module.table(module.load(small))
    lines = text.splitlines()
    assert lines[0] == "### First try, corrected brief (no practice episodes)"
    assert lines[2].startswith("| Model | Run | Time score | Plates per hour | Plates accepted | Bench seconds per accepted plate | Mean seconds of an accepted episode | Its own estimate |")
    assert lines[2].count("|") == lines[3].count("|") == lines[4].count("|") == lines[8].count("|"), "every row has the header's columns"
    rows = [line.split(" | ") for line in lines[4:9]]
    assert [cells[1] for cells in rows] == ["fast", "slow", "mixed", "none", "absent"], "highest time score first, a run with no result last"
    assert rows[0][2:7] == ["**20.0%**", "180.0", "2 of 2", "20.0", "20.0"]
    assert rows[1][2:7] == ["**10.0%**", "90.0", "2 of 2", "40.0", "40.0"]
    assert rows[2][2:7] == ["**6.7%**", "60.0", "1 of 2", "60.0", "10.0"], "bench seconds per accepted plate include the rejected plate's 50 s; the accepted episode took 10"
    assert rows[3][2:7] == ["**0.0%**", "0.0", "0 of 2", "no plate", "no plate"]
    assert "still running" in lines[8]
    assert "Highest time score: 20.0% (`fast`, 180.0 plates per hour)." in text
    models = [line.split(" | ") for line in lines if line.startswith("| Model A | **") or line.startswith("| Model B | **")]
    assert [cells[0] for cells in models] == ["| Model A", "| Model B", "| Model A"], "models by pooled time score; the third row is the timed table's"
    assert models[0][1:5] == ["**13.3%**", "120.0", "4 of 4", "30.0"], "a model's row pools its policies: 4 plates in 120 s"
    assert models[1][1:5] == ["**5.7%**", "51.4", "1 of 4", "70.0"], "1 plate in 70 s: the policy with no result file adds nothing"
    assert models[1][-1].startswith("3.3% (0.0% to 6.7%)")
    assert "### With practice, timed brief (up to 25 episodes)" in text and "**33.3%** | 300.0 | 2 of 2 | 12.0 | 12.0 | 4 (first accepted plate: episode 2)" in text


def test_the_data_file_has_a_row_per_run_the_model_aggregates_and_par(small):
    module = summariser()
    data = module.data(module.load(small), root=small)
    assert data["par_plates_per_hour"] == 900.0 and "Systec Mediafill up to 900" in data["par_source"] and "not measurements" in data["par_source"]
    assert data["standing_seconds"] == STANDING_SECONDS and data["ceiling"] == {"plates_per_hour": 450.0, "time_score": 0.5}
    assert [row["run"] for row in data["runs"]] == ["none", "slow", "mixed", "fast", "timed"], "one row per run with a result"
    fast = next(row for row in data["runs"] if row["run"] == "fast")
    assert fast == {"model": "Model A", "track": "first_try", "brief": "corrected", "brief_scored_time": False, "run": "fast", "accepted": 2, "episodes": 2, "bench_seconds": 40.0, "seconds_per_accepted_plate": 20.0, "mean_seconds_of_accepted_episode": 20.0, "plates_per_hour": 180.0, "time_score": 0.2}
    assert next(row for row in data["runs"] if row["run"] == "timed")["brief_scored_time"] is True
    a = next(row for row in data["models"] if row["model"] == "Model A" and row["track"] == "first_try")
    assert (a["policies"], a["accepted"], a["episodes"], a["bench_seconds"], a["plates_per_hour"], a["time_score"]) == (2, 4, 4, 120.0, 120.0, 0.1333)
    assert a["mean_time_score_of_policies"] == 0.15 and a["fastest_policy"] == "fast"
    mixed = next(row for row in data["runs"] if row["run"] == "mixed")
    assert (mixed["seconds_per_accepted_plate"], mixed["mean_seconds_of_accepted_episode"]) == (60.0, 10.0)
    assert {(row["model"], row["track"]) for row in data["models_by_track"]} == {("Model A", "first_try"), ("Model B", "first_try"), ("Model A", "practice")}
    assert data["scripted_reference"] is None, "the fixture has no stored reference episodes"
    assert "brief_scored_time false" in data["note"]


def test_the_head_says_how_the_score_is_computed_and_which_runs_were_not_asked_for_speed(small):
    module = summariser()
    head = module.head(module.load(small), root=small)
    assert "3600 x plates accepted / bench seconds" in head and "plates per hour / 900" in head
    assert "Systec Mediafill up to 900" in head and "marketing ratings of dedicated machines, not measurements" in head and "`ScoreSpec.par_plates_per_hour`" in head
    assert "The clock includes the fixed 8 s a poured plate must stand" in head and "no policy can make more than 450 plates per hour on this track, a time score of 50%" in head
    assert "Bench seconds per accepted plate" in head and "Mean seconds of an accepted episode" in head
    assert "4 of the 5 policies here were written before time was scored" in head
    other = module.head(module.load(small), root=small, spec=ScoreSpec(par_plates_per_hour=600.0))
    assert "plates per hour / 600" in other and "Par is 600 plates per hour" in other and "a time score of 75%" in other


def test_the_committed_tables_are_what_the_summariser_writes_from_the_stored_files():
    module = summariser()
    runs = module.load()
    assert (STORED / "RESULTS.md").read_text() == module.head(runs) + module.table(runs), "run python scripts/summarize_models.py --write"
    assert json.loads((STORED / "time_scores.json").read_text()) == module.data(runs), "run python scripts/summarize_models.py --write"
    head = module.head(runs)
    assert "Every policy in these tables was written before time was scored" in head
    assert all(row["brief_scored_time"] is False for row in module.data(runs)["runs"])


def test_the_readme_quotes_the_generated_numbers():
    """The scoring section of the README copies a few numbers out of the generated data; they must be the ones there now."""
    readme = (REPO / "README.md").read_text()
    data = json.loads((STORED / "time_scores.json").read_text())
    assert "## Scoring: accepted plates per hour" in readme
    for model in data["models"]:
        cell = f"**{model['time_score'] * 100:.1f}%** ({model['plates_per_hour']:.1f} per hour, {model['accepted']} of {model['episodes']})"
        assert cell in readme, f"{model['model']}, {model['track']}, {model['brief']} brief: {cell}"
    best = max(data["runs"], key=lambda run: run["time_score"])
    assert f"`{best['run']}` after practice: {best['plates_per_hour']:.1f} plates per hour, {best['time_score'] * 100:.1f}%" in readme
    whole = [run["time_score"] for run in data["runs"] if run["accepted"] == run["episodes"]]
    assert f"{len(whole)} of the {len(data['runs'])} programs here have all ten plates accepted" in readme
    assert f"from {min(whole) * 100:.1f}% to {max(whole) * 100:.1f}%" in readme
    reference = data["scripted_reference"]
    assert f"makes {reference['plates_per_hour']:.1f} per hour: {reference['time_score'] * 100:.1f}%" in readme
    assert f"time_score      = min(1, plates_per_hour / {data['par_plates_per_hour']:g})" in readme
    assert f"fixed {data['standing_seconds']:g} s a poured plate must stand" in readme and f"more than {data['ceiling']['plates_per_hour']:g} plates per hour" in readme
