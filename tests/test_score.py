"""The time score. No simulator is needed for any of this."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from wetlab_bench.score import EPISODE_KEYS, RESULT_KEYS, STANDING_SECONDS, ScoreSpec, ceiling, result_record, time_score

REPO = Path(__file__).resolve().parent.parent
STORED = REPO / "results" / "reference"


def episode(passed: bool, seconds: float) -> dict:
    """An episode record with only what the score reads."""
    return {"passed": passed, "measured": {"sim_seconds": seconds}}


def report(seed: int, passed: bool, seconds: float) -> dict:
    """An episode report as ``run_policy`` builds it: everything a result file keeps, and more that it drops."""
    broken = [] if passed else ["fill"]
    rules = [{"rule": "fill", "judged": "end", "text": "", "ok": passed, "t": None if passed else seconds, "detail": ""}]
    return {"seed": seed, "passed": passed, "rules_kept": int(passed), "broken": broken, "ended": "policy_finished", "error": "", "measured": {"dish_ml": 21.9, "sim_seconds": seconds}, "rules": rules, "robot": "panda", "wall_seconds": 3.1, "mujoco": "x"}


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


def test_a_new_result_file_carries_the_score_of_its_own_episodes(tmp_path):
    fresh = [report(1000 + index, index != 3, 21.5 + 0.02 * index) for index in range(10)]
    record = result_record("some_model_1000", fresh)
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


def test_the_stored_reference_files_carry_the_score_of_their_own_episodes():
    """The scripted reference's two result files (``scripts/reference_results.py``), and the numbers the README quotes from them."""
    paths = sorted(STORED.glob("*.json"))
    assert [path.name for path in paths] == ["camera_benches.json", "standard_bench.json"]
    for path in paths:
        stored = json.loads(path.read_text())
        score = time_score(stored["episodes"])
        assert stored["accepted"] == score["accepted"] and {key: stored[key] for key in RESULT_KEYS} == {key: score[key] for key in RESULT_KEYS}, path.name
        assert all(set(EPISODE_KEYS) <= set(kept) and len(kept["rules"]) == 14 for kept in stored["episodes"])
        assert "reads simulator state" in stored["policy"], "the file says that the reference is not a model"
    quoted = {path.stem: (stored["accepted"], len(stored["episodes"]), stored["bench_seconds"], stored["plates_per_hour"], stored["time_score"]) for path in paths for stored in [json.loads(path.read_text())]}
    assert quoted == {"standard_bench": (10, 10, 246.44, 146.08, 0.1623), "camera_benches": (4, 5, 123.22, 116.86, 0.1298)}
    readme = (REPO / "README.md").read_text()
    assert "| on the standard bench, which it was written for | 1000 to 1009 | 10 of 10 | 16.2% | 146.1 | 246.4 |" in readme
    assert "| on the camera loop's benches | 1000 to 1004 | 4 of 5 | 13.0% | 116.9 | 123.2 |" in readme


def test_the_readme_states_the_score_as_the_score_file_has_it():
    """The scoring section of the README repeats par, the standing time and the ceiling; they must be the ones in score.py."""
    readme = (REPO / "README.md").read_text()
    spec, most = ScoreSpec(), ceiling()
    assert "## Scoring: accepted plates per hour" in readme
    assert f"time_score      = min(1, plates_per_hour / {spec.par_plates_per_hour:g})" in readme and f"**Par is {spec.par_plates_per_hour:g} plates per hour**" in readme
    assert f"fixed {STANDING_SECONDS:g} s a poured plate must stand" in readme and f"more than {most['plates_per_hour']:g} plates per hour" in readme
    assert f"the ceiling is a time score of {most['time_score'] * 100:g}%" in readme
