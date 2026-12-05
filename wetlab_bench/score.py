"""The time score: accepted plates per hour of bench time, against a commercial plate pourer.

The 14 rules (``wetlab_bench/rules.py``) decide whether a plate counts; they are not touched here.
This file says what a program's plates are worth once time is counted:

    plates_per_hour = 3600 * accepted_plates / total_bench_seconds
    time_score      = min(1, plates_per_hour / par_plates_per_hour)

``total_bench_seconds`` adds up the simulated seconds of every episode the program ran, accepted or
not: time spent on a rejected plate is still spent. No plate accepted gives 0.

Every number lives in ``ScoreSpec``. Change one there and the benchmark changes with it: the brief,
the result files and the tables all read it from here.

``time_score(episodes)`` is the one function that computes the score. ``python -m wetlab_bench eval
--json`` calls it when it writes a result file, and ``scripts/summarize_models.py`` calls it on the
episodes of every stored result file, so a file written before time was scored gets the same numbers
as one written today. This file imports nothing heavy: no simulator is needed to score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreSpec:
    # [vendor-rated] throughput of a commercial plate-pouring machine for 90 mm dishes:
    # Systec Mediafill 900 per hour; bioMerieux APS ONE with its turbo kit 850 per hour at 18 mL;
    # Teknolabo MiniPetri 450 to 550 per hour.
    par_plates_per_hour: float = 900.0


# The same source in words, for the brief, the tables and the README of the results.
PAR_SOURCE = "the rated throughput of a commercial plate-pouring machine for 90 mm dishes (vendor-rated figures: Systec Mediafill 900 per hour; bioMerieux APS ONE with its turbo kit 850 per hour at 18 mL; Teknolabo MiniPetri 450 to 550 per hour)"

# What a result file carries at its top level, next to ``accepted`` and ``episodes``.
RESULT_KEYS = ("bench_seconds", "plates_per_hour", "time_score", "par_plates_per_hour")
# What a result file keeps of each episode's report.
EPISODE_KEYS = ("seed", "passed", "rules_kept", "broken", "ended", "error", "measured", "rules")


def time_score(episodes, spec: ScoreSpec | None = None) -> dict:
    """Score one program over its episodes.

    ``episodes`` are episode records as ``run_policy`` returns them and as a result file stores them:
    each has ``passed`` (all rules kept) and ``measured["sim_seconds"]`` (how long the episode took
    on the bench, from its start to the judging of the plate). Nothing else is read.

    Returns ``accepted``, ``episodes``, ``bench_seconds`` (all episodes, rejected ones included),
    ``seconds_per_accepted_plate`` (bench seconds over accepted plates; None when no plate was
    accepted), ``plates_per_hour``, ``time_score`` (0 to 1) and ``par_plates_per_hour``. Seconds and
    plates per hour are rounded to 0.01 and the time score to 0.0001, so that a stored number and a
    recomputed one are the same number.
    """
    spec = spec or ScoreSpec()
    if not spec.par_plates_per_hour > 0:
        raise ValueError("par_plates_per_hour must be positive")
    episodes = list(episodes)
    seconds = []
    for episode in episodes:
        try:
            took = float(episode["measured"]["sim_seconds"])
        except (KeyError, TypeError, ValueError) as problem:
            raise ValueError("an episode has no measured sim_seconds, so its time cannot be scored") from problem
        if not math.isfinite(took) or took < 0:
            raise ValueError(f"an episode took {took} s; bench time must be a finite number that is not negative")
        seconds.append(took)
    accepted = sum(1 for episode in episodes if episode["passed"])
    bench_seconds = round(math.fsum(seconds), 2)
    if accepted and not bench_seconds > 0:
        raise ValueError("plates were accepted in no bench time at all")
    per_hour = 3600.0 * accepted / bench_seconds if accepted else 0.0
    return {
        "accepted": accepted,
        "episodes": len(episodes),
        "bench_seconds": bench_seconds,
        "seconds_per_accepted_plate": round(bench_seconds / accepted, 2) if accepted else None,
        "plates_per_hour": round(per_hour, 2),
        "time_score": round(min(1.0, per_hour / spec.par_plates_per_hour), 4),
        "par_plates_per_hour": float(spec.par_plates_per_hour),
    }


def result_record(policy: str, reports, spec: ScoreSpec | None = None) -> dict:
    """What ``eval --json`` writes for one program: its episodes, and the score ``time_score`` gives them."""
    episodes = [{key: report[key] for key in EPISODE_KEYS} for report in reports]
    score = time_score(episodes, spec)
    return {"policy": policy, "accepted": score["accepted"], **{key: score[key] for key in RESULT_KEYS}, "episodes": episodes}


def in_words(score: dict) -> str:
    """One line for the console."""
    return f"time score {score['time_score'] * 100:.1f}% of par: {score['plates_per_hour']:.1f} accepted plates per hour over {score['bench_seconds']:.1f} s of bench time (par is {score['par_plates_per_hour']:g} per hour)"


__all__ = ["EPISODE_KEYS", "PAR_SOURCE", "RESULT_KEYS", "ScoreSpec", "in_words", "result_record", "time_score"]
