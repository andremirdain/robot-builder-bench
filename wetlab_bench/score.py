"""The time score: accepted plates per hour of bench time, against a commercial plate pourer.

The 14 rules (``wetlab_bench/rules.py``) decide whether a plate counts; they are not touched here.
This file says what a program's plates are worth once time is counted:

    plates_per_hour = 3600 * accepted_plates / total_bench_seconds
    time_score      = min(1, plates_per_hour / par_plates_per_hour)

``total_bench_seconds`` adds up the simulated seconds of every episode the program ran, accepted or
not: time spent on a rejected plate is still spent. No plate accepted gives 0.

The clock of an episode (``measured["sim_seconds"]``) runs from its start to the judging of the
plate, so it includes the ``STANDING_SECONDS`` a poured plate must stand before it is judged. That
part is the same for every program and no program can shorten it: the most anything can score is
``ceiling()``, 3600 / 8 = 450 plates per hour, half of par. Result files record the standing time
they were made with, so the clock can be read differently later without running anything again.
(One kind of episode has no stand: one the simulator stops as unstable is judged at once. None of
the stored episodes ended that way.)

Par lives in ``ScoreSpec`` and the standing time in ``STANDING_SECONDS``. Change one here and the
benchmark changes with it: the harness, the brief, the result files and the tables all read them
from this file.

``time_score(episodes)`` is the one function that computes the score. The camera loop
(``model_runner/vision_loop.py``) writes every experiment's result through ``result_record``, and
``model_runner/camera_results.py`` calls ``time_score`` on the judged runs of each model. ``python -m
wetlab_bench eval --json`` calls it when it writes a result file, and ``scripts/summarize_models.py``
calls it on the episodes of every stored result file, so a file written before time was scored gets
the same numbers as one written today. This file imports nothing heavy: no simulator is needed to score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# How long a poured plate stands, arms still, before it is judged (molten agar goes on spreading for a
# few seconds). The harness runs every episode with this number (``wetlab_bench.policy.STAND_S`` is
# this constant), and it is inside every episode's ``sim_seconds``.
STANDING_SECONDS = 8.0


@dataclass(frozen=True)
class ScoreSpec:
    # [vendor-rated] Par is the rating of the Systec Mediafill, "up to 900 Petri dishes per hour" (read on
    # the vendor page, which ties the figure to no dish size or fill volume). Vendor-rated throughput of
    # commercial plate pourers ranges from about 450 to 900 plates per hour: Systec Mediafill up to 900
    # (read on the vendor page); Teknolabo MiniPetri up to 450 (read on the spec page); bioMerieux APS ONE
    # reported at 650 standard and 800 with its turbo kit in the current brochure, 850 at 18 mL in a 2015
    # brochure (reported second-hand, not opened by us). These are marketing ratings of dedicated
    # machines, not measurements.
    par_plates_per_hour: float = 900.0


# Where par comes from, in words: for the tables and the README of the results.
PAR_SOURCE = (
    "the rating of the Systec Mediafill, up to 900 Petri dishes per hour (read on the vendor page, which ties the figure to no dish size or fill volume). "
    "Vendor-rated throughput of commercial plate pourers ranges from about 450 to 900 plates per hour: Systec Mediafill up to 900 (read on the vendor page); "
    "Teknolabo MiniPetri up to 450 (read on the spec page); bioMerieux APS ONE reported at 650 standard and 800 with its turbo kit in the current brochure, "
    "850 at 18 mL in a 2015 brochure (reported second-hand, not opened by us). These are marketing ratings of dedicated machines, not measurements."
)
# The same in one sentence, for the brief.
PAR_IN_SHORT = "the vendor rating of a commercial plate-pouring machine (Systec Mediafill, up to 900 Petri dishes per hour). It is a marketing rating of a dedicated machine, not a measurement"

# What a result file carries at its top level, next to ``accepted`` and ``episodes``.
RESULT_KEYS = ("bench_seconds", "plates_per_hour", "time_score", "par_plates_per_hour", "standing_seconds")
# What a result file keeps of each episode's report.
EPISODE_KEYS = ("seed", "passed", "rules_kept", "broken", "ended", "error", "measured", "rules")


def time_score(episodes, spec: ScoreSpec | None = None) -> dict:
    """Score one program over its episodes.

    ``episodes`` are episode records as ``run_policy`` returns them and as a result file stores them:
    each has ``passed`` (all rules kept) and ``measured["sim_seconds"]`` (how long the episode took
    on the bench, from its start to the judging of the plate, standing time included). Nothing else
    is read.

    Returns ``accepted``, ``episodes``, ``bench_seconds`` (all episodes, rejected ones included),
    ``seconds_per_accepted_plate`` (bench seconds over accepted plates, so the time spent on
    rejected plates is in it; None when no plate was accepted), ``mean_seconds_of_accepted_episode``
    (how long an accepted episode took on average, rejected ones left out; None likewise),
    ``plates_per_hour``, ``time_score`` (0 to 1), ``par_plates_per_hour`` and ``standing_seconds``
    (the fixed part of every episode's clock). Seconds and plates per hour are rounded to 0.01 and
    the time score to 0.0001, so that a stored number and a recomputed one are the same number.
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
    accepted_seconds = math.fsum(took for episode, took in zip(episodes, seconds) if episode["passed"])
    bench_seconds = round(math.fsum(seconds), 2)
    if accepted and not bench_seconds > 0:
        raise ValueError("plates were accepted in no bench time at all")
    per_hour = 3600.0 * accepted / bench_seconds if accepted else 0.0
    return {
        "accepted": accepted,
        "episodes": len(episodes),
        "bench_seconds": bench_seconds,
        "seconds_per_accepted_plate": round(bench_seconds / accepted, 2) if accepted else None,
        "mean_seconds_of_accepted_episode": round(accepted_seconds / accepted, 2) if accepted else None,
        "plates_per_hour": round(per_hour, 2),
        "time_score": round(min(1.0, per_hour / spec.par_plates_per_hour), 4),
        "par_plates_per_hour": float(spec.par_plates_per_hour),
        "standing_seconds": STANDING_SECONDS,
    }


def ceiling(spec: ScoreSpec | None = None) -> dict:
    """The most any program can score: every plate accepted, and none taking any time but its stand."""
    return time_score([{"passed": True, "measured": {"sim_seconds": STANDING_SECONDS}}], spec)


def result_record(policy: str, reports, spec: ScoreSpec | None = None) -> dict:
    """What ``eval --json`` writes for one program: its episodes, and the score ``time_score`` gives them."""
    episodes = [{key: report[key] for key in EPISODE_KEYS} for report in reports]
    score = time_score(episodes, spec)
    return {"policy": policy, "accepted": score["accepted"], **{key: score[key] for key in RESULT_KEYS}, "episodes": episodes}


def in_words(score: dict) -> str:
    """One line for the console."""
    return f"time score {score['time_score'] * 100:.1f}% of par: {score['plates_per_hour']:.1f} accepted plates per hour over {score['bench_seconds']:.1f} s of bench time (par is {score['par_plates_per_hour']:g} per hour)"


__all__ = ["EPISODE_KEYS", "PAR_IN_SHORT", "PAR_SOURCE", "RESULT_KEYS", "STANDING_SECONDS", "ScoreSpec", "ceiling", "in_words", "result_record", "time_score"]
