"""Turn the held-out results of model-written policies into one table.

    python scripts/summarize_models.py            # prints the table
    python scripts/summarize_models.py --write    # also writes results/models/RESULTS.md and time_scores.json

Reads ``results/models/runs.json`` (one entry per contestant run: who, which track, which version of
the brief, how many practice episodes it used, what it said its chances were, what the transcript
audit found) and, for each run, ``results/models/<track>/<name>.json`` as written by
``python -m wetlab_bench eval --held-out --json``.

The headline number of a run is its time score: accepted plates per hour of bench time as a fraction
of par, computed by ``wetlab_bench.score.time_score`` from the episodes of the result file. Result
files written before time was scored carry no such number and are not rewritten; the same function
is run on their episodes here, so old and new files are scored alike. Rows are sorted by time score.

Nothing here runs the simulator; to reproduce a row, run the policy in ``submissions/`` yourself.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from wetlab_bench.score import PAR_SOURCE, STANDING_SECONDS, ScoreSpec, ceiling, time_score  # noqa: E402 - needs the path above; imports no simulator

ROOT = REPO / "results" / "models"
# (track, wave, brief, title). ``wave`` in runs.json says which version of the brief a run was written
# from. Each track was first run in two waves, from two versions of the brief; neither said anything
# about time. From wave 3 on, the brief states the time score (wetlab_bench/brief.py, version "timed").
SECTIONS = (
    ("first_try", 1, "first", "First try, first brief (no practice episodes)"),
    ("first_try", 2, "corrected", "First try, corrected brief (no practice episodes)"),
    ("first_try", 3, "timed", "First try, timed brief (no practice episodes)"),
    ("practice", 1, "earliest", "With practice, earliest brief (up to 25 episodes)"),
    ("practice", 2, "corrected", "With practice, corrected brief (up to 25 episodes)"),
    ("practice", 3, "timed", "With practice, timed brief (up to 25 episodes)"),
)
TIMED_FROM_WAVE = 3
SCORE_KEYS = ("accepted", "episodes", "bench_seconds", "seconds_per_accepted_plate", "mean_seconds_of_accepted_episode", "plates_per_hour", "time_score")
NOT_ASKED = "Every policy in these tables was written before time was scored: the briefs they were written from asked for an accepted plate and said nothing about speed. Their time scores are a re-reading of runs already made, computed from the simulated seconds stored with each episode; nothing was run again and no result file was changed. They say how fast these policies happen to be, not how fast these models make a plate when asked to be quick."


def load(root: Path | None = None) -> list[dict]:
    root = Path(root or ROOT)
    runs = json.loads((root / "runs.json").read_text())
    for run in runs:
        path = root / run["track"] / f"{run['name']}.json"
        run["episodes"] = json.loads(path.read_text())["episodes"] if path.is_file() else None
    return runs


def row(run: dict, spec: ScoreSpec | None = None) -> dict:
    episodes = run["episodes"]
    if episodes is None:
        return {"accepted": None}
    broken = Counter(rule for episode in episodes for rule in episode["broken"])
    score = time_score(episodes, spec)
    return {
        **score,
        "of": len(episodes),
        "rules_kept": sum(episode["rules_kept"] for episode in episodes) / len(episodes),
        "rules": len(episodes[0]["rules"]),
        "broken": broken,
        "ended": Counter(episode["ended"] for episode in episodes),
    }


def pooled(runs: list[dict], spec: ScoreSpec | None = None) -> dict:
    """Several policies as one: every plate they made over every bench second they spent, through the same function."""
    return time_score([episode for run in runs for episode in run["episodes"]], spec)


def by_time_score(items: list, score=lambda item: item) -> list:
    """Highest time score first; equal scores (all the zeros, mostly) keep the order they came in; runs with no result go last."""

    def key(item) -> tuple:
        its = score(item)
        return (1, 0.0) if its.get("accepted") is None else (0, -its["time_score"])

    return sorted(items, key=key)


def percent(score: dict) -> str:
    return f"{score['time_score'] * 100:.1f}%"


def seconds(score: dict) -> str:
    """Bench seconds per accepted plate: all the time spent, rejected plates included, over the plates accepted."""
    return f"{score['bench_seconds'] / score['accepted']:.1f}" if score["accepted"] else "no plate"


def episode_seconds(score: dict) -> str:
    """Mean seconds of an accepted episode: how long making one accepted plate took, rejected plates left out."""
    return f"{score['mean_seconds_of_accepted_episode']:.1f}" if score["accepted"] else "no plate"


def sections(runs: list[dict]):
    for track, wave, brief, title in SECTIONS:
        chosen = [run for run in runs if run["track"] == track and run.get("wave", 1) == wave]
        if chosen:
            yield track, wave, brief, title, chosen


def model_rows(chosen: list[dict], spec: ScoreSpec | None = None) -> list[dict]:
    """One row per model over its scored policies in ``chosen``, highest pooled time score first."""
    by_model: dict[str, list] = {}
    for run in chosen:
        if run["episodes"] is not None:
            by_model.setdefault(run["model"], []).append(run)
    rows = []
    for model, its in by_model.items():
        each = [row(run, spec) for run in its]
        best = max(range(len(its)), key=lambda index: each[index]["time_score"])
        rows.append(
            {
                "model": model,
                "policies": len(its),
                "policies_with_every_plate_accepted": sum(r["accepted"] == r["of"] for r in each),
                **{key: value for key, value in pooled(its, spec).items() if key in SCORE_KEYS},
                "mean_time_score_of_policies": round(sum(r["time_score"] for r in each) / len(each), 4),
                "lowest_time_score_of_policies": min(r["time_score"] for r in each),
                "highest_time_score_of_policies": each[best]["time_score"],
                "fastest_policy": its[best]["name"] if each[best]["accepted"] else None,
            }
        )
    return by_time_score(rows)


def table(runs: list[dict], spec: ScoreSpec | None = None) -> str:
    lines = []
    for track, _wave, _brief, title, chosen in sections(runs):
        lines += [f"### {title}", ""]
        practice = track == "practice"
        lines.append("| Model | Run | Time score | Plates per hour | Plates accepted | Bench seconds per accepted plate | Mean seconds of an accepted episode | " + ("Practice episodes used | " if practice else "Its own estimate | ") + "Rules kept per plate | Rules broken (plates) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for run in by_time_score(chosen, lambda run: row(run, spec)):
            r = row(run, spec)
            if r["accepted"] is None:
                lines.append(f"| {run['model']} | {run['name']} | | | {run.get('note', 'no result')} | | | | | |")
                continue
            broken = ", ".join(f"`{rule}` ({count})" for rule, count in r["broken"].most_common()) or "none"
            if set(r["ended"]) - {"policy_finished"}:
                broken += "; ended by " + ", ".join(f"{how} ({count})" for how, count in r["ended"].items() if how != "policy_finished")
            extra = f"{run.get('practice_episodes', '')} (first accepted plate: episode {run.get('first_accepted_at_episode') or 'none'})" if practice else (f"{run['self_estimate']:.2f}" if run.get("self_estimate") is not None else "not given")
            lines.append(f"| {run['model']} | {run['name']} | **{percent(r)}** | {r['plates_per_hour']:.1f} | {r['accepted']} of {r['of']} | {seconds(r)} | {episode_seconds(r)} | {extra} | {r['rules_kept']:.1f} of {r['rules']} | {broken} |")
        scored = [(run, row(run, spec)) for run in chosen if run["episodes"] is not None]
        if scored:
            plates, accepted = sum(r["of"] for _, r in scored), sum(r["accepted"] for _, r in scored)
            whole = sum(r["accepted"] == r["of"] for _, r in scored)
            none = sum(r["accepted"] == 0 for _, r in scored)
            top_run, top = max(scored, key=lambda pair: pair[1]["time_score"])
            highest = f" Highest time score: {percent(top)} (`{top_run['name']}`, {top['plates_per_hour']:.1f} plates per hour)." if top["accepted"] else ""
            lines += ["", f"{len(scored)} policies, {plates} plates: {accepted} accepted. Every plate accepted: {whole} of the policies. None accepted: {none}.{highest}"]
            lines.append("")
            lines.append("| Model | Time score | Plates per hour | Plates accepted | Bench seconds per accepted plate | Policies | Policies with every plate accepted | Time score of its policies: mean (lowest to highest) |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for m in model_rows(chosen, spec):
                spread = f"{m['mean_time_score_of_policies'] * 100:.1f}% ({m['lowest_time_score_of_policies'] * 100:.1f}% to {m['highest_time_score_of_policies'] * 100:.1f}%)"
                lines.append(f"| {m['model']} | **{percent(m)}** | {m['plates_per_hour']:.1f} | {m['accepted']} of {m['episodes']} | {seconds(m)} | {m['policies']} | {m['policies_with_every_plate_accepted']} | {spread} |")
            everything = Counter()
            for _, r in scored:
                everything.update(r["broken"])
            if everything:
                lines += ["", "Rules broken, over all plates in this track: " + ", ".join(f"`{rule}` {count}" for rule, count in everything.most_common()) + "."]
        lines.append("")
    return "\n".join(lines)


def reference(root: Path | None = None, spec: ScoreSpec | None = None) -> dict | None:
    """The scripted reference on the bench as scored, from the episodes ``scripts/shift_models.py`` stored, through the same function."""
    path = Path(root or ROOT) / "shifted.json"
    if not path.is_file():
        return None
    episodes = [episode for episode in json.loads(path.read_text())["episodes"] if episode["who"] == "reference" and episode["shift"] == "as_scored"]
    if not episodes:
        return None
    return {"seeds": sorted(episode["seed"] for episode in episodes), **{key: value for key, value in time_score(episodes, spec).items() if key in SCORE_KEYS}}


def data(runs: list[dict], root: Path | None = None, spec: ScoreSpec | None = None) -> dict:
    """The time scores as plain data, for charts: one row per run, one per model and table, one per model and track."""
    spec = spec or ScoreSpec()
    keep = lambda score: {key: score[key] for key in SCORE_KEYS}  # noqa: E731
    rows, models, tracks = [], [], []
    for track, wave, brief, _title, chosen in sections(runs):
        for run in chosen:
            if run["episodes"] is not None:
                rows.append({"model": run["model"], "track": track, "brief": brief, "brief_scored_time": wave >= TIMED_FROM_WAVE, "run": run["name"], **keep(row(run, spec))})
        models += [{"model": m["model"], "track": track, "brief": brief, "brief_scored_time": wave >= TIMED_FROM_WAVE, **{key: value for key, value in m.items() if key != "model"}} for m in model_rows(chosen, spec)]
    for track in dict.fromkeys(section[0] for section in SECTIONS):  # the same again with a track's briefs taken together
        parts = [(brief, chosen) for its_track, _wave, brief, _title, chosen in sections(runs) if its_track == track]
        for m in model_rows([run for _brief, chosen in parts for run in chosen], spec):
            briefs = [brief for brief, chosen in parts if any(run["model"] == m["model"] and run["episodes"] is not None for run in chosen)]
            tracks.append({"model": m["model"], "track": track, "briefs": briefs, **{key: value for key, value in m.items() if key != "model"}})
    return {
        "generated_by": "python scripts/summarize_models.py --write",
        "plates_per_hour": "3600 * accepted / bench_seconds; bench_seconds adds up sim_seconds over all of a run's held-out episodes, rejected plates included",
        "time_score": "min(1, plates_per_hour / par_plates_per_hour); 0 when no plate was accepted",
        "seconds_per_accepted_plate": "bench_seconds / accepted, so the time spent on rejected plates is in it; null when no plate was accepted",
        "mean_seconds_of_accepted_episode": "mean sim_seconds of the accepted episodes alone; null when no plate was accepted",
        "par_plates_per_hour": float(spec.par_plates_per_hour),
        "par_source": PAR_SOURCE,
        "standing_seconds": STANDING_SECONDS,
        "standing": "every episode's sim_seconds include the fixed time a poured plate must stand before it is judged, so no run can exceed the ceiling",
        "ceiling": {key: ceiling(spec)[key] for key in ("plates_per_hour", "time_score")},
        "note": NOT_ASKED if not any(r["brief_scored_time"] for r in rows) else "Rows with brief_scored_time false were written before time was scored: their briefs asked for an accepted plate and said nothing about speed, and their time scores are a re-reading of runs already made.",
        "models_pool": "a model's row pools all of its policies in that group: every plate accepted over every bench second, through the same function; mean, lowest and highest are over its policies' own time scores",
        "scripted_reference": reference(root, spec),
        "runs": rows,
        "models": models,
        "models_by_track": tracks,
    }


def head(runs: list[dict], root: Path | None = None, spec: ScoreSpec | None = None) -> str:
    """The top of RESULTS.md: what the numbers are, in plain words."""
    spec = spec or ScoreSpec()
    scored = [run for run in runs if run["episodes"] is not None]
    rules = len(scored[0]["episodes"][0]["rules"]) if scored else 14
    most = ceiling(spec)
    untimed = [run for run in scored if run.get("wave", 1) < TIMED_FROM_WAVE]
    lines = [
        "# Model-written policies on the held-out seeds",
        "",
        "Generated by `python scripts/summarize_models.py --write` from the files in this folder. How the runs were made, and what they do not show, is in [`submissions/README.md`](../../submissions/README.md). The time scores as data, for charts, are in [`time_scores.json`](time_scores.json).",
        "",
        "## How a policy is scored",
        "",
        "The headline number of a policy is its **time score**: accepted plates per hour of bench time, as a percentage of par.",
        "",
        f"- A plate is accepted when all {rules} rules hold. The rules are as they were: they decide whether a plate counts.",
        "- Plates per hour = 3600 x plates accepted / bench seconds. Bench seconds are the simulated seconds of all of a policy's held-out episodes added up, the rejected plates too: time spent on a rejected plate is still spent.",
        f"- Time score = plates per hour / {spec.par_plates_per_hour:g}, and never more than 100%. No plate accepted gives 0, however fast.",
        f"- **The clock includes the fixed {STANDING_SECONDS:g} s a poured plate must stand before it is judged.** An episode's seconds run from its start to the judging of the plate, and the stand is the same for every policy. So no policy can make more than {most['plates_per_hour']:g} plates per hour on this track, a time score of {most['time_score'] * 100:g}%: that, not 100%, is the ceiling.",
        f"- Par is {spec.par_plates_per_hour:g} plates per hour: {PAR_SOURCE} Par is one number, `ScoreSpec.par_plates_per_hour` in [`wetlab_bench/score.py`](../../wetlab_bench/score.py).",
        "- Two columns of seconds. **Bench seconds per accepted plate** = bench seconds / plates accepted: all the time spent, rejected plates included, for each plate that counted (3600 over it is plates per hour). **Mean seconds of an accepted episode** is how long making one accepted plate took, rejected plates left out. They differ only where some plates were rejected.",
        "- A model's row pools all of its policies in that table through the same function: every plate they had accepted over every bench second they spent. The mean and the spread of its policies' own time scores stand next to it.",
        "- Rows are sorted by time score, highest first. Plates accepted keeps its own column.",
        "",
    ]
    if untimed:
        lines += [("**" + NOT_ASKED + "**") if len(untimed) == len(scored) else f"**{len(untimed)} of the {len(scored)} policies here were written before time was scored** (every table but those headed \"timed brief\"): their briefs asked for an accepted plate and said nothing about speed, and their time scores are a re-reading of runs already made, computed from the simulated seconds stored with each episode.", ""]
    ref = reference(root, spec)
    if ref is not None:
        lines += [f"For comparison, the scripted reference on the bench as scored (seeds {', '.join(map(str, ref['seeds']))}, episodes stored in [`shifted.json`](shifted.json)): {ref['accepted']} of {ref['episodes']} plates accepted, {seconds(ref)} bench seconds per accepted plate, {ref['plates_per_hour']:.1f} plates per hour, time score {percent(ref)}. It was not written for speed either.", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    runs = load()
    text = table(runs)
    print(text)
    if args.write:
        (ROOT / "RESULTS.md").write_text(head(runs) + text)
        (ROOT / "time_scores.json").write_text(json.dumps(data(runs), indent=1) + "\n")


if __name__ == "__main__":
    main()
