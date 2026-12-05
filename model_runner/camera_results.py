"""Collect the camera-in, motion-out runs into result files: one JSON per judged run, and a table.

    python -m model_runner.camera_results --root ROOT --runs bench_runs/vision --out results/camera_loop \
        --bench-commit 3ec693c --score-commit 9f4d67e

ROOT is the folder ``vision_loop`` worked in: ROOT/NAME/episode.json is an episode's log and
ROOT/_results/NAME.json the benchmark's verdict, written when the episode was judged. An episode
without a verdict was never judged and is listed in ``void.json`` with the reason; it is not a result.
The time score is computed by ``wetlab_bench.score.time_score``, not here.

It writes ``OUT/per_run/NAME.json`` for every judged run, ``OUT/summary.json`` (one row per model and
camera kind), ``OUT/void.json`` and ``OUT/README.md``. ``tests/test_camera_results.py`` computes the
rows of the stored summary again from the stored per-run files.

A verdict is read in either form ``vision_loop`` has written it in: the rule report with the loop's
own fields beside it (the stored runs, made on the branch llm-bench), or the result record with the
time-score fields that ``vision_loop`` writes now (``wetlab_bench.score.result_record``).

The names in ``WHO``, the notes and the reasons below belong to the batch of runs that is stored in
``results/camera_loop``: a new batch adds its own.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

SESSION = "agent session: the model calls the bench command from its shell tool and opens each picture itself"
API = "API tool loop (model_runner/vision_api.py): function tools look, move, done and point; each picture is sent as an image"
WHO = {
    "fable": {"model": "claude-fable-5-2", "model_name": "Claude Fable 5.2", "harness": SESSION, "reasoning_setting": "session default"},
    "opus": {"model": "claude-opus-5-5", "model_name": "Claude Opus 5.5", "harness": SESSION, "reasoning_setting": "session default"},
    "astra": {"model": "openai/gpt-6.2-astra", "model_name": "GPT-6.2 Astra", "harness": API, "reasoning_setting": "high"},
}
WHO["astra2"] = WHO["astra3"] = WHO["astra"]
SENSORS = {"rgb": "colour", "rgbd": "colour and depth"}
BATCH_NOTES = {
    ("fable", "rgb"): ["The brief of this batch said 40 real minutes; the limit enforced was 60.", "The first look of this batch came from cameras that followed the dish; the cameras were fixed after that."],
}
STOPPED = {
    "opus": "stopped by the operator at about 25 real minutes, before the episode ended; never judged",
    "astra": "stopped by the operator before the episode ended, for lack of time and API credit; never judged",
    "astra2": "second launch after the billing error; stopped by the operator before the episode ended; never judged",
    "astra3": "third launch; stopped about two real minutes in, at the owner's request; never judged",
}
BILLING = "ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result"


def flat(verdict: dict) -> dict:
    """The verdict of one episode as one flat dict, whichever form it was written in."""
    if "episodes" not in verdict:  # written before the time score: the rule report with the loop's own fields beside it
        return verdict
    (episode,) = verdict["episodes"]
    return {**episode, "sim_seconds": episode["measured"]["sim_seconds"], **{key: verdict[key] for key in ("layout", "calls", "looks", "wall_minutes", "stopped_by_real_time_limit")}, **({"backdrop": verdict["backdrop"]} if verdict.get("backdrop") else {})}


def parse(name: str):
    match = re.fullmatch(r"([a-z0-9]+?)(_rgbd)?_(\d+)", name)
    return (match.group(1), "rgbd" if match.group(2) else "rgb", int(match.group(3))) if match and match.group(1) in WHO else None


def api_cost(runs: Path, name: str):
    """Dollars and tokens the gateway reported for an API episode, from its transcript; None for an agent session."""
    usd, out, turns = 0.0, 0, 0
    for path in runs.glob(f"*/{name}/transcript.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "usd" in row:
                usd += float(row["usd"])
                out += int((row.get("usage") or {}).get("output", 0))
                turns += 1
        return {"cost_usd": round(usd, 4), "output_tokens": out, "turns": turns}
    return {"cost_usd": None, "output_tokens": None, "turns": None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.camera_results", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True, help="where vision_api kept its transcripts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bench-commit", default="")
    parser.add_argument("--score-commit", default="")
    args = parser.parse_args(argv)
    from wetlab_bench.score import PAR_SOURCE, time_score

    root, runs, out = Path(args.root), Path(args.runs), Path(args.out)
    (out / "per_run").mkdir(parents=True, exist_ok=True)
    judged, void = [], []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        who = parse(folder.name)
        log_file = folder / "episode.json"
        if not who or not log_file.is_file():
            continue
        key, sensors, seed = who
        log = json.loads(log_file.read_text())["log"]
        moves = sum(1 for row in log if row["verb"] == "move")
        looks = sum(1 for row in log if row["verb"] == "look")
        base = {"run": folder.name, **WHO[key], "sensors": SENSORS[sensors], "seed": seed, "attempts_allowed": 1}
        verdict_file = root / "_results" / f"{folder.name}.json"
        if not verdict_file.is_file():
            reason = BILLING if (root / "_void" / f"{folder.name}.json").is_file() else STOPPED[key]
            void.append({**base, "motions": moves, "looks": looks, "simulated_seconds_reached": log[-1].get("t") if log else 0.0, "reason": reason})
            continue
        verdict = flat(json.loads(verdict_file.read_text()))
        record = {
            **base,
            "accepted": bool(verdict["passed"]),
            "rules_kept": verdict["rules_kept"],
            "rules_total": len(verdict["rules"]),
            "broken": [rule["rule"] for rule in verdict["rules"] if not rule["ok"]],
            "ended": verdict["ended"],
            "done_called_by": "model" if log and log[-1]["verb"] == "done" and not verdict.get("stopped_by_real_time_limit") else "runner",
            "sim_seconds": verdict["sim_seconds"],
            "motions": verdict["calls"],
            "looks": verdict["looks"],
            "real_minutes": verdict["wall_minutes"],
            "real_minute_limit": 60,
            "stopped_by_real_time_limit": verdict["stopped_by_real_time_limit"],
            **api_cost(runs, folder.name),
            "bench_commit": args.bench_commit,
            **({"backdrop": verdict["backdrop"]} if verdict.get("backdrop") else {}),
            "notes": BATCH_NOTES.get((key, sensors), []),
            "layout": verdict["layout"],
            "measured": verdict["measured"],
            "rules": [{"rule": rule["rule"], "ok": rule["ok"], "detail": rule.get("detail", "")} for rule in verdict["rules"]],
            "passed": bool(verdict["passed"]),
        }
        (out / "per_run" / f"{folder.name}.json").write_text(json.dumps(record, indent=1) + "\n")
        judged.append(record)

    groups: dict[tuple, list[dict]] = {}
    for record in judged:
        groups.setdefault((record["model_name"], record["sensors"]), []).append(record)
    summary = []
    for (model_name, sensors), group in groups.items():
        score = time_score(group)
        costs = [record["cost_usd"] for record in group]
        summary.append({
            "model": group[0]["model"], "model_name": model_name, "sensors": sensors, "harness": group[0]["harness"], "reasoning_setting": group[0]["reasoning_setting"],
            "plates": len(group), "plates_accepted": score["accepted"], "rules_kept_per_plate": [record["rules_kept"] for record in group],
            "seeds": [record["seed"] for record in group], **{key: score[key] for key in ("bench_seconds", "plates_per_hour", "time_score", "par_plates_per_hour", "standing_seconds")},
            "cost_usd": round(sum(costs), 4) if all(cost is not None for cost in costs) else None,
            "void_episodes": sum(1 for row in void if row["model_name"] == model_name and row["sensors"] == sensors),
        })
    summary.sort(key=lambda row: (-row["time_score"], -row["plates_accepted"] / row["plates"], row["model_name"], row["sensors"]))
    for row in void:  # models with nothing judged still get a row, so that the table does not hide them
        if not any(item["model_name"] == row["model_name"] and item["sensors"] == row["sensors"] for item in summary):
            summary.append({"model": row["model"], "model_name": row["model_name"], "sensors": row["sensors"], "harness": row["harness"], "reasoning_setting": row["reasoning_setting"], "plates": 0, "plates_accepted": 0, "rules_kept_per_plate": [], "seeds": [], "bench_seconds": 0.0, "plates_per_hour": None, "time_score": None, "cost_usd": None,
                            "void_episodes": sum(1 for item in void if item["model_name"] == row["model_name"] and item["sensors"] == row["sensors"])})
    results = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": "pour an agar plate with the two prebuilt arms from camera pictures (camera in, motion out)", "attempts_per_plate": 1,
               "bench_commit": args.bench_commit, "time_score_from": f"wetlab_bench/score.py at {args.score_commit}", "par": PAR_SOURCE, "brief_mentions_time": False, "summary": summary}
    (out / "summary.json").write_text(json.dumps(results, indent=1) + "\n")
    (out / "void.json").write_text(json.dumps(void, indent=1) + "\n")

    lines = ["# Camera in, motion out: every judged run", "", f"Generated {results['generated']} by `python -m model_runner.camera_results`.", ""]
    lines += ["The model gets no program and no object positions. It looks at camera pictures, commands a short motion and looks again, on a bench whose layout is shifted a little for each plate. One attempt per plate, at most 60 real minutes. A plate is accepted only if all 14 rules are kept.", ""]
    lines += ["| Model | Cameras | Reasoning | Plates accepted | Rules kept per plate | Time score | Plates per hour | Bench seconds | Dollars | Never judged |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary:
        if row["plates"]:
            lines.append(f"| {row['model_name']} | {row['sensors']} | {row['reasoning_setting']} | **{row['plates_accepted']} of {row['plates']}** | {', '.join(str(n) for n in row['rules_kept_per_plate'])} of 14 | {row['time_score'] * 100:.1f}% | {row['plates_per_hour']:.1f} | {row['bench_seconds']:.1f} | {'n/a' if row['cost_usd'] is None else '$%.2f' % row['cost_usd']} | {row['void_episodes']} |")
        else:
            lines.append(f"| {row['model_name']} | {row['sensors']} | {row['reasoning_setting']} | no judged plate | | | | | | {row['void_episodes']} |")
    lines += ["", "## Every judged run", "", "| Run | Model | Cameras | Plate | Verdict | Rules kept | Broken | Simulated s | Motions | Real min | Ended by |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for record in judged:
        lines.append(f"| `{record['run']}` | {record['model_name']} | {record['sensors']} | {record['seed']} | {'accepted' if record['accepted'] else 'rejected'} | {record['rules_kept']} of {record['rules_total']} | {', '.join(record['broken']) or 'none'} | {record['sim_seconds']:.2f} | {record['motions']} | {record['real_minutes']:.1f} | {record['done_called_by']} |")
    lines += ["", "## Never judged (void, not results)", "", "| Run | Model | Cameras | Plate | Motions made | Why |", "|---|---|---|---|---|---|"]
    for row in void:
        lines.append(f"| `{row['run']}` | {row['model_name']} | {row['sensors']} | {row['seed']} | {row['motions']} | {row['reason']} |")
    lines += ["", "## Read before quoting", "",
              "- One attempt per plate and at most five plates per row: these are small samples.",
              "- The time score is accepted plates per hour of bench time as a share of par (900 per hour), over all judged episodes of a row, rejected ones included. Each episode's simulated seconds include the 8 s a poured plate stands before it is judged. No brief here mentioned time.",
              "- The Claude models ran as agent sessions that call the bench command and open each picture themselves; GPT-6.2 Astra ran in an API tool loop that sends each picture as an image. The agent product's own loop and system prompt are part of the first, so the rows are not a like-for-like comparison. Reasoning settings are each lab's own names.",
              "- Agent sessions are not billed per token here, so they have no dollar figure.",
              "- " + " ".join(BATCH_NOTES[("fable", "rgb")]) + " (Claude Fable 5.2, colour cameras.)", ""]
    (out / "README.md").write_text("\n".join(lines))
    for row in summary:
        print(f"{row['model_name']} ({row['sensors']}): {row['plates_accepted']} of {row['plates']} accepted, time score {row['time_score']}, {row['void_episodes']} never judged")
    print(f"wrote {len(judged)} run files, void.json ({len(void)}), summary.json and README.md in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
