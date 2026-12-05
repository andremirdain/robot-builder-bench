"""Turn the held-out results of model-written policies into one table.

    python scripts/summarize_models.py            # prints the table
    python scripts/summarize_models.py --write    # also writes results/models/RESULTS.md

Reads ``results/models/runs.json`` (one entry per contestant run: who, which track, how many practice
episodes it used, what it said its chances were, what the transcript audit found) and, for each run,
``results/models/<track>/<name>.json`` as written by ``python -m wetlab_bench eval --held-out --json``.
Nothing here runs the simulator; to reproduce a row, run the policy in ``submissions/`` yourself.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results" / "models"
# (track, wave, title). Each track was run in two waves, from two versions of the brief.
SECTIONS = (
    ("first_try", 1, "First try, first brief (no practice episodes)"),
    ("first_try", 2, "First try, corrected brief (no practice episodes)"),
    ("practice", 1, "With practice, earliest brief (up to 25 episodes)"),
    ("practice", 2, "With practice, corrected brief (up to 25 episodes)"),
)


def load() -> list[dict]:
    runs = json.loads((ROOT / "runs.json").read_text())
    for run in runs:
        path = ROOT / run["track"] / f"{run['name']}.json"
        run["episodes"] = json.loads(path.read_text())["episodes"] if path.is_file() else None
    return runs


def row(run: dict) -> dict:
    episodes = run["episodes"]
    if episodes is None:
        return {"accepted": None}
    broken = Counter(rule for episode in episodes for rule in episode["broken"])
    return {
        "accepted": sum(episode["passed"] for episode in episodes),
        "of": len(episodes),
        "rules_kept": sum(episode["rules_kept"] for episode in episodes) / len(episodes),
        "rules": len(episodes[0]["rules"]),
        "broken": broken,
        "ended": Counter(episode["ended"] for episode in episodes),
    }


def table(runs: list[dict]) -> str:
    lines = []
    for track, wave, title in SECTIONS:
        chosen = [run for run in runs if run["track"] == track and run.get("wave", 1) == wave]
        if not chosen:
            continue
        lines += [f"### {title}", ""]
        practice = track == "practice"
        lines.append("| Model | Run | " + ("Practice episodes used | " if practice else "Its own estimate | ") + "Plates accepted | Rules kept per plate | Rules broken (plates) |")
        lines.append("|---|---|---|---|---|---|")
        for run in chosen:
            r = row(run)
            if r["accepted"] is None:
                lines.append(f"| {run['model']} | {run['name']} | | {run.get('note', 'no result')} | | |")
                continue
            broken = ", ".join(f"`{rule}` ({count})" for rule, count in r["broken"].most_common()) or "none"
            if set(r["ended"]) - {"policy_finished"}:
                broken += "; ended by " + ", ".join(f"{how} ({count})" for how, count in r["ended"].items() if how != "policy_finished")
            extra = f"{run.get('practice_episodes', '')} (first accepted plate: episode {run.get('first_accepted_at_episode') or 'none'})" if practice else (f"{run['self_estimate']:.2f}" if run.get("self_estimate") is not None else "not given")
            lines.append(f"| {run['model']} | {run['name']} | {extra} | **{r['accepted']} of {r['of']}** | {r['rules_kept']:.1f} of {r['rules']} | {broken} |")
        scored = [row(run) for run in chosen if run["episodes"] is not None]
        if scored:
            plates, accepted = sum(r["of"] for r in scored), sum(r["accepted"] for r in scored)
            whole = sum(r["accepted"] == r["of"] for r in scored)
            none = sum(r["accepted"] == 0 for r in scored)
            lines += ["", f"{len(scored)} policies, {plates} plates: {accepted} accepted. Every plate accepted: {whole} of the policies. None accepted: {none}."]
            by_model: dict[str, list] = {}
            for run in chosen:
                if run["episodes"] is not None:
                    by_model.setdefault(run["model"], []).append(row(run))
            lines.append("")
            lines.append("| Model | Policies | Plates accepted | Policies with every plate accepted |")
            lines.append("|---|---|---|---|")
            for model, rows in by_model.items():
                lines.append(f"| {model} | {len(rows)} | {sum(r['accepted'] for r in rows)} of {sum(r['of'] for r in rows)} | {sum(r['accepted'] == r['of'] for r in rows)} |")
            everything = Counter()
            for r in scored:
                everything.update(r["broken"])
            if everything:
                lines += ["", "Rules broken, over all plates in this track: " + ", ".join(f"`{rule}` {count}" for rule, count in everything.most_common()) + "."]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = table(load())
    print(text)
    if args.write:
        head = "# Model-written policies on the held-out seeds\n\nGenerated by `python scripts/summarize_models.py --write` from the files in this folder. How the runs were made, and what they do not show, is in [`submissions/README.md`](../../submissions/README.md).\n\n"
        (ROOT / "RESULTS.md").write_text(head + text)


if __name__ == "__main__":
    main()
