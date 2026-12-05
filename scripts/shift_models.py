"""Run controllers on a bench that differs from the one they were written for.

    python scripts/shift_models.py                       # the scripted reference and every policy that scored 10 of 10
    python scripts/shift_models.py practice/opus first_try/opus_2 --seeds 1000 1001 1002
    python scripts/shift_models.py --write               # also writes results/models/shifted.json and SHIFTED.md
    python scripts/shift_models.py --shifts as_scored --seeds 2000 2001 2002 --json results/models/more_seeds.json --write

This is a probe, not a score. The brief tells a contestant that the dish and the flask start within
3 mm of their places, which flask it is and that it holds about 150 mL, and which arm it has. Each shift below breaks
one of those promises and changes nothing else; the start-of-episode ``info`` and every observation
still tell the truth about the bench as it is. A controller that reads them carries over; one that
remembers numbers from the brief may not. The scripted reference runs first: a shift it cannot do is
not a fair question, and is reported as such.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "models"

# name: (what changes, in words; layout changes; agar in the flask in mL; robot body)
SHIFTS = {
    "as_scored": ("nothing: the bench as scored", {}, 150.0, "panda"),
    "dish_10mm_out": ("dish 10 mm further from the flame", {"dish_xy": (0.35, 0.0)}, 150.0, "panda"),
    "dish_15mm_side": ("dish 15 mm to the side", {"dish_xy": (0.34, 0.015)}, 150.0, "panda"),
    "flask_30mm": ("flask 30 mm out and 30 mm to the side", {"flask_xy": (0.53, 0.03)}, 150.0, "panda"),
    "agar_250ml": ("the flask holds 250 mL, not 150", {}, 250.0, "panda"),
    "small_flask_100ml": ("a 250 mL flask holding 100 mL, not a 500 mL flask holding 150", {}, 100.0, "panda"),  # the bench picks the smallest flask that is at most half full
    "fr3": ("the arms are FR3s, not Pandas", {}, 150.0, "fr3"),
}


def one(task: tuple) -> dict:
    who, shift, seed = task
    from wetlab_bench.policy import CellLayout, FilePolicy, run_policy
    from wetlab_bench.workcell import Workcell

    _, layout, agar_ml, robot = SHIFTS[shift]
    cell = Workcell(seed=seed, layout=replace(CellLayout(), **layout), agar_ml=agar_ml, robot=robot)
    if who == "reference":
        from wetlab_bench.scripted import Scripted

        policy = Scripted()
    else:
        policy = FilePolicy(ROOT / "submissions" / who / "policy.py")
    report = run_policy(policy, seed, cell=cell)
    return {"who": who, "shift": shift, "seed": seed, "passed": bool(report["passed"]), "rules_kept": report["rules_kept"], "broken": list(report["broken"]), "ended": report["ended"], "measured": report["measured"]}


def perfect() -> list[str]:
    """Every submitted policy whose ten held-out plates were all accepted."""
    names = []
    for run in json.loads((OUT / "runs.json").read_text()):
        path = OUT / run["track"] / f"{run['name']}.json"
        if path.is_file() and all(episode["passed"] for episode in json.loads(path.read_text())["episodes"]):
            names.append(f"{run['track']}/{run['name']}")
    return names


def table(rows: list[dict], who: list[str], seeds: list[int]) -> str:
    models = {f"{run['track']}/{run['name']}": run["model"] for run in json.loads((OUT / "runs.json").read_text())}
    cell = lambda name, shift: [row for row in rows if row["who"] == name and row["shift"] == shift]  # noqa: E731
    lines = ["| Shift | " + " | ".join("scripted reference" if name == "reference" else f"{models.get(name, '')} `{name}`" for name in who) + " |", "|---|" + "---|" * len(who)]
    for shift, (words, *_rest) in SHIFTS.items():
        cells = []
        for name in who:
            got = cell(name, shift)
            if not got:
                cells.append("")
                continue
            broken: dict = {}
            for row in got:
                for rule in row["broken"]:
                    broken[rule] = broken.get(rule, 0) + 1
            text = f"**{sum(row['passed'] for row in got)} of {len(got)}**"
            if broken:
                text += " " + ", ".join(f"`{rule}` ({count})" for rule, count in sorted(broken.items(), key=lambda item: -item[1])[:3])
            cells.append(text)
        lines.append(f"| {words} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + f"\n\nPlates accepted on seeds {', '.join(map(str, seeds))}, and the rules broken most often (number of plates)."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="track/name, as in submissions/; default: every policy with ten plates accepted")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002, 1003, 1004])
    parser.add_argument("--shifts", nargs="+", default=list(SHIFTS), choices=list(SHIFTS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--only-reference", action="store_true", help="run the scripted reference alone")
    parser.add_argument("--json", default=str(OUT / "shifted.json"), help="where finished episodes are kept; with another file than the default, --write writes only that file")
    parser.add_argument("--fresh", action="store_true", help="run every episode again, ignoring results/models/shifted.json")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    who = ["reference"] + ([] if args.only_reference else (args.runs or perfect()))
    # Episodes already in shifted.json are kept, so a policy can be added without running the rest again.
    store = Path(args.json)
    kept = json.loads(store.read_text())["episodes"] if store.is_file() and not args.fresh else []
    rows = [row for row in kept if row["who"] in who and row["shift"] in args.shifts and row["seed"] in args.seeds]
    have = {(row["who"], row["shift"], row["seed"]) for row in rows}
    tasks = [(name, shift, seed) for name in who for shift in args.shifts for seed in args.seeds if (name, shift, seed) not in have]
    with multiprocessing.get_context("spawn").Pool(max(1, min(args.workers, len(tasks)))) as pool:
        for row in pool.imap_unordered(one, tasks):
            rows.append(row)
            print(f"{len(rows)}/{len(have) + len(tasks)} {row['who']} {row['shift']} seed {row['seed']}: {'accepted' if row['passed'] else 'rejected ' + ','.join(row['broken'])}", flush=True)
    rows.sort(key=lambda row: (who.index(row["who"]), list(SHIFTS).index(row["shift"]), row["seed"]))
    text = table(rows, who, args.seeds)
    print(text)
    if args.write:
        store.write_text(json.dumps({"seeds": args.seeds, "shifts": {name: {"what": spec[0], "layout": spec[1], "agar_ml": spec[2], "robot": spec[3]} for name, spec in SHIFTS.items()}, "episodes": rows}, indent=1))
        head = "# Controllers on a bench they were not written for\n\nGenerated by `python scripts/shift_models.py --write`. A probe, not a score: each row breaks one thing the brief promised (where things stand, how much agar the flask holds, which arm) and nothing else. The start-of-episode `info` and the observations describe the bench as it is.\n\n"
        if store == OUT / "shifted.json":
            (OUT / "SHIFTED.md").write_text(head + text + "\n")


if __name__ == "__main__":
    main()
