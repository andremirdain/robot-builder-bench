"""Film policies written by models on one held-out seed.

    python scripts/film_models.py first_try/opus_1 first_try/sonnet_3 practice/fable
    python scripts/film_models.py practice/opus@agar_250ml      # on a bench from scripts/shift_models.py

Writes ``media/model_<track>_<name>.mp4`` and ``.jpg`` for each, then ``media/models_reel.mp4`` (the
clips end to end) and ``media/models.jpg`` (one still each); ``--sheet NAME`` writes ``NAME_reel.mp4``
and ``NAME.jpg`` instead. The title on screen comes from ``results/models/runs.json``. The checklist
and the banner are the same as in the scripted clips; a changed bench is named on screen throughout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACK_WORDS = {"first_try": "first try", "practice": "after practice"}
# What stays on screen when the bench is not the standard one (short: it shares a line with the checklist and the inset).
CHANGED = {
    "dish_10mm_out": "dish 10 mm further out",
    "dish_15mm_side": "dish 15 mm to the side",
    "flask_30mm": "flask moved 30 mm",
    "agar_250ml": "250 mL in the flask, not 150",
    "small_flask_100ml": "a 250 mL flask holding 100 mL",
    "fr3": "FR3 arms, not Pandas",
}


def main() -> None:
    from wetlab_bench.policy import FilePolicy, run_policy
    from wetlab_bench.video import Film, contact_sheet, join

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="track/name, as in submissions/")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", default=str(ROOT / "media"))
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--keep", action="store_true", help="do not film a run whose clip is already there")
    parser.add_argument("--sheet", default="models", help="name of the reel and the contact sheet (default: models)")
    args = parser.parse_args()
    known = {(run["track"], run["name"]): run for run in json.loads((ROOT / "results" / "models" / "runs.json").read_text())}
    out = Path(args.out)
    clips, stills = [], []
    for item in args.runs:
        item, _, shift = item.partition("@")
        track, name = item.split("/")
        model = known[(track, name)]["model"]
        stem = out / (f"model_{track}_{name}" + (f"_{shift}" if shift else ""))
        if args.keep and stem.with_suffix(".mp4").is_file() and stem.with_suffix(".jpg").is_file():
            clips.append(stem.with_suffix(".mp4"))
            stills.append(stem.with_suffix(".jpg"))
            continue
        cell, where, note = None, "", ""
        if shift:  # the same policy on a bench that is not the one it was written for
            from dataclasses import replace

            from shift_models import SHIFTS
            from wetlab_bench.policy import CellLayout
            from wetlab_bench.workcell import Workcell

            words, layout, agar_ml, robot = SHIFTS[shift]
            cell, where, note = Workcell(seed=args.seed, layout=replace(CellLayout(), **layout), agar_ml=agar_ml, robot=robot), f"; changed: {words}", f"bench changed: {CHANGED[shift]}"
        film = Film(stem.with_suffix(".mp4"), f"{model.replace('Claude ', '')}: {TRACK_WORDS[track]}", f"controller written by {model}; held-out seed {args.seed}{where}", note=note)
        report = run_policy(FilePolicy(ROOT / "submissions" / track / name / "policy.py"), args.seed, cell=cell, recorder=film)
        film.verdict(report)
        stills.append(film.still(stem.with_suffix(".jpg"), width=960))
        film.close()
        clips.append(stem.with_suffix(".mp4"))
        print(f"{item}: {'accepted' if report['passed'] else 'rejected'}, {report['rules_kept']} of {len(report['rules'])} rules kept; broke {', '.join(report['broken']) or 'nothing'}", flush=True)
    join(clips, out / f"{args.sheet}_reel.mp4")
    contact_sheet(stills, out / f"{args.sheet}.jpg", columns=args.columns)


if __name__ == "__main__":
    main()
