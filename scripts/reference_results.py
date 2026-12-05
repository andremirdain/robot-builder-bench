"""The benchmark's own scripted reference, scored like everything else: its result files.

    python scripts/reference_results.py --bench camera --seeds 1000 1001 1002 1003 1004 --json results/reference/camera_benches.json
    python scripts/reference_results.py --bench standard --seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009 --json results/reference/standard_bench.json

The scripted reference (``wetlab_bench/scripted.py``) reads the simulator: where the dish and the
flask stand and how much agar has landed. No model gets that state, and the reference is not a
contestant. It is run here for one reason: to show whether a bench can be done at all within the
14 rules, and how long an accepted plate takes on the bench clock.

``--bench standard`` is the bench the reference was written for: the dish and the flask within
3 mm of their nominal places, the hands at their usual start.

``--bench camera`` is the bench the camera loop gives a model, which is not the standard one:
``model_runner.vision_loop.randomise(seed)`` moves the dish and the flask by up to about 2 cm and
starts each hand up to 3 cm from its usual place. The script builds exactly that bench for each
seed, starts the reference's commands from where the hands really are, and judges the plate the way
every episode is judged. The reference's choreography is fixed (written for the standard bench), so
a plate it loses there says that this choreography does not fit that bench, not that the bench
cannot be done.

The result file is the record ``wetlab_bench.score.result_record`` makes; for the camera benches
with each seed's layout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NAME = "scripted reference (reads simulator state; not a contestant)"


BENCHES = {
    "standard": "the standard bench: dish and flask within 3 mm of their nominal places, hands at their usual start",
    "camera": "the camera loop's: model_runner.vision_loop.randomise(seed), hands started at their offsets",
}


def standard_episode(seed: int) -> dict:
    """One plate by the scripted reference on the standard bench: the rule report."""
    from wetlab_bench import scripted

    return scripted.run("pass", seed)


def episode(seed: int) -> dict:
    """One plate by the scripted reference on the camera loop's bench for this seed: the rule report."""
    import numpy as np

    from model_runner.vision_loop import ARMS, randomise
    from wetlab_bench.policy import STAND_S, TIME_LIMIT_S, _clean
    from wetlab_bench.scripted import Scripted
    from wetlab_bench.workcell import CellLayout, Workcell

    layout = randomise(seed)
    cell = Workcell(seed=seed, layout=CellLayout(dish_xy=tuple(layout["dish_xy"]), flask_xy=tuple(layout["flask_xy"])))
    reference = Scripted(cell)
    for arm in ARMS:  # the hands start where the camera loop starts them, and the first motion leaves from there
        reference.cmd[arm].pos = reference.cmd[arm].pos + np.asarray(layout["hand_offset"][arm])
    cell.place_arms(*reference.start_poses())
    obs, ended = cell.observe(), "policy_finished"
    while ended == "policy_finished":
        action = _clean(reference.act(obs), cell.arms)
        if action is None:
            break
        obs = cell.step(action)
        if cell.unstable():
            ended = "physics_unstable"
        elif cell.time >= TIME_LIMIT_S:
            ended = "time_limit"
    if ended != "physics_unstable":
        cell.finish(STAND_S)
    report = cell.rules.report()
    report.update({"seed": seed, "ended": ended, "error": "", "layout": layout})
    report["rules_kept"] = sum(rule["ok"] for rule in report["rules"])
    cell.close()
    return report


def record(reports: list, bench: str = "camera") -> dict:
    from wetlab_bench.score import result_record

    out = result_record(NAME, reports)
    out["bench"] = BENCHES[bench]
    if bench == "camera":
        out["layouts"] = {str(report["seed"]): report["layout"] for report in reports}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", choices=sorted(BENCHES), default="camera")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002, 1003, 1004])
    parser.add_argument("--json", help="write the result record here")
    args = parser.parse_args(argv)
    from wetlab_bench.score import in_words

    reports = []
    for seed in args.seeds:
        report = episode(seed) if args.bench == "camera" else standard_episode(seed)
        reports.append(report)
        took = report["measured"]["sim_seconds"]
        print(f"seed {seed}: {'PLATE ACCEPTED' if report['passed'] else 'plate rejected'}, {report['rules_kept']} of {len(report['rules'])} rules kept, {took:.2f} s" + ("" if report["passed"] else f"; broke {', '.join(report['broken'])}"), flush=True)
    out = record(reports, args.bench)
    print(f"{out['accepted']} of {len(reports)} plates accepted; " + in_words(out))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
