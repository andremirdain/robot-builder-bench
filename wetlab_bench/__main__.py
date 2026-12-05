"""Command line: ``python -m wetlab_bench <command>``.

    fetch    download the robot model (MuJoCo Menagerie, pinned commit) into the cache
    rules    print the rules and their numbers
    run      run the scripted reference or one of its deliberate failures, optionally filmed
    check    run every variant on some seeds and say whether each broke the rule it was meant to
    demo     film every variant and write the clips, stills, a reel and a results table
    brief    print the task as it is handed to whoever writes a policy
    eval     run a policy file and judge the plate it makes; with --json, write the result file and its time score
    lint     check that a policy file loads and returns a well-formed action (no physics)
    contest  set up a folder (brief, wrapper, prompt) for a model that is to write a policy
    harness  put a vision-language-action model in the loop, with code that checks it and takes over
    demos    write demonstrations (pictures, joints, joint targets) of the scripted reference for training

``--backdrop lab`` on run, demo, eval, harness and demos puts the pictures of the lab room around the bench
(what the cameras see; the physics and the rules do not change). ``WETLAB_BACKDROP=lab`` does the same.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _rules(args) -> int:
    from wetlab_bench.rules import RULES, RuleSpec

    texts = RuleSpec().texts()
    if args.markdown:
        print("| # | Rule | Judged | Id |\n|---|---|---|---|")
        for index, (rule, when, _) in enumerate(RULES, 1):
            print(f"| {index} | {texts[rule]} | {'all through' if when == 'during' else 'at the end'} | `{rule}` |")
    else:
        for index, (rule, when, _) in enumerate(RULES, 1):
            print(f"{index:2d}. [{when:6s}] {rule:17s} {texts[rule]}")
    return 0


def _fetch(args) -> int:
    from wetlab_bench.robots import MENAGERIE_COMMIT, fetch_menagerie

    print(f"robot models at {fetch_menagerie()} (MuJoCo Menagerie {MENAGERIE_COMMIT[:10]})")
    return 0


def _line(report: dict) -> str:
    from wetlab_bench.scripted import as_expected

    m = report["measured"]
    verdict = "as expected" if as_expected(report) else "NOT AS EXPECTED"
    return f"{report['variant']:15s} {report['robot']:5s} seed {report['seed']:<4d} broke {', '.join(report['broken']) or 'nothing':45s} {m['dish_ml']:5.1f} mL  open {m['open_s']:4.1f} s  spilled {m['spilled_ml']:4.1f} mL  {verdict}"


def _run(args) -> int:
    from wetlab_bench import scripted

    film = None
    if args.video:
        from wetlab_bench.video import Film

        variant = scripted.VARIANTS[args.variant]
        film = Film(args.video, variant.title, _subtitle(variant))
    report = scripted.run(args.variant, args.seed, recorder=film, robot=args.robot)
    if film is not None:
        film.verdict(report)
        film.close()
        print(f"wrote {args.video}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    for rule in report["rules"]:
        mark = "ok  " if rule["ok"] else "FAIL"
        print(f"  {mark} {rule['text']}" + ("" if rule["ok"] else f"  -> {rule['detail']} (at {rule['t']} s)"))
    print(json.dumps(report["measured"]))
    print(_line(report))
    return 0 if scripted.as_expected(report) else 1


def _subtitle(variant) -> str:
    from wetlab_bench.rules import RuleSpec

    labels = RuleSpec().labels()
    if not variant.expect:
        return "scripted policy, two Franka arms"
    return "meant to break: " + "; ".join(labels[rule] for rule in variant.expect)


def _check(args) -> int:
    from wetlab_bench import scripted

    names = args.only.split(",") if args.only else list(scripted.VARIANTS)
    wrong = 0
    for name in names:
        for seed in args.seeds:
            report = scripted.run(name, seed, robot=args.robot)
            wrong += not scripted.as_expected(report)
            print(_line(report), flush=True)
    print(f"{wrong} run(s) not as expected" if wrong else "every run as expected")
    return 1 if wrong else 0


def _demo(args) -> int:
    from wetlab_bench import scripted
    from wetlab_bench.rules import RuleSpec
    from wetlab_bench.video import Film, contact_sheet, join

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = args.only.split(",") if args.only else list(scripted.VARIANTS)
    reports, clips, stills = [], [], []
    for name in names:
        variant = scripted.VARIANTS[name]
        started = time.time()
        film = Film(out / f"{name}.mp4", variant.title, _subtitle(variant))
        report = scripted.run(variant, args.seed, recorder=film, robot=args.robot)
        film.verdict(report)
        stills.append(film.still(out / f"{name}.jpg", width=960))
        film.close()
        clips.append(out / f"{name}.mp4")
        reports.append(report)
        print(f"{_line(report)}  ({time.time() - started:.0f} s)", flush=True)
    if not args.only:
        join(clips, out / "reel.mp4")
        contact_sheet(stills, out / "failures.jpg")
        (out / "results.json").write_text(json.dumps(reports, indent=1))
        labels = RuleSpec().labels()
        lines = [
            "# Scripted runs: the reference and one deliberate failure per rule",
            "",
            f"Made by `python -m wetlab_bench demo --out {args.out}` (seed {args.seed}, robot `{args.robot}`). Each clip shows the checklist live; a red banner marks the moment a rule breaks.",
            "The rule monitor decides what failed, not the script: a variant only changes what the robot does.",
            "",
            "| Clip | What the robot does | Rules broken (when, what the monitor saw) | In the dish | Open |",
            "|---|---|---|---|---|",
        ]
        for report in reports:
            broken = "<br>".join(f"**{labels[r['rule']]}** at {r['t']:.1f} s: {r['detail']}" for r in report["rules"] if not r["ok"]) or "none: plate accepted"
            m = report["measured"]
            lines.append(f"| [{report['variant']}]({report['variant']}.mp4) | {report['title']} | {broken} | {m['dish_ml']:.1f} mL | {m['open_s']:.1f} s |")
        (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    wrong = [r["variant"] for r in reports if not scripted.as_expected(r)]
    print(f"not as expected: {wrong}" if wrong else "every variant as expected")
    return 1 if wrong else 0


def _brief(args) -> int:
    from wetlab_bench.brief import brief

    print(brief(evaluations=args.evaluations, robot=args.robot, first_try=args.first_try, version=args.brief_version))
    return 0


def _lint(args) -> int:
    """Load a policy, hand it the real info and first observation, and check what one act() returns. No physics."""
    from wetlab_bench.policy import FilePolicy, _clean, describe
    from wetlab_bench.workcell import Workcell

    try:
        policy = FilePolicy(args.policy)
        cell = Workcell(seed=0, robot=args.robot)
        obs = cell.start()
        policy.reset(describe(cell))
        action = _clean(policy.act(obs), cell.arms)
    except Exception as problem:  # noqa: BLE001 - whatever the file does
        print(f"lint failed: {type(problem).__name__}: {problem}")
        return 1
    print("lint ok: the file loads, reset(info) ran, and act(obs) returned " + ("None (the episode would end at once)" if action is None else f"a well-formed action for {sorted(action) or 'no arm'}"))
    return 0


LEDGER = ".wetlab_evals.jsonl"


def _eval(args) -> int:
    import os

    from wetlab_bench.policy import HELD_OUT_SEEDS, FilePolicy, run_policy
    from wetlab_bench.score import in_words, result_record, time_score

    seeds = list(HELD_OUT_SEEDS) if args.held_out else (args.seeds or [args.seed])
    limit = os.environ.get("WETLAB_EVAL_LIMIT")
    ledger = Path(LEDGER)
    used = sum(1 for _ in ledger.open()) if ledger.is_file() else 0
    if limit is not None and not args.held_out and used + len(seeds) > int(limit):
        print(f"refused: {used} of {limit} development episodes are used and this would run {len(seeds)} more")
        return 2
    reports = []
    for seed in seeds:
        film, trace = None, ([] if args.trace else None)
        try:
            policy = FilePolicy(args.policy)
        except Exception as problem:  # noqa: BLE001 - whatever the file does on import
            print(f"could not load {args.policy}: {type(problem).__name__}: {problem}")
            return 2
        if args.video or args.stills:
            from wetlab_bench.video import Film

            film = Film(args.video, Path(args.policy).stem, f"seed {seed}", stills=args.stills)
        report = run_policy(policy, seed, recorder=film, trace=trace, robot=args.robot)
        if film is not None:
            film.verdict(report)
            film.close()
        if trace is not None:
            Path(args.trace).write_text(json.dumps(trace))
        reports.append(report)
        if not args.held_out:
            with ledger.open("a") as log:
                log.write(json.dumps({"policy": args.policy, "seed": seed, "passed": report["passed"], "broken": report["broken"], "ended": report["ended"]}) + "\n")
        if len(seeds) == 1:
            for rule in report["rules"]:
                print(f"  {'ok  ' if rule['ok'] else 'FAIL'} {rule['rule']:17s} {rule['text']}" + ("" if rule["ok"] else f"  -> {rule['detail']} (at {rule['t']} s)"))
            print("measured:", json.dumps(report["measured"]))
        ending = report["ended"] + (f": {report['error']}" if report["error"] else "")
        print(f"seed {seed}: {'PLATE ACCEPTED' if report['passed'] else 'plate rejected'}, {report['rules_kept']} of {len(report['rules'])} rules kept, ended by {ending}" + ("" if report["passed"] else f"; broke {', '.join(report['broken'])}"), flush=True)
    accepted = sum(report["passed"] for report in reports)
    if len(seeds) > 1:
        kept = sum(report["rules_kept"] for report in reports) / len(reports)
        print(f"{accepted} of {len(reports)} plates accepted; {kept:.1f} of {len(reports[0]['rules'])} rules kept on average")
    print(in_words(time_score(reports)))
    if limit is not None and not args.held_out:
        print(f"development episodes used: {used + len(seeds)} of {limit}")
    if args.json:
        Path(args.json).write_text(json.dumps(result_record(args.policy, reports), indent=1))
    return 0 if accepted == len(reports) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wetlab_bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").set_defaults(run=_fetch)
    rules = commands.add_parser("rules")
    rules.add_argument("--markdown", action="store_true")
    rules.set_defaults(run=_rules)
    run = commands.add_parser("run")
    run.add_argument("--variant", default="pass")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--video")
    run.add_argument("--json")
    run.set_defaults(run=_run)
    check = commands.add_parser("check")
    check.add_argument("--seeds", type=int, nargs="+", default=[0])
    check.add_argument("--only", help="comma-separated variant names")
    check.set_defaults(run=_check)
    demo = commands.add_parser("demo")
    demo.add_argument("--out", default="media")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--only", help="comma-separated variant names")
    demo.set_defaults(run=_demo)
    brief = commands.add_parser("brief")
    brief.add_argument("--evaluations", type=int, help="state a limit on development episodes in the brief")
    brief.add_argument("--first-try", action="store_true", help="the brief for the track with no practice episodes")
    from wetlab_bench.brief import CURRENT, VERSIONS

    brief.add_argument("--brief-version", choices=list(VERSIONS), default=CURRENT, help=f"which version of the brief; default: the current one, {CURRENT} (it states the time score)")
    lint = commands.add_parser("lint")
    lint.add_argument("--policy", required=True)
    lint.set_defaults(run=_lint)
    brief.set_defaults(run=_brief)
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--policy", required=True, help="a Python file with act(obs) and optionally reset(info)")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--seeds", type=int, nargs="+")
    evaluate.add_argument("--held-out", action="store_true", help="the seeds a final score is reported on")
    evaluate.add_argument("--video")
    evaluate.add_argument("--stills", help="folder for a picture of the bench every second")
    evaluate.add_argument("--trace", help="JSON file of what happened, five times a second")
    evaluate.add_argument("--json")
    evaluate.set_defaults(run=_eval)
    from wetlab_bench import contest as contest_module
    from wetlab_bench.robots import BODIES

    contest = commands.add_parser("contest", description=contest_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    contest.add_argument("track", choices=contest_module.TRACKS)
    contest.add_argument("folder")
    contest.add_argument("--episodes", type=int, default=25, help="practice episodes the wrapper allows (practice track)")
    contest.add_argument("--calc-python", help="interpreter the prompt offers for the contestant's own arithmetic; default: this one")
    contest.add_argument("--brief-version", choices=list(VERSIONS), default=CURRENT, help=f"which version of the brief the folder gets; default: the current one, {CURRENT}")
    contest.set_defaults(run=contest_module.main)
    from wetlab_bench import harness as harness_module

    harness = commands.add_parser("harness", description=harness_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    harness.add_argument("--model", default="smolvla_libero", choices=["smolvla_libero", "openvla", "hold_still"])
    harness.add_argument("--mode", default="subgoal", choices=sorted(harness_module.MODES), help="subgoal: the VLA is asked to pick up the flask, code checks and finishes; alone: the VLA gets the whole instruction")
    harness.add_argument("--seeds", type=int, nargs="+", default=[0])
    harness.add_argument("--limit", type=float, default=None, help="seconds the VLA gets (default: 8 for subgoal, 45 for alone)")
    harness.add_argument("--url", default="http://127.0.0.1:8765", help="where scripts/serve_openvla.py listens (openvla only)")
    harness.add_argument("--unnorm-key", default="bridge_orig", help="which dataset's action statistics OpenVLA un-normalises with")
    harness.add_argument("--robot", default="panda")
    harness.add_argument("--video", default=None)
    harness.add_argument("--json", default=None)
    harness.set_defaults(run=harness_module.main)
    from wetlab_bench import demos as demos_module
    from wetlab_bench.vla import CAMERAS

    demos = commands.add_parser("demos", description=demos_module.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    demos.add_argument("--out", default="demos")
    demos.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    demos.add_argument("--hz", type=float, default=10.0, help="steps recorded per simulated second (the bench runs at 50)")
    demos.add_argument("--size", type=int, default=224, help="pictures are size x size")
    demos.add_argument("--cameras", nargs="+", default=[name for name, _ in CAMERAS], help="front, top, wrist_pour, wrist_lid")
    demos.add_argument("--check", action="store_true", help="play each episode's actions back and say whether the plate is accepted again")
    demos.set_defaults(run=demos_module.main)
    for command in (run, check, demo, brief, evaluate, lint, contest, demos):
        command.add_argument("--robot", default="panda", choices=sorted(BODIES), help="which arm body both arms are")
    from wetlab_bench.workcell import BACKDROPS

    for command in (run, demo, evaluate, harness, demos):
        command.add_argument("--backdrop", choices=sorted(BACKDROPS), help="what the cameras see around the bench; default: WETLAB_BACKDROP, else this branch's default")
    args = parser.parse_args(argv)
    if getattr(args, "backdrop", None):
        import os

        os.environ["WETLAB_BACKDROP"] = args.backdrop  # every bench built from here on, in this process and its workers
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
