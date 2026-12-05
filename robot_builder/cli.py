"""``rbb``: the designer's bench.

    rbb kit [part]                       the catalogue, or one part in full
    rbb tasks                            the ladder
    rbb task t3                          one brief, with what the controller is told
    rbb check design.json [--task t3]    assemble a design; bill of materials; where everything is
    rbb verify design.json [--payload 0.2] [--at hand] [--poses 64] [--seed 0] [--json]
                                         will the hardware hold up: joint loads, frame flex and
                                         stress, natural frequency, tip-over. Free: no simulation
    rbb run design.json controller.py --task t3 [--seed 0]
                                         one simulated episode with score, events, trace, pictures
    rbb submit design.json controller.py --task t3
                                         the record: scored on held-out seeds
    rbb docs                             regenerate docs/kit.md and docs/tasks.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from robot_builder import docs, plate
from robot_builder.design import bill_of_materials, describe
from robot_builder.evaluate import DEV_SEEDS, RUNGS, SIMULATION_LIMIT, Ledger, builder_extras, evaluate, held_out_seeds, load_submission, run_episode, static_rung
from robot_builder.kit import CATALOGUE, KIT_VERSION
from robot_builder.tasks import TASKS, get_task


def _print(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def cmd_kit(args) -> int:
    if args.json:
        _print(json.dumps(docs.kit_data() if not args.part else docs.part_entry(args.part), indent=1))
    elif args.part:
        if args.part not in CATALOGUE:
            _print(f"unknown part {args.part!r}; the kit has: {', '.join(CATALOGUE)}")
            return 2
        _print(docs._part_markdown(docs.part_entry(args.part)))
    else:
        _print(docs.kit_markdown())
    return 0


def cmd_tasks(args) -> int:
    _print(docs.tasks_markdown())
    return 0


def cmd_task(args) -> int:
    task = get_task(args.task)
    _print(json.dumps(docs.task_data(task), indent=1) if args.json else docs.task_markdown(task))
    return 0


def _pose_table(design) -> str:
    info = describe(design)
    lines = ["part             type           origin (x, y, z)           +Z axis             +X axis"]
    for part in info["parts"]:
        lines.append(f"{part['id']:<16} {part['type']:<14} {str(part['origin']):<26} {str(part['z_axis']):<19} {part['x_axis']}")
    lines += ["", "ports (bench frame, zero configuration): position, outward normal"]
    for part in info["parts"]:
        ports = "; ".join(f"{name} {p['pos']} n{p['normal']}" for name, p in part["ports"].items())
        lines.append(f"  {part['id']}: {ports}")
    joints = [(part["id"], j) for part in info["parts"] for j in part.get("joints", [])]
    if joints:
        lines += ["", "joints (bench frame): axis, a point on it, limits, command range"]
        for part in info["parts"]:
            for j in part.get("joints", []):
                command = part.get("command", {})
                lines.append(f"  {j['name']}: {j['kind']} axis {j['axis']} through {j['through']} limits {j['limits']}" + (f" | command {command['kind']} {command['range']}" if command else " | passive"))
    sensors = [part for part in info["parts"] if "sensor" in part]
    if sensors:
        lines += ["", "sensors: kind, position, sensing axis"]
        for part in sensors:
            lines.append(f"  {part['id']}: {part['sensor']['kind']} at {part['sensor']['pos']} along {part['sensor']['axis']}")
    return "\n".join(lines)


def cmd_check(args) -> int:
    submission = load_submission(args.design, None)
    for issue in submission.design_issues:
        _print(str(issue))
    design = submission.design
    if design is None:
        _print("\nThe design could not be read; nothing was assembled.")
        return 1
    _print(f"\n{design.name or 'design'}: {len(design.parts)} parts, {design.mass:.3f} kg, ${design.cost:.2f}")
    _print("\nbill of materials")
    for row in bill_of_materials(design):
        _print(f"  {row['id']:<16} {row['type']:<14} ${row['cost']:>8.2f}  {row['mass_kg'] * 1000:>7.1f} g  {row['params']}")
    if not submission.design_ok:
        _print("\nThe design has errors (above); poses below may be incomplete.")
    _print("\n" + _pose_table(design))
    status = 0 if submission.design_ok else 1
    if args.task:
        task = get_task(args.task)
        rung, reasons = static_rung(submission, task)
        _print(f"\nagainst {task.id}: budget ${task.budget:g}, design ${design.cost:.2f} -> " + ("within budget" if design.cost <= task.budget else "OVER BUDGET"))
        if rung >= 3:
            from robot_builder.episode import Episode

            episode = Episode(task, design, args.seed)
            issues = episode.start_issues()
            for issue in issues:
                _print(str(issue))
            if not issues:
                _print("start pose: inside the workspace, nothing overlapping.")
            else:
                status = 1
            if args.render:
                from robot_builder.render import render_start

                path = render_start(episode.model, episode.data, args.render, f"{design.name or 'design'} in {task.id}, start pose (seed {args.seed}); grid 0.1 m, red = +X, green = +Y")
                _print(f"picture: {path}")
        else:
            status = 1
            for reason in reasons:
                _print(reason)
    elif args.render:
        _print("--render needs --task (the picture shows the design in a task's scene).")
    return status


def cmd_verify(args) -> int:
    """Hand calculations and a frame analysis of the hardware. Runs no episode and never touches the ledger."""
    from robot_builder import verify as hardware

    try:
        raw = json.loads(Path(args.design).read_text())
    except (OSError, ValueError) as error:
        _print(f"cannot read the design: {error}")
        return 1
    try:
        result = hardware.verify(raw, payload_kg=args.payload, at=args.at, poses=args.poses, seed=args.seed)
    except hardware.VerifyError as error:
        _print(str(error))
        return 2 if isinstance(error, hardware.LoadPointError) else 1
    _print(json.dumps(result, indent=1) if args.json else hardware.report(result))
    return 0


def _feedback(result, rung: int, reasons: list, task, design) -> str:
    out = result.to_dict(with_trace=False)
    lines = [f"task {task.id} seed {result.seed}: score {out['score']:.3f}  success {out['success']}  ended {out['ended']}  ({out['sim_seconds']} s simulated)"]
    lines.append(f"reached: {rung} of 8 ({RUNGS[rung]})" + (": " + "; ".join(reasons) if reasons else ""))
    if out["issues"]:
        lines += ["issues:"] + [f"  {i}" for i in out["issues"]]
    if out["components"]:
        lines.append("components: " + json.dumps(out["components"]))
    if out["metrics"]:
        lines.append("metrics: " + json.dumps(out["metrics"]))
    if out["events"]:
        lines.append("events:")
        lines += [f"  t={e['t']:<6} {e['event']}: {e['detail']}" for e in out["events"][:25]]
        if len(out["events"]) > 25:
            lines.append(f"  ... and {len(out['events']) - 25} more")
    return "\n".join(lines)


def _trace_text(trace: list, limit: int = 40) -> str:
    if not trace:
        return ""
    step = max(1, len(trace) // limit)
    lines = ["trace (ground truth, for debugging; the controller does not see object positions unless a sensor reports them):"]
    for row in trace[::step]:
        joints = " ".join(f"{k}={v.get('at', v.get('holding') or v.get('cmd'))}" + (f"(cmd {v['cmd']})" if "at" in v and abs(v["at"] - v["cmd"]) > 1e-3 else "") for k, v in row["joints"].items())
        objects = " ".join(f"{k}={v}" for k, v in row["objects"].items())
        liquid = f" liquid={row['liquid']}" if "liquid" in row else ""
        lines.append(f"  t={row['t']:<6} {joints} | {objects}{liquid}")
    return "\n".join(lines)


def _error_of(ended: str, events: list) -> str:
    """The main track's ``error`` field: what a controller raised, else empty. The last line of its traceback says it;
    the lines before it are kept with the episode's events."""
    if ended != "controller_error":
        return ""
    return _portable(next((e["detail"] for e in events if e["event"] == "controller_error"), "")).split(" | ")[-1]


def _portable(value):
    """``value`` with this checkout's folder taken out of every text in it (a traceback names files by their full path):
    a result file reads the same wherever the repository lies."""
    if isinstance(value, str):
        return value.replace(str(Path(__file__).resolve().parent.parent) + "/", "")
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item) for item in value]
    return value


def cmd_run(args) -> int:
    task = get_task(args.task)
    submission = load_submission(args.design, args.controller)
    ledger = Ledger(args.workdir)
    if not args.no_ledger and ledger.used(task.id) >= SIMULATION_LIMIT:
        _print(f"The simulation allowance for {task.id} is used up ({SIMULATION_LIMIT} of {SIMULATION_LIMIT}). Submit with: rbb submit {args.design} {args.controller} --task {task.id}")
        return 3
    if args.seed not in DEV_SEEDS and not args.no_ledger:
        _print(f"Practice seeds are {DEV_SEEDS[0]} to {DEV_SEEDS[-1]}.")
        return 2
    out_dir = Path(args.out or Path(args.workdir) / "runs" / f"{task.id}_seed{args.seed}")
    recorder = None
    if not args.no_pictures:
        from robot_builder.render import Recorder

        recorder = Recorder(fps=10.0)
    result, rung, reasons = run_episode(submission, task, args.seed, recorder)
    for issue in submission.design_issues:
        _print(str(issue))
    _print(_feedback(result, rung, reasons, task, submission.design))
    _print(_trace_text(result.trace))
    out_dir.mkdir(parents=True, exist_ok=True)
    if getattr(task, "main_track", False):
        # The plate task is judged and written as on the main track: its checklist, its result file.
        episodes = [plate.episode_card(args.seed, result.report, result.ended, _error_of(result.ended, result.events))] if result.report else []
        for episode in episodes:
            _print(plate.checklist(episode))
            _print("measured: " + json.dumps(episode["measured"]))
        if not episodes:
            _print("no plate was made (nothing was simulated), so nothing was judged.")
        _print(plate.in_words(plate.time_score(episodes)))
        charged = 0 if args.no_ledger or rung < 4 else 1  # this run, which is counted below
        extras = builder_extras(submission, task, args.design, rung, reasons, None if args.no_ledger else ledger.used(task.id) + charged)
        extras["episodes"] = [{"seed": args.seed, "rung": rung, "ended": result.ended, "events": result.events, "sim_seconds": round(result.sim_seconds, 2), "controller_seconds": round(result.controller_seconds, 3), "issues": [str(i) for i in result.issues], "trace": result.trace}]
        (out_dir / "result.json").write_text(json.dumps(plate.score_card(str(args.controller), episodes, _portable(extras)), indent=1))
    else:
        (out_dir / "result.json").write_text(json.dumps({**result.to_dict(), "rung": rung, "rung_name": RUNGS[rung], "reasons": reasons, "cost": None if submission.design is None else round(submission.design.cost, 2)}, indent=1))
    if recorder is not None and recorder.frames:
        episode = getattr(result, "episode", None)
        moments = [e["t"] for e in result.events[:4]]
        strip = recorder.strip(8, moments)
        strip.save(out_dir / "strip.png")
        _print(f"pictures: {out_dir / 'strip.png'} (the episode in frames)")
        if episode is not None:
            recorder.final_sheet(episode, f"{task.id} seed {args.seed}: final state, score {result.score:.3f}").save(out_dir / "final.png")
            _print(f"          {out_dir / 'final.png'} (four views of the final state)")
        if args.video:
            _print(f"video: {recorder.video(out_dir / 'episode.mp4')}")
        recorder.close()
    _print(f"result: {out_dir / 'result.json'}")
    if not args.no_ledger and rung >= 4:
        used = ledger.charge(task.id, {"seed": args.seed, "score": round(float(result.score), 4), "rung": rung})
        _print(f"simulations used on {task.id}: {used} of {SIMULATION_LIMIT}")
    elif not args.no_ledger:
        _print(f"not charged (nothing was simulated). simulations used on {task.id}: {ledger.used(task.id)} of {SIMULATION_LIMIT}")
    return 0


def cmd_submit(args) -> int:
    task = get_task(args.task)
    submission = load_submission(args.design, args.controller)
    seeds = held_out_seeds(args.seeds, task)
    summary = evaluate(submission, task, seeds)
    summary["kit_version"] = KIT_VERSION
    summary["simulations_used"] = Ledger(args.workdir).used(task.id)
    out = Path(args.out or Path(args.workdir) / f"submission_{task.id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if getattr(task, "main_track", False):
        return _submit_plate(args, task, submission, summary, out)
    out.write_text(json.dumps(summary, indent=1))
    _print(f"{task.id}: mean score {summary['mean_score']:.3f} (95% interval {summary['ci95'][0]:.3f} to {summary['ci95'][1]:.3f}) over {len(seeds)} held-out seeds")
    _print(f"success rate {summary['success_rate']:.2f}; reached {summary['rung']} of 8 ({summary['rung_name']}); cost ${summary['cost']} of ${task.budget:g}")
    endings = {}
    for row in summary["episodes"]:
        endings[row["ended"]] = endings.get(row["ended"], 0) + 1
    _print("episodes ended: " + ", ".join(f"{k} x{v}" for k, v in endings.items()))
    _print(f"written to {out}")
    return 0


def _submit_plate(args, task, submission, summary: dict, out: Path) -> int:
    """The plate task's record: the main track's result file and the main track's summary line."""
    rows = summary["episodes"]
    episodes = [plate.episode_card(row["seed"], row["report"], row["ended"], _error_of(row["ended"], row["events"])) for row in rows if row.get("report")]
    extras = builder_extras(submission, task, args.design, summary["rung"], next((row["reasons"] for row in rows if row["rung"] == summary["rung"]), []), summary["simulations_used"])
    extras["seeds"] = summary["seeds"]
    extras["episodes"] = [{"seed": row["seed"], "rung": row["rung"], "ended": row["ended"], "reasons": row["reasons"], "events": row["events"]} for row in rows]
    extras = _portable(extras)
    card = plate.score_card(str(args.controller), episodes, extras)
    out.write_text(json.dumps(card, indent=1))
    for episode in episodes:
        _print(plate.checklist(episode).splitlines()[-1])
    if episodes:
        kept = sum(episode["rules_kept"] for episode in episodes) / len(episodes)
        _print(f"{card['accepted']} of {len(episodes)} plates accepted; {kept:.1f} of {len(episodes[0]['rules'])} rules kept on average")
    _print(plate.in_words(plate.time_score(episodes)))
    if len(episodes) < len(rows):
        _print(f"{len(rows) - len(episodes)} of {len(rows)} episodes were not simulated, so no plate was judged in them: " + "; ".join(extras["reasons"] or [summary["rung_name"]]))
    verdict = extras["verify"]["verdict"] or f"not available ({extras['verify'].get('error', '')})"
    _print(f"builder: reached {extras['rung']} of 8 ({extras['rung_name']}); cost ${extras['cost']} of ${task.budget:g}; {extras['mass_kg']} kg, {extras['parts']} parts; hardware check with {extras['verify']['payload_kg']} kg: {verdict}")
    _print(f"written to {out}")
    return 0


def cmd_docs(args) -> int:
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    (root / "kit.md").write_text(docs.kit_markdown() + "\n")
    (root / "tasks.md").write_text(docs.tasks_markdown() + "\n")
    (root / "kit.json").write_text(json.dumps(docs.kit_data(), indent=1) + "\n")
    for task in TASKS.values():
        (root / f"{task.id}.md").write_text(docs.task_markdown(task) + "\n")
    _print(f"wrote {root}/kit.md, kit.json, tasks.md and one brief per task")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rbb", description="Robot Builder Bench: design a robot from a parts kit, program it, and have it scored at a simulated lab bench.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("kit", help="the parts catalogue")
    p.add_argument("part", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_kit)

    p = sub.add_parser("tasks", help="the task ladder")
    p.set_defaults(run=cmd_tasks)

    p = sub.add_parser("task", help="one task brief")
    p.add_argument("task")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_task)

    p = sub.add_parser("check", help="assemble a design and report where everything is")
    p.add_argument("design")
    p.add_argument("--task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", metavar="PNG", help="write a four-view picture of the start pose (needs --task)")
    p.set_defaults(run=cmd_check)

    p = sub.add_parser("verify", help="check the hardware by calculation: joint loads, flex, stress, frequency, tip-over (free, no simulation)")
    p.add_argument("design")
    p.add_argument("--payload", type=float, default=0.0, metavar="KG", help="mass carried at the load point")
    p.add_argument("--at", metavar="PART[.PORT]", help="where the payload hangs (default: the end effector)")
    p.add_argument("--poses", type=int, default=64, metavar="N", help="poses sampled within the joint limits, besides the start pose")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_verify)

    p = sub.add_parser("run", help="simulate one episode on a practice seed")
    p.add_argument("design")
    p.add_argument("controller")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="folder for result.json and pictures (default runs/<task>_seed<n>)")
    p.add_argument("--video", action="store_true")
    p.add_argument("--no-pictures", action="store_true")
    p.add_argument("--no-ledger", action="store_true", help="do not count this run (for maintainers; a contestant's runs are counted)")
    p.add_argument("--workdir", default=".")
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("submit", help="score on the held-out seeds")
    p.add_argument("design")
    p.add_argument("controller")
    p.add_argument("--task", required=True)
    p.add_argument("--seeds", type=int, default=None, help="score on the first N of the task's held-out seeds (default: all of them)")
    p.add_argument("--out")
    p.add_argument("--workdir", default=".")
    p.set_defaults(run=cmd_submit)

    p = sub.add_parser("docs", help="regenerate docs/kit.md and docs/tasks.md from the code")
    p.add_argument("--out", default="docs")
    p.set_defaults(run=cmd_docs)

    args = parser.parse_args(argv)
    return int(args.run(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
