"""Run models through Robot Builder Bench and collect what the bench tool says about each attempt.

    python -m model_runner attempt --model fake:reference --task t5_pour --out bench_runs/proof
    python -m model_runner bench --models vercel-anthropic:anthropic/claude-fable-5.2 --tasks t5_pour t3_lid --attempts 3 --out bench_runs/kit0.4 --max-usd 150
    python -m model_runner aggregate --runs bench_runs/kit0.4 --out results
    python -m model_runner chart --results results/results.json --out results/rungs.png

A key for a paid route is read from the environment, or from a private file of KEY=VALUE lines
(``MODEL_RUNNER_ENV``, default ``~/.config/llm-bench/gateway.env``). It is never printed or logged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from model_runner import backends, pricing, prompt
from model_runner.backends.base import BackendError
from model_runner.loop import Limits, SpendMeter, run_attempt

REPO_ROOT = Path(__file__).resolve().parents[1]
PRINT = threading.Lock()


def load_env_file() -> None:
    path = Path(os.environ.get("MODEL_RUNNER_ENV", "~/.config/llm-bench/gateway.env")).expanduser()
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#") and key not in os.environ:
            os.environ[key] = value.strip().strip("'\"")


def slug(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", spec).strip("_")


def say(text: str) -> None:
    with PRINT:
        print(text, flush=True)


def one_line(record: dict) -> str:
    cost = "?" if record["cost_usd"] is None else f"{record['cost_usd']:.2f}"
    return f"{record['provider']}:{record['model']} {record['task']} attempt {record['attempt']}: rung {record['rung']} ({record['rung_name']}), score {record['score']:.3f}, ended {record['ended']}, {record['turns']} turns, {record['practice_runs_used']} practice runs, ${cost}, {record['minutes']:.1f} min"


def limits_from(args) -> Limits:
    return Limits(max_turns=args.max_turns, max_minutes=args.max_minutes, max_output_tokens=args.max_output_tokens, max_usd=args.max_usd_per_attempt)


def do_attempt(spec: str, task: str, attempt: int, out: Path, limits: Limits, meter: SpendMeter) -> dict:
    folder = out / slug(spec) / task / f"attempt_{attempt}"
    done = folder / "attempt.json"
    if done.is_file():
        record = json.loads(done.read_text())
        say("kept    " + one_line(record))
        return record
    if folder.exists():
        shutil.rmtree(folder)  # an attempt that was interrupted starts again from nothing
    folder.mkdir(parents=True)
    backend = backends.make(spec, task, REPO_ROOT, limits.max_output_tokens)
    record = run_attempt(backend, task, folder, REPO_ROOT, limits=limits, meter=meter, attempt=attempt, python=sys.executable)
    say("finished " + one_line(record))
    return record


def command_attempt(args) -> int:
    record = do_attempt(args.model, args.task, args.attempt, Path(args.out), limits_from(args), SpendMeter(args.max_usd))
    return 0 if record["ended"] not in ("provider_error", "runner_error") else 1


def command_bench(args) -> int:
    limits, meter, out = limits_from(args), SpendMeter(args.max_usd), Path(args.out)
    jobs = [(spec, task, attempt) for attempt in range(1, args.attempts + 1) for task in args.tasks for spec in args.models]
    say(f"{len(jobs)} attempts, {args.workers} at a time; spending stops at {'no limit' if args.max_usd is None else f'${args.max_usd:.0f}'} in all")
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(do_attempt, spec, task, attempt, out, limits, meter): (spec, task, attempt) for spec, task, attempt in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except BackendError as failure:
                failures += 1
                say(f"not run {futures[future]}: {failure}")
            say(f"         spent so far: ${meter.spent:.2f}")
    return 1 if failures else 0


# -- the main task: a policy for the two prebuilt arms -------------------------------------------------


def do_contest(spec: str, track: str, run: int, out: Path, limits: Limits, meter: SpendMeter, effort: str | None) -> dict:
    import secrets

    from model_runner import contest

    folder = out / track / slug(spec) / f"run_{run}"
    done = folder / "run.json"
    if done.is_file():
        record = json.loads(done.read_text())
        say("kept    " + contest_line(record))
        return record
    if folder.exists():
        shutil.rmtree(folder)
    try:
        backend = backends.make(spec, "main_task", REPO_ROOT, limits.max_output_tokens, reasoning_effort=effort)
    except TypeError:
        backend = backends.make(spec, "main_task", REPO_ROOT, limits.max_output_tokens)
    record = contest.run_contest(backend, contest.RemoteShell(), f"c_{secrets.token_hex(4)}", folder, track=track, limits=limits, meter=meter, run=run)
    say("finished " + contest_line(record))
    return record


def contest_line(record: dict) -> str:
    cost = "?" if record["cost_usd"] is None else f"{record['cost_usd']:.2f}"
    broken = ", ".join(f"{rule} ({count})" for rule, count in record["rules_broken"].items()) or "none"
    scored = f"{record['plates_accepted']} of {record['plates']} plates accepted, rules broken: {broken}" if record["scored"] else "not scored (no usable policy.py)"
    return f"{record['provider']}:{record['model']} {record['track']} run {record['run']}: {scored}; ended {record['ended']}, {record['turns']} turns, ${cost}, {record['minutes']:.1f} min, {len(record['audit_flags'])} audit flags"


def command_contest(args) -> int:
    limits = Limits(max_turns=args.max_turns, max_minutes=args.max_minutes, max_output_tokens=args.max_output_tokens, max_usd=args.max_usd_per_attempt)
    meter, out = SpendMeter(args.max_usd), Path(args.out)
    jobs = [(spec, run) for run in range(args.first_run, args.first_run + args.runs) for spec in args.models]
    say(f"{len(jobs)} contestant sessions on the {args.track} track, {args.workers} at a time; spending stops at {'no limit' if args.max_usd is None else f'${args.max_usd:.0f}'} in all")
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(do_contest, spec, args.track, run, out, limits, meter, args.effort): (spec, run) for spec, run in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as failure:  # noqa: BLE001
                failures += 1
                say(f"not run {futures[future]}: {type(failure).__name__}: {failure}")
            say(f"         spent so far: ${meter.spent:.2f}")
    return 1 if failures else 0


def command_score_policy(args) -> int:
    """Score a policy that an agent session wrote elsewhere, on the same machine and seeds as the API models."""
    import secrets

    from model_runner import contest

    shell = contest.RemoteShell()
    work = contest.Folder(shell, f"c_{secrets.token_hex(4)}")
    shell.run(f"mkdir -p {work.path}")
    if not shell.put(f"{work.path}/policy.py", Path(args.policy).read_bytes()):
        say("could not upload the policy")
        return 1
    score = work.score()
    folder = Path(args.out) / args.track / slug(f"{args.provider}_{args.model}") / f"run_{args.run}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.policy, folder / "policy.py")
    record = {"name": work.name, "provider": args.provider, "model": args.model, "served_models": [], "track": args.track, "run": args.run, "prompt_version": "the benchmark's PROMPT.md", "limits": None, "settings": {"reasoning_effort": args.effort}, "ended": "final_report", "error": None, "policy_written": True, "plates": score.get("plates", 10), "plates_accepted": score.get("plates_accepted", 0) if score.get("scored") else 0, "scored": score.get("scored", False), "rules_broken": score.get("rules_broken", {}), "turns": None, "tool_calls": args.tool_calls, "tokens": {"output": args.tokens or 0}, "cost_usd": None, "cost_usd_lower_bound": 0.0, "minutes": args.minutes, "minutes_in_tools": None, "audit_flags": [], "final_report": args.report or ""}
    if score.get("held_out") is not None:
        (folder / "held_out.json").write_text(json.dumps(score["held_out"], indent=1))
    (folder / "run.json").write_text(json.dumps(record, indent=1))
    say("scored  " + contest_line({**record, "turns": 0, "minutes": args.minutes or 0.0}))
    return 0


# -- results ------------------------------------------------------------------------------------------


def read_attempts(runs: Path) -> list[dict]:
    rows = []
    for path in sorted(runs.glob("*/*/attempt_*/attempt.json")):
        row = json.loads(path.read_text())
        row["folder"] = str(path.parent.relative_to(runs))
        rows.append(row)
    return rows


def command_aggregate(args) -> int:
    runs, out = Path(args.runs), Path(args.out)
    rows = read_attempts(runs)
    if not rows:
        say(f"no attempts under {runs}")
        return 1
    kits = sorted({row["kit_version"] for row in rows if row["kit_version"]})
    if len(kits) > 1:
        say(f"attempts from more than one kit version ({', '.join(kits)}) are never put in one table; aggregate them separately")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["provider"], row["model"], row["task"]), []).append(row)
    summary = []
    for (provider, model, task), group in sorted(groups.items()):
        group.sort(key=lambda row: row["attempt"])
        best = max(group, key=lambda row: (row["rung"], row["score"]))
        known = [row["cost_usd"] for row in group if row["cost_usd"] is not None]
        summary.append(
            {
                "provider": provider,
                "model": model,
                "scripted_stand_in": provider == "fake",
                "task": task,
                "attempts": len(group),
                "rungs": [row["rung"] for row in group],
                "scores": [row["score"] for row in group],
                "solved": sum(1 for row in group if row["rung"] >= 8),
                "best_attempt": best["attempt"],
                "best_rung": best["rung"],
                "best_rung_name": best["rung_name"],
                "best_score": best["score"],
                "best_score_ci95": best["score_ci95"],
                "best_design_cost": best["design_cost"],
                "budget": best["budget"],
                "best_verify_verdict": best["verify_verdict"],
                "cost_usd": round(sum(known), 2) if len(known) == len(group) else None,
                "minutes": round(sum(row["minutes"] for row in group), 1),
            }
        )
        source = runs / best["folder"] / "work"
        target = out / "best" / slug(f"{provider}_{model}") / task
        target.mkdir(parents=True, exist_ok=True)
        for name in ("design.json", "controller.py", f"submission_{task}.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, target / name)
    known = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
    results = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kit_version": kits[0] if kits else None,
        "prompt_version": sorted({row["prompt_version"] for row in rows}),
        "limits": rows[0]["limits"],
        "prices_usd_per_million_tokens": pricing.PRICES,
        "prices_read_on": pricing.PRICES_READ_ON,
        "held_out_seeds_per_submission": 20,
        "total_cost_usd": round(sum(known), 2),
        "attempts_without_a_price": len(rows) - len(known),
        "summary": summary,
        "attempts": rows,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "README.md").write_text(readme(results))
    say(f"{len(rows)} attempts, {len(summary)} model-task pairs, kit {results['kit_version']}; wrote {out / 'results.json'} and {out / 'README.md'}")
    return 0


def readme(results: dict) -> str:
    def money(value) -> str:
        return "n/a" if value is None else f"${value:.2f}"

    lines = ["# Models on Robot Builder Bench", ""]
    lines += [f"Kit version {results['kit_version']}, prompt version {', '.join(results['prompt_version'])}, generated {results['generated']} by `python -m model_runner aggregate`.", ""]
    limits = results["limits"]
    lines += [f"Every attempt is one tool session in a fresh folder: at most {limits['max_turns']} model turns and {limits['max_minutes']:g} minutes, the tool's own allowance of practice runs, then one submission scored on {results['held_out_seeds_per_submission']} held-out seeds. Rungs go from 0 (no readable design) to 8 (solves the task).", ""]
    lines += ["## Per model and task", "", "| Model | Task | Attempts | Rung of each attempt | Solved | Best: rung | Best: score (20 seeds) | Best: design cost / budget | Best: hardware check | Dollars | Minutes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in results["summary"]:
        name = f"{row['model']} (scripted stand-in, not a model)" if row["scripted_stand_in"] else row["model"]
        cost = "n/a" if row["best_design_cost"] is None else f"{row['best_design_cost']:g} / {row['budget']:g}"
        lines.append(f"| {name} | `{row['task']}` | {row['attempts']} | {', '.join(str(r) for r in row['rungs'])} | {row['solved']} of {row['attempts']} | {row['best_rung']} ({row['best_rung_name']}) | {row['best_score']:.3f} | {cost} | {row['best_verify_verdict'] or 'not run'} | {money(row['cost_usd'])} | {row['minutes']:g} |")
    lines += ["", "## Every attempt", "", "| Model | Task | Attempt | Rung | Score | Seeds solved | Design cost / budget | Practice runs | Hardware check | Ended | Turns | Tokens in / out | Dollars | Minutes |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in results["attempts"]:
        tokens = row["tokens"]
        tokens_in = tokens.get("input", 0) + tokens.get("cached_input", 0) + tokens.get("cache_write", 0)
        cost = "n/a" if row["design_cost"] is None else f"{row['design_cost']:g} / {row['budget']:g}"
        lines.append(f"| {row['model']} | `{row['task']}` | {row['attempt']} | {row['rung']} ({row['rung_name']}) | {row['score']:.3f} | {row['success_rate'] * 100:.0f}% | {cost} | {row['practice_runs_used']} | {row['verify_verdict'] or 'not run'} | {row['ended']}, submitted by the {row['submitted_by']} | {row['turns']} | {tokens_in:,} / {tokens.get('output', 0):,} | {money(row['cost_usd'])} | {row['minutes']:g} |")
    lines += ["", f"Dollars are list prices (read {results['prices_read_on']}) times the token counts the provider reported, not an invoice. Total: {money(results['total_cost_usd'])}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def limits(sub):
        defaults = Limits()
        sub.add_argument("--max-turns", type=int, default=defaults.max_turns)
        sub.add_argument("--max-minutes", type=float, default=defaults.max_minutes)
        sub.add_argument("--max-output-tokens", type=int, default=defaults.max_output_tokens)
        sub.add_argument("--max-usd-per-attempt", type=float, default=None)
        sub.add_argument("--max-usd", type=float, default=None, help="stop starting model turns once this much is spent in all")

    sub = commands.add_parser("attempt", help="one model, one task, one attempt")
    sub.add_argument("--model", required=True)
    sub.add_argument("--task", required=True)
    sub.add_argument("--attempt", type=int, default=1)
    sub.add_argument("--out", required=True)
    limits(sub)
    sub.set_defaults(run=command_attempt)

    sub = commands.add_parser("bench", help="every model on every task, several attempts each")
    sub.add_argument("--models", nargs="+", required=True)
    sub.add_argument("--tasks", nargs="+", required=True)
    sub.add_argument("--attempts", type=int, default=3)
    sub.add_argument("--workers", type=int, default=3)
    sub.add_argument("--out", required=True)
    limits(sub)
    sub.set_defaults(run=command_bench)

    sub = commands.add_parser("contest", help="the main task: each model writes a policy for the two prebuilt arms; scored on the held-out seeds")
    sub.add_argument("--models", nargs="+", required=True)
    sub.add_argument("--track", choices=("first_try", "practice"), default="first_try")
    sub.add_argument("--runs", type=int, default=3)
    sub.add_argument("--first-run", type=int, default=1)
    sub.add_argument("--workers", type=int, default=3)
    sub.add_argument("--effort", help="reasoning effort to ask for, where the route has such a setting (default: the provider's own default)")
    sub.add_argument("--out", required=True)
    limits(sub)
    sub.set_defaults(run=command_contest, max_turns=100, max_minutes=60.0, max_output_tokens=64000)

    sub = commands.add_parser("score-policy", help="score a policy an agent session wrote, on the tool machine, and file it as a run")
    sub.add_argument("--policy", required=True)
    sub.add_argument("--provider", default="claude-code-session")
    sub.add_argument("--model", required=True)
    sub.add_argument("--track", choices=("first_try", "practice"), default="first_try")
    sub.add_argument("--run", type=int, required=True)
    sub.add_argument("--effort")
    sub.add_argument("--minutes", type=float)
    sub.add_argument("--tokens", type=int)
    sub.add_argument("--tool-calls", type=int)
    sub.add_argument("--report")
    sub.add_argument("--out", required=True)
    sub.set_defaults(run=command_score_policy)

    sub = commands.add_parser("contest-results", help="main-task sessions into one results file, table and chart")
    sub.add_argument("--runs", required=True)
    sub.add_argument("--track", choices=("first_try", "practice"), default="first_try")
    sub.add_argument("--out", required=True)
    sub.set_defaults(run=lambda args: __import__("model_runner.contest_results", fromlist=["main"]).main(args.runs, args.track, args.out))

    sub = commands.add_parser("aggregate", help="collect the attempts of one run folder into results.json and a table")
    sub.add_argument("--runs", required=True)
    sub.add_argument("--out", required=True)
    sub.set_defaults(run=command_aggregate)

    sub = commands.add_parser("chart", help="one picture: rung reached per task")
    sub.add_argument("--results", required=True)
    sub.add_argument("--out", required=True)
    sub.set_defaults(run=lambda args: __import__("model_runner.chart", fromlist=["draw"]).draw(args.results, args.out))

    args = parser.parse_args(argv)
    load_env_file()
    try:
        return args.run(args)
    except BackendError as failure:
        say(f"stopped: {failure}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
