"""The build-a-robot track for a contestant that is an agent session.

``loop.run_attempt`` drives a model reached through an API. A model that runs as an agent session
gets the same tools, the same documents and the same words through this command line instead:

    python -m model_runner.build_tool --attempt DIR setup --task t5_pour
    DIR/b read docs/kit.md            DIR/b write design.json < file
    DIR/b check                       DIR/b verify --payload 0.35
    DIR/b run --seed 0                DIR/b submit
    python -m model_runner.build_tool --attempt DIR finish --model M --number 1 --out OUT

Every call goes through ``tools.Workspace`` (the same checks, the same allowance of practice runs, one
final submission on the 20 held-out seeds) and is logged. ``finish`` files the attempt in the layout
``python -m model_runner aggregate`` reads. What differs from the API loop is the agent product's own
loop and system prompt; say so next to any number.
"""

from __future__ import annotations

import argparse
import json
import stat
import sys
import time
from pathlib import Path

from model_runner import prompt
from model_runner.loop import _record
from model_runner.tools import Workspace

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_MINUTES, MAX_CALLS, MAX_CHARS = 60.0, 400, 20_000
PROVIDER = "claude-code-session-same-tools"
PREAMBLE = """You reach every tool named below from your Bash tool, through one command, `{b}`:
- `{b} read PATH` (add `--offset N --limit N` for a part of a long file)
- `{b} write design.json <<'EOF'` followed by the content and a line `EOF` (the same for controller.py)
- `{b} check` (add `--seed N`)
- `{b} verify` (add `--payload KG`)
- `{b} run --seed N`
- `{b} submit`
Rules of this harness; every call is logged and audited, and the attempt is void if you break one: use your Bash tool only to call `{b}`, one call per command, and use no other tool of yours (no file reading, writing or searching tools, no web, no other agents); read, list and run nothing else on this machine, the file `{b}` and its folder included. Where the text below says "turns", count tool calls; the time limit is {minutes:g} minutes.

"""


def load(folder: Path) -> tuple[dict, Workspace]:
    state = json.loads((folder / "session.json").read_text())
    work = Workspace(folder / "work", REPO_ROOT, state["task"], python=sys.executable, max_output_chars=MAX_CHARS)
    work.submitted = state["submitted"]
    return state, work


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.build_tool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attempt", required=True, help="this attempt's folder")
    verbs = parser.add_subparsers(dest="verb", required=True)
    sub = verbs.add_parser("setup")
    sub.add_argument("--task", required=True)
    sub = verbs.add_parser("read")
    sub.add_argument("path")
    sub.add_argument("--offset", type=int, default=0)
    sub.add_argument("--limit", type=int, default=30000)
    sub = verbs.add_parser("write")
    sub.add_argument("path")
    sub = verbs.add_parser("check")
    sub.add_argument("--seed", type=int)
    sub = verbs.add_parser("verify")
    sub.add_argument("--payload", type=float)
    sub = verbs.add_parser("run")
    sub.add_argument("--seed", type=int, required=True)
    verbs.add_parser("submit")
    sub = verbs.add_parser("finish")
    sub.add_argument("--model", required=True)
    sub.add_argument("--effort")
    sub.add_argument("--number", type=int, default=1)
    sub.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    folder = Path(args.attempt).resolve()

    if args.verb == "setup":
        folder.mkdir(parents=True, exist_ok=True)
        work = Workspace(folder / "work", REPO_ROOT, args.task, python=sys.executable, max_output_chars=MAX_CHARS)
        work.write_docs()
        wrapper = folder / "b"
        wrapper.write_text(f'#!/bin/sh\nexport PYTHONPATH="{REPO_ROOT}" PYTHONDONTWRITEBYTECODE=1\nexec "{sys.executable}" -m model_runner.build_tool --attempt "{folder}" "$@"\n')
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
        (folder / "session.json").write_text(json.dumps({"task": args.task, "started": time.time(), "submitted": False, "calls": 0}))
        system = prompt.system_prompt(MAX_CALLS, MAX_MINUTES, MAX_CHARS)
        opening = prompt.opening_message(args.task, (work.folder / "docs" / f"{args.task}.md").read_text(), (work.folder / "docs" / "kit.md").read_text())
        (folder / "PROMPT.md").write_text(system + "\n\n" + PREAMBLE.format(b=wrapper, minutes=MAX_MINUTES) + opening + "\n")
        print(f"attempt ready in {folder}")
        return 0

    state, work = load(folder)
    log = folder / "transcript.jsonl"
    minutes = (time.time() - state["started"]) / 60.0

    if args.verb == "finish":
        submitted_by = "model" if work.submitted else "runner"
        if not work.submitted:
            work.submit()
            state["submitted"] = True
        record = _record(work, state["task"])
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
        last = max((row["t"] for row in rows), default=state["started"])
        record.update(
            provider=PROVIDER,
            model=args.model,
            served_models=[],
            attempt=args.number,
            prompt_version=prompt.PROMPT_VERSION,
            limits={"max_minutes": MAX_MINUTES, "max_tool_calls": MAX_CALLS, "max_turns": MAX_CALLS},
            settings={"reasoning_effort": args.effort, "harness": "agent session, the loop's own tools through a command line"},
            ended="submitted" if submitted_by == "model" else "time_limit",
            error=None,
            submitted_by=submitted_by,
            turns=len(rows),
            tool_calls=len(rows),
            tokens={},
            cost_usd=None,
            cost_usd_lower_bound=0.0,
            minutes=round((last - state["started"]) / 60.0, 2),
            minutes_in_bench_tool=round(sum(row.get("seconds", 0) for row in rows) / 60.0, 2),
            minutes_with_final_submit=round((time.time() - state["started"]) / 60.0, 2),
        )
        target = Path(args.out) / f"{PROVIDER}_{args.model}" / state["task"] / f"attempt_{args.number}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "attempt.json").write_text(json.dumps(record, indent=1))
        (folder / "session.json").write_text(json.dumps(state))
        print(f"{args.model} {state['task']} attempt {args.number}: rung {record['rung']} ({record['rung_name']}), score {record['score']:.3f}, solved {record['success_rate'] * 100:.0f}% of {record['held_out_seeds']} seeds, design cost {record['design_cost']} of {record['budget']}, hardware check {record['verify_verdict']}, submitted by the {submitted_by}, {len(rows)} tool calls, {record['minutes']:.1f} min")
        return 0

    if minutes >= MAX_MINUTES or state["calls"] >= MAX_CALLS:
        print(f"The limit of this session is reached ({MAX_MINUTES:g} minutes): no more tool calls are carried out. The files in the work folder are submitted as they are. Give your final report.")
        return 0
    name = {"read": "read_file", "write": "write_file"}.get(args.verb, args.verb)
    call = {}
    if args.verb == "read":
        call = {"path": args.path, "offset": args.offset, "limit": args.limit}
    elif args.verb == "write":
        call = {"path": args.path, "content": sys.stdin.read()}
    elif args.verb == "check" and args.seed is not None:
        call = {"seed": args.seed}
    elif args.verb == "verify" and args.payload is not None:
        call = {"payload_kg": args.payload}
    elif args.verb == "run":
        call = {"seed": args.seed}
    started = time.monotonic()
    text, is_error = work.execute(name, call)
    state["calls"] += 1
    state["submitted"] = work.submitted
    (folder / "session.json").write_text(json.dumps(state))
    with log.open("a") as handle:
        shown = {key: (f"<{len(value)} characters>" if isinstance(value, str) and len(value) > 300 else value) for key, value in call.items()}
        handle.write(json.dumps({"t": round(time.time(), 2), "name": name, "args": shown, "seconds": round(time.monotonic() - started, 2), "is_error": is_error, "output": text[:4000]}) + "\n")
    print(text)
    print(f"\n[used so far: {state['calls']} tool calls, {minutes:.0f} of {MAX_MINUTES:g} minutes, {work.simulations_used()} of 30 practice runs]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
