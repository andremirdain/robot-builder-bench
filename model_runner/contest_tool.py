"""The same three tools, on the same machine, for a contestant that is an agent session.

A model reached through an API is driven by ``contest.run_contest``. A model that runs as an agent
session (a coding-agent product with its own loop) cannot be driven that way, but it can be given the
same working conditions: this command is the three tools of ``contest.TOOLS`` as a command line, so
the session works in the same kind of folder on the same tool machine, under the same jail, with the
same output limit, and every call is logged and audited by the same patterns.

    python -m model_runner.contest_tool --session DIR setup --track first_try
    DIR/t bash 'COMMAND' [--timeout 300]
    DIR/t write PATH < content
    DIR/t read PATH [--offset N] [--limit N]
    python -m model_runner.contest_tool --session DIR finish --model M --effort E --run N --out OUT

``setup`` makes the remote folder with the benchmark's own ``contest`` command and leaves ``PROMPT.md``
(the words every contestant is started with) and the wrapper ``t`` in DIR. ``finish`` scores the
``policy.py`` the session left, once, on the held-out seeds, and files it as a run next to the others.
What still differs from the API loop is the loop itself: the agent product's own system prompt and
turn handling. Say so next to any number.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import stat
import sys
import time
from pathlib import Path

from model_runner import contest

MAX_MINUTES = 60.0
MAX_TOOL_CALLS = 300
PROVIDER = "claude-code-session-same-tools"
OVER = "The session's {minutes:g} minutes are used up: no more tool calls are carried out. Give your final report now."
PREAMBLE = """You are a coding agent. You work in one folder on a remote Linux machine, through three tools and nothing else. You reach them from your Bash tool with the command `{t}`, exactly like this:
- `{t} bash 'COMMAND'` runs a shell command with that remote folder as the working directory and prints what it printed and its exit code (add `--timeout SECONDS` for a long one; default 120, at most 900);
- `{t} write PATH <<'EOF'` followed by the text and a line `EOF` writes a text file in the remote folder;
- `{t} read PATH` reads a text file from the remote folder (`--offset N --limit N` for a part of a long one).
Rules of this harness. Every call is logged and audited afterwards, and the run is void if you break one: use your Bash tool only to call `{t}`, one call per command; use no other tool of yours at all (no file reading, writing, editing or searching tools, no web, no other agents, no pictures); do not read, list, search or write anything on the local machine, the file `{t}` included; run nothing locally.
The task follows, word for word as every contestant gets it. Where it speaks of your working folder, that is the remote folder: `{t} bash` already runs inside it, so use relative paths. Work until it is done, then answer with your final report as plain text; that ends the session.
Limits: {minutes:g} minutes in all. Tool output longer than {chars} characters is cut in the middle. A command that runs longer than its time limit is stopped.

--- the task ---

"""


def load(session: Path) -> dict:
    return json.loads((session / "session.json").read_text())


def log(session: Path, **row) -> None:
    with (session / "transcript.jsonl").open("a") as handle:
        handle.write(json.dumps({"t": round(time.time(), 2), **row}) + "\n")


def calls_so_far(session: Path) -> list[dict]:
    path = session / "transcript.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def command_setup(session: Path, args) -> int:
    session.mkdir(parents=True, exist_ok=True)
    shell = contest.RemoteShell()
    work = contest.Folder(shell, f"c_{secrets.token_hex(4)}")
    opening = work.set_up(args.track)
    (session / "session.json").write_text(json.dumps({"name": work.name, "track": args.track, "started": time.time(), "max_minutes": MAX_MINUTES}, indent=1))
    wrapper = session / "t"
    package_root = Path(__file__).resolve().parent.parent
    wrapper.write_text(
        "#!/bin/sh\n"
        f'export CONTEST_RUNNER_URL="{os.environ["CONTEST_RUNNER_URL"]}" CONTEST_RUNNER_TOKEN_FILE="{os.environ["CONTEST_RUNNER_TOKEN_FILE"]}" PYTHONPATH="{package_root}" PYTHONDONTWRITEBYTECODE=1\n'
        f'exec "{sys.executable}" -m model_runner.contest_tool --session "{session.resolve()}" "$@"\n'
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    (session / "PROMPT.md").write_text(PREAMBLE.format(t=str(wrapper.resolve()), minutes=MAX_MINUTES, chars=work.max_chars) + opening)
    print(f"{work.name} ready; the session's opening words are in {session / 'PROMPT.md'}")
    return 0


def command_tool(session: Path, name: str, args) -> int:
    state = load(session)
    earlier = calls_so_far(session)
    minutes = (time.time() - state["started"]) / 60.0
    if minutes >= state["max_minutes"] or len(earlier) >= MAX_TOOL_CALLS:
        print(OVER.format(minutes=state["max_minutes"]))
        log(session, name=name, refused="limit", minutes=round(minutes, 2))
        return 0
    work = contest.Folder(contest.RemoteShell(), state["name"])
    if name == "bash":
        call = {"command": args.command, "timeout_s": args.timeout}
    elif name == "write_file":
        call = {"path": args.path, "content": sys.stdin.read()}
    else:
        call = {"path": args.path, "offset": args.offset, "limit": args.limit}
    started = time.monotonic()
    text, is_error = work.execute(name, call)
    log(session, name=name, args=call, seconds=round(time.monotonic() - started, 2), is_error=is_error, output=text, flags=work.flags)
    print(text)
    print(f"\n[tool call {len(earlier) + 1}; {minutes:.0f} of {state['max_minutes']:g} minutes used]")
    return 0


def command_finish(session: Path, args) -> int:
    state = load(session)
    shell = contest.RemoteShell()
    work = contest.Folder(shell, state["name"])
    rows = calls_so_far(session)
    done = [row for row in rows if "args" in row]
    policy = shell.get(f"{work.path}/policy.py")
    score = work.score() if policy else {"scored": False, "score_output": "the contestant left no policy.py"}
    folder = Path(args.out) / state["track"] / f"{PROVIDER}_{args.model}_{args.effort or 'default'}" / f"run_{args.run}"
    folder.mkdir(parents=True, exist_ok=True)
    if policy:
        (folder / "policy.py").write_bytes(policy)
    (folder / "transcript.jsonl").write_text((session / "transcript.jsonl").read_text() if rows else "")
    (folder / "PROMPT.md").write_text((session / "PROMPT.md").read_text().replace(str(session.resolve()), "SESSION"))
    last = max((row["t"] for row in rows), default=state["started"])
    record = {
        "name": state["name"],
        "provider": PROVIDER,
        "model": args.model,
        "served_models": [],
        "track": state["track"],
        "run": args.run,
        "prompt_version": contest.PROMPT_VERSION,
        "limits": {"max_minutes": state["max_minutes"], "max_tool_calls": MAX_TOOL_CALLS},
        "settings": {"reasoning_effort": args.effort},
        "ended": "time_limit" if any(row.get("refused") for row in rows) else "final_report",
        "error": None,
        "policy_written": bool(policy),
        "plates": score.get("plates", 10),
        "plates_accepted": score.get("plates_accepted", 0) if score.get("scored") else 0,
        "scored": score.get("scored", False),
        "rules_broken": score.get("rules_broken", {}),
        "turns": None,
        "tool_calls": len(done),
        "tokens": {"output": args.tokens or 0},
        "cost_usd": None,
        "cost_usd_lower_bound": 0.0,
        "minutes": round((last - state["started"]) / 60.0, 2),
        "minutes_in_tools": round(sum(row.get("seconds", 0) for row in done) / 60.0, 2),
        "audit_flags": [flag for row in done for flag in row.get("flags", [])],
        "final_report": args.report or "",
    }
    if score.get("held_out") is not None:
        (folder / "held_out.json").write_text(json.dumps(score["held_out"], indent=1))
    (folder / "run.json").write_text(json.dumps(record, indent=1))
    scored = f"{record['plates_accepted']} of {record['plates']} plates accepted, rules broken: {record['rules_broken'] or 'none'}" if record["scored"] else "not scored (no usable policy.py)"
    print(f"{PROVIDER}:{args.model} ({args.effort}) run {args.run}: {scored}; {len(done)} tool calls, {record['minutes']:.1f} min, {len(record['audit_flags'])} audit flags")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.contest_tool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True, help="local folder that holds this session's record")
    commands = parser.add_subparsers(dest="verb", required=True)
    sub = commands.add_parser("setup")
    sub.add_argument("--track", choices=("first_try", "practice"), default="first_try")
    sub = commands.add_parser("bash")
    sub.add_argument("command")
    sub.add_argument("--timeout", type=int, default=120)
    sub = commands.add_parser("write")
    sub.add_argument("path")
    sub = commands.add_parser("read")
    sub.add_argument("path")
    sub.add_argument("--offset", type=int, default=0)
    sub.add_argument("--limit", type=int, default=20000)
    sub = commands.add_parser("finish")
    sub.add_argument("--model", required=True)
    sub.add_argument("--effort")
    sub.add_argument("--run", type=int, required=True)
    sub.add_argument("--tokens", type=int)
    sub.add_argument("--report")
    sub.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    session = Path(args.session)
    if args.verb == "setup":
        return command_setup(session, args)
    if args.verb == "finish":
        return command_finish(session, args)
    return command_tool(session, {"bash": "bash", "write": "write_file", "read": "read_file"}[args.verb], args)


if __name__ == "__main__":
    raise SystemExit(main())
