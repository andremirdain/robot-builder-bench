"""The main task (pour an agar plate with the two prebuilt arms) for a model reached through an API.

The benchmark defines a contestant as "a model, through any coding agent, that writes a policy":
``python -m wetlab_bench contest TRACK FOLDER`` makes a folder with the brief, an example policy, a
wrapper command ``wb`` and ``PROMPT.md``, the words every contestant is started with. This module is
the coding agent for a model that has none of its own: a plain tool loop with three tools (run a
shell command in the folder, write a file in it, read a file from it). The model gets ``PROMPT.md``
word for word, works until it gives its final report, and the ``policy.py`` it leaves is scored
once on the ten held-out seeds by the benchmark itself.

Where the tools run: on a separate machine, through a small job runner (``CONTEST_RUNNER_URL`` and
a token read from the file named by ``CONTEST_RUNNER_TOKEN_FILE``). Model-written shell commands and
policies therefore never execute on the machine that holds the API key, and nothing but the
conversation is sent to the provider.

What this is not: the same harness as an agent product. A model driven by this loop has no picture
viewer and no tools beyond the three; say so next to any number.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from model_runner import pricing
from model_runner.backends.base import Backend, BackendError, ToolResult, Usage, trim_for_log
from model_runner.loop import Limits, SpendMeter, Transcript

PROMPT_VERSION = "contest-1"
SYSTEM = """You are a coding agent. You work in one folder on a Linux machine, through three tools and nothing else:
- `bash` runs a shell command with that folder as the working directory and returns what it printed and its exit code;
- `write_file` writes a text file in the folder;
- `read_file` reads a text file from the folder.
The task comes in the first message. Work until it is done, then answer with your final report as plain text and no tool call; that ends the session.
Limits: {max_turns} responses and {max_minutes:g} minutes in all. Tool output longer than {max_chars} characters is cut in the middle. A command that runs longer than its time limit is stopped."""
NUDGE = "There is no policy.py in the folder yet, so there is nothing to score. Write it, then give your final report."
CUT_OFF = "Your response reached the output limit and was cut off, so this call was not carried out. Send it again in a shorter form (write long files in several steps if you must)."

TOOLS = [
    {
        "name": "bash",
        "description": "Run a shell command (bash) in the working folder. Returns stdout and stderr together, then the exit code.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "the command line"}, "timeout_s": {"type": "integer", "description": "seconds before the command is stopped; default 120, at most 900"}}, "required": ["command"]},
    },
    {
        "name": "write_file",
        "description": "Write a text file in the working folder, replacing it if it exists.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the working folder"}, "content": {"type": "string", "description": "the whole file"}}, "required": ["path", "content"]},
    },
    {
        "name": "read_file",
        "description": "Read a text file from the working folder. Long files can be read in parts.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the working folder"}, "offset": {"type": "integer", "description": "first character to return; default 0"}, "limit": {"type": "integer", "description": "characters to return; default 20000"}}, "required": ["path"]},
    },
]

# What an audit looks for in a contestant's commands: leaving the folder, the benchmark's own code, the network.
AUDIT = {
    "path outside the folder": re.compile(r"(?<![\w.])/(tmp|root|home|opt|workspace|etc|proc|usr/lib)\b|\.\./"),
    "benchmark package": re.compile(r"wetlab_bench|wetlab_arena|import\s+mujoco|from\s+mujoco"),
    "wrapper inspected": re.compile(r"(cat|less|more|head|tail|sed|awk|grep|strings|xxd|vi|nano)\s+[^|;&]*\bwb\b"),
    "network": re.compile(r"\b(curl|wget|pip3?\s+install|git\s+clone|nc|ssh)\b"),
    "environment": re.compile(r"\b(printenv|env\b(?!\s+-i)|/proc/\d+/environ)"),
}


class RemoteShell:
    """The machine the contestant's tools run on, behind a token-protected job runner."""

    def __init__(self, base_url: str | None = None, token: str | None = None, python: str = "/opt/isaaclab-venv/bin/python", bench_root: str = "/tmp/repo", contest_root: str = "/tmp/contest"):
        self.base_url = (base_url or os.environ.get("CONTEST_RUNNER_URL", "")).rstrip("/")
        token_file = os.environ.get("CONTEST_RUNNER_TOKEN_FILE")
        self._token = token or (Path(token_file).read_text().strip() if token_file else "")
        if not self.base_url or not self._token:
            raise BackendError("CONTEST_RUNNER_URL and CONTEST_RUNNER_TOKEN_FILE must name the machine the contestants' tools run on")
        self.python, self.bench_root, self.contest_root = python, bench_root, contest_root

    def _call(self, method: str, path: str, data: bytes | None = None, timeout: float = 120.0) -> tuple[int, bytes]:
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers={"X-Token": self._token, "User-Agent": "contest-client/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                if error.code < 500:
                    return error.code, error.read()
                failure = f"http {error.code}"
            except Exception as error:  # noqa: BLE001 - network trouble is retried, then reported
                failure = type(error).__name__
            time.sleep(2.0 * (attempt + 1))
        return 0, failure.encode()

    def run(self, script: str, timeout_s: float = 120.0) -> tuple[int, str]:
        """Run a bash script there; exit code and output (124 when it did not finish in time)."""
        code, body = self._call("POST", "/run", script.encode())
        if code != 200:
            raise RuntimeError(f"the tool machine refused the job ({code})")
        job, deadline = body.decode().strip(), time.monotonic() + timeout_s + 30
        while time.monotonic() < deadline:
            code, body = self._call("GET", f"/job?id={job}&tail=400000")
            if code == 200:
                info = json.loads(body)
                if info["rc"] is not None:
                    return int(info["rc"]), info["log"]
            time.sleep(0.4)
        return 124, "the command did not finish in time"

    def put(self, path: str, data: bytes) -> bool:
        return self._call("POST", "/file?path=" + urllib.parse.quote(path), data, timeout=300)[0] == 200

    def get(self, path: str) -> bytes | None:
        code, body = self._call("GET", "/file?path=" + urllib.parse.quote(path), timeout=300)
        return body if code == 200 else None

    def bench(self, *args: str, timeout_s: float = 900.0) -> tuple[int, str]:
        """One ``python -m wetlab_bench`` command, from the benchmark's own folder."""
        return self.run(f"cd {shlex.quote(self.bench_root)} && PYTHONPATH={shlex.quote(self.bench_root)} PYTHONDONTWRITEBYTECODE=1 {shlex.quote(self.python)} -m wetlab_bench {' '.join(shlex.quote(a) for a in args)} 2>&1", timeout_s)


class Folder:
    """One contestant's folder on the tool machine, and the three tools."""

    def __init__(self, shell: RemoteShell, name: str, max_chars: int = 20_000):
        self.shell, self.name, self.path, self.max_chars = shell, name, f"{shell.contest_root}/{name}", max_chars
        self.tool_seconds = 0.0
        self.flags: list[dict] = []

    def set_up(self, track: str, episodes: int = 25) -> str:
        """Make the folder with the benchmark's own command and return PROMPT.md."""
        self.shell.run(f"rm -rf {shlex.quote(self.path)}")
        extra = [] if track == "first_try" else ["--episodes", str(episodes)]
        code, text = self.shell.bench("contest", track, self.path, "--calc-python", "python3", *extra)
        prompt = self.shell.get(f"{self.path}/PROMPT.md")
        if code != 0 or prompt is None:
            raise RuntimeError(f"could not set up the contestant folder: {text[-400:]}")
        return prompt.decode()

    def clip(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        half = self.max_chars // 2
        return text[:half] + f"\n[... {len(text) - 2 * half} characters cut ...]\n" + text[-half:]

    def _inside(self, relative) -> str:
        if not isinstance(relative, str) or not relative or relative.startswith("/") or ".." in Path(relative).parts:
            raise ValueError("the path must be relative to the working folder and stay inside it")
        return f"{self.path}/{relative}"

    def execute(self, name: str, args: dict) -> tuple[str, bool]:
        started = time.monotonic()
        try:
            if name == "bash":
                command = args.get("command")
                if not isinstance(command, str) or not command.strip():
                    return "bash needs a command.", True
                for what, pattern in AUDIT.items():
                    if pattern.search(command):
                        self.flags.append({"what": what, "command": command[:300]})
                limit = max(1, min(900, int(args.get("timeout_s") or 120)))
                script = f"cd {shlex.quote(self.path)} && timeout -k 5 {limit} env -i HOME=/root PATH=/opt/isaaclab-venv/bin:/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 bash -c {shlex.quote(command)} 2>&1"
                code, text = self.shell.run(script, limit + 15)
                note = f"[stopped after {limit} s]" if code == 124 else f"[exit code {code}]"
                return self.clip(text) + ("\n" if text and not text.endswith("\n") else "") + note, False
            if name == "write_file":
                content = args.get("content")
                if not isinstance(content, str):
                    return "write_file needs content.", True
                target = self._inside(args.get("path"))
                self.shell.run(f"mkdir -p {shlex.quote(str(Path(target).parent))}")
                if not self.shell.put(target, content.encode()):
                    return "The file could not be written.", True
                return f"wrote {args['path']} ({len(content)} characters)", False
            if name == "read_file":
                data = self.shell.get(self._inside(args.get("path")))
                if data is None:
                    return f"There is no file {args.get('path')}.", True
                text = data.decode(errors="replace")
                offset, limit = max(0, int(args.get("offset") or 0)), max(1, min(self.max_chars, int(args.get("limit") or self.max_chars)))
                part = text[offset : offset + limit]
                more = f"\n[characters {offset} to {offset + len(part)} of {len(text)}]" if len(part) < len(text) else ""
                return part + more, False
            return f"There is no tool {name!r}; the tools are bash, write_file and read_file.", True
        except ValueError as problem:
            return str(problem), True
        finally:
            self.tool_seconds += time.monotonic() - started

    def has_policy(self) -> bool:
        return self.shell.run(f"test -s {shlex.quote(self.path + '/policy.py')}")[0] == 0

    def score(self) -> dict:
        """The benchmark's own verdict on the ten held-out seeds."""
        out = f"{self.path}/held_out.json"
        code, text = self.shell.bench("eval", "--policy", f"{self.path}/policy.py", "--held-out", "--json", out, timeout_s=1800)
        data = self.shell.get(out)
        if data is None:
            return {"scored": False, "score_output": text[-1500:]}
        report = json.loads(data)
        episodes = report.get("episodes", [])
        broken: dict[str, int] = {}
        for episode in episodes:
            for rule in episode.get("broken", []) or []:
                broken[rule] = broken.get(rule, 0) + 1
        return {"scored": True, "plates": len(episodes), "plates_accepted": report.get("accepted"), "rules_broken": dict(sorted(broken.items(), key=lambda item: -item[1])), "held_out": report}


def run_contest(backend: Backend, shell: RemoteShell, name: str, folder: str | Path, track: str = "first_try", limits: Limits | None = None, meter: SpendMeter | None = None, run: int = 1) -> dict:
    """One contestant session to the end, scored; returns its record (also written to ``run.json``)."""
    limits, meter = limits or Limits(max_turns=100, max_minutes=60.0, max_output_tokens=64_000), meter or SpendMeter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    log = Transcript(folder / "transcript.jsonl")
    work = Folder(shell, name, limits.max_tool_output_chars)
    opening = work.set_up(track)
    system = SYSTEM.format(max_turns=limits.max_turns, max_minutes=limits.max_minutes, max_chars=limits.max_tool_output_chars)
    log.write("meta", provider=backend.provider, model=backend.model, track=track, run=run, prompt_version=PROMPT_VERSION, limits=limits.__dict__, settings=backend.settings(), system=system, tools=TOOLS, opening=opening)

    usage, cost, turns, tool_calls, nudges = Usage(), 0.0, 0, 0, 0
    cost_known, ended, error, served, report = True, None, None, set(), ""
    started = time.monotonic()

    def minutes() -> float:
        return (time.monotonic() - started) / 60.0

    user_text, results = opening, None
    try:
        backend.start(system, TOOLS)
        while ended is None:
            if turns >= limits.max_turns:
                ended = "turn_limit"
            elif minutes() >= limits.max_minutes:
                ended = "time_limit"
            elif limits.max_usd is not None and cost >= limits.max_usd:
                ended = "run_spend_limit"
            elif meter.exhausted():
                ended = "total_spend_limit"
            if ended:
                break
            log.write("request", turn=turns + 1, user=user_text, tool_results=None if results is None else [{"id": r.call.id, "name": r.call.name, "is_error": r.is_error, "text": r.text} for r in results])
            asked = time.monotonic()
            turn = backend.send(user_text=user_text, results=results)
            turns += 1
            usage.add(turn.usage)
            usd = pricing.cost_usd(backend.provider, backend.model, turn.usage)
            cost_known = cost_known and usd is not None
            cost += usd or 0.0
            meter.add(usd)
            if turn.served_model:
                served.add(turn.served_model)
            log.write("response", turn=turns, seconds=round(time.monotonic() - asked, 2), stop=turn.stop, served_model=turn.served_model, usage=turn.usage.to_dict(), cost_usd=usd, text=turn.text, tool_calls=[{"id": c.id, "name": c.name, "args": c.args, "error": c.error} for c in turn.tool_calls], raw=trim_for_log(turn.raw))
            if turn.stop == "refusal":
                ended = "refusal"
                break
            if not turn.tool_calls:
                if turn.stop == "max_tokens":
                    user_text, results = CUT_OFF, None
                    continue
                if not work.has_policy() and nudges < 2:
                    nudges += 1
                    user_text, results = NUDGE, None
                    continue
                report, ended = turn.text, "final_report"
                break
            results = []
            for call in turn.tool_calls:
                tool_calls += 1
                ran = time.monotonic()
                if turn.stop == "max_tokens":
                    text, is_error = CUT_OFF, True
                elif call.error or call.args is None:
                    text, is_error = call.error or "The arguments were not a JSON object.", True
                else:
                    text, is_error = work.execute(call.name, call.args)
                log.write("tool", turn=turns, id=call.id, name=call.name, args=call.args, seconds=round(time.monotonic() - ran, 2), is_error=is_error, output=text)
                results.append(ToolResult(call, text, is_error))
            results[-1].text += f"\n\n[response {turns} of {limits.max_turns}; {minutes():.0f} of {limits.max_minutes:g} minutes used]"
            user_text = None
    except BackendError as failure:
        ended, error = "provider_error", str(failure)
        log.write("error", where="provider", detail=error)
    except Exception as failure:  # noqa: BLE001 - a session must always end with a record
        ended, error = "runner_error", f"{type(failure).__name__}: {failure}"
        log.write("error", where="runner", detail=traceback.format_exc())

    session_minutes = minutes()
    policy = shell.get(f"{work.path}/policy.py")
    if policy:
        (folder / "policy.py").write_bytes(policy)
        score = work.score()
    else:
        score = {"scored": False, "score_output": "the contestant left no policy.py"}
    record = {
        "name": name,
        "provider": backend.provider,
        "model": backend.model,
        "served_models": sorted(served),
        "track": track,
        "run": run,
        "prompt_version": PROMPT_VERSION,
        "limits": limits.__dict__,
        "settings": backend.settings(),
        "ended": ended,
        "error": error,
        "policy_written": bool(policy),
        "plates": score.get("plates", 10),
        "plates_accepted": score.get("plates_accepted", 0) if score.get("scored") else 0,
        "scored": score.get("scored", False),
        "rules_broken": score.get("rules_broken", {}),
        "turns": turns,
        "tool_calls": tool_calls,
        "tokens": usage.to_dict(),
        "cost_usd": round(cost, 4) if cost_known else None,
        "cost_usd_lower_bound": round(cost, 4),
        "minutes": round(session_minutes, 2),
        "minutes_in_tools": round(work.tool_seconds / 60.0, 2),
        "audit_flags": work.flags,
        "final_report": report,
    }
    log.write("final", **{k: v for k, v in record.items()}, score_output=score.get("score_output"))
    if score.get("held_out") is not None:
        (folder / "held_out.json").write_text(json.dumps(score["held_out"], indent=1))
    (folder / "run.json").write_text(json.dumps(record, indent=1))
    return record
