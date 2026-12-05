"""One attempt: one model, one task, one fresh work folder, one tool loop, one submission.

The loop is the same for every provider. It hands the model the task brief and the kit as the
bench tool generates them, executes the tool calls the model makes, and stops when the model
submits or a limit is reached; in the second case it submits whatever is in the work folder, so
every attempt ends with the tool's own verdict on the 20 held-out seeds. Everything that happens
is appended to ``transcript.jsonl`` in the attempt folder.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from model_runner import prompt, pricing
from model_runner.backends.base import Backend, BackendError, ToolResult, Usage, trim_for_log
from model_runner.tools import TOOLS, Workspace

# Mass hung on the end effector for the runner's own `verify` of the final design (kg). The flask
# with 150 mL of agar weighs about 0.35 kg; the lid and the dish are a few grams. Reported only.
VERIFY_PAYLOAD_KG = {"t1_reach": 0.0, "t2_push": 0.02, "t3_lid": 0.01, "t4_carry": 0.35, "t5_pour": 0.35, "t6_plate": 0.35, "t7_protocol": 0.35}


@dataclass
class Limits:
    max_turns: int = 60
    max_minutes: float = 45.0  # wall-clock for the whole session, model and simulation time alike
    max_output_tokens: int = 32_000  # per response, reasoning included
    max_tool_output_chars: int = 20_000
    max_idle_turns: int = 3  # responses in a row without a tool call before the session is closed
    max_usd: float | None = None  # per attempt; None for no limit


class SpendMeter:
    """Dollars spent across all attempts of one benchmark run, with a hard stop."""

    def __init__(self, cap_usd: float | None = None):
        self.cap_usd = cap_usd
        self.spent = 0.0
        self._lock = threading.Lock()

    def add(self, usd: float | None) -> None:
        with self._lock:
            self.spent += usd or 0.0

    def exhausted(self) -> bool:
        return self.cap_usd is not None and self.spent >= self.cap_usd


class Transcript:
    def __init__(self, path: Path):
        self.path = path
        self.started = time.monotonic()

    def write(self, kind: str, **fields) -> None:
        row = {"t": round(time.monotonic() - self.started, 2), "kind": kind, **fields}
        with self.path.open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")


def run_attempt(backend: Backend, task_id: str, folder: str | Path, repo_root: str | Path, limits: Limits | None = None, meter: SpendMeter | None = None, attempt: int = 0, python: str | None = None) -> dict:
    """Run one attempt to the end and return its record (also written to ``attempt.json``)."""
    limits, meter = limits or Limits(), meter or SpendMeter()
    folder = Path(folder)
    work = Workspace(folder / "work", repo_root, task_id, python=python, max_output_chars=limits.max_tool_output_chars)
    log = Transcript(folder / "transcript.jsonl")
    work.write_docs()
    system = prompt.system_prompt(limits.max_turns, limits.max_minutes, limits.max_tool_output_chars)
    opening = prompt.opening_message(task_id, (work.folder / "docs" / f"{task_id}.md").read_text(), (work.folder / "docs" / "kit.md").read_text())
    log.write("meta", provider=backend.provider, model=backend.model, task=task_id, attempt=attempt, prompt_version=prompt.PROMPT_VERSION, limits=limits.__dict__, settings=backend.settings(), system=system, tools=TOOLS)

    usage, cost, turns, idle, tool_calls = Usage(), 0.0, 0, 0, 0
    cost_known, ended, error, served = True, None, None, set()
    started = time.monotonic()

    def minutes() -> float:
        return (time.monotonic() - started) / 60.0

    def status() -> str:
        return prompt.status_line(turns, limits.max_turns, minutes(), limits.max_minutes, work.simulations_used())

    user_text, results = opening, None
    try:
        backend.start(system, TOOLS)
        while ended is None:
            if turns >= limits.max_turns:
                ended = "turn_limit"
            elif minutes() >= limits.max_minutes:
                ended = "time_limit"
            elif limits.max_usd is not None and cost >= limits.max_usd:
                ended = "attempt_spend_limit"
            elif meter.exhausted():
                ended = "run_spend_limit"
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
                idle += 1
                if idle >= limits.max_idle_turns:
                    ended = "stopped_calling_tools"
                    break
                user_text, results = (prompt.CUT_OFF if turn.stop == "max_tokens" else prompt.NUDGE) + "\n" + status(), None
                continue
            idle, results = 0, []
            for call in turn.tool_calls:
                tool_calls += 1
                ran = time.monotonic()
                if turn.stop == "max_tokens":
                    text, is_error = prompt.CUT_OFF, True
                elif call.error or call.args is None:
                    text, is_error = call.error or "The arguments were not a JSON object.", True
                else:
                    text, is_error = work.execute(call.name, call.args)
                log.write("tool", turn=turns, id=call.id, name=call.name, args=_short_args(call.args), seconds=round(time.monotonic() - ran, 2), is_error=is_error, output=text)
                results.append(ToolResult(call, text, is_error))
            if work.submitted:
                ended = "submitted"
                break
            results[-1].text += "\n\n" + status()
            user_text = None
    except BackendError as failure:
        ended, error = "provider_error", str(failure)
        log.write("error", where="provider", detail=error)
    except Exception as failure:  # noqa: BLE001 - an attempt must always end with a record
        ended, error = "runner_error", f"{type(failure).__name__}: {failure}"
        log.write("error", where="runner", detail=traceback.format_exc())

    session_minutes = minutes()
    submitted_by = "model" if work.submitted else "runner"
    if not work.submitted:
        text, _ = work.submit()
        log.write("runner_submit", reason=ended, output=text)
    record = _record(work, task_id)
    record.update(
        provider=backend.provider,
        model=backend.model,
        served_models=sorted(served),
        attempt=attempt,
        prompt_version=prompt.PROMPT_VERSION,
        limits=limits.__dict__,
        settings=backend.settings(),
        ended=ended,
        error=error,
        submitted_by=submitted_by,
        turns=turns,
        tool_calls=tool_calls,
        tokens=usage.to_dict(),
        cost_usd=round(cost, 4) if cost_known else None,
        cost_usd_lower_bound=round(cost, 4),
        minutes=round(session_minutes, 2),
        minutes_in_bench_tool=round(work.sim_seconds / 60.0, 2),
        minutes_with_final_submit=round(minutes(), 2),
    )
    log.write("final", **record)
    (folder / "attempt.json").write_text(json.dumps(record, indent=1))
    return record


def _short_args(args) -> dict | None:
    """Arguments for the log; file contents are already in the response row and the work folder."""
    if not isinstance(args, dict):
        return None
    return {k: (f"<{len(v)} characters>" if isinstance(v, str) and len(v) > 300 else v) for k, v in args.items()}


def _record(work: Workspace, task_id: str) -> dict:
    """What the bench tool itself says about the final files."""
    try:
        summary = json.loads((work.folder / f"submission_{task_id}.json").read_text())
    except (OSError, ValueError):
        summary = {}
    design_exists, controller_exists = (work.folder / "design.json").is_file(), (work.folder / "controller.py").is_file()
    verdict, verify_text = None, None
    if design_exists and summary.get("rung", 0) >= 2:
        _, verify_text = work.rbb("verify", "design.json", "--payload", repr(VERIFY_PAYLOAD_KG.get(task_id, 0.0)))
        verdict = next((line.split("VERDICT:", 1)[1].strip() for line in verify_text.splitlines() if line.startswith("VERDICT:")), "no verdict")
    episodes = summary.get("episodes", [])
    return {
        "task": task_id,
        "kit_version": summary.get("kit_version"),
        "rung": summary.get("rung", 0),
        "rung_name": summary.get("rung_name", "unreadable"),
        "score": summary.get("mean_score", 0.0),
        "score_ci95": summary.get("ci95"),
        "success_rate": summary.get("success_rate", 0.0),
        "held_out_seeds": len(summary.get("seeds", [])),
        "design_cost": summary.get("cost"),
        "budget": summary.get("budget"),
        "parts": summary.get("parts"),
        "practice_runs_used": work.simulations_used(),
        "verify_verdict": verdict,
        "verify_payload_kg": VERIFY_PAYLOAD_KG.get(task_id, 0.0),
        "design_written": design_exists,
        "controller_written": controller_exists,
        "episode_endings": {ending: sum(1 for row in episodes if row.get("ended") == ending) for ending in sorted({row.get("ended") for row in episodes})},
        "first_reasons": (episodes[0].get("reasons") if episodes else None),
    }
