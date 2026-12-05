"""The camera loop (``vision_loop``) for a model reached through an API.

    python -m model_runner.vision_api --model openai/gpt-6.2-astra --effort high \
        --seeds 1000 1001 --sensors rgb rgbd --root DIR --label astra --out bench_runs/vision

An agent session drives ``vision_loop`` from its shell and opens each picture file itself. A model
behind an API gets the same bench, the same words and the same pictures; the bench's commands are
function tools, and the picture a call makes is sent as an image in the message right after the
function's result. Every experiment is one conversation and one attempt at one plate. Nothing but the
task text, the bench's own output and the pictures goes to the provider: no local path, no name.
Episodes run side by side, one thread each; the bench itself runs in a subprocess per call.

Each experiment leaves ``run.json`` under ``--out``: the model, the settings, turns, tokens, dollars,
and under ``verdict`` the bench's own result record with the time-score fields
(``wetlab_bench.score.result_record``). ``scripts/summarize_camera_loop.py`` makes the table from them.

The key is read from the environment, or from a private file of KEY=VALUE lines (``MODEL_RUNNER_ENV``,
default ``~/.config/llm-bench/gateway.env``). It is never printed or logged.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from model_runner.backends.base import BackendError
from model_runner.backends.openrouter_backend import OpenRouterBackend

ROOT = Path(__file__).resolve().parents[1]  # the checkout: the folder that holds model_runner and wetlab_bench
SYSTEM = "You are a contestant in a robotics benchmark. Do the task you are given, with the functions provided and nothing else."
FAULT = "The bench had an internal fault; this call was not carried out."
LOCAL_PATH = re.compile(r"/(?:Users|home|private|tmp|var|root|mnt|opt)/")  # the start of a path on this machine; none may reach a provider
PRINT, SPEND = threading.Lock(), threading.Lock()
spent = {"usd": 0.0}


def say(text: str) -> None:
    with PRINT:
        print(time.strftime("%H:%M:%S ") + text, flush=True)


def load_env_file() -> None:
    """Read KEY=VALUE lines from the private file, without replacing what the environment already has."""
    path = Path(os.environ.get("MODEL_RUNNER_ENV", "~/.config/llm-bench/gateway.env")).expanduser()
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#") and key not in os.environ:
            os.environ[key] = value.strip().strip("'\"")


def tools(sensors: str) -> list[dict]:
    nothing = {"type": "object", "properties": {}}
    out = [
        {"name": "look", "description": "Pictures of the bench as it is now. No simulated time passes.", "parameters": nothing},
        {"name": "move", "description": "Carry out a motion (at most 3 simulated seconds per call), then get pictures.", "parameters": {"type": "object", "properties": {"segments": {"type": "array", "items": {"type": "object"}, "description": "One or more motion segments, carried out one after the other, each as the task describes."}}, "required": ["segments"]}},
        {"name": "done", "description": "Say you have finished: the plate stands for 8 s and is judged. Call it once, at the very end.", "parameters": nothing},
    ]
    if sensors == "rgbd":
        out.insert(2, {"name": "point", "description": "What the depth camera measures at pixels of one camera's 400 x 400 view: points in the bench frame. No simulated time passes.", "parameters": {"type": "object", "properties": {"camera": {"type": "string", "enum": ["front", "top", "wrist_pour", "wrist_lid"]}, "pixels": {"type": "array", "items": {"type": "number"}, "description": "A flat list U, V, U, V, ... of up to 20 pixels."}}, "required": ["camera", "pixels"]}})
    return out


def api_prompt(folder: Path, sensors: str) -> str:
    """The words of PROMPT.md with the shell command replaced by the function tools."""
    text, v = (folder / "PROMPT.md").read_text(), str(folder / "v")
    start, end = text.index("Your only tools:"), text.index("Every call is logged.") + len("Every call is logged.")
    block = (
        "Your only tools are these functions:\n"
        "- `look()` gives pictures of the bench as it is now; no time passes.\n"
        "- `move(segments)` carries out a motion (at most 3 simulated seconds per call), then gives pictures. `segments` is a list of one or more of the segments described below.\n"
        "- `done()` says you have finished: the plate stands for 8 s and is judged. Call it once, at the very end.\n"
        "Call one function at a time. Every call is logged."
    )
    text = text[:start] + block + text[end:]
    text = text.replace("and the path of one JPEG. The JPEG shows", "and one JPEG, which comes as an image in the message right after the function's result. The JPEG shows")
    text = text.replace(f"`{v} point CAMERA U V [U V ...]`", "The function `point(camera, pixels)`, with `pixels` a flat list `[U, V, U, V, ...]`,")
    text = re.sub(re.escape(v) + r" move '(.*?)'", r"move(segments=[\1])", text)
    text = text.replace(f"{v} ", "")
    if v in text or str(folder) in text or str(Path.home()) in text or LOCAL_PATH.search(text):
        raise RuntimeError("the prompt still holds a local path")
    return text


def bench(folder: Path, *args: str) -> tuple[str, Path | None, str]:
    """One command of the experiment's own command line: (text for the model, picture, what went wrong)."""
    try:
        done = subprocess.run([str(folder / "v"), *args], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return FAULT, None, "timeout"
    if done.returncode != 0:
        return FAULT, None, done.stderr[-2000:]
    lines, picture = [], None
    for line in done.stdout.splitlines():
        if line.startswith("picture: "):
            picture = Path(line[len("picture: ") :])
        else:
            lines.append(line)
    return "\n".join(lines).replace(str(folder), "").strip() or "(no output)", picture, ""


def carry_out(folder: Path, sensors: str, call) -> tuple[str, Path | None, str]:
    if call.args is None:
        return f"not carried out: {call.error}", None, ""
    if call.name in ("look", "done"):
        return bench(folder, call.name)
    if call.name == "move":
        motion = call.args.get("segments", call.args.get("motion"))
        if isinstance(motion, str):
            try:
                motion = json.loads(motion)
            except ValueError:
                return "not carried out: segments is not valid JSON", None, ""
        if motion is None:
            return "not carried out: give segments, a list of motion segments", None, ""
        return bench(folder, "move", json.dumps(motion))
    if call.name == "point" and sensors == "rgbd":
        pixels = call.args.get("pixels") or []
        flat = [value for item in pixels for value in (item if isinstance(item, list) else [item])]
        if not flat or not all(isinstance(value, (int, float)) for value in flat):
            return "not carried out: give pixels as a flat list U, V, U, V, ...", None, ""
        return bench(folder, "point", str(call.args.get("camera")), *[str(value) for value in flat])
    return f"not carried out: there is no function {call.name!r}", None, ""


def episode(args, seed: int, sensors: str) -> dict:
    name = f"{args.label}_{seed}" if sensors == "rgb" else f"{args.label}_{sensors}_{seed}"
    folder = Path(args.root).resolve() / name
    if (folder / "episode.json").exists():
        raise RuntimeError(f"{name} exists already; an experiment is never run twice in one folder")
    here = {**os.environ, "PYTHONPATH": os.pathsep.join(part for part in (str(ROOT), os.environ.get("PYTHONPATH", "")) if part)}
    subprocess.run([sys.executable, "-m", "model_runner.vision_loop", "--dir", str(folder), "new", "--seed", str(seed), "--sensors", sensors], check=True, capture_output=True, text=True, env=here)
    record_dir = Path(args.out) / f"openrouter_{re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)}_{args.effort or 'default'}" / name
    record_dir.mkdir(parents=True, exist_ok=True)
    prompt = api_prompt(folder, sensors)
    (record_dir / "PROMPT.md").write_text(prompt)
    backend = OpenRouterBackend(args.model, args.max_output_tokens, reasoning_effort=args.effort)
    backend.start(SYSTEM, tools(sensors))
    started, cost, turns, calls, served, ended, error, after_end = time.time(), 0.0, 0, 0, set(), None, None, 0
    usage_total: dict[str, int] = {}

    def finished() -> bool:
        return json.loads((folder / "episode.json").read_text())["finished"]

    with (record_dir / "transcript.jsonl").open("a") as log:
        try:
            turn = backend.send(user_text=prompt)
            while True:
                turns += 1
                charged = turn.usage.reported_cost_usd or 0.0
                cost += charged
                with SPEND:
                    spent["usd"] += charged
                    total = spent["usd"]
                served.add(turn.served_model)
                used = {key: value for key, value in dataclasses.asdict(turn.usage).items() if isinstance(value, int)}
                for key, value in used.items():
                    usage_total[key] = usage_total.get(key, 0) + value
                log.write(json.dumps({"t": round(time.time() - started, 1), "turn": turns, "text": turn.text, "calls": [{"name": call.name, "args": call.args} for call in turn.tool_calls], "stop": turn.stop, "usage": used, "usd": charged}) + "\n")
                log.flush()
                say(f"{name} turn {turns}: {', '.join(call.name for call in turn.tool_calls) or 'no call (' + turn.stop + ')'}; ${cost:.2f}, {(time.time() - started) / 60:.1f} min")
                if not turn.tool_calls:
                    ended = "final_report" if turn.stop == "end" else turn.stop
                    break
                if cost >= args.max_usd_per_episode or total >= args.max_usd:
                    ended = "spend_limit"
                    break
                if (time.time() - started) / 60.0 > args.max_minutes:
                    ended = "time_limit"
                    break
                pictures = []
                for call in turn.tool_calls:
                    calls += 1
                    text, picture, fault = carry_out(folder, sensors, call)
                    backend.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                    if picture is not None and picture.is_file():
                        pictures.append(picture)
                    log.write(json.dumps({"t": round(time.time() - started, 1), "result_of": call.name, "output": text, "picture": picture.name if picture else None, "fault": fault or None}) + "\n")
                if finished():
                    after_end += 1
                    if after_end > 2:
                        ended = "episode_over"
                        break
                if pictures:
                    content = [{"type": "text", "text": "The picture from that call." if len(pictures) == 1 else "The pictures from those calls, in order."}]
                    content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()}} for path in pictures]
                    turn = backend.send(user_text=content)
                else:
                    turn = backend.send(results=[])
        except BackendError as problem:
            ended, error = "error", str(problem)
        except Exception as problem:  # the record is still written
            ended, error = "error", f"{type(problem).__name__}: {problem}".replace(str(folder), "")
    done_by = "model"
    if not finished():
        done_by = "runner"
        bench(folder, "done")
    verdict_file = folder.parent / "_results" / f"{name}.json"
    verdict = json.loads(verdict_file.read_text()) if verdict_file.is_file() else None
    record = {
        "name": name,
        "provider": "openrouter",
        "model": args.model,
        "served_models": sorted(model for model in served if model),
        "settings": backend.settings(),
        "seed": seed,
        "sensors": sensors,
        "ended": ended,
        "error": error,
        "done_called_by": done_by,
        "turns": turns,
        "tool_calls": calls,
        "tokens": usage_total,
        "cost_usd": round(cost, 4),
        "minutes": round((time.time() - started) / 60.0, 2),
        "verdict": verdict,
    }
    (record_dir / "run.json").write_text(json.dumps(record, indent=1))
    judged = verdict["episodes"][0] if verdict else None
    kept = f"{judged['rules_kept']} of {len(judged['rules'])} rules kept, plate {'accepted' if judged['passed'] else 'rejected'}" if judged else "no verdict"
    say(f"FINISHED {name}: {kept}; ended {ended}{' (' + error + ')' if error else ''}, done called by the {done_by}, {turns} turns, ${cost:.2f}, {record['minutes']:.1f} min")
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_runner.vision_api", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--sensors", nargs="+", choices=("rgb", "rgbd"), default=["rgb"])
    parser.add_argument("--root", required=True, help="where the experiments' own folders go")
    parser.add_argument("--label", required=True, help="first part of each experiment's name")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-output-tokens", type=int, default=64000)
    parser.add_argument("--max-minutes", type=float, default=66.0)
    parser.add_argument("--max-usd", type=float, required=True, help="all episodes of this process together")
    parser.add_argument("--max-usd-per-episode", type=float, required=True)
    args = parser.parse_args(argv)
    load_env_file()
    jobs = [(seed, sensors) for sensors in args.sensors for seed in args.seeds]
    say(f"{len(jobs)} episodes of {args.model} ({args.effort or 'default'} reasoning), all at once; spending stops at ${args.max_usd:.0f} in all, ${args.max_usd_per_episode:.0f} per episode")
    threads = []
    for seed, sensors in jobs:

        def work(seed=seed, sensors=sensors) -> None:
            try:
                episode(args, seed, sensors)
            except Exception as problem:
                say(f"FAILED {args.label} {sensors} {seed}: {type(problem).__name__}: {problem}")

        thread = threading.Thread(target=work)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    say(f"all episodes over; ${spent['usd']:.2f} charged in all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
