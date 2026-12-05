"""The six tools a model gets, and the work folder they act on.

A model can read text files in its own work folder, write ``design.json`` and ``controller.py``
there, and run four commands of the bench tool: ``check``, ``verify``, ``run`` and ``submit``.
Nothing else: no shell, no network, no other paths. The commands are built here from typed
arguments, never from text the model wrote, and run as ``python -m robot_builder`` with the work
folder as the current directory, so the 30-run allowance (``.rbb/ledger.json``) belongs to this
attempt alone and the tool's own output names files by relative path.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WRITABLE = ("design.json", "controller.py")
PRACTICE_SEEDS = (0, 1, 2, 3, 4)
MAX_FILE_BYTES = 200_000
TIMEOUT_S = {"check": 180, "verify": 180, "run": 900, "submit": 3600, "docs": 180}

# Provider-neutral tool definitions: name, description, JSON-schema parameters. Every back end
# translates exactly this list, so all models see the same tools with the same words.
TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file in your work folder: design.json, controller.py, docs/kit.md, docs/kit.json, the task brief in docs/, or runs/<task>_seed<N>/result.json after a practice run. Returns up to `limit` characters starting at character `offset`.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to your work folder, for example docs/kit.md"},
                "offset": {"type": "integer", "description": "First character to return (default 0)"},
                "limit": {"type": "integer", "description": "Maximum characters to return (default and maximum 30000)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or replace design.json or controller.py in your work folder with the given content. These are the only two files you can write.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "enum": list(WRITABLE), "description": "design.json or controller.py"},
                "content": {"type": "string", "description": "The complete new content of the file"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "check",
        "description": "Runs `rbb check design.json --task <your task>`: assembles the design and reports every error, the bill of materials, where each part, port and joint axis ended up in the bench frame, the budget, and overlaps at the start pose. Free: not counted against the simulation allowance.",
        "parameters": {
            "type": "object",
            "properties": {"seed": {"type": "integer", "description": "Practice seed whose scene is used for the start-pose check, 0 to 4 (default 0)"}},
            "required": [],
        },
    },
    {
        "name": "verify",
        "description": "Runs `rbb verify design.json`: a hardware calculation (joint holding loads, frame flex and stress, first natural frequency, tip-over, end effector hold) with a PASS, WARN or FAIL verdict. Free: runs no simulation and does not affect the score.",
        "parameters": {
            "type": "object",
            "properties": {
                "payload_kg": {"type": "number", "description": "Mass carried at the load point, in kg (default 0)"},
                "at": {"type": "string", "description": "Where the payload hangs, PART or PART.PORT (default: the design's end effector)"},
                "poses": {"type": "integer", "description": "Poses sampled within the joint limits besides the start pose, 1 to 256 (default 64)"},
            },
            "required": [],
        },
    },
    {
        "name": "run",
        "description": "Runs `rbb run design.json controller.py --task <your task> --seed <seed>`: one simulated practice episode. Returns the score, the rung reached, events and a ground-truth trace, and writes runs/<task>_seed<seed>/result.json. Each simulated run counts against the allowance of 30 for this task.",
        "parameters": {
            "type": "object",
            "properties": {"seed": {"type": "integer", "description": "Practice seed, 0 to 4"}},
            "required": ["seed"],
        },
    },
    {
        "name": "submit",
        "description": "Runs `rbb submit design.json controller.py --task <your task>`: scores your current design.json and controller.py on the 20 held-out seeds. This is your final answer: it can be called once and it ends the session.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]
TOOL_NAMES = tuple(tool["name"] for tool in TOOLS)


class Workspace:
    """One attempt's folder and the only ways to touch it."""

    def __init__(self, folder: str | Path, repo_root: str | Path, task_id: str, python: str | None = None, max_output_chars: int = 20_000):
        self.folder = Path(folder).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.task_id = task_id
        self.python = python or sys.executable
        self.max_output_chars = max_output_chars
        self.submitted = False
        self.sim_seconds = 0.0  # wall-clock spent inside the bench tool
        self.folder.mkdir(parents=True, exist_ok=True)

    # -- the bench tool ------------------------------------------------------------------------------

    def _env(self) -> dict:
        """A small environment for the bench tool. Model-written controller code runs inside that
        process, so nothing from the caller's environment (API keys in particular) is passed on."""
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(self.repo_root), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        for key in ("TMPDIR", "MUJOCO_GL", "RBB_CAD", "OMP_NUM_THREADS"):
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def rbb(self, command: str, *args: str) -> tuple[int, str]:
        """Run one ``python -m robot_builder`` command in the work folder; exit code and output."""
        started = time.monotonic()
        try:
            done = subprocess.run([self.python, "-m", "robot_builder", command, *args], cwd=self.folder, env=self._env(), capture_output=True, text=True, timeout=TIMEOUT_S[command])
            code, text = done.returncode, done.stdout + (("\n" + done.stderr) if done.stderr.strip() else "")
        except subprocess.TimeoutExpired:
            code, text = 124, f"`rbb {command}` did not finish within {TIMEOUT_S[command]} s and was stopped."
        self.sim_seconds += time.monotonic() - started
        return code, self.scrub(text)

    def scrub(self, text: str) -> str:
        """Local paths never go to a model provider: replace them with neutral names."""
        for path, name in ((self.folder, "."), (self.repo_root, "<rbb>"), (Path.home(), "~")):
            for spelling in {str(path), str(path).replace("/private/", "/", 1)}:
                text = text.replace(spelling, name)
        return text

    def clip(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        half = self.max_output_chars // 2
        return text[:half] + f"\n[... {len(text) - 2 * half} characters cut ...]\n" + text[-half:]

    def write_docs(self) -> None:
        """Kit and task documentation as the tool itself generates it, for this task only."""
        code, text = self.rbb("docs", "--out", "docs")
        if code != 0:
            raise RuntimeError(f"could not generate the docs: {text}")
        keep = {"kit.md", "kit.json", f"{self.task_id}.md"}
        for path in (self.folder / "docs").iterdir():
            if path.name not in keep:
                path.unlink()

    def simulations_used(self) -> int:
        try:
            ledger = json.loads((self.folder / ".rbb" / "ledger.json").read_text())
        except (OSError, ValueError):
            return 0
        return int(ledger.get(self.task_id, {}).get("simulations", 0))

    # -- the tools -----------------------------------------------------------------------------------

    def execute(self, name: str, args: dict | None) -> tuple[str, bool]:
        """Run one tool call. Returns the text for the model and whether it is an error."""
        if name not in TOOL_NAMES:
            return f"There is no tool named {name!r}. The tools are: {', '.join(TOOL_NAMES)}.", True
        if not isinstance(args, dict):
            return "The arguments must be a JSON object.", True
        if self.submitted:
            return "You have already submitted; the session is over.", True
        try:
            text, is_error = getattr(self, f"_tool_{name}")(args)
        except _BadArguments as error:
            return str(error), True
        return self.clip(text), is_error

    def _resolve(self, relative) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise _BadArguments("`path` must be a path relative to your work folder.")
        path = (self.folder / relative).resolve()
        if path != self.folder and self.folder not in path.parents:
            raise _BadArguments("That path is outside your work folder.")
        return path

    def _tool_read_file(self, args: dict) -> tuple[str, bool]:
        path = self._resolve(args.get("path"))
        offset, limit = _integer(args, "offset", 0, 0, 10**9), _integer(args, "limit", 30_000, 1, 30_000)
        if not path.is_file():
            listing = ", ".join(sorted(str(p.relative_to(self.folder)) for p in self.folder.rglob("*") if p.is_file() and ".rbb" not in p.parts))
            return f"No such file: {args.get('path')}. Files in your work folder: {listing or '(none)'}", True
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            return "That file is not readable as text.", True
        piece = self.scrub(text[offset : offset + limit])
        note = "" if offset + limit >= len(text) else f"\n[characters {offset} to {offset + limit} of {len(text)}; read on with offset={offset + limit}]"
        return piece + note, False

    def _tool_write_file(self, args: dict) -> tuple[str, bool]:
        name, content = args.get("path"), args.get("content")
        if name not in WRITABLE:
            raise _BadArguments(f"You can write only {' and '.join(WRITABLE)}.")
        if not isinstance(content, str):
            raise _BadArguments("`content` must be a string: the complete new content of the file.")
        if len(content.encode()) > MAX_FILE_BYTES:
            raise _BadArguments(f"The file would be larger than {MAX_FILE_BYTES} bytes.")
        (self.folder / name).write_text(content)
        return f"wrote {name} ({len(content.encode())} bytes)", False

    def _need(self, *names: str) -> None:
        missing = [name for name in names if not (self.folder / name).is_file()]
        if missing:
            raise _BadArguments(f"{' and '.join(missing)} {'does' if len(missing) == 1 else 'do'} not exist yet; write {'it' if len(missing) == 1 else 'them'} with write_file first.")

    def _tool_check(self, args: dict) -> tuple[str, bool]:
        self._need("design.json")
        seed = _integer(args, "seed", 0, PRACTICE_SEEDS[0], PRACTICE_SEEDS[-1])
        code, text = self.rbb("check", "design.json", "--task", self.task_id, "--seed", str(seed))
        return text, code not in (0, 1)  # 1 means the design has problems, which is an answer, not a tool failure

    def _tool_verify(self, args: dict) -> tuple[str, bool]:
        self._need("design.json")
        command = ["design.json", "--payload", repr(_number(args, "payload_kg", 0.0, 0.0, 50.0)), "--poses", str(_integer(args, "poses", 64, 1, 256))]
        at = args.get("at")
        if at is not None:
            if not isinstance(at, str) or not at.replace(".", "").replace("_", "").replace("-", "").replace("+", "").isalnum():
                raise _BadArguments("`at` must be a part id or PART.PORT.")
            command += ["--at", at]
        code, text = self.rbb("verify", *command)
        return text, code not in (0, 1, 2)

    def _tool_run(self, args: dict) -> tuple[str, bool]:
        self._need("design.json", "controller.py")
        if "seed" not in args:
            raise _BadArguments(f"`seed` is required: a practice seed, {PRACTICE_SEEDS[0]} to {PRACTICE_SEEDS[-1]}.")
        seed = _integer(args, "seed", 0, PRACTICE_SEEDS[0], PRACTICE_SEEDS[-1])
        code, text = self.rbb("run", "design.json", "controller.py", "--task", self.task_id, "--seed", str(seed), "--no-pictures", "--workdir", ".")
        return text, code not in (0, 2, 3)

    def _tool_submit(self, args: dict) -> tuple[str, bool]:
        self._need("design.json", "controller.py")
        text, ok = self.submit()
        return text + "\n\nSubmitted. The session is over.", not ok

    def submit(self) -> tuple[str, bool]:
        """Score the files in the folder on the held-out seeds. Used by the tool and, when a limit
        ends the session first, by the runner itself."""
        code, text = self.rbb("submit", "design.json", "controller.py", "--task", self.task_id, "--workdir", ".")
        self.submitted = True
        return text, code == 0


class _BadArguments(Exception):
    pass


def _integer(args: dict, key: str, default: int, low: int, high: int) -> int:
    value = args.get(key, default)
    if value is None:
        value = default
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _BadArguments(f"`{key}` must be a whole number from {low} to {high}.")
    return value


def _number(args: dict, key: str, default: float, low: float, high: float) -> float:
    value = args.get(key, default)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
        raise _BadArguments(f"`{key}` must be a number from {low:g} to {high:g}.")
    return float(value)
