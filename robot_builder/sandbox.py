"""Load a contestant's controller and keep it to the interface.

A controller is one Python file:

    def setup(info):        # optional, called once before the first step
        ...
    def step(obs):          # called every control period (20 ms of simulated time)
        return {"shoulder": 0.4, "grip": 0.03}   # one command per actuated part, by part id

or a class ``Controller`` with ``__init__(self, info)`` and ``step(self, obs)``.

The checks here stop accidents and casual shortcuts (reading files, importing the simulator,
reaching into the harness). They are not a security boundary: run untrusted submissions in a
container.
"""

from __future__ import annotations

import ast
import builtins
import math
import time

ALLOWED_IMPORTS = {"math", "numpy", "collections", "dataclasses", "itertools", "functools", "typing", "enum", "bisect", "heapq", "copy", "statistics"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr", "exit", "quit", "help", "memoryview"}
MAX_SOURCE_BYTES = 200_000


class ControllerError(Exception):
    """The controller file is unusable or misbehaved."""


class MissingReading(KeyError):
    """The controller asked ``obs`` for an actuator or a sensor the design does not have."""

    def __str__(self) -> str:  # a KeyError prints the repr of its argument; this one is a sentence
        return str(self.args[0])


class Readings(dict):
    """``obs["joints"]`` and ``obs["sensors"]``: plain dicts that say what they hold when asked for something else."""

    def __init__(self, values: dict, what: str, fix: str):
        super().__init__(values)
        self._what, self._fix = what, fix

    def __missing__(self, key):
        have = ", ".join(f'"{name}"' for name in self) or "none"
        raise MissingReading(f'obs["{self._what}"] has no "{key}": the {self._what} of this design are {have}. {self._fix}')


def describe_error(error: BaseException, name: str = "controller.py") -> str:
    """One line for a contestant: the exception and the lines of their own file it passed through.
    Frames of the harness are left out; they say nothing about the controller and name local paths."""
    frames = []
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == name:
            frames.append(f"line {trace.tb_lineno} in {trace.tb_frame.f_code.co_name}")
        trace = trace.tb_next
    where = f" ({name} " + ", then ".join(frames[-3:]) + ")" if frames else ""
    return f"{type(error).__name__}: {error}{where}"


def check_source(source: str) -> list[str]:
    """Static problems with a controller file, as a list of messages (empty when acceptable)."""
    problems = []
    if len(source.encode()) > MAX_SOURCE_BYTES:
        problems.append(f"controller is larger than {MAX_SOURCE_BYTES} bytes")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"syntax error on line {error.lineno}: {error.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {node.lineno}: import of '{alias.name}' is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"line {node.lineno}: import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {node.lineno}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in ("__init__", "__name__", "__class__", "__dict__", "__len__", "__post_init__"):
            problems.append(f"line {node.lineno}: access to '{node.attr}' is not allowed")
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    if "step" not in names and "Controller" not in names:
        problems.append("the file must define step(obs) or a class Controller with a step(self, obs) method")
    return problems


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed in a controller")
    return builtins.__import__(name, globals, locals, fromlist, level)


class LoadedController:
    """A controller ready to run, with its time accounted."""

    def __init__(self, source: str, name: str = "controller.py"):
        problems = check_source(source)
        if problems:
            raise ControllerError("; ".join(problems))
        safe = {k: getattr(builtins, k) for k in dir(builtins) if not k.startswith("_") and k not in FORBIDDEN_NAMES}
        safe["__import__"] = _restricted_import
        safe["__build_class__"] = builtins.__build_class__
        self._namespace = {"__builtins__": safe, "__name__": "controller"}
        self.seconds = 0.0
        self.calls = 0
        self._instance = None
        self._timed(lambda: exec(builtins.compile(source, name, "exec"), self._namespace))  # noqa: S102 - the point of this module

    def _timed(self, call):
        start = time.perf_counter()
        try:
            return call()
        finally:
            self.seconds += time.perf_counter() - start

    def setup(self, info: dict) -> None:
        if "Controller" in self._namespace:
            self._instance = self._timed(lambda: self._namespace["Controller"](info))
        elif "setup" in self._namespace:
            self._timed(lambda: self._namespace["setup"](info))

    def step(self, obs: dict) -> dict:
        target = self._instance.step if self._instance is not None else self._namespace["step"]
        self.calls += 1
        commands = self._timed(lambda: target(obs))
        if commands is None:
            return {}
        if not isinstance(commands, dict):
            raise ControllerError(f"step() must return a dict of commands, got {type(commands).__name__}")
        clean = {}
        for key, value in commands.items():
            if key == "done":
                clean["done"] = bool(value)
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ControllerError(f"command for '{key}' must be a number, got {value!r}") from None
            if not math.isfinite(number):
                raise ControllerError(f"command for '{key}' is not finite")
            clean[str(key)] = number
        return clean
