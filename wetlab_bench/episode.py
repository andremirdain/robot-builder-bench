"""Shared control loop for the agar and aspiration workcells."""
from __future__ import annotations

import importlib.util
from pathlib import Path


class FilePolicy:
    """A policy written as a Python file with ``act(obs)`` and, optionally, ``reset(info)``.

    The file is ordinary Python and runs with this process's rights. Run code you did not write (a
    model's submission, say) inside a container or another sandbox you trust.
    """

    ALLOWED_IMPORTS = ("math", "numpy", "dataclasses", "typing", "collections", "itertools", "functools", "enum", "__future__")

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._check_imports(self.path.read_text())
        spec = importlib.util.spec_from_file_location(f"policy_{self.path.stem}", self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        if not callable(getattr(self.module, "act", None)):
            raise ValueError(f"{self.path} has no act(obs) function")

    def _check_imports(self, source: str) -> None:
        """Refuse a file that imports anything but arithmetic. This keeps a submission honest (it cannot
        import the reference); it is not a security sandbox."""
        import ast

        for node in ast.walk(ast.parse(source, str(self.path))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                if name.split(".")[0] not in self.ALLOWED_IMPORTS:
                    raise ValueError(f"{self.path.name} imports {name!r}; a policy may import only {', '.join(self.ALLOWED_IMPORTS[:-1])}")
            if isinstance(node, ast.Name) and node.id in ("open", "exec", "eval", "__import__", "compile"):
                raise ValueError(f"{self.path.name} uses {node.id}(); a policy may not read files or build code")

    def reset(self, info: dict) -> None:
        if callable(getattr(self.module, "reset", None)):
            self.module.reset(info)

    def act(self, obs: dict):
        return self.module.act(obs)


def drive_policy(policy, cell, *, describe, clean, time_limit_s, dt, recorder=None,
                trace=None, trace_every_s=0.2, compact=None):
    """Run a controller on its task's observations and validated actions."""
    obs = cell.start()
    ended, error = "policy_finished", ""
    try:
        if hasattr(policy, "reset"):
            policy.reset(describe())
    except Exception as problem:  # noqa: BLE001 - a policy may raise anything
        ended, error = "policy_error", f"reset() raised {type(problem).__name__}: {problem}"
    every = max(1, round(trace_every_s / dt))
    steps = 0
    while ended == "policy_finished":
        try:
            action = clean(policy.act(obs))
        except Exception as problem:  # noqa: BLE001
            ended, error = "policy_error", f"act() raised {type(problem).__name__}: {problem}"
            break
        if action is None:
            break
        obs = cell.step(action)
        steps += 1
        if recorder is not None:
            recorder.capture(cell, policy)
        if trace is not None and steps % every == 0:
            trace.append(compact(obs, cell))
        if cell.unstable():
            ended = "physics_unstable"
        elif cell.time >= time_limit_s:
            ended = "time_limit"
    return ended, error
