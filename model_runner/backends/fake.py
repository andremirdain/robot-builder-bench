"""Scripted stand-ins for a model. They cost nothing and prove the pipeline; they are not results.

``fake:reference`` replays a hand-written reference solution (``reference/<task>/``) through the
same tools a model gets: write the design, check it, verify it, write the controller, practise once,
submit. ``fake:idle`` never calls a tool and ``fake:broken`` submits a design that is not JSON; the
two show that a model which produces nothing usable is recorded as rung 0, not as a crash.
"""

from __future__ import annotations

from pathlib import Path

from model_runner.backends.base import Backend, ToolCall, ToolResult, Turn, Usage


class FakeBackend(Backend):
    provider = "fake"

    def __init__(self, model: str, task_id: str, repo_root: str | Path, max_output_tokens: int = 0):
        super().__init__(model, max_output_tokens)
        self.script = self._script(model, task_id, Path(repo_root))
        self.step = 0
        self.seen: list = []  # what the loop sent, for the tests

    def _script(self, model: str, task_id: str, repo_root: Path) -> list[list[tuple[str, dict]]]:
        if model == "idle":
            return []
        if model == "broken":
            return [[("write_file", {"path": "design.json", "content": "{ this is not json"}), ("write_file", {"path": "controller.py", "content": "def step(obs):\n    return {}\n"})], [("check", {})], [("submit", {})]]
        if model == "reference":
            folder = repo_root / "reference" / task_id
            design, controller = (folder / "design.json").read_text(), (folder / "controller.py").read_text()
            return [
                [("write_file", {"path": "design.json", "content": design}), ("check", {})],
                [("verify", {"payload_kg": 0.35 if task_id == "t5_pour" else 0.0})],
                [("write_file", {"path": "controller.py", "content": controller}), ("run", {"seed": 0})],
                [("read_file", {"path": f"runs/{task_id}_seed0/result.json", "limit": 400})],
                [("submit", {})],
            ]
        raise ValueError(f"unknown scripted model {model!r}; there are: reference, idle, broken")

    def settings(self) -> dict:
        return {"scripted": True}

    def start(self, system: str, tools: list[dict]) -> None:
        self.system, self.tools = system, tools

    def send(self, user_text: str | None = None, results: list[ToolResult] | None = None) -> Turn:
        self.seen.append(user_text if results is None else results)
        if self.step >= len(self.script):
            return Turn("I have nothing more to do.", [], Usage(), "end", served_model=f"fake-{self.model}")
        calls = [ToolCall(f"call_{self.step}_{i}", name, args) for i, (name, args) in enumerate(self.script[self.step])]
        self.step += 1
        return Turn("", calls, Usage(), "tool_calls", served_model=f"fake-{self.model}")
