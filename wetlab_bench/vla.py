"""Run a vision-language-action model through the same episode runner and the same rule monitor.

The model gets what such a model gets on a real robot: camera pictures, the joint angles and finger
openings of both arms, and one sentence of instruction. Nothing privileged reaches it: no object
poses, no millilitres. It answers with joint targets for both arms, one step or a chunk of steps.

    from wetlab_bench.policy import run_policy
    from wetlab_bench.vla import VLAPolicy

    report = run_policy(VLAPolicy(my_model), seed=0)

``my_model(images, state, instruction)`` is any callable. No such model has been run here yet; the
test uses a stand-in that holds still.
"""

from __future__ import annotations

import numpy as np

INSTRUCTION = "Take the lid off the Petri dish, pour 20 mL of agar from the flask into the dish, put the lid back on and put the flask back on the bench."
ARMS = ("pour", "lid")
WIDTH = 16  # per arm: seven joint angles (rad) and the finger opening (m), `pour` first
# (height, width): 640 x 360, half of what DROID's Franka cameras record (ZED 2 outside, ZED Mini on the wrist,
# 1280 x 720): small enough for the Isaac Sim cameras to keep up with a live operator. A model that wants other sizes
# resizes them itself, as it would those of the real cameras.
CAMERAS = (("front", (360, 640)), ("wrist_pour", (360, 640)), ("wrist_lid", (360, 640)))


def state_of(obs: dict) -> np.ndarray:
    """Proprioception as one vector: ``pour`` joints, ``pour`` opening, ``lid`` joints, ``lid`` opening."""
    return np.concatenate([np.append(obs["arms"][arm]["q"], obs["arms"][arm]["opening"]) for arm in ARMS]).astype(float)


class VLAPolicy:
    def __init__(self, model, cameras: tuple = CAMERAS, hold: int = 5, max_chunk: int | None = None, relative: bool = False, instruction: str = INSTRUCTION):
        """``model(images, state, instruction)`` returns ``(16,)`` or ``(steps, 16)``.

        ``images`` maps a camera name to a uint8 picture (height, width, 3); ``state`` is ``state_of``.
        Each returned row is held for ``hold`` control periods (the bench runs at 50 Hz, so 5 means the
        model acts at 10 Hz). ``max_chunk`` uses only the first rows of a chunk before asking again.
        ``relative`` adds each row to the state at the moment the model was asked.
        """
        self.model, self.cameras, self.hold, self.max_chunk, self.relative, self.instruction = model, tuple(cameras), int(hold), max_chunk, relative, instruction
        self.cell = None
        self.reset({})

    def bind(self, cell) -> None:  # the runner hands over the bench; only its cameras are used
        self.cell = cell

    def reset(self, info: dict) -> None:
        self.queue, self.target, self.steps, self.calls = [], None, 0, 0

    def act(self, obs: dict) -> dict:
        if self.steps % self.hold == 0:
            if not self.queue:
                state = state_of(obs)
                images = {name: self.cell.render(name, size) for name, size in self.cameras}
                rows = np.atleast_2d(np.asarray(self.model(images, state, self.instruction), dtype=float))
                if rows.ndim != 2 or rows.shape[1] != WIDTH or not len(rows):
                    raise ValueError(f"the model must return (16,) or (steps, 16); got {rows.shape}")
                self.queue = [row + state if self.relative else row for row in rows[: self.max_chunk]]
                self.calls += 1
            self.target = self.queue.pop(0)
        self.steps += 1
        return {arm: {"q": self.target[8 * index : 8 * index + 7], "grip": float(self.target[8 * index + 7])} for index, arm in enumerate(ARMS)}
