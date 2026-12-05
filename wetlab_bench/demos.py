"""Write demonstrations of the task for training a camera-driven policy.

    python -m wetlab_bench demos --out demos --seeds 0 1 2 3 4
    python -m wetlab_bench demos --out demos --seeds 0 --hz 50 --size 128 --check

Each episode is the scripted reference making an accepted plate, recorded as a model behind
``wetlab_bench.vla.VLAPolicy`` would live it: at every step the pictures of the cameras, the
``state`` (seven joint angles and the finger opening of each arm, 16 numbers) and the ``action``
(the joint targets and finger commands the bench was given over the next step, 16 numbers, in the
layout ``VLAPolicy`` expects back). One ``episode_<seed>.npz`` per seed and one ``meta.json``.

Only accepted plates are kept; a seed on which a rule broke is reported and skipped. The ten
held-out seeds are refused: a policy trained on them could not be scored on them. ``--check`` plays
each episode's actions back through ``VLAPolicy`` on the same seed and reports whether the plate is
accepted again; at 50 Hz the playback is exact, at 10 Hz the arms move in steps and it may not be.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wetlab_bench.vla import ARMS, CAMERAS, INSTRUCTION, WIDTH, VLAPolicy, state_of


class Recording:
    """Wraps a policy; keeps what a camera-driven policy would have seen and what the bench was told."""

    def __init__(self, inner, cameras: tuple = CAMERAS, hold: int = 5):
        self.inner, self.cameras, self.hold = inner, tuple(cameras), int(hold)
        self.cell, self.steps = None, 0
        self.times, self.states, self.actions, self.images = [], [], [], {name: [] for name, _ in self.cameras}

    def bind(self, cell) -> None:
        self.cell = cell
        if hasattr(self.inner, "bind"):
            self.inner.bind(cell)

    def reset(self, info: dict) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset(info)

    @property
    def phase(self):
        return getattr(self.inner, "phase", {})

    def _told(self) -> np.ndarray:
        """The joint targets and finger commands the bench holds now, in the layout of ``state``."""
        return np.concatenate([np.append(self.cell.q_cmd[arm], self.cell.grip_cmd[arm]) for arm in ARMS]).astype(np.float32)

    def act(self, obs: dict):
        if self.steps % self.hold == 0:
            if self.states:
                self.actions.append(self._told())  # what was commanded over the step just recorded
            self.times.append(obs["t"])
            self.states.append(state_of(obs).astype(np.float32))
            for name, size in self.cameras:
                self.images[name].append(self.cell.render(name, size))
        action = self.inner.act(obs)
        if action is None and len(self.actions) < len(self.states):
            self.actions.append(self._told())
        self.steps += 1
        return action

    def arrays(self) -> dict:
        frames = len(self.actions)  # a last frame without its action is dropped
        out = {"time": np.asarray(self.times[:frames], dtype=np.float32), "state": np.stack(self.states[:frames]), "action": np.stack(self.actions[:frames])}
        for name, pictures in self.images.items():
            out[f"image_{name}"] = np.stack(pictures[:frames])
        return out


def record(seed: int, cameras: tuple = CAMERAS, hold: int = 5, robot: str = "panda", backdrop: str | None = None) -> tuple[dict, dict]:
    """One episode of the scripted reference: its arrays and the judge's report."""
    from wetlab_bench.policy import HELD_OUT_SEEDS, run_policy
    from wetlab_bench.scripted import Scripted
    from wetlab_bench.workcell import Workcell

    if seed in HELD_OUT_SEEDS:
        raise ValueError(f"seed {seed} is one of the held-out seeds {HELD_OUT_SEEDS[0]} to {HELD_OUT_SEEDS[-1]}; demonstrations must not come from them")
    recording = Recording(Scripted(), cameras, hold)
    report = run_policy(recording, seed, cell=Workcell(seed=seed, robot=robot, backdrop=backdrop))
    return recording.arrays(), report


def play_back(actions: np.ndarray, seed: int, hold: int, robot: str = "panda") -> dict:
    """Run recorded actions through ``VLAPolicy`` on the same seed; the judge's report."""
    from wetlab_bench.policy import run_policy

    rows = iter(np.asarray(actions, dtype=float))

    class Finished(Exception):
        pass

    def model(images, state, instruction):
        try:
            return next(rows)
        except StopIteration:
            raise Finished from None

    class Playback(VLAPolicy):
        def act(self, obs):
            try:
                return super().act(obs)
            except Finished:
                return None

    return run_policy(Playback(model, cameras=(), hold=hold), seed, robot=robot)


def main(args) -> int:
    import time

    from wetlab_bench.workcell import CONTROL_DT

    hold = max(1, round(1 / (args.hz * CONTROL_DT)))
    cameras = tuple((name, (args.size, args.size)) for name in args.cameras)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    for seed in args.seeds:
        started = time.time()
        try:
            arrays, report = record(seed, cameras, hold, robot=args.robot, backdrop=args.backdrop)
        except ValueError as problem:
            print(problem)
            return 2
        entry = {"seed": seed, "accepted": bool(report["passed"]), "broken": list(report["broken"]), "frames": int(len(arrays["state"])), "seconds": float(report["measured"]["sim_seconds"])}
        if report["passed"]:
            np.savez_compressed(out / f"episode_{seed}.npz", **arrays)
            entry["file"] = f"episode_{seed}.npz"
            if args.check:
                again = play_back(arrays["action"], seed, hold, robot=args.robot)
                entry["played_back"] = {"accepted": bool(again["passed"]), "broken": list(again["broken"]), "dish_ml": again["measured"]["dish_ml"]}
        episodes.append(entry)
        words = f"{entry['frames']} frames kept" if entry["accepted"] else "skipped: " + ", ".join(entry["broken"])
        if "played_back" in entry:
            words += "; played back: " + ("accepted" if entry["played_back"]["accepted"] else "rejected (" + ", ".join(entry["played_back"]["broken"]) + ")")
        print(f"seed {seed}: {words} ({time.time() - started:.0f} s)", flush=True)
    meta = {
        "instruction": INSTRUCTION,
        "rate_hz": round(1 / (hold * CONTROL_DT), 3),
        "hold_control_steps": hold,
        "robot": args.robot,
        "cameras": {name: list(size) for name, size in cameras},
        "state": f"{WIDTH} numbers: for each of {list(ARMS)}, seven joint angles (rad) then the finger opening (m)",
        "action": f"{WIDTH} numbers in the same layout: the joint targets (rad) and finger command (m) the bench held at the end of the step; what wetlab_bench.vla.VLAPolicy(model, hold={hold}) expects a model to return",
        "arrays": "time (s), state, action, image_<camera> (uint8, height x width x 3), one row per step",
        "source": "the scripted reference (wetlab_bench/scripted.py), which reads simulator state; only episodes the rule monitor accepted are kept",
        "episodes": episodes,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    kept = sum(entry["accepted"] for entry in episodes)
    print(f"{kept} of {len(episodes)} episodes kept in {out}")
    return 0 if kept else 1
