"""Film an episode through the bench's own cameras: the pictures a camera-driven policy is given.

    python scripts/film_cameras.py --out cameras.mp4                     # the scripted reference, seed 1000
    python scripts/film_cameras.py --policy submissions/practice/fable/policy.py --backdrop lab --out cameras.mp4

The judge's film (``python -m wetlab_bench run --video``) looks down at the dish with the checklist
on top; this one shows the four views a vision-language-action model gets, with nothing drawn on
them, so it is the place to see what a backdrop does to the pictures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ("front", "top", "wrist_pour", "wrist_lid")  # the cameras Workcell.render offers a policy


class Cameras:
    """A recorder for ``run_policy``: every ``every``-th step, the four views side by side."""

    def __init__(self, path: Path, size: tuple = (360, 480), every: int = 2):
        self.path, self.size, self.every, self.steps, self.writer, self.last = Path(path), size, every, 0, None, None

    def capture(self, cell, policy=None) -> None:
        self.steps += 1
        if self.steps % self.every:
            return
        tiles = [cell.render(view, self.size) for view in VIEWS]
        self.last = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)
        if self.writer is None:
            import imageio.v2 as imageio

            from wetlab_bench.workcell import CONTROL_DT

            self.writer = imageio.get_writer(self.path, fps=round(1 / (CONTROL_DT * self.every)), quality=6, macro_block_size=8)
        self.writer.append_data(self.last)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", help="a policy file; default: the scripted reference")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--backdrop", help="plain or lab; default: WETLAB_BACKDROP, else this branch's default")
    parser.add_argument("--out", default="cameras.mp4")
    parser.add_argument("--still", help="also write the frame at this many seconds as a JPG next to the film", type=float)
    args = parser.parse_args()

    from PIL import Image

    from wetlab_bench.policy import FilePolicy, run_policy
    from wetlab_bench.scripted import Scripted
    from wetlab_bench.workcell import CONTROL_DT, Workcell

    cell = Workcell(seed=args.seed, backdrop=args.backdrop)
    film = Cameras(Path(args.out))
    keep = {}
    if args.still is not None:
        capture = film.capture

        def capture_and_keep(cell, policy=None):
            capture(cell, policy)
            if "frame" not in keep and film.last is not None and film.steps * CONTROL_DT >= args.still:
                keep["frame"] = film.last.copy()

        film.capture = capture_and_keep
    report = run_policy(FilePolicy(args.policy) if args.policy else Scripted(), args.seed, cell=cell, recorder=film)
    film.close()
    if keep:
        Image.fromarray(keep["frame"]).save(Path(args.out).with_suffix(".jpg"), quality=88)
    print(f"{args.out}: backdrop {cell.backdrop}, seed {args.seed}, {'accepted' if report['passed'] else 'rejected: ' + ', '.join(report['broken'])}")


if __name__ == "__main__":
    main()
