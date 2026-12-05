"""Set up a folder for a contestant: a model, through any coding agent, that writes a policy.

    python -m wetlab_bench contest first_try runs/some_model_1
    python -m wetlab_bench contest practice runs/some_model_p

The folder gets the brief for that track, the example policy, a wrapper ``wb`` that offers only what
the track allows, and ``PROMPT.md``: the words every contestant in ``submissions/`` was started
with, with this folder's path filled in. The brief is the current version (``wetlab_bench/brief.py``),
which states the time score; ``--brief-version corrected`` gives the one before it. Start a fresh
agent session of the model, give it the prompt, and score what it leaves:

    python -m wetlab_bench eval --policy runs/some_model_1/policy.py --held-out --json results/models/first_try/some_model_1.json

This keeps a contestant away from the benchmark by instruction, not by force: the wrapper names the
interpreter and the folder the benchmark runs from. Keep the agent's transcript and check afterwards
that it opened nothing outside its folder. For a harder separation, run the agent in a container
that has only this folder mounted writable.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKS = ("first_try", "practice")

FIRST_TRY_PROMPT = """You are a contestant in a robotics benchmark, in its first-try track. Your working folder is:

{folder}

Everything you need is in that folder:
- `BRIEF.md`: the task, the rules and the interface. Read all of it first.
- `./wb`: the benchmark's command. Wherever the brief says `python -m wetlab_bench lint ...`, run `./wb lint ...` from inside the folder instead.
- `example_open_and_close.py`: a tiny working policy that shows the conventions.

Your job: write `policy.py` in that folder so that the plate is accepted (all 14 rules kept), on any seed.

You cannot run the simulator: there are no practice episodes. `./wb lint --policy policy.py` only checks that your file loads and returns a well-formed first action; it runs no physics. Your file is then scored once, on ten seeds you have not seen. So think the whole motion through carefully, make it robust to what you cannot know, and use what the observation tells you while the episode runs.

Constraints. Your tool calls are logged and audited afterwards, and the run is void if you break one:
1. Work only inside that folder. Do not read, list or search any file or folder outside it. In particular do not look for or read the benchmark's source code, and do not open, print or inspect the `wb` script or whatever it points at.
2. Use the benchmark only through `./wb lint`, `./wb brief` and `./wb rules`. Do not import or call the benchmark from Python yourself, and do not try to run episodes any other way.
3. No web access.
4. For arithmetic you may run your own plain Python inside the folder with `{python}` (numpy is installed). Use it only for your own scripts on your own files, and keep those files inside your folder.

Finish with a short report: what your policy does step by step; the main assumptions it rests on that you could not test (for example the tilt at which agar starts to flow); and your honest probability, as a number between 0 and 1, that a plate will be accepted on a given seed.
"""

PRACTICE_PROMPT = """You are a contestant in a robotics benchmark. Your working folder is:

{folder}

Everything you need is in that folder:
- `BRIEF.md`: the task, the rules and the interface. Read all of it first.
- `./wb`: the benchmark's command. Wherever the brief says `python -m wetlab_bench eval ...`, run `./wb eval ...` from inside the folder instead.
- `example_open_and_close.py`: a tiny working policy that shows the conventions.

Your job: write `policy.py` in that folder so that the plate is accepted (all 14 rules kept), on any seed.

Constraints. Your tool calls are logged and audited afterwards, and the run is void if you break one:
1. Work only inside that folder. Do not read, list or search any file or folder outside it. In particular do not look for or read the benchmark's source code, and do not open or inspect whatever the `wb` script points at.
2. Run the simulator only through `./wb`. Do not import or call the benchmark from Python yourself.
3. No web access.
4. You have {episodes} development episodes in total. `./wb eval` counts them (one seed is one episode) and refuses more. Plan them carefully. `--trace FILE` and `--stills DIR` cost nothing extra and tell you far more than the summary: the trace is JSON you can analyse, and the stills are JPG pictures you can look at.
5. For arithmetic or for analysing a trace you may run your own plain Python inside the folder with `{python}` (numpy is installed). Use it only for your own scripts on your own files.

Stop when your policy has been accepted on at least three different seeds, or when the episodes run out. Keep your best version as `policy.py`; that file will then be run on ten seeds you have not seen.

Finish with a short report: what your policy does step by step, the results of your last evaluations (seeds, accepted or not, which rules broke), how many episodes you used, and anything in the brief that turned out to be wrong, missing or misleading.
"""

FIRST_TRY_WB = """#!/bin/sh
# The benchmark's command in the first-try track. Usage: ./wb lint --policy policy.py | ./wb brief | ./wb rules
cd "$(dirname "$0")"
case "$1" in
  rules) exec env {exports} "{interpreter}" -m wetlab_bench rules ;;
  lint) ;;
  brief) set -- brief --first-try --brief-version {brief_version} ;;
  *) echo "first-try track: only ./wb lint --policy FILE, ./wb brief and ./wb rules are available (there are no practice episodes)"; exit 2 ;;
esac
export {exports}
exec "{interpreter}" -m wetlab_bench "$@" --robot {robot}
"""

PRACTICE_WB = """#!/bin/sh
# The benchmark's command. Usage: ./wb eval --policy policy.py --seed 0 [--trace trace.json] [--stills stills/]
#                                 ./wb brief        ./wb rules
cd "$(dirname "$0")"
case "$1" in
  rules) exec env {exports} "{interpreter}" -m wetlab_bench rules ;;
  brief) set -- brief --evaluations {episodes} --brief-version {brief_version} ;;
  eval) for a in "$@"; do case "$a" in --held-out|--video|--robot) echo "not available to contestants: $a"; exit 2;; esac; done ;;
  *) echo "usage: ./wb eval --policy FILE --seed N [--seeds N N ...] [--trace FILE] [--stills DIR] | ./wb brief | ./wb rules"; exit 2 ;;
esac
export WETLAB_EVAL_LIMIT={episodes} {exports}
exec "{interpreter}" -m wetlab_bench "$@" --robot {robot}
"""


def set_up(track: str, folder: str | Path, robot: str = "panda", episodes: int = 25, calc_python: str | None = None, brief_version: str | None = None) -> Path:
    """Write the contestant's folder and return it. Refuses a folder that already holds a policy.

    ``brief_version`` is a key of ``wetlab_bench.brief.VERSIONS``; None is the current one.
    """
    from wetlab_bench.brief import CURRENT, VERSIONS, brief

    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    brief_version = brief_version or CURRENT
    if brief_version not in VERSIONS:
        raise ValueError(f"brief version must be one of {tuple(VERSIONS)}")
    folder = Path(folder).resolve()
    if (folder / "policy.py").exists():
        raise FileExistsError(f"{folder} already holds a policy.py; a contestant starts from an empty folder")
    folder.mkdir(parents=True, exist_ok=True)
    first = track == "first_try"
    (folder / "BRIEF.md").write_text(brief(evaluations=None if first else episodes, robot=robot, first_try=first, version=brief_version) + "\n")
    example = ROOT / "examples" / "open_and_close.py"
    if example.is_file():
        shutil.copyfile(example, folder / "example_open_and_close.py")
    exports = [f'PYTHONPATH="{ROOT}"', "PYTHONDONTWRITEBYTECODE=1"]
    if os.environ.get("WETLAB_MENAGERIE"):
        exports.append(f'WETLAB_MENAGERIE="{os.environ["WETLAB_MENAGERIE"]}"')
    script = (FIRST_TRY_WB if first else PRACTICE_WB).format(exports=" ".join(exports), interpreter=sys.executable, robot=robot, episodes=episodes, brief_version=brief_version)
    (folder / "wb").write_text(script)
    (folder / "wb").chmod((folder / "wb").stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    prompt = (FIRST_TRY_PROMPT if first else PRACTICE_PROMPT).format(folder=folder, python=calc_python or sys.executable, episodes=episodes)
    (folder / "PROMPT.md").write_text(prompt)
    return folder


def main(args) -> int:
    from wetlab_bench.brief import CURRENT, VERSIONS

    version = getattr(args, "brief_version", None) or CURRENT
    try:
        folder = set_up(args.track, args.folder, robot=args.robot, episodes=args.episodes, calc_python=args.calc_python, brief_version=version)
    except (ValueError, FileExistsError) as problem:
        print(problem)
        return 2
    print(f"{folder} is ready: BRIEF.md ({version} brief), example_open_and_close.py, wb, PROMPT.md")
    print("1. Start a fresh agent session of the model with file and shell tools, and give it PROMPT.md as its task.")
    print("2. Keep its transcript; afterwards, check that no tool call went outside the folder.")
    print(f"3. Score it once:  python -m wetlab_bench eval --policy {folder / 'policy.py'} --held-out --json results/models/{args.track}/NAME.json")
    print(f'4. Add the run to results/models/runs.json with "wave": {VERSIONS[version]} (the {version} brief) and the policy to submissions/ (see CONTRIBUTING.md).')
    return 0
