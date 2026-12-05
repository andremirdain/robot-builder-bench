"""The task as it is handed to whoever writes a policy: a person, or a language model.

``python -m wetlab_bench brief`` prints it. Everything in it is generated from the same objects the
simulator uses, so the brief cannot drift from the benchmark. It says what the bench is, what the
rules are, what a policy reads and returns, and how it is judged. It does not say how to do the job.

The brief has versions, and a result is labelled by the version its program was written from
(``wave`` in ``results/models/runs.json``; the tables in ``results/models/RESULTS.md`` are split by
it). An older version is never changed in place: a new one is added to ``VERSIONS``.

What it says about the bench, the robots and the rules is ``wetlab_bench.task.task_text``, which the
camera loop shows its model as well; this file adds what only a program's author is told.
"""

from __future__ import annotations

from wetlab_bench.rules import RULES, RuleSpec
from wetlab_bench.score import PAR_IN_SHORT, ScoreSpec, ceiling
from wetlab_bench.task import task_text
from wetlab_bench.workcell import CONTROL_DT, CellLayout

# Version of the brief: the ``wave`` its runs carry in results/models/runs.json.
#   wave 1, the "first" brief (the "earliest" one in the practice track): what the first runs were written from. It had the
#           mistakes and gaps listed in submissions/README.md. It was this file at an earlier commit and cannot be printed from here.
#   wave 2, "corrected": those mistakes fixed. Scored by the fraction of plates accepted; it says nothing about time.
#   wave 3, "timed": the corrected brief word for word up to its last section, which now states the time score
#           (wetlab_bench/score.py): speed counts, and a rejected plate earns nothing however fast.
VERSIONS = {"corrected": 2, "timed": 3}
CURRENT = "timed"


def brief(layout: CellLayout | None = None, rules: RuleSpec | None = None, evaluations: int | None = None, robot: str = "panda", first_try: bool = False, version: str = CURRENT, score: ScoreSpec | None = None) -> str:
    from wetlab_bench import robots
    from wetlab_bench.policy import HELD_OUT_SEEDS, STAND_S, TIME_LIMIT_S

    if version not in VERSIONS:
        raise ValueError(f"no brief version {version!r}; there are {', '.join(VERSIONS)}")
    layout, rules, score = layout or CellLayout(), rules or RuleSpec(), score or ScoreSpec()
    body = robots.BODIES[robot]
    speeds = sorted(set(body.speed_rad_s))
    speed_text = " to ".join(f"{speed:g}" for speed in (speeds[0], speeds[-1])) + " rad/s depending on the joint (`info` lists them)"
    budget = "" if evaluations is None else f"\nYou may run at most **{evaluations} episodes** while developing (each `eval` of one seed is one episode; the command counts them and refuses more).\n"
    if first_try:
        trying = """## First-try track: no practice

You cannot run the simulator. You write the file once and it is scored. A real bench gives no
practice plates either: the first pour counts.

```bash
python -m wetlab_bench lint --policy policy.py
```

`lint` loads your file, calls `reset(info)` with the real `info`, calls `act(obs)` once with the
real first observation, and checks the shape of what comes back. It runs no physics and tells you
nothing about whether the plan works. Use it as often as you like. Anything your policy prints
appears on the console."""
    else:
        trying = f"""## Trying it

```bash
python -m wetlab_bench eval --policy policy.py --seed 0
python -m wetlab_bench eval --policy policy.py --seed 0 --trace trace.json --stills stills/
```

`eval` prints every rule with pass or fail, when it broke and why, and the measured numbers.
`--trace` writes a JSON list with one entry five times a second: `t`, `arms` (tool poses and
finger opening), `objects` (positions and `up` vectors), `liquid`, `lid_seated`, `pressing_n`
(which things press on which and how hard, by name), `dish_open_s` and `broken_so_far`.
`--stills` writes a picture of the bench every second. Anything your policy prints appears on the
console. An exception in your code, a malformed action or unstable physics ends the episode and is
reported.
{budget}"""
    if version == "corrected":
        scoring = f"""Your final file is run on seeds you have not seen ({len(HELD_OUT_SEEDS)} of them). The score is the
fraction of plates accepted; the number of rules kept per plate is reported alongside. An episode
takes about {CONTROL_DT * 1000:.0f} ms of simulated time per call to `act` and a few seconds of real time in all."""
    else:
        par, most = score.par_plates_per_hour, ceiling(score)  # the most: a plate that took no time at all but its stand
        capped = f", a time score of {most['time_score']:.2f}" if most["time_score"] < 1 else ""
        trying_it = "" if first_try else " `eval` prints the time score of the seeds it ran."
        scoring = f"""Your final file is run on seeds you have not seen ({len(HELD_OUT_SEEDS)} of them), one plate per seed. The score
is the **time score**: accepted plates per hour of bench time, as a fraction of par.

```
plates_per_hour = 3600 * accepted_plates / total_bench_seconds
time_score      = min(1, plates_per_hour / {par:g})
```

* `accepted_plates` is how many of those plates were accepted, which takes all {len(RULES)} rules. A
  rejected plate earns nothing, however fast it was made and however many rules it kept.
* `total_bench_seconds` is the simulated time of all {len(HELD_OUT_SEEDS)} episodes added up, accepted or not: time
  spent on a rejected plate is still spent. An episode's time runs from its start until it ends
  (you return `None`, the {TIME_LIMIT_S:g} s limit is reached, or your code fails), plus the {STAND_S:g} s the
  plate then stands.
* With no plate accepted the score is 0.
* Par is {par:g} plates per hour: {PAR_IN_SHORT}.

So speed counts, but only on plates that are accepted. The clock includes the fixed {STAND_S:g} s every
poured plate must stand before it is judged, so no controller can make more than {most['plates_per_hour']:.0f} plates
per hour here{capped}. The number of plates
accepted and the number of rules kept per plate are reported alongside.{trying_it} An episode
takes about {CONTROL_DT * 1000:.0f} ms of simulated time per call to `act` and a few seconds of real time in all."""
    return f"""{task_text(layout, rules, robot, track="program")}

## What you write

One Python file with two functions. It may import only `math`, `numpy` and a few standard helpers
(`dataclasses`, `typing`, `collections`, `itertools`, `functools`, `enum`); a file that imports
anything else is refused.

```python
def reset(info):      # once, before the episode; optional
    ...

def act(obs):         # {1 / CONTROL_DT:.0f} times per simulated second
    return {{"pour": {{"pos": [x, y, z], "quat": [w, x, y, z], "grip": 0.035}},
            "lid":  {{"pos": [x, y, z], "quat": [w, x, y, z], "grip": 0.04}}}}
```

**`info`**: `control_dt_s`, `time_limit_s`, `arms` (per arm: base pose, fingertips and their reach,
grip force, `grip_at_contact_m`, joint limits and joint speed limits), `nominal` places, `labware`
dimensions, `rules` (id, when judged, text) and `numbers` (every threshold).

**`obs`**:

| Key | Contents |
|---|---|
| `t` | simulated seconds since the start |
| `arms[name]` | `q` (7 joint angles), `tool_pos` (3), `tool_quat` (4), `opening` (mean finger distance from the centre line, m) |
| `objects` | `dish_base`, `dish_lid`, `flask`: each `pos` (origin at the centre of the underside), `quat`, `up` (unit vector along the object's axis); `flame`: its position |
| `liquid` | `dish_ml`, `flask_ml`, `spilled_ml`, `flow_ml_s` (agar leaving the flask right now) |
| `lid_seated` | whether the lid is on its seat |

Object poses and the liquid numbers are read from the simulator: this track does not test
perception. A real robot would have to estimate them.

**Action**: for each arm either a tool pose (`pos` and `quat`, bench frame) or seven joint angles
(`q`), plus `grip`. An arm you leave out holds its last command. Tool poses go through inverse
kinematics that takes a small step every control period, and joints are limited to
{speed_text}: command a path, not a jump. The tool
trails a moving command by about 0.1 s (3 cm at 0.3 m/s). Joint limits are real
(`info["arms"][name]["joint_limits_rad"]`): a pose the arm cannot reach is approached as far as it
goes and no error is raised, so compare `tool_pos` and `tool_quat` with what you commanded. Return
`None` (or `{{"done": True}}`) when you have finished. The episode also ends after {TIME_LIMIT_S:g} simulated seconds. The plate then stands for {STAND_S:g} s
with the arms holding still, and is judged.

{trying}

## How it is scored

{scoring}
"""
