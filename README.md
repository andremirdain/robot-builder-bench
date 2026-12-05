# wetlab-bench: can a model run a robot through real lab work without breaking sterile technique?

A robotics benchmark built around one step of a real microbiology protocol: **pouring an agar
plate**. Two stock robot arms stand at a lab bench with a Petri dish, a flask of molten agar and a
flame. A policy has to lift the lid, pour about 20 mL, and close the plate again, and it is judged
the way a lab instructor would judge a student: not only "is there agar in the dish" but **14
rules of sterile technique and plate quality**, each checked by the simulator.

- Leave the dish open longer than 5 seconds: contaminated, plate rejected.
- Work further than 10 cm from the flame: rejected.
- Put the lid down on the bench, turn it over, touch the flask to the dish, spill, overfill: rejected.

The policy can be a controller written by a language model, a vision-language-action model, or a
person's script. All of them go through the same rule monitor.

![One still per scripted run: the reference and a deliberate failure for every rule](media/failures.jpg)

**Video:** [`media/reel.mp4`](media/reel.mp4) shows the scripted reference keeping every rule and
then one deliberate failure per rule, with the checklist on screen and a banner at the moment a
rule breaks. Single clips and what the monitor saw in each are in [`media/RESULTS.md`](media/RESULTS.md).

> Hackathon work in progress (Frontier AI Evals Hackathon, Open track). Read "What is verified"
> before quoting a number.

## Quick start

```bash
pip install -e ".[bench]"
```

```bash
python -m wetlab_bench fetch
```

```bash
python -m wetlab_bench run --variant pass --video pass.mp4
```

```bash
python -m wetlab_bench eval --policy examples/open_and_close.py --seed 0
```

`fetch` clones the robot models from MuJoCo Menagerie at a pinned commit (they are not stored here).
Everything runs on a laptop CPU: an episode is about 25 simulated seconds and takes about 5 s.
On a headless Linux machine set `MUJOCO_GL=egl` for anything that makes pictures.

| Command | What it does |
|---|---|
| `python -m wetlab_bench rules` | print the rules with their numbers |
| `python -m wetlab_bench run --variant NAME [--video FILE]` | the scripted reference (`pass`) or one of its deliberate failures |
| `python -m wetlab_bench check --seeds 0 1 2` | every variant on those seeds; says whether each broke the rule it was meant to |
| `python -m wetlab_bench demo --out media` | film every variant; writes clips, stills, the reel and the results table |
| `python -m wetlab_bench brief` | the task as handed to whoever (or whatever) writes a policy |
| `python -m wetlab_bench eval --policy FILE [--seeds ...] [--held-out] [--trace FILE] [--stills DIR] [--video FILE]` | run a policy file and judge the plate |

## The rules

Every number is a field of `RuleSpec` in [`wetlab_bench/rules.py`](wetlab_bench/rules.py). Change
one there and the benchmark, the brief and the videos change with it.

| # | Rule | Judged | Where the number comes from |
|---|---|---|---|
| 1 | The dish is open (lid off its base) for no longer than **5 s** in total | all through | Owen (biologist on the team) |
| 2 | While the dish is open it stays within **10 cm** of the flame | all through | Owen |
| 3 | Agar leaves the flask within **10 cm** of the flame | all through | Owen's number, applied to the flask |
| 4 | The lid is never put down: off the dish, it touches nothing but the gripper | all through | standard technique |
| 5 | The inside of the lid keeps facing down (tilt under 45 degrees) | all through | assumed |
| 6 | The flask never touches the dish or its lid | all through | standard technique |
| 7 | Nothing is broken: no knock over 150 N on the flask, no grip over 15 N on the dish or lid | all through | assumed |
| 8 | The arms hit nothing: not the bench, the lamp or each other, and they touch labware with their fingertips only (over 2 N) | all through | assumed |
| 9 | The dish holds 15 to 25 mL (target 20 mL) | at the end | 20 mL is the usual figure for a 90 mm plate; the window is assumed |
| 10 | Agar covers at least 97% of the dish floor | at the end | assumed |
| 11 | No more than 3 mL is spilled | at the end | assumed |
| 12 | The agar was poured between 45 and 60 C | at the end | literature |
| 13 | The plate ends closed: lid seated, dish upright and at rest, gripper off | at the end | |
| 14 | The flask ends upright on the bench, released | at the end | |

"Open" means the lid is more than 2.5 mm sideways or 2 mm up from its seat on the base. Distances
to the flame are horizontal. Contamination is a rule verdict, not simulated biology: nothing grows.

## The robots

Two arms of the same body stand at the bench. Two bodies are supported, chosen with `--robot`:

| `--robot` | Body | Why it is here |
|---|---|---|
| `panda` (default) | Franka Emika Panda | the body most public manipulation data was recorded on (DROID, LIBERO, Open X-Embodiment) |
| `fr3` | Franka Research 3, with the same Franka Hand on its flange | the Panda's successor: different joint limits and speeds, same hand |

Both come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are used
as published: links, joints, joint and torque limits and servo gains are untouched (tests check
this). The same scripted reference, the same rules and the same policy interface run on both. Two
things are changed at the fingers, because the stock hand cannot do the job:

- **Fingertips.** The Franka Hand opens to 80 mm; a 90 mm dish lid is 91.5 mm across. Each hand
  carries bolt-on fingertips: a 120 degree V for the flask neck, set-back flat pads for the lid.
- **Grip force.** The Menagerie hand is a soft spring (about 2 N on a flask neck). Here the finger
  servo is stiff and force-capped: 40 N per finger on the flask, 3 N on the lid.

Each arm also has a wrist camera, and the workcell has a front and a top camera, so a policy that
works from pictures can be run: `Workcell.render(name)` or `run_policy(..., images=...)`.
Both bodies are Frankas with the Franka Hand; a body with a different gripper (a UR5e with a
Robotiq 2F-85, an ALOHA) needs its own fingertips and has not been added.

## What a policy is

A Python file with `act(obs)` (and optionally `reset(info)`), called 50 times per simulated second.
It returns a tool pose or seven joint angles per arm, plus a grip. `python -m wetlab_bench brief`
prints the complete contract: bench geometry, rules, observation, action, scoring. The brief is
generated from the simulator's own objects and says what the job is, not how to do it.

```python
from wetlab_bench.policy import FilePolicy, run_policy

report = run_policy(FilePolicy("my_policy.py"), seed=0)
report["passed"], report["broken"], report["measured"]
```

Observations include object poses and millilitres read from the simulator, so this track tests
planning and control under rules, **not perception**. A VLA goes through the same `run_policy`
behind a wrapper that reads `obs["images"]`; none has been run yet.

The scripted reference in [`wetlab_bench/scripted.py`](wetlab_bench/scripted.py) reads simulator
state directly. It is the upper bound the benchmark is calibrated against, not a contestant.

## What is verified

Run on a laptop (MuJoCo 3.12, Python 3.12), reproducible with the commands above:

- The scripted reference keeps all 14 rules on development seeds 0 to 4 and on the ten held-out
  seeds 1000 to 1009 (about 21.9 mL in the dish, dish open 4.6 to 4.7 s of the 5 s allowed,
  nothing spilled).
- Each of the 13 failure variants breaks the rule it was written to break on seed 0; the rule
  monitor, not the script, makes the call. `media/RESULTS.md` lists what else falls with it.
- On the FR3 the same reference keeps all 14 rules on seed 0, and the `slow` and `low_pour`
  variants break their rules. The other variants and seeds have not been run on the FR3.
- `pytest tests/test_rules.py tests/test_workcell.py`: the rule monitor on a stand-in bench, and
  the workcell in simulation.

Not verified, or known to be weak:

- **No model has been scored yet.** There is no evidence so far of how hard this is for a frontier
  model. That is the next thing to measure.
- The liquid is a reduced-order model (tilted-vessel outflow, a ballistic stream, spreading on the
  dish floor), not a fluid simulation. It was written for this project and has unit tests, but it
  has not been compared with a real pour.
- The reference pours 22 mL, not 20: without a swirl, 20 mL covers 96% of the floor in the model.
- Rules 5, 7, 8, 10 and 11 and the fill window use numbers I assumed; see the table.
- The 5 s limit is tight: the reference uses 4.6 s. Whether a careful human meets it is a question
  for the biologist.
- Nothing here has been run in Isaac Sim by me yet; see below.

## Also in this repository

| Path | What it is |
|---|---|
| `wetlab_bench/` | the benchmark described above (MuJoCo) |
| `wetlab_arena/` | the same protocol as a task for NVIDIA Isaac Lab-Arena, six plates, with the liquid model both share; and a teaching microbiology lab as a USD stage built from NVIDIA SimReady assets referenced by URL |
| `media/` | clips, stills and the results table of the scripted runs |
| `examples/` | a minimal policy to start from |
| `scripts/`, `results/`, `render/` | kit-less Isaac Lab (Newton) runs of the Arena task and their raw results |
| `tests/` | rule monitor, workcell, liquid model, assets, offline Arena tests |

The Isaac Lab-Arena task was run kit-less with the Newton solver on a laptop (six plates idle stay
put; its scripted reference pours six valid plates). It has not been verified in Isaac Sim with
PhysX or the RTX renderer.

**Robot assembly track.** An earlier direction, where the model also designs its robot from a
priced parts kit, lives on the branch
[`robot-assembly`](https://github.com/andremirdain/robot-builder-bench/tree/robot-assembly)
(parts kit, compiler to MuJoCo, task ladder, reference robots). It is not part of `main`.

## Credits and licences of things referenced

- Robot models: Franka Emika Panda and Franka Research 3, MuJoCo Menagerie, Apache-2.0; fetched at
  a pinned commit, not redistributed here.
- Lab scene assets: NVIDIA SimReady and Isaac assets, referenced by URL and not redistributed
  here, under the NVIDIA Omniverse licence.
- Reference photo for the lab layout: "Foothill-microbiology-01.jpg", Wikimedia Commons, public domain.

See [CONTRIBUTING.md](CONTRIBUTING.md) to take part.
