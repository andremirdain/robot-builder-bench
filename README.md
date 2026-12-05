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

<!-- headline:start -->
**Result so far.** Given up to 25 practice episodes, **8 of 9 controllers** written by Fable 5.2, Opus 5.5 and Sonnet 5.5 made
10 of 10 acceptable plates on unseen seeds; Haiku 5.5 never made one. Given no practice and one submission,
**7 of 31 controllers** made every plate and 23 made none. With another flask or fill, 4 of the 7 first-try controllers that worked still work, and 0 of the 8 tuned by practice. [Details below.](#what-models-did-with-it)
<!-- headline:end -->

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
| `python -m wetlab_bench brief [--first-try]` | the task as handed to whoever (or whatever) writes a policy |
| `python -m wetlab_bench lint --policy FILE` | check that a policy loads and returns a well-formed action; runs no physics |
| `python -m wetlab_bench eval --policy FILE [--seeds ...] [--held-out] [--trace FILE] [--stills DIR] [--video FILE]` | run a policy file and judge the plate |
| `python -m wetlab_bench contest first_try\|practice FOLDER` | set up a folder for a model that is to write a policy: brief, example, a wrapper limited to what the track allows, and the prompt used for every run here |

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
| 7 | Nothing is broken: no knock over 150 N on the flask, no more than 15 N from a gripper on the dish or its lid, squeezing or pressing | all through | assumed |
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
planning and control under rules, **not perception**.

A vision-language-action model goes through the same runner and the same rules behind
[`wetlab_bench/vla.py`](wetlab_bench/vla.py). It gets three camera pictures, the joints of both arms
and one sentence of instruction, and nothing privileged; it returns joint targets, one step or a
chunk. The adapter is tested with a stand-in that holds still. **No such model has been run yet.**

```python
from wetlab_bench.vla import VLAPolicy

report = run_policy(VLAPolicy(my_model), seed=0)   # my_model(images, state, instruction) -> (steps, 16)
```

The scripted reference in [`wetlab_bench/scripted.py`](wetlab_bench/scripted.py) reads simulator
state directly. It is the upper bound the benchmark is calibrated against, not a contestant.

## What models did with it

<!-- results:start -->
Four Claude models were each asked to write the controller, in two ways. Every policy was then
run on ten seeds its author never ran. Full tables are in
[`results/models/RESULTS.md`](results/models/RESULTS.md); the policies, how the runs were made and
what they do not show are in [`submissions/`](submissions/README.md).

| Model | First try, first brief | First try, corrected brief | With practice: up to 25 episodes |
|---|---|---|---|
| Fable 5.2 | **2 of 3** policies made every plate (plates of 10: 10, 0, 10) | **1 of 1** policies made every plate (plates of 10: 10); 2 not finished | **3 of 3** policies made every plate (plates of 10: 10, 10, 10; episodes used: 11, 6, 5) |
| Opus 5.5 | **1 of 3** policies made every plate (plates of 10: 0, 10, 0) | **2 of 6** policies made every plate (plates of 10: 10, 3, 0, 0, 0, 10) | **2 of 3** policies made every plate (plates of 10: 10, 9, 10; episodes used: 6, 7, 7) |
| Sonnet 5.5 | **0 of 3** policies made every plate (plates of 10: 0, 0, 0) | **1 of 6** policies made every plate (plates of 10: 0, 10, 0, 0, 0, 0) | **3 of 3** policies made every plate (plates of 10: 10, 10, 10; episodes used: 17, 8, 14) |
| Haiku 5.5 | **0 of 3** policies made every plate (plates of 10: 0, 0, 0) | **0 of 6** policies made every plate (plates of 10: 0, 0, 0, 0, 0, 0) | **0 of 2** policies made every plate (plates of 10: 0, 0; episodes used: 24, 8); 1 not finished |

"First try" means no simulator and one submission. The first brief had a wrong sentence about the
arm and left out some measurements; the corrected one fixed that and says no more about how to do
the task ([what differed](submissions/README.md)).

![One still per model-written policy on a held-out seed](media/models.jpg)

**Video:** [`media/models_reel.mp4`](media/models_reel.mp4), the same checklist and banners as the scripted clips.
The same policies on a bench that is not the one in the brief ([`media/models_shifted_reel.mp4`](media/models_shifted_reel.mp4)):

![Three policies that made ten of ten, on a changed flask](media/models_shifted.jpg)

- **With feedback the task is within reach of the larger models.** All 9 practice runs by Fable 5.2, Opus 5.5 and Sonnet 5.5 had a plate
  accepted within their first five practice episodes and used at most 17 of the 25; 8 of the 9 then made 10 of 10 on unseen seeds. The other (Opus 5.5 `opus_2`) made 9 of 10. Haiku 5.5's 2 runs used 24 and 8 episodes and never had a plate accepted, in practice or on the unseen seeds. (1 practice run had not finished when this was written.)
- **Without feedback most attempts make no plate.** 31 first-try policies, 310 plates: 7 policies made all ten,
  1 made some, 23 made none. From the first brief 3 of 12 made all ten; from the corrected brief 4 of 19. (2 first-try runs had not finished when this was written.)
  A policy's plates go together: the seeds differ by millimetres.
- **4 of the policies that made no plate were one rule short on every plate:** something squeezed or knocked too hard (Opus); the floor not covered (Sonnet); the dish open longer than 5 s (2 by Sonnet).
- **What goes wrong unaided**, in plates out of 310: the dish open longer than 5 s (160), something squeezed or knocked too hard (155), the floor not covered (150), too little or too much agar (146), the lid not back on (127).
- **They saw it coming, roughly.** First-try authors put their chance of an accepted plate at 0.03 to 0.40. Those whose policy made every plate had said 0.15, 0.30, 0.30, 0.30, 0.30, 0.30 and 0.40; those whose policy made none had said 0.03 to 0.30 (median 0.10). Opus 5.5 `opus_5` said 0.30 and made 3 of 10.
- **Passing the test is not the same as carrying over.** The 15 policies that made ten of ten were run again on benches that break
  one promise of the brief at a time ([`results/models/SHIFTED.md`](results/models/SHIFTED.md), 3 seeds each). Moving the dish or the flask by 10 to 30 mm, or
  swapping the Pandas for FR3 arms, cost 3 of them plates (`opus_4`, `fable_2` after practice, `fable_3` after practice). Another fill (250 mL, not 150) or a smaller flask cost far more: 4 of the 7
  first-try policies kept every plate on both (`fable_1`, `fable_3`, `opus_2`, `fable_4`), and 0 of the 8 tuned by practice.
  The scripted reference failed both at first as well: its waiting tilt was a constant for 150 mL. It now follows the flask.

So this separates things that usually come bundled: getting a physical procedure right from a
specification, debugging towards it, and ending up with something that still works when the bench
is not quite the one described. A real bench sits between them. People learn by practising as well,
but a contaminated plate is found days later and every one costs something.

Read this with its limits: a handful of first-try runs and up to three practice runs per model, one family
of models, isolation by instruction and transcript audit, and no perception (poses and millilitres
are given). The bench was corrected once after scoring began and everything was scored again; see
[`submissions/README.md`](submissions/README.md).
<!-- results:end -->

## Where this sits among existing benchmarks

Whether this already exists was checked before building further. The search and the reading of
the pages were done by a research agent (it opened each primary source). Nobody on the team has
read the papers yet, so check a row before citing it.

| Work | What it is | Compared with this |
|---|---|---|
| [SafeLab](https://proceedings.mlr.press/v306/bai26e.html) (ICML 2026) | 64 lab manipulation tasks scored on finishing *safely* (a "safe success rate") | the closest on rules checked during lab manipulation; its violations are spills, force and tilt, not sterile technique, and it scores policies, not model-written code |
| [SciHorizon-eLab](https://arxiv.org/abs/2609.30971) (2026) | compiles written lab protocols into simulated tasks with step-level success checks | the closest on rules derived from a protocol; its abstract mentions no sterility or contamination |
| [CaP-X](https://arxiv.org/abs/2603.22435) (2026), [Embodied First Exam](https://arxiv.org/abs/2611.12177) (2026) | language models write robot-control code and are scored in simulation | the closest on model-written controllers; success-style task checks, no lab protocol |
| [AutoBio](https://arxiv.org/abs/2505.14030) (2025), [LabUtopia](https://arxiv.org/abs/2505.22634) (NeurIPS 2025 D&B), [Chemistry3D](https://arxiv.org/abs/2406.08160) (2024) | lab simulators and task suites for embodied agents and vision-language-action models | far richer scenes and many more tasks; their abstracts describe task completion, not rules of technique |
| [Project Fetch](https://www.anthropic.com/research/project-fetch-robot-dog) (Anthropic, 2025 and 2026) | people with and without Claude, and later Claude alone, programming a real quadruped | a study on real hardware, not a lab task |
| [LabSafety Bench](https://arxiv.org/abs/2410.14182), [LAB-Bench](https://arxiv.org/abs/2407.10362), [BioPlanner](https://arxiv.org/abs/2310.10632) | what language models *know* about lab safety, biology practice and protocols | questions and plans; no robot, no physics |

The agent's one targeted search for a benchmark that checks aseptic or sterile technique in
simulation found none. So the combination here appears to be unoccupied: **rules of sterile
technique checked by the simulator while the robot works, used to score controllers written by
language models**. Each ingredient has stronger precedent elsewhere (richer simulators, more tasks,
real vision), and that is the honest way to read this: one protocol step, done carefully, not a
suite.

What a sceptical reviewer would say, and where it stands:

- *Observations are privileged.* True: poses and millilitres come from the simulator. Cameras are
  there (`obs["images"]`) but no contestant has used them.
- *The liquid is not a fluid simulation.* True, see below.
- *One task.* True.
- *First-try failure is just a budget artefact.* It is a budget effect and that is the point of
  reporting both tracks; see the results.
- *Ten seeds that differ by millimetres show one bench memorised.* Largely true of the policies
  tuned by practice, less so of the first-try ones; that is what
  [`results/models/SHIFTED.md`](results/models/SHIFTED.md) measures.
- *Some thresholds are assumed.* They are marked in the rules table and each is one field to change.

## What is verified

Run on a laptop (MuJoCo 3.12, Python 3.12), reproducible with the commands above:

- The scripted reference keeps all 14 rules on development seeds 0 to 4 and on the ten held-out
  seeds 1000 to 1009 (about 21.9 mL in the dish, dish open 4.6 to 4.7 s of the 5 s allowed,
  nothing spilled).
- Each of the 13 failure variants breaks the rule it was written to break on seeds 0 to 2; the rule
  monitor, not the script, makes the call. `media/RESULTS.md` lists what else falls with it.
- On the FR3 the same holds: the reference keeps all 14 rules and each of the 13 variants breaks its
  rule, on seeds 0 to 2. On held-out seeds 1000 to 1002 the reference and the six model-written
  policies that made ten of ten are all accepted on the FR3 as well, unchanged.
- The reference also keeps every rule with 250 mL in the flask, and with the smaller 250 mL flask
  the bench picks for 100 mL (seeds 1000 to 1002). It did not until its waiting tilt was made to
  follow the flask; on the standard bench it is unchanged.
- The model results above: every policy is in `submissions/`, every score in `results/models/`.
- `pytest tests/test_rules.py tests/test_workcell.py`: the rule monitor on a stand-in bench, and
  the workcell in simulation.

Not verified, or known to be weak:

- The liquid is a reduced-order model (tilted-vessel outflow, a ballistic stream, spreading on the
  dish floor), not a fluid simulation. It was written for this project and has unit tests, but it
  has not been compared with a real pour. Contestants found its quirks: flow starts sharply near
  89 degrees of tilt and one more degree is worth about 18 mL.
- The reference pours 22 mL, not 20: without a swirl, 20 mL covers 96% of the floor in the model.
- Rules 5, 7, 8, 10 and 11 and the fill window use assumed numbers, not sourced ones; see the table.
- The 5 s limit is tight: the reference uses 4.6 s. Whether a careful human meets it is a question
  for the biologist.
- No vision-language-action model has been run, and no model outside the Claude family.
- The 14-rule monitor runs only on the MuJoCo bench. The Isaac Lab-Arena task shares the protocol
  numbers and the liquid model, and passes three of its five tests in Isaac Sim; see below.

## Also in this repository

| Path | What it is |
|---|---|
| `wetlab_bench/` | the benchmark described above (MuJoCo) |
| `wetlab_arena/` | the same protocol as a task for NVIDIA Isaac Lab-Arena, six plates, with the liquid model both share; and a teaching microbiology lab as a USD stage built from NVIDIA SimReady assets referenced by URL |
| `media/` | clips, stills and the results table of the scripted runs |
| `examples/` | a minimal policy to start from |
| `submissions/`, `results/models/` | the policies models wrote and their scores on the held-out seeds |
| `scripts/` | `summarize_models.py`, `shift_models.py` and `film_models.py` make the tables and clips of the model runs; `scripts/isaac/` holds the Isaac Sim render scripts |
| `results/`, `render/` | kit-less Isaac Lab (Newton) runs of the Arena task and their raw results |
| `tests/` | rule monitor, workcell, liquid model, assets, offline Arena tests, and the tests that need Isaac Sim |

### The same protocol in Isaac Sim

![The teaching lab, path-traced in Isaac Sim](media/isaac/lab_pathtraced_overview.jpg)

![The task bench in that room: dish stacks, lamp, flasks](media/isaac/lab_pathtraced_plates.jpg)

The room is a USD stage that `wetlab_arena` generates: 236 placements of NVIDIA SimReady and Isaac
assets, referenced by URL, around the task bench and its labware. The pictures are path-traced
stills (128 samples per pixel) from Isaac Sim 6.2.0, made with
[`scripts/isaac/render_lab.py`](scripts/isaac/render_lab.py); all 236 references resolved. More
views are in [`media/isaac/`](media/isaac), including the Arena environment itself after two
seconds of PhysX (`arena_env_*.jpg`, six of six lids seated).

The Isaac Lab-Arena task (six plates) was run on 5 December 2026 in Isaac Sim 6.2.0, PhysX on the
GPU of an NVIDIA GB10, with [`tests/test_in_simulator.py`](tests/test_in_simulator.py), each test
in its own process:

| Test | Result |
|---|---|
| Six stacked plates stay put for 10 s | pass: 0.02 mm drift, 0.54 mm sink |
| Agar mass and render meshes follow the liquid model | pass |
| Scripted reference pours six valid plates | pass: 20.5 to 20.8 mL per plate, success at step 935 of 1035 |
| Twelve-high stacks stay put for 10 s | **fail**: the stacks stay up and seated (1.5 mm drift, 3.2 mm sink), but one dish is still moving after 10 s |
| Scene with the GR1 humanoid | **unreliable**: passed in two runs, died in four with a segmentation fault inside Isaac Lab's `enable_extension` while the robot's IK controller was created |

Two settings had to change before anything passed. With Arena's preset of 32 velocity iterations
the stacks of 8 g dishes flew apart within one control step, so the labware uses 1. And the dishes'
contact offset went from 1 mm to 0.3 mm, below the thickness of a lid's top, which cut the slide of
a twelve-high stack from 23 mm to 1.5 mm. The first run of the suite also showed a false pass: the
scripted test accepted any termination, and the episode had ended at step 5 when the stacks blew
up. It now requires the `success` term.

Before that, the task had been run kit-less with the Newton solver on a laptop (six plates idle
stay put; its scripted reference pours six valid plates).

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
