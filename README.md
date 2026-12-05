# CoBio

A robotics benchmark for wet-lab work: a model pours an agar plate with two robot arms, seeing only
camera pictures and what the arms report about themselves, and physics judges the plate on 14 rules
of sterile technique.

**[Results page](https://andremirdain.github.io/robot-builder-bench/)** · [every judged run](results/camera_loop/README.md) · [a clip of every judged run](media/videos/vision_loop/per_run)

![What the model is shown after a motion: four camera views, and the front view during the motion](media/videos/vision_loop/what_the_model_sees.jpg)

Pouring an agar plate is one step of a real microbiology protocol. Two stock robot arms stand at a
lab bench with a Petri dish, a flask of molten agar and a flame. The lid has to come off, about
20 mL has to go in, and the plate has to be closed again, the way a lab instructor would want it:

- Leave the dish open longer than 5 seconds: contaminated, plate rejected.
- Work further than 10 cm from the flame: rejected.
- Put the lid down on the bench, turn it over, touch the flask to the dish, spill, overfill: rejected.

The model writes no program. It looks at pictures from the bench cameras, commands a short motion,
the bench carries it out, and it looks again. It is never given where the dish, the lid or the flask
are, how much agar is where, or whether a rule is broken. The score is accepted plates per hour of
bench time, against a commercial plate pourer rated at 900 plates per hour.

> Hackathon work in progress (Frontier AI Evals Hackathon, Open track). Read
> [What is verified](#what-is-verified) before quoting a number.

**Result so far.** 11 judged plates, one attempt each. Claude Fable 5.2 with colour cameras had
**1 of 5** plates accepted, a time score of **3.2%**; with colour and depth, 0 of 5. GPT-6.2 Astra
had 0 of 1. [Details below.](#results)

## What the model sees and what it commands

Everything here is [`model_runner/vision_loop.py`](model_runner/vision_loop.py). One experiment is
one plate, one attempt: nothing can be undone or tried again.

**What it is told.** The task ([`wetlab_bench/task.py`](wetlab_bench/task.py): the bench and its
nominal layout, the labware's sizes, the two arms and their fingertips, the 14 rules with their
numbers), then how the loop works. The whole text is the file `PROMPT.md` of an experiment.

**What it gets back from every call:**

- one JPEG: four camera views of 400 x 400 pixels at the end of the motion (front, top, and one
  wrist camera on each hand), and under them up to four smaller front views taken during the motion;
- the simulated time, and the real minutes used;
- for each arm, what the arm reports about itself: where its tool point is and where it was last
  told to be, which way the hand points and the fingers close, how far the fingers are open and
  what they were told.

With `--sensors rgbd` every camera is a depth camera as well: the model may ask what a camera
measures at up to 20 pixels per call and gets points in the bench frame.

**What it never gets:** the position of the dish, the lid, the flask or the flame's lamp (it is
told the nominal places, and that the dish and the flask are not there); millilitres in the flask or
the dish; which rules are kept or broken; the verdict, even after the episode. Two tests hold this
down ([`tests/test_camera_loop.py`](tests/test_camera_loop.py)): what the command prints, and every
message that goes to a model behind an API, is searched for object names, volumes and rule names.

**What it commands:**

| Command | What it does |
|---|---|
| `look` | pictures of the bench as it is; no simulated time passes |
| `move` | one motion of at most 3 simulated seconds, then pictures. A motion is one segment or a list of segments of 0.1 to 3 s each; for each arm a target for the tool point (absolute or relative), a turn of the hand about an axis (optionally swinging around a point, which is how a flask is tipped about its lip) or an absolute orientation, and a finger opening from 0 to 0.04 m |
| `point` | with depth cameras only: the measured points at chosen pixels of one camera |
| `done` | the model says it has finished: the plate stands for 8 s and is judged |

Simulated time stands still while the model thinks. The rules count simulated seconds: the dish may
be open for 5 s in all, however long the model takes between two motions. An episode ends at `done`,
after 60 simulated seconds, or after 60 minutes of real time, thinking included; then it is judged
as it stands. No more than 150 motions are carried out.

**The bench is different for every plate.** From the experiment's seed the dish is moved by up to
8 mm away from the lamp and up to 15 mm sideways, the flask by up to 20 mm each way, and each hand
starts up to about 3 cm from its usual place. The bench adds its own 3 mm of jitter and 3% on the
amount of agar. The cameras are fixed to the bench and do not follow the dish.

**Two ways to put a model in the loop,** with the same bench, the same words and the same pictures:

- as an agent session: the model calls the experiment's command from its shell tool and opens each
  picture file itself;
- behind an API ([`model_runner/vision_api.py`](model_runner/vision_api.py)): the commands are
  function tools and each picture follows as an image. Nothing but the task text, the bench's own
  output and the pictures goes to the provider: no local path, no name.

The episode is stepped by the benchmark's own `Workcell` and judged by its own rule monitor. The
arms are the published Frankas with their joint limits and speeds; the tool trails its command.

## The rules

Every number is a field of `RuleSpec` in [`wetlab_bench/rules.py`](wetlab_bench/rules.py). Change
one there and the benchmark, the task text and the videos change with it.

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

![One still per scripted run: the reference and a deliberate failure for every rule](media/failures.jpg)

The rule monitor is checked against known motions: [`media/reel.mp4`](media/reel.mp4) shows the
scripted reference keeping every rule and then one deliberate failure per rule, with the checklist
on screen and a banner at the moment a rule breaks. Single clips and what the monitor saw in each
are in [`media/RESULTS.md`](media/RESULTS.md).

## Scoring: accepted plates per hour

The headline number is the **time score**: the accepted plates a model makes per hour of bench
time, as a fraction of what a commercial plate pourer is rated at.

```
plates_per_hour = 3600 * accepted_plates / total_bench_seconds
time_score      = min(1, plates_per_hour / 900)
```

- **The rules stay the gate.** A plate counts only when all 14 rules hold. A rejected plate earns
  nothing however fast it was made, and its time still counts: `total_bench_seconds` adds up the
  simulated seconds of every judged episode of a row, accepted or not. No plate accepted gives 0.
- **Why time.** A count of accepted plates stops telling models apart once plates are accepted
  regularly; time does not. Among the stored runs one plate was accepted, so today the time score
  says little more than the count does. Plates accepted keeps its own column.
- **Par is 900 plates per hour**, one number: `ScoreSpec.par_plates_per_hour` in
  [`wetlab_bench/score.py`](wetlab_bench/score.py). It is the rating of the Systec Mediafill, up to
  900 Petri dishes per hour (read on the vendor page, which ties the figure to no dish size or fill
  volume). Vendor-rated throughput of commercial plate pourers ranges from about 450 to 900 plates
  per hour: Systec Mediafill up to 900 (read on the vendor page); Teknolabo MiniPetri up to 450
  (read on the spec page); bioMerieux APS ONE reported at 650 standard and 800 with its turbo kit
  in the current brochure, 850 at 18 mL in a 2015 brochure (reported second-hand, not opened by
  us). These are marketing ratings of dedicated machines, not measurements.
- **The clock includes the fixed 8 s a poured plate must stand before it is judged**
  (`STANDING_SECONDS`). An episode's seconds run from its start to the judging of the plate. So
  nothing can make more than 450 plates per hour here: the ceiling is a time score of 50%, not 100%.
  A result file records `standing_seconds`, so the clock can be read another way later without
  running anything again. (An episode the simulator stops as unstable is judged at once, without
  the stand; none of the stored camera runs ended that way.)
- **One function.** `wetlab_bench.score.time_score(episodes)` computes all of it, and
  `result_record()` writes `plates_per_hour`, `time_score`, `bench_seconds`, `par_plates_per_hour`
  and `standing_seconds` into the result of every camera-loop experiment.

**No stored run was told that time counts.** The words the model gets ask for an accepted plate and
say nothing about speed. The time scores below are a reading of runs made for acceptance: how fast
the models happened to be, not how fast a model makes a plate when asked to be quick.

What the score does not capture:

- **The time the model takes to think.** Simulated time stands still between motions, and the
  score counts simulated seconds only. A real bench does not wait: molten agar cools and sets. The
  judged agent-session runs took 42 to 54 real minutes for one plate each. Real minutes are in
  every result file and in no score.
- **A lab's throughput.** It is simulated bench time for one plate, from start to judged: no dish
  supply, stacking, flask refills, cooling or drying. Par is a pump-and-carousel machine's
  marketing rating; the percentage is a yardstick, not a claim that two arms compete with one.
- **Near misses.** A plate one rule short earns what no plate earns. Rules kept per plate stays in
  the tables.
- **Margin.** Seconds can be bought by running closer to a limit (the dish may be open 5 s). The
  score sees the seconds, not how close it came.
- **The cost of a failure, evenly.** A rejected plate costs its own duration, so a run that gives
  up early is charged less than one that runs into the 60 s limit.
- **Compute and money.** Not the tokens, not the dollars; those are in the result files where the
  provider reported them.

## Quick start

```bash
pip install -e ".[bench]"
```

```bash
python -m wetlab_bench fetch
```

`fetch` clones the robot models from MuJoCo Menagerie at a pinned commit (they are not stored here).
Everything runs on a laptop CPU. On a headless Linux machine set `MUJOCO_GL=egl`.

One plate by hand, to see what a model gets:

```bash
python -m model_runner.vision_loop --dir runs/try/plate_1000 new --seed 1000
```

```bash
runs/try/plate_1000/v look
```

```bash
runs/try/plate_1000/v move '{"duration": 1.0, "lid": {"delta": [0, 0, -0.05]}}'
```

```bash
runs/try/plate_1000/v done
```

`new` makes the randomised bench for that seed and writes two things into the folder: `PROMPT.md`,
every word the model is told, and `v`, the experiment's own command. Each call replays the episode
from its start (it is deterministic and takes a few seconds), so no process has to stay alive. After
`done` the result is in `runs/try/_results/plate_1000.json`, next to the experiment's folder and
never in it: all 14 rules with what the monitor saw, the measured values and the time-score fields.

| To do this | Run |
|---|---|
| Put a model in the loop as an agent session | start a fresh session of the model with a shell tool and a file-reading tool, working in the experiment's folder, and give it `PROMPT.md` as its task. Tell it nothing else |
| Put a model behind an API in the loop | `pip install -e ".[bench,api]"`, then `python -m model_runner.vision_api --model LAB/MODEL --seeds 1000 1001 --sensors rgb rgbd --root runs/experiments --label NAME --out bench_runs/vision --max-usd N --max-usd-per-episode N` (the key comes from `OPENROUTER_API_KEY`; this spends money) |
| Add depth cameras | `new --sensors rgbd` |
| Show the lab room around the bench | `new --backdrop lab` ([below](#training-bench-and-evaluation-bench)) |
| Film an experiment | `python -m model_runner.vision_loop --dir runs/try/plate_1000 film --out plate.mp4` |
| Collect the results of a batch | `python -m model_runner.camera_results --root runs/experiments --runs bench_runs/vision --out results/camera_loop` |
| Run the scripted reference on the same benches | `python scripts/reference_results.py --bench camera --seeds 1000 1001 1002 1003 1004` |

The bench itself, without a model:

| Command | What it does |
|---|---|
| `python -m wetlab_bench rules` | print the rules with their numbers |
| `python -m wetlab_bench run --variant NAME [--video FILE]` | the scripted reference (`pass`) or one of its deliberate failures |
| `python -m wetlab_bench check --seeds 0 1 2` | every variant on those seeds; says whether each broke the rule it was meant to |
| `python -m wetlab_bench demo --out media` | film every variant; writes clips, stills, the reel and the results table |
| `python -m wetlab_bench harness --model smolvla_libero --mode subgoal\|alone --seeds ...` | put a vision-language-action model in the loop, with code that checks its sub-goal and takes over ([below](#a-vision-language-action-model-in-the-loop)) |
| `python -m wetlab_bench demos --out DIR --seeds ... [--hz 10] [--check]` | write demonstrations for training a camera-driven policy: pictures, joint angles and joint targets of the scripted reference making accepted plates |

## Results

Every number in this section is in [`results/camera_loop/`](results/camera_loop): one file per
judged run in `per_run/`, the rows below in `summary.json`. A test computes the rows again from the
per-run files ([`tests/test_camera_results.py`](tests/test_camera_results.py)). One attempt per
plate, seeds 1000 to 1004, at most 60 real minutes per plate.

| Model | Cameras | Driven as | Plates accepted | Time score | Accepted plates per hour | Bench seconds | Started, never judged |
|---|---|---|---|---|---|---|---|
| Claude Fable 5.2 | colour | agent session | **1 of 5** | **3.2%** | 29.1 | 123.8 | 0 |
| Claude Fable 5.2 | colour and depth | agent session | **0 of 5** | **0.0%** | 0.0 | 142.1 | 0 |
| GPT-6.2 Astra | colour | API, reasoning set to high | **0 of 1** | **0.0%** | 0.0 | 20.7 | 10 |

- **11 judged plates, 1 accepted:** Claude Fable 5.2, colour cameras, seed 1003, in 23.98 s of
  bench time, with 24.2 mL in the dish and the dish open for 4.24 s
  ([clip](media/videos/vision_loop/per_run/camera_loop_fable_1003_accepted.mp4),
  [record](results/camera_loop/per_run/fable_1003.json)).
- **Every rejected plate failed on the amount of agar.** All 10 broke rule 9 (15 to 25 mL in the
  dish): 8 held more, 25.4 to 75.9 mL, and 2 held less, 2.4 and 3.1 mL. 6 of them also spilled more
  than 3 mL. The sterility rules were mostly kept: no rejected plate was open longer than 5 s, and
  the rules watched all through were broken twice (the arms hit something once; agar left the flask
  further than 10 cm from the flame once). Rules kept per plate: 11 to 13 of 14.
- **Depth did not help in these five plates.** With depth readings the same model had 0 of 5.
  Five plates per row is a small sample.
- **28 more runs were started and never judged; they are not results.** GPT-6.2 Astra: 10 with
  colour cameras and 8 with colour and depth, ended by a billing error from the API gateway at
  their first turns or stopped by the operator. Claude Opus 5.5: 5 and 5, stopped by the operator
  at about 25 real minutes. Each is listed with its reason in
  [`results/camera_loop/void.json`](results/camera_loop/void.json). A model with no judged plate
  has no score, not a score of zero.

Read with these limits, which the [results folder](results/camera_loop/README.md) states as well:

- The rows are not like for like. The Claude model ran as an agent session, whose own loop and
  system prompt are part of what was measured; GPT-6.2 Astra ran through the API loop. Reasoning
  settings are each lab's own names.
- The first batch (Claude Fable 5.2, colour cameras) was told 40 real minutes while 60 were
  enforced, and its first look came from cameras that followed the dish; the cameras were fixed to
  the bench after that.
- The stored runs were made with the lab room around the bench (the bench at commit `3ec693c`,
  where that backdrop is the default). The task text told the model that the bench top carries
  lines every 10 cm; with that backdrop it carries none. See the picture at the top.
- The runs were made from another checkout, before the camera loop was in this tree, and were not
  run again from it. The repository holds each run's record and clip, not its transcript.

**Can these benches be done at all?** The benchmark's own scripted reference
([`wetlab_bench/scripted.py`](wetlab_bench/scripted.py)) is the check. It reads the simulator
directly: where the dish and the flask stand and how much agar has landed. No model gets that
state, and the reference is not a contestant.

| Scripted reference (reads simulator state) | Seeds | Plates accepted | Time score | Accepted plates per hour | Bench seconds |
|---|---|---|---|---|---|
| on the standard bench, which it was written for | 1000 to 1009 | 10 of 10 | 16.2% | 146.1 | 246.4 |
| on the camera loop's benches | 1000 to 1004 | 4 of 5 | 13.0% | 116.9 | 123.2 |

So an accepted plate takes about 24.6 s on the bench clock when the positions are known, and the
one plate a model had accepted took 23.98 s. On the camera loop's bench for seed 1001 (the dish
14 mm to one side, the flask 16 mm to the other) the reference loses its plate: the two arms touch
(32 N) and the dish is open 5.5 s. Its choreography is fixed and was written for the standard
bench, so this shows that the choreography does not fit that bench, not that the bench cannot be
done. But nothing has yet made an accepted plate on it: both model runs on seed 1001 were rejected.
Records: [`results/reference/`](results/reference), written by
[`scripts/reference_results.py`](scripts/reference_results.py).

## The robots

Two arms of the same body stand at the bench. The camera loop uses the Panda; the bench also has
the FR3 (`--robot` on the scripted commands):

| Body | Why it is here |
|---|---|
| Franka Emika Panda | the body most public manipulation data was recorded on (DROID, LIBERO, Open X-Embodiment) |
| Franka Research 3, with the same Franka Hand on its flange | the Panda's successor: different joint limits and speeds, same hand |

Both come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are used
as published: links, joints, joint and torque limits and servo gains are untouched (tests check
this). Two things are changed at the fingers, because the stock hand cannot do the job:

- **Fingertips.** The Franka Hand opens to 80 mm; a 90 mm dish lid is 91.5 mm across. Each hand
  carries bolt-on fingertips: a 120 degree V for the flask neck, set-back flat pads for the lid.
- **Grip force.** The Menagerie hand is a soft spring (about 2 N on a flask neck). Here the finger
  servo is stiff and force-capped: 40 N per finger on the flask, 3 N on the lid.

Both bodies are Frankas with the Franka Hand; a body with a different gripper (a UR5e with a
Robotiq 2F-85, an ALOHA) needs its own fingertips and has not been added.

## A vision-language-action model in the loop

The camera loop puts a general model at the bench, one short motion at a time. A
vision-language-action model (VLA) is the other kind of camera-driven controller: it returns joint
or tool steps many times a second. It goes through the same bench and the same rules behind
[`wetlab_bench/vla.py`](wetlab_bench/vla.py): it gets camera pictures, the joints of its arms and
one sentence of instruction, and nothing privileged.

[`wetlab_bench/harness.py`](wetlab_bench/harness.py) runs a VLA the way
[X-Harness](https://arxiv.org/abs/2611.34778) found works best: code gives the VLA a short
sub-goal in words and a time limit, checks from the bench whether the sub-goal was reached, and
carries on or takes over. In the paper a reasoning model writes that code. Here it is written by
hand, and the code that takes over is the scripted reference, which reads simulator state: the
harness shows what the VLA did with its sub-goal, and the plates accepted after a take-over are
the reference's, not the VLA's.

The VLA run is [SmolVLA](https://huggingface.co/lerobot/smolvla_libero) (450 M parameters), the
checkpoint fine-tuned on LIBERO, whose robot is a simulated Panda like the pour arm. It was used
**as downloaded, with no training on this bench**. It sees two 256 x 256 camera pictures and the
tool pose and returns tool steps for the pour arm, about 0.7 s per chunk on a laptop.

| Mode | What the VLA is asked | Seeds | Result |
|---|---|---|---|
| `subgoal` | "pick up the flask", 8 s, then code checks that the flask left the bench | 1000 to 1004 | sub-goal reached **0 of 5**; code took over each time and **5 of 5** plates were accepted |
| `alone` | the whole task in one sentence, 45 s, pour arm only | 1000 to 1002 | **0 of 3** plates; 11 of 14 rules kept; it drove the arm into the bench (`no_collision`) and poured nothing |

![Left: the harness took over and the plate was accepted. Right: the VLA alone hit the bench](media/vla_harness.jpg)

Clips: [`media/vla_subgoal_1000.mp4`](media/vla_subgoal_1000.mp4), [`media/vla_alone_1000.mp4`](media/vla_alone_1000.mp4).
Scores: [`results/harness/`](results/harness).

With the lab backdrop (`--backdrop lab`, seeds 1000 to 1002) both rows came out the same: sub-goal
reached 0 of 3 and 3 of 3 plates accepted after the take-over; alone, 0 of 3.

What this does and does not show. A VLA trained on another bench does nothing useful here
unaided, which is what one would expect, and the 14 rules catch it. The harness makes that safe
to try: a sub-goal that is not reached costs 8 seconds and no rule. It does not show what a VLA
*trained for this bench* would do; none has been trained. The mapping from LIBERO's conventions
(action scale, frames, which way up the pictures are) was set by reading its documentation, not
tuned, and only one arm was given to the model.

```bash
pip install lerobot
python -m wetlab_bench harness --model smolvla_libero --mode subgoal --seeds 1000 1001 --video out.mp4
```

OpenVLA (7 B parameters) plugs into the same harness over HTTP
([`scripts/serve_openvla.py`](scripts/serve_openvla.py) on a GPU machine, `--model openvla --url ...`).
The server and client are written and the client is tested against a stand-in, but **OpenVLA itself
was not run**: its 15 GB of weights did not finish downloading in the time there was.

## Training bench and evaluation bench

The bench comes with two looks. The physics, the rules and the scores are the same; only what
the cameras see around the bench differs.

| | `--backdrop plain` | `--backdrop lab` |
|---|---|---|
| Around the bench | a plain sky and a grid on the bench top | the teaching lab below, path-traced in Isaac Sim, as a far backdrop; no grid; a cabinet under the bench top and a row of bench clutter along its far edge (towel roll, wash bottle, media bottle, tip box, gloves, pen, timer) that only the cameras see |
| Default on branch | `main` | [`eval`](../../tree/eval) |
| Meant for | writing and training controllers | scoring them where the pictures look like a lab |

The camera loop keeps the backdrop with each experiment and writes it into the result. The stored
camera runs were made with the lab backdrop; an experiment started from this branch gets the plain
one unless `new --backdrop lab` is given.

![The six bench cameras with the lab backdrop](media/lab_backdrop.jpg)

The four views a camera-driven controller is given during an episode, with the lab backdrop
([`media/lab_cameras.mp4`](media/lab_cameras.mp4), made by [`scripts/film_cameras.py`](scripts/film_cameras.py)):

![Front, top and both wrist cameras during the pour, lab backdrop](media/lab_cameras.jpg)

The backdrop is six pictures taken from one point 0.30 m above the bench top in the lab room
([`scripts/isaac/render_lab_cubemap.py`](scripts/isaac/render_lab_cubemap.py), 256 samples per pixel) and laid out for MuJoCo by
[`scripts/make_backdrop.py`](scripts/make_backdrop.py). A test runs the same controller on the same seed with
both and requires identical measurements. It is a picture, not a room: things in it do not shift
as a camera moves, nothing in it can be touched, and the bench's own lighting does not change. The
clutter on the bench has no mass and touches nothing, so an arm could pass through it; it stands
where the reference's arms do not go.

**The same episode inside the room.** An episode from the bench can be replayed, picture by picture,
inside the lab room itself in Isaac Sim, from the same camera places:

```bash
python scripts/record_trajectory.py --seed 1000 --out reference_1000.json
```

```bash
python scripts/isaac/replay_in_lab.py --trajectory reference_1000.json --out replay_out --spp 64 --every 2
```

The first runs on a laptop and records the pose of every arm link and piece of labware at 25 Hz;
the second needs Isaac Sim 6.x and an RTX GPU, and without `--spp` uses the real-time ray tracer.

![The scripted reference on seed 1000, replayed in the lab room and path-traced](media/isaac/replay_pathtraced.jpg)

![The bench's own pictures above, the replay in the room below, at the same instants](media/isaac/replay_compare.jpg)

The whole episode as a film: [`media/isaac_replay_1000.mp4`](media/isaac_replay_1000.mp4) (real-time ray tracing,
0.3 s per picture). It is a replay for pictures: the bench (MuJoCo) still decides whether the plate
is accepted, no physics runs and no rule is checked in Isaac Sim, there is no stream of agar, and
clear plastic is a simple see-through material. It was run once, on one machine; what was and was
not checked is in [`scripts/isaac/REPLAY.md`](scripts/isaac/REPLAY.md).
Running the whole two-arm task with physics inside Isaac Sim is not built.

**Demonstrations for training.** `python -m wetlab_bench demos --out demos --seeds 0 1 2 3 4` writes one
file per seed with what a camera-driven policy would have lived through while the scripted reference
made an accepted plate: the pictures of three cameras, the 16-number state (joints and finger opening
of both arms) and the 16-number action (the joint targets the bench was given), at 10 Hz, in the layout
[`wetlab_bench/vla.py`](wetlab_bench/vla.py) expects a model to return. With `--check` each episode's actions are
played back through that adapter; on seeds 0 and 1 the played-back plate was accepted at 10 Hz and
at 50 Hz. Seeds 1000 to 1009 are refused. No model has been trained on these yet.

## Where this sits among existing benchmarks

Whether this already exists was checked before building further. The search and the reading of
the pages were done by a research agent (it opened each primary source). Nobody on the team has
read the papers yet, so check a row before citing it.

| Work | What it is | Compared with this |
|---|---|---|
| [SafeLab](https://proceedings.mlr.press/v306/bai26e.html) (ICML 2026) | 64 lab manipulation tasks scored on finishing *safely* (a "safe success rate") | the closest on rules checked during lab manipulation; its violations are spills, force and tilt, not sterile technique |
| [SciHorizon-eLab](https://arxiv.org/abs/2609.30971) (2026) | compiles written lab protocols into simulated tasks with step-level success checks | the closest on rules derived from a protocol; its abstract mentions no sterility or contamination |
| [CaP-X](https://arxiv.org/abs/2603.22435) (2026), [Embodied First Exam](https://arxiv.org/abs/2611.12177) (2026) | language models write robot-control code and are scored in simulation | there the model writes a program; here it is in the loop itself, on pictures. Success-style task checks, no lab protocol |
| [AutoBio](https://arxiv.org/abs/2505.14030) (2025), [LabUtopia](https://arxiv.org/abs/2505.22634) (NeurIPS 2025 D&B), [Chemistry3D](https://arxiv.org/abs/2406.08160) (2024) | lab simulators and task suites for embodied agents and vision-language-action models | far richer scenes and many more tasks; their abstracts describe task completion, not rules of technique |
| [X-Harness](https://arxiv.org/abs/2611.34778) (2026) | a study of how a reasoning model should use a VLA: through code that gives sub-goals and checks them | the arrangement the [VLA harness](#a-vision-language-action-model-in-the-loop) here follows; not a lab task |
| [Project Fetch](https://www.anthropic.com/research/project-fetch-robot-dog) (Anthropic, 2025 and 2026) | people with and without Claude, and later Claude alone, programming a real quadruped | a study on real hardware, not a lab task |
| [LabSafety Bench](https://arxiv.org/abs/2410.14182), [LAB-Bench](https://arxiv.org/abs/2407.10362), [BioPlanner](https://arxiv.org/abs/2310.10632) | what language models *know* about lab safety, biology practice and protocols | questions and plans; no robot, no physics |

The agent's one targeted search for a benchmark that checks aseptic or sterile technique in
simulation found none. So that part appears to be unoccupied: **rules of sterile technique checked
by the simulator while the robot works**. The search was made when this benchmark scored programs
written by models; it did not look for benchmarks in which a general model drives a robot step by
step from pictures, and there may well be such work that this table does not list. Each ingredient
has stronger precedent elsewhere (richer simulators, more tasks, real cameras), and that is the
honest way to read this: one protocol step, done carefully, not a suite.

What a sceptical reviewer would say, and where it stands:

- *The bench waits while the model thinks.* True, and the largest gap to a real bench; see
  [Scoring](#scoring-accepted-plates-per-hour).
- *The pictures are renders.* True: no sensor noise, blur or glare, and depth readings come from
  the renderer. What the arms report about themselves is exact.
- *The samples are tiny.* True: 11 judged plates, one attempt each.
- *The liquid is not a fluid simulation.* True, see below.
- *One task.* True.
- *Some thresholds are assumed.* They are marked in the rules table and each is one field to change.

## What is verified

Run on a laptop (MuJoCo 3.12, Python 3.12), reproducible with the commands above:

- The camera loop, offline, with a scripted stand-in for the model (no key, no network): a new
  experiment, `look`, one motion, `done`; the plate is judged by the 14 rules and the result
  carries the time-score fields; nothing printed or sent to a provider names an object's position,
  a volume or a rule; a model behind an API gets the same bench
  ([`tests/test_camera_loop.py`](tests/test_camera_loop.py)).
- The words the model gets are held by a fingerprint in the same test file, so they cannot change
  by accident. They are the words of the camera loop as the depth batch and the API run were given
  them.
- Every row of the stored summary is computed again from the per-run files, and the tables in this
  README and in the results folder are checked against the summary
  ([`tests/test_camera_results.py`](tests/test_camera_results.py)).
- The scripted reference keeps all 14 rules on seeds 1000 to 1009 of the standard bench (21.7 to
  21.9 mL in the dish, dish open 4.6 to 4.7 s of the 5 s allowed, nothing spilled:
  [`results/reference/standard_bench.json`](results/reference/standard_bench.json)) and on 4 of 5
  of the camera loop's benches; tests run it again on seeds 0 to 2 and on seed 1000 of each bench.
- Each of the 13 failure variants breaks the rule it was written to break; the rule monitor, not
  the script, makes the call. `media/RESULTS.md` lists what else falls with it.
- On the FR3 the reference keeps all 14 rules and the variants tested (`slow`, `low_pour`) break
  theirs.
- The reference also keeps every rule with 250 mL in the flask, and with the smaller 250 mL flask
  the bench picks for 100 mL.
- The VLA harness runs above (scores in `results/harness/`), and that the lab backdrop changes no
  measurement: a test runs the reference on one seed with either and requires the same numbers.

Not verified, or known to be weak:

- **The stored camera runs were not made from this tree** and have not been run again from it: see
  the limits under [Results](#results). Their transcripts and the pictures the models saw are not
  in the repository.
- **Whether every bench of the camera loop can be done.** The reference loses seed 1001, and no
  model has had a plate accepted there.
- **Separation of an agent session from the bench is by instruction.** The session works on the
  machine that holds the benchmark, and the experiment's folder holds `episode.json`, which
  records where the dish and the flask were put. The task text forbids reading anything but the
  pictures and says every call is logged; the repository holds no audit of the stored sessions. A
  model behind the API has no file access at all.
- **Two sentences of the task text come from an earlier version of the benchmark** and were left
  as the stored runs were given them: one names a value (`info[...]`, the finger opening at which
  the tips touch what the arm holds) that the model has no way to read, and the gap between the lid
  and the lamp is given for the standard bench's 3 mm of jitter, not for the camera loop's larger
  moves.
- The OpenRouter back end has tests against canned responses
  ([`tests/test_openrouter_backend.py`](tests/test_openrouter_backend.py)); they need the `openai`
  SDK and are skipped without it.
- The liquid is a reduced-order model (tilted-vessel outflow, a ballistic stream, spreading on the
  dish floor), not a fluid simulation. It was written for this project and has unit tests, but it
  has not been compared with a real pour. Flow starts sharply near 89 degrees of tilt and one more
  degree is worth about 18 mL.
- The reference pours 22 mL, not 20: without a swirl, 20 mL covers 96% of the floor in the model.
- Rules 5, 7, 8, 10 and 11 and the fill window use assumed numbers, not sourced ones; see the table.
- The 5 s limit is tight: the reference uses 4.6 s. Whether a careful human meets it is a question
  for the biologist.
- One vision-language-action model has been run, untrained for this bench and on a few seeds
  ([above](#a-vision-language-action-model-in-the-loop)); none trained for it.
- The 14-rule monitor runs only on the MuJoCo bench. The Isaac Lab-Arena task shares the protocol
  numbers and the liquid model, and passes three of its five tests in Isaac Sim; see below.

## The robot-builder kit track

A second track asks more of the model: from a kit of 36 priced part types it designs its own
machine for a step of the same lab work, checks it, and programs it. That track lives on the
branch [`robot-assembly`](https://github.com/andremirdain/robot-builder-bench/tree/robot-assembly)
(parts kit, compiler to MuJoCo, hardware check, task ladder, reference robots). Machines that
models designed and their records are on the branch
[`llm-bench`](https://github.com/andremirdain/robot-builder-bench/tree/llm-bench)
(`results/build_track_kit_0.4/`). Neither is part of `main`.

<!-- earlier-track:start -->
## An earlier track: a program that gets object positions

Before the camera loop, the benchmark asked a model to write a program (`policy.py`) that reads the
positions of the dish, the lid and the flask and the millilitres from the simulator 50 times a
second. That track tested planning and control under the rules, not perception, and nothing above
this section rests on it. Its material is still on this branch:

- results: [`results/models/RESULTS.md`](results/models/RESULTS.md), and the same programs on
  changed benches in [`results/models/SHIFTED.md`](results/models/SHIFTED.md);
- the programs and how the runs were made: [`submissions/`](submissions/README.md);
- commands: `python -m wetlab_bench brief`, `lint`, `eval` and `contest`
  (`python -m wetlab_bench --help`).
<!-- earlier-track:end -->

## Also in this repository

| Path | What it is |
|---|---|
| `model_runner/` | the camera loop: the experiment's command, the loop for a model behind an API, the collector of results |
| `wetlab_bench/` | the bench (MuJoCo): workcell, rule monitor, time score, task text, scripted reference, VLA harness |
| `wetlab_arena/` | the same protocol as a task for NVIDIA Isaac Lab-Arena, six plates, with the liquid model both share; and a teaching microbiology lab as a USD stage built from NVIDIA SimReady assets referenced by URL |
| `results/camera_loop/` | every judged camera-loop run, the summary, and the runs that were never judged |
| `results/reference/` | the scripted reference, scored on the standard bench and on the camera loop's benches |
| `results/harness/` | scores of the VLA-in-the-loop runs |
| `media/videos/vision_loop/` | a clip of every judged camera-loop run, and what the model is shown |
| `media/` | clips, stills and the results table of the scripted runs; [`media/ASPIRATION.md`](media/ASPIRATION.md) is a companion task (drawing media off cultured cells) with its own ten rules |
| `scripts/` | `reference_results.py` scores the scripted reference; `make_backdrop.py` lays the lab pictures out for the bench cameras; `film_cameras.py` films an episode through the bench cameras; `serve_openvla.py` serves OpenVLA to the harness; `record_trajectory.py` records an episode for replay; `scripts/isaac/` holds the Isaac Sim render and replay scripts |
| `results/`, `render/` | kit-less Isaac Lab (Newton) runs of the Arena task and their raw results |
| `tests/` | camera loop, stored results, rule monitor, workcell, time score, liquid model, assets, offline Arena tests, and the tests that need Isaac Sim |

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

## Credits and licences of things referenced

- Robot models: Franka Emika Panda and Franka Research 3, MuJoCo Menagerie, Apache-2.0; fetched at
  a pinned commit, not redistributed here.
- Lab scene assets: NVIDIA SimReady and Isaac assets, referenced by URL and not redistributed
  here, under the NVIDIA Omniverse licence.
- Reference photo for the lab layout: "Foothill-microbiology-01.jpg", Wikimedia Commons, public domain.

See [CONTRIBUTING.md](CONTRIBUTING.md) to take part.
