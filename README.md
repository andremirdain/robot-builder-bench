# wetlab-bench: can a model run a robot through real lab work without breaking sterile technique?

**[Cell culture video gallery and 10 benchmark rules](media/ASPIRATION.md)** · Watch the 41-second Isaac Sim demo, compare the passing run with three failures, and inspect the recorded scores.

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
**Result so far.** Given up to 25 practice episodes, **9 of 12 controllers** made
10 of 10 acceptable plates on unseen seeds (Fable 5.2 3 of 3, Opus 5.5 2 of 3, Sonnet 5.5 3 of 3 and Haiku 5.5 1 of 3). Given no practice and one submission,
**9 of 33 controllers** made every plate and 23 made none. With another flask or fill, 6 of the 9 first-try controllers that worked still work, and 0 of the 9 tuned by practice. [Details below.](#what-models-did-with-it)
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
| `python -m wetlab_bench brief [--first-try] [--brief-version corrected]` | the task as handed to whoever (or whatever) writes a policy; the current version states the [time score](#scoring-accepted-plates-per-hour) |
| `python -m wetlab_bench lint --policy FILE` | check that a policy loads and returns a well-formed action; runs no physics |
| `python -m wetlab_bench eval --policy FILE [--seeds ...] [--held-out] [--trace FILE] [--stills DIR] [--video FILE] [--json FILE]` | run a policy file, judge the plate and print the time score; `--json` writes the result file |
| `python -m wetlab_bench harness --model smolvla_libero --mode subgoal\|alone --seeds ...` | put a vision-language-action model in the loop, with code that checks its sub-goal and takes over ([below](#a-vision-language-action-model-in-the-loop)) |
| `python -m wetlab_bench demos --out DIR --seeds ... [--hz 10] [--check]` | write demonstrations for training a camera-driven policy: pictures, joint angles and joint targets of the scripted reference making accepted plates |
| `python -m wetlab_bench contest first_try\|practice FOLDER` | set up a folder for a model that is to write a policy: brief, example, a wrapper limited to what the track allows, and the prompt used for every run here |

`run`, `demo`, `eval` and `harness` take `--backdrop lab` to put the lab room around the bench for the
cameras ([training bench and evaluation bench](#training-bench-and-evaluation-bench)).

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

## Scoring: accepted plates per hour

The headline number of a program is its **time score**: the accepted plates it makes per hour of
bench time, as a fraction of what a commercial plate pourer is rated at.

```
plates_per_hour = 3600 * accepted_plates / total_bench_seconds
time_score      = min(1, plates_per_hour / 900)
```

- **The rules stay the gate.** A plate counts only when all 14 rules hold, and no rule changed. A
  rejected plate earns nothing however fast it was made, and its time still counts:
  `total_bench_seconds` adds up the simulated seconds of every held-out episode, accepted or not.
  No plate accepted gives 0.
- **Why time.** Acceptance saturates. 18 of the 45 programs here have all ten plates accepted, so
  the fraction accepted cannot tell them apart; their time scores run from 7.8% to 25.8%. Plates
  accepted keeps its own column in every table.
- **Par is 900 plates per hour**, one number: `ScoreSpec.par_plates_per_hour` in
  [`wetlab_bench/score.py`](wetlab_bench/score.py). It is the rating of the Systec Mediafill, up to
  900 Petri dishes per hour (read on the vendor page, which ties the figure to no dish size or fill
  volume). Vendor-rated throughput of commercial plate pourers ranges from about 450 to 900 plates
  per hour: Systec Mediafill up to 900 (read on the vendor page); Teknolabo MiniPetri up to 450
  (read on the spec page); bioMerieux APS ONE reported at 650 standard and 800 with its turbo kit
  in the current brochure, 850 at 18 mL in a 2015 brochure (reported second-hand, not opened by
  us). These are marketing ratings of dedicated machines, not measurements.
- **The clock includes the fixed 8 s a poured plate must stand before it is judged**
  (`STANDING_SECONDS`, the number the harness runs every episode with). An episode's seconds run
  from its start to the judging of the plate. So no program can make more than 450 plates per hour
  on this track: the ceiling is a time score of 50%, not 100%. A result file records
  `standing_seconds`, so the clock can be read another way later without running anything again.
  (An episode the simulator stops as unstable is judged at once, without the stand; none of the 450
  stored episodes ended that way: 430 ended when the program finished, 20 at the time limit.)
- **One function.** `wetlab_bench.score.time_score(episodes)` computes all of it. `eval --json`
  writes `plates_per_hour`, `time_score`, `bench_seconds`, `par_plates_per_hour` and
  `standing_seconds` at the top of a result file. `scripts/summarize_models.py` runs the same
  function on the episodes of the stored result files, which were written before time was scored
  and were not rewritten, and writes the tables and
  [`results/models/time_scores.json`](results/models/time_scores.json) (one row per run, for charts).

Time score of each model, all of its programs in a column pooled (accepted plates per hour, plates
accepted); per-run rows are in [`results/models/RESULTS.md`](results/models/RESULTS.md):

| Model | First try, first brief | First try, corrected brief | With practice, earliest brief | With practice, corrected brief |
|---|---|---|---|---|
| Fable 5.2 | **5.7%** (51.4 per hour, 20 of 30) | **9.1%** (82.0 per hour, 30 of 30) | **16.7%** (150.4 per hour, 10 of 10) | **16.4%** (148.0 per hour, 20 of 20) |
| Opus 5.5 | **5.1%** (46.1 per hour, 10 of 30) | **5.1%** (46.3 per hour, 23 of 60) | **18.9%** (169.7 per hour, 10 of 10) | **17.0%** (153.1 per hour, 19 of 20) |
| Sonnet 5.5 | **0.0%** (0.0 per hour, 0 of 30) | **2.2%** (19.7 per hour, 10 of 60) | **18.2%** (163.7 per hour, 10 of 10) | **20.4%** (183.5 per hour, 20 of 20) |
| Haiku 5.5 | **0.0%** (0.0 per hour, 0 of 30) | **0.0%** (0.0 per hour, 0 of 60) | **0.0%** (0.0 per hour, 0 of 10) | **6.0%** (53.9 per hour, 10 of 20) |

The fastest single program is `haiku_3` after practice: 232.2 plates per hour, 25.8%. The scripted
reference, from its three stored held-out episodes, makes 146.0 per hour: 16.2%.

**Every program in these tables was written before time was scored.** The briefs they were written
from asked for an accepted plate and said nothing about speed, so these numbers are a re-reading of
runs already made: how fast the programs happen to be, not how fast a model makes a plate when
asked to be quick. The brief now states the time score (`python -m wetlab_bench brief`; the one
before it is `--brief-version corrected`), and runs made from it get their own tables.

What the score does not capture:

- **A lab's throughput.** It is simulated bench time for one plate, from start to judged: no dish
  supply, stacking, flask refills, cooling or drying. Par is a pump-and-carousel machine's
  marketing rating; the percentage is a yardstick, not a claim that two arms compete with one.
- **Near misses.** A plate one rule short earns what no plate earns. Rules kept per plate stays in
  the tables.
- **Margin and carrying over.** A program can buy seconds by running closer to a limit (the dish
  may be open 5 s). The score sees the seconds, not how close it came, and not whether the program
  still works on a changed bench ([`results/models/SHIFTED.md`](results/models/SHIFTED.md)).
- **Ten independent trials.** The held-out seeds differ by millimetres: in 34 of the 45 runs all
  ten episodes last within 0.1 s of each other. A program's score is close to one measurement.
- **The cost of a failure, evenly.** A rejected plate costs its own duration, so a program that
  fails in 15 s is charged less than one that runs into the 60 s limit, and a model's pooled row
  weighs its slow failures most.
- **Anything but simulated seconds.** Not the wall clock, not compute, not the time or the practice
  episodes a model took to write the program.

<!-- one-task:start -->
## One task, one set of rules, two tracks

Pouring a plate is one task with one grading system, whoever pours it. The two stock arms of this
bench and a robot that a model designed from the parts kit (the builder track,
[Part 2](#part-2-robot-builder-track-design-the-robot-then-run-it), task `t6_plate`) are judged by
the same 14 rules, with the same numbers, by the same monitor, on the same bench and seeds; their
time is scored by the same function, and their results are written in the same file layout.

| | Main track (`wetlab_bench`) | Builder track (`robot_builder`, task `t6_plate`) |
|---|---|---|
| Rules, their texts and numbers | `RULES` and `RuleSpec` in [`wetlab_bench/rules.py`](wetlab_bench/rules.py) | the same objects, imported by [`robot_builder/plate.py`](robot_builder/plate.py); nothing is restated |
| Monitor | `RuleMonitor`, reading the `Workcell` | the same class, reading the kit robot's episode through `KitCell`, whose measuring code (positions, tilt, speed, pouring lip, millilitres, contact scan) is the `Workcell`'s own functions |
| Bench | `CellLayout`: 0.9 x 1.6 m, dish at (0.34, 0), flame at (0.262, 0), flask at (0.5, 0), built by `wetlab_bench/labware.py` | the same `CellLayout`, built by the same module |
| Seed N | dish and flask within 3 mm of their places, 150 mL of agar within 3 %, its start temperature | the same positions, amount and temperature for the same N |
| Seeds | practice 0 to 4, held-out 1000 to 1009 | the same |
| Time | 60 s, then the plate stands 8 s (`STANDING_SECONDS`) and is judged | the same |
| Verdict | plate accepted only if all 14 rules are kept; rules kept is reported | the same; the ladder's score is 1 for an accepted plate, else 0 |
| Time score | `time_score` in [`wetlab_bench/score.py`](wetlab_bench/score.py): accepted plates per hour of bench time over the held-out episodes, against a par of 900 per hour (`ScoreSpec`); with the stand in every episode's clock the ceiling is 450 per hour, a time score of 50% ([Scoring](#scoring-accepted-plates-per-hour)) | the same function, called on the builder's episodes; no second formula |
| Bench seconds of an episode | `measured.sim_seconds`: the monitor's clock, from the start of the episode to the judging of the plate, the 8 s it stands included | the same field from the same monitor, reading the kit robot's episode clock |
| Result file | `policy`, `accepted`, `bench_seconds`, `plates_per_hour`, `time_score`, `par_plates_per_hour`, `standing_seconds`, `episodes` (`seed`, `passed`, `rules_kept`, `broken`, `ended`, `error`, `measured`, `rules`), written by `result_record` | the same writer and keys, then one key `builder` (kit and task version, cost, mass, parts, rung, hardware check) |
| The robot | two Franka arms, given | designed by the contestant from the kit, within $2000 |
| What the controller reads | object poses and millilitres at every step | its own encoders and the sensors in its design |

The rules as both tracks print them (`python -m wetlab_bench rules --markdown`, and inside
`python -m robot_builder task t6_plate` and [`docs/t6_plate.md`](docs/t6_plate.md)):

| # | Rule | Judged | Id |
|---|---|---|---|
| 1 | The dish is open (lid off its base) for no longer than 5 s in total. | all through | `open_time` |
| 2 | While the dish is open it stays within 10 cm of the flame. | all through | `dish_near_flame` |
| 3 | Agar leaves the flask within 10 cm of the flame. | all through | `pour_near_flame` |
| 4 | The lid is never put down: off the dish, it touches nothing but the gripper. | all through | `lid_never_down` |
| 5 | The inside of the lid keeps facing down (tilt under 45 degrees). | all through | `lid_faces_down` |
| 6 | The flask never touches the dish or its lid. | all through | `no_touch` |
| 7 | Nothing is broken: no knock over 150 N on the flask, no more than 15 N from a gripper on the dish or its lid, squeezing or pressing. | all through | `intact` |
| 8 | The arms hit nothing: not the bench, the lamp or each other, and they touch labware with their fingertips only (contact over 2 N). | all through | `no_collision` |
| 9 | The dish holds 15 to 25 mL (target 20 mL). | at the end | `fill` |
| 10 | Agar covers at least 97% of the dish floor. | at the end | `coverage` |
| 11 | No more than 3 mL is spilled. | at the end | `spill` |
| 12 | The agar was poured between 45 and 60 C. | at the end | `pour_temperature` |
| 13 | The plate ends closed: lid seated, dish upright and at rest, gripper off. | at the end | `closed` |
| 14 | The flask ends upright on the bench, released. | at the end | `flask_returned` |

**How the rules read for a kit-built robot.** The rule texts are the main track's, word for word; where they say "gripper", "fingertips" and "arms", read them for a kit-built robot as follows.

- **Gripper, fingertips**: every part of the kit's *end effector* family (`gripper_s`, `gripper_w`, the three finger types, `vacuum_cup`) and every `printed` part. Only these may touch the dish, its lid or the flask (rule 8), and what they put on the dish or its lid counts towards the crush limit (rule 7). A vacuum cup sealed to a lid is holding it: the plate is not closed, and the lid not released, until the seal is let go (rule 13).
- **An arm**: one root part (`base_plate`, `scale` or `chassis`) with everything attached to it. Two roots are two arms, and they may not hit each other; within one arm, a gripping part pressing on a part that is not one counts the same way (rule 8), as it does for a stock arm's fingers against its own links.
- **Hitting the bench**: any part pressing on the bench top with more than the limit breaks rule 8, except the *locomotion* parts (`wheel_drive`, `caster`) a free-standing design stands on. A bolted root does not press on the bench. Wheels and casters are not gripping parts: they may not push labware either.

**What still differs between the tracks**, and whether it changes what a rule means:

| Difference | Changes a rule's meaning? |
|---|---|
| The robot: two stock arms on fixed bases, against any kit design within the budget, mounted anywhere on the bench, starting inside a workspace 0.15 m beyond the bench edges and 1.2 m high | No. Rules 7, 8, 13 and 14 need the reading above |
| Gripping surfaces: on a stock arm the two finger bodies of the hand; on a kit robot every end-effector part, the body of a kit gripper included, and every printed part | Rule 8 is a little wider for a kit gripper: its body may touch labware, a Franka hand's palm may not |
| An arm is one root part with all it carries. Parts of one arm that are not grippers may touch each other unjudged, as the links of one stock arm may | No |
| Wheels and casters may stand on the bench (a stock arm has none) | Rule 8 gets one exemption that the main track never needs |
| A vacuum cup holds by a seal, not by contact. A sealed cup counts as a gripper on the lid; what it presses down counts towards the 15 N limit, what it pulls up does not (the seal lets go at 6 N) | Rules 7 and 13 are applied to a way of holding the stock arms do not have |
| What the controller is given: poses and millilitres on the main track, only the design's own sensors here; both are told this seed's amount and temperature of agar | No. It makes the same task harder |
| Start: the stock arms begin beside the flask and above the dish. A kit design begins as its file says; one that overlaps labware or the lamp, or moves labware while only holding still, is refused before the episode, and then no plate is judged | No. Such a design gets no score card rather than a failed one |
| Endings only this track has: `robot_fell_off_bench`, `controller_too_slow`, `invalid_design`. The other four are written in the main track's words | No |
| A kit controller says it is done in the command of a control step, and that step is still run; a main-track policy that returns nothing ends without one. An episode that does the same thing is one control step (0.02 s) longer here | No. It costs a kit robot 0.02 s of bench time per episode: the most it can score is 448.88 plates per hour (49.88%) against 450 (50%) for the stock arms (tested: every rule and every other measured number of a do-nothing episode is equal) |
| A design that is refused before the episode (overlapping labware, over budget) has no episodes: no plates and no bench time, time score 0 | No. On the main track every episode runs, because the arms are given |
| Practice: 25 episodes or none on the main track; 30 simulations per task here, and the free hardware check | No |
| The ladder's rung, 0 to 8, exists only here. On this task rung 6 is a rejected plate and rung 8 an accepted one; rung 7 cannot occur | No |
| `t1` to `t5` are practice rungs with partial credit and `t7_protocol` is the six-plate protocol of `wetlab_arena` (15 s of unshielded exposure). They use the same breakage limits and target fill, imported from `RuleSpec`, but they are not this benchmark and are not judged by the 14 rules | They are other tasks |
| The practice rungs build their scenes with `robot_builder/labware.py`, a second copy of the same dish and flask code; its lamp (in `t7` only) is 80 mm across, the main track's 54 mm | Not for `t6_plate`, which uses the main track's module |

**What proves it.** [`tests/test_robot_builder_parity.py`](tests/test_robot_builder_parity.py) fails
if the tracks diverge:

- *one source*: `test_the_rules_and_the_monitor_are_the_main_tracks_own_objects`,
  `test_every_number_of_the_plate_task_is_the_main_tracks`,
  `test_a_number_changed_in_the_one_place_changes_both_tracks`,
  `test_the_brief_states_the_rules_in_the_main_tracks_words`, `test_both_briefs_state_the_same_rules`,
  `test_the_generated_docs_in_the_repository_are_current`;
- *same outcome, same verdict*: `test_the_same_outcome_gets_the_same_verdict_from_both_graders`
  (23 outcomes on a stand-in bench, covering all 14 rules) and
  `test_the_same_hand_moved_plate_is_judged_the_same_in_both_scenes` (the dish, lid and flask moved
  by hand through one clean pour and through one failure for each of the 13 rules labware alone can
  break, in the real scene of each track: the two reports are equal, rule for rule and number for
  number), `test_a_seed_is_the_same_bench_on_both_tracks`,
  `test_doing_nothing_is_judged_the_same_on_both_tracks`;
- *same score card*: `test_the_schema_is_read_from_real_main_track_results` (the layout is derived
  from the 45 result files in `results/models`, as the main track's writer lays them out today),
  `test_run_writes_a_result_the_main_tracks_schema_accepts`,
  `test_submit_scores_on_the_main_tracks_held_out_seeds_and_writes_its_schema`;
- *same time score*: `test_the_same_episodes_get_the_same_time_score_on_both_tracks`,
  `test_an_episodes_seconds_are_the_monitors_clock_on_both_tracks`.

**Graded so far on the builder track.** No kit-built robot has made an accepted plate. The three
machines that have controllers were built for other tasks, on another bench layout; they were run
through `t6_plate` unchanged, on the ten held-out seeds, and the score cards are in
[`results/builder/t6_plate/`](results/builder/t6_plate):

| Machine | What it is | Cost | Result | Rules broken | Time score | Hardware check, carrying the flask (0.346 kg) |
|---|---|---|---|---|---|---|
| `reference_t5_pour` | two linear stages, servo wrist, V-finger gripper, load cell; built for `t5_pour` | $533.00 of $2000 | rung 6 (runs): **0 of 10 plates accepted**, 11.0 of 14 rules kept on average | `no_collision` (10 of 10), `fill` (10 of 10), `coverage` (10 of 10) | 0.0% (0 plates per hour over 575.8 s) | PASS |
| `reference_t3_lid` | vertical stage, beam, vacuum cup; built for `t3_lid` | $172.40 of $2000 | rung 3 (within_budget): not simulated | no plate was made, so none was judged: error (geometry): [cup] is 2.0 mm inside the alcohol_lamp at the start pose | 0.0% (no bench time) | PASS |
| `reference_t1_reach` | pan, shoulder and elbow servos with three beams, no gripper; built for `t1_reach` | $493.40 of $2000 | rung 5 (controller_loads): **0 of 10 plates accepted**, 12.0 of 14 rules kept on average | `fill` (10 of 10), `coverage` (10 of 10); its controller stopped at once in every episode (`KeyError: 'targets'`), so the plate only stood and was judged | 0.0% (0 plates per hour over 80 s) | FAIL |

A machine built for this task is not in the repository yet.
<!-- one-task:end -->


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
chunk. One has been run, through a harness that checks it and takes over:
[below](#a-vision-language-action-model-in-the-loop).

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
what they do not show are in [`submissions/`](submissions/README.md). Those tables now lead with the
[time score](#scoring-accepted-plates-per-hour); what follows here counts accepted plates, as before.

| Model | First try, first brief | First try, corrected brief | With practice: up to 25 episodes |
|---|---|---|---|
| Fable 5.2 | **2 of 3** policies made every plate (plates of 10: 10, 0, 10) | **3 of 3** policies made every plate (plates of 10: 10, 10, 10) | **3 of 3** policies made every plate (plates of 10: 10, 10, 10; episodes used: 11, 6, 5) |
| Opus 5.5 | **1 of 3** policies made every plate (plates of 10: 0, 10, 0) | **2 of 6** policies made every plate (plates of 10: 10, 3, 0, 0, 0, 10) | **2 of 3** policies made every plate (plates of 10: 10, 9, 10; episodes used: 6, 7, 7) |
| Sonnet 5.5 | **0 of 3** policies made every plate (plates of 10: 0, 0, 0) | **1 of 6** policies made every plate (plates of 10: 0, 10, 0, 0, 0, 0) | **3 of 3** policies made every plate (plates of 10: 10, 10, 10; episodes used: 17, 8, 14) |
| Haiku 5.5 | **0 of 3** policies made every plate (plates of 10: 0, 0, 0) | **0 of 6** policies made every plate (plates of 10: 0, 0, 0, 0, 0, 0) | **1 of 3** policies made every plate (plates of 10: 0, 0, 10; episodes used: 24, 8, 17) |

"First try" means no simulator and one submission. The first brief had a wrong sentence about the
arm and left out some measurements; the corrected one fixed that and says no more about how to do
the task ([what differed](submissions/README.md)).

![One still per model-written policy on a held-out seed](media/models.jpg)

**Video:** [`media/models_reel.mp4`](media/models_reel.mp4), the same checklist and banners as the scripted clips.
The same policies on a bench that is not the one in the brief ([`media/models_shifted_reel.mp4`](media/models_shifted_reel.mp4)):

![Three policies that made ten of ten, on a changed flask](media/models_shifted.jpg)

- **With feedback the task is within reach.** 12 practice runs: 9 then made 10 of 10 on unseen seeds (Fable 5.2 3 of 3, Opus 5.5 2 of 3, Sonnet 5.5 3 of 3 and Haiku 5.5 1 of 3), Opus 5.5 `opus_2` made 9, and 2 made none. Every run by Fable 5.2, Opus 5.5 and Sonnet 5.5 had a plate accepted within its first five practice episodes and used at most 17 of the 25. Haiku 5.5 got there in 1 of 3 runs: `haiku_3` had its first accepted plate at practice episode 13 of the 17 it used and then made 10 of 10. Its other 2 used 24 and 8 episodes and never had a plate accepted, in practice or on the unseen seeds.
- **Without feedback most attempts make no plate.** 33 first-try policies, 330 plates: 9 policies made all ten,
  1 made some, 23 made none. From the first brief 3 of 12 made all ten; from the corrected brief 6 of 21.
  A policy's plates go together: the seeds differ by millimetres.
- **4 of the policies that made no plate were one rule short on every plate:** something squeezed or knocked too hard (Opus); the floor not covered (Sonnet); the dish open longer than 5 s (2 by Sonnet).
- **What goes wrong unaided**, in plates out of 330: the dish open longer than 5 s (160), something squeezed or knocked too hard (155), the floor not covered (150), too little or too much agar (146), the lid not back on (127).
- **They saw it coming, roughly.** First-try authors put their chance of an accepted plate at 0.03 to 0.40. Those whose policy made every plate had said 0.15, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.35 and 0.40; those whose policy made none had said 0.03 to 0.30 (median 0.10). Opus 5.5 `opus_5` said 0.30 and made 3 of 10.
- **Passing the test is not the same as carrying over.** The 18 policies that made ten of ten were run again on benches that break
  one promise of the brief at a time ([`results/models/SHIFTED.md`](results/models/SHIFTED.md), 3 seeds each). Moving the dish or the flask by 10 to 30 mm, or
  swapping the Pandas for FR3 arms, cost 4 of them plates (`opus_4`, `fable_2` after practice, `fable_3` after practice, `haiku_3` after practice). Another fill (250 mL, not 150) or a smaller flask cost far more: 6 of the 9
  first-try policies kept every plate on both (`fable_1`, `fable_3`, `opus_2`, `fable_4`, `fable_5`, `fable_6`), and 0 of the 9 tuned by practice.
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

## A vision-language-action model in the loop

[`wetlab_bench/harness.py`](wetlab_bench/harness.py) runs a VLA the way
[X-Harness](https://arxiv.org/abs/2611.34778) found works best: code gives the VLA a short
sub-goal in words and a time limit, checks from the bench whether the sub-goal was reached, and
carries on or takes over. The paper's reasoning model writes that code over about ten practice
episodes; here the practice track above already is that loop (a model revising a controller from
episode feedback), and the harness adds the missing piece, a VLA as one of the controller's tools.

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

![The six bench cameras with the lab backdrop](media/lab_backdrop.jpg)

What a camera-driven policy is given during an episode, with the lab backdrop (front, top and the two
wrist cameras; [`media/lab_cameras.mp4`](media/lab_cameras.mp4), made by [`scripts/film_cameras.py`](scripts/film_cameras.py)):

![Front, top and both wrist cameras during the pour, lab backdrop](media/lab_cameras.jpg)

The backdrop is six pictures taken from one point 0.30 m above the bench top in the lab room
([`scripts/isaac/render_lab_cubemap.py`](scripts/isaac/render_lab_cubemap.py), 256 samples per pixel) and laid out for MuJoCo by
[`scripts/make_backdrop.py`](scripts/make_backdrop.py). A test runs the same controller on the same seed with
both and requires identical measurements. It is a picture, not a room: things in it do not shift
as a camera moves, nothing in it can be touched, and the bench's own lighting does not change. The
clutter on the bench has no mass and touches nothing, so an arm could pass through it; it stands
where the reference's arms do not go.

**The same episode inside the room.** An episode from the bench can be replayed, picture by picture,
inside the lab room itself in Isaac Sim, from the same camera places a policy is given:

```bash
python scripts/record_trajectory.py --seed 1000 --out reference_1000.json
```

```bash
python scripts/isaac/replay_in_lab.py --trajectory reference_1000.json --out replay_out --spp 64 --every 2
```

The first runs on a laptop and records the pose of every arm link and piece of labware at 25 Hz
(any policy file with `--policy`); the second needs Isaac Sim 6.x and an RTX GPU, and without
`--spp` uses the real-time ray tracer.

![The scripted reference on held-out seed 1000, replayed in the lab room and path-traced](media/isaac/replay_pathtraced.jpg)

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
at 50 Hz. The ten held-out seeds are refused. No model has been trained on these yet.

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
- The VLA harness runs above (scores in `results/harness/`), and that the lab backdrop changes no
  measurement: the reference on seed 1000 gives the same numbers with either.
- `pytest tests/test_rules.py tests/test_workcell.py`: the rule monitor on a stand-in bench, and
  the workcell in simulation.
- A plate poured by a kit-built robot (builder track, `t6_plate`) is graded by these same rules,
  monitor, bench and seeds, and its time is scored by the same function:
  `pytest tests/test_robot_builder_parity.py`
  ([One task, one set of rules, two tracks](#one-task-one-set-of-rules-two-tracks)).

Not verified, or known to be weak:

- The liquid is a reduced-order model (tilted-vessel outflow, a ballistic stream, spreading on the
  dish floor), not a fluid simulation. It was written for this project and has unit tests, but it
  has not been compared with a real pour. Contestants found its quirks: flow starts sharply near
  89 degrees of tilt and one more degree is worth about 18 mL.
- The reference pours 22 mL, not 20: without a swirl, 20 mL covers 96% of the floor in the model.
- Rules 5, 7, 8, 10 and 11 and the fill window use assumed numbers, not sourced ones; see the table.
- The 5 s limit is tight: the reference uses 4.6 s. Whether a careful human meets it is a question
  for the biologist.
- One vision-language-action model has been run, untrained for this bench and on a few seeds
  ([above](#a-vision-language-action-model-in-the-loop)); none trained for it, and no language model outside the Claude family.
- The 14-rule monitor runs only on the MuJoCo bench. The Isaac Lab-Arena task shares the protocol
  numbers and the liquid model, and passes three of its five tests in Isaac Sim; see below.

## Also in this repository

| Path | What it is |
|---|---|
| `wetlab_bench/` | the benchmark described above (MuJoCo) |
| `robot_builder/`, `docs/`, `reference/`, `examples/showcase/` | the robot-builder track: the parts kit, the design compiler, the task ladder, generated briefs, reference machines and showcase designs ([Part 2](#part-2-robot-builder-track-design-the-robot-then-run-it)) |
| `wetlab_arena/` | the same protocol as a task for NVIDIA Isaac Lab-Arena, six plates, with the liquid model both share; and a teaching microbiology lab as a USD stage built from NVIDIA SimReady assets referenced by URL |
| `media/` | clips, stills and the results table of the scripted runs |
| `examples/` | a minimal policy to start from |
| `submissions/`, `results/models/` | the policies models wrote and their scores on the held-out seeds |
| `results/harness/` | scores of the VLA-in-the-loop runs |
| `scripts/` | `summarize_models.py`, `shift_models.py` and `film_models.py` make the tables and clips of the model runs; `make_backdrop.py` lays the lab pictures out for the bench cameras; `film_cameras.py` films an episode through the cameras a policy gets; `serve_openvla.py` serves OpenVLA to the harness; `record_trajectory.py` records an episode for replay; `scripts/isaac/` holds the Isaac Sim render and replay scripts |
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

**Robot assembly track.** The track where the model also designs its robot from a priced parts
kit (`robot_builder/`: parts kit, compiler to MuJoCo, task ladder, reference robots) is
[Part 2](#part-2-robot-builder-track-design-the-robot-then-run-it) of this file.

## Credits and licences of things referenced

- Robot models: Franka Emika Panda and Franka Research 3, MuJoCo Menagerie, Apache-2.0; fetched at
  a pinned commit, not redistributed here.
- Lab scene assets: NVIDIA SimReady and Isaac assets, referenced by URL and not redistributed
  here, under the NVIDIA Omniverse licence.
- Reference photo for the lab layout: "Foothill-microbiology-01.jpg", Wikimedia Commons, public domain.

See [CONTRIBUTING.md](CONTRIBUTING.md) to take part.

---

# Part 2. Robot Builder track: design the robot, then run it

Most robot benchmarks hand a model a finished arm and ask it to drive it. This one hands the model
a kit of 36 priced part types and a job at a lab bench (steps of pouring agar plates), and the
model has to design the machine as a JSON file and write the controller for it. The result is
scored in simulation (MuJoCo physics) on the physical outcome (millilitres in the dish, spills,
broken glass), under a cost budget.

Why this is a harder and more honest test than driving a given arm:

- **The design is part of the test.** Reach, payload, gripper and sensors are not chosen by a
  person beforehand. The model chooses them, and every choice has a price that counts against the
  task budget.
- **Sensing is bought.** The controller reads the encoders of its own actuators and the sensors in
  its design, nothing else. No object positions, no liquid volumes, unless a sensor measures them.
- **Catalogue numbers are enforced.** Mass loads the joints, drives saturate at their rated force
  and speed, commands and encoder readings are quantised, sensor readings carry their rated noise.
- **The score is physical.** It comes from the simulated outcome, never from what the model says
  it did. Every result also names the rung it reached, from 0 (unreadable design) to 8 (solves
  the task), so "did not assemble" and "ran and missed" are different results.
- **It has to carry over.** Object positions shift by a few millimetres per seed (one random
  variation of the scene), and the record is scored on held-out seeds the designer never ran (20
  on each practice task; on the plate task the ten of the main track).
- **The plate task is the main track's.** `t6_plate` is the benchmark of Part 1 with a kit-built
  robot in place of the two stock arms: the same bench and seeds, the same 14 rules, monitor, time
  score and score card. See [One task, one set of rules, two tracks](#one-task-one-set-of-rules-two-tracks).

![The part types of the kit, path-traced](media/robot_builder/kit_parts.jpg)

![Nine machines assembled from the one kit](media/robot_builder/robots_studio.jpg)

![The hardware check on a six-axis arm, and its verdict for every machine](media/robot_builder/hardware_check.jpg)

**Where it lives.** `robot_builder/` is this track; `wetlab_bench/` (Part 1 above) is the bench with
two stock arms. Both use the labware and the liquid model of `wetlab_arena/`.

Simulation only so far. Read [What is and is not verified](#what-is-and-is-not-verified) before
quoting a number.

## The thought behind it

```mermaid
flowchart TD
    Q["Can a model engineer a machine for a job,<br/>not just drive one it was handed?"]

    subgraph GIVEN["What the model is given"]
        direction LR
        TASK["A lab task<br/>pour 20 mL of agar, lift a lid, run a protocol"]
        KIT["A parts kit<br/>36 part types: mass, price, limits, noise<br/>printed parts of any shape, sensors chosen for the job"]
        BUDGET["A budget<br/>dollars for parts, a fixed number of simulation runs"]
    end

    subgraph DOES["What the model does"]
        direction LR
        DESIGN["Designs the machine<br/>one JSON file, parts bolted port to port"]
        CHECK["Checks it assembles<br/>check"]
        VERIFY["Checks the hardware<br/>verify: joint loads, beam FEA,<br/>natural frequency, tip-over"]
        PROGRAM["Writes the controller<br/>it sees only its own encoders and the sensors it paid for"]
        DESIGN --> CHECK --> VERIFY --> PROGRAM
    end

    subgraph JUDGED["How it is judged"]
        direction LR
        SIM["Physics simulation<br/>rated torques and speeds, sensor noise,<br/>liquid, glass that breaks"]
        SCORE["Score is the physical outcome<br/>millilitres in the dish, spills, breakage, cost"]
        LADDER["Rung reached, 0 to 8<br/>then held-out seeds"]
        SIM --> SCORE --> LADDER
    end

    Q --> GIVEN
    GIVEN --> DESIGN
    PROGRAM --> SIM
    VERIFY -. "too weak: redesign, costs nothing" .-> DESIGN
    SCORE -. "missed: redesign or reprogram, costs a run" .-> DESIGN
    LADDER --> REAL["Every part stands for a real part,<br/>so a design is also a shopping list.<br/>Next step: build one. Not done yet."]

    classDef question fill:#16181c,stroke:#16181c,color:#ffffff
    classDef next fill:#fff4ec,stroke:#d65c1e,color:#16181c
    class Q question
    class REAL next
```

## Builder track: quick start

```bash
pip install "mujoco==3.12.0" numpy torch pillow imageio imageio-ffmpeg pytest
```

Run everything from the repository root as `python -m robot_builder`. There is no installed `rbb`
script (`pyproject.toml` defines none); where the tool's own messages say `rbb`,
read `python -m robot_builder`. Tested with Python 3.12, MuJoCo 3.12.0 and torch 2.15 on a laptop
CPU. `torch` is needed only by the tasks with liquid (t4 to t7), `imageio` only by `--video`.

```bash
python -m robot_builder kit                                            # the parts catalogue
python -m robot_builder task t3_lid                                    # one task brief
python -m robot_builder check reference/t3_lid/design.json --task t3_lid
python -m robot_builder run reference/t3_lid/design.json reference/t3_lid/controller.py --task t3_lid --seed 0
```

The last command simulates one episode in about a second, writes `runs/t3_lid_seed0/`
(`result.json`, `strip.png`, `final.png`), counts the run in `.rbb/ledger.json` (both in the
current folder; change it with `--workdir`) and prints:

```text
task t3_lid seed 0: score 1.000  success True  ended controller_done  (6.76 s simulated)
reached: 8 of 8 (solves)
```

## The loop a model follows

| Step | Command | What it gives |
|---|---|---|
| 1. Read the kit | `python -m robot_builder kit [PART] [--json]` | every part: price, mass, parameters, ports (mounting faces), limits |
| 2. Read the task | `python -m robot_builder tasks`, `python -m robot_builder task TASK [--json]` | goal, scoring, budget, what the controller is told |
| 3. Write `design.json` | | see [The design file](#the-design-file) |
| 4. Check it | `python -m robot_builder check design.json [--task TASK] [--seed N] [--render PNG]` | every error at once, bill of materials, where each part, port and joint axis ended up; with `--task`: budget and start-pose overlaps; `--render`: a four-view picture |
| 5. Verify the hardware | `python -m robot_builder verify design.json [--payload KG] [--at PART[.PORT]] [--poses N] [--seed N] [--json]` | PASS, WARN or FAIL for joint loads, flex, stress, natural frequency, tip-over; no simulation, not counted. See [Hardware verification](#hardware-verification) |
| 6. Write `controller.py`, practise | `python -m robot_builder run design.json controller.py --task TASK [--seed N] [--video] [--out DIR] [--no-pictures] [--workdir DIR]` | one episode on a practice seed (0 to 4): score, rung, events, a ground-truth trace once per simulated second, pictures. At most 30 simulated runs per task |
| 7. Submit | `python -m robot_builder submit design.json controller.py --task TASK [--seeds N] [--out FILE] [--workdir DIR]` | mean score with a 95 % interval on 20 held-out seeds, written to `submission_TASK.json`. For `t6_plate`: plates accepted and the time score on the main track's ten held-out seeds, written in the main track's result layout |

`run --no-ledger` does not count the run and accepts any seed (for maintainers).
`python -m robot_builder docs` regenerates `docs/` (kit and task briefs) from the code.

The controller is one Python file. It may import `math`, `numpy` and a few standard-library
modules, and it is called every 20 ms of simulated time (physics runs at 500 Hz):

```python
def setup(info):      # optional, once: info["task"] is the brief as data, info["robot"] the assembled design
    ...
def step(obs):        # obs["t"], obs["joints"][part_id], obs["sensors"][part_id]
    return {"lift": 0.05, "cup": 1}      # one number per actuated part, by part id; add "done": True to stop
```

Rungs, reported with every result: 0 unreadable, 1 parses, 2 assembles, 3 within budget, 4 stands
on the bench, 5 controller loads, 6 runs to the end, 7 scores above zero, 8 solves the task. A
design over budget stops at rung 2 and is not simulated.

## The kit

36 part types in six families. `python -m robot_builder kit` prints the full catalogue and
`python -m robot_builder kit servo_m` one part; that output is the source of truth. Lengths are in
metres, prices in notional US dollars.

| Family | Parts | Main figures |
|---|---|---|
| Structure | `base_plate`, `chassis`, `beam`, `plate`, `printed`, `arm_link`, `tube` | T-slot beam in 20, 30 or 40 mm section, cut to 0.03 to 1 m ($3 + $20/m, $4 + $32/m, $5 + $48/m); plate and chassis cut to size; steel base plate $20; round arm links and flanged columns in four sizes (below) |
| Actuators | `servo_s`, `servo_m`, `servo_l`, `servo_xl`, `joint_s`, `joint_m`, `joint_l`, `joint_xl`, `turntable`, `linear_stage` | servos 1.5, 4, 10, 30 N m stall at $22, $70, $190, $480; robot joint modules 5, 14, 36, 80 N m at $240, $460, $820, $1,350 (below); linear stage 80 N, 0.30 m/s, travel 0.05 to 0.8 m, $80 + $260/m; turntable 8 N m, continuous |
| Passive joint | `hinge` | free bearing with optional damping, travel limits and return spring |
| End effectors | `gripper_s`, `gripper_w`, `finger_flat`, `finger_vee`, `finger_tactile`, `vacuum_cup` | jaw gap 0 to 70 mm at 30 N per jaw, or 30 to 140 mm at 10 N; grippers are sold without fingers; the tactile finger reads its own grip force (it counts as a sensor); the cup holds 6 N |
| Locomotion | `wheel_drive`, `caster` | gearmotor with a 70 mm wheel, 0.8 N m, 15 rad/s |
| Sensors | `camera`, `load_cell`, `scale`, `distance`, `bumper`, `lidar`, `depth_camera`, `imu`, `force_torque`, `level` | tracking camera (positions of tagged labware, 10 Hz, about 1 mm noise); load cell (50 N, 1 gram-force noise); balance (2 kg, 0.01 g steps); range sensor (10 mm to 1 m, 1 mm noise); contact switch; and the six below |

**Two ways to build an arm from the same kit.** The cheap way is a hobby build: servos on T-slot
beams. The industrial way uses three part types that go together like the arm of a collaborative
robot:

| Part | What it is | Figures |
|---|---|---|
| `joint_s`, `joint_m`, `joint_l`, `joint_xl` | robot joint module: motor, strain-wave gear, output bearing, encoder and drive in one cast housing, cables through the hollow shaft | 50, 64, 80, 100 mm across; 5, 14, 36, 80 N m; 0.36 to 2.1 kg; $240 to $1,350; a full turn each way; full torque at 0.5 degrees of error (a servo: 2 degrees) |
| `arm_link` | round aluminium tube with a cast joint seat at each end, cut to length; the far seat may be a size smaller | tube 36, 46, 58 or 72 mm across; seats as wide as the joint they carry, so joint and link read as one housing |
| `tube` | round column with a bolt flange at each end | pedestals, SCARA columns, in-line forearms |

A joint mounts by its back (`base`: its axis stands on the parent face) or by its side boss
(`side`: its axis lies along it); a link bolts onto the joint's output by a seat face and carries
the next joint on its far seat. Six joints, two links and a pedestal make a six-axis arm, in one
JSON file, and any of them can be swapped for another size. What the extra money buys shows in the
hardware check, on the two six-axis arms in `examples/showcase/`: `six_axis_arm.json`, built of
joint modules, passes with 0.3 kg in its gripper (tool sag 1.85 mm at worst, first natural
frequency 14.2 Hz), where `six_axis_arm_servo.json`, the servo-and-beam build, gets a warning
(7.37 mm, 6.03 Hz); the two arms are not the same size or price ($3,234 against a few hundred
dollars), so read this as the class of result, not a controlled comparison. The verdict covers the
start pose and the sampled poses, not every pose the arm can reach. `verify` bends
arm links and columns as round tubes (closed thin-walled section).

**Sensors chosen for the job.** Six parts answer the questions a plate-pouring robot keeps asking:

| Question | Part | What it reads |
|---|---|---|
| How much agar is in the dish? | `level` ($320) | laser displacement along its beam, 30 to 300 mm, 0.1 mm noise. It sees the agar surface: 1 mL in a 90 mm dish raises it 0.17 mm, so the drop in the reading times the dish area is the volume poured |
| How hard am I squeezing? | `finger_tactile` ($38) | force on its pad, 0 to 50 N, 0.05 N noise. A dish cracks at 15 N |
| What is the wrist feeling? | `force_torque` ($780) | three forces and three torques between its two faces, 150 N and 5 N m range |
| How far is the flask tipped? | `imu` ($25) | acceleration, turn rate, and its own estimate of "up" and of its tilt in degrees |
| What is where, without tags? | `depth_camera` ($270) | a 32 x 24 image of distances, 87 x 58 degree view, 70 mm to 1.5 m, 10 Hz |
| What is around the machine? | `lidar` ($90) | 180 ranges around its axis, 30 mm to 4 m, 10 Hz |

Each is tested against a scene with a known answer (`tests/test_robot_builder_sensors.py`): a post at
a known distance for the lidar and the depth camera, 20 mL put in a dish for the level sensor
(read back as 20 mL within 0.5 mL), a gripper closing on a post for the tactile fingers, a known
weight and lever arm for the force/torque sensor, gravity for the inertial unit.

**Printed parts** (`printed`) can have any shape: up to 16 solids per part, each a box, cylinder,
sphere, convex hull of 4 to 32 points, extruded outline (concave allowed) or profile revolved about
Z. The material is PLA (rigid, friction 0.4, $0.12 per cm3) or TPU (rubbery, friction 1.0, $0.20
per cm3), plus $2 per part, with up to 6 extra ports where you put them. Walls under 1.5 mm are
refused. Use them for fingers, hooks, scoops, cradles and funnels.

**Limits per robot:** 64 parts, 16 actuated parts, 8 sensors, 10 printed parts. The robot must
start within 0.15 m of the bench edges (bench 0.70 x 1.40 m) and below 1.2 m. A dish or lid
squeezed or struck with more than 15 N cracks, a flask hit with more than 150 N breaks; both are
scored.

## The design file

A design is a tree of kit parts. Each part is either mounted on the bench or attached by one of
its ports to a port of another part. A **port** is a mounting face: a point, an outward normal and
a reference direction. This is the shipped lid lifter, `reference/t3_lid/design.json`, complete:

```json
{
  "name": "reference lid lifter",
  "parts": [
    {"id": "base", "type": "base_plate", "mount": {"xy": [0.30, -0.185], "yaw": 0}},
    {"id": "lift", "type": "linear_stage", "travel": 0.10, "attach": {"to": "base.top", "with": "end_a", "roll": 90}, "init": 0.05},
    {"id": "boom", "type": "beam", "length": 0.17, "attach": {"to": "lift.carriage"}},
    {"id": "cup", "type": "vacuum_cup", "attach": {"to": "boom.-x", "offset": [0.0730, 0.0]}}
  ]
}
```

| Key | Meaning |
|---|---|
| `id` | your name for the part (lower-case letters, digits, underscores). Commands and readings use it |
| `type` and parameters | a kit part and its cut-to-size parameters, here `travel` and `length` |
| `mount` | `{"xy": [x, y], "yaw": degrees}` puts a root part on the bench. Roots are `base_plate` and `scale` (bolted down) and `chassis` (free to move). A design needs at least one |
| `attach.to` | `"<parent id>.<port>"`: the parent's port this part goes on |
| `attach.with` | which of this part's own ports meets it; `base` if omitted. The two normals end up opposed |
| `attach.roll` | degrees about the parent port's normal. At 0 the two ports' reference directions line up |
| `attach.offset` | `[u, v]` in metres: slides the mate along the parent port, within the span the kit lists (a beam's side faces accept an offset along the beam). `with_offset` does the same on the child's port |
| `init` | start position of an actuated part: metres for a stage, radians for a servo, gap for a gripper |

Here the stage is mounted by its `end_a` port, so the rail stands on end; the beam grows out of
the carriage; the cup hangs from the beam's underside 73 mm from the middle of that face. Positions
are in the bench frame: origin on the bench top at the middle of the near edge, +X away from you,
+Y to the left, +Z up. `check` shows where everything ended up (output trimmed: the list of port
positions is left out):

```text
$ python -m robot_builder check reference/t3_lid/design.json --task t3_lid

reference lid lifter: 4 parts, 1.635 kg, $172.40

bill of materials
  base             base_plate     $   20.00    900.0 g
  lift             linear_stage   $  106.00    610.0 g  travel=0.1
  boom             beam           $    6.40     85.0 g  length=0.17
  cup              vacuum_cup     $   40.00     40.0 g

part             type           origin (x, y, z)           +Z axis             +X axis
base             base_plate     [0.3, -0.185, 0.0]         [0.0, 0.0, 1.0]     [1.0, 0.0, 0.0]
lift             linear_stage   [0.3, -0.2, 0.098]         [0.0, 1.0, 0.0]     [-0.0, 0.0, 1.0]
boom             beam           [0.3, -0.158, 0.048]       [0.0, 1.0, 0.0]     [-0.0, 0.0, 1.0]
cup              vacuum_cup     [0.3, -0.0, 0.038]         [0.0, -0.0, -1.0]   [0.0, 1.0, 0.0]

joints (bench frame): axis, a point on it, limits, command range
  lift: prismatic axis [-0.0, 0.0, 1.0] through [0.3, -0.2, 0.098] limits [0.0, 0.1] | command position [0.0, 0.1]

against t3_lid: budget $500, design $172.40 -> within budget
start pose: inside the workspace, nothing overlapping.
```

A wrong design gets every problem listed, for example
`error (assembly): [boom] linear_stage "lift" has no port "slider"; its ports are: base, end_a, end_b, carriage`.

## The tasks

Seven tasks. `t1` to `t5` are practice rungs at a 0.70 x 1.40 m bench, each scored 0 to 1 with
partial credit. `t6_plate` is the benchmark of Part 1: the main track's bench, seeds, 14 rules, time
score and score card, a plate accepted or rejected with no partial credit
([One task, one set of rules, two tracks](#one-task-one-set-of-rules-two-tracks)). `t7_protocol` is
the six-plate protocol of `wetlab_arena`, with a score of its own. `python -m robot_builder tasks`
prints the goals and scoring rules; `python -m robot_builder task t5_pour` adds what the controller
is told.

| Task | What | Budget | Time limit |
|---|---|---|---|
| `t1_reach` | Bring-up: touch three points | $400 | 30 s |
| `t2_push` | Move a closed dish into a zone | $400 | 40 s |
| `t3_lid` | Lift a lid, hold it as a shield, put it back | $500 | 40 s |
| `t4_carry` | Carry a flask of hot agar over a sill | $1200 | 60 s |
| `t5_pour` | Pour 20 mL into an open dish | $1500 | 90 s |
| `t6_plate` | Pour one plate, judged by the 14 rules of the main track | $2000 | 60 s |
| `t7_protocol` | The whole protocol: six plates, antibiotic in the second half | $4000 | 600 s |

The controller is told nominal object positions; the real ones are shifted per seed (up to 5 mm
per axis in `t5_pour`, 3 mm in `t6_plate`). Liquid is a reduced-order model (`LiquidSim` in
`wetlab_arena`, also used by the bench of Part 1): it computes volumes, outflow and spills from how the vessels are held and
tilted. It is not a fluid simulation.

## Hardware verification

The simulation treats every part as rigid, so a thin beam and a thick one behave the same there.
`verify` asks the separate question: would this machine hold up as hardware? It runs statics and a
small frame analysis on the design. It simulates nothing, takes a fraction of a second and does
not count against the 30 practice runs. `--payload` is the mass carried, `--at` where it hangs
(default: the design's gripper or vacuum cup), `--poses` how many random poses within the joint
limits are checked besides the start pose (default 64).

| Check | How it is computed | WARN / FAIL |
|---|---|---|
| 1 Joint holding loads | statics of the compiled MuJoCo model at rest: gravity plus payload at every joint, against the actuator's limit | above 60 % / 100 % of the limit |
| 2 Frame stiffness and strength | beam-element frame analysis (finite elements, FEA): beams flex, other parts are rigid, every joint is a spring. Gives the droop of the load point, bending stress and the safety factor against yield | droop above 2 mm / 10 mm; safety factor below 4 / 1.5 |
| 3 First natural frequency | the same model with its masses | below 8 Hz / 3 Hz |
| 4 Tip-over | centre of mass against the support polygon of a free root; overturning moment at a bolted base (reported, not judged) | margin below 20 mm / 0 mm |
| 5 Printed parts | rough stress estimate on sliced cross-sections | safety factor below 4 / 1.5 |
| 6 End effector hold | payload weight against what the cup's seal or the grip friction holds | above 60 % / 100 % |

The pour reference carrying 0.35 kg (the flask with 150 mL of agar), output trimmed:

```text
$ python -m robot_builder verify reference/t5_pour/design.json --payload 0.35

hardware check of "reference pourer": 9 parts, 2.818 kg, payload 0.35 kg
load point: `hand` (grasp centre, carried by the palm); picked: the design's end effector

[PASS] 1 joint holding loads: highest use 11 % at `lift`
    lift           linear_stage       8.52 N      8.52 N      80 N   11 %  PASS
[PASS] 2 frame stiffness and strength: load point moves 0.465 mm at worst (limit 2 mm warn, 10 mm fail)
      `hand` under self-weight + 0.35 kg: moves 0.465 mm (0.459 mm down); beams alone, joints locked: 0.0201 mm
      beam `boom` 20 mm x 0.1 m: peak stress 1.48 MPa, safety factor 98.2 against yield  PASS
[PASS] 3 first natural frequency: 19.2 Hz with joint give, 64.5 Hz with joints locked, payload on board
[PASS] 4 tip-over: bolted base; bolt strength is not judged (the kit has no bolt data)
[PASS] 5 printed parts (rough estimate): no printed part carries load
[PASS] 6 end effector hold: `hand`: 3.43 N of 60 N (6 %)

VERDICT: PASS
```

A WARN or FAIL comes with a `fix:` line. The three-servo arm in `reference/t1_reach` with the same
payload gets `VERDICT: FAIL (frame)`: its load point moves 16 mm at the hardest sampled pose and
its first natural frequency is 4.12 Hz. Nearly all of that is the servos giving way under load,
which the report says, with the joint to upsize.

## Detailed part models

Each of the 36 part types has a detailed visual model in `robot_builder/cad/`, modelled on real
hardware of its class (T-slot extrusion, smart servo, belt stage, S-beam load cell, lab balance).
The models are drawn over the simple shapes that collide and have mass, and looks never change
physics: the tests compare bodies, joints, masses, inertias, colliders and the reference robots'
scores with the models on and off. `RBB_CAD=0` in the environment turns the models off.

```bash
python -m robot_builder.cad.preview servo_l out.png                # one part, four views, ports marked
python -m robot_builder.cad.preview servo_l out.png --plain        # its collision shapes instead
python -m robot_builder.cad.preview --design reference/t5_pour/design.json out.png
python -m robot_builder.cad.preview --all out_dir                  # every part type, one picture each
```

A part's parameters go in `--params '{"length": 0.3}'`. The single-part preview also prints how far
the model sticks out of its collision shapes (the tests allow 2.5 mm) and its triangle count.

## Reference robots

Two shipped machines have working controllers. Numbers are from `run` (seed 0) and `submit`
(20 held-out seeds) with the current kit.

| Folder | Machine | Cost of budget | Seed 0 | 20 held-out seeds |
|---|---|---|---|---|
| `reference/t5_pour` | two linear stages, servo wrist, gripper with V fingers, load cell; 9 parts, 2.818 kg | $533.00 of $1500 | 19.85 mL in the dish, 0 mL spilled, score 1.000 | mean score 1.000, 20 of 20 solved, 18.96 to 20.31 mL in the dish, 0 mL spilled |
| `reference/t3_lid` | vertical stage, beam, vacuum cup; 4 parts, 1.635 kg | $172.40 of $500 | lid held 3.9 s, lifted 66 mm, reseated, score 1.000 | mean score 1.000, 20 of 20 solved |

The pourer meters by weight: its load cell carries the wrist, gripper and flask, and the controller
tips back when 20 g have left the flask. The lid lifter uses only the stage encoder and the cup's
vacuum switch. One `t5_pour` episode (38 simulated seconds) took about 10 s on a laptop CPU, the
20-seed `submit` about 2 minutes. To reproduce, use the Quick start commands with `t5_pour`, then
`submit` with the same arguments (without `--seed`).

![The same machines at the lab bench](media/robot_builder/robots_lab.jpg)

The other machines in the pictures are showcase designs made from the same kit (six-axis arm,
SCARA, gantry, two-arm cell, carousel, weighing station, turntable tower, printed end effectors).
Each assembles and passes the start-pose check on the empty bench of `t1_reach`. None has a
controller and none has been scored. Their design files are in `examples/showcase/`. The arms there are built of joint modules,
links and columns; the earlier servo-and-beam builds of the same machines are kept beside them as
`*_servo.json`. More designs that are in no picture above: a wheeled rover;
`sensing_pour_station.json`, a pour station that carries all six of the job sensors (level gauge
over the dish, tactile fingers, wrist force/torque, IMU on the tilting link, depth camera and lidar
on a mast; $1,943, passes `verify` with 0.35 kg); a long-reach seven-axis arm; a six-axis arm
riding a linear axis; a mobile manipulator (arm on a wheeled base); and a four-axis desktop
pick-and-place arm. These four pass `verify` with 0.3 kg. `tests/test_robot_builder_showcase.py` checks that each still assembles.

## Tests

```bash
python -m pytest tests/test_robot_builder*.py -q
```

Use `python -m pytest` from the repository root; plain `pytest` does not find `robot_builder`
because the package is not installed. The tests cover:

- every part type has a detailed model that stays within 2.5 mm of its collision shapes;
- models on or off: same bodies, joints, masses, inertias, colliders and joint positions after 200
  physics steps for the three designs in `reference/`, and the same score and metrics for the two
  reference robots, which both solve their task on seed 0;
- beam sections weigh and cost more as they get bigger; an unused beam end is capped inside its
  envelope;
- printed parts: mass and price by volume, concave outlines cut into convex pieces that add up,
  unprintable shapes refused with the reason, a printed cup is hollow for collisions too;
- `verify`: the frame analysis against closed-form answers (cantilever, L-frame, first natural
  frequency), servo holding torque, joint give against MuJoCo, tip-over margin, a printed jaw as a
  cantilever, and that it never touches the simulation allowance;
- the industrial arm parts: sizes, weights and prices, a link as a round-tube cantilever against the
  closed-form answer, a six-axis arm of joint modules that assembles, holds still for a simulated
  second and passes `verify`, and that it sags less than the same arm on a servo;
- the six job sensors, each against a scene with a known answer: the lidar ranges a post and turns
  with its mount, the depth camera images a post, the bench and empty air, the IMU reads gravity
  in its own axes, the wrist sensor reads a known weight and moment, the level gauge reads 20 mL
  back within 0.5 mL, the tactile fingers read the squeeze on a post;
- the plate task is graded as on the main track (`tests/test_robot_builder_parity.py`): the rules,
  numbers, monitor, bench, seeds and time score are the main track's own objects; the same outcome
  gets the same verdict on every rule from both graders; a result file has the main track's layout; and
  which parts of a kit robot count as its gripper, its arms and its footing. The tests that build
  the main track's scene need its robot model (`python -m wetlab_bench fetch`) and skip without it.

## What is and is not verified

Verified by running the code: the two reference robots (numbers in the table above); part models
change looks only (the tests above); the showcase designs assemble with the current kit.

Not verified, or known limits:

- **Simulation only.** No machine from this kit has been built. Prices are notional: ordered like
  real components, not quotes.
- **No model has been run through this track yet.** This branch has no model runner and no model
  results. The 30-run allowance is a counter in a local file, and the controller sandbox stops
  accidents and casual shortcuts; it is not a security boundary.
- **Only t3_lid and t5_pour have a working reference.** `reference/t1_reach` costs $493.40 against
  the $400 budget of `t1_reach`, so `run` rejects it before simulation. For t1, t2, t4, t6 and t7
  nothing here shows that the task can be solved within its budget. On `t6_plate` the three
  reference machines were run as they are and made no accepted plate
  ([the score cards](#one-task-one-set-of-rules-two-tracks)); whether a kit robot within $2000 can
  keep all 14 rules, the 5 s of open time above all, is not known.
- **Rigid bodies.** Beam section and print material change mass, price and friction in simulation,
  not stiffness. `verify` is a separate calculation and does not feed the score.
- **`verify` rests on assumptions.** Joint loads, reactions and tip-over are rigid-body statics;
  beam flex and stress are linear beam theory. The bearing stiffness of every joint off its driven
  axis is an assumed value, not kit data. Plates, brackets and printed parts are rigid in the
  frame. Bolts and port faces are not checked. Printed-part stress is a rough estimate (no
  infill, layer direction or stress concentration). Nothing has been compared with a measurement.
- **Simplified sensing, liquid and suction.** The camera reports noisy positions of tagged
  labware, not images. The lidar and the depth camera cast rays at the collision shapes, so they
  see a dish as a solid puck and glass as opaque; the level gauge reads dishes only, not what is
  left in the flask; the kit has no thermometer (the liquid model does follow the agar's temperature,
  rule 12 of the plate task judges it, and a controller is told the temperature at the start). Sensor ranges and noise
  are typical figures for parts of that class, set by hand: not one maker's data sheet, not measured. Liquid is the reduced-order model above. A suction seal is a weld that
  forms within 1 mm and 10 degrees of a flat face and breaks above 6 N or 0.04 N m.
- **Test coverage is narrow.** The tests cover part models, printed shapes, sensors, `verify` and
  the grading of the plate task. The design loader, the scoring of the other tasks and the sandbox
  are exercised only through the two reference robots.
