# Policies written by models

Each folder holds one `policy.py` exactly as a model left it. Scores are in
[`results/models/RESULTS.md`](../results/models/RESULTS.md). To score one yourself:

```bash
python -m wetlab_bench eval --policy submissions/first_try/opus_1/policy.py --held-out
```

## How the runs were made

Every contestant was a fresh agent session of one Claude model (Fable 5.2, Opus 5.5, Sonnet 5.5,
Haiku 5.5) with file and shell tools, started on 5 December 2026. It was given a folder with three
things: the brief (`python -m wetlab_bench brief`), the example policy, and a wrapper command for the
benchmark. It was told to write `policy.py` so that the plate is accepted on any seed, and nothing
about how. It never saw the scripted reference, the rule monitor's code or another contestant.

| Track | What the contestant could run | Runs |
|---|---|---|
| `first_try` | `lint` only: loads the file, checks the shape of one action, runs no physics. The file is then scored once. | Runs 1 to 3 of each model from the first brief; runs 4 to 9 from the corrected brief (Fable: 4 to 6) |
| `practice` | `eval` on seeds of its choice, at most 25 episodes in all (the command counts and refuses more), with traces and pictures. | 3 per model: the unnumbered run from the earliest brief, `_2` and `_3` from the corrected brief |

A run that had not finished when the tables were last made is simply absent from them. The folders
for the corrected brief were made with `python -m wetlab_bench contest`, which is also how to run
another model through the same protocol.

The final file is scored on ten seeds the contestant never ran (1000 to 1009).

## What keeps this honest, and what does not

- **Isolation is by instruction and audit, not by a sandbox.** Contestants were told to stay inside
  their folder and not to look for the benchmark's source. Afterwards a script went through every
  tool call in each transcript and flagged any path outside the folder, any mention of the benchmark
  package, and any web or agent tool. What was found is listed per run in
  `results/models/runs.json`. No run read the benchmark. Two Opus runs printed the wrapper script,
  which shows where the benchmark is installed, and opened nothing there; one Haiku run wrote two of
  its own test scripts one folder above its own; several read, or tried to read and were refused,
  the output files of their own background commands, which the agent tool keeps outside the folder;
  one Fable run's own script, started from the wrong directory, tried to open a file one folder up
  that does not exist; and one Haiku practice run reported listing the machine's processes, which
  showed other contestants' command lines.
- **Policy files cannot reach the simulator.** A policy may import only `math`, `numpy` and a few
  standard helpers; `open`, `exec`, `eval` and other imports are refused when the file is loaded.
- **Small numbers.** Three to nine first-try runs per model and brief, and up to three practice
  runs per model. Treat differences between models as anecdotes. A policy's ten plates are not ten independent trials
  either: the seeds differ by millimetres, so a policy tends to make all ten or none.
- **One family of models.** Only Claude models were run, because those were the ones available to
  the session that built this. Nothing here says how other models would do.
- **The bench changed once after scoring began.** A practice contestant found that on some seeds the
  dish stood so close to the lamp that the lid started pressed against the glass. The lamp was made
  6 mm narrower (60 to 54 mm) so that cannot happen, and every policy was scored again. The table
  shows the scores on the corrected bench; `runs.json` keeps the score first obtained for each run.
  Contestants wrote their policies against the brief with the 60 mm lamp. It changed one result:
  the first-try policy `opus_2` made 6 of 10 plates on the original bench, failing on exactly the
  four seeds where the lid started against the glass, and makes 10 of 10 on the corrected one. The
  rule about breaking things was also reworded to say that pressing counts as well as squeezing;
  what it measures did not change.
- **The brief grew between the tracks.** The practice contestants started first and reported things
  the brief had left out (how much agar covers the floor, the size of the hand, the gap to the lamp).
  Those were added before the first-try runs, since a first-try contestant cannot find them out.
- **Two briefs for the first-try track.** Runs 1 to 3 of each model were written from a brief with
  one wrong sentence: it said the last joint could turn the hand only about 110 degrees towards the
  dish, when it can turn 226. It also gave the fingertips' reach past the tool point as 1 cm for
  both hands (it is 22 mm on `pour` and 11 mm on `lid`), and left out the 0.1 s by which the tool
  trails its command, the height and play of the seated lid, and the joint limits. All of that was
  measured, corrected and added, and the later runs (4 onwards) were made from the corrected brief, as were
  the practice runs `_2` and `_3`.
  The groups are reported separately. Neither brief says how to do the task. The contestant prompt was the
  same, except that the second one also forbade printing the wrapper script.
- **None of these policies was asked to be quick.** Time was not scored when they were written:
  both briefs said the score was the fraction of plates accepted. The tables now lead with a time
  score, accepted plates per hour against a commercial plate pourer's rating, computed from the
  simulated seconds stored with each episode ([how](../README.md#scoring-accepted-plates-per-hour)).
  For every run here that is a re-reading of a run already made. The brief that states the time
  score is a third version (`wave` 3 in `runs.json`); no run has been made from it yet.
- **Lint shows the start of an episode.** `lint` calls a policy's `reset` and its first `act`, so a
  contestant can print the start-of-episode `info` and the first observation for seed 0. Several
  did. That is the information a policy gets at run time anyway; no physics runs.
- **Self-estimates.** First-try contestants were asked for the probability that a plate would be
  accepted. It is reported next to the outcome.
