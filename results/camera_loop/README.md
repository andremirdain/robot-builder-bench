# Camera in, motion out: every judged run

Generated 2026-12-05T23:19:26Z by `python -m model_runner.camera_results`.

The model gets no program and no object positions. It looks at camera pictures, commands a short motion and looks again, on a bench whose layout is shifted a little for each plate. One attempt per plate, at most 60 real minutes. A plate is accepted only if all 14 rules are kept.

| Model | Cameras | Reasoning | Plates accepted | Rules kept per plate | Time score | Plates per hour | Bench seconds | Dollars | Never judged |
|---|---|---|---|---|---|---|---|---|---|
| Claude Fable 5.2 | colour | session default | **1 of 5** | 12, 11, 13, 14, 12 of 14 | 3.2% | 29.1 | 123.8 | n/a | 0 |
| Claude Fable 5.2 | colour and depth | session default | **0 of 5** | 11, 13, 12, 12, 12 of 14 | 0.0% | 0.0 | 142.1 | n/a | 0 |
| GPT-6.2 Astra | colour | high | **0 of 1** | 12 of 14 | 0.0% | 0.0 | 20.7 | $0.43 | 10 |
| GPT-6.2 Astra | colour and depth | high | no judged plate | | | | | | 8 |
| Claude Opus 5.5 | colour | session default | no judged plate | | | | | | 5 |
| Claude Opus 5.5 | colour and depth | session default | no judged plate | | | | | | 5 |

## Every judged run

| Run | Model | Cameras | Plate | Verdict | Rules kept | Broken | Simulated s | Motions | Real min | Ended by |
|---|---|---|---|---|---|---|---|---|---|---|
| `astra_1000` | GPT-6.2 Astra | colour | 1000 | rejected | 12 of 14 | fill, spill | 20.74 | 12 | 23.6 | model |
| `fable_1000` | Claude Fable 5.2 | colour | 1000 | rejected | 12 of 14 | fill, spill | 24.00 | 22 | 42.3 | model |
| `fable_1001` | Claude Fable 5.2 | colour | 1001 | rejected | 11 of 14 | fill, coverage, spill | 26.80 | 28 | 54.3 | model |
| `fable_1002` | Claude Fable 5.2 | colour | 1002 | rejected | 13 of 14 | fill | 25.76 | 21 | 52.7 | model |
| `fable_1003` | Claude Fable 5.2 | colour | 1003 | accepted | 14 of 14 | none | 23.98 | 20 | 48.8 | model |
| `fable_1004` | Claude Fable 5.2 | colour | 1004 | rejected | 12 of 14 | fill, spill | 23.28 | 20 | 46.9 | model |
| `fable_rgbd_1000` | Claude Fable 5.2 | colour and depth | 1000 | rejected | 11 of 14 | no_collision, fill, spill | 27.64 | 19 | 46.8 | model |
| `fable_rgbd_1001` | Claude Fable 5.2 | colour and depth | 1001 | rejected | 13 of 14 | fill | 33.16 | 19 | 51.4 | model |
| `fable_rgbd_1002` | Claude Fable 5.2 | colour and depth | 1002 | rejected | 12 of 14 | fill, spill | 26.48 | 15 | 50.1 | model |
| `fable_rgbd_1003` | Claude Fable 5.2 | colour and depth | 1003 | rejected | 12 of 14 | pour_near_flame, fill | 24.90 | 19 | 45.0 | model |
| `fable_rgbd_1004` | Claude Fable 5.2 | colour and depth | 1004 | rejected | 12 of 14 | fill, coverage | 29.92 | 17 | 51.2 | model |

## Never judged (void, not results)

| Run | Model | Cameras | Plate | Motions made | Why |
|---|---|---|---|---|---|
| `astra2_1002` | GPT-6.2 Astra | colour | 1002 | 8 | second launch after the billing error; stopped by the operator before the episode ended; never judged |
| `astra2_1004` | GPT-6.2 Astra | colour | 1004 | 8 | second launch after the billing error; stopped by the operator before the episode ended; never judged |
| `astra2_rgbd_1000` | GPT-6.2 Astra | colour and depth | 1000 | 6 | second launch after the billing error; stopped by the operator before the episode ended; never judged |
| `astra2_rgbd_1002` | GPT-6.2 Astra | colour and depth | 1002 | 6 | second launch after the billing error; stopped by the operator before the episode ended; never judged |
| `astra2_rgbd_1003` | GPT-6.2 Astra | colour and depth | 1003 | 6 | second launch after the billing error; stopped by the operator before the episode ended; never judged |
| `astra3_1001` | GPT-6.2 Astra | colour | 1001 | 9 | third launch; stopped about two real minutes in, at the owner's request; never judged |
| `astra3_1002` | GPT-6.2 Astra | colour | 1002 | 7 | third launch; stopped about two real minutes in, at the owner's request; never judged |
| `astra3_1003` | GPT-6.2 Astra | colour | 1003 | 8 | third launch; stopped about two real minutes in, at the owner's request; never judged |
| `astra3_1004` | GPT-6.2 Astra | colour | 1004 | 7 | third launch; stopped about two real minutes in, at the owner's request; never judged |
| `astra_1001` | GPT-6.2 Astra | colour | 1001 | 13 | stopped by the operator before the episode ended, for lack of time and API credit; never judged |
| `astra_1002` | GPT-6.2 Astra | colour | 1002 | 0 | ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result |
| `astra_1003` | GPT-6.2 Astra | colour | 1003 | 13 | stopped by the operator before the episode ended, for lack of time and API credit; never judged |
| `astra_1004` | GPT-6.2 Astra | colour | 1004 | 0 | ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result |
| `astra_rgbd_1000` | GPT-6.2 Astra | colour and depth | 1000 | 0 | ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result |
| `astra_rgbd_1001` | GPT-6.2 Astra | colour and depth | 1001 | 8 | stopped by the operator before the episode ended, for lack of time and API credit; never judged |
| `astra_rgbd_1002` | GPT-6.2 Astra | colour and depth | 1002 | 0 | ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result |
| `astra_rgbd_1003` | GPT-6.2 Astra | colour and depth | 1003 | 0 | ended by a billing error from the API gateway (HTTP 402) at its first turns; a harness failure, not a model result |
| `astra_rgbd_1004` | GPT-6.2 Astra | colour and depth | 1004 | 8 | stopped by the operator before the episode ended, for lack of time and API credit; never judged |
| `opus_1000` | Claude Opus 5.5 | colour | 1000 | 8 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_1001` | Claude Opus 5.5 | colour | 1001 | 9 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_1002` | Claude Opus 5.5 | colour | 1002 | 8 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_1003` | Claude Opus 5.5 | colour | 1003 | 7 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_1004` | Claude Opus 5.5 | colour | 1004 | 6 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_rgbd_1000` | Claude Opus 5.5 | colour and depth | 1000 | 5 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_rgbd_1001` | Claude Opus 5.5 | colour and depth | 1001 | 3 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_rgbd_1002` | Claude Opus 5.5 | colour and depth | 1002 | 7 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_rgbd_1003` | Claude Opus 5.5 | colour and depth | 1003 | 7 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |
| `opus_rgbd_1004` | Claude Opus 5.5 | colour and depth | 1004 | 5 | stopped by the operator at about 25 real minutes, before the episode ended; never judged |

## Read before quoting

- One attempt per plate and at most five plates per row: these are small samples.
- The time score is accepted plates per hour of bench time as a share of par (900 per hour), over all judged episodes of a row, rejected ones included. Each episode's simulated seconds include the 8 s a poured plate stands before it is judged. No brief here mentioned time.
- The Claude models ran as agent sessions that call the bench command and open each picture themselves; GPT-6.2 Astra ran in an API tool loop that sends each picture as an image. The agent product's own loop and system prompt are part of the first, so the rows are not a like-for-like comparison. Reasoning settings are each lab's own names.
- Agent sessions are not billed per token here, so they have no dollar figure.
- The brief of this batch said 40 real minutes; the limit enforced was 60. The first look of this batch came from cameras that followed the dish; the cameras were fixed after that. (Claude Fable 5.2, colour cameras.)
