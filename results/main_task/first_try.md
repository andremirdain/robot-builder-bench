# Models on the main task: pour an agar plate with the two prebuilt arms

Track `first_try`, generated 2026-12-05T22:56:46Z by `python -m model_runner contest-results`.

Each session is one fresh contestant: the model reads the benchmark's brief, writes `policy.py`, and that file is scored once on ten plates it has not seen. A plate is accepted only if all 14 rules are kept. In the first-try track the contestant cannot run the simulator at all.

| Model | Reasoning | Policies | Plates accepted | Per policy | Policies with every plate accepted | Rules broken (plates) | Dollars | Minutes | Harness |
|---|---|---|---|---|---|---|---|---|---|
| Claude Fable 5.2 | max | 3 | **30 of 30** | 10, 10, 10 | 3 | none | n/a | 119 | Claude Code agent session held to the same three tools in the same kind of folder on the same separate machine |
| GPT-6.2 Astra | xhigh | 3 | **30 of 30** | 10, 10, 10 | 3 | none | $9.52 | 74.2 | API tool loop (bash, write_file, read_file), tools run on a separate machine |
| Gemini 4 Neon | xhigh | 3 | **30 of 30** | 10, 10, 10 | 3 | none | $18.12 | 148 | API tool loop (bash, write_file, read_file), tools run on a separate machine |
| Gemini 4 Neon | high | 3 | **29 of 30** | 10, 9, 10 | 2 | `spill` (1) | $12.76 | 88.1 | API tool loop (bash, write_file, read_file), tools run on a separate machine |
| Claude Fable 5.2 | xhigh | 3 | **20 of 30** | 10, 0, 10 | 2 | `open_time` (10), `intact` (10), `closed` (10) | n/a | 117.1 | Claude Code agent session held to the same three tools in the same kind of folder on the same separate machine |
| GPT-6.2 Astra | max | 3 | **20 of 30** | 10, 0, 10 | 2 | `intact` (10) | $16.12 | 116.4 | API tool loop (bash, write_file, read_file), tools run on a separate machine |
| Gemini 4 Carbon | xhigh | 3 | **19 of 30** | 9, 0, 10 | 1 | `intact` (10), `lid_never_down` (6), `open_time` (2), `closed` (2) | $16.12 | 124.1 | API tool loop (bash, write_file, read_file), tools run on a separate machine |
| claude-opus-5-5 | session default | 2 | **0 of 20** | 0, 0 | 0 | `coverage` (19), `fill` (15), `intact` (10), `open_time` (9), `spill` (9), `closed` (9), `lid_faces_down` (2), `lid_never_down` (1), `no_collision` (1) | n/a | 40.5 | Claude Code agent session held to the same three tools in the same kind of folder on the same separate machine |

## Every session

| Model | Run | Plates accepted | Rules broken (plates) | Ended | Turns | Tokens out | Dollars | Minutes | Audit flags |
|---|---|---|---|---|---|---|---|---|---|
| Claude Fable 5.2 | 21 | 10 of 10 | none | final_report | n/a | n/a | n/a | 41.78 | 0 |
| Claude Fable 5.2 | 22 | 10 of 10 | none | final_report | n/a | n/a | n/a | 37.98 | 0 |
| Claude Fable 5.2 | 23 | 10 of 10 | none | final_report | n/a | n/a | n/a | 39.21 | 0 |
| Claude Fable 5.2 | 11 | 10 of 10 | none | final_report | n/a | n/a | n/a | 39.94 | 0 |
| Claude Fable 5.2 | 12 | 0 of 10 | `open_time` (10), `intact` (10), `closed` (10) | final_report | n/a | n/a | n/a | 38.53 | 2 |
| Claude Fable 5.2 | 13 | 10 of 10 | none | final_report | n/a | n/a | n/a | 38.62 | 0 |
| claude-opus-5-5 | 42 | 0 of 10 | `intact` (10), `open_time` (9), `coverage` (9), `spill` (9), `closed` (9), `fill` (5), `lid_faces_down` (2), `lid_never_down` (1), `no_collision` (1) | final_report | n/a | n/a | n/a | 18.54 | 0 |
| claude-opus-5-5 | 43 | 0 of 10 | `fill` (10), `coverage` (10) | final_report | n/a | n/a | n/a | 21.95 | 0 |
| Gemini 4 Carbon | 1 | 9 of 10 | `lid_never_down` (1) | final_report | 31 | 214991 | $6.16 | 43.52 | 0 |
| Gemini 4 Carbon | 2 | 0 of 10 | `intact` (10), `lid_never_down` (5), `open_time` (2), `closed` (2) | final_report | 45 | 172064 | $5.79 | 50.84 | 0 |
| Gemini 4 Carbon | 3 | 10 of 10 | none | final_report | 21 | 153182 | $4.18 | 29.78 | 0 |
| Gemini 4 Neon | 1 | 10 of 10 | none | final_report | 33 | 215863 | $4.91 | 31.96 | 0 |
| Gemini 4 Neon | 2 | 9 of 10 | `spill` (1) | final_report | 19 | 149461 | $3.15 | 22.13 | 0 |
| Gemini 4 Neon | 3 | 10 of 10 | none | final_report | 34 | 190363 | $4.71 | 34.05 | 0 |
| Gemini 4 Neon | 4 | 10 of 10 | none | final_report | 31 | 283087 | $6.13 | 48.98 | 0 |
| Gemini 4 Neon | 5 | 10 of 10 | none | final_report | 42 | 261811 | $6.28 | 49.18 | 1 |
| Gemini 4 Neon | 6 | 10 of 10 | none | final_report | 46 | 256468 | $5.71 | 49.8 | 0 |
| GPT-6.2 Astra | 1 | 10 of 10 | none | final_report | 26 | 48204 | $3.41 | 24.33 | 0 |
| GPT-6.2 Astra | 2 | 10 of 10 | none | final_report | 22 | 52708 | $3.46 | 26.78 | 1 |
| GPT-6.2 Astra | 3 | 10 of 10 | none | final_report | 24 | 44597 | $2.65 | 23.14 | 1 |
| GPT-6.2 Astra | 4 | 10 of 10 | none | final_report | 33 | 84708 | $5.48 | 39.29 | 1 |
| GPT-6.2 Astra | 5 | 0 of 10 | `intact` (10) | final_report | 30 | 99922 | $6.25 | 44.49 | 3 |
| GPT-6.2 Astra | 6 | 10 of 10 | none | final_report | 18 | 74057 | $4.39 | 32.64 | 1 |

The harnesses differ and that matters: a model driven by the API tool loop has three plain tools and no picture viewer; a Claude Code session has that product's own loop and system prompt, and either its own tools or, in the rows that say so, only the same three tools on the same machine. Reasoning settings carry each lab's own names and are not a common unit. Sample sizes are small (see the Policies column). Dollars are what the gateway reported for the API sessions; agent sessions are not billed per token here.
