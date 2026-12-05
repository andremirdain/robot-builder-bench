# Robot design track, kit 0.4: one attempt per task

Each model writes a design and its controller from the parts kit, may practise on a few seeds, and submits once; the design is scored on 20 seeds it has not seen. All runs here used kit 0.4; do not mix them with results made on a later kit.

| Model | Task | Unseen seeds solved | Design cost | Budget | Hardware check | Submitted by | Minutes |
|---|---|---|---|---|---|---|---|
| claude-fable-5-2 | t1_reach | 20 of 20 | $365.30 | $400 | WARN (frame) | model | 10.61 |
| claude-fable-5-2 | t2_push | 20 of 20 | $397.11 | $400 | PASS | runner | 18.96 |
| claude-fable-5-2 | t3_lid | 20 of 20 | $171.80 | $500 | PASS | model | 3.63 |
| claude-fable-5-2 | t5_pour | 20 of 20 | $1,000.40 | $1,500 | PASS | model | 47.67 |
| claude-opus-5-5 | t1_reach | 20 of 20 | $368.00 | $400 | WARN (frame) | model | 7.4 |
| claude-opus-5-5 | t2_push | 20 of 20 | $210.06 | $400 | WARN (frequency, printed) | model | 16.92 |
| claude-opus-5-5 | t3_lid | 20 of 20 | $216.20 | $500 | PASS | model | 7.4 |

- Both models ran as agent sessions held to the track's own tools through a command line.
- claude-fable-5-2, t2_push: a fault in the harness (a value that could not be written as JSON) took away this session's practice feedback and its submission; after the fix the runner submitted the files the model had left.
- t4_carry: no model has a result; the simulator fails at the start of every episode of that task.
- claude-opus-5-5, t5_pour: the session was stopped before it submitted; no result.
- GPT-6.2 Astra and the Gemini models were not run on this track.
