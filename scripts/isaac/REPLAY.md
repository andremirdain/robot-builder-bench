# An episode from the bench, shown inside the lab room in Isaac Sim

The bench (MuJoCo) decides whether a plate is accepted. This replays what happened on the bench
inside the path-traced teaching lab, so that the same episode can be looked at, and filmed, where
it is meant to happen. It needs Isaac Sim 6.x and an RTX GPU. It is a replay for pictures: no
physics runs in Isaac Sim and no rule is checked there.

## 1. Record an episode (laptop, no GPU)

```bash
python scripts/record_trajectory.py --seed 1000 --out reference_1000.json
```

```bash
python scripts/record_trajectory.py --policy submissions/practice/opus/policy.py --seed 1000 --out opus_1000.json
```

The first records the scripted reference, the second any policy file. The episode is run and judged
exactly as `python -m wetlab_bench eval` does. The file (about 0.9 MB for 19 s at 25 Hz) holds, in
the bench frame, the pose of every arm link, of the dish base, the lid and the flask for each
frame, the seven joint angles and finger opening of each arm, the millilitres in flask and dish,
the shapes of the labware, the bench's cameras, and the verdict with the rules broken.

## 2. Replay it in the lab room (Isaac Sim, RTX GPU)

From the repository root, with the Python of an Isaac Sim 6.x installation:

```bash
python scripts/isaac/replay_in_lab.py --trajectory reference_1000.json --out replay_out
```

```bash
python scripts/isaac/replay_in_lab.py --trajectory reference_1000.json --out replay_pt --spp 64 --every 2
```

The first uses the real-time ray tracer and every fifth recorded frame (5 pictures per simulated
second). The second path-traces every second frame at 64 samples per pixel. Options: `--every N`,
`--start N`, `--limit N`, `--size W H`, `--cameras policy_front policy_top front overview side top close`, `--format png|jpg`,
`--keep-props`, `--fixed-exposure`, `--franka URL`, `--room FILE --bench-origin X Y Z`.

It writes `OUT/frames/CAMERA/00000.png ...`, `OUT/sheet_CAMERA.jpg` (six pictures), `OUT/CAMERA.mp4`
if ffmpeg is found, and `OUT/replay.json` (what was rendered, how long each picture took, and the
check of the arm's link frames described below). A file named `STOP` in `OUT` ends the run after
the current picture.

Environment, as it was run here (Isaac Sim 6.2.0 from pip, Linux): `OMNI_KIT_ACCEPT_EULA=YES`, and
on aarch64 also `LD_PRELOAD` of the system `libgomp.so.1`. The room's assets and the Franka are
fetched from NVIDIA's asset server by URL, so the machine needs network access the first time.

## What it shows

- The room `wetlab_arena` generates (NVIDIA SimReady assets by reference) with the task bench where
  the bench frame's origin is: (0.20, 0.0, 0.98) in the room, axes parallel.
- Two Franka Pandas from the Isaac asset library at the recorded base poses. Each link is put where
  the bench had it, frame by frame.
- The dish base, the lid, the flask and the lamp as the shapes the bench itself draws (they travel
  in the trajectory file), the printed fingertips as boxes on the stock fingers, and the agar in
  the dish as a disc that grows as it is poured.
- By default two cameras: `policy_front`, the picture a policy is shown when it asks the bench for
  `front` (a camera aimed at the dish from 0.9 m, 40 degrees above the bench top), and `front`, the
  fixed camera of that name in the bench model at (-0.9, 0, 0.35). Same places and fields of view as
  on the bench, so a replayed picture can be laid beside the bench's own.

## What it does not show, and what to check

- **No physics and no rules in Isaac Sim.** The verdict printed and stored in `replay.json` is the
  bench's. A full two-arm task running in PhysX inside this room is not built.
- **Link frames are checked, joint angles are not used.** The script places links by pose, not by
  joint angle, so it does not depend on the asset's joint zero or sign. Before moving anything it
  compares where each link's origin sits in the link before it and where its joint axis points, in
  the asset and in the recording, and prints the largest difference. A difference of more than a
  millimetre or a degree means the asset is not the Franka the bench used, and the arm will look
  broken at that joint.
- No stream of agar, and the level in the flask does not tilt with the flask.
- Clear plastic and glass use a simple see-through material, not refraction. With the real-time ray
  tracer they come out frosted grey and the amber of the agar is hard to see; path-traced
  (`--spp 64`) the agar shows in the flask and in the dish.
- The room's own lighting is used as it is; the pictures are dimmer and warmer than the bench's.
- The room's own small props that stand on the task bench are hidden so that they do not
  intersect the arms (`--keep-props` leaves them).
- The room's bench is 0.70 m by 1.40 m; the bench in MuJoCo is 0.90 m by 1.60 m. Everything the
  task uses stands within the smaller one.

## As run once (5 December 2026)

The scripted reference on seed 1000 (plate accepted, 467 frames at 25 Hz), Isaac Sim 6.2.0, on a GPU
shared with other jobs, 1280 x 720:

- real-time ray tracing, every frame: 0.19 s per picture with one camera, 0.31 s with two, 0.43 s
  with three; the film is 18.7 s at 25 frames a second;
- path tracing at 64 samples per pixel: 14 s per picture for three cameras;
- link frames of the Isaac Franka against the recording: largest origin mismatch 0.0 mm, largest
  joint-axis mismatch 0.0 degrees; the right finger's frame is turned half a turn about its own Z in
  the asset, which the script detects and allows for;
- laid beside the bench's own pictures at six instants, from the fixed `front` camera and from the
  policy's view, the arms, the lid, the flask and the dish are in the same places.
