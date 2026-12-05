# Videos

Everything here is rendered from recorded or live benchmark episodes; nothing is staged by hand.

| Folder | What it shows | Renderer |
|---|---|---|
| `vision_loop/` | The camera-in, motion-out track: the picture a model gets after every motion (front, top and two wrist cameras, plus frames from during the motion). `per_run/` has one clip per judged run: the bench on the left, the pictures the model received on the right, the benchmark's verdict at the end. The scores are in `results/camera_loop/`. | MuJoCo |
| `model_built_machines/` | The build-a-robot track: each machine a model designed, on practice seed 0, and one clip of all of them with their scores (`results/build_track_kit_0.4/`). | MuJoCo |
| `last30_build_track/` | The build-a-robot kit: reference designs assembling part by part, built machines doing the lid and pour tasks, ten designs, the hardware check on a passing and a failing design. No scores, rungs or model names. `pathtraced/` and `showcase_machines/` are the path-traced versions. | Isaac Sim, real-time ray tracing and path tracing, 1080p |
| `first_renders/` | The first replay of the reference episode in the lab room. | Isaac Sim, real-time ray tracing |

Known gaps: the stream of agar is not drawn in the Isaac clips, the flame is a plain shape, and the real-time renders are drafts.
