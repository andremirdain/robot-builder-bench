# Videos

Everything here is rendered from recorded or live benchmark episodes; nothing is staged by hand.

| Folder | What it shows | Renderer |
|---|---|---|
| `model_comparison/` | Policies written by four models replayed on the same unseen plate (seed 1000), with the benchmark's verdict on each. `compare_2x2_*.mp4` puts them side by side. | Isaac Sim, real-time ray tracing, 720p, every second frame |
| `last30_build_track/` | The build-a-robot track: designs assembling part by part, built machines doing the lid and pour tasks, ten designs, the hardware check on a passing and a failing design. No scores, rungs or model names. | Isaac Sim, real-time ray tracing, 1080p |
| `first_renders/` | The first replay of the reference episode in the lab room. | Isaac Sim, real-time ray tracing |
| `vision_loop/` | The camera-in, motion-out track: the picture a model gets after every motion (front, top and two wrist cameras, plus frames from during the motion), and films of its episodes. | MuJoCo |

Known gaps: the stream of agar is not drawn in the Isaac clips, the flame is a plain shape, and the real-time renders are drafts.
