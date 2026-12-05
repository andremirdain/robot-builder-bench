# Glass pipette aspiration

[Reference](pass.mp4) · [Floor scrape](scrape.mp4) · [Spill](spill.mp4) · [Lid contact](tip_contact.mp4) · [Full reel](reel.mp4) · [Paired comparison](comparison.mp4) · [Recorded verdicts](results.json)

The right hand parks the lid and picks up the collar of a vacuum-connected glass pipette. The left hand lifts the dish level, then tilts it so media pools at the lower edge. The right hand aspirates at that edge, stops suction and withdraws. The left hand returns the level dish to its support.

## Reproduce the demo

From the repository root, use Python 3.11 or later. Simulation and scoring use the standard library. Video recording also requires FFmpeg with libx264 and the native Cairo library. On macOS these are available from Homebrew as `ffmpeg` and `cairo`.

```sh
python3 -m wetlab_bench aspiration run --variant pass
python3 -m wetlab_bench aspiration check --seeds 0 1 2 1000
python3 -m wetlab_bench aspiration demo --seed 0 --out media/aspiration
python3 -m unittest discover -s tests -p 'test_aspiration.py'
```

The simulator gives the reference and all three deliberate failures the same initial scene for a given seed. Changing the seed varies the dish position and fill volume. The scorer observes tool contacts, relative travel on the floor, liquid transfer and final state. Variant names supply video labels and expected test outcomes only.

## Connect a controller

Supply an ordinary Python policy file with `act(obs)` and optional `reset(info)`. It runs through the shared benchmark episode loop and file-policy loader at 50 Hz. The recorded reference uses privileged geometric observations. The task defines its own Cartesian motion and suction commands.

```sh
python3 -m wetlab_bench aspiration eval --policy wetlab_bench/aspiration_scripted.py --seed 0 --json runs/my-score.json
```

- `obs["right_pos"]` and `obs["left_pos"]` are gripper target centres in world metres, with positive z up. Observations include dish, lid, rack, rest, pipette collar and tip positions, both grasp states, tilt in degrees and liquid volumes in mL.
- An action can set `right` or `left` to a dictionary with an absolute `pos` and boolean `grip`. A closing grip near the appropriate object creates an attachment. The left hand can set `tilt_deg` while holding the dish. Positive tilt lowers its +x edge. A top-level boolean `suction` switches the vacuum. Omitting a position holds the current hand position. Grip and suction retain their previous state. Returning `None` ends the episode.
- The episode limit is 40 simulated seconds. Errors, timeouts, incomplete operations and insufficient recovery produce a failed score.

## Scoring and model assumptions

The kinematic workcell uses two articulated arms with bounded Cartesian motion and proximity-based grasps. Its geometric monitor checks the tip against the moving dish and other surfaces. It is a separate backend from the Franka/MuJoCo rigid-body pouring task that produced the original reel. Its grippers, glass and vacuum line do not model material deformation or force control.

The media surface stays level in world coordinates. The scorer integrates liquid depth over the tilted circular floor, spills excess across the lowest rim and transfers submerged media into waste at up to 3 mL/s. A dry inlet cannot remove liquid. The model conserves volume across dish, waste and spill. It approximates pooling and excludes fluid transients.

The benchmark permits a stationary contact in the low edge region. Touch elsewhere on the floor or contact travel of at least 2.5 mm relative to the dish fails the floor rule. Docking the lid, using both grasps, avoiding unintended tip contacts, recovering all but 1.5 mL, spilling at most 0.15 mL, withdrawing the tool, switching off suction and supporting the dish determine the remaining verdicts. These values are simulation design choices. Floor contact is a geometric proxy for disturbance. Cell survival and contamination are outside this model.
