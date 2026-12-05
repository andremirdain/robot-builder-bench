# Films and stills of the builder track

Everything here is made from the design files and part models in this branch. Files are replaced in
place as better versions are rendered, so a name always points at the newest cut. Unless a line says
"path-traced", a picture is drawn by the MuJoCo renderer (the simulator's own), in a studio set that
exists only for filming. No film has text or interface drawn over it unless its name says "labelled".

What the films do **not** show: no language model has been scored on the builder track yet. The
machines in the "switching", "modularity" and "possibilities" pictures are design files that assemble
and pass the checks named below; they have no controllers and have not attempted a task. Only the
two reference machines run tasks. Nothing here has been built as hardware.

## Films (`clips/`)

| File | What it shows | How it was made, and what to keep in mind |
|---|---|---|
| `machines_switching.mp4` | 48 machines built from the one kit, one after another on an empty studio floor | 48 design files; with 0.2 kg at the tool `verify` gives 35 PASS, 13 WARN, 0 FAIL. Wheeled machines are drawn standing on the floor for the film; their design files mount on the bench plane. Machines on a rail or portal rest on a second support that `verify` does not model |
| `modularity.mp4` | one arm assembled part by part, parts swapped for others, then dozens of machines and a wall of all 48 | same designs as above |
| `every_component.mp4`, `every_component_labelled.mp4` | every part type of the kit, each turning with its bolt-on ports marked, then ports closing into an arm; the labelled cut adds part name and price | draft cut; prices are the kit's notional dollars |
| `hardware_check.mp4` | two six-axis arms holding 0.3 kg: the servo-and-beam build sags and gets a warning, the joint-module build passes | numbers in `hardware_check_facts.json`. The sag is drawn 11 times larger than calculated, for both arms alike. The two arms are not the same size or price. The verdict covers the start pose and sampled poses, not every pose: stretched out flat, both arms move past their next threshold |
| `kit_robot_pours.mp4` | the reference pourer (9 parts, $533 of a $1,500 budget) pours 20 mL of agar into a dish: task `t5_pour`, seed 0, score 1.0, 19.85 mL in the dish, none spilled | a real scored episode, 37.8 simulated seconds shown in 9.9 s. Drawn for the film only: stronger liquid colour, the liquid in the flask and the stream redrawn along the simulated path, bench grid and axis marks hidden. Details in `task_clips_facts.json` |
| `kit_robot_lifts_lid.mp4` | the reference lid lifter (4 parts, $172.40) lifts a dish lid, holds it as a shield and puts it back: task `t3_lid`, seed 0, score 1.0 | a real scored episode |
| `lab_trailer.mp4` | showcase machines moving in the lab room | interim cut. The motions are scripted for the camera; they are not task attempts |

## Stills (`stills/`)

| File | What it shows |
|---|---|
| `six_axis_arm_pathtraced.png` | the six-axis arm of joint modules, links and a column; path-traced in Isaac Sim from the same meshes |
| `kit_flatlay.jpg` | every part type of the kit seen from straight above, at true relative scale |
| `possibilities.jpg` | six machines from the one kit with part count, price and `verify` verdict at 0.2 kg. For the picture only: the mobile base's printed covers are drawn white (the kit prints them orange), wheels stand on the studio floor, floor shadows are composited |
| `bright_studio.png` | the six-axis arm in the film studio set |
| `sensors_for_the_job.jpg` | the six job sensors and the question each answers |
| `printed_end_effectors.png` | printed parts of free shape as end effectors; path-traced |
