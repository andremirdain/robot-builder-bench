# robot-builder-bench

**Can a frontier model design a robot, program it and operate it, when all it gets is a box of
priced parts and a job to do at a lab bench?**

Most robot evals hand the model a finished arm and ask it to control it. Here the model has to
make the robot first: choose links, joints, motors, grippers, tools and sensors from a catalogue
under a budget, write the controller that runs on the sensors it paid for, and then get real
work done with it. The work is a wet-lab protocol, pouring agar plates, scored by physical
outcome (millilitres in each dish, spills, lid-off time), not by self-report.

> Work in progress. This first commit holds the wet-lab half; the parts kit, compiler, task
> ladder and model runner are landing next. Nothing here has yet been run in Isaac Sim with RTX.
> See "What is verified" below before quoting anything.

## What is in the repository

| Path | What it is |
|---|---|
| `wetlab_arena/` | The agar-plate pouring task for NVIDIA Isaac Lab-Arena: labware, bench layout, a reduced-order liquid model used as scoring ground truth, task and metrics |
| `wetlab_arena/assets/lab_room.py` | A full teaching microbiology lab as a USD stage, built from NVIDIA SimReady assets referenced by URL, laid out after a real reference photo |
| `scripts/` | Kit-less Newton runs, a Cycles path-trace preview of the USD stage, replay export |
| `tests/` | Liquid-model, asset and offline Arena tests |
| `results/` | Raw results of the runs listed below |

## What is verified

- `pytest`: 51 passed, 5 skipped (the skipped ones need a running simulator).
- Kit-less Isaac Lab with the Newton solver, on a laptop: six plates idle on the bench stay put;
  the scripted reference pours six valid plates of about 20.5 to 20.8 mL with no spill.
- The same check with the twelve-high stacks from the source video **fails**: the stacks drift.

Not verified: anything in Isaac Sim, PhysX or the RTX renderer; the Franka and DROID placements;
the static-scenery overrides on the NVIDIA assets inside Isaac Sim.

## Credits and licences of things referenced

- Lab scene assets: NVIDIA SimReady and Isaac assets, referenced by URL and not redistributed
  here, under the NVIDIA Omniverse licence.
- Reference photo: "Foothill-microbiology-01.jpg", Wikimedia Commons, public domain.

See [CONTRIBUTING.md](CONTRIBUTING.md) to take part.
