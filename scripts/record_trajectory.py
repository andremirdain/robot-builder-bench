"""Record one episode of the bench so that it can be played back somewhere else, picture by picture.

    python scripts/record_trajectory.py --seed 1000 --out reference_1000.json
    python scripts/record_trajectory.py --policy submissions/practice/opus/policy.py --seed 1000 --out opus_1000.json

The policy is the scripted reference unless ``--policy FILE`` names another. The episode runs and is
judged exactly as ``python -m wetlab_bench eval`` would; this script only listens. The JSON it
writes holds, in the bench frame (origin on the bench top at the middle of the near edge, +X away
from the viewer, +Y to the left, +Z up; metres; quaternions w x y z):

- ``arms``: where each arm stands, its joint names, the pose every link has with all joints at
  zero (relative to the link before it), and the boxes of its printed fingertips;
- ``objects``: what the dish base, the lid, the flask and the lamp look like (the visible shapes,
  in each object's own frame);
- ``cameras``: the bench's fixed cameras; ``views``: the two pictures a policy can ask for;
- ``frames``: ``--hz`` times a second, each arm's seven joint angles, finger opening and the pose
  of every link, the poses of dish base, lid and flask, the millilitres in flask and dish, and the
  size of the two drawn bodies of agar;
- ``result``: whether the plate was accepted, the rules broken and the measurements.

``scripts/isaac/replay_in_lab.py`` plays such a file inside the lab room in Isaac Sim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

FRAME = "origin on the bench top at the middle of the edge nearest the viewer, +X away from the viewer, +Y to the left, +Z up; metres; quaternions w x y z"
LINKS = ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger")
OBJECTS = {"dish_base": "base_body", "dish_lid": "lid_body", "flask": "flask_body", "lamp": "lamp_body"}  # name here: attribute of the bench
MOVING = ("dish_base", "dish_lid", "flask")
CHANGING = {"dish_base": "_agar", "flask": "_liquid"}  # drawn bodies of agar; the bench resizes them as the pour goes on


def _r(values, digits: int = 5) -> list:
    return [round(float(v), digits) for v in np.asarray(values, dtype=float).ravel()]


def _pose(data, body: int) -> list:
    return _r(data.xpos[body]) + _r(data.xquat[body])


def _shape(model, geom: int) -> dict:
    """One visible shape, in the frame of the body that carries it."""
    kind = int(model.geom_type[geom])
    material = int(model.geom_matid[geom])
    out = {"name": model.geom(geom).name, "rgba": _r(model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom], 3), "pos": _r(model.geom_pos[geom]), "quat": _r(model.geom_quat[geom])}
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
        in_body = vertices @ turn.reshape(3, 3).T + model.geom_pos[geom]  # the compiler moved the mesh to its own centre; undo that
        out.update({"type": "mesh", "vertices": [_r(v) for v in in_body], "faces": [[int(i) for i in face] for face in faces], "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]})
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        out.update({"type": "cylinder", "radius": round(float(model.geom_size[geom][0]), 5), "half_height": round(float(model.geom_size[geom][1]), 5)})
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        out.update({"type": "box", "half": _r(model.geom_size[geom])})
    elif kind in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
        size = model.geom_size[geom]
        out.update({"type": "ellipsoid", "radii": _r(size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else [size[0]] * 3)})
    else:
        return {}
    return out


def _visible(model, body: int, groups=(0, 1, 2)) -> list:
    shapes = [_shape(model, g) for g in range(model.ngeom) if model.geom_bodyid[g] == body and int(model.geom_group[g]) in groups]
    return [shape for shape in shapes if shape]


class Recorder:
    """Passed to the episode runner as its ``recorder``; called after every control step."""

    def __init__(self, cell, hz: float):
        from wetlab_bench.workcell import CONTROL_DT

        self.every = max(1, round(1.0 / (hz * CONTROL_DT)))
        self.hz = 1.0 / (self.every * CONTROL_DT)
        self.calls = 0
        self.frames: list = []
        m = cell.model
        self.links = {arm: [m.body(f"{arm}/{link}").id for link in LINKS] for arm in cell.arms}
        self.bodies = {name: getattr(cell, attribute) for name, attribute in OBJECTS.items()}
        self.changing = {name: next(g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bodies[name] and m.geom(g).name.endswith(ending)) for name, ending in CHANGING.items()}

    def describe(self, cell) -> dict:
        m = cell.model
        arms = {}
        for name, arm in cell.arms.items():
            base = getattr(cell.layout, f"{name}_base")
            ids = self.links[name]
            arms[name] = {
                "base_xy_yaw_deg": _r(base, 4),
                "joint_names": [m.joint(int(j)).name for j in m.jnt_qposadr.argsort() if m.jnt_qposadr[j] in set(int(a) for a in arm.qadr)],
                "links": list(LINKS),
                # each link's pose relative to the link before it with every joint at zero (the hand hangs on link7, both fingers on the hand)
                "links_at_zero": {link: _r(m.body_pos[body]) + _r(m.body_quat[body]) for link, body in zip(LINKS, ids) if link != "link0"},
                # the printed fingertips only (boxes this repository adds); the arm's own meshes are not copied
                "fingertips": {finger: [shape for shape in _visible(m, m.body(f"{name}/{finger}").id, groups=(2,)) if shape["type"] == "box"] for finger in ("left_finger", "right_finger")},
            }
        cameras = {}
        for index in range(m.ncam):
            if int(m.cam_bodyid[index]) == 0:  # fixed to the bench, not to a wrist
                cameras[m.camera(index).name] = {"pos": _r(m.cam_pos[index]), "quat": _r(m.cam_quat[index]), "fovy_deg": float(m.cam_fovy[index]), "note": "looks along its own -Z with +Y up, as a USD camera does"}
        return {
            "frame": FRAME,
            "seed": cell.seed,
            "robot": cell.robot.key,
            "hz": self.hz,
            "bench_size_xyz": _r(cell.layout.bench_size, 3),
            "flame_xy": _r(cell.flame_xy, 4),
            "arms": arms,
            "objects": {name: {"shapes": _visible(m, body, groups=(0, 1)), "pose_at_start": _pose(cell.data, body)} for name, body in self.bodies.items()},
            "changing_shapes": {name: m.geom(geom).name for name, geom in self.changing.items()},
            "cameras": cameras,
            # The two pictures a policy can ask the bench for ("front" and "top" of Workcell.render) are free
            # cameras aimed at the dish. The numbers are copied from there; change both together.
            "views": {
                "policy_front": {"lookat": _r([cell.layout.dish_xy[0] + 0.06, cell.layout.dish_xy[1], 0.06]), "distance": 0.9, "azimuth_deg": 15.0, "elevation_deg": -40.0, "fovy_deg": float(m.vis.global_.fovy)},
                "policy_top": {"lookat": _r([cell.layout.dish_xy[0] + 0.04, cell.layout.dish_xy[1], 0.0]), "distance": 0.75, "azimuth_deg": 0.0, "elevation_deg": -89.0, "fovy_deg": float(m.vis.global_.fovy)},
            },
        }

    def capture(self, cell, script=None) -> None:
        self.calls += 1
        if (self.calls - 1) % self.every:
            return
        m, d = cell.model, cell.data
        arms = {}
        for name, arm in cell.arms.items():
            arms[name] = {"q": _r(d.qpos[arm.qadr]), "opening": round(float(arm.opening(d)), 5), "links": [_pose(d, body) for body in self.links[name]]}
        phase = getattr(script, "phase", None)
        self.frames.append(
            {
                "t": round(float(cell.time), 3),
                "arms": arms,
                "objects": {name: _pose(d, self.bodies[name]) for name in MOVING},
                "liquid": {"dish_ml": round(float(cell.dish_ml), 2), "flask_ml": round(float(cell.flask_ml), 2), "spilled_ml": round(float(cell.spilled_ml), 2)},
                # radius, half height and height of the centre in its object's frame
                "changing": {name: _r([m.geom_size[geom][0], m.geom_size[geom][1], m.geom_pos[geom][2]]) for name, geom in self.changing.items()},
                "phase": dict(phase) if isinstance(phase, dict) else {},
            }
        )


def record(policy, seed: int, hz: float = 25.0, robot: str = "panda") -> dict:
    from wetlab_bench.policy import run_policy
    from wetlab_bench.workcell import Workcell

    cell = Workcell(seed=seed, robot=robot)
    recorder = Recorder(cell, hz)
    out = recorder.describe(cell)  # shapes and resting poses, before anything moves
    report = run_policy(policy, seed, cell=cell, recorder=recorder)
    out["frames"] = recorder.frames
    out["result"] = {"passed": bool(report["passed"]), "broken": list(report["broken"]), "rules_kept": int(report["rules_kept"]), "ended": report["ended"], "measured": report["measured"], "mujoco": report.get("mujoco", "")}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", help="a policy file; default: the scripted reference")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--hz", type=float, default=25.0, help="frames recorded per simulated second")
    parser.add_argument("--robot", default="panda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.policy:
        from wetlab_bench.policy import FilePolicy

        policy, who = FilePolicy(args.policy), Path(args.policy).name
    else:
        from wetlab_bench.scripted import Scripted

        policy, who = Scripted(), "scripted reference"
    out = record(policy, args.seed, args.hz, args.robot)
    out["policy"] = who
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    result = out["result"]
    print(f"{who}, seed {args.seed}: {len(out['frames'])} frames at {out['hz']:g} Hz, {'accepted' if result['passed'] else 'rejected: ' + ', '.join(result['broken'])}; wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
