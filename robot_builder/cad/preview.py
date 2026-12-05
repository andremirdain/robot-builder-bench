"""Look at the model of one part type, or of a whole design.

    python -m robot_builder.cad.preview servo_l out.png                       # one part, four views
    python -m robot_builder.cad.preview beam out.png --params '{"length": 0.3}'
    python -m robot_builder.cad.preview --design reference/t5_pour/design.json out.png
    python -m robot_builder.cad.preview --all out_dir                         # every part type, one picture each
    python -m robot_builder.cad.preview servo_l out.png --plain               # the collision shapes instead

A single part is shown mounted on nothing, with its ports marked: a green dot at each port and a
short green line along its outward normal. The picture also checks the model against the rules:
it prints how far the model sticks out of the collision shapes of each group and how many
triangles it has.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from robot_builder import cad
from robot_builder.kit import CATALOGUE, build_part

HEAD = """<mujoco>
  <compiler angle="radian"/>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0.3 0.3 0.3"/><map znear="0.001"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.96 0.96 0.97" rgb2="0.78 0.80 0.84" width="64" height="384"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.86 0.86 0.86" rgb2="0.80 0.80 0.80" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="20 20" reflectance="0.05"/>
"""


def part_xml(part_type: str, params: dict, plain: bool = False) -> tuple[str, dict]:
    """A scene with one part standing on a 10 mm checker floor, and what was measured about its model."""
    build = build_part(part_type, params)
    looks = {} if plain else cad.visuals(part_type, params, build)
    assets, bodies, report = [], [], {"triangles": 0, "sticks_out_mm": {}}
    low = min(float(np.min(m.vertices[:, 2])) for meshes in looks.values() for m in meshes) if any(looks.values()) else 0.0
    for geom in build.geoms:
        low = min(low, cad.shape(geom, 0.0).vertices[:, 2].min())
    used = set()
    for group in build.groups:
        meshes = looks.get(group, [])
        shapes = [g for g in build.geoms if g.group == group]
        if not meshes:
            meshes = cad.merge([cad.shape(g, 0.0) for g in shapes])
        elif shapes:
            lo = np.min([cad.shape(g, 0.0).bounds[0] for g in shapes], axis=0)
            hi = np.max([cad.shape(g, 0.0).bounds[1] for g in shapes], axis=0)
            out = max(float(np.max(lo - np.min([m.bounds[0] for m in meshes], axis=0))), float(np.max(np.max([m.bounds[1] for m in meshes], axis=0) - hi)), 0.0)
            report["sticks_out_mm"][group] = round(1000 * out, 2)
        for index, m in enumerate(meshes):
            name = f"{group}_{index}"
            assets.append(cad.mesh_xml(name, m))
            used.add(m.material)
            bodies.append(f'    <geom type="mesh" mesh="{name}" material="cad_{m.material}" contype="0" conaffinity="0"/>')
            report["triangles"] += len(m.faces)
    for port in build.ports:
        p, n = np.asarray(port.pos, dtype=float), np.asarray(port.z, dtype=float)
        bodies.append(f'    <geom type="sphere" size="0.0012" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" rgba="0.1 0.85 0.3 1" contype="0" conaffinity="0"/>')
        q = p + 0.012 * n
        bodies.append(f'    <geom type="capsule" size="0.0004" fromto="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" rgba="0.1 0.85 0.3 1" contype="0" conaffinity="0"/>')
    xml = HEAD + "\n".join(cad.materials_xml(used) + assets) + f"""
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 0.8" dir="-0.3 0.4 -0.8" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <light pos="-0.4 0.3 0.6" dir="0.4 -0.3 -0.6" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom type="plane" size="2 2 0.1" pos="0 0 {low - 0.0005:.5f}" material="floor"/>
""" + "\n".join(bodies) + "\n  </worldbody>\n</mujoco>\n"
    return xml, report


def four_views(model: mujoco.MjModel, data: mujoco.MjData, centre, radius: float, size=(800, 600), groups=(1, 1, 1, 0, 0, 0)) -> np.ndarray:
    renderer = mujoco.Renderer(model, height=size[1], width=size[0])
    options = mujoco.MjvOption()
    options.geomgroup[:] = list(groups)
    tiles = []
    for azimuth, elevation in ((135, -25), (-45, -25), (90, -5), (135, -70)):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = centre
        camera.distance, camera.azimuth, camera.elevation = 3.2 * radius, azimuth, elevation
        renderer.update_scene(data, camera, options)
        tiles.append(renderer.render().copy())
    renderer.close()
    return np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)


def preview_part(part_type: str, params: dict, out: Path, plain: bool = False) -> dict:
    from PIL import Image

    xml, report = part_xml(part_type, params, plain)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    build = build_part(part_type, params)
    corners = np.concatenate([cad.shape(g, 0.0).vertices for g in build.geoms])
    centre, radius = (corners.min(axis=0) + corners.max(axis=0)) / 2, max(0.02, float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))) / 2)
    Image.fromarray(four_views(model, data, centre, radius)).save(out)
    return report


def preview_design(path: Path, out: Path, task: str = "t1_reach") -> None:
    from PIL import Image

    from robot_builder.design import load_design
    from robot_builder.episode import Episode
    from robot_builder.render import _scene_bounds
    from robot_builder.tasks import get_task

    design, issues = load_design(json.loads(path.read_text()))
    for issue in issues:
        print(issue)
    episode = Episode(get_task(task), design, 0)
    for geom in range(episode.model.ngeom):
        if episode.model.geom(geom).name.startswith(("target_", "zone", "sill")):
            episode.model.geom_rgba[geom, 3] = 0.0
    centre, radius = _scene_bounds(episode.model, episode.data)
    Image.fromarray(four_views(episode.model, episode.data, centre, 0.8 * radius, size=(640, 480))).save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", help="a part type, or with --all a folder, or with --design the picture to write")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--params", default="{}")
    parser.add_argument("--design")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("RBB_CAD_STRICT", "1")  # while modelling, a broken model should say so
    if args.design:
        preview_design(Path(args.design), Path(args.what))
        print(args.what)
    elif args.all:
        folder = Path(args.what)
        folder.mkdir(parents=True, exist_ok=True)
        for part_type in CATALOGUE:
            if part_type == "printed":
                continue
            report = preview_part(part_type, {}, folder / f"{part_type}.png", args.plain)
            print(f"{part_type:<14} {'model' if part_type in cad.MODELS else 'plain':<6} {report['triangles']:>6} triangles, sticks out {report['sticks_out_mm']} mm")
    else:
        report = preview_part(args.what, json.loads(args.params), Path(args.out), args.plain)
        print(f"{args.what}: {'model' if args.what in cad.MODELS and not args.plain else 'plain'}, {report['triangles']} triangles, sticks out of its collision shapes by {report['sticks_out_mm']} mm (per group); picture {args.out}")


if __name__ == "__main__":
    main()
