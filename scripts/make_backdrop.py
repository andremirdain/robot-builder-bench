"""Turn six pictures taken from one point into the backdrop the bench's cameras see.

    python scripts/make_backdrop.py FACES_DIR [--out wetlab_bench/backdrops/lab] [--yaw 0] [--size 1024]
    python scripts/make_backdrop.py --self-test

``FACES_DIR`` holds six square pictures with a 90 degree field of view and ``cubemap.json``, which
gives for each picture the direction the camera looked in (``forward``) and its ``up``, in one frame
with Z up (``scripts/isaac/render_lab_cubemap.py`` writes all of this from the lab room in Isaac
Sim). ``--yaw`` turns that frame about Z, in degrees and in steps of 90, to choose what stands
behind the bench. The six files written are named and laid out the way MuJoCo expects a skybox.

How MuJoCo lays a skybox out was measured, not read from its documentation: ``--self-test`` paints
every direction of space with its own colour, goes through this script and checks what a camera in
MuJoCo then sees in forty directions.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# MuJoCo's name for a face: (the direction a camera looks in to see it, where the file's left-to-right
# runs in the world, where the file's top-to-bottom runs in the world). World frame: Z up.
MUJOCO_FACES = {
    "right": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "left": ((-1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "back": ((0, 1, 0), (-1, 0, 0), (0, 0, -1)),
    "front": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    "down": ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    "up": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
}


def _axis(vector) -> tuple:
    """The nearest of the six axis directions, as a tuple of ints."""
    vector = np.asarray(vector, dtype=float)
    index = int(np.argmax(np.abs(vector)))
    return tuple(int(np.sign(vector[index])) if i == index else 0 for i in range(3))


def lay_out(picture: np.ndarray, forward, up) -> tuple[str, np.ndarray]:
    """Which MuJoCo face a picture is, and the picture turned and mirrored the way that face's file must be."""
    forward, up = np.array(_axis(forward)), np.array(_axis(up))
    across, down = tuple(int(x) for x in np.cross(forward, up)), tuple(int(x) for x in -up)  # the picture's left-to-right and top-to-bottom
    for name, (looking, want_across, want_down) in MUJOCO_FACES.items():
        if looking != tuple(forward):
            continue
        for transpose in (False, True):
            a, d = (down, across) if transpose else (across, down)
            for mirror in (False, True):
                for flip in (False, True):
                    if tuple(-x if mirror else x for x in a) == want_across and tuple(-x if flip else x for x in d) == want_down:
                        out = picture.transpose(1, 0, 2) if transpose else picture
                        out = out[:, ::-1] if mirror else out
                        out = out[::-1] if flip else out
                        return name, np.ascontiguousarray(out)
    raise ValueError(f"a picture looking along {tuple(forward)} with up {tuple(up)} fits no face")


def convert(faces_dir: Path, out: Path, yaw_deg: float = 0.0, size: int = 1024) -> list[str]:
    from PIL import Image

    described = faces_dir / "cubemap.json"
    meta = json.loads((described if described.is_file() else faces_dir.parent / "cubemap.json").read_text())  # beside the pictures, or one folder up
    c, s = round(math.cos(math.radians(yaw_deg))), round(math.sin(math.radians(yaw_deg)))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    out.mkdir(parents=True, exist_ok=True)
    written = []
    faces = meta["faces"]
    if isinstance(faces, dict):  # {"px": {"forward": ..., "up": ...}, ...} with the pictures named px.png, ...
        faces = [{"file": f"{key}.png", **value} for key, value in faces.items()]
    for face in faces:
        picture = np.asarray(Image.open(faces_dir / face["file"]).convert("RGB"))
        if picture.shape[0] != picture.shape[1]:
            raise ValueError(f"{face['file']} is not square")
        name, laid = lay_out(picture, turn @ np.asarray(face["forward"], dtype=float), turn @ np.asarray(face["up"], dtype=float))
        Image.fromarray(laid).resize((size, size), Image.LANCZOS).save(out / f"{name}.png", optimize=True)
        written.append(name)
    if sorted(written) != sorted(MUJOCO_FACES):
        raise ValueError(f"the six pictures gave faces {sorted(written)}; a skybox needs {sorted(MUJOCO_FACES)}")
    return written


def self_test() -> None:
    """Paint each direction (x, y, z) as the colour (0.5 + x/2, 0.5 + y/2, 0.5 + z/2) and see whether MuJoCo shows it where it belongs."""
    import mujoco
    from PIL import Image

    n = 256
    views = {"px": ((1, 0, 0), (0, 0, 1)), "nx": ((-1, 0, 0), (0, 0, 1)), "py": ((0, 1, 0), (0, 0, 1)), "ny": ((0, -1, 0), (0, 0, 1)), "pz": ((0, 0, 1), (0, 1, 0)), "nz": ((0, 0, -1), (1, 0, 0))}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "faces"
        source.mkdir()
        k = (2 * (np.arange(n) + 0.5) / n - 1)
        faces = []
        for name, (forward, up) in views.items():
            forward, up = np.array(forward, dtype=float), np.array(up, dtype=float)
            across = np.cross(forward, up)
            rays = forward[None, None] + k[None, :, None] * across[None, None] - k[:, None, None] * up[None, None]
            rays /= np.linalg.norm(rays, axis=2, keepdims=True)
            Image.fromarray(np.round(255 * (0.5 + 0.5 * rays)).astype(np.uint8)).save(source / f"{name}.png")
            faces.append({"file": f"{name}.png", "forward": forward.tolist(), "up": up.tolist()})
        (source / "cubemap.json").write_text(json.dumps({"faces": faces}))
        worst = 0.0
        for yaw in (0, 90, 180, 270):
            out = Path(folder) / f"sky_{yaw}"  # a folder of its own: MuJoCo remembers a file it has already read
            convert(source, out, yaw_deg=yaw, size=n)
            files = " ".join(f'file{face}="{out}/{face}.png"' for face in MUJOCO_FACES)
            model = mujoco.MjModel.from_xml_string(f'<mujoco><asset><texture name="sky" type="skybox" {files}/></asset><visual><global offwidth="64" offheight="64"/></visual><worldbody><geom type="sphere" size="0.01" pos="0 0 -90"/></worldbody></mujoco>')
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            renderer = mujoco.Renderer(model, 64, 64)
            for azimuth in range(0, 360, 36):
                for elevation in (-60, -20, 25, 70):
                    camera = mujoco.MjvCamera()
                    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = (0, 0, 0), 0.001, azimuth, elevation
                    renderer.update_scene(data, camera)
                    seen = renderer.render()[31:33, 31:33].reshape(-1, 3).mean(axis=0) / 255
                    a, e = math.radians(azimuth - yaw), math.radians(elevation)  # the painted frame was turned by yaw
                    painted = 0.5 + 0.5 * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
                    worst = max(worst, float(np.abs(seen - painted).max()))
            renderer.close()
        print(f"largest colour error over 160 looks: {worst:.3f} (on a scale of 0 to 1)")
        if worst > 0.03:
            raise SystemExit("the backdrop would be laid out wrongly")
        print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("faces", nargs="?")
    parser.add_argument("--out", default=str(ROOT / "wetlab_bench" / "backdrops" / "lab"))
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.faces:
        parser.error("give the folder with the six pictures, or --self-test")
    print("wrote", ", ".join(convert(Path(args.faces), Path(args.out), args.yaw, args.size)), "to", args.out)


if __name__ == "__main__":
    main()
