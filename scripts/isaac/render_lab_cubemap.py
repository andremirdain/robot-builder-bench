"""Six cube-map faces of the wet-lab room in Isaac Sim (headless), for use as a far backdrop elsewhere.

usage: render_lab_cubemap.py OUT_DIR [--spp 64] [--size 1024] [--above 0.30] [--realtime-only]

The stage is the room wetlab_arena generates (NVIDIA SimReady assets referenced by URL) plus the task
bench. The task labware (dish stacks, flasks, lamp) and any robot are left out on purpose: whoever
uses the backdrop draws those. The camera stands above the centre of the task bench's top and looks
along +X, -X, +Y, -Y, +Z and -Z of the bench frame (+X away from the robot, +Y to its left, +Z up),
90 degrees square each. Every face is first rendered with the real-time ray tracer (OUT_DIR/realtime)
and then path-traced (OUT_DIR/pathtraced). Both the tone-mapped picture (png) and the linear radiance
before tone mapping (npy, float16) are kept, so one exposure can be applied to all six faces later.
Auto exposure is switched off: it exposes each face differently, and that scale is already in the
"HdrColor" output, which leaves seams (measured: neighbouring faces differed by up to 5.8x at their
shared edge with it on). Pass --auto-exposure to get that behaviour back.
cubemap.json says exactly where the camera stood and how each face is oriented.
"""
import argparse, json, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--spp", type=int, default=64)
parser.add_argument("--size", type=int, default=1024)
parser.add_argument("--above", type=float, default=0.30, help="camera height above the bench top, metres")
parser.add_argument("--realtime-only", action="store_true")
parser.add_argument("--auto-exposure", action="store_true")
args = parser.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": args.size, "height": args.size})
print(f"[cube] app up in {time.time() - t0:.1f} s", flush=True)

import carb, omni.usd
import numpy as np
from PIL import Image
from pxr import UsdGeom, Gf
import omni.replicator.core as rep

from wetlab_arena.assets.generate_usd import ensure_assets
from wetlab_arena.assets.lab_room import ensure_lab_room
from wetlab_arena.environments.placements import PLACEMENTS
from wetlab_arena.layout import BenchLayout
from wetlab_arena.spec import WetlabSpec

spec, layout = WetlabSpec(), BenchLayout()
bench = PLACEMENTS["gr1"][1]  # bench-frame origin in the room frame; the two frames have parallel axes
usd_dir = ensure_assets(spec, layout)
room_path = ensure_lab_room(bench, layout)
description = json.loads(room_path.with_suffix(".json").read_text())
print(f"[cube] room {room_path.name}: {len(description['placements'])} NVIDIA asset placements", flush=True)

context = omni.usd.get_context()
context.new_stage()
stage = context.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
stage.DefinePrim("/World/room", "Xform").GetReferences().AddReference(str(room_path))
prim = stage.DefinePrim("/World/lab_bench", "Xform")
prim.GetReferences().AddReference(str(usd_dir / "lab_bench.usda"))
xform = UsdGeom.Xformable(prim); xform.ClearXformOpOrder(); xform.AddTranslateOp().Set(Gf.Vec3d(*bench))

depth, width, _ = layout.bench_size
centre_bench = (depth / 2, 0.0, args.above)
eye = tuple(bench[i] + centre_bench[i] for i in range(3))
# face: (forward, up). The four side faces have +Z up. The top and bottom faces continue the +X face:
# tilt the +X view up by 90 degrees and you get "pz", down and you get "nz".
FACES = {
    "px": ((1, 0, 0), (0, 0, 1)),
    "nx": ((-1, 0, 0), (0, 0, 1)),
    "py": ((0, 1, 0), (0, 0, 1)),
    "ny": ((0, -1, 0), (0, 0, 1)),
    "pz": ((0, 0, 1), (-1, 0, 0)),
    "nz": ((0, 0, -1), (1, 0, 0)),
}
cameras, table = {}, {}
for name, (forward, up) in FACES.items():
    cam = UsdGeom.Camera.Define(stage, f"/World/Cube/{name}")
    cam.CreateFocalLengthAttr(18.0); cam.CreateHorizontalApertureAttr(36.0); cam.CreateVerticalApertureAttr(36.0)  # 90 degrees both ways
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    target = Gf.Vec3d(*(eye[i] + forward[i] for i in range(3)))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), target, Gf.Vec3d(*up))
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(view.GetInverse())
    cameras[name] = str(cam.GetPath())
    right = tuple(float(v) for v in np.cross(forward, up))
    table[name] = {"forward": list(forward), "up": list(up), "right": list(right)}
info = {
    "what": "cube map of the wet-lab room without task labware or robots",
    "frames": "bench frame: origin on the bench top at the middle of the edge nearest the robot, +X away from the robot, +Y to its left, +Z up. The room frame has the same axes (yaw 0); only the origin differs.",
    "bench_origin_in_room": list(bench), "bench_yaw_deg_in_room": 0.0, "bench_size_xyz": list(layout.bench_size),
    "camera_centre_bench_frame": list(centre_bench), "camera_centre_room_frame": list(eye),
    "faces": table,
    "face_vectors_note": "forward, up and right are unit vectors, identical in the bench frame and the room frame. In each picture, right is towards the right edge and up towards the top edge.",
    "size": args.size, "fov_deg": 90.0, "spp": args.spp, "room": room_path.name, "auto_exposure": bool(args.auto_exposure),
}
(out / "cubemap.json").write_text(json.dumps(info, indent=1))

t1 = time.time()
for _ in range(20):
    app.update()
while context.get_stage_loading_status()[2] > 0 and time.time() - t1 < 1200:
    app.update()
unresolved = [str(p.GetPath()) for p in stage.Traverse() if p.HasAuthoredReferences() and not p.GetChildren() and p.GetTypeName() == "Xform" and p.GetName() == "asset"]
print(f"[cube] stage loaded in {time.time() - t1:.1f} s; status {context.get_stage_loading_status()}; prims {len(list(stage.Traverse()))}; asset references with no content: {len(unresolved)} {unresolved[:5]}", flush=True)

settings = carb.settings.get_settings()
settings.set("/rtx/post/histogram/enabled", bool(args.auto_exposure))  # see the note on auto exposure above


def render(mode: str, subframes: int, warm: int):
    folder = out / mode; folder.mkdir(exist_ok=True)
    for name in FACES:
        if (out / "STOP").exists():
            print("[cube] STOP file found; leaving", flush=True)
            return False
        t2 = time.time()
        product = rep.create.render_product(cameras[name], (args.size, args.size))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach([product])
        hdr = None
        try:
            hdr = rep.AnnotatorRegistry.get_annotator("HdrColor"); hdr.attach([product])
        except Exception as problem:  # noqa: BLE001
            print(f"[cube] no HdrColor annotator: {type(problem).__name__}: {problem}", flush=True)
            hdr = None
        for _ in range(warm):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
        rep.orchestrator.step(rt_subframes=subframes, pause_timeline=True)
        data = np.asarray(rgb.get_data())
        Image.fromarray(data[..., :3].astype(np.uint8)).save(folder / f"{name}.png")
        note = ""
        if hdr is not None:
            try:
                linear = np.asarray(hdr.get_data())
                np.save(folder / f"{name}_hdr.npy", linear[..., :3].astype(np.float16))
                note = f"; hdr {linear.shape} {linear.dtype} mean {float(linear[..., :3].mean()):.4f} max {float(linear[..., :3].max()):.2f}"
                hdr.detach()
            except Exception as problem:  # noqa: BLE001
                note = f"; hdr failed: {type(problem).__name__}: {problem}"
        print(f"[cube] {mode} {name}: mean {data[..., :3].mean():.1f} std {data[..., :3].std():.1f} in {time.time() - t2:.1f} s{note}", flush=True)
        rgb.detach(); product.destroy()
    return True


settings.set("/rtx/rendermode", "RaytracedLighting")
ok = render("realtime", 32, 3)
print("[cube] REALTIME DONE", flush=True)
if ok and not args.realtime_only:
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/totalSpp", args.spp)
    settings.set("/rtx/pathtracing/maxBounces", 6)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    if render("pathtraced", args.spp, 2):
        print("[cube] PATHTRACED DONE", flush=True)
print("[cube] RENDER DONE", flush=True)
app.close()
