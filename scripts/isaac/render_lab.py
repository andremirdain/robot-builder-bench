"""RTX renders of the wet-lab stage in Isaac Sim (headless): the room, the task bench and the labware.

usage: render_lab.py OUT_DIR [--mode pathtraced|realtime] [--spp N] [--no-room] [--cameras a,b]
The stage is the one wetlab_arena generates: room (NVIDIA SimReady assets referenced by URL), task
bench, dish stacks, flasks and lamp at their start poses. Nothing is simulated; this is a still.
"""
import argparse, json, sys, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--mode", default="pathtraced")
parser.add_argument("--spp", type=int, default=96)
parser.add_argument("--no-room", action="store_true")
parser.add_argument("--cameras", default="")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
args = parser.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing" if args.mode == "pathtraced" else "RaytracedLighting", "width": args.width, "height": args.height})
print(f"[render] app up in {time.time() - t0:.1f} s", flush=True)

import carb, omni.usd, omni.kit.app
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, Gf, Sdf, UsdLux
import omni.replicator.core as rep

from wetlab_arena.assets.generate_usd import ensure_assets, media_flask_filename
from wetlab_arena.assets.lab_room import ensure_lab_room
from wetlab_arena.environments.placements import PLACEMENTS
from wetlab_arena.layout import BenchLayout, dish_starts
from wetlab_arena.spec import WetlabSpec

spec, layout = WetlabSpec(), BenchLayout()
bench = PLACEMENTS["gr1"][1]
usd_dir = ensure_assets(spec, layout)
room_path = ensure_lab_room(bench, layout)
description = json.loads(room_path.with_suffix(".json").read_text())
print(f"[render] room {room_path.name}: {len(description['placements'])} NVIDIA asset placements from {description['asset_root']}", flush=True)

context = omni.usd.get_context()
context.new_stage()
stage = context.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
world = UsdGeom.Xform.Define(stage, "/World")

def place(path, usd_file, position):
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(usd_file))
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    return prim

def on_bench(p):
    return (bench[0] + p[0], bench[1] + p[1], bench[2] + p[2])

if not args.no_room:
    stage.DefinePrim("/World/room", "Xform").GetReferences().AddReference(str(room_path))
place("/World/lab_bench", usd_dir / "lab_bench.usda", on_bench((0, 0, 0)))
place("/World/alcohol_lamp", usd_dir / "alcohol_lamp.usda", on_bench((*layout.flame_xy, 0)))
place("/World/media_flask", usd_dir / media_flask_filename(spec.flask, spec.protocol.agar_volume_ml), on_bench((*layout.flask_xy, 0)))
place("/World/antibiotic_flask", usd_dir / media_flask_filename(spec.additive_vessel, spec.protocol.additive_volume_ml), on_bench((*layout.additive_vessel_xy, 0)))
bases, lids = dish_starts(spec, layout)
for s in bases:
    place(f"/World/{s.name}", usd_dir / "dish_base.usda", on_bench(s.position))
for s in lids:
    place(f"/World/{s.name}", usd_dir / "dish_lid.usda", on_bench(s.position))
if args.no_room:
    UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(1200)
    key = UsdLux.DistantLight.Define(stage, "/World/sun"); key.CreateIntensityAttr(2500); key.CreateAngleAttr(1.0)
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50, 0, 30))

# Cameras: the room description lists them; author them again here so --no-room has them too.
cameras = {}
for c in description["cameras"]:
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{c['name']}")
    cam.CreateFocalLengthAttr(c["focal_mm"]); cam.CreateHorizontalApertureAttr(36.0); cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    eye, target = Gf.Vec3d(*c["eye"]), Gf.Vec3d(*c["target"])
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(view.GetInverse())
    cameras[c["name"]] = str(cam.GetPath())
wanted = [n for n in args.cameras.split(",") if n] or list(cameras)

# Wait for referenced assets (downloaded from the asset server on first use).
t1 = time.time()
for _ in range(20):
    app.update()
while context.get_stage_loading_status()[2] > 0 and time.time() - t1 < 900:
    app.update()
print(f"[render] stage loaded in {time.time() - t1:.1f} s; loading status {context.get_stage_loading_status()}", flush=True)
unresolved = []
for prim in stage.Traverse():
    if prim.HasAuthoredReferences() and not prim.GetChildren() and prim.GetTypeName() == "Xform" and prim.GetName() == "asset":
        unresolved.append(str(prim.GetPath()))
print(f"[render] prims {len(list(stage.Traverse()))}; asset references with no content: {len(unresolved)} {unresolved[:5]}", flush=True)

settings = carb.settings.get_settings()
if args.mode == "pathtraced":
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/totalSpp", args.spp)
    settings.set("/rtx/pathtracing/maxBounces", 6)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
else:
    settings.set("/rtx/rendermode", "RaytracedLighting")
settings.set("/rtx/post/histogram/enabled", True)   # auto exposure

for name in wanted:
    t2 = time.time()
    product = rep.create.render_product(cameras[name], (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
    rep.orchestrator.step(rt_subframes=args.spp if args.mode == "pathtraced" else 32, pause_timeline=True)
    data = np.asarray(rgb.get_data())
    image = Image.fromarray(data[..., :3].astype(np.uint8))
    target = out / f"lab_{args.mode}_{name}.png"
    image.save(target)
    print(f"[render] {target} {image.size} mean {data[..., :3].mean():.1f} std {data[..., :3].std():.1f} in {time.time() - t2:.1f} s", flush=True)
    rgb.detach(); product.destroy()
print("[render] RENDER DONE", flush=True)
app.close()
