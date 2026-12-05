"""Play one recorded episode of the bench inside the lab room in Isaac Sim, and render it.

    python scripts/isaac/replay_in_lab.py --trajectory reference_1000.json --out replay_out [--every 5] [--spp 0]

Run it with the Python of an Isaac Sim 6.x installation, from the repository root (it imports
``wetlab_arena`` to build the room; ``--room FILE --bench-origin X Y Z`` uses a room of your own).
The trajectory comes from ``scripts/record_trajectory.py``.

This is a replay for pictures, not a simulation. Nothing is stepped in PhysX: for every recorded
frame the script writes the pose of each arm link, of the dish base, the lid and the flask straight
into the stage and renders. What was accepted or rejected was decided by the bench that recorded
the episode; the verdict is carried in the trajectory file and printed here.

What is drawn: the room wetlab_arena generates from NVIDIA SimReady assets; two Franka Pandas from
the Isaac asset library, referenced by URL; the dish, lid, flask and lamp as the same shapes the
bench draws (they are stored in the trajectory); the printed fingertips as boxes on the stock
fingers; the agar in the dish as a disc that grows. Not drawn: the stream of agar, and the level
in the flask when it is tilted.

``--spp 0`` (default) uses the real-time ray tracer; ``--spp 64`` path-traces every frame with 64
samples per pixel. ``--every N`` renders every Nth recorded frame. Frames go to OUT/frames/CAMERA,
and OUT/CAMERA.mp4 is written if ffmpeg can be found.
"""
import argparse, json, math, shutil, subprocess, time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--trajectory", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--every", type=int, default=5, help="render every Nth recorded frame")
parser.add_argument("--start", type=int, default=0, help="first recorded frame to render")
parser.add_argument("--limit", type=int, default=0, help="stop after this many pictures per camera (0: no limit)")
parser.add_argument("--size", type=int, nargs=2, default=[1280, 720], metavar=("WIDTH", "HEIGHT"))
parser.add_argument("--spp", type=int, default=0, help="0: real-time ray tracing; N > 0: path tracing with N samples per pixel")
parser.add_argument("--subframes", type=int, default=6, help="real-time mode: frames rendered per picture so that the image settles")
parser.add_argument("--cameras", nargs="+", default=["policy_front", "front"], help="policy_front and policy_top (what a policy is shown), the bench's fixed cameras (front, overview, side, top), and 'close'")
parser.add_argument("--room", help="a USD stage of a room; default: the lab room wetlab_arena generates")
parser.add_argument("--bench-origin", type=float, nargs=3, help="where the bench frame's origin is in the room, metres (needed with --room)")
parser.add_argument("--franka", help="URL or path of a Franka Panda USD with links named panda_link0 ... panda_hand, panda_leftfinger, panda_rightfinger")
parser.add_argument("--keep-props", action="store_true", help="leave the room's own small props on the task bench where they are")
parser.add_argument("--format", choices=["png", "jpg"], default="png")
parser.add_argument("--fixed-exposure", action="store_true", help="switch the renderer's auto exposure off")
args = parser.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
trajectory = json.loads(Path(args.trajectory).read_text())
width, height = args.size

t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": width, "height": height})
print(f"[replay] app up in {time.time() - t0:.1f} s", flush=True)

import carb, omni.client, omni.usd
import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
import omni.replicator.core as rep

ISAAC_ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac"
ISAAC_LINK = {**{f"link{i}": f"panda_link{i}" for i in range(8)}, "hand": "panda_hand", "left_finger": "panda_leftfinger", "right_finger": "panda_rightfinger"}
PARENT = {**{f"link{i}": f"link{i - 1}" for i in range(1, 8)}, "hand": "link7", "left_finger": "hand", "right_finger": "hand"}
NOW = Usd.TimeCode.Default()

context = omni.usd.get_context()
context.new_stage()
stage = context.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")

# -- the room ------------------------------------------------------------------------------------
if args.room:
    if not args.bench_origin:
        raise SystemExit("--room needs --bench-origin X Y Z")
    bench, room_path = tuple(args.bench_origin), args.room
    stage.DefinePrim("/World/room", "Xform").GetReferences().AddReference(str(room_path))
else:
    from wetlab_arena.assets.generate_usd import ensure_assets
    from wetlab_arena.assets.lab_room import ensure_lab_room
    from wetlab_arena.environments.placements import PLACEMENTS
    from wetlab_arena.layout import BenchLayout
    from wetlab_arena.spec import WetlabSpec

    layout = BenchLayout()
    bench = tuple(args.bench_origin) if args.bench_origin else tuple(PLACEMENTS["gr1"][1])  # the bench frame's origin in the room; axes parallel
    usd_dir = ensure_assets(WetlabSpec(), layout)
    room_path = ensure_lab_room(bench, layout)
    stage.DefinePrim("/World/room", "Xform").GetReferences().AddReference(str(room_path))
    prim = stage.DefinePrim("/World/lab_bench", "Xform")
    prim.GetReferences().AddReference(str(usd_dir / "lab_bench.usda"))
    xform = UsdGeom.Xformable(prim); xform.ClearXformOpOrder(); xform.AddTranslateOp().Set(Gf.Vec3d(*bench))
print(f"[replay] room {Path(str(room_path)).name}; bench frame origin at {bench} in the room", flush=True)

# Everything recorded is in the bench frame, so everything replayed hangs under one prim that stands at its origin.
replay = UsdGeom.Xform.Define(stage, "/World/replay")
replay.AddTranslateOp().Set(Gf.Vec3d(*bench))
UsdGeom.Scope.Define(stage, "/World/replay/looks")


def matrix(pose) -> Gf.Matrix4d:
    """A recorded pose (x y z, w x y z) as a USD matrix."""
    m = Gf.Matrix4d(1.0)
    m.SetRotate(Gf.Quatd(float(pose[3]), Gf.Vec3d(float(pose[4]), float(pose[5]), float(pose[6]))))
    m.SetTranslateOnly(Gf.Vec3d(float(pose[0]), float(pose[1]), float(pose[2])))
    return m


def ready(prim) -> Sdf.Path:
    """Give a prim exactly two transform ops, a translation and an orientation, and return its path.
    The Franka's links already carry these two (it is how PhysX wants a body written); whatever
    number type the asset chose for them is kept."""
    if not prim.GetAttribute("xformOp:translate"):
        prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3)
    if not prim.GetAttribute("xformOp:orient"):
        prim.CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatd)
    prim.GetAttribute("xformOpOrder").Set(["xformOp:translate", "xformOp:orient"]) if prim.GetAttribute("xformOpOrder") else prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, False, Sdf.VariabilityUniform).Set(["xformOp:translate", "xformOp:orient"])
    return prim.GetPath()


def place(path, local: Gf.Matrix4d) -> None:
    """Write a prim's place in its parent. The prim is looked up by path every time: a handle kept
    from before the stage last recomposed (it does when rendering starts) is no longer valid."""
    prim = stage.GetPrimAtPath(path)
    where, turned = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    t, q = local.ExtractTranslation(), local.ExtractRotationQuat()
    where.Set(Gf.Vec3f(*t) if where.GetTypeName() == Sdf.ValueTypeNames.Float3 else Gf.Vec3d(*t))
    imaginary = q.GetImaginary()
    turned.Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*imaginary)) if turned.GetTypeName() == Sdf.ValueTypeNames.Quatf else Gf.Quatd(q.GetReal(), imaginary))


def look(name: str, rgba, emissive: bool = False) -> UsdShade.Material:
    path = f"/World/replay/looks/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in rgba[:3]]))
    clear = float(rgba[3]) < 0.6
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(max(0.10, float(rgba[3]) * 0.45) if clear else 1.0)  # thin and clear, so that what is inside can be seen
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05 if clear else 0.5)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5 if clear else 1.0)
    if emissive:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[4.0 * float(c) for c in rgba[:3]]))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def draw(parent: str, shape: dict, index: int):
    """One recorded shape as a prim under ``parent``. Returns the prim, for the shapes that change."""
    path = f"{parent}/shape_{index}"
    kind = shape["type"]
    if kind == "mesh":
        geom = UsdGeom.Mesh.Define(stage, path)
        geom.CreatePointsAttr([Gf.Vec3f(*v) for v in shape["vertices"]])
        geom.CreateFaceVertexCountsAttr([3] * len(shape["faces"]))
        geom.CreateFaceVertexIndicesAttr([i for face in shape["faces"] for i in face])
        geom.CreateSubdivisionSchemeAttr("none"); geom.CreateDoubleSidedAttr(True)
    elif kind == "cylinder":
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateAxisAttr("Z"); geom.CreateRadiusAttr(shape["radius"]); geom.CreateHeightAttr(2 * shape["half_height"])
    elif kind == "box":
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(2.0)
    else:  # ellipsoid
        geom = UsdGeom.Sphere.Define(stage, path)
        geom.CreateRadiusAttr(1.0)
    xform = UsdGeom.Xformable(geom.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*shape["pos"]))
    w, x, y, z = shape["quat"]
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    if kind == "box":
        xform.AddScaleOp().Set(Gf.Vec3f(*shape["half"]))
    elif kind == "ellipsoid":
        xform.AddScaleOp().Set(Gf.Vec3f(*shape["radii"]))
    name = "".join(c if c.isalnum() else "_" for c in f"{parent.split('/')[-1]}_{index}")
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(look(name, shape["rgba"], emissive="flame" in shape.get("name", "")))
    geom.CreateDisplayColorAttr([Gf.Vec3f(*shape["rgba"][:3])])
    return geom


# -- labware ---------------------------------------------------------------------------------------
object_ops, changing = {}, {}
for name, thing in trajectory["objects"].items():
    holder = UsdGeom.Xform.Define(stage, f"/World/replay/{name}")
    object_ops[name] = ready(holder.GetPrim())
    place(object_ops[name], matrix(thing["pose_at_start"]))
    for index, shape in enumerate(thing["shapes"]):
        geom = draw(f"/World/replay/{name}", shape, index)
        if trajectory["changing_shapes"].get(name) == shape.get("name"):
            changing[name] = geom.GetPath()

# -- arms ------------------------------------------------------------------------------------------
franka = args.franka
if not franka:
    for candidate in (ISAAC_ASSETS + "/Robots/FrankaRobotics/FrankaPanda/franka.usd", ISAAC_ASSETS + "/Robots/Franka/franka.usd"):
        result, _ = omni.client.stat(candidate)
        print(f"[replay] {candidate}: {result}", flush=True)
        if result == omni.client.Result.OK:
            franka = candidate
            break
if not franka:
    raise SystemExit("[replay] no Franka Panda USD found; pass --franka URL")
arm_roots = {}
for arm, described in trajectory["arms"].items():
    x, y, yaw = described["base_xy_yaw_deg"]
    root = stage.DefinePrim(f"/World/replay/{arm}_arm", "Xform")
    root.GetReferences().AddReference(franka)
    xform = UsdGeom.Xformable(root); xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0)); xform.AddRotateZOp().Set(float(yaw))
    arm_roots[arm] = root

t1 = time.time()
for _ in range(20):
    app.update()
while context.get_stage_loading_status()[2] > 0 and time.time() - t1 < 1200:
    app.update()
print(f"[replay] stage loaded in {time.time() - t1:.1f} s; {len(list(stage.Traverse()))} prims", flush=True)


def world(prim) -> Gf.Matrix4d:
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(NOW)


def relative(child: Gf.Matrix4d, parent: Gf.Matrix4d) -> Gf.Matrix4d:
    return child * parent.GetInverse()


# The arms are puppets here. Take them out of physics, so that nothing simulates them, pulls them
# back to a joint target or rewrites their transforms while pictures are made.
from pxr import UsdPhysics

unphysical = 0
for root in arm_roots.values():
    for prim in list(Usd.PrimRange(root)):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
            unphysical += 1
            continue
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.ArticulationRootAPI):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
                unphysical += 1
for _ in range(5):
    app.update()
print(f"[replay] took the arms out of physics ({unphysical} joints and body or articulation marks removed)", flush=True)

# Find the links, and before moving anything compare the asset's link frames with the recording's:
# where each link's origin sits in the link before it, and where its joint axis (its own Z) points.
# Both stay the same whatever angle the asset happens to be drawn at, so they test the convention.
link_prims, flip, checks = {}, {}, []
for arm, root in arm_roots.items():
    found = {}
    for prim in Usd.PrimRange(root):
        for ours, theirs in ISAAC_LINK.items():
            if prim.GetName() == theirs and ours not in found:
                found[ours] = prim
    missing = [theirs for ours, theirs in ISAAC_LINK.items() if ours not in found]
    if missing:
        names = sorted({p.GetName() for p in Usd.PrimRange(root)})[:60]
        raise SystemExit(f"[replay] the Franka asset has no prim named {missing}; it has {names}")
    link_prims[arm] = {link: prim.GetPath() for link, prim in found.items()}
    zero = trajectory["arms"][arm]["links_at_zero"]
    for link, parent in PARENT.items():
        theirs = relative(world(found[link]), world(found[parent]))
        ours = matrix(zero[link])
        offset = theirs.ExtractTranslation() - ours.ExtractTranslation()
        if link.endswith("finger"):
            offset = Gf.Vec3d(offset[0], 0.0, offset[2])  # a finger slides along Y; how far open the asset is drawn does not matter
        axis_theirs, axis_ours = theirs.TransformDir(Gf.Vec3d(0, 0, 1)), ours.TransformDir(Gf.Vec3d(0, 0, 1))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, Gf.Dot(axis_theirs.GetNormalized(), axis_ours.GetNormalized())))))
        x_theirs, x_ours = theirs.TransformDir(Gf.Vec3d(1, 0, 0)), ours.TransformDir(Gf.Vec3d(1, 0, 0))
        turn = math.degrees(math.atan2(Gf.Dot(Gf.Cross(x_ours, x_theirs), axis_ours), Gf.Dot(x_ours, x_theirs)))
        checks.append({"arm": arm, "link": link, "origin_mismatch_mm": round(1000 * offset.GetLength(), 2), "axis_mismatch_deg": round(tilt, 2), "turn_about_axis_deg": round(turn, 1)})
        if link.endswith("finger"):
            flip[(arm, link)] = abs(abs(turn) - 180.0) < 20.0  # the asset draws this finger's frame turned half a turn about Z from the recording's
worst_origin = max(c["origin_mismatch_mm"] for c in checks)
worst_axis = max(c["axis_mismatch_deg"] for c in checks)
print(f"[replay] link frames, asset against recording: largest origin mismatch {worst_origin} mm, largest joint-axis mismatch {worst_axis} deg", flush=True)
for c in checks:
    print(f"[replay]   {c['arm']:5s} {c['link']:13s} origin {c['origin_mismatch_mm']:7.2f} mm  axis {c['axis_mismatch_deg']:6.2f} deg  drawn turned {c['turn_about_axis_deg']:7.1f} deg about its axis", flush=True)
print(f"[replay] finger frames turned half a turn in the asset: {sorted(f'{a}/{l}' for (a, l), v in flip.items() if v)}", flush=True)

link_ops, tip_ops = {}, {}
HALF_TURN = Gf.Matrix4d(1.0); HALF_TURN.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 180.0))
for arm, found in link_prims.items():
    xform = UsdGeom.Xformable(arm_roots[arm]); xform.ClearXformOpOrder()  # links are placed one by one from here on
    for link, path in found.items():
        ready(stage.GetPrimAtPath(path))
    for finger, shapes in trajectory["arms"][arm]["fingertips"].items():
        holder = UsdGeom.Xform.Define(stage, f"/World/replay/{arm}_{finger}_tips")
        tip_ops[(arm, finger)] = ready(holder.GetPrim())
        for index, shape in enumerate(shapes):
            draw(f"/World/replay/{arm}_{finger}_tips", shape, index)

replay_world = world(replay.GetPrim())
REPLAY_PATH = replay.GetPath()


def show(frame: dict) -> None:
    for arm, state in frame["arms"].items():
        for link, pose in zip(trajectory["arms"][arm]["links"], state["links"]):
            in_bench = matrix(pose)
            if link.endswith("finger"):
                place(tip_ops[(arm, link)], in_bench)
                if flip.get((arm, link)):
                    in_bench = HALF_TURN * in_bench
            path = link_prims[arm][link]
            place(path, in_bench * replay_world * world(stage.GetPrimAtPath(path.GetParentPath())).GetInverse())
    for name, pose in frame["objects"].items():
        place(object_ops[name], matrix(pose))
    for name, (radius, half, z) in frame["changing"].items():
        if name in changing:
            geom = UsdGeom.Cylinder(stage.GetPrimAtPath(changing[name]))
            geom.GetRadiusAttr().Set(float(radius)); geom.GetHeightAttr().Set(2 * float(half))
            geom.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, float(z)))


# -- hide the room's own small things on the task bench ----------------------------------------------
hidden = []
if not args.keep_props:
    cache = UsdGeom.BBoxCache(NOW, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    room = stage.GetPrimAtPath("/World/room")
    depth, half_width = trajectory["bench_size_xyz"][0], trajectory["bench_size_xyz"][1] / 2
    for prim in Usd.PrimRange(room):
        if not prim.HasAuthoredReferences() or prim == room:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        low, high, size = box.GetMin(), box.GetMax(), box.GetSize()
        centre = (low + high) / 2
        on_top = low[2] > bench[2] - 0.03 and high[2] < bench[2] + 0.7
        inside = bench[0] - 0.1 < centre[0] < bench[0] + depth and abs(centre[1] - bench[1]) < half_width
        if on_top and inside and max(size) < 0.8:
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(str(prim.GetPath()))
    print(f"[replay] hid {len(hidden)} of the room's props on the task bench: {[h.split('/')[-2] + '/' + h.split('/')[-1] for h in hidden][:20]}", flush=True)

# -- cameras ---------------------------------------------------------------------------------------
camera_paths = {}
for name in args.cameras:
    cam = UsdGeom.Camera.Define(stage, f"/World/replay/cameras/{name}")
    if name == "close":
        fovy = 42.0
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-0.30, -0.12, 0.40), Gf.Vec3d(0.38, 0.0, 0.07), Gf.Vec3d(0, 0, 1))
        pose = view.GetInverse()
    elif name in trajectory.get("views", {}):  # a free camera: look at a point from a distance, MuJoCo's azimuth and elevation
        view = trajectory["views"][name]
        fovy = view["fovy_deg"]
        az, el = math.radians(view["azimuth_deg"]), math.radians(view["elevation_deg"])
        forward = Gf.Vec3d(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        target = Gf.Vec3d(*view["lookat"])
        up = Gf.Vec3d(0, 0, 1) if abs(view["elevation_deg"]) < 85 else Gf.Vec3d(math.cos(az), math.sin(az), 0)
        pose = Gf.Matrix4d().SetLookAt(target - forward * view["distance"], target, up).GetInverse()
    elif name in trajectory["cameras"]:
        recorded = trajectory["cameras"][name]
        fovy, pose = recorded["fovy_deg"], matrix(recorded["pos"] + recorded["quat"])  # the bench's cameras look along -Z with +Y up, as USD cameras do
    else:
        raise SystemExit(f"[replay] no camera {name!r}; there are {sorted(trajectory['cameras']) + sorted(trajectory.get('views', {})) + ['close']}")
    focal = 18.0
    vertical = 2 * focal * math.tan(math.radians(fovy) / 2)
    cam.CreateFocalLengthAttr(focal); cam.CreateVerticalApertureAttr(vertical); cam.CreateHorizontalApertureAttr(vertical * width / height)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(pose)
    camera_paths[name] = str(cam.GetPath())

settings = carb.settings.get_settings()
settings.set("/rtx/raytracing/fractionalCutoutOpacity", True)  # so that clear plastic and glass are drawn clear
if args.fixed_exposure:
    settings.set("/rtx/post/histogram/enabled", False)
if args.spp > 0:
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 1); settings.set("/rtx/pathtracing/totalSpp", args.spp)
    settings.set("/rtx/pathtracing/maxBounces", 6); settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
else:
    settings.set("/rtx/rendermode", "RaytracedLighting")
per_picture = args.spp if args.spp > 0 else args.subframes

products, annotators = {}, {}
for name, path in camera_paths.items():
    products[name] = rep.create.render_product(path, (width, height))
    annotators[name] = rep.AnnotatorRegistry.get_annotator("rgb")
    annotators[name].attach([products[name]])
    (out / "frames" / name).mkdir(parents=True, exist_ok=True)

frames = trajectory["frames"][args.start :: max(1, args.every)]
if args.limit:
    frames = frames[: args.limit]
show(frames[0])
for _ in range(6):  # let the renderer and its exposure settle on the first pose
    rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
print(f"[replay] rendering {len(frames)} pictures per camera, {'path-traced at ' + str(args.spp) + ' spp' if args.spp > 0 else 'real-time ray tracing'}, {width} x {height}", flush=True)
t2, written = time.time(), []
for k, frame in enumerate(frames):
    if (out / "STOP").exists():
        print("[replay] STOP file found; leaving", flush=True)
        break
    show(frame)
    rep.orchestrator.step(rt_subframes=per_picture, pause_timeline=True)
    for name, annotator in annotators.items():
        data = np.asarray(annotator.get_data())
        Image.fromarray(data[..., :3].astype(np.uint8)).save(out / "frames" / name / f"{k:05d}.{args.format}")
    written.append(frame["t"])
    if k % 10 == 0 or k == len(frames) - 1:
        print(f"[replay] picture {k + 1}/{len(frames)} (t = {frame['t']:.2f} s), {(time.time() - t2) / (k + 1):.2f} s per picture", flush=True)
seconds_each = (time.time() - t2) / max(1, len(written))

# -- a sheet of six pictures and a film per camera ---------------------------------------------------
result = trajectory.get("result", {})
verdict = "plate accepted" if result.get("passed") else "plate rejected: " + ", ".join(result.get("broken", []))
fps = trajectory["hz"] / max(1, args.every)
ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        ffmpeg = None
films = {}
for name in camera_paths:
    if not written:
        break
    picks = [round(i * (len(written) - 1) / 5) for i in range(6)] if len(written) >= 6 else list(range(len(written)))
    tiles = []
    for k in picks:
        tile = Image.open(out / "frames" / name / f"{k:05d}.{args.format}").convert("RGB").resize((640, round(640 * height / width)))
        ImageDraw.Draw(tile).text((10, 8), f"t = {written[k]:.1f} s", fill=(255, 255, 255))
        tiles.append(tile)
    columns = 3
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new("RGB", (640 * columns, tiles[0].height * rows), "black")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (640 * (i % columns), tile.height * (i // columns)))
    sheet.save(out / f"sheet_{name}.jpg", quality=88)
    if ffmpeg:
        film = out / f"{name}.mp4"
        done = subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-framerate", f"{fps:g}", "-i", str(out / "frames" / name / f"%05d.{args.format}"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(film)], capture_output=True, text=True)
        films[name] = film.name if done.returncode == 0 else f"ffmpeg failed: {done.stderr.strip()[:200]}"
(out / "replay.json").write_text(json.dumps({
    "what": "kinematic replay of a recorded bench episode in the lab room; no physics was stepped here",
    "policy": trajectory.get("policy", ""), "seed": trajectory.get("seed"), "verdict_from_the_bench": verdict,
    "pictures_per_camera": len(written), "seconds_per_picture": round(seconds_each, 2), "cameras": list(camera_paths), "size": [width, height],
    "mode": f"path tracing, {args.spp} spp" if args.spp > 0 else f"real-time ray tracing, {args.subframes} subframes", "every": args.every, "fps": fps,
    "franka_asset": franka, "link_frame_check": checks, "largest_origin_mismatch_mm": worst_origin, "largest_axis_mismatch_deg": worst_axis,
    "fingers_turned_half_a_turn": sorted(f"{a}/{l}" for (a, l), v in flip.items() if v), "room_props_hidden": hidden, "films": films,
}, indent=1))
print(f"[replay] {len(written)} pictures per camera, {seconds_each:.2f} s each; {verdict}; films {films}", flush=True)
print("[replay] RENDER DONE", flush=True)
app.close()
