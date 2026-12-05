"""Record glass-pipette aspiration from the Isaac Sim wet lab's RTX cameras.

Run inside the Isaac Lab 3.0 / Isaac Sim 6.2 environment. Each variant runs
in a fresh Kit process. The default records all four variants and joins them.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import faulthandler
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
VARIANTS = ("pass", "scrape", "spill", "tip_contact")
PHYSICS_DT = 0.005
CONTROL_DT = 4 * PHYSICS_DT
FPS = 25
MIN_LEVEL_COSINE = 0.999390827  # cos(2 degrees)


@contextmanager
def startup_step(name):
    start = time.monotonic()
    print(f"[startup] Starting {name}", flush=True)
    yield
    print(f"[startup] Finished {name} in {time.monotonic()-start:.1f}s", flush=True)


def dish_is_level(sample):
    _, qx, qy, _ = sample["dish_quat_wxyz"]
    return 1 - 2 * (qx*qx + qy*qy) >= MIN_LEVEL_COSINE


def encoder():
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def locate_stage_assets(stage):
    """Wait for Kit composition before initializing rigid bodies or recording."""
    import omni.kit.app
    import omni.usd
    context = omni.usd.get_context()
    kit = omni.kit.app.get_app()
    limit = time.monotonic() + 900
    print(f"[startup] Initial stage loading status {context.get_stage_loading_status()}", flush=True)
    for _ in range(10):
        kit.update()
    next_report = time.monotonic()
    status = context.get_stage_loading_status()
    while status[2]:
        now = time.monotonic()
        if now >= next_report:
            print(f"[startup] Waiting for stage assets, loading status {status}", flush=True)
            next_report = now + 30
        if now >= limit:
            raise RuntimeError("Timed out loading the referenced Isaac wet-lab assets")
        kit.update()
        status = context.get_stage_loading_status()
    print(f"[startup] Final stage loading status {status}", flush=True)
    unresolved = [str(p.GetPath()) for p in stage.Traverse()
                  if p.GetName() == "asset" and p.GetTypeName() == "Xform"
                  and p.HasAuthoredReferences() and not p.GetChildren()]
    if unresolved:
        raise RuntimeError(f"Missing room asset geometry at {unresolved[:8]}")


class CameraPair:
    def __init__(self, stage, station):
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom
        self.rep = rep
        self.products = []
        self.sensors = []
        self.station = station
        rep.orchestrator.set_capture_on_play(False)
        for name, focal, size in (("Workcell", 27., (768, 480)), ("Dish", 48., (512, 480))):
            camera = UsdGeom.Camera.Define(stage, f"/World/AspirationCameras/{name}")
            camera.CreateHorizontalApertureAttr(36.)
            camera.CreateVerticalApertureAttr(36. * size[1]/size[0])
            camera.CreateFocalLengthAttr(focal)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 24.))
            op = camera.AddTransformOp()
            if name == "Workcell":
                self.aim(op, station.world((0.12, -1.38, 0.64)), station.world((0., 0., 0.21)))
            else:
                self.detail_pose = op
            with startup_step(f"{name} RTX render product and RGB annotator"):
                product = rep.create.render_product(str(camera.GetPath()), size)
                sensor = rep.AnnotatorRegistry.get_annotator("rgb")
                sensor.attach([product])
            self.products.append(product)
            self.sensors.append(sensor)

    @staticmethod
    def aim(op, position, target):
        from pxr import Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        op.Set(view.GetInverse())

    def read(self, obs):
        import numpy as np
        from PIL import Image
        centre = self.station.world(obs["dish_pos"])
        self.aim(self.detail_pose, (centre[0] + .025, centre[1] - .118, centre[2] + .135), centre)
        # Zero timeline advance: rendering two views must not move the robot
        # or run physics behind the monitor's back.
        for _ in range(4):
            self.rep.orchestrator.step(rt_subframes=2, delta_time=0., pause_timeline=False)
            frames = [np.asarray(sensor.get_data()) for sensor in self.sensors]
            if all(f.ndim == 3 and f.shape[2] >= 3 and f[..., :3].std(axis=(0, 1)).max() > 1
                   for f in frames):
                return [Image.fromarray(f[..., :3].astype("uint8")) for f in frames]
        raise RuntimeError("RTX did not return usable RGB data for both cameras")

    def close(self):
        for sensor, product in zip(self.sensors, self.products):
            sensor.detach()
            product.destroy()


class Film:
    def __init__(self, path):
        from PIL import ImageFont
        self.proc = subprocess.Popen([encoder(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1280x600", "-framerate", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        try:
            self.font = ImageFont.truetype("DejaVuSans.ttf", 23)
        except OSError:
            self.font = ImageFont.load_default()
        self.before = None

    def frame(self, images, obs, phase, summary, *, before_after=False, verdict=None):
        from PIL import Image, ImageDraw, ImageOps
        frame = Image.new("RGB", (1280, 600), (15, 25, 33))
        if before_after and self.before is not None:
            for index, view in enumerate([self.before, images[1]]):
                frame.paste(ImageOps.contain(view, (640, 480)), (index * 640 + 64, 45))
            header = "Before aspiration                                    After return to level"
        else:
            frame.paste(images[0], (0, 45))
            frame.paste(images[1], (768, 45))
            header = "Isaac Sim  |  Glass pipette aspiration"
        draw = ImageDraw.Draw(frame)
        draw.text((18, 8), header, font=self.font, fill="white")
        draw.text((18, 527), f"{obs['t']:.2f} s    {phase}", font=self.font, fill="#c9e9e3")
        label = (f"Dish {summary['remaining_ml']:.2f} mL    Waste {summary['waste_ml']:.2f} mL    "
                 f"Spill {summary['spilled_ml']:.2f} mL")
        draw.text((18, 562), label, fill="white", font=self.font)
        if verdict:
            draw.text((730, 560), verdict, fill="#ffd383", font=self.font)
        return frame

    def send(self, frame, repeat=1):
        pixels = frame.tobytes()
        for _ in range(repeat):
            self.proc.stdin.write(pixels)

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("FFmpeg could not encode the Isaac Sim RGB frames")


def load_policy(path, variant):
    if path is None:
        from wetlab_arena.tasks.isaac_aspiration_control import IsaacReference
        return IsaacReference(variant)
    spec = importlib.util.spec_from_file_location("aspiration_user_policy", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    if not callable(getattr(policy, "act", None)):
        raise ValueError("Expected a Python file defining act(obs)")
    return policy


def run_one(args, sim):
    import omni.usd
    from pxr import UsdGeom
    from wetlab_arena.assets.aspiration_station import build_station, SPEC
    from wetlab_arena.tasks.aspiration_media import Media, UsdMedia
    from wetlab_arena.tasks.aspiration_plumbing import PlumbingVisuals
    from wetlab_arena.tasks.isaac_aspiration_control import IsaacAspirationController

    stage = omni.usd.get_context().get_stage()
    with startup_step("wet-lab station composition"):
        station = build_station(stage, seed=args.seed, asset_cache=args.asset_cache)
    model = Media(args.seed, radius_m=SPEC.inner_radius_m, wall_height_m=SPEC.wall_inner_height_m)
    liquid = UsdMedia(stage, "/World/Aspiration/Dish/Floor/Media", model)
    plumbing = PlumbingVisuals(stage, station, liquid)
    with startup_step("loading the two NVIDIA Franka assets"):
        controller = IsaacAspirationController(station, sim, device=args.device, seed=args.seed)
    with startup_step("stage asset resolution"):
        locate_stage_assets(stage)
    with startup_step("PhysX simulation reset"):
        sim.reset()
    with startup_step("robot control initialization and settling"):
        controller.reset()
    obs = controller.observe()
    obs["liquid"] = model.read()
    plumbing.update(obs, model)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.variant == "smoke":
        camera = CameraPair(stage, station)
        try:
            with startup_step("first robot control step"):
                obs = controller.step({}, dt=CONTROL_DT)
            plumbing.update(obs, model)
            with startup_step("first RTX frame capture from both cameras"):
                workcell, dish = camera.read(obs)
            workcell.save(args.out / "smoke-workcell.png")
            dish.save(args.out / "smoke-dish.png")
            print("Captured both Isaac RTX cameras after a dual-arm PhysX control step.", flush=True)
        finally:
            camera.close()
            controller.close()
        return 0
    policy = load_policy(args.policy, args.variant)
    if callable(getattr(policy, "reset", None)):
        policy.reset({"seed": args.seed, "physics_dt_s": PHYSICS_DT, "control_dt_s": CONTROL_DT,
                      "radius_m": SPEC.inner_radius_m, "initial_ml": model.initial_ml})
    camera = CameraPair(stage, station)
    name = args.variant if args.policy is None else "policy"
    held = set()
    phase = "Starting pose"
    info = {"saw_open_full": False, "saw_lift_level": False, "sequence_error": None}
    before_time = None

    def measure(sample, dt):
        right = sample["right_held"]
        left = sample["left_held"]
        if sample["lid_parked"] and not model.waste_ml and not model.spilled_ml:
            info["saw_open_full"] = True
        if right is not None:
            if right == "pipette" and not info["saw_open_full"]:
                info["sequence_error"] = "Pipette taken before the lid was parked"
            held.add(right)
        if left == "dish":
            if "pipette" not in held:
                info["sequence_error"] = "Dish lifted before pipette pickup"
            held.add("dish")
            if sample["dish_pos"][2] - sample["dish_home"][2] > .010 and dish_is_level(sample):
                info["saw_lift_level"] = True
        if sample["dropped"]:
            info["sequence_error"] = "Dropped " + ", ".join(sample["dropped"])
        model.step(dt, sample["dish_tilt_deg"], sample["tip_local"], sample["suction"],
                   contacts=sample["tip_contacts"], dish_held=left == "dish",
                   pipette_held=right == "pipette", lid_parked=sample["lid_parked"],
                   dish_quat_wxyz=sample["dish_quat_wxyz"])

    success = False
    ended = "time limit"
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            output = Path(scratch)/"episode.mp4"
            film = Film(output)
            try:
                for tick in range(round(120/CONTROL_DT)+1):
                    if tick % 2 == 0:
                        liquid.update()
                        plumbing.update(obs, model)
                        images = camera.read(obs)
                        if (film.before is None and obs["lid_parked"] and obs["dish_supported"]
                                and model.waste_ml == 0 and model.spilled_ml == 0):
                            film.before = images[1].copy()
                            before_time = obs["t"]
                        first = next(iter(model.failures.values()), None)
                        flag = f"FAIL  {first['rule']} at {first['t']:.2f} s" if first else None
                        film.send(film.frame(images, obs, phase, model.read(), verdict=flag))
                    if tick >= round(120/CONTROL_DT):
                        break
                    try:
                        action = policy.act(obs)
                    except Exception as exc:
                        ended = f"controller error: {exc}"
                        break
                    if action is None or action.get("done") is True:
                        ended = "finished"
                        break
                    current_phase = str(getattr(policy, "phase", "External controller")).replace("_", " ")
                    if phase != current_phase:
                        phase = current_phase
                        print(f"[{name}] {obs['t']:.2f}s  {phase}", flush=True)
                    obs = controller.step(action, dt=CONTROL_DT, on_substep=measure)
                    obs["liquid"] = model.read()
                # Observe stability after withdrawal. Continue the last commanded
                # targets, so a dropped or unstable plate cannot pass instantly.
                if ended == "finished":
                    for _ in range(25):
                        obs = controller.step({}, dt=CONTROL_DT, on_substep=measure)
                        obs["liquid"] = model.read()
                liquid.update()
                plumbing.update(obs, model)
                images = camera.read(obs)
                report = model.report()
                dry = (liquid.mesh.ComputeVisibility() == UsdGeom.Tokens.invisible
                       and len(liquid.mesh.GetPointsAttr().Get()) == 0
                       and len(liquid.mesh.GetFaceVertexCountsAttr().Get()) == 0)
                tip = obs["tip_local"]
                withdrawn = (tip[2] > SPEC.wall_inner_height_m + .001 or
                             (tip[0]**2 + tip[1]**2)**.5 > SPEC.inner_radius_m + .003)
                level = bool(obs["dish_supported"] and dish_is_level(obs))
                def check(rule, ok, why):
                    report["rules"].append({"rule":rule, "ok":bool(ok), "detail":"" if ok else why})
                    if not ok:
                        report["broken"].append(rule)
                        report["failures"].append({"rule":rule, "t":obs["t"], "detail":why})
                check("sequence", held == {"pipette","lid","dish"} and info["saw_lift_level"]
                      and not info["sequence_error"], info["sequence_error"] or "Required grasp or level lift missing")
                check("finish", ended == "finished" and level and withdrawn and not obs["suction"],
                      f"{ended}; required supported level dish, withdrawn tip, and suction off")
                check("media_visual", dry == (model.remaining_ml == 0),
                      "Measured remaining media and USD mesh disagree")
                report.update(variant=name, backend="Isaac Sim / PhysX / RTX Replicator",
                              passed=not report["broken"], ended=ended, final_dish_level=level,
                              final_dry_mesh=dry, before_frame_s=before_time)
                if args.policy is None:
                    targets = {"pass":set(), "spill":{"spill","transfer"},
                               "scrape":{"floor"}, "tip_contact":{"tool_contact"}}
                    success = set(report["broken"]) == targets[args.variant] and film.before is not None
                else:
                    success = report["passed"]
                label = "PASS" if report["passed"] else "FAIL  " + ", ".join(report["broken"])
                final_frame = film.frame(images, obs, "Final dish inspection", model.read(),
                                         before_after=True, verdict=label)
                film.send(final_frame, repeat=FPS*3)
                stem = name if success else name + "-unexpected"
                final_frame.save(args.out / (stem + "-final.jpg"))
                if film.before is not None:
                    film.before.save(args.out / (stem + "-before.png"))
                images[1].save(args.out / (stem + "-after.png"))
                (args.out / (stem + ".json")).write_text(json.dumps(report, indent=2) + "\n")
            finally:
                film.close()
            os.replace(output, args.out / (stem + ".mp4"))
    finally:
        camera.close()
        controller.close()
    print(f"{stem}: {report['measured']}  {report['broken']}", flush=True)
    return 0 if success else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/"isaac_aspiration")
    parser.add_argument("--variant", choices=("all", "smoke", *VARIANTS), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-cache", type=Path, help="Cache for the real cabinet model")
    parser.add_argument("--policy", type=Path, help="Trusted Python file defining act(obs)")
    args = parser.parse_args(argv)
    if args.variant == "smoke" and args.policy:
        parser.error("The smoke check exercises only the built-in robot and camera initialization.")
    args.out = args.out.resolve()
    if args.variant == "all" and not args.policy:
        args.out.mkdir(parents=True, exist_ok=True)
        for variant in VARIANTS:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--variant", variant,
                   "--seed", str(args.seed), "--out", str(args.out), "--device", args.device]
            if args.asset_cache:
                cmd.extend(["--asset-cache", str(args.asset_cache)])
            subprocess.run(cmd, check=True)
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            manifest = Path(tmp)/"clips.txt"
            manifest.write_text("".join(f"file '../{variant}.mp4'\n" for variant in VARIANTS))
            movie = Path(tmp)/"reel.mp4"
            subprocess.run([encoder(), "-v", "error", "-f", "concat", "-safe", "0", "-i",
                            str(manifest), "-c", "copy", "-movflags", "+faststart", str(movie)], check=True)
            os.replace(movie, args.out/"reel.mp4")
        return 0
    if args.variant == "smoke":
        faulthandler.dump_traceback_later(120, repeat=True)
        try:
            return run_kit(args)
        finally:
            faulthandler.cancel_dump_traceback_later()
    return run_kit(args)


def run_kit(args):
    print("[startup] Importing Isaac Lab and launching headless Kit", flush=True)
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_physx.physics import PhysxCfg
    config = SimulationCfg(dt=PHYSICS_DT, device=args.device, use_fabric=False,
                           enable_scene_query_support=True, physics=PhysxCfg())
    # Isaac Lab 3.0's minimal rendering experience only exposes Python modules
    # from enabled Kit extensions. The prims manifest depends on core.experimental.utils.
    kit_args = "--enable isaacsim.core.experimental.prims --enable isaacsim.storage.native --enable isaacsim.core.version"
    with launch_simulation(config, {"headless": True, "enable_cameras": True, "device": args.device,
                                    "kit_args": kit_args}):
        with startup_step("checking Isaac Sim version and required robot APIs"):
            from wetlab_arena.tasks.isaac_aspiration_control import check_kit_runtime
            check_kit_runtime()
        with startup_step("SimulationContext creation"):
            sim = SimulationContext(config)
        try:
            status = run_one(args, sim)
        finally:
            SimulationContext.clear_instance()
        if status:
            # Kit may terminate this process during context-manager teardown.
            # Set the result inside the block so a failed reference propagates.
            raise SystemExit(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
