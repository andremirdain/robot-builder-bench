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
import math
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
EXPECTED_RULES = {"pass": set(), "scrape": {"floor"}, "spill": {"spill", "transfer"},
                  "tip_contact": {"tool_contact"}}
PHYSICS_DT = 0.005
CONTROL_DT = 4 * PHYSICS_DT
FPS = 25
# Deck-relative metres, +Y toward the back of the cabinet.
FULL_FRAME_SIZE = (1920, 1080)
FIXED_VIEWS = {
    "front": {"eye_deck_m": (0., -1.05, .88), "look_at_deck_m": (0., .025, .44),
              "focal_length_mm": 22.},
    # Front-left of the working area, behind the sash, with the pipette rack and lid in frame.
    "inside": {"eye_deck_m": (-.08, -.275, .46), "look_at_deck_m": (.015, .025, .16),
               "focal_length_mm": 16.},
}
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
    def __init__(self, stage, station, sim, view="benchmark"):
        import carb.eventdispatcher
        import carb.settings
        import omni.graph.core as og
        import omni.replicator.core as rep
        import omni.syntheticdata._syntheticdata as syntheticdata
        import omni.usd
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
        from pxr import Gf, UsdGeom
        self.sim = sim
        self.pump = ensure_isaac_rtx_render_update
        self.products = []
        self.sensors = []
        self.station = station
        # A view through the closed lid, media and dish crosses several interfaces.
        settings = carb.settings.get_settings()
        settings.set_int("/rtx/rtpt/maxBounces", 8)
        settings.set_int("/rtx/rtpt/maxSpecularAndTransmissionBounces", 8)
        settings.set_bool("/rtx/pathtracing/fractionalCutoutOpacity", True)
        if view == "front":
            # The operator sees the cabinet through the vendor CAD's clear sash.
            settings.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
        self.frame_counts = {}
        self.warmed = False
        self.detail_pose = None
        fixed = FIXED_VIEWS.get(view)
        if fixed is None:
            cameras = (("Workcell", 10., (768, 480)), ("Dish", 48., (512, 480)))
        else:
            cameras = ((view.capitalize(), fixed["focal_length_mm"], FULL_FRAME_SIZE),)
        self.sizes = [size for _, _, size in cameras]
        for name, focal, size in cameras:
            camera = UsdGeom.Camera.Define(stage, f"/World/AspirationCameras/{name}")
            camera.CreateHorizontalApertureAttr(36.)
            camera.CreateVerticalApertureAttr(36. * size[1]/size[0])
            camera.CreateFocalLengthAttr(focal)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 24.))
            op = camera.AddTransformOp()
            if fixed is not None:
                self.aim(op, station.world(fixed["eye_deck_m"]), station.world(fixed["look_at_deck_m"]))
            elif name == "Workcell":
                # Mount the wide camera 40 mm below the cabinet ceiling, inside the sash.
                self.aim(op, station.world((0., -.18, 1.09)), station.world((0., .08, .25)))
            else:
                self.detail_pose = op
            with startup_step(f"{name} RTX render product and RGB annotator"):
                product = rep.create.render_product(str(camera.GetPath()), size)
                sensor = rep.AnnotatorRegistry.get_annotator("rgb")
                sensor.attach([product])
            self.products.append(product)
            self.sensors.append(sensor)
            self.frame_counts[str(product.path)] = 0
        # Kit's NEW_FRAME event names the render product that actually finished.
        # Identical pixels at a stationary pose can still be a fresh exposure.
        self.syntheticdata = syntheticdata.acquire_syntheticdata_interface()
        self.graphs = og.Controller()
        self.pipeline = self.graphs.graph("/Render/PostProcess/SDGPipeline")
        self.events = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.usd.get_context().stage_rendering_event_name(
                omni.usd.StageRenderingEventType.NEW_FRAME, True),
            on_event=self._on_frame, observer_name="AspirationCameraPair.new_frame")

    def _on_frame(self, event):
        path, *_ = self.syntheticdata.parse_rendered_simulation_event(
            event["product_path_handle"], event["results"])
        path = str(path)
        if path in self.frame_counts:
            self.frame_counts[path] += 1

    @staticmethod
    def aim(op, position, target):
        from pxr import Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        op.Set(view.GetInverse())

    def read(self, obs, *, focus='dish'):
        import numpy as np
        from PIL import Image
        if self.detail_pose is not None:
            centre = self.station.world(obs[focus + "_pos"])
            self.aim(self.detail_pose, (centre[0] + .025, centre[1] - .118, centre[2] + .135), centre)
        before = dict(self.frame_counts)
        minimum = 1 if self.warmed else 4
        # Isaac Lab's headless RTX pump disables Kit-driven physics while it
        # flushes scene transforms and renders. Both cameras share one update.
        for _ in range(24):
            self.sim.render()
            self.pump(force=True)
            if any(self.frame_counts[path] < count + minimum for path, count in before.items()):
                continue
            self.graphs.evaluate_sync(graph_id=self.pipeline)
            frames = [np.asarray(sensor.get_data()) for sensor in self.sensors]
            if all(f.ndim == 3 and f.shape[:2] == (height, width) and f.shape[2] >= 3
                   and f[::8, ::8, :3].std(axis=(0, 1)).max() > 1
                   for f, (width, height) in zip(frames, self.sizes)):
                self.warmed = True
                return [Image.fromarray(f[..., :3].astype("uint8")) for f in frames]
        raise RuntimeError(f"RTX camera capture failed at {obs['t']:.3f}s. "
                           f"Completed frames before {before}, after {self.frame_counts}.")

    def close(self):
        self.events = None
        for sensor, product in zip(self.sensors, self.products):
            sensor.detach([product.path])
            product.destroy()


class Film:
    def __init__(self, path, variant, view="benchmark"):
        self.full_frame = view in FIXED_VIEWS
        self.before = None
        width, height = FULL_FRAME_SIZE if self.full_frame else (1280, 600)
        self.proc = subprocess.Popen([encoder(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        if self.full_frame:
            return
        from PIL import ImageFont
        try:
            self.font = ImageFont.truetype("DejaVuSans.ttf", 23)
        except OSError:
            try:
                self.font = ImageFont.load_default(size=23)
            except TypeError:
                # Older Pillow versions do not bundle a scalable default font.
                from matplotlib import get_data_path
                self.font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 23)
        self.title = {"pass": "Reference attempt", "scrape": "Floor scrape", "spill": "Spill",
                      "tip_contact": "Parked lid contact", "policy": "External policy"}[variant]

    def frame(self, images, obs, phase, summary, *, before_after=False, verdict=None):
        if self.full_frame:
            return images[0]
        from PIL import Image, ImageDraw, ImageOps
        frame = Image.new("RGB", (1280, 600), (15, 25, 33))
        if before_after and self.before is not None:
            for index, view in enumerate([self.before, images[1]]):
                frame.paste(ImageOps.contain(view, (640, 480)), (index * 640 + 64, 45))
            header = "Before aspiration"
        else:
            frame.paste(images[0], (0, 45))
            frame.paste(images[1], (768, 45))
            header = f"Isaac Sim  |  Glass pipette aspiration  |  {self.title}"
        draw = ImageDraw.Draw(frame)
        draw.text((18, 8), header, font=self.font, fill="white")
        if before_after and self.before is not None:
            final_heading = "After return to level" if obs["dish_supported"] and dish_is_level(obs) else "Final pose"
            draw.text((658, 8), final_heading, font=self.font, fill="white")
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
        camera = CameraPair(stage, station, sim, args.view)
        try:
            with startup_step("first robot control step"):
                obs = controller.step({}, dt=CONTROL_DT)
            plumbing.update(obs, model)
            with startup_step("first RTX frame capture"):
                images = camera.read(obs)
            import numpy as np
            after = controller.observe()
            for key in ("dish_pos", "lid_pos", "pipette_pos", "tip_pos"):
                if not np.allclose(after[key], obs[key], rtol=0., atol=1e-5):
                    raise RuntimeError(f"Camera capture moved {key} from {obs[key]} to {after[key]}")
            for side in ("left", "right"):
                if not np.allclose(after["arm_q"][side], obs["arm_q"][side], rtol=0., atol=1e-5):
                    raise RuntimeError(f"Camera capture advanced the {side} arm's measured joints")
            names = (args.view,) if args.view in FIXED_VIEWS else ("workcell", "dish")
            for shot, image in zip(names, images):
                image.save(args.out / f"smoke-{shot}.png")
            print(f"Captured Isaac RTX view {args.view} after a dual-arm PhysX control step.", flush=True)
        finally:
            camera.close()
            controller.close()
        return 0
    policy = load_policy(args.policy, args.variant)
    if args.policy is None:
        policy.tip_speed_scale = args.tip_speed_scale
        policy.reference_profile = args.reference_profile
    if callable(getattr(policy, "reset", None)):
        policy.reset({"seed": args.seed, "physics_dt_s": PHYSICS_DT, "control_dt_s": CONTROL_DT,
                      "radius_m": SPEC.inner_radius_m, "initial_ml": model.initial_ml})
    name = args.variant if args.policy is None else "policy"
    camera = None if args.physics_check else CameraPair(stage, station, sim, args.view)
    held = set()
    phase = "Starting pose"
    phases = []
    first_rule_observations = {}
    suction_readings = {"samples": 0, "min_tip_height_m": None, "max_tip_height_m": None,
                       "samples_in_floor_band": 0, "samples_with_floor_contact": 0}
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
        if sample["suction"]:
            height = sample["tip_local"][2]
            if suction_readings["samples"] == 0:
                suction_readings["min_tip_height_m"] = suction_readings["max_tip_height_m"] = height
            suction_readings["samples"] += 1
            suction_readings["min_tip_height_m"] = min(height, suction_readings["min_tip_height_m"])
            suction_readings["max_tip_height_m"] = max(height, suction_readings["max_tip_height_m"])
            suction_readings["samples_in_floor_band"] += int(
                -.002 <= height <= model.tip_floor_band_m
                and math.hypot(*sample["tip_local"][:2]) <= model.radius_m)
            suction_readings["samples_with_floor_contact"] += int("floor" in sample["tip_contacts"])
        for rule in model.failures.keys() - first_rule_observations.keys():
            first_rule_observations[rule] = {
                "phase": phase, "t": sample["t"], "tip_local_m": sample["tip_local"],
                "tip_pos_deck_m": sample["tip_pos"], "dish_pos_deck_m": sample["dish_pos"],
                "lid_pos_deck_m": sample["lid_pos"], "pipette_pos_deck_m": sample["pipette_pos"],
                "tip_contacts": sample["tip_contacts"], "contact_details": sample.get("tip_contact_details", []),
                "dish_tilt_deg": sample["dish_tilt_deg"],
                "suction": sample["suction"], "remaining_ml": model.remaining_ml,
                "scrape_mm": model.max_drag_m * 1000}

    success = False
    ended = "time limit"
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            output = Path(scratch)/"episode.mp4"
            film = Film(output, name, args.view) if camera is not None else None
            try:
                for tick in range(round(120/CONTROL_DT)+1):
                    if tick % 2 == 0:
                        before_eligible = (before_time is None and obs["lid_parked"] and obs["dish_supported"]
                                           and model.waste_ml == 0 and model.spilled_ml == 0)
                        if before_eligible:
                            before_time = obs["t"]
                        if film is not None:
                            liquid.update()
                            plumbing.update(obs, model)
                            lid_closeup = phase in ("Approach parked lid", "Touch parked lid", "Withdraw from lid")
                            images = camera.read(obs, focus='lid' if lid_closeup else 'dish')
                            if before_eligible:
                                film.before = images[-1].copy()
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
                        phases.append({"t": obs["t"], "phase": phase})
                        print(f"[{name}] {obs['t']:.2f}s  {phase}", flush=True)
                    try:
                        obs = controller.step(action, dt=CONTROL_DT, on_substep=measure)
                    except Exception as exc:
                        ended = f"physics step error: {type(exc).__name__}: {exc}"
                        break
                    obs["liquid"] = model.read()
                # Observe stability after withdrawal. Continue the last commanded
                # targets, so a dropped or unstable plate cannot pass instantly.
                if ended == "finished":
                    for _ in range(25):
                        obs = controller.step({}, dt=CONTROL_DT, on_substep=measure)
                        obs["liquid"] = model.read()
                liquid.update()
                plumbing.update(obs, model)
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
                report.update(variant=name, backend="Isaac Sim / PhysX" if film is None else "Isaac Sim / PhysX / RTX Replicator",
                              passed=not report["broken"], ended=ended, final_dish_level=level,
                              final_dry_mesh=dry, before_frame_s=before_time if film is not None else None,
                              open_level_inspection_s=before_time, phases=phases,
                              suction_readings=suction_readings, first_rule_observations=first_rule_observations)
                if film is not None:
                    report["view"] = args.view
                    if args.view in FIXED_VIEWS:
                        report["camera"] = {"prim": f"/World/AspirationCameras/{args.view.capitalize()}",
                                            "resolution": FULL_FRAME_SIZE, **FIXED_VIEWS[args.view]}
                if args.policy is None:
                    report["tip_speed_scale"] = args.tip_speed_scale
                    report["reference_profile"] = args.reference_profile
                    success = (ended == "finished" and set(report["broken"]) == EXPECTED_RULES[args.variant]
                               and before_time is not None)
                else:
                    success = report["passed"]
                suffix = f"-{args.view}" if args.view in FIXED_VIEWS else ""
                stem = name + suffix + ("" if success else "-unexpected")
                if not success:
                    report["diagnostics"] = {"phase": phase, "last_complete_observation": obs}
                    try:
                        report["diagnostics"]["arms"] = controller.diagnostics()
                    except RuntimeError as exc:
                        report["diagnostics"]["arm_readback_error"] = str(exc)
                if film is None:
                    stem = f"{name}-physics"
                    if args.reference_profile != "nominal":
                        stem += "-" + args.reference_profile
                    if args.tip_speed_scale < 1:
                        stem += "-slow"
                else:
                    images = camera.read(obs)
                    label = "PASS" if report["passed"] else "FAIL  " + ", ".join(report["broken"])
                    final_frame = film.frame(images, obs, "Final dish inspection", model.read(),
                                             before_after=True, verdict=label)
                    film.send(final_frame, repeat=FPS*3)
                    final_frame.save(args.out / (stem + "-final.jpg"))
                    if film.before is not None:
                        film.before.save(args.out / (stem + "-before.png"))
                    images[-1].save(args.out / (stem + "-after.png"))
                report["matched_expected_outcome"] = bool(success)
                (args.out / (stem + ".json")).write_text(
                    json.dumps(report, indent=2, default=lambda scalar: scalar.item()) + "\n")
            finally:
                if film is not None:
                    film.close()
            if film is not None:
                os.replace(output, args.out / (stem + ".mp4"))
    finally:
        if camera is not None:
            camera.close()
        controller.close()
    print(f"{stem}: {report['measured']}  {report['broken']}", flush=True)
    if not success:
        print(f"[{name}] Last phase {phase} at {obs['t']:.3f}s, {ended}. "
              f"Diagnostics in {args.out / (stem + '.json')}", flush=True)
    return 0 if success else 1


def join_clips(out, view="benchmark"):
    """Assemble four scored episodes recorded with the same seed and view."""
    seeds = set()
    suffix = f"-{view}" if view in FIXED_VIEWS else ""
    for variant in VARIANTS:
        clip = out / f"{variant}{suffix}.mp4"
        score = json.loads((out / f"{variant}{suffix}.json").read_text())
        if (score.get("view", "benchmark") != view or score["variant"] != variant
                or set(score["broken"]) != EXPECTED_RULES[variant]
                or score["passed"] != (variant == "pass") or score["ended"] != "finished"
                or score.get("before_frame_s") is None or not clip.is_file() or not clip.stat().st_size):
            raise ValueError(f"{variant} has no complete clip with the expected measured outcome")
        seeds.add(score["seed"])
    if len(seeds) != 1:
        raise ValueError("Reel episodes have different seeds")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        manifest = Path(tmp)/"clips.txt"
        manifest.write_text("".join(f"file '../{variant}{suffix}.mp4'\n" for variant in VARIANTS))
        movie = Path(tmp)/"reel.mp4"
        subprocess.run([encoder(), "-v", "error", "-f", "concat", "-safe", "0", "-i",
                        str(manifest), "-map", "0:v:0", "-c", "copy", "-movflags", "+faststart",
                        str(movie)], check=True)
        os.replace(movie, out/f"reel{suffix}.mp4")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/"isaac_aspiration")
    parser.add_argument("--variant", choices=("all", "smoke", *VARIANTS), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tip-speed-scale", type=float, default=1.,
                        help="Scale the reference controller's fine pipette motions (0.1 to 1)")
    parser.add_argument("--reference-profile", choices=("nominal", "settled-rim"), default="nominal",
                        help="Select a scripted pipette approach; all profiles use the same physical grading")
    parser.add_argument("--view", choices=("benchmark", *FIXED_VIEWS), default="benchmark",
                        help="Film the scored split view, the operator outside the sash, or the interior of the cabinet")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-cache", type=Path, help="Cache for the real cabinet model")
    parser.add_argument("--policy", type=Path, help="Trusted Python file defining act(obs)")
    parser.add_argument("--physics-check", action="store_true",
                        help="Run the same control loop and grade without taking camera frames or encoding video")
    parser.add_argument("--assemble-existing", action="store_true",
                        help="Join four recorded and scored MP4s already in --out, without starting Kit")
    args = parser.parse_args(argv)
    if not 0.1 <= args.tip_speed_scale <= 1 or (args.policy and args.tip_speed_scale != 1):
        parser.error("--tip-speed-scale must be 0.1 to 1 and applies only to the scripted reference")
    if (args.policy or args.variant == "smoke") and args.reference_profile != "nominal":
        parser.error("--reference-profile applies only to a scripted task episode")
    if args.variant == "smoke" and (args.policy or args.physics_check):
        parser.error("The smoke check exercises only the built-in robot and camera initialization.")
    args.out = args.out.resolve()
    if args.assemble_existing:
        if args.policy or args.physics_check or args.variant != "all":
            parser.error("--assemble-existing requires the four recorded reference variants")
        join_clips(args.out, args.view)
        return 0
    if args.variant == "all" and not args.policy:
        args.out.mkdir(parents=True, exist_ok=True)
        for variant in VARIANTS:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--variant", variant,
                   "--seed", str(args.seed), "--out", str(args.out), "--device", args.device,
                   "--tip-speed-scale", str(args.tip_speed_scale), "--reference-profile", args.reference_profile,
                   "--view", args.view]
            if args.asset_cache:
                cmd.extend(["--asset-cache", str(args.asset_cache)])
            if args.physics_check:
                cmd.append("--physics-check")
            subprocess.run(cmd, check=True)
        if not args.physics_check:
            join_clips(args.out, args.view)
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
    # Use the same synchronous Hydra settings as NVIDIA's 6.2 zero-delay experience.
    kit_args = ("--enable isaacsim.core.experimental.prims --enable isaacsim.storage.native "
                "--enable isaacsim.core.version --/app/hydraEngine/waitIdle=true "
                "--/app/updateOrder/checkForHydraRenderComplete=1000")
    with launch_simulation(config, {"headless": True, "enable_cameras": not args.physics_check, "device": args.device,
                                    "kit_args": kit_args}):
        with startup_step("checking Isaac Sim version and required robot APIs"):
            from wetlab_arena.tasks.isaac_aspiration_control import check_kit_runtime
            check_kit_runtime(cameras=not args.physics_check)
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
