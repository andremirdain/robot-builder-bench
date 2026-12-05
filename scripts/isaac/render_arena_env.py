"""RTX pictures of the Arena wet-lab environment as PhysX simulates it (labware settled under gravity).

usage: render_arena_env.py OUT_DIR
Builds pour_agar_plates (no robot, one environment), steps it idle for two seconds, then renders two
cameras. This is the simulated environment itself, not the dressed room stage of render_lab.py.
"""
import sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_in_simulator as T
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CAMERAS = {
    "bench": ((-0.42, -0.98, 1.56), (0.56, 0.02, 1.01), 40.0),
    "plates": ((0.22, 0.62, 1.20), (0.46, 0.12, 1.015), 70.0),
    "front": ((-0.35, 0.0, 1.45), (0.50, 0.0, 1.00), 28.0),
}


def body(app):
    try:
        import numpy as np
        import omni.usd, carb
        import omni.replicator.core as rep
        from PIL import Image
        from pxr import Gf, UsdGeom

        env, runtime = T.make_env(num_envs=1, embodiment="no_embodiment", protocol="six_plates")
        ended = None
        for step in range(30):
            _, _, terminated, truncated, _ = T.step_idle(env)
            if bool(terminated.any()) or bool(truncated.any()):
                ended = step
        sim = runtime.sim
        print(f"[arena-render] idle 2 s: ended early {ended}; lids seated {int(sim.lid_seated.sum())}/{sim.lid_seated.numel()}, dishes resting {int(sim.dish_resting.sum())}/{sim.dish_resting.numel()}, flask tilt {float(sim.flask_tilt.max()):.4f}", flush=True)
        stage = omni.usd.get_context().get_stage()
        origin = env.scene.env_origins[0].tolist()
        settings = carb.settings.get_settings()
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", 1)
        settings.set("/rtx/pathtracing/totalSpp", 64)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
        for name, (eye, target, focal) in CAMERAS.items():
            t0 = time.time()
            cam = UsdGeom.Camera.Define(stage, f"/World/rbb_cameras/{name}")
            cam.CreateFocalLengthAttr(focal); cam.CreateHorizontalApertureAttr(36.0); cam.CreateVerticalApertureAttr(20.25)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
            e = Gf.Vec3d(*[a + b for a, b in zip(eye, origin)]); t = Gf.Vec3d(*[a + b for a, b in zip(target, origin)])
            UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(e, t, Gf.Vec3d(0, 0, 1)).GetInverse())
            product = rep.create.render_product(str(cam.GetPath()), (1280, 720))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach([product])
            data = None
            for attempt in range(3):
                rep.orchestrator.step(rt_subframes=64, pause_timeline=False)
                data = np.asarray(rgb.get_data())
                if data.size and data[..., :3].std() > 1.0:
                    break
            if data is None or not data.size:
                print(f"[arena-render] {name}: no image data", flush=True)
                continue
            path = out / f"arena_env_{name}.png"
            Image.fromarray(data[..., :3].astype(np.uint8)).save(path)
            print(f"[arena-render] {path} mean {data[..., :3].mean():.1f} std {data[..., :3].std():.1f} in {time.time() - t0:.1f} s", flush=True)
            rgb.detach(); product.destroy()
        env.close()
        print("[arena-render] DONE", flush=True)
        return True
    except Exception:
        traceback.print_exc()
        return False

print("[arena-render] result", run_function_with_persistent_simulation_app(body, enable_cameras=True), flush=True)
