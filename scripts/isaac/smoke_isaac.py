"""Does Isaac Sim start headless and step PhysX on this machine? Drops a cube and prints how far it fell.

usage: python scripts/isaac/smoke_isaac.py
"""
import time
t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
print(f"[smoke] SimulationApp started in {time.time() - t0:.1f} s", flush=True)
import omni.usd
import omni.kit.app
from pxr import UsdGeom, UsdPhysics, Gf
stage = omni.usd.get_context().get_stage()
UsdGeom.Xform.Define(stage, "/World")
UsdPhysics.Scene.Define(stage, "/World/physics")
cube = UsdGeom.Cube.Define(stage, "/World/cube")
cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.0))
UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()); UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
import omni.timeline
timeline = omni.timeline.get_timeline_interface(); timeline.play()
for i in range(60):
    app.update()
z = UsdGeom.Xformable(cube.GetPrim()).ComputeLocalToWorldTransform(0).ExtractTranslation()[2]
print(f"[smoke] kit {omni.kit.app.get_app().get_build_version()} | cube z after 60 frames: {z:.3f} (started at 1.000)", flush=True)
timeline.stop()
print("[smoke] SMOKE OK", flush=True)
app.close()
