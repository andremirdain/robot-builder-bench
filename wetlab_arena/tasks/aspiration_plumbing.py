"""Update the USD vacuum line, waste flask contents and overflow from a measured episode."""
from __future__ import annotations

import math

from wetlab_arena.spec import ERLENMEYER_50
from wetlab_arena.assets.generate_usd import lathe


def waste_profile(ml):
    """Frustum fill height and top radius for the repo's 50 mL waste flask."""
    (base, rb), (shoulder, rs), _ = ERLENMEYER_50.inner_profile()
    low, high = base, shoulder
    for _ in range(34):
        height = (high + low) / 2
        radius = rb + (rs-rb) * (height-base) / (shoulder-base)
        volume = math.pi / 3 * (height-base) * (rb*rb + rb*radius + radius*radius)
        if volume * 1e6 < ml:
            low = height
        else:
            high = height
    height = (high + low) / 2
    radius = rb + (rs-rb) * (height-base) / (shoulder-base)
    return [(0,base), (.995*rb,base), (.995*radius,height), (0,height)]


class PlumbingVisuals:
    def __init__(self, stage, station, media_visual):
        from pxr import UsdGeom, UsdShade
        self.stage = stage
        self.origin = station.origin
        self.hose = UsdGeom.BasisCurves.Define(stage, "/World/AspirationVacuumLine")
        self.hose.CreateTypeAttr("linear")
        self.hose.CreateWidthsAttr([.005])
        self.hose.SetWidthsInterpolation("constant")
        self.hose.CreateDisplayColorAttr([(.13,.20,.21)])
        self._update_hose()
        self.hose.CreateCurveVertexCountsAttr([25])
        self.waste = UsdGeom.Mesh.Define(stage, "/World/Aspiration/Waste/MediaCollected")
        self.waste.CreateSubdivisionSchemeAttr("none")
        self.puddle = UsdGeom.Cylinder.Define(stage, "/World/AspirationSpill")
        self.puddle.CreateHeightAttr(.0006)
        self.spill_position = self.puddle.AddTranslateOp()
        self.spill_xy = None
        material = UsdShade.Material(stage.GetPrimAtPath(media_visual.mesh.GetPath().AppendChild("MediaMaterial")))
        for shape in (self.waste, self.puddle):
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        self.last_waste = None

    def _update_hose(self):
        from pxr import UsdGeom
        cache = UsdGeom.XformCache()
        def position(path):
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f"Missing vacuum connector {path}")
            return cache.GetLocalToWorldTransform(prim).ExtractTranslation()
        a = position("/World/Aspiration/Pipette/VacuumPort")
        b = position("/World/Aspiration/Waste/VacuumPort")
        # The hose bends above the work area; hose loads are outside the grasp model.
        from pxr import Gf
        a1 = a + Gf.Vec3d(0., .06, .10)
        b1 = b + Gf.Vec3d(0., .08, .18)
        pts = []
        for i in range(25):
            t = i / 24
            pts.append(tuple(a*(1-t)**3 + a1*(3*t*(1-t)**2) + b1*(3*t*t*(1-t)) + b*t**3))
        self.hose.GetPointsAttr().Set(pts)

    def update(self, obs, model):
        self._update_hose()
        if self.last_waste != model.waste_ml:
            self.last_waste = model.waste_ml
            if model.waste_ml > 0:
                points, counts, indices = lathe(waste_profile(model.waste_ml), 48)
                self.waste.GetPointsAttr().Set(points)
                self.waste.GetFaceVertexCountsAttr().Set(counts)
                self.waste.GetFaceVertexIndicesAttr().Set(indices)
                self.waste.MakeVisible()
            else:
                self.waste.MakeInvisible()
        if model.spilled_ml > 0:
            if self.spill_xy is None:
                sign = 1 if obs["dish_tilt_deg"] >= 0 else -1
                self.spill_xy = (self.origin[0] + obs["dish_pos"][0] + sign * model.radius_m,
                                 self.origin[1] + obs["dish_pos"][1])
            self.spill_position.Set((*self.spill_xy, self.origin[2]+.0004))
            self.puddle.GetRadiusAttr().Set(math.sqrt(model.spilled_ml*1e-6/(math.pi*.0006)))
            self.puddle.MakeVisible()
        else:
            self.puddle.MakeInvisible()
