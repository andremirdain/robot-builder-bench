"""Reduced-order liquid in a tilted circular dish, with a native USD mesh.

The dish frame is centred on its internal floor and uses metres. Positive
rotation about +y lowers the +x edge. Gravity establishes a horizontal free
surface. At small volumes a receding, pinned contact line models dewetting.
The final near-floor uptake radius and meniscus height are model assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

from wetlab_arena.spec import ML, PetriDishSpec


DISH = PetriDishSpec()


def _volume(radius, slope, intercept):
    """Integral of max(0, intercept + slope*x) over a circle, in cubic metres."""
    gradient = abs(slope)
    delta = gradient * radius
    if intercept >= delta:
        return math.pi * radius**2 * intercept
    if intercept <= -delta:
        return 0.0
    u = -intercept / delta
    # Narrow wetted slivers near a vertical brim otherwise suffer cancellation
    # between almost equal cap-area and first-moment terms.
    width = 1.0-u
    if width < 1e-4:
        return (8*math.sqrt(2)/15) * gradient*radius**3 * width**2.5 * (1-3*width/28)
    chord = math.sqrt(max(0.0, 1.0 - u*u))
    area = radius**2 * (math.acos(u) - u*chord)
    moment = (2.0/3.0) * radius**3 * chord**3
    return max(0.0, intercept * area + gradient * moment)


@dataclass(frozen=True)
class Pool:
    radius: float
    center_x: float
    center_y: float
    slope_x: float
    slope_y: float
    intercept: float

    def depth(self, x, y):
        return self.intercept + self.slope_x*x + self.slope_y*y


def _pool(radius, wall_height, gradient, volume_ml, wet_direction, film):
    volume = volume_ml * ML
    sx, sy = gradient
    slope = math.hypot(sx, sy)
    if volume <= 0:
        return Pool(0, 0, 0, sx, sy, 0)
    # A level puddle recedes once its average film would be thinner than film.
    # Its circular support stays inside the dish and tangent to the last low edge.
    full_area = math.pi * radius**2
    r = radius * min(1.0, (volume / (full_area * film)) ** (1.0/3.0))
    # Near the spill angle the narrowing footprint must expand if its local
    # rim depth would exceed the lip. The brim-capacity limit was applied
    # before solving the surface, so the whole dish always suffices.
    if r < radius and _volume(r, slope, wall_height-slope*r) < volume:
        low, high = r, radius
        for _ in range(35):
            mid = (low+high)/2
            if _volume(mid, slope, wall_height-slope*mid) < volume:
                low = mid
            else:
                high = mid
        r = high
    cx, cy = (component * (radius-r) for component in wet_direction)
    offset = sx*cx + sy*cy
    average = volume / (math.pi*r*r)
    delta = abs(slope)*r
    if average >= delta:
        return Pool(r, cx, cy, sx, sy, average-offset)
    low, high = -delta, delta
    for _ in range(40):
        mid = (low+high)/2
        if _volume(r, slope, mid) < volume:
            low = mid
        else:
            high = mid
    return Pool(r, cx, cy, sx, sy, (low+high)/2 - offset)


def _intake_meets_pool(pool, point, mouth, bridge):
    """Check the wetted footprint against the aperture's effective intake disk."""
    x, y, z = point
    gradient = math.hypot(pool.slope_x, pool.slope_y)
    ux, uy = (pool.slope_x/gradient, pool.slope_y/gradient) if gradient else (1., 0.)
    rx, ry = x - pool.center_x, y - pool.center_y
    dx, dy = rx*ux + ry*uy, -rx*uy + ry*ux
    distance = math.hypot(dx,dy)
    if pool.radius <= 0 or distance >= pool.radius + mouth or z < -bridge:
        return False
    # Project onto the downhill axis. The two extrema and two intersection
    # points of the circular footprints suffice to find maximum local depth.
    if math.hypot(dx+mouth, dy) <= pool.radius:
        wet_x = dx+mouth
    elif math.hypot(pool.radius-dx,dy) <= mouth:
        wet_x = pool.radius
    else:
        along = (pool.radius**2 - mouth**2 + distance**2)/(2*distance)
        side = math.sqrt(max(0., pool.radius**2 - along**2))
        wet_x = along*dx/distance + side*abs(dy)/distance
    depth = pool.depth(pool.center_x,pool.center_y) + gradient*wet_x
    return depth > 0 and z <= depth + bridge


class Media:
    """Seeded liquid and contact monitor, advanced exclusively from observed poses."""

    pump_ml_s = 3.0
    intake_radius_m = 0.003
    meniscus_bridge_m = 0.0008
    dewet_depth_m = 0.00035
    tip_floor_band_m = 0.00030
    drag_limit_m = 0.0025
    spill_tolerance_ml = 0.02
    # Benchmark tolerances for the commanded 8-degree tilt and outer rim target.
    tilt_range_deg = (3., 15.)
    edge_projection_fraction = .82

    def __init__(self, seed=0, initial_ml=None, radius_m=DISH.inner_radius_m,
                 wall_height_m=DISH.wall_inner_height_m):
        self.seed = seed
        self.initial_ml = random.Random(seed).uniform(12,14) if initial_ml is None else float(initial_ml)
        if not all(math.isfinite(v) and v > 0 for v in (radius_m, wall_height_m)):
            raise ValueError("Dish dimensions must be finite and positive")
        if not math.isfinite(self.initial_ml) or self.initial_ml < 0:
            raise ValueError("Initial fill must be finite and nonnegative")
        self.radius_m, self.wall_height_m = radius_m, wall_height_m
        self.remaining_ml = self.initial_ml
        self.waste_ml = self.spilled_ml = self.time = self.tilt_deg = 0.
        self.drag_m = self.max_drag_m = 0.
        self.low_edge_ml = 0.
        self._pump_inside = False
        self._wet_direction = (0.,0.)
        self._up_z = 1.
        self._previous_contact = None
        self.contact_paths = []
        self.failures = {}
        self.pool = _pool(radius_m, wall_height_m, (0.,0.), self.initial_ml, self._wet_direction, self.dewet_depth_m)

    def _fail(self, rule, detail):
        self.failures.setdefault(rule, {"rule":rule, "t":round(self.time,5), "detail":detail})

    def _watch_contacts(self, tip, contacts, pipette_held, low_rim):
        x, y, z = tip
        r = math.hypot(x,y)
        names = set(contacts) if pipette_held else set()
        on_floor = pipette_held and ("floor" in names or "dish_floor" in names
                                     or (r <= self.radius_m and -0.002 <= z <= self.tip_floor_band_m))
        if on_floor:
            if self._previous_contact is None:
                self.contact_paths.append([])
            else:
                self.drag_m += math.dist((x,y), self._previous_contact)
            self._previous_contact = x,y
            path = self.contact_paths[-1]
            if not path or math.dist(path[-1],(x,y)) > 0.00005:
                path.append((x,y))
            self.max_drag_m = max(self.max_drag_m, self.drag_m)
            if r < self.edge_projection_fraction*self.radius_m or not low_rim:
                self._fail("floor","Working tip touched the floor outside the permitted rim region")
            elif self.drag_m >= self.drag_limit_m:
                self._fail("floor",f"Tip slid {self.drag_m*1000:.1f} mm along the floor")
        else:
            self._previous_contact = None
            self.drag_m = 0.
        foreign = names - {"floor","dish_floor","wall","dish_wall","media","liquid"}
        if names.intersection({"wall", "dish_wall"}) and not low_rim:
            foreign.add("dish wall away from the low rim")
        if foreign:
            self._fail("tool_contact","Working tip touched " + ", ".join(sorted(foreign)))

    def step(self, dt, tilt_deg, tip_local_xyz, suction, *, contacts=(), dish_held=True,
             pipette_held=True, lid_parked=True, dish_quat_wxyz=None):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not math.isfinite(tilt_deg):
            raise ValueError("Dish tilt must be finite")
        point = tuple(tip_local_xyz)
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise ValueError("Tip coordinates must be three finite values")
        if dish_quat_wxyz is None:
            angle = math.radians(tilt_deg)
            up_x, up_y, up_z = -math.sin(angle), 0., math.cos(angle)
        else:
            q = tuple(dish_quat_wxyz)
            if len(q) != 4 or not all(math.isfinite(v) for v in q) or math.hypot(*q) < 1e-9:
                raise ValueError("Dish orientation must be a finite nonzero WXYZ quaternion")
            length = math.hypot(*q)
            w,x,y,z = (v/length for v in q)
            # Third row of the local-to-world rotation matrix.
            up_x, up_y, up_z = 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
        self.time += dt
        self.tilt_deg = tilt_deg
        self._up_z = up_z
        if up_z > 1e-10:
            gradient = (-up_x/up_z, -up_y/up_z)
            slope = math.hypot(*gradient)
            if slope > math.tan(math.radians(.1)):
                self._wet_direction = tuple(g/slope for g in gradient)
            capacity = _volume(self.radius_m, slope, self.wall_height_m-slope*self.radius_m)/ML
        else:
            # An inverted open cylinder cannot retain a bulk liquid pool.
            gradient, capacity = (0.,0.), 0.
        # At brim capacity the free surface intersects the lowest rim point.
        escaped = max(0., self.remaining_ml-capacity)
        self.spilled_ml += escaped
        self.remaining_ml = min(self.remaining_ml, capacity)
        if self.spilled_ml > self.spill_tolerance_ml:
            self._fail("spill",f"{self.spilled_ml:.2f} mL crossed the dish rim")
        angle = math.degrees(math.atan2(math.hypot(up_x, up_y), up_z))
        downhill = sum(c * p for c, p in zip(self._wet_direction, point[:2]))
        in_low_region = downhill >= self.edge_projection_fraction * self.radius_m
        # A level circular dish has no distinguished low side.
        self._watch_contacts(point, contacts, pipette_held, angle < self.tilt_range_deg[0] or in_low_region)
        if suction and not (dish_held and pipette_held and lid_parked):
            self._fail("handling","Suction operated before the lid and both grasps were secured")
        inside = math.hypot(*point[:2]) <= self.radius_m and point[2] <= self.wall_height_m
        if self._pump_inside and suction and not inside:
            self._fail("withdrawal", "Tip left the dish with suction on")
        self._pump_inside = bool(suction and inside and pipette_held)
        self.pool = _pool(self.radius_m, self.wall_height_m, gradient, self.remaining_ml, self._wet_direction, self.dewet_depth_m)
        if (suction and pipette_held and math.hypot(*point[:2]) <= self.radius_m
                and _intake_meets_pool(self.pool, point, self.intake_radius_m, self.meniscus_bridge_m)):
            removed = min(self.remaining_ml, self.pump_ml_s*dt)
            self.remaining_ml -= removed
            self.waste_ml += removed
            if self.tilt_range_deg[0] <= angle <= self.tilt_range_deg[1] and in_low_region:
                self.low_edge_ml += removed
            else:
                self._fail("low_edge", "Media drawn outside the low rim region or the allowed tilt range")
            self.pool = _pool(self.radius_m,self.wall_height_m,gradient,self.remaining_ml,self._wet_direction,self.dewet_depth_m)
        return self.read()

    def surface_height_m(self):
        """World-vertical height above the dish origin, or None when dry."""
        if self.remaining_ml == 0:
            return None
        return self.pool.intercept * self._up_z

    def read(self):
        return {"initial_ml":self.initial_ml, "remaining_ml":self.remaining_ml,
                "waste_ml":self.waste_ml, "spilled_ml":self.spilled_ml, "low_edge_ml":self.low_edge_ml,
                "max_scrape_mm":1000*self.max_drag_m, "surface_height_m":self.surface_height_m()}

    def report(self):
        failed = dict(self.failures)
        if self.remaining_ml > 0 or self.waste_ml < self.initial_ml-self.spill_tolerance_ml:
            failed["transfer"] = {"rule":"transfer","t":self.time,
                                  "detail":f"{self.remaining_ml:.4f} mL remaining, {self.waste_ml:.4f} mL in waste"}
        checks = ("handling","floor","tool_contact","low_edge","withdrawal","spill","transfer")
        rules = [{"rule":key,"ok":key not in failed,"detail":failed.get(key,{}).get("detail","")}
                 for key in checks]
        return {"seed":self.seed,"passed":not failed,"rules":rules,"failures":list(failed.values()),
                "broken":list(failed),"measured":self.read(),"duration_s":self.time}

    def mesh(self, sides=96):
        """Closed native mesh in the dish floor frame: points, face counts, indices."""
        if self.remaining_ml == 0:
            return [], [], []
        if sides < 8:
            raise ValueError("At least eight segments are required for the dish footprint")
        pool = self.pool
        angle = math.atan2(pool.slope_y,pool.slope_x)
        ring = [(pool.center_x+pool.radius*math.cos(angle+math.tau*i/sides),
                 pool.center_y+pool.radius*math.sin(angle+math.tau*i/sides)) for i in range(sides)]
        wet = []
        for i, a in enumerate(ring):
            b = ring[(i+1)%sides]
            da,db = pool.depth(*a),pool.depth(*b)
            if da >= 0:
                wet.append(a)
            if (da > 0 and db < 0) or (da < 0 and db > 0):
                fraction = da/(da-db)
                wet.append((a[0]+fraction*(b[0]-a[0]), a[1]+fraction*(b[1]-a[1])))
        n = len(wet)
        if n < 3:
            return [], [], []
        points = [(x,y,max(0.,pool.depth(x,y))) for x,y in wet] + [(x,y,0.) for x,y in wet]
        counts = [n,n]
        indices = list(range(n)) + list(reversed(range(n,2*n)))
        for i in range(n):
            j = (i+1)%n
            counts.append(4)
            indices.extend((i,i+n,j+n,j))
        return points,counts,indices


class UsdMedia:
    """Native USD liquid mesh beneath the moving dish's internal-floor Xform."""

    def __init__(self, stage, path, model):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        self.Gf, self.Vt, self.tokens = Gf, Vt, UsdGeom.Tokens
        self.model = model
        self.mesh = UsdGeom.Mesh.Define(stage,path)
        self.mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.mesh.CreateDoubleSidedAttr(True)
        pink = Gf.Vec3f(.94, .105, .25)
        opacity = .82
        self.mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([pink])
        self.mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([opacity])
        look_path = self.mesh.GetPath().AppendChild("MediaMaterial")
        look = UsdShade.Material.Define(stage,look_path)
        shader = UsdShade.Shader.Define(stage,look_path.AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(pink)
        shader.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.22)
        shader.CreateInput("metallic",Sdf.ValueTypeNames.Float).Set(0.)
        shader.CreateOutput("surface",Sdf.ValueTypeNames.Token)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
        # Match the real-time MDL material context used by the surrounding
        # labware. Only the measured liquid mesh and recovered/spilled liquid
        # get this tint, so a drained dish retains its clear polystyrene.
        mdl = UsdShade.Shader.Define(stage, look_path.AppendChild("Mdl"))
        mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        mdl.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(pink)
        mdl.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(.13)
        mdl.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        mdl.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(opacity)
        mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
        look.CreateSurfaceOutput("mdl").ConnectToSource(mdl.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(look)
        self._state = None
        self.update()

    def update(self):
        state = self.model.pool
        if self._state == state:
            return
        points,counts,indices = self.model.mesh()
        self.mesh.GetPointsAttr().Set(self.Vt.Vec3fArray([self.Gf.Vec3f(*p) for p in points]))
        self.mesh.GetFaceVertexCountsAttr().Set(counts)
        self.mesh.GetFaceVertexIndicesAttr().Set(indices)
        self.mesh.GetVisibilityAttr().Set(self.tokens.inherited if points else self.tokens.invisible)
        bounds = ([min(axis) for axis in zip(*points)], [max(axis) for axis in zip(*points)]) if points else ((0.,0.,0.),(0.,0.,0.))
        self.mesh.GetExtentAttr().Set([self.Gf.Vec3f(*corner) for corner in bounds])
        self._state = state
