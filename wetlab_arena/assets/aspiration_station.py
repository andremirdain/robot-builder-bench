"""Physical aspiration workcell for Isaac Sim. Station coordinates are metres, Z up.

The dish and lid reference the repository's existing Petri dish and lid meshes.
The pipette is a dimensioned CAD reconstruction of a 150 mm Jaytec glass
Pasteur pipette (not vendor CAD); the grip sleeve and supports are fixtures.
The original CC0 cabinet assembly ships as a GLB and is converted once; see
aspiration_cabinet.py. NVIDIA room furnishings remain URL references.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import time

from wetlab_arena.assets.generate_usd import USD_DIR, _cylinder_collider, _frustum_collider, _ring_colliders
from wetlab_arena.assets.usd_builder import Surface, box, fmt, lathe, material_usd, mesh_usd, transformed
from wetlab_arena.spec import PetriDishSpec

ROOT = "/World/Aspiration"
DISH, LID, PIPETTE = (ROOT + "/" + name for name in ("Dish", "Lid", "Pipette"))
PIPETTE_DRAWING = "https://jaytecglass.co.uk/wp-content/uploads/2022/02/JaytecCatalogue2022_eM.pdf#page=38"
PIPETTE_WALL = "https://poulten-graf.de/wp-content/uploads/VOLAC-Pasteur-Pipettes-EN-2022.pdf"
# Distance from the distal opening to the sleeve that the Panda jaws grip.
TIP_OFFSET = .125
DISH_GRIP = (-.074, 0., .0065)
LID_GRIP = (.056, 0., .004)
SPEC = PetriDishSpec()

# The clear vessel and pipette have no bulk colour. Their actual inner and
# outer interfaces supply the Fresnel highlights and refraction under RTX.
GLASS = Surface("Glass", (1., 1., 1.), roughness=.035, opacity=.12, glass=True, ior=1.52)
POLYSTYRENE = Surface("Polystyrene", (1., 1., 1.), roughness=.025, opacity=.10, glass=True, ior=1.59)
STEEL = Surface("Steel", (.60, .65, .67), roughness=.26, metallic=.94)
POLYMER = Surface("PEEK", (.70, .43, .17), roughness=.36)
RUBBER = Surface("Silicone", (.13, .16, .17), roughness=.68)


@dataclass(frozen=True)
class StationLayout:
    origin: tuple = (0., 0., .860)  # measured stainless surface above the CAD's feet
    dish_home: tuple = (0., 0., .010)
    lid_rest: tuple = (.165, .080, .016)
    pipette_rack: tuple = (.160, -.140, .140)

    def world(self, pos):
        return tuple(a + b for a, b in zip(self.origin, pos))

    @classmethod
    def seeded(cls, seed):
        rng = random.Random(seed)
        return cls(dish_home=(rng.uniform(-.002, .002), rng.uniform(-.002, .002), .010))


def _layer(root, contents, materials, rigid=False):
    physics = ' (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])' if rigid else ""
    return f'''#usda 1.0
(
    defaultPrim = "{root}"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)
def Xform "{root}"{physics}
{{
    def Scope "Looks"
    {{{"".join(material_usd(m, "/"+root+"/Looks") for m in materials)}
    }}
{contents}
}}
'''


def _marker(name, offset):
    return f'''    def Xform "{name}"
    {{
        double3 xformOp:translate = {fmt(offset)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
'''


def _machined(name, data, material, root, collides=False):
    mesh = mesh_usd(name, data, "/" + root + "/Looks/" + material.name)
    if collides:
        mesh = mesh.replace('"MaterialBindingAPI"', '"MaterialBindingAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"', 1)
        mesh = mesh.replace('uniform token subdivisionScheme', 'uniform token physics:approximation = "convexHull"\n        uniform token subdivisionScheme', 1)
    return mesh + "\n"


def _collision_cyl(name, radius, bottom, top):
    # Tool has an explicit mass and inertia. Collision geometries carry no
    # visual purpose: RTX renders the hollow glass solid and grip below.
    return _cylinder_collider(name, radius, bottom, top).replace('rel material:binding:physics = </{ROOT}/Looks/Contact>',
                                                               'uniform token purpose = "guide"')


def pipette_usda():
    root = "Pipette"
    # Jaytec short form: 150 mm overall, 7 mm barrel OD, 60 mm drawn stem;
    # 1.5 mm distal OD. Transition curvature and a 0.55 mm barrel wall are
    # reconstructions. The section closes along its inner surface; BOTH ends
    # remain open and the RTX glass shader has a solid dielectric to trace.
    outer_mm = [(.75,0),(.75,1),(.77,28),(.82,49),(1.00,56),
                (1.48,58),(2.48,60),(3.10,62),(3.45,64),(3.50,66),
                (3.50,146),(3.54,149.5),(3.49,150)]
    inner_mm = [(2.94,150),(2.95,146),(2.95,66),(2.88,64),(2.53,62),
                (1.91,60),(1.00,58),(.57,56),(.50,49),(.48,28),(.48,1),(.48,0)]
    section = [(r*.001,z*.001-TIP_OFFSET) for r,z in outer_mm+inner_mm]
    shaft = _machined("HollowGlass", lathe(section, 48), GLASS, root)
    # A purpose-designed lift collar surrounds the cylindrical glass barrel.
    collar = [(.00355,-.011),(.009,-.011),(.010,-.010),(.010,.009),(.009,.011),(.00355,.011)]
    sleeve = _machined("GraspSleeve", lathe(collar, 48), POLYMER, root)
    detail = []
    for i, z in enumerate((-.008, -.006, .005, .007)):
        ring = [(.0099,z),(.01025,z),(.01025,z+.00055),(.0099,z+.00055)]
        detail.append(_machined(f"CollarGripRing{i}", lathe(ring, 48), RUBBER, root))
    proximal = .150 - TIP_OFFSET
    # A capped ferrule and side outlet lead the hose toward the waste flask,
    # clear of the Panda palm above the sleeve. Only the collar position and
    # vacuum adapter depend on the robot; the Jaytec glass retains its length.
    ferrule = [(.00355,proximal-.006),(.0043,proximal-.006),(.0048,proximal-.005),
               (.0048,proximal+.005),(0,proximal+.005),(0,proximal+.004),
               (.00355,proximal+.004)]
    detail.append(_machined("VacuumFerrule", lathe(ferrule, 48), STEEL, root))
    outlet_z = proximal + .002
    outlet_length = .040
    outlet = [(.0023,.0025),(.0023,.032),(.0027,.033),(.0023,.034),
              (.0023,.036),(.0027,.037),(.0023,outlet_length),
              (.0015,outlet_length),(.0015,.0025)]
    barb = transformed(lathe(outlet,32), (0,0,outlet_z), yaw_deg=180., axis="X")
    detail.append(_machined("VacuumSideOutlet", barb, STEEL, root))
    collision = ''.join([
        _collision_cyl("DistalGlassContact", .00075, -TIP_OFFSET, .058-TIP_OFFSET),
        _frustum_collider("GlassShoulderContact", .00085, .0035, .058-TIP_OFFSET, .064-TIP_OFFSET).replace(
            'rel material:binding:physics = </{ROOT}/Looks/Contact>', 'uniform token purpose = "guide"'),
        _collision_cyl("BarrelContact", .0035, .064-TIP_OFFSET, proximal),
        _collision_cyl("SleeveContact", .010, -.011, .011),
        _collision_cyl("FerruleContact", .0048, proximal-.006, proximal+.005),
        _machined("OutletContact", transformed(lathe([(0,.0025),(.0027,.0025),
                   (.0027,outlet_length),(0,outlet_length)],12),
                   (0,0,outlet_z),yaw_deg=180.,axis="X"), STEEL, root, True).replace(
                   'uniform token subdivisionScheme', 'uniform token purpose = "guide"\n        uniform token subdivisionScheme', 1),
    ])
    # Integrate the glass, polymer, silicone and steel meshes by density, then
    # normalize to the model's 12 g assembly mass. The side outlet shifts the
    # principal frame slightly toward the waste side.
    body = f'''    float physics:mass = 0.012
    point3f physics:centerOfMass = (-0.0040031, 0, 0.0059869)
    float3 physics:diagonalInertia = (0.0000061451, 0.0000070510, 0.0000012910)
    quatf physics:principalAxes = (0.9942563, 0, -0.1070252, 0)
    custom string provenance:glass = "Original CAD reconstruction of Jaytec PP-150-S100. The glass shoulder curvature is inferred from the catalogue drawing."
    custom string provenance:source = "{PIPETTE_DRAWING}"
    custom string provenance:wallThicknessReference = "{PIPETTE_WALL}"
{shaft}{sleeve}{"".join(detail)}{_marker("Grip",(0,0,0))}{_marker("Tip",(0,0,-TIP_OFFSET))}{_marker("VacuumPort",(-outlet_length,0,outlet_z))}
    def Scope "Collision"
    {{{collision}
    }}
'''
    return _layer(root, body, [GLASS, POLYMER, RUBBER, STEEL], rigid=True)


def fixture_usda(kind):
    # Fixture origins coincide with the supported object's body origin. Their
    # upper surfaces support an EXTERIOR point; the glass aperture stays free.
    geoms = []
    def block(name, lo, hi, material, bevel=.0006):
        geoms.append(_machined(name, box(lo,hi,bevel), material, kind, True))
    if kind == "PipetteRack":
        # The grasp sleeve is picked from two prongs. The stem hangs vertically
        # through the open front; each prong is its own convex contact object.
        block("Mount",(-.023,-.023,-.140),(.023,.027,-.135),STEEL)
        block("Back",(-.015,.016,-.135),(.015,.023,-.014),STEEL)
        for i,x in enumerate((-.0074,.0074)):
            block(f"Support{i}", (x-.0016,-.003,-.015), (x+.0016,.020,-.011), POLYMER)
    else:
        radius = .0449 if kind == "LidRest" else .031
        pad_r = .003 if kind == "LidRest" else .004
        bottom = -.016 if kind == "LidRest" else -.010
        for i, ang in enumerate((35,155,270)):
            x = radius * math.cos(math.radians(ang))
            y = radius * math.sin(math.radians(ang))
            # Three independent pads keep the underside clear for side grips.
            profile = [(0,bottom),(pad_r+.002,bottom),(pad_r+.002,bottom+.002),
                       (pad_r,bottom+.003),(pad_r,-.0004),(pad_r-.0004,0),(0,0)]
            geoms.append(_machined(f"Pad{i}", transformed(lathe(profile,32),(x,y,0)), RUBBER, kind, True))
    return _layer(kind,"".join(geoms),[STEEL, POLYMER, RUBBER])


def write_local_assets(out=USD_DIR):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assets = {"aspiration_pipette.usda": pipette_usda()}
    for name, file in [("LidRest","aspiration_lid_rest.usda"),("DishRest","aspiration_dish_rest.usda"),
                       ("PipetteRack","aspiration_rack.usda")]:
        assets[file] = fixture_usda(name)
    # Separate overrides on referenced layers preserve the original agar task.
    # The borrowed 24-segment collider ring is rebuilt at the actual wall
    # thickness, and the floor uses the optical interior floor dimension.
    for name, file, grip in [("Dish","dish_base",DISH_GRIP),("Lid","dish_lid",LID_GRIP)]:
        tab_x = grip[0]
        extra = _marker("Grip",grip)
        lo, hi = sorted((tab_x+(.008 if tab_x>0 else -.008), .042*(1 if tab_x>0 else -1)))
        tab_mesh=box((lo,-.008,grip[2]-.0025),(hi,.008,grip[2]+.0025),.0007)
        extra += _machined("RobotPinchTab",tab_mesh,POLYMER,name,True)
        if name=="Dish":
            extra += _marker("Floor",(0,0,SPEC.base_floor_m))
            extra += '    over "agar" (active = false) {}\n    over "collision" (active = false) {}\n'
            floor = _cylinder_collider("floor", SPEC.base_outer_radius_m,0,SPEC.base_floor_m)
            walls = _ring_colliders("wall", SPEC.inner_radius_m, SPEC.base_outer_radius_m,
                                    SPEC.base_floor_m, SPEC.base_height_m)
            extra += ('    def Xform "AspirationContacts"\n    {\n        uniform token purpose = "guide"\n'
                      + (floor+walls).replace('/{ROOT}/Looks/Contact','/Dish/Looks/Contact') + '\n    }\n')
        layer = _layer(name, extra, [POLYMER, POLYSTYRENE])
        layer = layer.replace(f'def Xform "{name}"\n', f'def Xform "{name}" (prepend references = @./{file}.usda@)\n', 1)
        assets["aspiration_"+name.lower()+".usda"] = layer
    # Fixed 50 mL waste receiver. Override the preloaded liquid and leave its
    # glass/colliders in place for the task-specific runtime fill mesh.
    stopper=[(0,.073),(.0087,.073),(.0097,.078),(.0111,.078),(.0111,.081),(0,.081)]
    barb=[(.0012,.080),(.0023,.080),(.0023,.084),(.0028,.084),(.0021,.088),
          (.0024,.088),(.0018,.091),(.0012,.091)]
    waste = _layer("Waste", '    bool physics:rigidBodyEnabled = false\n    over "liquid" (active = false) {}\n'
            + _machined("Stopper",lathe(stopper,48),RUBBER,"Waste")
            + _machined("VacuumNipple",lathe(barb,32),STEEL,"Waste")
            + _marker("VacuumPort",(0,0,.091)),[RUBBER,STEEL])
    assets["aspiration_waste.usda"] = waste.replace('def Xform "Waste"\n',
            'def Xform "Waste" (prepend references = @./erlenmeyer_50_5ml.usda@)\n',1)
    for file, contents in assets.items():
        path = out/file
        if not path.is_file() or path.read_text() != contents:
            path.write_text(contents)


def _reference(stage, path, file, pos):
    from pxr import Gf, UsdGeom
    prim = UsdGeom.Xform.Define(stage, path)
    prim.GetPrim().GetReferences().AddReference(str(Path(file).resolve()))
    prim.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return prim.GetPrim()


def _remove_furnishing_colliders(stage, furnishings):
    """Keep the off-workcell SimReady visuals and use the room's barrier cubes for physics."""
    from pxr import Sdf, Usd, UsdPhysics

    traverse = Usd.TraverseInstanceProxies()
    colliders = {}
    instance_roots = set()
    for prim in Usd.PrimRange(furnishings, traverse):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        colliders[prim.GetPath()] = [name for name in prim.GetAppliedSchemas()
                                     if name.endswith("CollisionAPI")]
        # A local override below an instance has no effect until that branch is
        # editable. Nested instances need an opinion at each enclosing root.
        ancestor = prim.GetParent()
        while ancestor.IsInstanceProxy() or ancestor.IsInstance():
            if ancestor.IsInstance():
                instance_roots.add(ancestor.GetPath())
            ancestor = ancestor.GetParent()

    # All of these prims come from referenced assets. Batch stronger local
    # opinions so the 236 prop hierarchies recompose only once.
    edit = stage.GetEditTarget()
    layer = edit.GetLayer()
    with Sdf.ChangeBlock():
        for path in instance_roots:
            Sdf.CreatePrimInLayer(layer, edit.MapToSpecPath(path)).instanceable = False
        for path, names in colliders.items():
            spec = Sdf.CreatePrimInLayer(layer, edit.MapToSpecPath(path))
            schemas = Sdf.TokenListOp()
            schemas.deletedItems = names
            spec.SetInfo("apiSchemas", schemas)

    remaining = next((p for p in Usd.PrimRange(furnishings, traverse)
                      if p.HasAPI(UsdPhysics.CollisionAPI)), None)
    if remaining is not None:
        raise RuntimeError(f"Background collider still applied at {remaining.GetPath()}")
    print(f"[startup] Disabled {len(colliders)} off-workcell furnishing colliders "
          f"across {len(instance_roots)} editable instance roots.", flush=True)


def build_station(stage, *, seed=0, asset_cache=None):
    """Compose the CAD cabinet, physical labware and existing NVIDIA lab room.

    The position of each rigid-body root is relative to the station's deck.
    Robots are created separately by the Isaac controller, after composition.
    The bundled GLB is converted on first use (or after a converter revision).
    """
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics
    from wetlab_arena.assets.aspiration_cabinet import ensure_cabinet
    from wetlab_arena.assets.lab_room import ensure_lab_room

    layout = StationLayout.seeded(seed)
    cabinet = ensure_cabinet(asset_cache)
    # Shift the original room's task island away from the stand-alone cabinet.
    # Room generation keeps NVIDIA assets as references, as in render_lab.py.
    room = ensure_lab_room((1.40, 0., layout.origin[2]))
    started = time.monotonic()
    print(f"[startup] Composing NVIDIA teaching-lab references from {room.name}", flush=True)
    lab = _reference(stage, "/World/TeachingLab", room, (0,0,0))
    _remove_furnishing_colliders(stage, lab.GetChild("Furnishings"))
    print(f"[startup] Teaching-lab USD references composed in {time.monotonic()-started:.1f}s", flush=True)
    anchor = UsdGeom.Xform.Define(stage,ROOT)
    anchor.AddTranslateOp().Set(Gf.Vec3d(*layout.origin))
    path = _reference(stage, ROOT+"/Cabinet", cabinet, (0,0,0))
    if not any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(path)):
        raise ValueError(f"Cabinet has no composed CAD meshes: {cabinet}")
    home = layout.dish_home
    lid = (home[0],home[1],home[2]+SPEC.lid_seat_offset_m+.00015)
    refs = [
        ("DishSupport","aspiration_dish_rest",home),
        ("LidRest","aspiration_lid_rest",layout.lid_rest),
        ("PipetteRack","aspiration_rack",layout.pipette_rack),
        ("Dish","aspiration_dish",(home[0],home[1],home[2]+.0001)),
        ("Lid","aspiration_lid",lid),
        ("Pipette","aspiration_pipette",layout.pipette_rack),
        ("Waste","aspiration_waste",(-.230,.145,0.)),
    ]
    for name,file,pos in refs:
        path = USD_DIR/(file+".usda")
        if not path.is_file():
            raise FileNotFoundError(f"Missing task asset: {path}")
        body=_reference(stage,ROOT+"/"+name,path,pos)
        # The surgical glass and the dish wall are thinner than PhysX's
        # stock contact offset. Match the existing project's small-labware setup.
        for child in Usd.PrimRange(body):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                phys=PhysxSchema.PhysxCollisionAPI.Apply(child)
                phys.CreateContactOffsetAttr(.00025)
                phys.CreateRestOffsetAttr(0.)
    # The BSC's panel work light, under the fascia and directed into the field.
    luminaire = UsdLux.RectLight.Define(stage,ROOT+"/WorkLight")
    luminaire.AddTranslateOp().Set(Gf.Vec3d(0,.08,.42))
    luminaire.CreateWidthAttr(1.1)
    luminaire.CreateHeightAttr(.16)
    luminaire.CreateIntensityAttr(2700.)
    luminaire.CreateColorAttr(Gf.Vec3f(.98,.99,1.))
    return layout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-local-assets", action="store_true",help="regenerate the repository-authored USD labware and fixtures")
    parser.add_argument("--cache-cabinet", action="store_true",help="acquire, measure and cache the CC0 cabinet GLB as USD")
    parser.add_argument("--asset-cache",type=Path)
    args=parser.parse_args()
    if args.write_local_assets:
        write_local_assets()
    if args.cache_cabinet:
        from wetlab_arena.assets.aspiration_cabinet import ensure_cabinet
        print(ensure_cabinet(args.asset_cache))
    if not (args.write_local_assets or args.cache_cabinet):
        parser.print_help()
