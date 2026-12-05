"""Generate the labware USD files from the dimensions in ``wetlab_arena.spec``.

The files are written as plain ``.usda`` text, so this script needs neither Isaac Sim nor the
``pxr`` module. Run it again whenever a dimension in ``spec.py`` changes::

    python -m wetlab_arena.assets.generate_usd

Each rigid asset is one Xform carrying ``PhysicsRigidBodyAPI`` and ``PhysicsMassAPI`` with:

* ``visual``     a lathed render mesh of the true wall geometry,
* ``collision``  primitive and convex-hull colliders (no cooking-dependent decomposition),
* optionally a liquid render mesh that the task rescales at run time.

Thin walls are hard on a rigid-body solver, so where the interior is never touched by another
body (the inside of a dish base, the inside of a flask) the collider is thicker than the wall,
growing inwards. Outer surfaces and all surfaces that nest against another body are exact.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from wetlab_arena.assets.usd_builder import Surface, box as chamfered_box, fmt_list, lathe as smooth_lathe, material_usd, round_profile
from wetlab_arena.layout import BenchLayout
from wetlab_arena.spec import AGAR_DENSITY_KG_M3, ERLENMEYERS, ML, ErlenmeyerSpec, PetriDishSpec, WetlabSpec

USD_DIR = Path(__file__).parent / "usd"
SEGMENTS_VISUAL = 96
SEGMENTS_COLLISION = 24
COLLIDER_WALL_M = 0.003  # inward-thickened collider walls

# Display colours (name, colour, opacity, roughness) for viewers that ignore materials.
GLASS = ("Glass", (0.92, 0.96, 0.98), 0.22, 0.05)
POLYSTYRENE = ("Polystyrene", (0.95, 0.97, 0.99), 0.30, 0.15)
AGAR = ("Agar", (0.78, 0.55, 0.18), 0.85, 0.10)
BENCH = ("Epoxy", (0.05, 0.05, 0.055), 1.0, 0.35)
STEEL = ("Steel", (0.55, 0.56, 0.58), 1.0, 0.35)
FLAME = ("Flame", (1.0, 0.62, 0.12), 0.9, 0.5)
SPIRIT = ("Spirit", (0.62, 0.55, 0.95), 0.5, 0.0)
WICK = ("Wick", (0.85, 0.83, 0.78), 1.0, 0.9)

# The same materials as physically based surfaces: OmniGlass / OmniPBR for RTX, with a
# UsdPreviewSurface fallback. Borosilicate glass has n = 1.47, polystyrene 1.59, agar gel about 1.34.
SURFACES = {
    "Glass": Surface("Glass", (0.97, 0.985, 0.98), roughness=0.0, opacity=0.12, ior=1.47, glass=True),
    "Polystyrene": Surface("Polystyrene", (0.985, 0.99, 0.995), roughness=0.02, opacity=0.14, ior=1.59, glass=True),
    "Agar": Surface("Agar", (0.86, 0.60, 0.22), roughness=0.04, opacity=0.8, ior=1.34, glass=True),
    "Steel": Surface("Steel", (0.62, 0.63, 0.64), roughness=0.3, metallic=1.0),
    "Flame": Surface("Flame", (1.0, 0.62, 0.12), roughness=0.5, opacity=0.9, emissive=(1.0, 0.55, 0.12), emissive_nits=20000.0),
    "Spirit": Surface("Spirit", (0.62, 0.55, 0.95), roughness=0.0, opacity=0.5, ior=1.36, glass=True),
    "Wick": Surface("Wick", (0.85, 0.83, 0.78), roughness=0.9),
}
LAB_TEXTURE_DIR = USD_DIR / "lab" / "textures"


def texture_reference(out_dir: Path) -> str:
    """The texture directory as a USD asset path relative to a layer written in ``out_dir``."""
    relative = Path(os.path.relpath(LAB_TEXTURE_DIR, out_dir)).as_posix()
    return relative if relative.startswith(".") else f"./{relative}"


def epoxy_surface(texture_dir: str) -> Surface:
    """The black epoxy-resin bench top, textured from ``lab_textures.py``."""
    return Surface(
        "Epoxy",
        (0.03, 0.03, 0.032),
        roughness=0.34,
        albedo_map=f"{texture_dir}/epoxy_albedo.png",
        roughness_map=f"{texture_dir}/epoxy_roughness.png",
        normal_map=f"{texture_dir}/epoxy_normal.png",
    )


def _fmt(values) -> str:
    return "(" + ", ".join(f"{v:.6g}" for v in values) + ")"


def _fmt_points(points) -> str:
    return "[" + ", ".join(_fmt(p) for p in points) + "]"


def lathe(profile: list[tuple[float, float]], segments: int) -> tuple[list, list, list]:
    """Revolve a closed ``(radius, z)`` polyline about +Z. Returns points, face counts, face indices."""
    points, ring_start = [], []
    for radius, z in profile:
        ring_start.append(len(points))
        if radius <= 1.0e-9:
            points.append((0.0, 0.0, z))
        else:
            points.extend(
                (radius * math.cos(2 * math.pi * k / segments), radius * math.sin(2 * math.pi * k / segments), z)
                for k in range(segments)
            )
    counts, indices = [], []
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        (r_i, _), (r_j, _) = profile[i], profile[j]
        on_axis_i, on_axis_j = r_i <= 1.0e-9, r_j <= 1.0e-9
        if on_axis_i and on_axis_j:
            continue
        for k in range(segments):
            k_next = (k + 1) % segments
            if on_axis_i:
                counts.append(3)
                indices.extend([ring_start[i], ring_start[j] + k_next, ring_start[j] + k])
            elif on_axis_j:
                counts.append(3)
                indices.extend([ring_start[i] + k, ring_start[i] + k_next, ring_start[j]])
            else:
                counts.append(4)
                indices.extend(
                    [ring_start[i] + k, ring_start[i] + k_next, ring_start[j] + k_next, ring_start[j] + k]
                )
    return points, counts, indices


def _material(name: str, *_display) -> str:
    return material_usd(SURFACES[name], "/{ROOT}/Looks")


def _mesh(name: str, points, counts, indices, material: tuple, extra: str = "", xform: str = "", normals=None, uvs=None) -> str:
    material_name, colour, opacity, _ = material
    shading = ""
    if normals is not None:
        shading += f"""
        normal3f[] primvars:normals = {fmt_list(normals)} (
            interpolation = "faceVarying"
        )"""
    if uvs is not None:
        shading += f"""
        texCoord2f[] primvars:st = {fmt_list(uvs)} (
            interpolation = "faceVarying"
        )"""
    return f"""
    def Mesh "{name}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        uniform bool doubleSided = 1
        point3f[] points = {_fmt_points(points)}
        int[] faceVertexCounts = {counts}
        int[] faceVertexIndices = {indices}{shading}
        color3f[] primvars:displayColor = [{_fmt(colour)}]
        float[] primvars:displayOpacity = [{opacity}]
        rel material:binding = </{{ROOT}}/Looks/{material_name}>{xform}{extra}
    }}"""


def _turned(name: str, profile, material: tuple, xform: str = "", segments: int = SEGMENTS_VISUAL) -> str:
    """A lathed render mesh with smooth shading about its axis."""
    data = smooth_lathe(list(profile), segments)
    return _mesh(name, data.points, data.counts, data.indices, material, xform=xform, normals=data.normals)


# Every collider binds the contact material itself. Newton's USD importer only resolves a physics
# material on prims that apply MaterialBindingAPI; a binding inherited from the asset root left all
# labware at Newton's default friction of 1.0 (found in the kit-less run).


def _ring_colliders(prefix: str, r_inner: float, r_outer: float, z_low: float, z_high: float) -> str:
    """A cylindrical wall as convex annular-sector prisms, each already its own convex hull."""
    blocks = []
    for k in range(SEGMENTS_COLLISION):
        a0, a1 = 2 * math.pi * k / SEGMENTS_COLLISION, 2 * math.pi * (k + 1) / SEGMENTS_COLLISION
        corners = [(r * math.cos(a), r * math.sin(a), z) for z in (z_low, z_high) for r in (r_inner, r_outer) for a in (a0, a1)]
        # Vertex order: [in a0, in a1, out a0, out a1] at z_low, then the same at z_high.
        faces = [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
        blocks.append(f"""
        def Mesh "{prefix}_{k:02d}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            rel material:binding:physics = </{{ROOT}}/Looks/Contact>
            uniform token physics:approximation = "convexHull"
            uniform token subdivisionScheme = "none"
            point3f[] points = {_fmt_points(corners)}
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = {faces}
        }}""")
    return "".join(blocks)


def _cylinder_collider(name: str, radius: float, z_low: float, z_high: float) -> str:
    half = 0.5 * (z_high - z_low)
    return f"""
        def Cylinder "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            rel material:binding:physics = </{{ROOT}}/Looks/Contact>
            uniform token axis = "Z"
            double radius = {radius:.6g}
            double height = {2 * half:.6g}
            float3[] extent = [{_fmt((-radius, -radius, -half))}, {_fmt((radius, radius, half))}]
            double3 xformOp:translate = {_fmt((0, 0, z_low + half))}
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}"""


def _frustum_collider(name: str, r_low: float, r_high: float, z_low: float, z_high: float) -> str:
    """A solid conical frustum as one convex hull (48 vertices, under PhysX's 64-vertex GPU limit)."""
    points, counts, indices = lathe([(0.0, z_low), (r_low, z_low), (r_high, z_high), (0.0, z_high)], SEGMENTS_COLLISION)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            rel material:binding:physics = </{{ROOT}}/Looks/Contact>
            uniform token physics:approximation = "convexHull"
            uniform token subdivisionScheme = "none"
            point3f[] points = {_fmt_points(points)}
            int[] faceVertexCounts = {counts}
            int[] faceVertexIndices = {indices}
        }}"""


# Contact compliance for the Newton backend, which solves contacts as damped springs (PhysX ignores
# these two attributes; its contacts are rigid). Newton's default of 2.5 kN/m lets every dish in a
# stack sink about 0.45 mm into its support, measured in the kit-less run. These values put that
# at about 0.03 mm, stay critically damped, and keep the contact time constant (5.3 ms) above twice
# the 2.1 ms solver step.
NEWTON_CONTACT_STIFFNESS_N_M = 3.6e4
NEWTON_CONTACT_DAMPING_N_S_M = 400.0


def _physics_material(friction: float) -> str:
    return f"""
        def Material "Contact" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:staticFriction = {friction}
            float physics:dynamicFriction = {friction}
            float physics:restitution = 0
            custom float newton:contactStiffness = {NEWTON_CONTACT_STIFFNESS_N_M:g}
            custom float newton:contactDamping = {NEWTON_CONTACT_DAMPING_N_S_M:g}
        }}"""


def _asset(
    root: str,
    body: str,
    materials: list[tuple],
    friction: float,
    mass: float | None,
    center_of_mass: tuple | None = None,
    inertia: tuple | None = None,
    extra_looks: str = "",
) -> str:
    looks = "".join(_material(*m) for m in materials) + extra_looks + _physics_material(friction)
    if mass is None:
        api, mass_block = '"MaterialBindingAPI"', ""
    else:
        api = '"PhysicsRigidBodyAPI", "PhysicsMassAPI", "MaterialBindingAPI"'
        mass_block = f"""
    float physics:mass = {mass:.6g}
    point3f physics:centerOfMass = {_fmt(center_of_mass)}
    float3 physics:diagonalInertia = {_fmt(inertia)}
    quatf physics:principalAxes = (1, 0, 0, 0)"""
    text = f"""#usda 1.0
(
    defaultPrim = "{root}"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
    doc = "Generated by wetlab_arena.assets.generate_usd; edit spec.py and regenerate."
)

def Xform "{root}" (
    prepend apiSchemas = [{api}]
)
{{{mass_block}
    rel material:binding:physics = </{root}/Looks/Contact>
{body}

    def Scope "Looks"
    {{{looks}
    }}
}}
"""
    return text.replace("{ROOT}", root)


# -- inertia of the simple solids the labware is made of ------------------------------------


def _disc(mass: float, radius: float, thickness: float, z_center: float):
    """(mass, z of centre, Ixx about own centre, Izz) of a solid disc on the Z axis."""
    return mass, z_center, mass * (radius**2 / 4 + thickness**2 / 12), mass * radius**2 / 2


def _tube(mass: float, radius: float, length: float, z_center: float):
    """Thin-walled open tube on the Z axis."""
    return mass, z_center, mass * (radius**2 / 2 + length**2 / 12), mass * radius**2


def _combine(parts) -> tuple[float, tuple, tuple]:
    """Total mass, centre of mass and diagonal inertia of coaxial parts."""
    mass = sum(p[0] for p in parts)
    z_com = sum(p[0] * p[1] for p in parts) / mass
    ixx = sum(p[2] + p[0] * (p[1] - z_com) ** 2 for p in parts)
    izz = sum(p[3] for p in parts)
    return mass, (0.0, 0.0, z_com), (ixx, ixx, izz)


# -- assets ---------------------------------------------------------------------------------


# Moulded and blown labware has no sharp edges; these fillets are what catches the light on a rim.
DISH_FILLET_M = 0.0003


def dish_base_usd(dish: PetriDishSpec) -> str:
    r_out, r_in, t, h = dish.base_outer_radius_m, dish.inner_radius_m, dish.base_floor_m, dish.base_height_m
    profile = round_profile([(0, 0), (r_out, 0), (r_out, h), (r_in, h), (r_in, t), (0, t)], DISH_FILLET_M, steps=3)
    floor_mass = math.pi * r_out**2 * t * dish.density_kg_m3
    mass, com, inertia = _combine(
        [_disc(floor_mass, r_out, t, t / 2), _tube(dish.base_mass_kg - floor_mass, (r_out + r_in) / 2, h - t, (h + t) / 2)]
    )
    agar_xform = f"""
        double3 xformOp:translate = {_fmt((0, 0, t))}
        double3 xformOp:scale = {_fmt((1e-4, 1e-4, 1e-4))}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]"""
    body = (
        _turned("visual", profile, POLYSTYRENE)
        + _turned("agar", [(0, 0), (1, 0), (1, 1), (0, 1)], AGAR, xform=agar_xform)
        + '\n    def Xform "collision"\n    {\n        uniform token purpose = "guide"'
        + _cylinder_collider("floor", r_out, 0.0, COLLIDER_WALL_M)
        + _ring_colliders("wall", r_out - COLLIDER_WALL_M, r_out, COLLIDER_WALL_M, h)
        + "\n    }"
    )
    return _asset("dish_base", body, [POLYSTYRENE, AGAR], dish.friction, mass, com, inertia)


def dish_lid_usd(dish: PetriDishSpec) -> str:
    r_out, r_in, t, h = dish.lid_outer_radius_m, dish.lid_inner_radius_m, dish.lid_top_m, dish.lid_height_m
    profile = round_profile([(r_in, 0), (r_out, 0), (r_out, h), (0, h), (0, h - t), (r_in, h - t)], DISH_FILLET_M, steps=3)
    top_mass = math.pi * r_out**2 * t * dish.density_kg_m3
    mass, com, inertia = _combine(
        [_disc(top_mass, r_out, t, h - t / 2), _tube(dish.lid_mass_kg - top_mass, (r_out + r_in) / 2, h - t, (h - t) / 2)]
    )
    body = (
        _turned("visual", profile, POLYSTYRENE)
        + '\n    def Xform "collision"\n    {\n        uniform token purpose = "guide"'
        + _cylinder_collider("top", r_out, h - t, h)
        + _ring_colliders("skirt", r_in, r_out, 0.0, h - t)
        + "\n    }"
    )
    return _asset("dish_lid", body, [POLYSTYRENE], dish.friction, mass, com, inertia)


def erlenmeyer_usd(flask: ErlenmeyerSpec, fill_ml: float) -> str:
    """A flask whose mass properties and liquid mesh describe it holding ``fill_ml``."""
    (z0, rb_in), (zs, rn_in), (zr, _) = flask.inner_profile()
    (_, rb_out), (_, rn_out), _ = flask.outer_profile()
    # Render profile: the dimensioned cone and neck, with the rounded heel and shoulder and the
    # beaded rim of a blown borosilicate flask. The colliders below keep the plain dimensions.
    heel, shoulder, bead = 0.10 * rb_out, 0.45 * rn_out, 0.09 * rn_out
    profile = round_profile(
        [
            (0, 0),
            (rb_out, 0),
            (rn_out, zs),
            (rn_out, zr - 3.2 * bead),
            (rn_out + bead, zr - 2.2 * bead),
            (rn_out + bead, zr - 0.6 * bead),
            (rn_out + 0.3 * bead, zr),
            (rn_in, zr),
            (rn_in, zs),
            (rb_in, z0),
            (0, z0),
        ],
        [0, heel, shoulder, 0.6 * bead, 0.6 * bead, 0.6 * bead, 0.3 * bead, 0.3 * bead, shoulder, 0.8 * heel, 0],
        steps=5,
    )

    # Liquid level for fill_ml inside the cone (bisection on the frustum volume).
    def cone_volume(level: float) -> float:
        radius = rb_in + (rn_in - rb_in) * (level - z0) / (zs - z0)
        return math.pi * (level - z0) / 3 * (rb_in**2 + rb_in * radius + radius**2)

    low, high = z0, zs
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if cone_volume(mid) < fill_ml * ML else (low, mid)
    level = 0.5 * (low + high)
    r_level = rb_in + (rn_in - rb_in) * (level - z0) / (zs - z0)
    # Authored relative to the inner floor so that scaling in Z lowers the surface.
    liquid_profile = [(0, 0), (rb_in * 0.995, 0), (r_level * 0.995, level - z0), (0, level - z0)]
    liquid_xform = f"""
        double3 xformOp:translate = {_fmt((0, 0, z0))}
        double3 xformOp:scale = (1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]"""

    slant = math.hypot(zs, rb_out - rn_out)
    wall_density = flask.glass_density_kg_m3 * flask.wall_m
    floor_mass = math.pi * rb_out**2 * flask.floor_m * flask.glass_density_kg_m3
    cone_mass = math.pi * (rb_out + rn_out) * slant * wall_density
    neck_mass = 2 * math.pi * rn_out * flask.neck_length_m * wall_density
    # The cone shell is treated as a tube at its area-weighted mean radius and height.
    cone_z = zs * (rb_out + 2 * rn_out) / (3 * (rb_out + rn_out))
    liquid_mass = AGAR_DENSITY_KG_M3 * fill_ml * ML
    liquid_z = z0 + (level - z0) * 0.4  # a full-based cone section has its centroid below mid-height
    mass, com, inertia = _combine(
        [
            _disc(floor_mass, rb_out, flask.floor_m, flask.floor_m / 2),
            _tube(cone_mass, (rb_out + rn_out) / 2, zs, cone_z),
            _tube(neck_mass, rn_out, flask.neck_length_m, (zs + zr) / 2),
            _disc(liquid_mass, (rb_in + r_level) / 2, level - z0, liquid_z),
        ]
    )
    body = (
        _turned("visual", profile, GLASS)
        + _turned("liquid", liquid_profile, AGAR, xform=liquid_xform)
        + '\n    def Xform "collision"\n    {\n        uniform token purpose = "guide"'
        + _frustum_collider("body", rb_out, rn_out, 0.0, zs)
        + _cylinder_collider("neck", rn_out, zs, zr)
        + "\n    }"
    )
    return _asset(flask.name, body, [GLASS, AGAR], flask.friction, mass, com, inertia)


def bench_usd(layout: BenchLayout, texture_dir: str = "./lab/textures") -> str:
    """A static bench top. Its origin is the bench-frame origin: top surface, middle of the near edge.

    This is the near half of the island bench the lab room builds around it (``lab_room.py``):
    a black epoxy-resin slab. The collider is the plain slab; the render mesh has eased edges.
    """
    depth, width, thickness = layout.bench_size
    top = chamfered_box((0.0, -width / 2, -thickness), (depth, width / 2, 0.0), chamfer=0.003, uv_scale=1.0)
    body = (
        _mesh("visual", top.points, top.counts, top.indices, BENCH, uvs=top.uvs)
        + f"""
    def Xform "collision"
    {{
        uniform token purpose = "guide"

        def Cube "top" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            double size = 1
            float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]
            rel material:binding:physics = </lab_bench/Looks/Contact>
            double3 xformOp:translate = {_fmt((depth / 2, 0, -thickness / 2))}
            double3 xformOp:scale = {_fmt((depth, width, thickness))}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}
    }}"""
    )
    return _asset("lab_bench", body, [], 0.5, None, extra_looks=material_usd(epoxy_surface(texture_dir), "/{ROOT}/Looks"))


LAMP_RADIUS_M, LAMP_HEIGHT_M = 0.040, 0.060


def flame_usd() -> str:
    """A static glass spirit lamp marking the centre of the sterile field."""
    glass = round_profile(
        [
            (0, 0), (0.030, 0), (LAMP_RADIUS_M, 0.012), (LAMP_RADIUS_M, 0.030), (0.030, 0.045), (0.0145, 0.053), (0.0145, LAMP_HEIGHT_M),
            (0.0125, LAMP_HEIGHT_M), (0.0125, 0.0535), (0.028, 0.0435), (0.0375, 0.029), (0.0375, 0.013), (0.028, 0.003), (0, 0.003),
        ],
        [0, 0.006, 0.010, 0.012, 0.008, 0.004, 0.0005, 0.0005, 0.003, 0.008, 0.010, 0.008, 0.005, 0],
        steps=4,
    )
    spirit = round_profile([(0, 0.0035), (0.0278, 0.0035), (0.0371, 0.013), (0.0371, 0.026), (0, 0.026)], [0, 0.005, 0.008, 0, 0], steps=4)
    collar = [(0.0046, 0.057), (0.0170, 0.057), (0.0170, 0.0635), (0.0062, 0.0650), (0.0062, 0.0730), (0.0046, 0.0730)]
    wick = [(0, 0.012), (0.0042, 0.012), (0.0042, 0.0765), (0.0030, 0.0780), (0, 0.0780)]
    flame = [(0, 0.0745), (0.0040, 0.0775), (0.0074, 0.0850), (0.0070, 0.0950), (0.0040, 0.1080), (0.0012, 0.1180), (0, 0.1210)]
    body = (
        _turned("glass", glass, GLASS, segments=64)
        + _turned("spirit", spirit, SPIRIT, segments=64)
        + _turned("collar", collar, STEEL, segments=48)
        + _turned("wick", wick, WICK, segments=24)
        + _turned("flame", flame, FLAME, segments=24)
        + f"""
    def Xform "collision"
    {{
        uniform token purpose = "guide"

        def Cylinder "lamp" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double radius = {LAMP_RADIUS_M}
            double height = {LAMP_HEIGHT_M}
            float3[] extent = [({-LAMP_RADIUS_M}, {-LAMP_RADIUS_M}, {-LAMP_HEIGHT_M / 2}), ({LAMP_RADIUS_M}, {LAMP_RADIUS_M}, {LAMP_HEIGHT_M / 2})]
            rel material:binding:physics = </alcohol_lamp/Looks/Contact>
            double3 xformOp:translate = (0, 0, {LAMP_HEIGHT_M / 2})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
    }}"""
    )
    return _asset("alcohol_lamp", body, [GLASS, SPIRIT, STEEL, WICK, FLAME], 0.5, None)


def media_flask_filename(flask: ErlenmeyerSpec, fill_ml: float) -> str:
    return f"{flask.name}_{round(fill_ml)}ml.usda"


def _weightless(text: str) -> str:
    """Cancel gravity on a rigid body under Newton's MuJoCo solver.

    Newton reads gravity per scene only, so PhysX's per-body disable-gravity flag does nothing there
    (found in the kit-less run: "weightless" labware fell 22 mm between control steps).
    """
    return text.replace("    float physics:mass =", "    custom float mjc:gravcomp = 1\n    float physics:mass =", 1)


def generate(
    spec: WetlabSpec | None = None,
    layout: BenchLayout | None = None,
    out_dir: Path = USD_DIR,
    weightless: bool = False,
) -> list[Path]:
    """Write every asset the given spec needs. Returns the written paths.

    ``weightless`` writes gravity-compensated labware into ``out_dir/weightless`` for scripted replays.
    """
    spec, layout = spec or WetlabSpec(), layout or BenchLayout()
    if weightless:
        out_dir = out_dir / "weightless"
    out_dir.mkdir(parents=True, exist_ok=True)
    texture_dir = texture_reference(out_dir)
    files = {
        "dish_base.usda": dish_base_usd(spec.dish),
        "dish_lid.usda": dish_lid_usd(spec.dish),
        media_flask_filename(spec.flask, spec.protocol.agar_volume_ml): erlenmeyer_usd(spec.flask, spec.protocol.agar_volume_ml),
        media_flask_filename(spec.additive_vessel, spec.protocol.additive_volume_ml): erlenmeyer_usd(
            spec.additive_vessel, spec.protocol.additive_volume_ml
        ),
        "lab_bench.usda": bench_usd(layout, texture_dir),
        "alcohol_lamp.usda": flame_usd(),
    }
    written = []
    for name, text in files.items():
        path = out_dir / name
        if weightless:
            text = _weightless(text)
        # Leave an up-to-date file alone, so parallel jobs never rewrite an asset another job is loading.
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def ensure_assets(spec: WetlabSpec, layout: BenchLayout, weightless: bool = False) -> Path:
    """Make sure the assets for ``spec`` exist and are current; return the directory holding them.

    They are written next to this module, or to a per-user cache when the package is installed read-only.
    """
    try:
        return generate(spec, layout, USD_DIR, weightless)[0].parent
    except OSError:
        cache = Path.home() / ".cache" / "wetlab_arena" / "usd"
        return generate(spec, layout, cache, weightless)[0].parent


if __name__ == "__main__":
    from wetlab_arena.spec import FULL_VIDEO_PROTOCOL

    paths = generate() + generate(WetlabSpec(protocol=FULL_VIDEO_PROTOCOL))
    for path in sorted(set(paths)):
        print(path)
    _ = ERLENMEYERS
