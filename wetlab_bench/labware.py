"""The bench and its labware as MuJoCo bodies, built from the same ``WetlabSpec`` as the Isaac assets.

World frame = bench frame: origin on the bench top at the middle of the near edge, +X across the
bench, +Y to the left, +Z up. Lengths in metres.

Collision is split into classes so that thin plastic labware stays well behaved:

``world``        bench and fixtures; collides with everything except ``dish_simple``.
``robot``        robot parts; collide with the world, each other, flasks and ``dish_simple``.
``dish_detail``  the true hollow dish (ring of boxes + lid top); dishes stack and seat on these,
                 and rest on the bench with them. Robots never touch these.
``dish_simple``  one solid cylinder per base and per lid; this is what robots and flasks touch.
``flask``        flasks and the spirit lamp.

A robot therefore grips a clean cylinder while lid-on-base seating is resolved by the real
geometry (lid inner radius, rim height), which is what the liquid model's "lid seated" check reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from wetlab_arena.spec import AGAR_DENSITY_KG_M3, ML, ErlenmeyerSpec, PetriDishSpec, WetlabSpec



def fmt(values, digits: int = 6) -> str:
    """Space-separated numbers for MJCF attributes, rounded so equal scenes give equal bytes."""
    out = []
    for v in np.asarray(values, dtype=float).ravel():
        r = round(float(v), digits)
        out.append("0" if r == 0 else f"{r:.{digits}f}".rstrip("0").rstrip("."))
    return " ".join(out)


RING_SEGMENTS = 16
# 54 mm across: with the dish 78 mm from the flame and 3 mm of placement jitter, the seated lid always starts at least
# 2 mm clear of the glass. At 60 mm the lid started pressed against the lamp on some seeds (found by a contestant).
LAMP_RADIUS_M, LAMP_HEIGHT_M = 0.027, 0.060
RIM_BEAD_M = 0.002  # the beaded rim of a blown flask stands this far proud of the neck
RIM_BEAD_HEIGHT_M = 0.004

# contype / conaffinity bit masks, see the module docstring
COLLISION_CLASSES = {
    "world": (1, 1 | 2 | 4 | 16),
    "robot": (2, 1 | 2 | 8 | 16),
    "dish_detail": (4, 1 | 4),
    "dish_simple": (8, 2 | 16),
    "flask": (16, 1 | 2 | 8 | 16),
}


@dataclass(frozen=True)
class DishStart:
    index: int
    xy: tuple[float, float]
    level: int = 0  # position in its stack, 0 on the bench
    lid_on: bool = True
    lid_xy: tuple[float, float] | None = None  # where the lid lies if it is not on the dish
    support_z: float = 0.0  # height of whatever the stack stands on


@dataclass(frozen=True)
class SceneLayout:
    """What stands on the bench at the start of an episode."""

    bench_size: tuple[float, float, float] = (0.70, 1.40, 0.04)
    dishes: tuple[DishStart, ...] = ()
    flask_xy: tuple[float, float] | None = None
    additive_xy: tuple[float, float] | None = None
    lamp_xy: tuple[float, float] | None = None
    fixtures: tuple[dict, ...] = field(default_factory=tuple)  # extra static boxes: {name, pos, size, rgba}


def base_name(index: int) -> str:
    return f"dish_base_{index:02d}"


def lid_name(index: int) -> str:
    return f"dish_lid_{index:02d}"


def contents_name(vessel: str) -> str:
    """The body that carries the mass of what ``vessel`` (a dish base or a flask) holds."""
    return f"{vessel}_contents"


# -- inertia helpers -------------------------------------------------------------------------------


def _disc(mass: float, radius: float, height: float, z: float):
    return mass, z, mass * (3 * radius**2 + height**2) / 12.0, mass * radius**2 / 2.0


def _tube(mass: float, radius: float, height: float, z: float):
    return mass, z, mass * (6 * radius**2 + height**2) / 12.0, mass * radius**2


def _combine(parts):
    """Total mass, centre-of-mass height and (Ixx, Izz) about it, for bodies of revolution on one axis."""
    mass = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / mass
    ixx = sum(p[2] + p[0] * (p[1] - com) ** 2 for p in parts)
    izz = sum(p[3] for p in parts)
    return mass, com, ixx, izz


def _inertial(mass: float, com_z: float, ixx: float, izz: float) -> str:
    return f'<inertial pos="0 0 {fmt([com_z])}" mass="{fmt([mass], 7)}" diaginertia="{fmt([ixx, ixx, izz], 10)}"/>'


def dish_base_inertia(dish: PetriDishSpec, liquid_ml: float = 0.0):
    r_out, r_in, t, h = dish.base_outer_radius_m, dish.inner_radius_m, dish.base_floor_m, dish.base_height_m
    floor = math.pi * r_out**2 * t * dish.density_kg_m3
    parts = [_disc(floor, r_out, t, t / 2), _tube(dish.base_mass_kg - floor, (r_out + r_in) / 2, h - t, (h + t) / 2)]
    if liquid_ml > 0.0:
        depth = liquid_ml * ML / dish.inner_area_m2
        parts.append(_disc(AGAR_DENSITY_KG_M3 * liquid_ml * ML, r_in, depth, t + depth / 2))
    return _combine(parts)


MIN_CONTENTS_ML = 0.01  # a contents body is never massless


def dish_contents_inertia(dish: PetriDishSpec, liquid_ml: float):
    """Mass, centre height and (Ixx, Izz) of what is in a dish base, alone."""
    volume = max(liquid_ml, MIN_CONTENTS_ML) * ML
    depth = volume / dish.inner_area_m2
    return _combine([_disc(AGAR_DENSITY_KG_M3 * volume, dish.inner_radius_m, depth, dish.base_floor_m + depth / 2)])


def flask_contents_inertia(flask: ErlenmeyerSpec, liquid_ml: float):
    """Mass, centre height and (Ixx, Izz) of the liquid in an upright flask, alone."""
    (z0, rb_in), _, _ = flask.inner_profile()
    volume_ml = max(liquid_ml, MIN_CONTENTS_ML)
    level, r_level = flask_level(flask, volume_ml)
    return _combine([_disc(AGAR_DENSITY_KG_M3 * volume_ml * ML, (rb_in + r_level) / 2, level - z0, z0 + (level - z0) * 0.4)])


def _contents_body(name: str, mass: float, com_z: float, ixx: float, izz: float) -> str:
    """What a vessel holds, as a body fixed inside it.

    The harness changes this body's mass, inertia and position as liquid moves. It must not move the
    vessel's own centre of mass instead: MuJoCo keeps each body's collision boxes in that body's
    inertial frame, so a ``body_ipos`` written at run time shifts the boxes off the geoms and
    contacts are found late (a flask that had poured out 20 mL sank a millimetre into the bench and
    bounced for ever).
    """
    return (
        f'<body name="{name}" pos="0 0 {com_z:.9g}">'
        f'<inertial pos="0 0 0" mass="{mass:.9g}" diaginertia="{ixx:.9g} {ixx:.9g} {izz:.9g}"/></body>'
    )


def dish_lid_inertia(dish: PetriDishSpec):
    r_out, r_in, t, h = dish.lid_outer_radius_m, dish.lid_inner_radius_m, dish.lid_top_m, dish.lid_height_m
    top = math.pi * r_out**2 * t * dish.density_kg_m3
    return _combine([_disc(top, r_out, t, h - t / 2), _tube(dish.lid_mass_kg - top, (r_out + r_in) / 2, h - t, (h - t) / 2)])


def flask_level(flask: ErlenmeyerSpec, volume_ml: float) -> tuple[float, float]:
    """Liquid surface height above the bench and its radius, for an upright flask holding ``volume_ml``."""
    (z0, rb), (zs, rn), _ = flask.inner_profile()

    def cone_volume(level: float) -> float:
        radius = rb + (rn - rb) * (level - z0) / (zs - z0)
        return math.pi * (level - z0) / 3 * (rb**2 + rb * radius + radius**2)

    low, high = z0, zs
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if cone_volume(mid) < volume_ml * ML else (low, mid)
    level = 0.5 * (low + high)
    return level, rb + (rn - rb) * (level - z0) / (zs - z0)


def flask_inertia(flask: ErlenmeyerSpec, liquid_ml: float):
    (z0, rb_in), (zs, _), (zr, _) = flask.inner_profile()
    (_, rb), (_, rn), _ = flask.outer_profile()
    slant = math.hypot(zs, rb - rn)
    wall = flask.glass_density_kg_m3 * flask.wall_m
    parts = [
        _disc(math.pi * rb**2 * flask.floor_m * flask.glass_density_kg_m3, rb, flask.floor_m, flask.floor_m / 2),
        _tube(math.pi * (rb + rn) * slant * wall, (rb + rn) / 2, zs, zs * (rb + 2 * rn) / (3 * (rb + rn))),
        _tube(2 * math.pi * rn * flask.neck_length_m * wall, rn, flask.neck_length_m, (zs + zr) / 2),
    ]
    if liquid_ml > 0.0:
        level, r_level = flask_level(flask, liquid_ml)
        parts.append(_disc(AGAR_DENSITY_KG_M3 * liquid_ml * ML, (rb_in + r_level) / 2, level - z0, z0 + (level - z0) * 0.4))
    return _combine(parts)


# -- geometry helpers ------------------------------------------------------------------------------


def _ring(prefix: str, face_radius: float, thickness: float, z_low: float, z_high: float, outward: bool, klass: str) -> str:
    """A hollow cylinder wall as ``RING_SEGMENTS`` boxes. ``face_radius`` is the radius of the true surface."""
    half_angle = math.pi / RING_SEGMENTS
    centre = face_radius + (thickness / 2 if outward else -thickness / 2)
    half_width = (face_radius + (thickness if outward else 0.0)) * math.tan(half_angle)
    out = []
    for k in range(RING_SEGMENTS):
        angle = 2 * half_angle * k
        pos = (centre * math.cos(angle), centre * math.sin(angle), (z_low + z_high) / 2)
        out.append(
            f'<geom name="{prefix}_{k:02d}" class="{klass}" type="box" pos="{fmt(pos)}" euler="0 0 {fmt([angle])}" '
            f'size="{fmt([thickness / 2, half_width, (z_high - z_low) / 2])}"/>'
        )
    return "\n      ".join(out)


def _lathe_mesh(name: str, profile: list[tuple[float, float]], segments: int = 40) -> str:
    """An inline MJCF mesh of a profile of ``(radius, z)`` points revolved about Z (visual use only)."""
    vertices, faces = [], []
    rings = []
    for radius, z in profile:
        if radius <= 1e-9:
            rings.append([len(vertices)])
            vertices.append((0.0, 0.0, z))
        else:
            start = len(vertices)
            rings.append(list(range(start, start + segments)))
            for s in range(segments):
                a = 2 * math.pi * s / segments
                vertices.append((radius * math.cos(a), radius * math.sin(a), z))
    for lower, upper in zip(rings[:-1], rings[1:]):
        for s in range(segments):
            n = (s + 1) % segments
            if len(lower) == 1 and len(upper) == 1:
                continue
            if len(lower) == 1:
                faces.append((lower[0], upper[n], upper[s]))
            elif len(upper) == 1:
                faces.append((lower[s], lower[n], upper[0]))
            else:
                faces.append((lower[s], lower[n], upper[n]))
                faces.append((lower[s], upper[n], upper[s]))
    return (
        f'<mesh name="{name}" vertex="{fmt(np.array(vertices), 5)}" '
        f'face="{" ".join(str(i) for f in faces for i in f)}" inertia="shell"/>'
    )


def _frustum_mesh(name: str, r_low: float, r_high: float, height: float, segments: int = 24) -> str:
    """A convex frustum for collision (MuJoCo takes the convex hull of the vertices)."""
    vertices = []
    for radius, z in ((r_low, 0.0), (r_high, height)):
        for s in range(segments):
            a = 2 * math.pi * s / segments
            vertices.append((radius * math.cos(a), radius * math.sin(a), z))
    return f'<mesh name="{name}" vertex="{fmt(np.array(vertices), 5)}"/>'


# -- assets and defaults ---------------------------------------------------------------------------


def defaults_xml() -> str:
    classes = "\n".join(
        f'    <default class="{name}"><geom contype="{contype}" conaffinity="{conaffinity}"'
        + (' group="3" rgba="0.2 0.8 0.3 0.25"' if name in ("dish_detail", "dish_simple") else "")
        + "/></default>"
        for name, (contype, conaffinity) in COLLISION_CLASSES.items()
    )
    return f"""  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" condim="4" friction="0.5 0.003 0.0001" density="1000"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
{classes}
  </default>"""


SKY_FACES = ("right", "left", "up", "down", "front", "back")  # MuJoCo's names for the six pictures of a skybox


def assets_xml(spec: WetlabSpec, layout: SceneLayout, backdrop: str | None = None) -> str:
    dish = spec.dish
    r_out, r_in, t, h = dish.base_outer_radius_m, dish.inner_radius_m, dish.base_floor_m, dish.base_height_m
    lr_out, lr_in, lt, lh = dish.lid_outer_radius_m, dish.lid_inner_radius_m, dish.lid_top_m, dish.lid_height_m
    meshes = [
        _lathe_mesh("dish_base_visual", [(0, 0), (r_out, 0), (r_out, h), (r_in, h), (r_in, t), (0, t)]),
        _lathe_mesh("dish_lid_visual", [(lr_in, 0), (lr_out, 0), (lr_out, lh), (0, lh), (0, lh - lt), (lr_in, lh - lt), (lr_in, 0)]),
    ]
    for flask in _flasks(spec, layout):
        (z0, rb_in), (zs, rn_in), (zr, _) = flask.inner_profile()
        (_, rb), (_, rn), _ = flask.outer_profile()
        bead = rn + RIM_BEAD_M
        meshes.append(
            _lathe_mesh(
                f"{flask.name}_visual",
                [(0, 0), (rb, 0), (rn, zs), (rn, zr - RIM_BEAD_HEIGHT_M), (bead, zr - RIM_BEAD_HEIGHT_M), (bead, zr), (rn_in, zr), (rn_in, zs), (rb_in, z0), (0, z0)],
            )
        )
        meshes.append(_frustum_mesh(f"{flask.name}_cone", rb, rn, zs))
    return "\n    ".join(
        [
            '<texture name="epoxy" type="2d" builtin="flat" rgb1="0.05 0.05 0.055" width="64" height="64"/>',
            '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.94 0.96" rgb2="0.70 0.74 0.80" width="64" height="384"/>'
            if backdrop is None
            else '<texture name="sky" type="skybox" ' + " ".join(f'file{face}="{backdrop}/{face}.png"' for face in SKY_FACES) + "/>",
            '<material name="bench" rgba="0.16 0.16 0.17 1" specular="0.2" shininess="0.3"/>',
            '<material name="polystyrene" rgba="0.85 0.90 0.95 0.33" specular="0.8" shininess="0.9"/>',
            '<material name="glass" rgba="0.80 0.90 0.95 0.30" specular="0.9" shininess="0.95"/>',
            '<material name="agar" rgba="0.86 0.60 0.22 0.85" specular="0.6" shininess="0.8"/>',
            '<material name="steel" rgba="0.72 0.73 0.75 1" specular="0.7" shininess="0.8"/>',
            '<material name="flame" rgba="1.0 0.55 0.12 0.9" emission="1"/>',
            *meshes,
        ]
    )


def _flasks(spec: WetlabSpec, layout: SceneLayout) -> list[ErlenmeyerSpec]:
    flasks = []
    if layout.flask_xy is not None:
        flasks.append(spec.flask)
    if layout.additive_xy is not None and spec.additive_vessel.name not in [f.name for f in flasks]:
        flasks.append(spec.additive_vessel)
    return flasks


# -- bodies ----------------------------------------------------------------------------------------


def bench_clutter(depth: float, width: float) -> list[str]:
    """Things a lab bench has on it, along the far edge where no arm goes. Seen by the cameras only:
    they have no mass and touch nothing."""
    x = depth - 0.10  # the row stands 10 cm from the far edge
    solid = lambda kind, pos, size, rgba: f'<geom class="visual" type="{kind}" pos="{fmt(pos)}" size="{fmt(size)}" rgba="{rgba}"/>'  # noqa: E731
    y = width / 2
    return [
        # a roll of paper towel
        solid("cylinder", [x, y - 0.14, 0.12], [0.055, 0.12], "0.93 0.92 0.88 1"),
        solid("cylinder", [x, y - 0.14, 0.12], [0.018, 0.122], "0.55 0.45 0.33 1"),
        # a wash bottle with a red cap
        solid("cylinder", [x - 0.02, y - 0.34, 0.07], [0.030, 0.07], "0.92 0.93 0.95 0.75"),
        solid("cylinder", [x - 0.02, y - 0.34, 0.155], [0.016, 0.015], "0.80 0.12 0.12 1"),
        # a media bottle, a third full, with a blue cap
        solid("cylinder", [x, -y + 0.52, 0.03], [0.0385, 0.03], "0.78 0.62 0.25 0.9"),
        solid("cylinder", [x, -y + 0.52, 0.08], [0.040, 0.08], "0.80 0.88 0.92 0.30"),
        solid("cylinder", [x, -y + 0.52, 0.172], [0.022, 0.012], "0.10 0.30 0.70 1"),
        # a box of pipette tips
        solid("box", [x, -y + 0.32, 0.03], [0.042, 0.062, 0.03], "0.15 0.35 0.65 1"),
        solid("box", [x, -y + 0.32, 0.067], [0.044, 0.064, 0.007], "0.75 0.82 0.90 0.6"),
        # a box of gloves
        solid("box", [x, -y + 0.13, 0.035], [0.06, 0.115, 0.035], "0.38 0.30 0.62 1"),
        solid("box", [x, -y + 0.13, 0.0705], [0.022, 0.05, 0.0006], "0.80 0.84 0.95 1"),
        # a marker pen and a timer
        solid("capsule", [x - 0.10, y - 0.50, 0.008], [0.008, 0.06], "0.08 0.08 0.10 1").replace("<geom ", '<geom euler="1.5708 0.44 0" '),
        solid("box", [x - 0.02, y - 0.56, 0.012], [0.03, 0.04, 0.012], "0.92 0.92 0.90 1"),
        solid("box", [x - 0.02, y - 0.56, 0.0245], [0.02, 0.026, 0.0006], "0.25 0.32 0.28 1"),
    ]


def bench_xml(layout: SceneLayout, in_lab: bool = False) -> str:
    """The bench top, the floor and the fixtures. ``in_lab`` changes only what the cameras see: no
    grid on the bench top, a floor the colour of the lab's, and a cabinet under the bench top that
    nothing can touch."""
    depth, width, thickness = layout.bench_size
    fixtures = "".join(
        f'\n    <geom name="{f["name"]}" class="world" type="box" pos="{fmt(f["pos"])}" size="{fmt(f["size"])}" '
        f'rgba="{fmt(f.get("rgba", (0.75, 0.76, 0.78, 1)))}"/>'
        for f in layout.fixtures
    )
    # A 0.1 m grid and the bench-frame axes, drawn on the bench top for whoever reads the pictures.
    grid = []
    for i in range(round(depth / 0.1) + 1):
        grid.append(f'<geom class="visual" type="box" pos="{fmt([i * 0.1, 0, 0.0002])}" size="{fmt([0.0006, width / 2, 0.0002])}" rgba="0.45 0.46 0.48 1"/>')
    for j in range(-round(width / 0.2), round(width / 0.2) + 1):
        grid.append(f'<geom class="visual" type="box" pos="{fmt([depth / 2, j * 0.1, 0.0002])}" size="{fmt([depth / 2, 0.0006, 0.0002])}" rgba="0.45 0.46 0.48 1"/>')
    grid.append('<geom class="visual" type="box" pos="0.05 0 0.0006" size="0.05 0.003 0.0006" rgba="0.90 0.15 0.15 1"/>')
    grid.append('<geom class="visual" type="box" pos="0 0.05 0.0006" size="0.003 0.05 0.0006" rgba="0.15 0.70 0.20 1"/>')
    floor_z, inset = -0.92, 0.04
    if in_lab:
        seen = f'<geom class="visual" type="box" pos="{fmt([depth / 2, 0, (floor_z - thickness) / 2])}" size="{fmt([depth / 2 - inset, width / 2 - inset, (-thickness - floor_z) / 2])}" rgba="0.80 0.76 0.68 1"/>'
        seen += "\n    " + "\n    ".join(bench_clutter(depth, width))
    else:
        seen = "\n    ".join(grid)
    floor_rgba = "0.71 0.62 0.48 1" if in_lab else "0.72 0.71 0.66 1"
    return f"""    <geom name="bench" class="world" type="box" pos="{fmt([depth / 2, 0, -thickness / 2])}" size="{fmt([depth / 2, width / 2, thickness / 2])}" material="bench" friction="0.5 0.003 0.0001"/>
    <geom name="floor" class="world" type="plane" pos="{fmt([0, 0, floor_z])}" size="3 3 0.1" rgba="{floor_rgba}"/>{fixtures}
    {seen}"""


def dish_xml(spec: WetlabSpec, start: DishStart, clearance: float = 0.0002) -> str:
    """Base and lid bodies of one dish. Each carries a free joint and explicit inertia."""
    dish = spec.dish
    r_out, h = dish.base_outer_radius_m, dish.base_height_m
    lr_out, lr_in, lt, lh = dish.lid_outer_radius_m, dish.lid_inner_radius_m, dish.lid_top_m, dish.lid_height_m
    z_base = start.support_z + start.level * (dish.stack_pitch_m + 2 * clearance) + clearance
    base, lid = base_name(start.index), lid_name(start.index)
    friction = f'friction="{fmt([dish.friction, 0.003, 0.0001])}"'
    # The polygon that stands in for the base wall has its faces slightly inside the true radius so
    # that its corners do not bind in the lid.
    base_xml = f"""    <body name="{base}" pos="{fmt([start.xy[0], start.xy[1], z_base])}">
      <freejoint name="{base}"/>
      {_inertial(*dish_base_inertia(dish))}
      {_ring(base + "_wall", r_out - 0.0004, 0.003, 0.0, h, False, "dish_detail").replace('/>', f' {friction}/>')}
      <geom name="{base}_grip" class="dish_simple" type="cylinder" pos="0 0 {fmt([h / 2])}" size="{fmt([r_out, h / 2])}" {friction}/>
      <geom name="{base}_visual" class="visual" type="mesh" mesh="dish_base_visual" material="polystyrene"/>
      <geom name="{base}_agar" class="visual" type="cylinder" pos="0 0 {fmt([dish.base_floor_m + 0.0005])}" size="{fmt([dish.inner_radius_m * 0.02, 0.0005])}" material="agar"/>
      {_contents_body(contents_name(base), *dish_contents_inertia(dish, 0.0))}
    </body>"""
    if start.lid_on:
        lid_pos = (start.xy[0], start.xy[1], z_base + dish.lid_seat_offset_m + clearance)
    else:
        assert start.lid_xy is not None, "a dish without its lid needs lid_xy"
        lid_pos = (start.lid_xy[0], start.lid_xy[1], start.support_z + clearance)
    lid_xml = f"""    <body name="{lid}" pos="{fmt(lid_pos)}">
      <freejoint name="{lid}"/>
      {_inertial(*dish_lid_inertia(dish))}
      {_ring(lid + "_skirt", lr_in, 0.0015, 0.0, lh - lt, True, "dish_detail").replace('/>', f' {friction}/>')}
      <geom name="{lid}_top" class="dish_detail" type="cylinder" pos="0 0 {fmt([lh - lt / 2])}" size="{fmt([lr_out, lt / 2])}" {friction}/>
      <geom name="{lid}_grip" class="dish_simple" type="cylinder" pos="0 0 {fmt([lh / 2])}" size="{fmt([lr_out, lh / 2])}" {friction}/>
      <geom name="{lid}_visual" class="visual" type="mesh" mesh="dish_lid_visual" material="polystyrene"/>
    </body>"""
    return base_xml + "\n" + lid_xml


def sealable_faces(spec: WetlabSpec, layout: "SceneLayout") -> list[dict]:
    """Flat smooth faces a suction cup can seal to: body name, centre and outward normal in the body frame, radius."""
    dish = spec.dish
    faces = []
    for start in layout.dishes:
        faces.append({"body": lid_name(start.index), "pos": (0.0, 0.0, dish.lid_height_m), "normal": (0.0, 0.0, 1.0), "radius": dish.lid_outer_radius_m})
        faces.append({"body": base_name(start.index), "pos": (0.0, 0.0, 0.0), "normal": (0.0, 0.0, -1.0), "radius": dish.base_outer_radius_m})
    return faces


def flask_xml(flask: ErlenmeyerSpec, body: str, xy: tuple[float, float], liquid_ml: float, feet: int = 8) -> str:
    (z0, rb_in), (zs, _), (zr, _) = flask.inner_profile()
    (_, rb), (_, rn), _ = flask.outer_profile()
    foot_r, lift = 0.0025, 0.0003
    feet_xml = "\n      ".join(
        f'<geom name="{body}_foot_{k}" class="flask" type="sphere" size="{foot_r}" group="3" rgba="0.2 0.6 0.9 0.25" '
        f'pos="{fmt([(rb - 0.006) * math.cos(2 * math.pi * k / feet), (rb - 0.006) * math.sin(2 * math.pi * k / feet), foot_r - lift])}" {{F}}/>'
        for k in range(feet)
    )
    friction = f'friction="{fmt([flask.friction, 0.003, 0.0001])}"'
    level, r_level = flask_level(flask, max(liquid_ml, 1e-3))
    return f"""    <body name="{body}" pos="{fmt([xy[0], xy[1], lift])}">
      <freejoint name="{body}"/>
      {_inertial(*flask_inertia(flask, 0.0))}
      <geom name="{body}_cone" class="flask" type="mesh" mesh="{flask.name}_cone" group="3" rgba="0.2 0.6 0.9 0.25" {friction}/>
      <geom name="{body}_neck" class="flask" type="cylinder" pos="0 0 {fmt([(zs + zr) / 2])}" size="{fmt([rn, (zr - zs) / 2])}" group="3" rgba="0.2 0.6 0.9 0.25" {friction}/>
      <geom name="{body}_bead" class="flask" type="cylinder" pos="0 0 {fmt([zr - RIM_BEAD_HEIGHT_M / 2])}" size="{fmt([rn + RIM_BEAD_M, RIM_BEAD_HEIGHT_M / 2])}" group="3" rgba="0.2 0.6 0.9 0.25" {friction}/>
      {feet_xml.replace("{F}", friction)}
      <geom name="{body}_visual" class="visual" type="mesh" mesh="{flask.name}_visual" material="glass"/>
      <geom name="{body}_liquid" class="visual" type="cylinder" pos="0 0 {fmt([(z0 + level) / 2])}" size="{fmt([(rb_in + r_level) / 2 * 0.97, max((level - z0) / 2, 1e-4)])}" material="agar"/>
      {_contents_body(contents_name(body), *flask_contents_inertia(flask, liquid_ml))}
    </body>"""


def lamp_xml(xy: tuple[float, float]) -> str:
    return f"""    <body name="alcohol_lamp" pos="{fmt([xy[0], xy[1], 0])}">
      <geom name="alcohol_lamp" class="flask" type="cylinder" pos="0 0 {LAMP_HEIGHT_M / 2}" size="{LAMP_RADIUS_M} {LAMP_HEIGHT_M / 2}" material="glass"/>
      <geom name="alcohol_lamp_flame" class="visual" type="ellipsoid" pos="0 0 {LAMP_HEIGHT_M + 0.03}" size="0.007 0.007 0.022" material="flame"/>
    </body>"""


def labware_xml(spec: WetlabSpec, layout: SceneLayout, agar_ml: float | None = None, additive_ml: float | None = None) -> str:
    """All labware bodies for ``layout`` (bench not included)."""
    protocol = spec.protocol
    parts = [dish_xml(spec, start) for start in layout.dishes]
    if layout.flask_xy is not None:
        parts.append(flask_xml(spec.flask, "flask", layout.flask_xy, protocol.agar_volume_ml if agar_ml is None else agar_ml))
    if layout.additive_xy is not None:
        volume = protocol.additive_volume_ml if additive_ml is None else additive_ml
        parts.append(flask_xml(spec.additive_vessel, "additive_vessel", layout.additive_xy, volume, feet=6))
    if layout.lamp_xy is not None:
        parts.append(lamp_xml(layout.lamp_xy))
    return "\n".join(parts)


def scene_xml(
    spec: WetlabSpec, layout: SceneLayout, robot_bodies: str = "", robot_extras: str = "", timestep: float = 0.002, markers: str = "", backdrop: str | None = None
) -> str:
    """A complete MJCF model: bench, labware and (optionally) a compiled robot and task markers.

    ``backdrop`` is a folder with six pictures (``SKY_FACES``) that the cameras see far behind the
    bench in place of the plain sky; the grid drawn on the bench top goes away with it. Nothing
    that is simulated changes.
    """
    return f"""<mujoco model="wetlab_bench">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="10">
    <flag multiccd="enable" sleep="enable"/>
  </option>
  <size memory="256M"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.50 0.50 0.50" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05"/>
    <map znear="0.01"/>
  </visual>
{defaults_xml()}
  <asset>
    {assets_xml(spec, layout, backdrop)}
  </asset>
  <worldbody>
    <light name="key" pos="0.2 -0.6 1.6" dir="0.1 0.4 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <light name="fill" pos="0.9 0.8 1.4" dir="-0.4 -0.5 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <camera name="overview" pos="-0.55 -0.85 0.75" xyaxes="0.84 -0.54 0 0.26 0.40 0.88" fovy="42"/>
    <camera name="top" pos="0.35 0 1.6" xyaxes="0 -1 0 1 0 0" fovy="42"/>
    <camera name="front" pos="-0.9 0 0.35" xyaxes="0 -1 0 0.2 0 0.98" fovy="42"/>
    <camera name="side" pos="0.35 -1.3 0.35" xyaxes="1 0 0 0 0.2 0.98" fovy="42"/>
{bench_xml(layout, in_lab=backdrop is not None)}
{labware_xml(spec, layout)}
{markers}
{robot_bodies}
  </worldbody>
{robot_extras}
</mujoco>
"""
