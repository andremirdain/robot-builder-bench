"""The rover deck (``chassis``) and user-defined FDM prints (``printed``).

``chassis`` is drawn as a small research-rover double deck: two laser-cut, bead-blasted and clear
anodised aluminium plates held apart by brass hex standoffs with flush countersunk screws, a
staggered M3 hole pattern, adjustment slots, grommeted cable pass-throughs, and a flat battery pack
and power board in the bay between the plates. Both port faces (top and underside) are the flat
outer faces of the two plates; every screw head sits just below flush.

``printed`` slices every shape of the part along the part's +Z (the build direction: the base port
is the bed) on one common layer grid, so the layer lines of all shapes run level whatever the
orientation of each shape: upright boxes and cylinders become stacks of beads with rounded vertical
corners, a first-layer chamfer, a seam, perimeter loops and 45 degree top infill lines; spheres and
tilted shapes are stair-stepped as a slicer would.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, extrude, lathe, loft, rectangle
from robot_builder.shapes import ShapeError, clean_outline, hull_faces, outline_thickness
from robot_builder.shapes import triangulate as _ears

MATERIALS.setdefault("deck_anodised", ((0.74, 0.76, 0.79, 1.0), 0.60, 0.65, 0.06))  # bead-blasted, clear anodised sheet
PBR.setdefault("deck_anodised", (1.0, 0.48))
MATERIALS.setdefault("lipo_wrap", ((0.08, 0.20, 0.55, 1.0), 0.45, 0.60, 0.04))  # shrink-wrapped battery pack
PBR.setdefault("lipo_wrap", (0.0, 0.30))

TAU = 2.0 * math.pi


# -- small helpers ---------------------------------------------------------------------------------


def _rot(euler) -> np.ndarray:
    """Intrinsic x-y-z Euler angles in degrees, as ``Mesh.moved`` and ``GeomSpec.euler``."""
    ax, ay, az = (math.radians(float(a)) for a in euler)
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rx @ ry @ rz


def _clean(mesh: Mesh | None) -> Mesh | None:
    """Without faces of no area (rings that close to a point leave some)."""
    if mesh is None or len(mesh.faces) == 0:
        return None
    v, f = mesh.vertices, mesh.faces
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    keep = area > 1e-13
    if not keep.any():
        return None
    return Mesh(v, f[keep], mesh.material)


def _flipped(mesh: Mesh) -> Mesh:
    return Mesh(mesh.vertices, mesh.faces[:, ::-1].copy(), mesh.material)


def _ring3(points2, z) -> np.ndarray:
    points2 = np.asarray(points2, dtype=float)
    return np.column_stack([points2, np.full(len(points2), float(z))])


def _fan(polygon, z: float, up: bool, material: str) -> Mesh:
    """A convex polygon (counter-clockwise) as a flat face at height z."""
    polygon = np.asarray(polygon, dtype=float)
    n = len(polygon)
    vertices = np.concatenate([_ring3(polygon, z), [[*polygon.mean(axis=0), z]]])
    i = np.arange(n)
    j = (i + 1) % n
    faces = np.stack([np.full(n, n), i, j], axis=1) if up else np.stack([np.full(n, n), j, i], axis=1)
    return Mesh(vertices, faces, material)


def _beads(a: np.ndarray, b: np.ndarray, c: np.ndarray, material: str) -> Mesh:
    """Rounded beads: for each of L beads three rings (L, n, 3) - groove, crown, groove - skinned
    with the crown shared (shades round) and the grooves not (a crisp crease between beads)."""
    count, n, _ = a.shape
    vertices = np.concatenate([a, b, c], axis=1)
    i = np.arange(n)
    j = (i + 1) % n
    one = np.concatenate([np.stack([i, j, n + j], 1), np.stack([i, n + j, n + i], 1), np.stack([n + i, n + j, 2 * n + j], 1), np.stack([n + i, 2 * n + j, 2 * n + i], 1)])
    faces = one[None] + (3 * n * np.arange(count))[:, None, None]
    return Mesh(vertices.reshape(-1, 3), faces.reshape(-1, 3), material)


# -- chassis: plates with real holes -----------------------------------------------------------------


def _stadium(length: float, radius: float, arc: int, along_y: bool = False) -> np.ndarray:
    """A slot: two half circles ``length`` apart, counter-clockwise about the origin."""
    angles = np.linspace(-math.pi / 2, math.pi / 2, arc + 1)
    right = np.column_stack([length / 2 + radius * np.cos(angles), radius * np.sin(angles)])
    points = np.concatenate([right, -right])
    if along_y:
        points = np.column_stack([-points[:, 1], points[:, 0]])
    return points


def _ring_patch(centre, half, outline) -> tuple[np.ndarray, np.ndarray]:
    """The flat face between a rectangle (centre, half sizes) and a hole in it. ``outline`` is the
    hole about the rectangle's centre, counter-clockwise and star-shaped. 2D vertices and
    counter-clockwise triangles."""
    hw, hh = half
    n = len(outline)
    reach = 1.0 / np.maximum(np.abs(outline[:, 0]) / hw, np.abs(outline[:, 1]) / hh)
    outer = outline * reach[:, None]
    corners = np.array([[hw, hh], [-hw, hh], [-hw, -hh], [hw, -hh]])
    vertices = np.concatenate([outline, outer, corners]) + np.asarray(centre, dtype=float)
    i = np.arange(n)
    j = (i + 1) % n
    faces = [np.stack([i, n + i, n + j], 1), np.stack([i, n + j, j], 1)]
    angle = np.arctan2(outline[:, 1], outline[:, 0])
    span = (angle[j] - angle) % TAU
    gaps: dict[int, list] = {}
    for k, corner in enumerate(corners):
        behind = (math.atan2(corner[1], corner[0]) - angle) % TAU
        hit = np.nonzero((behind < span) & (span > 1e-12))[0]
        if len(hit):
            gaps.setdefault(int(hit[0]), []).append((float(behind[hit[0]]), 2 * n + k))
    for at, inside in gaps.items():  # the rectangle's corners between two spokes: a fan from the first spoke
        chain = [index for _, index in sorted(inside)] + [n + int(j[at])]
        faces.append(np.array([[n + at, first, second] for first, second in zip(chain[:-1], chain[1:])]))
    return vertices, np.concatenate(faces)


def _deck(lx, ly, z0, z1, radius, bevel, xs, ys, features, material) -> list[Mesh]:
    """A plate with rounded corners, broken edges and true holes. The plate is tiled by the grid
    ``xs`` x ``ys``; each feature takes a block of cells ``(i0, i1, j0, j1)`` (inclusive) and cuts
    ``outline(d)`` (the hole grown by d) through it along ``profile`` = [(d, z), ...] from the top
    face down to the bottom face."""
    hx, hy, r = lx / 2 - bevel, ly / 2 - bevel, radius - bevel
    nx, ny = len(xs) - 1, len(ys) - 1
    taken = np.zeros((nx, ny), dtype=bool)
    out = []
    plans = {"top": ([], [], 0), "bottom": ([], [], 0)}  # 2D vertices, faces, vertex count

    def add(which, vertices, faces):
        store = plans[which]
        store[0].append(np.asarray(vertices, dtype=float))
        store[1].append(np.asarray(faces, dtype=int) + store[2])
        plans[which] = (store[0], store[1], store[2] + len(vertices))

    def quad(x0, x1, y0, y1):
        for which in plans:
            add(which, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [[0, 1, 2], [0, 2, 3]])

    for feature in features:
        i0, i1, j0, j1 = feature["block"]
        taken[i0 : i1 + 1, j0 : j1 + 1] = True
        centre = np.array([(xs[i0] + xs[i1 + 1]) / 2, (ys[j0] + ys[j1 + 1]) / 2])
        half = ((xs[i1 + 1] - xs[i0]) / 2, (ys[j1 + 1] - ys[j0]) / 2)
        profile = feature["profile"]
        for which, d in (("top", profile[0][0]), ("bottom", profile[-1][0])):
            add(which, *_ring_patch(centre, half, feature["outline"](d)))
        wall = loft([(feature["outline"](d) + centre, z) for d, z in reversed(profile)], material, smooth=True, cap=False)
        out.append(_flipped(wall))
    for i in range(nx):
        for j in range(ny):
            if not taken[i, j]:
                quad(xs[i], xs[i + 1], ys[j], ys[j + 1])
    # the border: four strips and four rounded corners
    quad(-(hx - r), hx - r, hy - r, hy)
    quad(-(hx - r), hx - r, -hy, -(hy - r))
    quad(hx - r, hx, -(hy - r), hy - r)
    quad(-hx, -(hx - r), -(hy - r), hy - r)
    steps = 8
    for cx, cy, start in ((hx - r, -hy + r, -90.0), (hx - r, hy - r, 0.0), (-hx + r, hy - r, 90.0), (-hx + r, -hy + r, 180.0)):
        angles = np.radians(start + 90.0 * np.arange(steps + 1) / steps)
        arc = np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])
        k = np.arange(steps)
        for which in plans:
            add(which, np.concatenate([[[cx, cy]], arc]), np.stack([np.zeros(steps, dtype=int), 1 + k, 2 + k], 1))
    for which, z, up in (("top", z1, True), ("bottom", z0, False)):
        vertices, faces, _ = plans[which]
        faces = np.concatenate(faces)
        out.append(Mesh(_ring3(np.concatenate(vertices), z), faces if up else faces[:, ::-1].copy(), material))

    def edge(d):
        return rectangle(lx - 2 * d, ly - 2 * d, radius - d, steps)

    out.append(loft([(edge(bevel), z0), (edge(0.0), z0 + bevel), (edge(0.0), z1 - bevel), (edge(bevel), z1)], material, smooth=True, cap=False))
    return out


def _flat_screw(head: float, neck: float, depth: float, material: str = "screw") -> Mesh:
    """A countersunk socket screw: the top of its head on z = 0, the cone below, a real hex socket."""
    segments = 24
    lip = min(0.00008, 0.1 * head)
    rim = head - lip
    side = lathe([(0, -depth), (neck, -depth), (head, -lip), (rim, 0.0)], segments, material)
    socket, deep = 0.52 * head, min(0.6 * depth, 0.0012)
    angles = TAU * np.arange(segments) / segments
    ring = np.column_stack([rim * np.cos(angles), rim * np.sin(angles), np.zeros(segments)])
    hexagon = np.array([[socket * math.cos(k * math.pi / 3), socket * math.sin(k * math.pi / 3), 0.0] for k in range(6)])
    faces = []
    for k in range(6):
        for m in range(4):
            faces.append((segments + k, 4 * k + m, (4 * k + m + 1) % segments))
        faces.append((segments + k, (4 * k + 4) % segments, segments + (k + 1) % 6))
    top = Mesh(np.concatenate([ring, hexagon]), np.asarray(faces, dtype=int), material)
    outline = hexagon[:, :2]
    well = _flipped(loft([(outline * 0.94, -deep), (outline, 0.0)], material, smooth=False, cap=False))
    floor = _fan(outline * 0.94, -deep, True, material)
    vertices, faces, offset = [], [], 0
    for part in (side, top, well, floor):
        vertices.append(part.vertices)
        faces.append(part.faces + offset)
        offset += len(part.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(faces), material)


def _grommet(outer: float, bore: float, z0: float, z1: float) -> Mesh:
    e = min(0.00025, 0.3 * (outer - bore), 0.3 * (z1 - z0))
    return lathe([(bore + e, z0), (outer - e, z0), (outer, z0 + e), (outer, z1 - e), (outer - e, z1), (bore + e, z1), (bore, z1 - e), (bore, z0 + e), (bore + e, z0)], 32, "rubber")


@model("chassis")
def chassis(part_type: str, params: dict, build) -> dict:
    geom = build.geoms[0]
    lx, ly, t = (float(v) for v in geom.size)
    origin = np.asarray(geom.pos, dtype=float) - (0.0, 0.0, t / 2)
    sheet = 0.25 * t  # two 1.5 mm plates and a 3 mm bay at the kit's 6 mm
    gap = t - 2 * sheet
    radius = min(0.004, 0.2 * min(lx, ly))
    bevel = min(0.00025, 0.15 * sheet)
    brk = min(0.00015, 0.1 * sheet)  # the edge break of every hole
    pitch = max(0.010, math.sqrt(lx * ly / 260.0))
    nx = max(2, int(round((lx - 2 * radius) / pitch)))
    ny = max(2, int(round((ly - 2 * radius) / pitch)))
    xs = np.linspace(-(lx / 2 - radius), lx / 2 - radius, nx + 1)
    ys = np.linspace(-(ly / 2 - radius), ly / 2 - radius, ny + 1)
    cell = min(xs[1] - xs[0], ys[1] - ys[0])

    def centre(i0, i1, j0, j1):
        return (xs[i0] + xs[i1 + 1]) / 2, (ys[j0] + ys[j1 + 1]) / 2

    hole = min(0.0016, 0.2 * cell)  # M3 clearance
    head = min(0.0028, 0.36 * cell)
    sink = min(head - hole, sheet - 2 * brk)
    pass_r = min(0.0034, 0.36 * cell)
    slot_r = min(0.0017, 0.2 * cell)

    screws = {(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)}
    if nx >= 9:
        screws |= {(nx // 2, 0), (nx // 2, ny - 1)}
    if ny >= 9:
        screws |= {(0, ny // 2), (nx - 1, ny // 2)}
    passes = {(1, ny // 2), (nx - 2, ny // 2)} if nx >= 5 and ny >= 3 else set()
    slots = []
    if ny >= 5 and nx >= 4:
        for j in (1, ny - 2):
            i = 1
            while i + 1 <= nx - 2:
                slots.append((i, i + 1, j, j))
                i += 3
    slot_length = (xs[2] - xs[0]) - 2 * slot_r - 0.5 * cell if nx >= 2 else 0.0

    def features(z0, z1, top: bool) -> list[dict]:
        out, used = [], set()

        def plain(d_top, d_bottom):
            return [(d_top, z1), (0.0, z1 - d_top), (0.0, z0 + d_bottom), (d_bottom, z0)]

        for i, j in sorted(screws):
            used.add((i, j))
            out.append({"block": (i, i, j, j), "outline": lambda d: circle(hole + d, 24), "profile": plain(sink, brk) if top else plain(brk, sink)})
        for i, j in sorted(passes):
            if (i, j) in used:
                continue
            used.add((i, j))
            out.append({"block": (i, i, j, j), "outline": lambda d: circle(pass_r + d, 32), "profile": plain(brk, brk)})
        for i0, i1, j0, j1 in slots:
            if any((i, j0) in used for i in (i0, i1)):
                continue
            used.update({(i0, j0), (i1, j0)})
            out.append({"block": (i0, i1, j0, j1), "outline": lambda d: _stadium(slot_length, slot_r + d, 12), "profile": plain(brk, brk)})
        for i in range(nx):
            for j in range(ny):
                if (i, j) in used:
                    continue
                if ((i + j) % 2 == 0) if top else (i % 2 == 0 and j % 2 == 0 and (i + j) % 4 == 0):
                    out.append({"block": (i, i, j, j), "outline": lambda d: circle(hole + d, 16), "profile": plain(brk, brk)})
        return out

    low, high = (0.0, sheet), (t - sheet, t)
    meshes = _deck(lx, ly, *high, radius, bevel, xs, ys, features(*high, True), "deck_anodised")
    meshes += _deck(lx, ly, *low, radius, bevel, xs, ys, features(*low, False), "deck_anodised")

    screw = _flat_screw(head - 0.00004, hole - 0.0001, sink + 0.0001)
    post = extrude(circle(min(0.0029, 0.4 * cell), 6, 30.0), gap, "brass", chamfer=min(0.0002, 0.1 * gap))
    for i, j in sorted(screws):
        x, y = centre(i, i, j, j)
        meshes.append(screw.moved((x, y, t - 0.00005)))
        meshes.append(screw.mirrored(2).moved((x, y, 0.00005)))
        meshes.append(post.moved((x, y, sheet)))
    for i, j in sorted(passes - screws):
        x, y = centre(i, i, j, j)
        bore = pass_r - min(0.0009, 0.3 * pass_r)
        meshes.append(_grommet(pass_r - 0.00002, bore, t - sheet + 0.00008, t - 0.00008).moved((x, y, 0)))
        meshes.append(_grommet(pass_r - 0.00002, bore, 0.00008, sheet - 0.00008).moved((x, y, 0)))

    # the bay between the plates: a flat battery pack and a power board, seen through holes and from the side
    bx, by, bz = 0.42 * lx, 0.40 * ly, gap - 0.0004
    if bz > 0.0008:
        meshes.append(box((bx, by, bz), chamfer=min(0.0006, 0.3 * bz), material="lipo_wrap", round_segments=4).moved((-0.06 * lx, 0, sheet + 0.0001 + bz / 2)))
        meshes.append(box((0.02 * lx + 0.004, 0.5 * by, 0.0001), material="label").moved((-0.06 * lx, 0, sheet + 0.0001 + bz + 0.00005)))
        px, py, pz = 0.15 * lx, 0.36 * ly, min(0.001, 0.35 * gap)
        board_x, board_z = 0.26 * lx, sheet + 0.0006
        meshes.append(box((px, py, pz), chamfer=0.0001, material="pcb").moved((board_x, 0, board_z + pz / 2)))
        chip = min(0.0011, gap - 0.0006 - pz - 0.0003)
        if chip > 0.0003:
            meshes.append(box((0.45 * px, 0.3 * py, chip), chamfer=0.0001, material="plastic_black").moved((board_x, 0.2 * py, board_z + pz + chip / 2)))
            meshes.append(box((0.3 * px, 0.16 * py, chip), chamfer=0.0001, material="plastic_white").moved((board_x, -0.3 * py, board_z + pz + chip / 2)))
            for k in (-1, 0, 1):
                meshes.append(box((0.08 * px, 0.05 * py, 0.6 * chip), chamfer=0.00005, material="gold").moved((board_x + 0.3 * px * k, -0.05 * py, board_z + pz + 0.3 * chip)))
    return {"body": [m.moved(origin) for m in (_clean(m) for m in meshes) if m is not None]}


# -- printed: sliced solids ----------------------------------------------------------------------------

LAYER_M = 0.00035
SHAPE_BUDGET = 26000  # triangles one shape may take before the layers of the whole part get coarser
PART_BUDGET = 39000  # and all shapes of one part together; a free-form shape may take all of it

STYLES = {
    # groove: how deep the crease between two beads is; corner: radius of vertical corners; line: width of a top line
    "pla": {"groove": 0.00007, "corner": 0.0005, "line": 0.00045, "dip": 0.000035, "edge": 0.00012, "drop": 0.00005, "foot": 0.0002},
    "tpu": {"groove": 0.00005, "corner": 0.0009, "line": 0.0005, "dip": 0.000025, "edge": 0.00018, "drop": 0.00007, "foot": 0.00025},
}


def _layers(z0: float, z1: float, base: float, h: float) -> np.ndarray:
    """Layer boundaries between z0 and z1 on the grid base + k h; slivers join their neighbour."""
    first = math.floor((z0 - base) / h + 1e-9) + 1
    lines = base + h * np.arange(first, first + int((z1 - z0) / h) + 2)
    lines = lines[(lines > z0 + 0.35 * h) & (lines < z1 - 0.35 * h)]
    return np.concatenate([[z0], lines, [z1]])


def _flat(polygon, z: float, up: bool, material: str) -> Mesh:
    """Any simple counter-clockwise polygon as a level face: a fan when convex, ear-clipped when not."""
    polygon = np.asarray(polygon, dtype=float)
    edge = np.roll(polygon, -1, axis=0) - polygon
    turn = edge[:, 0] * np.roll(edge[:, 1], -1) - edge[:, 1] * np.roll(edge[:, 0], -1)
    if np.all(turn >= -1e-13):
        return _fan(polygon, z, up, material)
    faces = np.asarray(_ears(polygon), dtype=int).reshape(-1, 3)
    return Mesh(_ring3(polygon, z), faces.copy() if up else faces[:, ::-1].copy(), material)


def _infill(loops, z: float, style: dict, material: str) -> Mesh | None:
    """The top solid layer inside the perimeters: beads at 45 degrees across the region bounded by
    one or more closed loops (even-odd: a second loop inside the first is a hole)."""
    if isinstance(loops, np.ndarray):
        loops = [loops]
    along, across = np.array([math.sqrt(0.5), math.sqrt(0.5)]), np.array([-math.sqrt(0.5), math.sqrt(0.5)])
    p = np.concatenate(loops)
    q = np.concatenate([np.roll(loop, -1, axis=0) for loop in loops])
    s, t, s2, t2 = p @ across, p @ along, q @ across, q @ along
    span = float(s.max() - s.min())
    if span < 2e-4:
        return None
    count = int(min(math.ceil(span / style["line"]), 450))
    us = np.linspace(s.min() + 1e-7, s.max() - 1e-7, 2 * count + 1)
    da, db = s[None, :] - us[:, None], s2[None, :] - us[:, None]
    crossing = (da > 0) != (db > 0)
    f = np.where(crossing, da / np.where(crossing, da - db, 1.0), 0.0)
    tt = t[None, :] + f * (t2 - t)[None, :]
    rows = [np.sort(tt[m][crossing[m]]) for m in range(len(us))]
    low, crown = z - style["dip"], z
    strips = []
    for k in range(count):
        before, middle, after = rows[2 * k], rows[2 * k + 1], rows[2 * k + 2]
        for i in range(0, len(middle) - 1, 2):
            a1, b1 = middle[i], middle[i + 1]
            a0, b0 = (before[i], before[i + 1]) if len(before) == len(middle) else (a1, b1)
            a2, b2 = (after[i], after[i + 1]) if len(after) == len(middle) else (a1, b1)
            strips.append([(us[2 * k], a0, low), (us[2 * k], b0, low), (us[2 * k + 1], a1, crown), (us[2 * k + 1], b1, crown), (us[2 * k + 2], a2, low), (us[2 * k + 2], b2, low)])
    if not strips:
        return None
    flat = np.asarray(strips, dtype=float).reshape(-1, 3)
    vertices = np.column_stack([flat[:, :1] * across + flat[:, 1:2] * along, flat[:, 2]])
    one = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    faces = (one[None] + (6 * np.arange(len(strips)))[:, None, None]).reshape(-1, 3)
    return Mesh(vertices, faces, material)


def _print_top(family, z: float, style: dict, material: str, half: float) -> list[Mesh]:
    """What the nozzle leaves on a level top face: perimeter loops, then diagonal lines."""
    w = style["line"]
    loops = 2 if half > 3.2 * w else (1 if half > 1.7 * w else 0)
    out, d = [], style["edge"]
    floor = z - style["drop"]
    for loop in range(loops):
        a = _ring3(family(d), z - (style["drop"] if loop == 0 else style["dip"]))
        out.append(_beads(a[None], _ring3(family(d + w / 2), z)[None], _ring3(family(d + w), z - style["dip"])[None], material))
        d += w
        floor = z - style["dip"]
    polygon = family(d)
    out.append(_flat(polygon, floor, True, material))
    if loops:
        out.append(_infill(polygon, z, style, material))
    else:
        out.append(_infill(family(d + 0.00002), floor + style["dip"], style, material))
    return out


def _print_prism(family, seam, zs: np.ndarray, bed: bool, style: dict, material: str, rng, half: float) -> list[Mesh]:
    """A shape whose level cross-section is the same at every height: ``family(d)`` is that outline
    shrunk by d (always the same number of points)."""
    count = len(zs) - 1
    crown, groove = family(0.0), family(style["groove"])
    n = len(crown)
    a = np.repeat(groove[None], count, axis=0)
    b = np.repeat(crown[None], count, axis=0)
    c = a.copy()
    if seam is not None:  # where every loop starts and ends: the creases are filled, with a hairline either side
        fill = rng.uniform(0.45, 1.0, count + 1)[:, None]
        blob = groove[seam] + (crown[seam] - groove[seam]) * fill
        a[:, seam], c[:, seam] = blob[:-1], blob[1:]
        scar = family(0.6 * style["groove"])
        for q in ((seam - 1) % n, (seam + 1) % n):
            b[:, q] = scar[q]
    z0, z1 = zs[:-1].copy(), zs[1:].copy()
    zm = 0.5 * (z0 + z1)
    c[-1] = family(style["edge"])  # the rounded shoulder of the last layer
    z1[-1] = zs[-1] - min(style["drop"], 0.3 * (zs[-1] - zs[-2]))
    drop = zs[-1] - z1[-1]
    if bed:  # first layer: squashed on the bed, with the chamfer that keeps the elephant foot in
        a[0] = family(min(style["foot"], 0.45 * (z1[0] - z0[0])))
        zm[0] = z0[0] + 0.62 * (z1[0] - z0[0])

    def lift(rings, heights):
        return np.concatenate([rings, np.broadcast_to(heights[:, None, None], (count, n, 1))], axis=2)

    out = [_beads(lift(a, z0), lift(b, zm), lift(c, z1), material), _flat(a[0], zs[0], False, material)]
    out += _print_top(family, zs[-1], {**style, "drop": drop}, material, half)
    return out


def _circle_family(centre, radius: float):
    """Circles about ``centre`` with three close points at the seam. (family, seam index, points)."""
    n = int(np.clip(TAU * radius / 0.0008, 40, 96))
    angles = TAU * np.arange(n) / n
    at = (5 * n) // 8
    w = min(0.0003 / max(radius, 1e-6), 0.4 * TAU / n)
    angles = np.concatenate([angles[:at], [angles[at] - w, angles[at], angles[at] + w], angles[at + 1 :]])
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    centre = np.asarray(centre, dtype=float)[:2]
    return (lambda d: centre + max(radius - d, 1e-5) * unit), at + 1, n + 2


def _round_corners(polygon: np.ndarray, radius: float, sharp=None, want_mask: bool = False):
    """A polygon with its sharp corners eased, as a nozzle rounds them. ``sharp`` fixes which
    corners are eased (so that a family of offsets keeps one point count)."""
    e1, e2 = polygon - np.roll(polygon, 1, axis=0), np.roll(polygon, -1, axis=0) - polygon
    l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
    u1, u2 = e1 / np.maximum(l1, 1e-12)[:, None], e2 / np.maximum(l2, 1e-12)[:, None]
    if sharp is None:
        sharp = np.sum(u1 * u2, axis=1) < math.cos(math.radians(20.0))
    cut = np.minimum(radius, 0.35 * np.minimum(l1, l2))[:, None]
    pieces = []
    for k in range(len(polygon)):
        if sharp[k]:
            pieces += [polygon[k] - cut[k] * u1[k], polygon[k] + 0.25 * cut[k] * (u2[k] - u1[k]), polygon[k] + cut[k] * u2[k]]
        else:
            pieces.append(polygon[k])
    return (np.asarray(pieces), sharp) if want_mask else np.asarray(pieces)


def _miter(polygon: np.ndarray, d: float) -> np.ndarray:
    """Every edge of a loop moved d to its left (into the material: inward for a counter-clockwise
    outline, outward for a clockwise hole), corners mitred."""
    edge = np.roll(polygon, -1, axis=0) - polygon
    normal = np.column_stack([-edge[:, 1], edge[:, 0]]) / np.maximum(np.linalg.norm(edge, axis=1), 1e-12)[:, None]
    before = np.roll(normal, 1, axis=0)
    return polygon + d * (before + normal) / np.maximum(1.0 + np.sum(before * normal, axis=1), 0.3)[:, None]


def _signed_area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inset(polygon: np.ndarray, d: float) -> np.ndarray:
    """A convex counter-clockwise polygon shrunk by d (towards its middle when it is tiny)."""
    centre = polygon.mean(axis=0)
    edge = np.roll(polygon, -1, axis=0) - polygon
    length = np.maximum(np.linalg.norm(edge, axis=1), 1e-12)
    normal = np.column_stack([-edge[:, 1], edge[:, 0]]) / length[:, None]  # inward
    room = float(np.min(np.sum((centre - polygon) * normal, axis=1)))
    if room < 3.0 * d:
        return centre + (polygon - centre) * (1.0 - min(0.5, d / max(room, 1e-9)))
    before = np.roll(normal, 1, axis=0)
    return polygon + d * (before + normal) / np.maximum(1.0 + np.sum(before * normal, axis=1), 0.3)[:, None]


def _slice(vertices: np.ndarray, edges: np.ndarray, z: float) -> np.ndarray | None:
    """The level cross-section of a convex polyhedron: a counter-clockwise polygon, or None."""
    za, zb = vertices[edges[:, 0], 2] - z, vertices[edges[:, 1], 2] - z
    cut = za * zb < 0
    if int(cut.sum()) < 3:
        return None
    f = (za[cut] / (za[cut] - zb[cut]))[:, None]
    points = vertices[edges[cut, 0], :2] + f * (vertices[edges[cut, 1], :2] - vertices[edges[cut, 0], :2])
    centre = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))]
    points = points[np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > 2e-6]
    return points if len(points) >= 3 else None


def _print_sliced(vertices, edges, zs: np.ndarray, style: dict, material: str, rng, lines: bool = False) -> list[Mesh]:
    """Any convex solid at any tilt: one bead per layer around its cross-section at mid-height, the
    steps between layers closed level, as stair-stepping looks on a real print. ``lines`` tops the
    last layer with infill lines."""
    out = []
    toward = np.array([-0.6, -0.8])
    last = len(zs) - 2
    for k, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
        polygon = _slice(vertices, edges, 0.5 * (z0 + z1) + 1.3e-7)
        if polygon is None:
            continue
        polygon = _round_corners(polygon, style["corner"])
        groove = _inset(polygon, style["groove"])
        seam = int(np.argmax(polygon @ toward))
        low, high = groove.copy(), groove.copy()
        low[seam] = groove[seam] + (polygon[seam] - groove[seam]) * rng.uniform(0.45, 1.0)
        high[seam] = groove[seam] + (polygon[seam] - groove[seam]) * rng.uniform(0.45, 1.0)
        top = z1 - style["dip"] if lines and k == last else z1
        out.append(_beads(_ring3(low, z0)[None], _ring3(polygon, 0.5 * (z0 + z1))[None], _ring3(high, top)[None], material))
        out.append(_fan(low, z0, False, material))
        out.append(_fan(high, top, True, material))
        if lines and k == last:
            out.append(_infill(high, z1, style, material))
    return out


def _print_sphere(centre, radius: float, zs: np.ndarray, style: dict, material: str, rng) -> list[Mesh]:
    out = []
    count = len(zs) - 1

    def at(z):
        return math.sqrt(max(radius * radius - (z - centre[2]) ** 2, 0.0))

    for k, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
        zm = 0.5 * (z0 + z1)
        rm = at(zm)
        family, seam, _ = _circle_family(centre, max(rm, 1e-5))
        ra, rc = max(at(z0) - style["groove"], 0.0), max(at(z1) - style["groove"], 0.0)
        if k == 0 and ra < 0.75 * rm:  # the little flat the first layer leaves at the pole
            ra = 0.75 * rm
            out.append(_fan(family(rm - ra), z0, False, material))
        if k == count - 1 and rc < 0.75 * rm:
            rc = 0.75 * rm
            out.append(_fan(family(rm - rc), z1, True, material))
        a, c = family(rm - ra), family(rm - rc)
        if ra > 1e-4 and rc > 1e-4:
            crown = family(0.0)[seam]
            a[seam] += (crown * (ra + style["groove"]) / rm - (crown - np.asarray(centre)[:2]) * 0 - a[seam]) * 0.0  # keep the pole rings round
            a[seam] = np.asarray(centre)[:2] + (a[seam] - np.asarray(centre)[:2]) * (1.0 + style["groove"] * rng.uniform(0.45, 1.0) / ra)
            c[seam] = np.asarray(centre)[:2] + (c[seam] - np.asarray(centre)[:2]) * (1.0 + style["groove"] * rng.uniform(0.45, 1.0) / rc)
        out.append(_beads(_ring3(a, z0)[None], _ring3(family(0.0), zm)[None], _ring3(c, z1)[None], material))
    return out


def _box_solid(size, rotation, pos):
    corners = np.array([[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)]) * np.asarray(size, dtype=float)
    edges = np.array([(p, q) for p in range(8) for q in range(p + 1, 8) if bin(p ^ q).count("1") == 1])
    return corners @ rotation.T + pos, edges


def _cylinder_solid(radius, length, rotation, pos, sides: int = 40):
    angles = TAU * np.arange(sides) / sides
    ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    vertices = np.concatenate([np.column_stack([ring, np.full(sides, -length / 2)]), np.column_stack([ring, np.full(sides, length / 2)])])
    i = np.arange(sides)
    j = (i + 1) % sides
    edges = np.concatenate([np.stack([i, i + sides], 1), np.stack([i, j], 1), np.stack([i + sides, j + sides], 1)])
    return vertices @ rotation.T + pos, edges


def _plan(geom) -> dict:
    """How one collision shape is printed: its height range and a rough count of triangles per layer."""
    rotation, pos = _rot(geom.euler), np.asarray(geom.pos, dtype=float)
    if geom.shape == "hull":  # a convex piece drawn on its own (only when its shape's description is missing)
        return _hull_plan(geom.points, rotation, pos, False)
    if geom.shape == "sphere":
        r = float(geom.size[0])
        return {"kind": "sphere", "pos": pos, "radius": r, "z": (pos[2] - r, pos[2] + r), "per_layer": 4 * (int(np.clip(TAU * r / 0.0008, 40, 96)) + 2)}
    if geom.shape == "cylinder":
        r, length = float(geom.size[0]), float(geom.size[1])
        if abs(rotation[2, 2]) > 0.99999:
            return {"kind": "disc", "pos": pos, "radius": r, "z": (pos[2] - length / 2, pos[2] + length / 2), "per_layer": 4 * (int(np.clip(TAU * r / 0.0008, 40, 96)) + 2)}
        reach = abs(rotation[2, 2]) * length / 2 + r * math.sqrt(max(1.0 - rotation[2, 2] ** 2, 0.0))
        vertices, edges = _cylinder_solid(r, length, rotation, pos)
        return {"kind": "sliced", "solid": (vertices, edges), "z": (pos[2] - reach, pos[2] + reach), "per_layer": 6 * 46}
    size = np.asarray(geom.size, dtype=float)
    up = int(np.argmax(np.abs(rotation[2])))
    if abs(rotation[2, up]) > 0.99999:
        first, second = [k for k in range(3) if k != up]
        ea, eb = rotation[:2, first].copy(), rotation[:2, second].copy()
        if ea[0] * eb[1] - ea[1] * eb[0] < 0:
            eb = -eb
        return {"kind": "block", "pos": pos, "axes": (ea, eb), "extent": (size[first], size[second]), "z": (pos[2] - size[up] / 2, pos[2] + size[up] / 2), "per_layer": 4 * 20}
    reach = 0.5 * float(np.sum(np.abs(rotation[2]) * size))
    return {"kind": "sliced", "solid": _box_solid(size, rotation, pos), "z": (pos[2] - reach, pos[2] + reach), "per_layer": 6 * 18}


# -- printed: free-form shapes (hulls, extruded outlines, turned profiles) -----------------------------


def _hull_plan(points, rotation, pos, lines: bool) -> dict:
    points = [tuple(float(v) for v in point) for point in points]
    edges = sorted({(min(a, b), max(a, b)) for face in hull_faces(points) for a, b in zip(face, face[1:] + face[:1])})
    vertices = np.asarray(points, dtype=float) @ rotation.T + pos
    used = sorted({i for edge in edges for i in edge})
    return {"kind": "sliced", "solid": (vertices, np.asarray(edges, dtype=int)), "lines": lines, "z": (float(vertices[used, 2].min()), float(vertices[used, 2].max())), "per_layer": 6 * 3 * min(len(used), 14)}


def _inset_ok(outline: np.ndarray, d: float) -> bool:
    """Whether the outline can be shrunk by d without an edge turning round or two walls meeting."""
    moved = _miter(outline, d)
    if np.any(np.sum((np.roll(outline, -1, axis=0) - outline) * (np.roll(moved, -1, axis=0) - moved), axis=1) <= 0):
        return False
    try:
        return _signed_area(moved) > 0 and len(clean_outline(moved)) == len(outline)
    except ShapeError:
        return False


def _tidy(loop: np.ndarray) -> np.ndarray | None:
    """A loop without repeated points and without points along a straight run."""
    loop = loop[np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1) > 2e-6]
    if len(loop) < 3:
        return None
    e1, e2 = loop - np.roll(loop, 1, axis=0), np.roll(loop, -1, axis=0) - loop
    u1, u2 = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-12)[:, None], e2 / np.maximum(np.linalg.norm(e2, axis=1), 1e-12)[:, None]
    straight = (np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]) < 0.01) & (np.sum(u1 * u2, axis=1) > 0)
    loop = loop[~straight]
    return loop if len(loop) >= 3 else None


def _mesh_loops(vertices: np.ndarray, faces: np.ndarray, z: float) -> list:
    """The level cross-section of a closed triangle mesh (faces counter-clockwise from outside): its
    loops as (n, 2) arrays with the material on their left (outlines counter-clockwise, holes clockwise)."""
    above = vertices[:, 2] > z
    side = above[faces]
    count = side.sum(axis=1)
    hit = (count == 1) | (count == 2)
    if not hit.any():
        return []
    tri, side = faces[hit], side[hit]
    lone = np.where((side.sum(axis=1) == 1)[:, None], side, ~side)
    first = np.argmax(lone, axis=1)
    rows = np.arange(len(tri))
    a, b, c = tri[rows, first], tri[rows, (first + 1) % 3], tri[rows, (first + 2) % 3]

    def cut(i, j):
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        f = (z - vertices[lo, 2]) / (vertices[hi, 2] - vertices[lo, 2])
        return vertices[lo, :2] + f[:, None] * (vertices[hi, :2] - vertices[lo, :2]), lo.astype(np.int64) * len(vertices) + hi

    (p_ab, k_ab), (p_ca, k_ca) = cut(a, b), cut(c, a)
    normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
    forward = np.sum((p_ca - p_ab) * np.column_stack([-normal[:, 1], normal[:, 0]]), axis=1) > 0
    start, end = np.where(forward, k_ab, k_ca), np.where(forward, k_ca, k_ab)
    point = np.where(forward[:, None], p_ab, p_ca)
    follow = {int(s): (int(e), p) for s, e, p in zip(start, end, point)}
    loops = []
    while follow:
        key = begin = next(iter(follow))
        points = []
        while key in follow:
            key, p = follow.pop(key)
            points.append(p)
        if key == begin and len(points) >= 3:
            loops.append(np.asarray(points))
    return loops


def _inside(point, polygon: np.ndarray) -> bool:
    x, y = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = (y > point[1]) != (y2 > point[1])
    at = x + (point[1] - y) / np.where(cross, y2 - y, 1.0) * (x2 - x)
    return bool(np.sum(cross & (at > point[0])) % 2)


def _zip_faces(outer: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Triangles (indices into outer, then hole) of the level face between a counter-clockwise loop
    and a clockwise hole in it, both taken as rings about the middle of the hole. Counter-clockwise."""
    n, m = len(outer), len(hole)
    centre = hole.mean(axis=0)
    back = np.arange(m)[::-1]
    ao = np.arctan2(outer[:, 1] - centre[1], outer[:, 0] - centre[0])
    ai = np.arctan2(hole[back, 1] - centre[1], hole[back, 0] - centre[0])
    oo = (int(np.argmin(ao)) + np.arange(n + 1)) % n
    ii = (int(np.argmin(ai)) + np.arange(m + 1)) % m
    co = ao[oo[0]] + np.concatenate([[0.0], np.cumsum(np.diff(ao[oo]) % TAU)])
    ci = ai[ii[0]] + np.concatenate([[0.0], np.cumsum(np.diff(ai[ii]) % TAU)])
    ii = back[ii]
    faces, i, j = [], 0, 0
    while i < n or j < m:
        if j >= m or (i < n and co[i + 1] <= ci[j + 1]):
            faces.append((oo[i], oo[i + 1], n + ii[j]))
            i += 1
        else:
            faces.append((oo[i], n + ii[j + 1], n + ii[j]))
            j += 1
    return np.asarray(faces, dtype=int)


def _print_mesh(vertices, faces, zs: np.ndarray, style: dict, material: str, rng) -> list[Mesh]:
    """Any closed solid at any tilt, concave or hollow: per layer one bead round every loop of its
    cross-section at mid-height, the steps between layers closed level, lines on the last layer."""
    out = []
    toward = np.array([-0.6, -0.8])
    g = style["groove"]
    last = len(zs) - 2
    for k, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
        top = z1 - style["dip"] if k == last else z1
        outers, holes = [], []
        for loop in _mesh_loops(vertices, faces, 0.5 * (z0 + z1) + 1.3e-7):
            loop = _tidy(loop)
            if loop is None:
                continue
            area = _signed_area(loop)
            if abs(area) < 2e-8:
                continue
            crown = _round_corners(loop, style["corner"])
            centre = crown.mean(axis=0)
            groove = centre + (crown - centre) * 0.75 if abs(area) < (12 * g) ** 2 else _miter(crown, g)
            low, high = groove.copy(), groove.copy()
            if area > 0:
                seam = int(np.argmax(crown @ toward))
                low[seam] = groove[seam] + (crown[seam] - groove[seam]) * rng.uniform(0.45, 1.0)
                high[seam] = groove[seam] + (crown[seam] - groove[seam]) * rng.uniform(0.45, 1.0)
            out.append(_beads(_ring3(low, z0)[None], _ring3(crown, 0.5 * (z0 + z1))[None], _ring3(high, top)[None], material))
            (outers if area > 0 else holes).append((low, high))
        for low, high in outers:
            mine = [hole for hole in holes if _inside(hole[0][0], low)]
            if mine:
                ring = _zip_faces(low, mine[0][0])
                out.append(Mesh(_ring3(np.concatenate([low, mine[0][0]]), z0), ring[:, ::-1].copy(), material))
                out.append(Mesh(_ring3(np.concatenate([high, mine[0][1]]), top), ring, material))
                continue
            bottom = _flat(low, z0, False, material)
            lid = bottom.vertices.copy()
            lid[: len(high), :2], lid[:, 2] = high, top
            out += [bottom, Mesh(lid, bottom.faces[:, ::-1].copy(), material)]
            if k == last:
                out.append(_infill(high, z1, style, material))
    return out


def _extrude_solid(outline: np.ndarray, height: float, rotation, pos):
    n = len(outline)
    local = np.concatenate([np.column_stack([outline, np.zeros(n)]), np.column_stack([outline, np.full(n, height)])])
    i = np.arange(n)
    j = (i + 1) % n
    ears = np.asarray(_ears(outline), dtype=int).reshape(-1, 3)
    faces = np.concatenate([np.stack([i, j, n + j], 1), np.stack([i, n + j, n + i], 1), ears[:, ::-1], ears + n])
    return local @ rotation.T + pos, faces


def _revolve_solid(profile: np.ndarray, angle: float, rotation, pos):
    full = angle >= 359.999
    steps = max(3, int(math.ceil(48 * angle / 360.0)))
    theta = TAU * np.arange(steps) / steps if full else np.linspace(0.0, math.radians(angle), steps + 1)
    count = len(theta)
    ids = np.zeros((len(profile), count), dtype=int)
    local = []
    for i, (r, z) in enumerate(profile):
        if r < 1e-9:
            ids[i, :] = len(local)
            local.append((0.0, 0.0, z))
        else:
            for a in range(count):
                ids[i, a] = len(local)
                local.append((r * math.cos(theta[a]), r * math.sin(theta[a]), z))
    faces = []
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        for a in range(count if full else count - 1):
            b = (a + 1) % count
            for tri in ((ids[i, a], ids[i, b], ids[j, b]), (ids[i, a], ids[j, b], ids[j, a])):
                if len(set(tri)) == 3:
                    faces.append(tri)
    if not full:
        for p, q, s in _ears(profile):
            faces += [(ids[p, 0], ids[q, 0], ids[s, 0]), (ids[p, -1], ids[s, -1], ids[q, -1])]
    return np.asarray(local, dtype=float) @ rotation.T + pos, np.asarray(faces, dtype=int)


def _plan_free(spec: dict, geom) -> dict:
    """How a hull, an extruded outline or a turned profile is printed, from its own description."""
    rotation, pos = _rot(geom.euler), np.asarray(geom.pos, dtype=float)
    kind = spec["type"]
    if kind == "hull":
        return _hull_plan(spec["points"], rotation, pos, True)
    if kind == "extrude":
        outline, height = clean_outline(spec["outline"]), float(spec["height"])
        n = len(outline)
        if abs(rotation[2, 2]) > 0.99999:
            level = (np.column_stack([outline, np.zeros(n)]) @ rotation.T + pos)[:, :2]
            if _signed_area(level) < 0:
                level = level[::-1].copy()
            z = (pos[2], pos[2] + height) if rotation[2, 2] > 0 else (pos[2] - height, pos[2])
            return {"kind": "outline", "outline": level, "z": z, "per_layer": 4 * 3 * n}
        vertices, faces = _extrude_solid(outline, height, rotation, pos)
        return {"kind": "mesh", "solid": (vertices, faces), "z": (float(vertices[:, 2].min()), float(vertices[:, 2].max())), "per_layer": 6 * 3 * n}
    profile = clean_outline(spec["profile"], "profile")
    profile[:, 0] = np.maximum(profile[:, 0], 0.0)
    angle = float(spec.get("angle", 360.0))
    if abs(rotation[2, 2]) > 0.99999:
        ex, ey = rotation[:2, 0].copy(), rotation[:2, 1].copy()
        if rotation[2, 2] < 0:  # upside down: the same solid turned the other way from its far end, profile mirrored
            phi = math.radians(angle)
            ex = math.cos(phi) * rotation[:2, 0] + math.sin(phi) * rotation[:2, 1]
            ey = np.array([-ex[1], ex[0]])
            profile = clean_outline(profile * (1.0, -1.0), "profile")
        n = int(np.clip(TAU * profile[:, 0].max() / 0.0018, 32, 56))
        per_layer = 8 * (n + 2) if angle >= 359.999 else 8 * (max(4, int(math.ceil(n * angle / 360.0))) + 1)
        return {"kind": "turned", "profile": profile, "centre": pos[:2].copy(), "axes": (ex, ey), "base": float(pos[2]), "angle": angle, "segments": n, "z": (float(pos[2] + profile[:, 1].min()), float(pos[2] + profile[:, 1].max())), "per_layer": per_layer}
    vertices, faces = _revolve_solid(profile, angle, rotation, pos)
    return {"kind": "mesh", "solid": (vertices, faces), "z": (float(vertices[:, 2].min()), float(vertices[:, 2].max())), "per_layer": 420}


def _crossings(profile: np.ndarray, z: float) -> list:
    """The stretches of radius that are solid at height z of a turned profile: [(r in, r out), ...]."""
    r0, z0 = profile[:, 0], profile[:, 1]
    r1, z1 = np.roll(r0, -1), np.roll(z0, -1)
    hit = (z0 > z) != (z1 > z)
    r = np.sort(np.maximum(r0[hit] + (z - z0[hit]) / (z1[hit] - z0[hit]) * (r1[hit] - r0[hit]), 0.0))
    return [(float(r[i]), float(r[i + 1])) for i in range(0, len(r) - 1, 2) if r[i + 1] - r[i] > 1e-6]


def _minus(own: list, other: list, tolerance: float = 2e-5) -> list:
    """own without other, as [(a, b, a is an end of own, b is an end of own), ...]."""
    out = []
    for a, b in own:
        cursor, mine = a, True
        for c, d in other:
            if d <= cursor + tolerance or c >= b - tolerance:
                continue
            if c > cursor + tolerance:
                out.append((cursor, c, mine, False))
            cursor, mine = max(cursor, d), False
        if b > cursor + tolerance:
            out.append((cursor, b, mine, True))
    return out


def _print_turned(plan: dict, zs: np.ndarray, bed: bool, style: dict, material: str, rng) -> list[Mesh]:
    """A turned profile standing upright: true circles per layer, outside and inside (a cup or a
    funnel has its real wall), level faces closed flat and lined, a partial turn with flat cut faces."""
    profile, centre, (ex, ey), base, angle = plan["profile"], plan["centre"], plan["axes"], plan["base"], plan["angle"]
    full = angle >= 359.999
    n = plan["segments"]
    seam = None
    if full:
        theta = TAU * np.arange(n) / n
        at = (5 * n) // 8
        w = min(0.0003 / max(float(profile[:, 0].max()), 1e-6), 0.4 * TAU / n)
        theta = np.concatenate([theta[:at], [theta[at] - w, theta[at], theta[at] + w], theta[at + 1 :]])
        seam = at + 1
    else:
        theta = np.linspace(0.0, math.radians(angle), max(4, int(math.ceil(n * angle / 360.0))) + 1)
    unit = np.cos(theta)[:, None] * ex + np.sin(theta)[:, None] * ey
    face_a, face_b = -ey, -math.sin(theta[-1]) * ex + math.cos(theta[-1]) * ey  # outward normals of the two cut faces
    count = len(theta)

    def rings(r_in: float, r_out: float, face: float) -> list:
        """The loops round the stretch [r_in, r_out], material on their left: for a full turn the
        outer circle and (off the axis) the inner one; for a partial turn one closed loop."""
        r_in, r_out = max(r_in, 0.0), max(r_out, 0.0)
        if full:
            return [centre + r_out * unit] + ([centre + r_in * unit[::-1]] if r_in > 1e-6 else [])
        outer, inner = centre + r_out * unit, centre + r_in * unit
        for arc in (outer, inner):
            arc[0] -= face * face_a
            arc[-1] -= face * face_b
        return [np.concatenate([outer, inner[::-1]])]

    def span(loops: list, z: float, up: bool) -> Mesh:
        """The level face inside ``rings``."""
        i = np.arange(count if full else count - 1)
        j = (i + 1) % count
        if full and len(loops) == 1:
            return _fan(loops[0], z, up, material)
        if full:
            vertices = np.concatenate([loops[0], loops[1][::-1]])
            faces = np.concatenate([np.stack([i, j, count + j], 1), np.stack([i, count + j, count + i], 1)])
        else:
            vertices, far = loops[0], 2 * count - 1
            faces = np.concatenate([np.stack([i, j, far - j], 1), np.stack([i, far - j, far - i], 1)])
        return Mesh(_ring3(vertices, z), faces if up else faces[:, ::-1].copy(), material)

    def inner_r(r: float, g: float) -> float:
        return r + g if r > 1e-6 else 0.0

    layers = len(zs) - 1
    grooves = [style["groove"]] * (layers + 1)
    if bed:
        grooves[0] = min(style["foot"], 0.45 * (zs[1] - zs[0]))
    out, bottoms, tops = [], [], []
    for k in range(layers):
        z0, z1 = float(zs[k]), float(zs[k + 1])
        zm = 0.5 * (z0 + z1)
        at0, atm, at1 = _crossings(profile, z0 - base + 1e-7), _crossings(profile, zm - base), _crossings(profile, z1 - base - 1e-7)
        if not (len(at0) == len(atm) == len(at1)):
            at0 = at1 = atm
        bottoms.append(at0)
        tops.append(at1)
        ga, gc = grooves[k], grooves[k + 1]
        for (a0, b0), (am, bm), (a1, b1) in zip(at0, atm, at1):
            low = rings(inner_r(a0, ga), max(b0 - ga, inner_r(a0, ga)), ga)
            mid = rings(am, bm, 0.0)
            high = rings(inner_r(a1, gc), max(b1 - gc, inner_r(a1, gc)), gc)
            if seam is not None:
                for ring, r, g in ((low[0], b0, ga), (high[0], b1, gc)):
                    if r > 1e-4:
                        ring[seam] = centre + (ring[seam] - centre) * (1.0 + g * rng.uniform(0.45, 1.0) / max(r - g, 1e-6))
                if bm > 1e-4:
                    for q in (seam - 1, seam + 1):
                        mid[0][q] = centre + (mid[0][q] - centre) * (1.0 - 0.6 * style["groove"] / bm)
            out.append(_beads(_ring3(low[0], z0)[None], _ring3(mid[0], zm)[None], _ring3(high[0], z1)[None], material))
            if full and max(a0, am, a1) > 1e-6:  # the wall inside
                bore = [centre + max(r, 0.0) * unit[::-1] for r in (inner_r(a0, ga), am, inner_r(a1, gc))]
                out.append(_beads(_ring3(bore[0], z0)[None], _ring3(bore[1], zm)[None], _ring3(bore[2], z1)[None], material))
    bevel = 0.0001
    for k in range(layers + 1):
        z, g = float(zs[k]), grooves[k]
        below, above = (tops[k - 1] if k > 0 else []), (bottoms[k] if k < layers else [])
        for up, exposed in ((True, _minus(below, above)), (False, _minus(above, below))):
            for a, b, a_own, b_own in exposed:
                a = 0.0 if a <= 1e-6 else (a + g if a_own else a - g)
                b = b - g if b_own else b + g
                if b - a < 2e-5:
                    continue
                edge = rings(a, b, g)
                if not up or b - a < 3.0 * style["line"]:
                    out.append(span(edge, z, up))
                    continue
                floor = rings(a + bevel if a > 0 else 0.0, b - bevel, g + bevel)
                for outer, inner in zip(edge, floor):
                    n_ring = len(outer)
                    i = np.arange(n_ring)
                    j = (i + 1) % n_ring
                    out.append(Mesh(np.concatenate([_ring3(outer, z), _ring3(inner, z - style["dip"])]), np.concatenate([np.stack([i, j, n_ring + j], 1), np.stack([i, n_ring + j, n_ring + i], 1)]), material))
                out.append(span(floor, z - style["dip"], True))
                out.append(_infill(floor, z, style, material))
    return out


@model("printed")
def printed(part_type: str, params: dict, build) -> dict:
    geoms = list(build.geoms)
    material = geoms[0].material if geoms and geoms[0].material in STYLES else "pla"
    style = STYLES[material]
    shapes = list(params.get("shapes") or [])
    plans, drawn = [], set()
    for geom in geoms:
        source = getattr(geom, "source", -1)
        spec = shapes[source] if 0 <= source < len(shapes) and isinstance(shapes[source], dict) else None
        if spec is None or spec.get("type") not in ("hull", "extrude", "revolve"):
            plans.append(_plan(geom))
        elif source not in drawn:  # a free-form shape is drawn whole, from its own description, not piece by piece
            drawn.add(source)
            try:
                plans.append(_plan_free(spec, geom))
            except (ShapeError, ValueError, KeyError, IndexError, TypeError):
                plans += [_plan(piece) for piece in geoms if getattr(piece, "source", -1) == source]
    bed = min(p["z"][0] for p in plans)
    counts = [(p["z"][1] - p["z"][0]) / LAYER_M * p["per_layer"] for p in plans]
    limits = [SHAPE_BUDGET if p["kind"] in ("sphere", "disc", "block") or (p["kind"] == "sliced" and not p.get("lines")) else PART_BUDGET for p in plans]
    h = LAYER_M * max(1.0, max(c / limit for c, limit in zip(counts, limits)), sum(counts) / PART_BUDGET)  # one layer height for the whole part
    rng = np.random.default_rng(20240607)
    meshes = []
    for p in plans:
        zs = _layers(p["z"][0], p["z"][1], bed, h)
        on_bed = p["z"][0] < bed + 0.1 * h
        if p["kind"] == "sphere":
            meshes += _print_sphere(p["pos"], p["radius"], zs, style, material, rng)
        elif p["kind"] == "disc":
            family, seam, _ = _circle_family(p["pos"], p["radius"])
            meshes += _print_prism(family, seam, zs, on_bed, style, material, rng, p["radius"])
        elif p["kind"] == "block":
            (ea, eb), (la, lb), centre = p["axes"], p["extent"], p["pos"][:2]
            corner = min(style["corner"], 0.3 * min(la, lb))

            def family(d, ea=ea, eb=eb, la=la, lb=lb, centre=centre, corner=corner):
                uv = rectangle(max(la - 2 * d, 2e-5), max(lb - 2 * d, 2e-5), max(corner - d, 1e-6), 4)
                return centre + uv[:, :1] * ea + uv[:, 1:] * eb

            meshes += _print_prism(family, 12, zs, on_bed, style, material, rng, 0.5 * min(la, lb))
        elif p["kind"] == "outline":
            raw = p["outline"]
            thickness = outline_thickness(raw)
            corner = min(style["corner"], 0.3 * thickness)
            _, sharp = _round_corners(raw, corner, want_mask=True)

            def family(d, raw=raw, corner=corner, sharp=sharp):
                return _round_corners(_miter(raw, d), max(corner - d, 1e-6), sharp)

            w = style["line"]
            loops = next((count for count in (2, 1) if _inset_ok(raw, style["edge"] + count * w + 0.0001)), 0)
            half = min(0.5 * thickness, {2: 1.0, 1: 3.0 * w, 0: 1.0 * w}[loops])
            e1, e2 = raw - np.roll(raw, 1, axis=0), np.roll(raw, -1, axis=0) - raw
            turn = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], np.sum(e1 * e2, axis=1))
            corner_at = int(np.argmax(turn))  # the sharpest outside corner: where a slicer hides the seam
            seam = int(np.sum(np.where(sharp[:corner_at], 3, 1))) + (1 if sharp[corner_at] else 0)
            meshes += _print_prism(family, seam, zs, on_bed, style, material, rng, half)
        elif p["kind"] == "turned":
            levels = sorted({round(p["base"] + float(za), 7) for (_, za), (_, zb) in zip(p["profile"], np.roll(p["profile"], -1, axis=0)) if abs(za - zb) < 1e-7})
            inside = [float(v) for v in zs[1:-1] if all(abs(v - level) > 0.35 * h for level in levels)]
            zs = np.array(sorted({float(zs[0]), float(zs[-1]), *inside, *[level for level in levels if zs[0] + 1e-6 < level < zs[-1] - 1e-6]}))
            meshes += _print_turned(p, zs, on_bed, style, material, rng)
        elif p["kind"] == "mesh":
            meshes += _print_mesh(*p["solid"], zs, style, material, rng)
        else:
            meshes += _print_sliced(*p["solid"], zs, style, material, rng, p.get("lines", False))
    return {"body": [m for m in (_clean(m) for m in meshes if m is not None) if m is not None]}
