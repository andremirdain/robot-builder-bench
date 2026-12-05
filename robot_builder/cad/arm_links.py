"""What the structural parts of the industrial arm look like: ``arm_link`` and ``tube``.

* ``arm_link``: the upper arm or forearm of a collaborative robot. Each joint seat is a satin white
  powder-coated aluminium casting, a short drum across the link: its two flat faces are machined
  mounting faces (a register, a cable bore and a circle of counterbored screw holes, all cut in), a
  face nothing is bolted to carries a graphite cover cap held by three screws, and the rim in line
  with the tube carries a small machined pad. The casting runs into a neck around the tube with a
  cast fillet, ending in a split clamp ring with two clamp screws and a graphite wiper ring. The
  tube between the seats is satin clear-anodised aluminium with a laser-etched part mark.
* ``tube``: a pedestal column. Two machined flanges, each with a circle of cap screws sunk in
  counterbores on the side of the column, a filleted joint to the powder-coated column, a rubber
  cable grommet near the foot and the family's slim orange anodised ring under the top flange.

Everything is sized from the collision shapes the kit made (``build.geoms``), so it follows every
size and length; every port face stays flat where the kit puts it.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, lathe
from robot_builder.cad.structure import _cap_screw, _circle, _ring

# The house materials of the arm family (the joint modules declare the same values).
MATERIALS.setdefault("cast_white", ((0.93, 0.93, 0.91, 1.0), 0.30, 0.40, 0.02))  # satin white powder coat on a casting
PBR.setdefault("cast_white", (0.0, 0.42))
MATERIALS.setdefault("accent_orange", ((0.84, 0.36, 0.12, 1.0), 0.70, 0.70, 0.10))  # orange anodised ring
PBR.setdefault("accent_orange", (1.0, 0.35))
MATERIALS.setdefault("cap_graphite", ((0.16, 0.17, 0.19, 1.0), 0.25, 0.35, 0.02))  # moulded cover caps and seals
PBR.setdefault("cap_graphite", (0.0, 0.50))
MATERIALS.setdefault("extrusion_anodised", ((0.60, 0.615, 0.635, 1.0), 0.90, 0.80, 0.18))
PBR.setdefault("extrusion_anodised", (1.0, 0.40))
MATERIALS.setdefault("aluminium_milled", ((0.60, 0.61, 0.63, 1.0), 0.65, 0.60, 0.14))
PBR.setdefault("aluminium_milled", (1.0, 0.34))
MATERIALS.setdefault("laser_etch", ((0.27, 0.28, 0.30, 1.0), 0.10, 0.20, 0.0))  # laser marking on clear anodising
PBR.setdefault("laser_etch", (0.0, 0.75))

MM = 0.001
SEG = 72  # facets around every large round; a multiple of 3, 4, 6 and 8 so bolt circles land on them
CAST, MILLED, ANODISED, GRAPHITE, DARK, ETCH = "cast_white", "aluminium_milled", "extrusion_anodised", "cap_graphite", "steel_dark", "laser_etch"


# -- surfaces --------------------------------------------------------------------------------------


def _sheet(rings, material: str) -> Mesh:
    """A smooth closed skin through rings of 3D points (the same number in each, counter-clockwise
    seen from outside, listed from the bottom up): every vertex is shared, so it shades round."""
    rings = np.asarray(rings, dtype=float)
    m, n = rings.shape[:2]
    faces = []
    for a in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            p, q, r, s = a * n + i, a * n + j, (a + 1) * n + j, (a + 1) * n + i
            faces += [(p, q, r), (p, r, s)]
    return Mesh(rings.reshape(-1, 3), np.asarray(faces, dtype=int), material)


def _turn(profile, material: str, segments: int = SEG) -> Mesh:
    """A profile ``(radius, z)`` turned about Z as one smooth skin (a fillet, a long tube)."""
    angles = 2 * math.pi * np.arange(segments) / segments
    return _sheet([np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(segments, z)]) for r, z in profile], material)


def _drilled_ring(r_in: float, r_out: float, hole: float, bolt: float, count: int, z: float, material: str, segments: int = SEG, hole_segments: int = 16, start: int = 0):
    """The flat ring between two radii at height z, facing up, with ``count`` round holes of radius
    ``hole`` on the bolt circle ``bolt``. Its rims use the points ``lathe`` uses, so it joins a
    turned part without a seam. Returns the meshes and the hole centres."""
    step = 2 * math.pi / segments
    per = segments // count
    limit = math.acos(min(1.0, r_in / bolt)) if r_in > 1e-9 else 0.5 * math.pi
    half = int(np.clip(int(0.85 * limit / step), 1, per // 2))

    def at(radius: float, index: int) -> tuple:
        return (radius * math.cos(index * step), radius * math.sin(index * step))

    meshes, centres, vertices, faces = [], [], [], []
    for k in range(count):
        c = start + k * per
        centre = np.array(at(bolt, c))
        outline = [at(r_out, i) for i in range(c - half, c + half + 1)]
        outline += [at(r_in, i) for i in range(c + half, c - half - 1, -1)] if r_in > 1e-9 else [(0.0, 0.0)]
        meshes.append(_ring(_circle(hole, hole_segments) + centre, np.array(outline), z, material, centre=centre))
        centres.append(centre)
        for i in range(c + half, c + per - half):  # the plain band up to the next hole
            base = len(vertices)
            if r_in > 1e-9:
                vertices += [(*at(r_in, i), z), (*at(r_out, i), z), (*at(r_out, i + 1), z), (*at(r_in, i + 1), z)]
                faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
            else:
                vertices += [(0.0, 0.0, z), (*at(r_out, i), z), (*at(r_out, i + 1), z)]
                faces += [(base, base + 1, base + 2)]
    if faces:
        meshes.append(Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material))
    return meshes, centres


def _radial(mesh: Mesh, distance: float, z: float, around: float) -> Mesh:
    """A mesh built about +Z set on a cylinder about Z: its axis along the radius at the angle
    ``around`` (from +Y towards +X), its origin ``distance`` from the axis at height z."""
    return mesh.moved((0.0, distance, z), (-90.0, 0.0, 0.0)).moved(euler=(0.0, 0.0, -math.degrees(around)))


def _decal(quads, radius: float, around: float, material: str) -> Mesh | None:
    """Flat marks wrapped on a cylinder about Z. Each quad is four ``(z, v)`` corners, v the distance
    around the surface from the angle ``around`` (from +Y towards +X)."""
    vertices, faces = [], []
    for quad in quads:
        points = []
        for u, v in quad:
            angle = around + v / radius
            points.append((radius * math.sin(angle), radius * math.cos(angle), u))
        points = np.asarray(points)
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        outward = float(np.dot(normal[:2], points[:, :2].mean(axis=0))) > 0
        base = len(vertices)
        vertices += list(points)
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)] if outward else [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    if not faces:
        return None
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)


# A stroke font on a 4 by 6 grid, for the laser mark.
_GLYPHS = {
    "0": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]],
    "1": [[(1, 5), (2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (0, 0), (4, 0)]],
    "3": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1.5, 3)], [(3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3.4), (3, 3.4), (4, 2.5), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "6": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.4), (3, 3.4), (1, 3.4), (0, 2.4)]],
    "7": [[(0, 6), (4, 6), (1.5, 0)]],
    "8": [[(1, 3.2), (0, 4.2), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.2), (1, 3.2), (0, 2.2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.2), (3, 3.2)]],
    "9": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3.6), (1, 2.6), (3, 2.6), (4, 3.6)]],
    "L": [[(0, 6), (0, 0), (4, 0)]],
    "-": [[(0.6, 3), (3.4, 3)]],
    "/": [[(0.5, 0), (3.5, 6)]],
    "x": [[(0.4, 0.3), (3.6, 4.0)], [(0.4, 4.0), (3.6, 0.3)]],
}


def _etch(text: str, height: float, z_mid: float, radius: float, around: float = 0.0) -> Mesh | None:
    """``text`` laser-marked along a cylinder about Z, read with +Z to the right, centred on z_mid."""
    unit, stroke = height / 6.0, 0.10 * height
    advance = 5.7 * unit
    start = z_mid - 0.5 * (len(text) * advance - 1.7 * unit)
    quads = []
    for index, letter in enumerate(text):
        for line in _GLYPHS.get(letter, ()):
            for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
                a = np.array([start + index * advance + x0 * unit, (y0 - 3.0) * unit])
                b = np.array([start + index * advance + x1 * unit, (y1 - 3.0) * unit])
                along = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                a, b = a - 0.5 * stroke * along, b + 0.5 * stroke * along  # square ends, so corners close
                side = 0.5 * stroke * np.array([-along[1], along[0]])
                steps = max(1, int(math.ceil(abs(b[1] - a[1]) / (0.9 * MM))))
                for s in range(steps):
                    p, q = a + (b - a) * s / steps, a + (b - a) * (s + 1) / steps
                    quads.append((p - side, q - side, q + side, p + side))
    return _decal(quads, radius + 0.04 * MM, around, ETCH)


# -- machine elements ------------------------------------------------------------------------------


def _mount_face(rm: float, R: float) -> list[Mesh]:
    """A machined mounting face inside the radius rm, lying on z = 0 and facing up: a shallow
    register, the cable bore, and a circle of counterbored screw holes."""
    register, bore = 0.46 * R, 0.26 * R
    count = 6 if R < 36 * MM else 8
    sink, mouth, depth = 0.105 * R, 0.2 * MM, 0.12 * R
    through = 0.55 * sink
    out, centres = _drilled_ring(register, rm, sink + mouth, 0.5 * (register + rm), count, 0.0, MILLED)
    hole = lathe([(sink + mouth, 0.0), (sink, -mouth), (sink, -depth), (through, -depth), (through, -depth - 2.5 * MM)], 16, MILLED)
    floor = lathe([(through, -depth - 2.5 * MM), (0.0, -depth - 2.5 * MM)], 16, DARK)
    for x, y in centres:
        out += [hole.moved((x, y, 0.0)), floor.moved((x, y, 0.0))]
    out.append(lathe([(register, 0.0), (register, -0.6 * MM), (bore + 0.4 * MM, -0.6 * MM), (bore, -1.0 * MM), (bore, -0.3 * R)], SEG, MILLED))
    out.append(lathe([(bore, -0.3 * R), (0.0, -0.3 * R)], SEG, GRAPHITE))
    return out


def _cover(rm: float, R: float, rim: str = CAST) -> list[Mesh]:
    """A moulded graphite cover cap over everything inside the radius rm of a face on z = 0: it
    stands 1 mm proud in a shadow gap, with a moulded dimple and three small screws sunk in it."""
    proud, gap, c = 1.0 * MM, 0.5 * MM, 0.4 * MM
    rc = rm - 0.5 * MM
    out = [lathe([(rm, 0.0), (rm, -gap), (rc - 0.3 * MM, -gap)], SEG, rim)]
    out.append(lathe([(rc, -gap), (rc, proud - c), (rc - c, proud)], SEG, GRAPHITE))
    dimple, sink = 0.30 * rc, max(0.085 * R, 1.5 * MM)
    top, centres = _drilled_ring(dimple, rc - c, sink, 0.68 * rc, 3, proud, GRAPHITE)
    out += top
    out.append(lathe([(dimple, proud), (dimple - 0.4 * MM, proud - 0.4 * MM), (0.0, proud - 0.4 * MM)], SEG, GRAPHITE))
    pocket = lathe([(sink, proud), (sink, proud - 1.1 * MM), (0.0, proud - 1.1 * MM)], 16, GRAPHITE)
    screw = _cap_screw(sink - 0.25 * MM, 0.9 * MM, 0.95 * (sink - 0.25 * MM), "screw", 16)
    for x, y in centres:
        out.append(pocket.moved((x, y, 0.0)))
        out += [m.moved((x, y, proud - 1.08 * MM)) for m in screw]
    return out


def _pad(R: float) -> list[Mesh]:
    """The machined pad on the rim of a seat, its face on z = 0 looking up: four tapped holes
    around a dowel bore. It rises out of the drum of radius R, whose axis lies below it."""
    p = math.sqrt(2.0 * R * 1.5 * MM)
    sag, c = R - math.sqrt(R * R - p * p), 0.3 * MM
    out = [lathe([(p, -sag - 0.5 * MM), (p, -c), (p - c, 0.0)], 48, CAST)]
    dowel, tap, mouth = 0.24 * p, max(0.12 * p, 0.9 * MM), 0.15 * MM
    face, centres = _drilled_ring(dowel, p - c, tap + mouth, 0.62 * p, 4, 0.0, MILLED, segments=48, hole_segments=12, start=6)
    out += face
    hole = lathe([(tap + mouth, 0.0), (tap, -mouth), (tap, -2.0 * MM)], 12, MILLED)
    floor = lathe([(tap, -2.0 * MM), (0.0, -2.0 * MM)], 12, DARK)
    for x, y in centres:
        out += [hole.moved((x, y, 0.0)), floor.moved((x, y, 0.0))]
    out.append(lathe([(dowel, 0.0), (dowel, -1.2 * MM)], 48, MILLED))
    out.append(lathe([(dowel, -1.2 * MM), (0.0, -1.2 * MM)], 48, DARK))
    return out


def _seat(R: float, w: float, rt: float, neck: float, capped: tuple) -> tuple[list[Mesh], float]:
    """A joint seat in its own frame: the drum about X centred on the origin, the tube leaving
    along +Z. ``capped`` says whether the +X and the -X face carry a cover cap. Returns the meshes
    and the height at which the bare tube begins."""
    out: list[Mesh] = []
    h, e = w / 2, 0.8 * MM
    rm = R - min(2.4 * MM, 0.1 * R)  # inside this the face is machined; outside it is the painted rim
    arc = [(R - e + e * math.sin(a), e - e * math.cos(a)) for a in np.linspace(0.0, math.pi / 2, 5)]
    line = h - 3.0 * MM  # a fine register groove around the drum near each face
    profile = [(rm, -h)] + [(r, -h + dz) for r, dz in arc]
    profile += [(R, -line - 0.45 * MM), (R - 0.45 * MM, -line), (R, -line + 0.45 * MM), (R, line - 0.45 * MM), (R - 0.45 * MM, line), (R, line + 0.45 * MM)]
    profile += [(r, h - dz) for r, dz in reversed(arc)] + [(rm, h)]
    out.append(lathe(profile, SEG, CAST).moved(euler=(0.0, 90.0, 0.0)))
    for sign, cap in ((1.0, capped[0]), (-1.0, capped[1])):
        face = _cover(rm, R) if cap else _mount_face(rm, R)
        out += [m.moved((sign * h, 0.0, 0.0), (0.0, 90.0 * sign, 0.0)) for m in face]
    out += [m.moved((0.0, 0.0, -R), (180.0, 0.0, 0.0)) for m in _pad(R)]

    # the neck around the tube: cast fillet, split clamp ring, wiper ring
    rc, top, c = rt + 1.6 * MM, R + neck, 0.5 * MM
    rg, hg = rt + 0.9 * MM, min(2.2 * MM, 0.3 * neck)
    split = top - 0.55 * neck
    sunk = math.sqrt(R * R - rc * rc) - 1.0 * MM
    profile = [(rc, sunk)]
    if neck >= 6.0 * MM:
        profile += [(rc, split - 0.4 * MM), (rc - 0.45 * MM, split), (rc, split + 0.4 * MM)]
    profile += [(rc, top - c), (rc - c, top), (rg - 0.2 * MM, top)]
    out.append(lathe(profile, SEG, CAST))
    out.append(lathe([(rg, top - 0.3 * MM), (rg, top + hg - 0.3 * MM), (rg - 0.3 * MM, top + hg), (rt - 0.2 * MM, top + hg)], SEG, GRAPHITE))
    fx, fy = 1.8 * MM, max(min(4.5 * MM, 0.16 * R, 0.92 * R - rc), 0.5 * MM)
    angles = 2 * math.pi * np.arange(SEG) / SEG
    fillet = fx * np.cos(angles) ** 2 + fy * np.sin(angles) ** 2
    rings = []
    for t in np.linspace(1.0, 0.0, 7):  # from the foot on the drum up to the neck
        radius = rc + fillet * (1.0 - math.cos(t * math.pi / 2))
        z = np.sqrt(np.maximum(R * R - (radius * np.sin(angles)) ** 2, 0.0)) - 0.15 * MM + fillet * (1.0 - math.sin(t * math.pi / 2))
        rings.append(np.column_stack([radius * np.cos(angles), radius * np.sin(angles), z]))
    out.append(_sheet(rings, CAST))
    # the slit of the clamp ring and its two screws, on the -Y side
    low = split + 0.4 * MM if neck >= 6.0 * MM else top - 0.5 * neck
    out.append(_decal([((low, -0.35 * MM), (top - c, -0.35 * MM), (top - c, 0.35 * MM), (low, 0.35 * MM))], rc + 0.03 * MM, math.pi, DARK))
    head = min(0.30 * (top - low), 2.0 * MM)
    if head >= 0.7 * MM:
        pocket = lathe([(0.0, 0.0), (head + 0.4 * MM, 0.0)], 20, DARK)
        screw = _cap_screw(head, 0.4 * MM, 1.0 * head, "screw", 16)
        for side in (-1.0, 1.0):
            around = math.pi + side * (head + 2.6 * MM) / rc
            height = 0.5 * (low + top - c)
            out.append(_radial(pocket, rc + 0.03 * MM, height, around))
            out += [_radial(m, rc + 0.03 * MM, height, around) for m in screw]
    return out, top + hg - 0.3 * MM


# -- the parts -------------------------------------------------------------------------------------


@model("arm_link")
def arm_link(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the upper arm of a collaborative robot: cast, powder-coated joint seats clamped
    on a clear-anodised aluminium tube. A seat face nothing is bolted to (``free``) gets its cover."""
    shaft, near, far = build.geoms[0], build.geoms[1], build.geoms[2]
    rt, length = float(shaft.size[0]), float(shaft.size[1])
    ra, w, rb = float(near.size[0]), float(near.size[1]), float(far.size[0])
    span = length - ra - rb
    meshes: list[Mesh] = []
    ends = []
    for R, names, flip in ((ra, ("a+", "a-"), False), (rb, ("b+", "b-"), True)):
        neck = min(0.30 * R, 0.36 * span, 11.0 * MM)
        seat, bare = _seat(R, w, rt, neck, tuple(name in free for name in names))
        meshes += [m.mirrored(2).moved((0.0, 0.0, length)) for m in seat] if flip else seat
        ends.append(length - bare if flip else bare)
    z0, z1 = ends
    levels = np.linspace(z0 - 1.0 * MM, z1 + 1.0 * MM, int(np.clip(math.ceil((z1 - z0) / 0.04), 1, 10)) + 1)
    meshes.append(_turn([(rt, float(z)) for z in levels], ANODISED))
    size, other = round(2000 * ra), round(2000 * rb)
    text = f"L-{size} x {round(1000 * length)}" if size == other else f"L-{size}/{other} x {round(1000 * length)}"
    height = min(0.24 * rt, 7.0 * MM, (z1 - z0 - 8.0 * MM) / (0.95 * len(text)))
    if height >= 1.8 * MM:
        meshes.append(_etch(text, height, 0.5 * (z0 + z1), rt))
    return {shaft.group: [m for m in meshes if m is not None]}


def _flange(r: float, t: float, rt: float, capped: bool) -> tuple[list[Mesh], float]:
    """A bolt flange in its own frame: the mating face on z = 0 looking down, the column leaving
    along +Z. Cap screws sit in counterbores on the column's side. Returns the meshes and the
    height where the plain column begins (above the fillet)."""
    gap, c, mouth = r - rt, 0.5 * MM, 0.15 * MM
    bead, sink = min(0.14 * gap, 2.0 * MM), 0.33 * gap
    bolt = rt + bead + 0.08 * gap + sink
    count = 6 if r < 36 * MM else 8
    head = sink - 0.3 * MM
    tall = min(1.25 * head, 0.5 * t)
    depth, through = tall + 0.4 * MM, 0.55 * sink
    out = [lathe([(r - c, 0.0), (r, c), (r, t - c), (r - c, t)], SEG, MILLED)]
    top, centres = _drilled_ring(rt + bead, r - c, sink + mouth, bolt, count, t, MILLED)
    out += top
    hole = lathe([(sink + mouth, t), (sink, t - mouth), (sink, t - depth), (0.0, t - depth)], 16, MILLED)
    screw = _cap_screw(head, tall, 1.0 * head, "screw", 16)
    for x, y in centres:
        out.append(hole.moved((x, y, 0.0)))
        out += [m.moved((x, y, t - depth + 0.03 * MM)) for m in screw]
    out.append(_turn([(rt + bead - bead * math.sin(a), t + bead - bead * math.cos(a)) for a in np.linspace(0.0, math.pi / 2, 6)], CAST))
    # the mating face, drawn looking up and then turned over
    bore = rt - 3.0 * MM
    inner = bore + 2.5 * MM if capped else bore
    under, centres = _drilled_ring(inner, r - c, through + mouth, bolt, count, 0.0, MILLED)
    clearance = lathe([(through + mouth, 0.0), (through, -mouth), (through, -2.5 * MM)], 16, MILLED)
    floor = lathe([(through, -2.5 * MM), (0.0, -2.5 * MM)], 16, DARK)
    for x, y in centres:
        under += [clearance.moved((x, y, 0.0)), floor.moved((x, y, 0.0))]
    if capped:
        under += _cover(inner, r, MILLED)
    else:
        under.append(lathe([(bore + 0.4 * MM, 0.0), (bore, -0.4 * MM), (bore, -t - 4.0 * MM)], SEG, MILLED))
        under.append(lathe([(bore, -t - 4.0 * MM), (0.0, -t - 4.0 * MM)], SEG, GRAPHITE))
    out += [m.moved(euler=(180.0, 0.0, 0.0)) for m in under]
    return out, t + bead


@model("tube")
def tube(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the pedestal column of a collaborative robot: machined bolt flanges on a
    powder-coated column, a cable grommet near the foot, an orange anodised ring under the top."""
    shaft, low = build.geoms[0], build.geoms[1]
    rt, length = float(shaft.size[0]), float(shaft.size[1])
    r, t = float(low.size[0]), float(low.size[1])
    foot, z0 = _flange(r, t, rt, "base" in free)
    head, _ = _flange(r, t, rt, "end" in free)
    meshes = foot + [m.mirrored(2).moved((0.0, 0.0, length)) for m in head]
    z1 = length - z0
    if z1 > z0:
        levels = np.linspace(z0, z1, int(np.clip(math.ceil((z1 - z0) / 0.04), 1, 10)) + 1)
        meshes.append(_turn([(rt, float(z)) for z in levels], CAST))
    # the orange ring just under the top flange
    tall = min(2.0 * MM + 0.02 * 2 * r, 0.25 * (z1 - z0))
    ring_top = z1 - 0.8 * MM
    if tall >= 1.5 * MM:
        ro, c = rt + 1.3 * MM, 0.3 * MM
        meshes.append(lathe([(rt - 0.1 * MM, ring_top - tall), (ro - c, ring_top - tall), (ro, ring_top - tall + c), (ro, ring_top - c), (ro - c, ring_top), (rt - 0.1 * MM, ring_top)], SEG, "accent_orange"))
    # the cable grommet near the foot, on the +X side
    g = float(np.clip(0.2 * rt, 3.5 * MM, 7.0 * MM))
    zg = z0 + g + 2.5 * MM
    if zg + g + 2.0 * MM < ring_top - tall:
        sag = rt - math.sqrt(rt * rt - g * g)
        boss = lathe([(g + 1.2 * MM, -sag - 1.2 * MM), (g + 1.2 * MM, 0.3 * MM), (g + 0.6 * MM, 0.9 * MM), (g, 0.9 * MM)], 32, CAST)
        grommet = lathe([(g, -sag - 0.5 * MM), (g, 1.2 * MM), (g - 0.5 * MM, 1.7 * MM), (0.62 * g, 1.7 * MM), (0.5 * g, 1.2 * MM), (0.5 * g, 0.3 * MM), (0.0, 0.3 * MM)], 32, "rubber")
        meshes += [_radial(boss, rt, zg, math.pi / 2), _radial(grommet, rt, zg, math.pi / 2)]
    return {shaft.group: [m for m in meshes if m is not None]}
