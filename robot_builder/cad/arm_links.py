"""What the structural part of the industrial arm looks like: ``arm_link``.

The upper arm or forearm of a collaborative robot, all satin white, drawn as few, large, calm
surfaces:

* Each joint seat is one casting: a drum across the link that sweeps into the tube. Sweep and drum
  wall are ONE smooth skin; the sweep is a curvature-continuous (G2) blend per direction around
  the tube: a full saddle on the flanks of the drum, a small concave foot beside a face something
  is bolted to, and an S that draws the casting in clear of a lid.
* A drum face something is bolted to is a plain flat face with a fine G2 edge break (0.8 mm along
  the wall, 0.5 mm on the face), so a joint barrel of the same diameter reads as one cylinder with
  an even V seam. A drum face nothing is bolted to is closed by a white lid that is close to a
  soft dome, a part of its own behind a 0.4 mm shadow gap that runs all the way round. No screws.
* The tube is the same white and meets each casting flush, at a hairline. It carries one tiny
  tone-on-tone mark.

Everything is sized from the collision shapes the kit made (``build.geoms``), so it follows every
size and length; every port face stays flat where the kit puts it.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, g2_corner, lathe

# The house materials of the arm family (the joint modules and the column declare the same values).
MATERIALS.setdefault("cast_white", ((0.93, 0.93, 0.91, 1.0), 0.30, 0.40, 0.02))  # satin white powder coat
PBR.setdefault("cast_white", (0.0, 0.42))
MATERIALS.setdefault("bore_shadow", ((0.02, 0.02, 0.022, 1.0), 0.05, 0.10, 0.0))  # inside shadow gaps
PBR.setdefault("bore_shadow", (0.0, 0.95))
MATERIALS.setdefault("mark_tone", ((0.80, 0.795, 0.775, 1.0), 0.10, 0.20, 0.0))  # a tone-on-tone mark on the white
PBR.setdefault("mark_tone", (0.0, 0.60))

MM = 0.001
SEG = 72  # facets around every large round
CAST, SHADOW, ETCH = "cast_white", "bore_shadow", "mark_tone"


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


# -- one skin ---------------------------------------------------------------------------------------


def _outward(mesh: Mesh, ref=(0.0, 0.0, 0.0)) -> Mesh:
    """The mesh wound so that its faces look away from ``ref`` (taken over the whole mesh)."""
    v, f = mesh.vertices, mesh.faces
    normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if float(np.sum(normal * (v[f].mean(axis=1) - np.asarray(ref, dtype=float)))) < 0.0:
        return Mesh(v, f[:, ::-1].copy(), mesh.material)
    return mesh


def _grid(points, material: str) -> Mesh:
    """An open smooth skin through a rows x columns grid of 3D points."""
    points = np.asarray(points, dtype=float)
    rows, cols = points.shape[:2]
    faces = []
    for a in range(rows - 1):
        for i in range(cols - 1):
            p, q, r, s = a * cols + i, a * cols + i + 1, (a + 1) * cols + i + 1, (a + 1) * cols + i
            faces += [(p, q, r), (p, r, s)]
    return Mesh(points.reshape(-1, 3), np.asarray(faces, dtype=int), material)


def _weld(meshes, material: str, quantum: float = 1e-6) -> Mesh:
    """Several skins as one: vertices at the same place become one vertex, so the surface shades
    smoothly across the seams between them. Faces that collapse are dropped."""
    vertices, faces, offset = [], [], 0
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    keys = np.floor(vertices / quantum + 0.637).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return Mesh(vertices[first], faces[keep], material)


def _about_x(mesh: Mesh, sign: float) -> Mesh:
    """A mesh turned about +Z laid along +X (sign 1) or -X (sign -1)."""
    return mesh.moved(euler=(0.0, 90.0 * sign, 0.0))


def _quintic(control, points: int) -> np.ndarray:
    """``points + 1`` points along the quintic Bezier of six control points (or six arrays of them)."""
    control = np.asarray(control, dtype=float)
    t = np.linspace(0.0, 1.0, points + 1).reshape((-1,) + (1,) * (control.ndim - 1))
    return sum(w * (1.0 - t) ** (5 - k) * t**k * control[k] for k, w in enumerate((1.0, 5.0, 10.0, 10.0, 5.0, 1.0)))


def _soft(value, width: float):
    """max(value, 0) with its corner rounded over ``width``."""
    return 0.5 * (value + np.sqrt(value * value + width * width))


# -- the joint seat ---------------------------------------------------------------------------------

EDGE_WALL, EDGE_FACE = 0.8 * MM, 0.5 * MM  # the edge break of a face something is bolted to
LID_WALL, LID_FACE = 0.42, 0.65  # the round of a lid, in drum radii: along the wall, in across the face
GAP, GAP_DEPTH = 0.4 * MM, 0.8 * MM  # the shadow gap between casting and lid
SEAM = 0.3 * MM  # the hairline where the tube meets the casting
SUPPORT = 0.35 * MM  # a ring this far into a flat face keeps a blend's shading off the flat
ROUND = 5  # the angle step of the drum in degrees (SEG = 360 / ROUND)
POWER = 2.2  # the oval the sweep stands on: 2 an ellipse, more is squarer
FLANK = 75.0  # how far down the flanks of the drum the sweep may reach, in degrees from the crest


def _seat(R: float, h: float, rt: float, rise: float, lids: tuple, land: bool, seam: bool = True) -> list[Mesh]:
    """A joint seat in its own frame: the drum about X centred on the origin (radius R, flat faces
    at x = +-h), the tube of radius rt leaving along +Z; the casting ends flush with the tube
    ``rise`` above the drum. ``lids`` says whether the +X and the -X face are closed by a lid
    (nothing is bolted there); ``land`` whether the rim opposite the tube carries a mounting land;
    ``seam`` whether the hairline above the casting is drawn here."""
    out: list[Mesh] = []
    step = math.radians(ROUND)
    turn = step * np.arange(SEG)  # around the drum, from +Z towards +Y

    # where the drum wall of the casting ends on each side
    # (two lids leave the casting a band of wall at least 1.6 tube radii wide to stand on,
    # and on a short link a lid is cut back so the casting need not lean in further than it is tall)
    most = min(0.62 * h, h - 0.8 * rt) if all(lids) else 0.62 * h
    most = min(most, max(h - rt + 1.2 * rise, 0.2 * R))
    edge = [h - (min(LID_WALL * R, most) if lid else EDGE_WALL) for lid in lids]

    # -- the sweep from the tube into the drum: rings around the tube, from the seam down
    top = R + rise
    za = top - min(0.04 * R, 0.1 * rise)  # the sweep leaves the line of the tube here
    JS = 17  # the skin of the sweep reaches JS steps around the drum each way
    S = R * step * JS
    # The foot of the sweep is an oval on the drum wall (unrolled: x across, s around): it stays
    # clear of a lid's shadow gap and just short of an edge break, so beside a lid it is drawn in
    # and its centre moves towards the other face: the casting leans away from the lid, an elbow.
    reach = [edge[k] - (1.0 * MM if lids[k] else SUPPORT) for k in (0, 1)]
    xc, wide = 0.5 * (reach[0] - reach[1]), 0.5 * (reach[0] + reach[1])
    power = POWER

    def foot(angle: float, psi):
        """The sweep when its foot reaches ``angle`` down the flanks, in the directions ``psi``
        from the centre of the oval. Every profile of the sweep lies in a plane through the upright
        line at x = xc: where it leaves the tube (a), where it lands (b), the direction it lands in
        (down the drum, away from that line), how far the foot lies beyond the line of the tube,
        the same never negative, and how high the drum's tangent meets the line of the tube."""
        cp, sp = np.cos(psi), np.sin(psi)
        deep = R * angle
        rho = ((np.abs(cp) / wide) ** power + (np.abs(sp) / deep) ** power) ** (-1.0 / power)
        ux, us = rho * cp, rho * sp
        by, bz = R * np.sin(us / R), R * np.cos(us / R)
        far = np.hypot(ux, by)
        cb, sb = ux / far, by / far
        near = -xc * cb + np.sqrt(rt * rt - (xc * sb) ** 2)
        slope = by * sb / bz  # how steeply the drum falls away along the profile's plane
        norm = np.sqrt(1.0 + slope * slope)
        past = _soft(far - near, 0.1 * R)
        a = np.column_stack([xc + near * cb, near * sb, np.full(len(psi), za)])
        b = np.column_stack([xc + ux, by, bz])
        along = np.column_stack([cb / norm, sb / norm, -slope / norm])
        return a, b, along, far - near, past * norm, bz + past * slope

    trial = np.linspace(0.0, math.pi, 91)
    low, high = math.radians(20.0), min(math.radians(FLANK), 2.2 * wide / R)  # an oval no longer than 2.2 x its width
    low = min(low, high)
    limit = za - 0.25 * (za - R)  # the drum's tangent must meet the line of the tube below this
    for _ in range(14):
        if float(np.max(foot(high, trial)[5])) <= limit:
            break
        middle = 0.5 * (low + high)
        if float(np.max(foot(middle, trial)[5])) <= limit:
            low = middle
        else:
            high = middle
    else:
        high = low
    # The directions of the profiles: towards every step of the drum's roundness on the two ends of
    # the patch of wall the skin runs out to (x to the ends of the wall, s to +-S), so the wall
    # stays as round as the rest of the drum; and evenly around the tube, so the tube stays round.
    upto = np.arange(JS + 1)
    needed = np.concatenate([np.arctan2(step * R * upto, edge[0] - xc), np.arctan2(step * R * upto, -edge[1] - xc)])
    corners = [float(needed[JS]), float(needed[2 * JS + 1])]
    dense = np.linspace(0.0, math.pi, 1441)
    around = foot(high, dense)[0]
    even = np.interp(np.linspace(0.0, math.pi, 37), np.arctan2(around[:, 1], around[:, 0]), dense)
    room = 0.3 * np.minimum(np.diff(even, prepend=even[0] - 1.0), np.diff(even, append=even[-1] + 1.0))
    even = even[np.min(np.abs(even[:, None] - needed[None, :]), axis=1) > room]
    half = np.sort(np.concatenate([needed, even]))
    psi = np.concatenate([half, -half[-2:0:-1]])
    a, b, along, beyond, past, _ = foot(high, psi)

    # A quintic that leaves the tube straight down and lands on the drum along its tangent, with no
    # curvature at either end. Where the foot lies outside the tube this is the G2 corner blend
    # (a concave saddle); where a lid draws the foot inside the line of the tube it is an S.
    inside = np.clip(-beyond / (0.3 * R), 0.0, 1.0)
    lead = 0.4 - 0.22 * inside * inside * (3.0 - 2.0 * inside)
    l1 = (lead * (za - b[:, 2] + past * along[:, 2]))[:, None]
    l2 = np.hypot(0.4 * past, 0.4 * min(0.22 * R, 0.6 * (za - R)))[:, None]
    down = np.array([0.0, 0.0, -1.0])
    control = [a, a + l1 * down, a + 2.0 * l1 * down, b - 2.0 * l2 * along, b - l2 * along, b]
    rings = [a + np.array([0.0, 0.0, top - za])] + list(_quintic(control, 16))
    # on over the drum wall to the outline of the patch, so sweep and wall are one skin
    cp, sp = np.cos(psi), np.sin(psi)
    tx = np.where(cp > 0.0, (edge[0] - xc) / np.maximum(cp, 1e-12), (-edge[1] - xc) / np.minimum(cp, -1e-12))
    ts = S / np.maximum(np.abs(sp), 1e-12)
    sides = np.where(cp > 0.0, edge[0], -edge[1])
    is_corner = np.isin(np.abs(psi), corners)
    on_side = (tx <= ts) | is_corner  # this direction ends on an end of the wall
    on_top = (ts <= tx) | is_corner
    bx = np.where(on_side, sides, xc + ts * cp)
    bs = np.where(on_top, np.sign(sp) * S, tx * sp)
    fx, fs = b[:, 0], R * np.arctan2(b[:, 1], b[:, 2])
    for t in np.linspace(0.0, 1.0, 5)[1:]:
        wx, ws = fx + t * (bx - fx), fs + t * (bs - fs)
        rings.append(np.column_stack([wx, R * np.sin(ws / R), R * np.cos(ws / R)]))
    skin = [_sheet(rings[::-1], CAST)]

    # -- the rest of the drum wall, and the edge breaks of the faces something is bolted to
    across = bx[on_top & (sp > 0.0)]  # from the +X end of the wall to the -X end
    rest = step * np.arange(JS, SEG - JS + 1)
    skin.append(_outward(_grid([[(xx, R * math.sin(t), R * math.cos(t)) for xx in across] for t in rest], CAST)))
    for k, sign in enumerate((1.0, -1.0)):
        if lids[k]:  # a lid: the same white, a part of its own behind a shadow gap
            groove = [(R, edge[k]), (R - GAP_DEPTH, edge[k]), (R - GAP_DEPTH, edge[k] + GAP), (R, edge[k] + GAP)]
            out.append(_about_x(lathe(groove, SEG, SHADOW), sign))
            flat = max(R - LID_FACE * R, 0.2 * R)
            dome = [(r, xx) for xx, r in g2_corner((edge[k] + GAP, R), (h, R), (h, flat), 14)] + [(flat - SUPPORT, h)]
            face = lathe([(flat - SUPPORT, h), (0.0, h)], SEG, CAST)
            out.append(_weld([_about_x(_turn(dome, CAST), sign), _about_x(face, sign)], CAST))
        else:
            # The edge break takes every point the sweep's skin ends on along this end of the wall,
            # and the flat face is a fan from the same ring: one closed skin, no pinholes at the rim.
            ends = bs[on_side & ((cp > 0.0) if k == 0 else (cp <= 0.0))] / R
            angles = np.sort(np.concatenate([turn, ends % math.tau]))
            angles = angles[(np.diff(angles, prepend=-1.0) > 1e-7) & (angles < math.tau - 1e-7)]
            profile = list(g2_corner((edge[k], R), (h, R), (h, R - EDGE_FACE), 5)) + [(h, R - EDGE_FACE - SUPPORT)]
            loops = [np.column_stack([np.full(len(angles), sign * xx), r * np.sin(angles), r * np.cos(angles)]) for xx, r in profile]
            skin.append(_outward(_sheet(loops, CAST)))
            count = len(angles)
            fan = [(i, (i + 1) % count, count) for i in range(count)]
            skin.append(_outward(Mesh(np.vstack([loops[-1], [(sign * h, 0.0, 0.0)]]), np.asarray(fan, dtype=int), CAST)))
    out.append(_weld(skin, CAST))

    # -- the hairline the tube meets the casting at
    if seam:
        out.append(lathe([(rt, top), (rt - 0.6 * MM, top), (rt - 0.6 * MM, top + SEAM), (rt, top + SEAM)], SEG, SHADOW))

    # -- a flat land on the rim opposite the tube, when something is mounted there
    if land:
        p = math.sqrt(2.0 * R * 1.2 * MM)
        sag = R - math.sqrt(R * R - p * p)
        side = g2_corner((p, -sag - 0.4 * MM), (p, 0.0), (p - 0.7 * MM, 0.0), 4)
        pad = [_turn([(r, zz) for r, zz in side] + [(p - 0.7 * MM - SUPPORT, 0.0)], CAST), lathe([(p - 0.7 * MM - SUPPORT, 0.0), (0.0, 0.0)], SEG, CAST)]
        out.append(_weld(pad, CAST).moved((0.0, 0.0, -R), (180.0, 0.0, 0.0)))
    return out


# -- the part --------------------------------------------------------------------------------------


@model("arm_link")
def arm_link(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the upper arm of a collaborative robot, all satin white: two cast joint seats
    that sweep into the tube between them. A seat face nothing is bolted to (``free``) is closed
    by a domed lid; a rim something is mounted on gets a flat land."""
    shaft, near, far = build.geoms[0], build.geoms[1], build.geoms[2]
    rt, length = float(shaft.size[0]), float(shaft.size[1])
    ra, w, rb = float(near.size[0]), float(near.size[1]), float(far.size[0])
    span = length - ra - rb
    # Each casting rises one drum radius towards the other where there is room, with the tube
    # between them; on a short link the two castings share the span and meet at one hairline.
    rises = [min(R, 0.45 * span) for R in (ra, rb)]
    joined = span - sum(rises) - 2.0 * SEAM < 10.0 * MM
    if joined:
        rises = [(span - SEAM) * R / (ra + rb) for R in (ra, rb)]
    meshes: list[Mesh] = []
    for R, rise, names, rim, flip in ((ra, rises[0], ("a+", "a-"), "base", False), (rb, rises[1], ("b+", "b-"), "end", True)):
        seat = _seat(R, w / 2, rt, rise, tuple(name in free for name in names), rim not in free, seam=not (joined and flip))
        meshes += [m.mirrored(2).moved((0.0, 0.0, length)) for m in seat] if flip else seat
    z0, z1 = ra + rises[0] + SEAM, length - rb - rises[1] - SEAM
    if not joined:
        levels = np.linspace(z0, z1, int(np.clip(math.ceil((z1 - z0) / 0.05), 1, 8)) + 1)
        meshes.append(_turn([(rt, float(z)) for z in levels], CAST))
    size, other = round(2000 * ra), round(2000 * rb)
    text = f"L-{size} x {round(1000 * length)}" if size == other else f"L-{size}/{other} x {round(1000 * length)}"
    height = min(0.085 * rt, 2.4 * MM, (z1 - z0 - 12.0 * MM) / (0.95 * len(text)))
    if not joined and height >= 1.4 * MM:
        meshes.append(_etch(text, height, 0.5 * (z0 + z1), rt))
    return {shaft.group: [m for m in meshes if m is not None]}
