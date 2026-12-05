"""What the kit's sensors look like: ``camera``, ``distance`` and ``bumper``.

* ``camera``: a compact machine-vision camera (a black anodised, finned body with a rear plate, a
  locking circular connector and a status LED) carrying a small fixed-focal lens with knurled iris
  and focus rings and their locking thumbscrews. The head hangs in a U-bracket on two pivot screws
  and leans about the kit's pivot by ``tilt``; a locking screw travels in an arc slot beside a scale.
  The front of the lens stays behind the point the kit's camera looks from.
* ``distance``: a time-of-flight breakout board on two brass standoffs and a pin socket: the laser
  ranging module with its emitter and receiver windows facing +Z, regulator, level shifter,
  passives, and the soldered tails of a six-pin header.
* ``bumper``: an ultra-subminiature snap-action switch (hinge lever, plunger, gull-wing terminals,
  printed ratings) on a small board, under a sprung paddle with a ribbed rubber face.

Everything is drawn in millimetres and scaled to metres on the way out.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, cylinder, extrude, lathe, loft, rectangle
from robot_builder.cad.mesh import circle as _circle2

MATERIALS.setdefault("lens_black", ((0.030, 0.030, 0.034, 1.0), 0.55, 0.65, 0.04))  # satin black anodised lens barrel
PBR.setdefault("lens_black", (0.0, 0.36))
MATERIALS.setdefault("led_green", ((0.25, 0.95, 0.40, 1.0), 0.70, 0.85, 0.05))
PBR.setdefault("led_green", (0.0, 0.18))
MATERIALS.setdefault("tin", ((0.80, 0.80, 0.78, 1.0), 0.85, 0.85, 0.14))  # solder and tinned leads
PBR.setdefault("tin", (1.0, 0.30))
MATERIALS.setdefault("ceramic_tan", ((0.60, 0.45, 0.30, 1.0), 0.20, 0.30, 0.0))  # chip capacitors
PBR.setdefault("ceramic_tan", (0.0, 0.60))
MATERIALS.setdefault("ir_filter", ((0.80, 0.62, 0.10, 1.0), 0.90, 0.95, 0.25))  # the gold-looking windows of a ToF module
PBR.setdefault("ir_filter", (0.0, 0.12))
MATERIALS.setdefault("chip_black", ((0.045, 0.045, 0.05, 1.0), 0.25, 0.35, 0.01))  # moulded epoxy packages
PBR.setdefault("chip_black", (0.0, 0.55))

MM = 0.001


# -- helpers ---------------------------------------------------------------------------------------


def _l3(outline, z: float) -> np.ndarray:
    outline = np.asarray(outline, dtype=float)
    return np.column_stack([outline, np.full(len(outline), float(z))])


def _ring(radius: float, z: float, n: int = 48, start: float = 0.0) -> np.ndarray:
    return _l3(_circle2(radius, n, start), z)


def _skin(loops, material: str, smooth: bool = True) -> Mesh:
    """Bands between successive closed loops of equal length (each (n, 3), counter-clockwise seen
    from the side the loops advance to). Like ``lathe`` for outlines that are not circles: going up
    an outline faces outward, going inward at one height faces up, coming down a bore faces inward."""
    loops = [np.asarray(loop, dtype=float) for loop in loops]
    n = len(loops[0])
    index = np.arange(n)
    following = (index + 1) % n
    vertices, faces, base = [], [], 0
    for lower, upper in zip(loops[:-1], loops[1:]):
        if smooth:
            vertices += [lower, upper]
            faces.append(np.stack([base + index, base + following, base + n + following], axis=1))
            faces.append(np.stack([base + index, base + n + following, base + n + index], axis=1))
            base += 2 * n
        else:
            vertices.append(np.stack([lower[index], lower[following], upper[following], upper[index]], axis=1).reshape(-1, 3))
            corner = base + 4 * index
            faces.append(np.stack([corner, corner + 1, corner + 2], axis=1))
            faces.append(np.stack([corner, corner + 2, corner + 3], axis=1))
            base += 4 * n
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return Mesh(vertices, faces[area > 1e-9], material)


def _fan(loop, material: str, down: bool = False) -> Mesh:
    """A flat cap over a convex loop, facing the side from which the loop runs counter-clockwise."""
    loop = np.asarray(loop, dtype=float)
    n = len(loop)
    index = np.arange(n)
    faces = np.stack([np.zeros(n, dtype=int), 1 + index, 1 + (index + 1) % n], axis=1)
    return Mesh(np.vstack([loop.mean(axis=0), loop]), faces[:, ::-1] if down else faces, material)


def _smooth_cap(profile, apex: float, n: int, material: str) -> Mesh:
    """A dome about Z, smooth all over: rings of (radius, z) from the rim inward, then its apex."""
    angles = 2 * math.pi * np.arange(n) / n
    vertices = [np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(n, z)]) for r, z in profile]
    vertices.append(np.array([[0.0, 0.0, apex]]))
    faces = []
    index = np.arange(n)
    following = (index + 1) % n
    for k in range(len(profile) - 1):
        a, b = k * n, (k + 1) * n
        faces.append(np.stack([a + index, a + following, b + following], axis=1))
        faces.append(np.stack([a + index, b + following, b + index], axis=1))
    last = (len(profile) - 1) * n
    faces.append(np.stack([last + index, last + following, np.full(n, len(profile) * n)], axis=1))
    return Mesh(np.concatenate(vertices), np.concatenate(faces), material)


def _signed_area(polygon) -> float:
    polygon = np.asarray(polygon, dtype=float)
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _offset(polygon, distance: float) -> np.ndarray:
    """A counter-clockwise outline grown outward by ``distance`` (negative shrinks), mitred."""
    p = np.asarray(polygon, dtype=float)

    def normals(edges):
        length = np.linalg.norm(edges, axis=1, keepdims=True)
        length[length < 1e-12] = 1.0
        return np.stack([edges[:, 1], -edges[:, 0]], axis=1) / length

    before, after = normals(p - np.roll(p, 1, axis=0)), normals(np.roll(p, -1, axis=0) - p)
    mitre = before + after
    length = np.linalg.norm(mitre, axis=1, keepdims=True)
    length[length < 1e-9] = 1.0
    mitre = mitre / length
    cosine = np.clip(np.sum(mitre * before, axis=1, keepdims=True), 0.35, 1.0)
    return p + distance * mitre / cosine


def _crosses(a, b, c, d) -> bool:
    def side(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1, d2, d3, d4 = side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)
    return d1 * d2 < -1e-12 and d3 * d4 < -1e-12


def _triangulate(outer, holes=()) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a polygon with holes: (points (n, 2), faces), counter-clockwise. Each hole is
    joined to the outline by a bridge, then ears are clipped."""
    outer = np.asarray(outer, dtype=float)
    if _signed_area(outer) < 0:
        outer = outer[::-1]
    points = [outer]
    ring = list(range(len(outer)))
    pending, count = [], len(outer)
    for hole in holes:
        hole = np.asarray(hole, dtype=float)
        if _signed_area(hole) > 0:
            hole = hole[::-1]
        points.append(hole)
        pending.append(list(range(count, count + len(hole))))
        count += len(hole)
    points = np.concatenate(points)
    pending.sort(key=lambda loop: -max(points[i][0] for i in loop))
    bridged = set()
    while pending:
        hole = pending.pop(0)
        start = max(range(len(hole)), key=lambda k: points[hole[k]][0])
        origin = points[hole[start]]
        edges = [(ring[k], ring[(k + 1) % len(ring)]) for k in range(len(ring))]
        for loop in [hole] + pending:
            edges += [(loop[k], loop[(k + 1) % len(loop)]) for k in range(len(loop))]
        order = sorted(range(len(ring)), key=lambda k: (ring[k] in bridged, float(np.sum((points[ring[k]] - origin) ** 2))))
        chosen = order[0]
        for k in order:
            target = points[ring[k]]
            if not any(_crosses(origin, target, points[i], points[j]) for i, j in edges if hole[start] not in (i, j) and ring[k] not in (i, j)):
                chosen = k
                break
        bridged.update((ring[chosen], hole[start]))
        ring = ring[: chosen + 1] + hole[start:] + hole[: start + 1] + ring[chosen:]
    triangles, guard = [], 0
    while len(ring) > 3 and guard < 20000:
        guard += 1
        at = points[np.asarray(ring)]
        clipped = False
        for i in range(len(ring)):
            a, b, c = points[ring[i - 1]], points[ring[i]], points[ring[(i + 1) % len(ring)]]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-12:
                continue
            d1 = (b[0] - a[0]) * (at[:, 1] - a[1]) - (b[1] - a[1]) * (at[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (at[:, 1] - b[1]) - (c[1] - b[1]) * (at[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (at[:, 1] - c[1]) - (a[1] - c[1]) * (at[:, 0] - c[0])
            inside = (d1 >= -1e-10) & (d2 >= -1e-10) & (d3 >= -1e-10)
            same = (np.abs(at - a).sum(axis=1) < 1e-9) | (np.abs(at - b).sum(axis=1) < 1e-9) | (np.abs(at - c).sum(axis=1) < 1e-9)
            if np.any(inside & ~same):
                continue
            triangles.append((ring[i - 1], ring[i], ring[(i + 1) % len(ring)]))
            del ring[i]
            clipped = True
            break
        if not clipped:
            def bend(i: int) -> float:
                u, v = points[ring[i]] - points[ring[i - 1]], points[ring[(i + 1) % len(ring)]] - points[ring[i]]
                return abs(float(u[0] * v[1] - u[1] * v[0]))

            flattest = min(range(len(ring)), key=bend)
            del ring[flattest]
    if len(ring) == 3:
        triangles.append(tuple(ring))
    return points, np.asarray(triangles, dtype=int).reshape(-1, 3)


def _plate(outer, holes, thickness: float, chamfer: float, material: str, smooth: bool = True) -> list[Mesh]:
    """A plate from z = 0 to ``thickness`` with through holes; every edge, the holes' too, is broken."""
    outer = np.asarray(outer, dtype=float)
    if _signed_area(outer) < 0:
        outer = outer[::-1]
    holes = [np.asarray(h, dtype=float) if _signed_area(h) > 0 else np.asarray(h, dtype=float)[::-1] for h in holes]
    face_outer = _offset(outer, -chamfer)
    face_holes = [_offset(h, chamfer) for h in holes]
    points, triangles = _triangulate(face_outer, face_holes)
    out = [Mesh(_l3(points, thickness), triangles, material), Mesh(_l3(points, 0.0), triangles[:, ::-1].copy(), material)]
    out.append(_skin([_l3(face_outer, 0.0), _l3(outer, chamfer), _l3(outer, thickness - chamfer), _l3(face_outer, thickness)], material, smooth))
    for hole, wide in zip(holes, face_holes):
        out.append(_skin([_l3(wide, thickness), _l3(hole, thickness - chamfer), _l3(hole, chamfer), _l3(wide, 0.0)], material, True))
    return out


def _slab(x: float, y: float, z0: float, z1: float, corner: float, chamfer: float, material: str, fillet: float = 0.0, segments: int = 5) -> Mesh:
    """A flat block with rounded corners: bottom edge chamfered, top edge chamfered or, with
    ``fillet``, rounded over."""
    def outline(inset: float):
        return rectangle(x - 2 * inset, y - 2 * inset, max(corner - inset, 0.05), segments)

    sections = [(outline(chamfer), z0), (outline(0.0), z0 + chamfer)]
    if fillet > 0:
        for k in range(6):
            angle = math.radians(90.0 * k / 5)
            sections.append((outline(fillet * (1.0 - math.cos(angle))), z1 - fillet + fillet * math.sin(angle)))
    else:
        sections += [(outline(0.0), z1 - chamfer), (outline(chamfer), z1)]
    return loft(sections, material, smooth=True)


def _hexagon(radius: float, z: float, n: int = 24) -> np.ndarray:
    """A hexagon of circumradius ``radius`` as n points (n a multiple of 6), to stitch to a circle."""
    per = n // 6
    corners = [np.array([radius * math.cos(math.radians(60.0 * k)), radius * math.sin(math.radians(60.0 * k))]) for k in range(7)]
    points = [corners[k] + (corners[k + 1] - corners[k]) * j / per for k in range(6) for j in range(per)]
    return _l3(points, z)


def _cap_screw(radius: float, height: float, socket: float, material: str = "screw", n: int = 24, washer: float = 0.0) -> list[Mesh]:
    """A socket screw head standing on z = 0 with a real hexagonal socket (``socket`` = its corner radius)."""
    c = min(0.18 * radius, 0.3 * height)
    depth = min(0.6 * height, 1.2 * socket)
    out = [
        _skin([_ring(radius - 0.4 * c, 0.0, n), _ring(radius, 0.4 * c, n), _ring(radius, height - c, n), _ring(radius - c, height, n), _ring(socket * 1.12, height, n), _hexagon(socket, height - 0.25 * c, n)], material),
        _skin([_hexagon(socket, height - 0.25 * c, n), _hexagon(socket * 0.96, height - depth, n)], material, smooth=False),
        _fan(_hexagon(socket * 0.96, height - depth, n), material),
    ]
    if washer > 0:
        out = [m.moved((0, 0, washer)) for m in out]
        out.append(lathe([(radius * 0.6, 0.0), (radius * 1.22 - 0.08, 0.0), (radius * 1.22, 0.08), (radius * 1.22, washer - 0.08), (radius * 1.22 - 0.08, washer), (radius * 0.6, washer)], n, "steel"))
    return out


def _knurl(valley: float, top: float, z0: float, z1: float, ribs: int, material: str, bevel: float = 0.3) -> Mesh:
    """A straight-knurled ring: flat-topped ribs along Z, run out to a plain circle at both ends."""
    angles, radii = [], []
    step = 2 * math.pi / ribs
    for k in range(ribs):
        for fraction, radius in ((0.0, valley), (0.24, top), (0.62, top), (0.86, valley)):
            angles.append((k + fraction) * step)
            radii.append(radius)
    angles, radii = np.asarray(angles), np.asarray(radii)

    def loop(r, z):
        return np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(len(angles), z)])

    low = np.full(len(angles), valley - 0.25)
    return _skin([loop(low, z0), loop(np.minimum(radii, valley + 0.02), z0 + 0.02), loop(radii, z0 + bevel), loop(radii, z1 - bevel), loop(np.minimum(radii, valley + 0.02), z1 - 0.02), loop(low, z1)], material, smooth=False)


def _thumbscrew(radius: float, height: float, material: str = "steel") -> list[Mesh]:
    """A small knurled locking screw standing on z = 0."""
    ribs = 14
    angles = 2 * math.pi * np.arange(2 * ribs) / (2 * ribs)
    radii = np.where(np.arange(2 * ribs) % 2 == 0, radius, radius * 0.88)

    def loop(r, z):
        return np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(len(angles), z)])

    slot = 0.22 * radius
    return [
        lathe([(radius * 0.55, 0.0), (radius * 0.55, 0.25 * height), (radius * 0.80, 0.25 * height)], 20, material),
        _skin([loop(radii * 0.8, 0.25 * height), loop(radii, 0.33 * height), loop(radii, 0.86 * height), loop(np.full(2 * ribs, radius * 0.80), height)], material, smooth=False),
        _fan(loop(np.full(2 * ribs, radius * 0.80), height), material),
        box((radius * 1.5, slot, 0.2), chamfer=0.03, material="screw").moved((0, 0, height)),
    ]


def _spring(radius: float, wire: float, z0: float, z1: float, turns: float, material: str = "steel", per_turn: int = 14, sides: int = 6) -> list[Mesh]:
    steps = int(turns * per_turn)
    loops = []
    for k in range(steps + 1):
        angle = 2 * math.pi * turns * k / steps
        # closed, flat end coils: the pitch eases in and out
        f = k / steps
        z = z0 + wire + (z1 - z0 - 2 * wire) * (f - math.sin(2 * math.pi * f) / (2 * math.pi) * 0.6)
        radial = np.array([math.cos(angle), math.sin(angle), 0.0])
        centre = radius * radial + np.array([0.0, 0.0, z])
        loops.append(np.array([centre + wire * (math.cos(a) * np.array([0.0, 0.0, 1.0]) + math.sin(a) * radial) for a in 2 * math.pi * np.arange(sides) / sides]))
    return [_skin(loops, material), _fan(loops[0], material, down=True), _fan(loops[-1], material)]


# A stroke font for printed and engraved markings, on a 4 x 6 grid.
_O = [(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]
_GLYPHS = {
    "0": [_O], "O": [_O],
    "1": [[(1, 4.8), (2.2, 6), (2.2, 0)], [(1, 0), (3.4, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 3.8), (0, 0), (4, 0)]],
    "3": [[(0, 6), (4, 6), (2, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0), (0, 0)]],
    "6": [[(4, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.5), (3, 3.5), (0, 3.5)]],
    "7": [[(0, 6), (4, 6), (1.5, 0)]],
    "8": [[(1, 3.3), (0, 4.2), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.3), (1, 3.3), (0, 2.4), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.4), (3, 3.3)]],
    "9": [[(0, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3.5), (1, 2.5), (4, 2.5)]],
    "A": [[(0, 0), (2, 6), (4, 0)], [(0.8, 2.2), (3.2, 2.2)]],
    "C": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    "D": [[(0, 0), (0, 6), (2.5, 6), (4, 4.5), (4, 1.5), (2.5, 0), (0, 0)]],
    "E": [[(4, 0), (0, 0), (0, 6), (4, 6)], [(0, 3.3), (3, 3.3)]],
    "F": [[(0, 0), (0, 6), (4, 6)], [(0, 3.3), (3, 3.3)]],
    "G": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 3), (2.2, 3)]],
    "I": [[(2, 0), (2, 6)]],
    "L": [[(0, 6), (0, 0), (4, 0)]],
    "M": [[(0, 0), (0, 6), (2, 2.5), (4, 6), (4, 0)]],
    "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    "P": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.3), (0, 3.3)]],
    "R": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.3), (0, 3.3)], [(2, 3.3), (4, 0)]],
    "S": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4.2), (1, 3.3), (3, 3.3), (4, 2.4), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "T": [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    "U": [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]],
    "V": [[(0, 6), (2, 0), (4, 6)]],
    "W": [[(0, 6), (1, 0), (2, 4), (3, 0), (4, 6)]],
    "X": [[(0, 0), (4, 6)], [(0, 6), (4, 0)]],
    ":": [[(1.9, 1.2), (2.1, 1.2)], [(1.9, 4.4), (2.1, 4.4)]],
    ".": [[(1.9, 0.2), (2.1, 0.2)]],
    "-": [[(0.6, 3), (3.4, 3)]],
    "/": [[(0.5, 0), (3.5, 6)]],
    "|": [[(2, -1), (2, 7)]],
}


def _text(string: str, height: float, place, material: str = "label", lift: float = 0.1, weight: float = 0.15) -> Mesh | None:
    """Markings as raised strokes. ``place(x, y, h)`` puts a point of the text plane (x along the
    line, y up the letters, h off the surface) into space; the text is centred on x = 0, y = 0."""
    scale, stroke = height / 6.0, weight * height
    advance = 5.5 * scale
    x0 = -0.5 * (advance * len(string) - 1.5 * scale)
    vertices, faces = [], []
    for character in string:
        for line in _GLYPHS.get(character.upper(), ()):
            points = np.asarray(line, dtype=float) * scale + np.array([x0, -height / 2])
            for a, b in zip(points[:-1], points[1:]):
                along = b - a
                length = float(np.linalg.norm(along))
                along = along / length if length > 0.25 * scale else np.array([1.0, 0.0])
                across = np.array([-along[1], along[0]])
                a2, b2 = a - along * stroke / 2, b + along * stroke / 2
                corners = [a2 - across * stroke / 2, b2 - across * stroke / 2, b2 + across * stroke / 2, a2 + across * stroke / 2]
                base = len(vertices)
                vertices += [place(x, y, -0.05) for x, y in corners] + [place(x, y, lift) for x, y in corners]
                faces += [(base + 4, base + 5, base + 6), (base + 4, base + 6, base + 7)]
                for i in range(4):
                    j = (i + 1) % 4
                    faces += [(base + i, base + j, base + 4 + j), (base + i, base + 4 + j, base + 4 + i)]
        x0 += advance
    if not faces:
        return None
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)


def _on_plane(origin, ex, ey):
    origin, ex, ey = (np.asarray(v, dtype=float) for v in (origin, ex, ey))
    normal = np.cross(ex, ey)
    return lambda x, y, h: origin + ex * x + ey * y + normal * h


def _on_barrel(radius: float, azimuth_deg: float, z: float):
    """Around a cylinder about Z, read with +Z up."""
    def place(x, y, h):
        angle = math.radians(azimuth_deg) + x / radius
        return np.array([(radius + h) * math.cos(angle), (radius + h) * math.sin(angle), z + y])

    return place


def _on_face_ring(radius: float, azimuth_deg: float, z: float):
    """Around a circle on a face looking along +Z, letters' tops outward."""
    def place(x, y, h):
        angle = math.radians(azimuth_deg) - x / radius
        return np.array([(radius + y) * math.cos(angle), (radius + y) * math.sin(angle), z + h])

    return place


def _out(groups: dict) -> dict:
    return {group: [m.scaled((MM, MM, MM)) for m in meshes if m is not None] for group, meshes in groups.items()}


def _flat(items) -> list[Mesh]:
    out = []
    for item in items:
        if item is None:
            continue
        out += _flat(item) if isinstance(item, (list, tuple)) else [item]
    return out


def _moved(meshes, pos=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0)) -> list[Mesh]:
    return [m.moved(pos, euler) for m in _flat(meshes)]


# -- camera ----------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _camera_reference() -> tuple[float, float, float]:
    """Where the kit pivots the camera: (height of the pivot, lens centre and eye point along the
    view axis from it), in mm, read off the kit's own build at 90 degrees of tilt."""
    from robot_builder.kit import build_part

    level = build_part("camera", {"tilt": 90.0})
    return 1000.0 * level.geoms[1].pos[2], 1000.0 * level.geoms[1].pos[0], 1000.0 * level.sensor.pos[0]


@lru_cache(maxsize=8)
def _lens(radius: float, start: float, front: float) -> tuple:
    """The lens about +Z, drawn at 9 mm radius from z = 0 (its seat on the body) to 13.5 (its front
    rim) and scaled to the kit's lens cylinder."""
    black = "lens_black"
    n = 52
    parts = []
    profile = [
        (8.3, -0.3), (8.7, -0.3), (8.7, 0.75), (8.55, 0.9), (8.2, 0.9), (8.2, 1.25), (8.6, 1.3),  # mount collar and a relief groove
        (8.95, 1.4), (8.95, 3.2),  # under the iris ring's knurl
        (9.3, 3.2), (9.42, 3.32), (9.42, 4.3), (9.3, 4.42), (8.5, 4.42), (8.5, 4.6),  # the iris ring's scale band
        (9.1, 4.6), (9.22, 4.72), (9.22, 5.78), (9.1, 5.9), (8.5, 5.9), (8.5, 6.08),  # fixed barrel with the index line
        (9.3, 6.08), (9.42, 6.2), (9.42, 7.18), (9.3, 7.3),  # the focus ring's scale band
        (8.95, 7.3), (8.95, 9.4), (8.5, 9.45), (8.5, 9.7),  # under the focus ring's knurl
        (8.9, 9.7), (8.9, 10.15),  # under the accent ring
        (9.0, 10.15), (9.4, 10.9), (9.86, 11.42), (10.0, 11.62), (10.0, 13.15), (9.9, 13.38), (9.7, 13.5),  # flared front barrel
        (9.42, 13.5), (9.3, 13.38),  # rim
        (9.3, 13.15), (9.2, 13.05), (9.3, 12.95), (9.3, 12.85), (9.2, 12.75), (9.3, 12.65), (9.3, 12.35),  # filter thread
        (8.9, 12.35), (8.9, 12.5), (8.8, 12.6), (7.55, 12.6), (7.35, 12.4),  # retaining ring
        (7.35, 11.5), (7.0, 11.5), (4.6, 8.8), (4.6, 8.2), (4.2, 8.2), (4.2, 7.6), (2.2, 7.3), (2.2, 6.6), (0.0, 6.6),  # the dark barrel behind the glass
    ]
    parts.append(lathe(profile, n, black))
    parts.append(_knurl(9.2, 9.62, 1.35, 3.2, 40, black))
    parts.append(_knurl(9.2, 9.62, 7.3, 9.45, 40, black))
    parts.append(lathe([(8.8, 9.72), (9.22, 9.72), (9.3, 9.8), (9.3, 10.05), (9.22, 10.13), (8.8, 10.13)], n, "accent"))
    parts.append(lathe([(8.75, -0.25), (9.0, -0.25), (9.0, -0.05), (8.75, 0.02)], n, "steel"))  # the bright edge of the mount thread
    # the front element: a shallow dome held by the retaining ring, and a second element deep in the barrel
    def dome(rim: float, sag: float, z: float, steps: int = 6):
        curve = (rim * rim + sag * sag) / (2 * sag)
        radii = [rim * k / steps for k in range(steps, 0, -1)]
        return _smooth_cap([(r, z + sag - (curve - math.sqrt(curve * curve - r * r))) for r in radii], z + sag, n, "glass")

    parts.append(dome(7.37, 0.95, 11.85))
    parts.append(dome(4.22, 0.5, 7.9, 3))
    # two pin-spanner slots in the retaining ring
    for azimuth in (20.0, 200.0):
        parts.append(box((0.9, 0.45, 0.2), chamfer=0.04, material="screw").moved((8.15 * math.cos(math.radians(azimuth)), 8.15 * math.sin(math.radians(azimuth)), 12.56), (0, 0, azimuth)))
    # engravings, filled white: lens data round the retaining ring, scales on the rings, an index line
    parts.append(_text("8MM 1:1.4", 0.72, _on_face_ring(8.17, 110.0, 12.6), lift=0.1))
    parts.append(_text("C-MOUNT 5MP", 0.62, _on_face_ring(8.17, -70.0, 12.6), lift=0.1))
    for value, azimuth in (("16", 142.0), ("8", 158.0), ("4", 172.0), ("2", 186.0), ("1.4", 202.0), ("C", 126.0)):
        parts.append(_text(value, 0.62, _on_barrel(9.42, azimuth, 3.81)))
    for value, azimuth in (("0.1", 140.0), ("0.2", 160.0), ("0.5", 178.0), ("1", 194.0), ("M", 206.0), ("N", 124.0)):
        parts.append(_text(value, 0.62, _on_barrel(9.42, azimuth, 6.69)))
    parts.append(_text("|", 0.7, _on_barrel(9.22, 180.0, 5.25), material="accent", weight=0.3))
    parts.append(_text("F", 0.5, _on_barrel(9.22, 170.0, 5.25)))
    # locking thumbscrews in both rings
    for azimuth, z in ((218.0, 2.28), (150.0, 8.38)):
        a = math.radians(azimuth)
        for m in _flat(_thumbscrew(0.95, 1.35)):
            parts.append(m.moved((0, 0, 0), (0, 90, 0)).moved((0, 0, 0), (0, 0, azimuth)).moved((9.5 * math.cos(a), 9.5 * math.sin(a), z)))
    k, s = radius / 9.0, (front - start) / 13.5
    return tuple(m.scaled((k, k, s)).moved((0, 0, start)) for m in _flat(parts))


@lru_cache(maxsize=4)
def _cheek(sx: float, sz: float, pivot: float, thick: float, slot_radius: float) -> tuple:
    """One side plate of the bracket in its own plane (x, height), from 0 to ``thick``: rounded top
    corners and the arc slot the tilt lock travels in."""
    r = 4.0
    outline = [(-sx / 2, 0.0), (sx / 2, 0.0)]
    outline += [(sx / 2 - r + r * math.cos(a), sz - r + r * math.sin(a)) for a in np.linspace(0.0, math.pi / 2, 9)]
    outline += [(-sx / 2 + r + r * math.cos(a), sz - r + r * math.sin(a)) for a in np.linspace(math.pi / 2, math.pi, 9)]
    half, a0, a1 = 1.3, math.radians(135.0 - 4.0), math.radians(225.0 + 4.0)
    slot = [((slot_radius + half) * math.cos(a), pivot + (slot_radius + half) * math.sin(a)) for a in np.linspace(a0, a1, 19)]
    slot += [(slot_radius * math.cos(a1) + half * math.cos(a1 + b), pivot + slot_radius * math.sin(a1) + half * math.sin(a1 + b)) for b in np.linspace(0.0, math.pi, 8)[1:-1]]
    slot += [((slot_radius - half) * math.cos(a), pivot + (slot_radius - half) * math.sin(a)) for a in np.linspace(a1, a0, 19)]
    slot += [(slot_radius * math.cos(a0) + half * math.cos(a0 + math.pi + b), pivot + slot_radius * math.sin(a0) + half * math.sin(a0 + math.pi + b)) for b in np.linspace(0.0, math.pi, 8)[1:-1]]
    return tuple(_plate(outline, [slot], thick, 0.35, "aluminium"))


@model("camera")
def camera(part_type: str, params: dict, build) -> dict:
    body, lens = build.geoms[0], build.geoms[1]
    sx, sy, sz = (1000.0 * v for v in body.size)
    axis = np.asarray(build.sensor.z, dtype=float)
    tilt = math.degrees(math.atan2(axis[0], axis[2]))
    pivot, lens_mid, eye = _camera_reference()
    lens_r, lens_l = 1000.0 * lens.size[0], 1000.0 * lens.size[1]
    w0, w1 = lens_mid - lens_l / 2, lens_mid + lens_l / 2  # the kit's lens cylinder along the view axis from the pivot
    front = min(eye - 0.5, w1 + 1.5)  # the rim of the lens: behind the point the camera looks from
    cheek_t, base_t, gap = 2.8, 2.2, 0.5
    hy = sy / 2 - cheek_t - gap
    reach_top, reach_bottom = sz - pivot + 1.6, pivot - base_t - 0.5  # how far the head may swing out from the pivot
    hu = min(sx / 2 - 4.5, 0.93 * reach_bottom)
    fixed, head = [], []

    # the bracket: a base plate between two cheeks
    c = 0.35
    base_profile = [(-sx / 2 + c, 0.0), (sx / 2 - c, 0.0), (sx / 2, c), (sx / 2, base_t - c), (sx / 2 - c, base_t), (-sx / 2 + c, base_t), (-sx / 2, base_t - c), (-sx / 2, c)]
    width = sy - 2 * cheek_t
    fixed.append(loft([(base_profile, 0.0), (base_profile, width)], "aluminium", cap=False).moved((0, width / 2, 0), (90, 0, 0)))
    slot_radius = min(9.0, reach_bottom - 2.0)
    cheek = _cheek(sx, sz, pivot, cheek_t, slot_radius)
    for side in (1.0, -1.0):
        y_out = side * sy / 2
        fixed += _moved(cheek, (0, sy / 2 if side > 0 else -sy / 2 + cheek_t, 0), (90, 0, 0))
        turn = (-90.0, 0, 0) if side > 0 else (90.0, 0, 0)
        # pivot screw, and the tilt lock where the slot meets the head at this tilt
        fixed += _moved(_cap_screw(2.6, 1.3, 1.25, "steel_dark", washer=0.3), (0, y_out, pivot), turn)
        angle = math.radians(225.0 - tilt)
        fixed += _moved(_cap_screw(1.9, 1.3, 0.95, "screw", washer=0.3), (slot_radius * math.cos(angle), y_out, pivot + slot_radius * math.sin(angle)), turn)
        # the tilt scale beside the slot
        ex = np.array([-side, 0.0, 0.0])
        for degrees in range(0, 91, 15):
            a = math.radians(225.0 - degrees)
            major = degrees % 45 == 0
            length = 1.3 if major else 0.8
            mid = slot_radius + 1.3 + 0.45 + length / 2
            tick = box((length, 0.22, 0.2), material="screw").moved((0, 0, 0), (0, -math.degrees(a), 0))
            fixed.append(tick.moved((mid * math.cos(a), y_out, pivot + mid * math.sin(a))))
            if major:
                at = slot_radius + 1.3 + 0.45 + 1.3 + 0.85
                fixed.append(_text(str(degrees), 0.8, _on_plane((at * math.cos(a), y_out, pivot + at * math.sin(a)), ex, (0, 0, 1)), material="screw"))
        # the boss the head turns on, between head and cheek
        head.append(cylinder(3.4, gap + 0.3, material="aluminium_dark", segments=32).moved((0, side * (hy + gap / 2 - 0.15), 0), (90, 0, 0)))
    for x in (-sx / 2 + 2.6, sx / 2 - 2.6):
        for y in (-width / 2 + 3.0, width / 2 - 3.0):
            fixed += _moved(_cap_screw(1.5, 1.0, 0.75, "screw", n=12), (x, y, base_t))

    # the camera head, drawn about the pivot with the view axis along +Z, then leant by the tilt
    w_back = -0.71 * reach_bottom  # rear face
    hu_back = min(hu, 0.95 * math.sqrt(max(reach_bottom**2 - w_back**2, 1.0)))
    w_rear = -0.95 * math.sqrt(max(reach_bottom**2 - hu**2, 1.0))  # where the rear taper starts
    w_shoulder = min(w0 - 0.9, 0.97 * math.sqrt(max(reach_top**2 - hu**2, 1.0)))  # where the front taper starts
    hu_front = min(hu - 0.8, 0.97 * math.sqrt(max(reach_top**2 - w0**2, 1.0)))

    def section(half_u: float, half_y: float, w: float):
        return (rectangle(2 * half_u, 2 * half_y, 1.2, 4), w)

    plate_t = 1.0
    slope = (hu - hu_back) / (w_rear - w_back)
    hu_plate = hu_back + slope * plate_t
    sections = [section(hu_plate, hy, w_back + plate_t), section(hu, hy, w_rear)]
    fins, pitch, cut, depth = 5, 1.6, 0.8, 0.9
    first = w_rear + 0.5
    span = w_shoulder - 1.0 - first
    fins = max(1, min(fins, int((span + pitch - cut) / pitch)))
    for k in range(fins):
        a = first + k * pitch
        sections += [section(hu, hy, a), section(hu - depth, hy - depth, a + 0.12), section(hu - depth, hy - depth, a + cut - 0.12), section(hu, hy, a + cut)]
    sections += [section(hu, hy, w_shoulder), section(hu_front, hy - (hu - hu_front), w0)]
    head.append(loft(sections, "aluminium_dark", smooth=True))
    # the rear plate, a step smaller than the body
    inset = 0.2
    head.append(loft([section(hu_back - inset - 0.25, hy - inset - 0.25, w_back), section(hu_back - inset + 0.1 * slope, hy - inset, w_back + 0.25), section(hu_plate - inset, hy - inset, w_back + plate_t + 0.05)], "aluminium_dark", smooth=True))
    back = (180.0, 0.0, 0.0)  # things drawn standing on z = 0 face the rear

    def rear(meshes, u: float, y: float):
        return _moved(meshes, (u, y, w_back), back)

    # locking circular connector: hex flange, threaded shell, insulator, gold pins and a key
    proud = min(2.6, 0.985 * math.sqrt(max(reach_bottom**2 - 3.4**2, 1.0)) + w_back)
    shell = [(3.7, 0.0), (3.7, 0.45), (3.4, 0.55)]
    turns = 4
    lead = (proud - 0.95) / turns
    for k in range(turns):
        z = 0.6 + k * lead
        shell += [(3.4, z), (3.16, z + 0.3 * lead), (3.16, z + 0.55 * lead), (3.4, z + 0.85 * lead)]
    shell += [(3.4, proud - 0.15), (3.28, proud), (2.85, proud), (2.75, proud - 0.1), (2.75, 0.75)]
    connector = [
        extrude(_circle2(4.25, 6, 30.0), 0.55, "steel", chamfer=0.12),
        lathe(shell, 40, "steel"),
        lathe([(2.75, 0.8), (0.0, 0.8)], 40, "plastic_black"),
        box((0.55, 0.7, proud - 1.0), chamfer=0.08, material="steel").moved((2.55, 0, 0.75 + (proud - 1.0) / 2)),
    ]
    for x, y in [(0.0, 0.0)] + [(1.55 * math.cos(math.radians(a)), 1.55 * math.sin(math.radians(a))) for a in range(30, 360, 60)]:
        connector.append(cylinder(0.27, proud - 1.1, chamfer=0.08, segments=10, material="gold").moved((x, y, 0.8 + (proud - 1.1) / 2)))
    y_conn = -0.36 * hy
    head += rear(connector, 0.0, y_conn)
    # status LED in a bezel, and the plate's four screws
    y_led = 0.52 * hy
    head += rear([lathe([(1.0, 0.0), (1.35, 0.0), (1.35, 0.22), (1.2, 0.34), (0.95, 0.34)], 24, "steel"), lathe([(0.95, 0.2), (0.9, 0.5), (0.7, 0.72), (0.38, 0.86), (0.0, 0.9)], 24, "led_green")], -0.42 * hu_back, y_led)
    for u in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            head += rear(_cap_screw(0.95, 0.45, 0.5, "steel", n=12), u * (hu_back - 2.0), y * (hy - 2.1))
    head.append(_text("PWR", 0.75, _on_plane((-0.42 * hu_back + 2.4, y_led, w_back), (0, -1, 0), (-1, 0, 0))))
    head.append(_text("I/O 12-24V", 0.7, _on_plane((-(hu_back - 1.75), y_conn, w_back), (0, -1, 0), (-1, 0, 0))))
    # model plate on the shoulder in front of the fins, top and bottom
    if w0 - 0.2 - (first + (fins - 1) * pitch + cut) > 1.0:
        mid = (first + (fins - 1) * pitch + cut + w_shoulder) / 2
        head.append(_text("GIGE VISION 5MP", min(0.8, 0.7 * (w_shoulder - (first + (fins - 1) * pitch + cut))), _on_plane((-hu, 0, mid), (0, -1, 0), (0, 0, 1))))
    head += list(_lens(round(lens_r, 4), round(w0, 4), round(front, 4)))

    fixed += _moved(head, (0, 0, pivot), (0, tilt, 0))
    return _out({body.group: fixed})


# -- distance --------------------------------------------------------------------------------------


def _passive(length: float, width: float, height: float, body: str) -> list[Mesh]:
    """A chip resistor or capacitor lying along X on z = 0, with tinned ends."""
    end = 0.24 * length
    return [
        box((length - end, width - 0.08, height - 0.06), chamfer=0.03, material=body).moved((0, 0, (height - 0.06) / 2)),
        box((end, width, height), chamfer=0.05, material="tin").moved((-(length - end) / 2, 0, height / 2)),
        box((end, width, height), chamfer=0.05, material="tin").moved(((length - end) / 2, 0, height / 2)),
    ]


def _sot(length: float, width: float, height: float, leads: tuple, pitch: float) -> list[Mesh]:
    """A small-outline transistor package along X on z = 0 with gull-wing leads: ``leads`` = how
    many on the -Y and +Y sides."""
    out = [loft([(rectangle(length - 0.16, width - 0.16), 0.1), (rectangle(length, width), 0.3), (rectangle(length, width), 0.62 * height), (rectangle(length - 0.24, width - 0.24), height)], "chip_black")]
    out.append(cylinder(0.12, 0.1, segments=10, material="plastic_grey").moved((-length / 2 + 0.4, -width / 2 + 0.35, height - 0.02)))
    for side, count in zip((-1.0, 1.0), leads):
        for k in range(count):
            x = (k - (count - 1) / 2) * pitch
            out.append(box((0.38, 0.5, 0.14), chamfer=0.03, material="tin").moved((x, side * (width / 2 + 0.42), 0.07)))
            out.append(box((0.38, 0.14, 0.42), chamfer=0.03, material="tin").moved((x, side * (width / 2 + 0.12), 0.28)))
    return out


@model("distance")
def distance(part_type: str, params: dict, build) -> dict:
    geom = build.geoms[0]
    lx, ly, lz = (1000.0 * v for v in geom.size)
    board_t = 1.6
    module_h = 1.56
    top = lz - module_h  # the board's top face: the module's windows end level with the top of the kit's box
    under = top - board_t
    out = []
    out.append(_slab(lx, ly, under, top, 0.8, 0.08, "pcb"))
    # underneath: the socket the header plugs into along one long edge, two brass standoffs along the other
    row_y = -ly / 2 + 1.5
    pins = max(2, int((lx - 0.6) / 2.54))
    stub = min(0.5, 0.2 * under)
    block = [(-1.27, -0.85), (-0.85, -1.27), (0.85, -1.27), (1.27, -0.85), (1.27, 0.85), (0.85, 1.27), (-0.85, 1.27), (-1.27, 0.85)]
    for k in range(pins):
        x = (k - (pins - 1) / 2) * 2.54
        out.append(extrude(block, under - stub, "plastic_black", chamfer=0.12).moved((x, row_y, stub)))
        out.append(box((0.64, 0.64, stub + 0.4), chamfer=0.1, material="gold").moved((x, row_y, (stub + 0.4) / 2)))
    out.append(box(((pins - 1) * 2.54, 1.5, under - stub - 0.5), material="plastic_black").moved((0, row_y, stub + 0.25 + (under - stub - 0.5) / 2)))
    hole_x, hole_y = lx / 2 - 2.5, ly / 2 - 2.5
    for sx in (-1.0, 1.0):
        out.append(extrude(_circle2(1.8, 6, 30.0), under, "brass", chamfer=0.15).moved((sx * hole_x, hole_y, 0)))
        out.append(lathe([(1.5, top - 0.05), (2.25, top - 0.05), (2.25, top + 0.1), (1.5, top + 0.1)], 24, "gold"))
        out[-1] = out[-1].moved((sx * hole_x, hole_y, 0))
        out += _moved(_cap_screw(1.8, 1.15, 0.85, "steel", n=24), (sx * hole_x, hole_y, top + 0.1))
    # the header's soldered tails in their plated holes; pin 1 has a square pad
    for k in range(pins):
        x = (k - (pins - 1) / 2) * 2.54
        if k == 0:
            out.append(box((1.7, 1.7, 0.2), material="gold").moved((x, row_y, top)))
        else:
            out.append(lathe([(0.3, top - 0.05), (0.88, top - 0.05), (0.88, top + 0.1), (0.3, top + 0.1)], 20, "gold").moved((x, row_y, 0)))
        out.append(lathe([(0.2, top + 0.1), (0.7, top + 0.1), (0.52, top + 0.3), (0.36, top + 0.62), (0.2, top + 0.7)], 16, "tin").moved((x, row_y, 0)))
        out.append(box((0.5, 0.5, 1.0), chamfer=0.1, material="gold").moved((x, row_y, top + 0.45)))
    # the ranging module: a moulded cap with two apertures over the emitter and the receiver
    mx, my = 4.9, 2.5
    window = [rectangle(1.45, 1.55).copy() + np.array([-1.2, 0.0]), rectangle(1.75, 1.75).copy() + np.array([1.15, 0.0])]
    cap = _plate(rectangle(mx, my, 0.12), window, 0.5, 0.06, "chip_black", smooth=False)
    out += _moved(cap, (0, 0, top + module_h - 0.5))
    out.append(loft([(rectangle(mx - 0.1, my - 0.1), top), (rectangle(mx, my), top + 0.05), (rectangle(mx, my), top + module_h - 0.45)], "chip_black", cap=False))
    for outline in window:
        centre = outline.mean(axis=0)
        size = outline.max(axis=0) - outline.min(axis=0)
        out.append(box((size[0] + 0.3, size[1] + 0.3, 0.3), material="ir_filter").moved((centre[0], centre[1], top + module_h - 0.33)))
    out.append(cylinder(0.14, 0.1, segments=10, material="plastic_grey").moved((-mx / 2 + 0.3, -my / 2 + 0.28, top + module_h - 0.02)))
    # regulator, level shifter and passives
    def place(meshes, x, y, turn=0.0):
        return _moved(meshes, (x, y, top), (0, 0, turn))

    out += place(_sot(2.9, 1.6, 1.1, (3, 2), 0.95), -lx / 2 + 3.0, -0.9)
    out += place(_sot(2.0, 1.25, 0.95, (3, 3), 0.65), lx / 2 - 2.8, -0.9)
    cap_, res = (1.0, 0.5, 0.5, "ceramic_tan"), (1.0, 0.5, 0.35, "chip_black")
    for x, y, turn, kind in (
        (-3.5, 0.9, 90.0, cap_), (3.5, 0.9, 90.0, cap_), (-1.3, -2.3, 0.0, cap_), (0.4, -2.3, 0.0, res), (2.1, -2.3, 0.0, res),
        (-1.6, 2.6, 0.0, res), (0.0, 2.6, 0.0, res), (1.6, 2.6, 0.0, cap_), (-5.6, 1.2, 0.0, cap_),
    ):
        if abs(x) < lx / 2 - 1.0 and abs(y) < ly / 2 - 0.6:
            out += place(_passive(*kind), x, y, turn)
    for x, y in ((-2.4, 1.3), (2.6, -1.3), (-0.6, -1.25), (4.4, 1.1), (-4.3, -2.6), (0.9, 1.75)):
        out.append(lathe([(0.12, top - 0.05), (0.3, top - 0.05), (0.3, top + 0.1), (0.12, top + 0.1)], 12, "gold").moved((x, y, 0)))
    # silkscreen
    out.append(_text("TOF 1M", 0.8, _on_plane((0, ly / 2 - 1.3, top), (1, 0, 0), (0, 1, 0)), weight=0.16))
    out.append(_text("1", 0.7, _on_plane((-(pins - 1) / 2 * 2.54, row_y + 1.55, top), (1, 0, 0), (0, 1, 0))))
    return _out({geom.group: out})


# -- bumper ----------------------------------------------------------------------------------------


@model("bumper")
def bumper(part_type: str, params: dict, build) -> dict:
    base = next(g for g in build.geoms if g.tag != "bumper")
    paddle = next(g for g in build.geoms if g.tag == "bumper")
    bx, by, bz = (1000.0 * v for v in base.size)
    px, py, pt = (1000.0 * v for v in paddle.size)
    z_paddle = 1000.0 * paddle.pos[2] - pt / 2
    z_top = z_paddle + pt
    out = []
    board_t = 1.0
    out.append(_slab(bx, by, 0.0, board_t, 1.0, 0.08, "pcb"))
    # the switch: a moulded case with two mounting holes, a notch the lever hooks into, a plunger
    sl, sw, sh = min(12.8, bx - 1.2), 5.8, z_paddle - board_t - 0.85
    notch = (-sl / 2 + 1.0, -sl / 2 + 1.8)
    case = [(-sl / 2, 0.0), (sl / 2, 0.0), (sl / 2, sh - 0.5), (sl / 2 - 0.5, sh), (notch[1], sh), (notch[1], sh - 0.6), (notch[0], sh - 0.6), (notch[0], sh), (-sl / 2 + 0.3, sh), (-sl / 2, sh - 0.3)]
    holes = [_circle2(1.0, 20) + np.array([x, 0.45 * sh]) for x in (-3.25, 3.25)]
    switch = _plate(case, holes, sw, 0.12, "plastic_black", smooth=False)
    out += _moved(switch, (0, sw / 2, board_t), (90, 0, 0))
    # the two halves of the case meet along a seam; raised rims round the holes as moulded
    for side in (1.0, -1.0):
        turn = (-90.0, 0, 0) if side > 0 else (90.0, 0, 0)
        for x in (-3.25, 3.25):
            out += _moved([lathe([(1.12, 0.0), (1.5, 0.0), (1.5, 0.1), (1.4, 0.2), (1.12, 0.2)], 24, "plastic_black")], (x, side * sw / 2, board_t + 0.45 * sh), turn)
        ex = np.array([-side, 0.0, 0.0])
        out.append(_text("5A 125V", 0.62, _on_plane((0.4 * side, side * sw / 2, board_t + sh - 0.62), ex, (0, 0, 1)), weight=0.14))
        for label, x in (("C", -sl / 2 + 0.9), ("NO", 0.0), ("NC", sl / 2 - 1.3)):
            out.append(_text(label, 0.5, _on_plane((x, side * sw / 2, board_t + 0.42), ex, (0, 0, 1)), weight=0.14))
    # plunger, and the hinge lever resting on it
    plunger_x = 1.6
    rise = z_paddle - 0.42 - (board_t + sh + 0.12)
    lever_l = sl - 1.0
    slope = math.atan2(rise, lever_l)
    x_hinge = (notch[0] + notch[1]) / 2
    z_hinge = board_t + sh + 0.12
    z_at = z_hinge + (plunger_x - x_hinge) * math.tan(slope)
    out.append(loft([(rectangle(1.7, 1.0, 0.3, 3), board_t + sh - 0.2), (rectangle(1.7, 1.0, 0.3, 3), z_at - 0.15), (rectangle(1.4, 0.7, 0.2, 3), z_at)], "plastic_red", smooth=True).moved((plunger_x, 0, 0)))
    lever_w = 3.6
    mid_x = x_hinge + lever_l / 2 * math.cos(slope)
    mid_z = z_hinge + 0.15 + lever_l / 2 * math.sin(slope)
    out.append(box((lever_l, lever_w, 0.3), chamfer=0.08, material="steel").moved((mid_x, 0, mid_z), (0, -math.degrees(slope), 0)))
    out.append(box((0.3, lever_w - 0.8, 0.75), chamfer=0.06, material="steel").moved((x_hinge, 0, z_hinge - 0.2)))
    tip_x, tip_z = x_hinge + lever_l * math.cos(slope), z_hinge + 0.15 + lever_l * math.sin(slope)
    out.append(cylinder(0.27, lever_w, chamfer=0.05, segments=14, material="steel").moved((tip_x, 0, tip_z + 0.1), (90, 0, 0)))
    # gull-wing terminals soldered to gold pads on both sides
    for x in (-4.0, 0.0, 4.0):
        for side in (1.0, -1.0):
            out.append(box((1.5, 1.7, 0.2), material="gold").moved((x, side * (sw / 2 + 0.75), board_t)))
            out.append(box((1.0, 1.25, 0.25), chamfer=0.05, material="tin").moved((x, side * (sw / 2 + 0.65), board_t + 0.225)))
            out.append(box((1.0, 0.25, 0.9), chamfer=0.05, material="tin").moved((x, side * (sw / 2 + 0.14), board_t + 0.55)))
    # four sprung guide posts carry the paddle
    post = min(bx, by) / 2 - 1.5
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x, y = sx * post, sy * post
            out.append(extrude(_circle2(1.35, 6), 0.7, "steel", chamfer=0.1).moved((x, y, board_t)))
            out.append(cylinder(0.55, z_paddle - board_t, segments=14, material="steel").moved((x, y, (z_paddle + board_t) / 2)))
            out += _moved(_spring(0.95, 0.14, board_t + 0.7, z_paddle, 4.0), (x, y, 0))
            out.append(lathe([(0.3, board_t - 0.05), (1.75, board_t - 0.05), (1.75, board_t + 0.1), (0.3, board_t + 0.1)], 6, "gold").moved((x, y, 0)))
    # the paddle: a pressed steel plate with a ribbed rubber face bonded on
    plate_t = min(1.0, 0.35 * pt)
    out.append(_slab(px, py, z_paddle, z_paddle + plate_t + 0.05, 2.6, 0.15, "steel"))
    rib = 0.3
    out.append(_slab(px, py, z_paddle + plate_t, z_top - rib, 2.6, 0.1, "rubber", fillet=0.6, segments=6))
    count = max(3, int((py - 3.0) / 2.2))
    span = (count - 1) * 2.2
    for k in range(count):
        y = -span / 2 + k * 2.2
        out.append(_slab(px - 3.2, 1.2, z_top - rib - 0.1, z_top, 0.55, 0.05, "rubber", fillet=0.22, segments=4).moved((0, y, 0)))
    return _out({base.group: out})
