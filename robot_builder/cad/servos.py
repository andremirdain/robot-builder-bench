"""Smart servo actuators (four sizes from one parametric model) and the passive bearing hinge.

The servos follow the smart-actuator class used in research arms: a three-piece housing with split
lines, four long case screws in counterbores, a round output horn on a bearing boss, daisy-chain
connector sockets, a status LED and a rating label; the two big sizes carry cooling fins and the
extra-large one is a black-anodised aluminium body. The horn group is the horn plus a bent 4 mm
aluminium hinge frame bolted to it. Every dimension comes from the kit's collision shapes.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, lathe, rectangle

for _name, _look, _pbr in (
    ("servo_horn", ((0.74, 0.66, 0.54, 1.0), 0.85, 0.85, 0.14), (1.0, 0.32)),  # nickel-bronze plated horn
    ("servo_led", ((0.95, 0.12, 0.08, 1.0), 0.90, 0.90, 0.10), (0.0, 0.15)),
    ("servo_print", ((0.08, 0.08, 0.09, 1.0), 0.10, 0.20, 0.0), (0.0, 0.70)),
    ("servo_nylon", ((0.86, 0.84, 0.76, 1.0), 0.25, 0.35, 0.01), (0.0, 0.55)),  # connector housings
):
    MATERIALS.setdefault(_name, _look)
    PBR.setdefault(_name, _pbr)

HOLE_EDGE = 0.00015  # the edge break around every drilled hole


# -- mesh helpers ----------------------------------------------------------------------------------


def _join(meshes, material: str | None = None) -> Mesh:
    meshes = [m for m in meshes if m is not None and len(m.faces)]
    offset, vertices, faces = 0, [], []
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(faces), material or meshes[0].material)


def _place(mesh: Mesh, origin, ex, ey) -> Mesh:
    """Local x, y, z go to ex, ey and ex x ey (a proper rotation), then shifted to ``origin``."""
    ex, ey = np.asarray(ex, dtype=float), np.asarray(ey, dtype=float)
    rotation = np.stack([ex, ey, np.cross(ex, ey)], axis=1)
    return Mesh(mesh.vertices @ rotation.T + np.asarray(origin, dtype=float), mesh.faces.copy(), mesh.material)


def _ring(outline, z: float) -> np.ndarray:
    outline = np.asarray(outline, dtype=float)
    return np.column_stack([outline, np.full(len(outline), float(z))])


def _skin(rings, material: str, crisp=True, skip=(), flat: bool = False) -> Mesh:
    """Quads between consecutive closed rings (counter-clockwise seen from +z and rising gives outward
    faces; falling gives the inside of a bore). Smooth around; crisp between bands at the ring
    indices in ``crisp`` (True: all). ``skip`` holds (band, edge) quads to leave open."""
    rings = [np.asarray(r, dtype=float) for r in rings]
    n = len(rings[0])
    crisp = set(range(len(rings))) if crisp is True else set(crisp or ())
    i = np.arange(n)
    j = (i + 1) % n
    vertices, faces, count, current = [], [], 0, None
    for b in range(len(rings) - 1):
        keep = np.array([(b, int(k)) not in skip for k in i]) if skip else np.ones(n, dtype=bool)
        if flat:
            quads = np.stack([rings[b][i], rings[b][j], rings[b + 1][j], rings[b + 1][i]], axis=1)[keep]
            base = count + 4 * np.arange(len(quads))
            vertices.append(quads.reshape(-1, 3))
            faces += [np.stack([base, base + 1, base + 2], axis=1), np.stack([base, base + 2, base + 3], axis=1)]
            count += 4 * len(quads)
            continue
        if current is None or b in crisp:
            vertices.append(rings[b])
            current, count = count, count + n
        vertices.append(rings[b + 1])
        upper, count = count, count + n
        faces += [np.stack([current + i, current + j, upper + j], axis=1)[keep], np.stack([current + i, upper + j, upper + i], axis=1)[keep]]
        current = upper
    return Mesh(np.concatenate(vertices), np.concatenate(faces).astype(int), material)


def _offset(outline, distance: float) -> np.ndarray:
    """A counter-clockwise outline grown outward by ``distance`` (shrunk when negative)."""
    p = np.asarray(outline, dtype=float)
    before, after = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
    n1 = np.stack([before[:, 1], -before[:, 0]], axis=1)
    n2 = np.stack([after[:, 1], -after[:, 0]], axis=1)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    normal = n1 + n2
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return p + distance * normal / np.maximum(np.sum(normal * n1, axis=1, keepdims=True), 0.5)


def _earclip(points: np.ndarray, order) -> list:
    """Ear clipping of the polygon ``points[order]`` (counter-clockwise, in millimetres; it may
    touch itself along the bridges that join holes to the outline)."""
    order, triangles, i, fails = list(order), [], 0, 0
    while len(order) > 3:
        n = len(order)
        i %= n
        a, b, c = order[i - 1], order[i], order[(i + 1) % n]
        pa, pb, pc = points[a], points[b], points[c]
        ear = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 1e-9
        if ear:
            index = np.asarray(order)
            q = points[index]
            d1 = (pb[0] - pa[0]) * (q[:, 1] - pa[1]) - (pb[1] - pa[1]) * (q[:, 0] - pa[0])
            d2 = (pc[0] - pb[0]) * (q[:, 1] - pb[1]) - (pc[1] - pb[1]) * (q[:, 0] - pb[0])
            d3 = (pa[0] - pc[0]) * (q[:, 1] - pc[1]) - (pa[1] - pc[1]) * (q[:, 0] - pc[0])
            ear = not bool(np.any((d1 > -1e-9) & (d2 > -1e-9) & (d3 > -1e-9) & (index != a) & (index != b) & (index != c)))
        if ear:
            triangles.append((a, b, c))
            del order[i]
            i, fails = max(i - 1, 0), 0
        elif fails > n:  # numerically stuck: drop the flattest corner
            index = np.asarray(order)
            q = points[index]
            before, after = np.roll(q, 1, axis=0), np.roll(q, -1, axis=0)
            flat = np.abs((q[:, 0] - before[:, 0]) * (after[:, 1] - before[:, 1]) - (q[:, 1] - before[:, 1]) * (after[:, 0] - before[:, 0]))
            del order[int(np.argmin(flat))]
            fails = 0
        else:
            i, fails = i + 1, fails + 1
    if len(order) == 3:
        triangles.append(tuple(order))
    return triangles


def _face(outer, holes=(), z: float = 0.0, up: bool = True, material: str = "aluminium") -> Mesh:
    """A flat face at height z: a counter-clockwise outline with counter-clockwise holes cut out."""
    outer = np.asarray(outer, dtype=float)
    holes = [np.asarray(h, dtype=float) for h in holes]
    flat = np.concatenate([outer, *holes]) if holes else outer
    points = flat * 1000.0
    polygon, start, pending = list(range(len(outer))), len(outer), []
    for hole in holes:
        pending.append(list(range(start, start + len(hole))))
        start += len(hole)
    used: set = set()
    while pending:
        hole = pending.pop(0)
        at = np.asarray(polygon)
        starts, ends = [at], [np.roll(at, -1)]
        for other in [hole, *pending]:
            starts.append(np.asarray(other))
            ends.append(np.roll(np.asarray(other), -1))
        a, b = points[np.concatenate(starts)], points[np.concatenate(ends)]
        candidates = np.asarray([k for k in range(len(polygon)) if polygon[k] not in used])
        distance = np.linalg.norm(points[np.asarray(hole)][:, None, :] - points[at[candidates]][None, :, :], axis=2)
        chosen = None
        for pair in np.argsort(distance, axis=None)[:400]:
            hi, ci = divmod(int(pair), len(candidates))
            m, q = points[hole[hi]], points[polygon[int(candidates[ci])]]
            d1 = (q[0] - m[0]) * (a[:, 1] - m[1]) - (q[1] - m[1]) * (a[:, 0] - m[0])
            d2 = (q[0] - m[0]) * (b[:, 1] - m[1]) - (q[1] - m[1]) * (b[:, 0] - m[0])
            d3 = (b[:, 0] - a[:, 0]) * (m[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (m[0] - a[:, 0])
            d4 = (b[:, 0] - a[:, 0]) * (q[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[0] - a[:, 0])
            if chosen is None:
                chosen = (hi, int(candidates[ci]))
            if not np.any((d1 * d2 < -1e-12) & (d3 * d4 < -1e-12)):
                chosen = (hi, int(candidates[ci]))
                break
        hi, position = chosen
        turned = hole[::-1]
        s = turned.index(hole[hi])
        turned = turned[s:] + turned[:s]
        used.update((hole[hi], polygon[position]))
        polygon = polygon[: position + 1] + turned + [hole[hi]] + polygon[position:]
    faces = np.asarray(_earclip(points, polygon), dtype=int).reshape(-1, 3)
    if not up:
        faces = faces[:, ::-1]
    return Mesh(np.column_stack([flat, np.full(len(flat), float(z))]), faces.copy(), material)


def _recess(outline, depth: float, material: str, floor: str | None = None) -> Mesh | list:
    """The walls and floor of a pocket sunk from z = 0 to -depth."""
    walls = _skin([_ring(outline, 0.0), _ring(outline, -depth)], material)
    bottom = _face(outline, (), -depth, True, floor or material)
    return [walls, bottom]


def _slot(cx: float, cy: float, length: float, width: float, along_y: bool = False, segments: int = 8) -> np.ndarray:
    """A stadium outline (a milled slot), counter-clockwise."""
    r, half = width / 2, (length - width) / 2
    points = [(half + r * math.cos(a), r * math.sin(a)) for a in np.radians(np.linspace(-90, 90, segments + 1))]
    points += [(-half + r * math.cos(a), r * math.sin(a)) for a in np.radians(np.linspace(90, 270, segments + 1))]
    points = np.asarray(points)
    if along_y:
        points = np.column_stack([-points[:, 1], points[:, 0]])
    return points + (cx, cy)


def _clip(polygon, low: float, high: float) -> np.ndarray:
    """The part of a convex counter-clockwise polygon with low <= x <= high."""
    polygon = [tuple(p) for p in np.asarray(polygon, dtype=float)]
    for bound, sign in ((low, 1.0), (high, -1.0)):
        out = []
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            p_in, q_in = sign * (p[0] - bound) >= -1e-12, sign * (q[0] - bound) >= -1e-12
            if p_in:
                out.append(p)
            if p_in != q_in and abs(q[0] - p[0]) > 1e-12:
                out.append((bound, p[1] + (bound - p[0]) / (q[0] - p[0]) * (q[1] - p[1])))
        polygon = [p for i, p in enumerate(out) if math.dist(p, out[i - 1]) > 1e-9]
    return np.asarray(polygon)


def _plate(outline, holes, thickness: float, material: str, edge: float = 0.0004, splits=()) -> Mesh:
    """A plate from z = 0 to ``thickness`` with a broken rim and drilled holes. A hole is a dict:
    ``x, y, r`` (and ``cb, depth`` for a counterbore from the top), or ``outline`` for a milled one.
    ``splits`` are x positions where the faces are divided (so a fold can be cut in cleanly)."""
    outline = np.asarray(outline, dtype=float)
    inner = _offset(outline, -edge)
    tops, bottoms, parts, t, he = [], [], [], thickness, HOLE_EDGE
    for hole in holes:
        if "outline" in hole:
            cut = np.asarray(hole["outline"], dtype=float)
            wide = _offset(cut, he)
            tops.append(wide)
            bottoms.append(wide)
            parts.append(_skin([_ring(wide, t), _ring(cut, t - he), _ring(cut, he), _ring(wide, 0.0)], material))
            continue
        x, y, r, segments = hole["x"], hole["y"], hole["r"], hole.get("seg", 20)
        cb, depth = hole.get("cb", 0.0), hole.get("depth", 0.0)
        top = cb or r
        tops.append(circle(top + he, segments) + (x, y))
        bottoms.append(circle(r + he, segments) + (x, y))
        profile = [(top + he, t), (top, t - he)] + ([(cb, t - depth), (r, t - depth)] if cb else []) + [(r, he), (r + he, 0.0)]
        parts.append(lathe(profile, segments, material).moved((x, y, 0.0)))
    bounds = [-1e9, *splits, 1e9]
    for low, high in zip(bounds[:-1], bounds[1:]):
        region = _clip(inner, low, high) if splits else inner
        parts.append(_face(region, [c for c in tops if low < c[:, 0].mean() < high], t, True, material))
        parts.append(_face(region, [c for c in bottoms if low < c[:, 0].mean() < high], 0.0, False, material))
    parts.append(_skin([_ring(inner, 0.0), _ring(outline, edge), _ring(outline, t - edge), _ring(inner, t)], material))
    return _join(parts, material)


def _cut(mesh: Mesh, axis: int, values) -> Mesh:
    """Split every triangle at the planes coordinate[axis] = value; neighbours share the new points."""
    vertices = [tuple(v) for v in mesh.vertices.tolist()]
    faces = [tuple(f) for f in mesh.faces.tolist()]
    for value in values:
        side = [0 if abs(v[axis] - value) < 1e-9 else (1 if v[axis] > value else -1) for v in vertices]
        made: dict = {}
        out = []

        def between(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in made:
                p, q = vertices[key[0]], vertices[key[1]]
                s = (value - p[axis]) / (q[axis] - p[axis])
                point = [p[k] + s * (q[k] - p[k]) for k in range(3)]
                point[axis] = value
                made[key] = len(vertices)
                vertices.append(tuple(point))
                side.append(0)
            return made[key]

        for a, b, c in faces:
            sa, sb, sc = side[a], side[b], side[c]
            if min(sa, sb, sc) >= 0 or max(sa, sb, sc) <= 0:
                out.append((a, b, c))
                continue
            for _ in range(3):
                if sa == 0:  # the plane passes through a and between b and c
                    m = between(b, c)
                    out += [(a, b, m), (a, m, c)]
                    break
                if sb == -sa and sc == -sa:  # a alone on its side
                    m1, m2 = between(a, b), between(a, c)
                    out += [(a, m1, m2), (m1, b, c), (m1, c, m2)]
                    break
                a, b, c, sa, sb, sc = b, c, a, sb, sc, sa
        faces = out
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), mesh.material)


def _bend(mesh: Mesh, start: float, inner: float, thickness: float) -> Mesh:
    """Fold a flat pattern (length along x, sheet thickness along z from 0) down by 90 degrees about
    y, beginning at x = ``start``, with inside radius ``inner``."""
    v = mesh.vertices.copy()
    u, t = v[:, 0].copy(), v[:, 2].copy()
    neutral = inner + thickness / 2
    length = neutral * math.pi / 2
    angle = np.clip((u - start) / neutral, 0.0, math.pi / 2)
    v[:, 0] = np.where(u > start, start + (inner + t) * np.sin(angle), u)
    z = np.where(u > start, -inner + (inner + t) * np.cos(angle), t)
    v[:, 2] = np.where(u > start + length, -inner - (u - start - length), z)
    return Mesh(v, mesh.faces.copy(), mesh.material)


@lru_cache(maxsize=None)
def _screw_head(diameter: float, height: float, material: str, segments: int = 16) -> Mesh:
    r, c, hexagon = 0.82 * diameter, 0.12 * diameter, circle(0.47 * diameter, 6)
    depth = 0.55 * height
    return _join(
        [
            lathe([(r, 0.0), (r, height - c), (r - c, height)], segments, material),
            _face(circle(r - c, segments), [hexagon], height, True, material),
            _skin([_ring(hexagon, height), _ring(hexagon, height - depth)], material, flat=True),
            _face(hexagon, (), height - depth, True, material),
        ],
        material,
    )


def _screw(diameter: float, pos, height: float | None = None, material: str = "steel") -> Mesh:
    """A socket-head cap screw's head standing on ``pos``, with a real hexagonal socket."""
    return _screw_head(round(diameter, 6), round(height or diameter, 6), material).moved(pos)


# -- shared: the output frame and what the kit says ------------------------------------------------


def _dims(build) -> tuple:
    case = next(g for g in build.geoms if g.group == "case")
    disc = next(g for g in build.geoms if g.group == "horn" and g.shape == "cylinder")
    plates = [g for g in build.geoms if g.group == "horn" and g.shape == "box"]
    top, leg = max(plates, key=lambda g: g.size[0]), min(plates, key=lambda g: g.size[0])
    w, d, hc = (float(v) for v in case.size)
    h = float(disc.pos[2] + disc.size[1] / 2)
    radial = float(leg.pos[0] - leg.size[0] / 2)
    leg_bottom = float(leg.pos[2] - leg.size[2] / 2)
    return tuple(round(v, 6) for v in (w, d, hc, float(disc.size[0]), h, radial, float(top.size[1]), float(top.size[2]), leg_bottom))


def _bolt_circle(bw: float, k: float, count: int, centre: float | None = None) -> dict:
    rb = bw / 2
    return {"rb": rb, "centre": centre or 0.36 * rb, "radius": 0.69 * rb, "r": 0.001 * k, "cb": 0.0019 * k, "count": count, "angles": [math.radians(22.5 + 360.0 * i / count) for i in range(count)]}


def _frame(h: float, radial: float, bw: float, bt: float, leg_bottom: float, k: float, pattern: dict, material: str = "aluminium") -> list:
    """The output frame: 4 mm aluminium, laser cut, drilled and folded once. It bolts flat onto the
    horn (z = h) and folds down outside the swing of the case corners to carry the ``arm`` port."""
    rb, inner = pattern["rb"], 0.0015
    fold = radial - inner  # where the fold starts
    arc = (inner + bt / 2) * math.pi / 2
    drop = (h - inner) - (leg_bottom - 0.0015)  # the straight of the leg, running 1.5 mm past the port so it sits on metal
    end = fold + arc + drop
    rc = min(0.002 * k, 0.2 * bw)
    outline = [(rb * math.cos(a), rb * math.sin(a)) for a in np.radians(np.linspace(90, 270, 49))]
    outline += [(end - rc + rc * math.cos(a), -rb + rc + rc * math.sin(a)) for a in np.radians(np.linspace(-90, 0, 5))]
    outline += [(end - rc + rc * math.cos(a), rb - rc + rc * math.sin(a)) for a in np.radians(np.linspace(0, 90, 5))]
    holes = [{"x": 0.0, "y": 0.0, "r": pattern["centre"], "seg": 40}]
    screws = []
    for i, a in enumerate(pattern["angles"]):
        x, y = pattern["radius"] * math.cos(a), pattern["radius"] * math.sin(a)
        if i % 2 == 0:
            holes.append({"x": x, "y": y, "r": pattern["r"], "cb": pattern["cb"], "depth": bt - 0.0016})
            screws.append(_screw(0.002 * k, (x, y, h + 0.0016), min(0.0012 * k, 0.002), "steel"))
        else:
            holes.append({"x": x, "y": y, "r": pattern["r"], "seg": 16})
    web = fold - rb - 0.004
    if web > 0.004:  # the lightening slot between the horn and the fold
        holes.append({"outline": _slot((rb + fold) / 2, 0.0, 0.56 * bw, min(0.5 * web, 0.007 * k), along_y=True)})
    mid = fold + arc + 0.46 * drop
    q = 0.30 * bw
    holes.append({"x": mid, "y": 0.0, "r": min(0.2 * bw, 0.3 * drop), "seg": 32})
    holes += [{"x": mid + sx * min(q, 0.36 * drop), "y": sy * q, "r": 0.00125 * k, "seg": 16} for sx in (-1, 1) for sy in (-1, 1)]
    plate = _plate(np.asarray(outline), holes, bt, material, splits=(fold - 0.0003, fold + arc + 0.0003))
    plate = _cut(plate, 0, [fold - 0.0003] + [fold + arc * i / 12 for i in range(13)] + [fold + arc + 0.0003])
    return [_bend(plate, fold, inner, bt).moved((0.0, 0.0, h)), *screws]


# -- the servos -------------------------------------------------------------------------------------

STYLES = {
    "servo_s": {"body": "plastic_black", "mid": "plastic_black", "fins": 0, "pins": 3, "bolts": 8, "machined": False, "horn": "servo_horn"},
    "servo_m": {"body": "plastic_black", "mid": "plastic_black", "fins": 0, "pins": 3, "bolts": 8, "machined": False, "horn": "servo_horn"},
    "servo_l": {"body": "plastic_black", "mid": "aluminium_dark", "fins": 6, "pins": 4, "bolts": 8, "machined": False, "horn": "servo_horn"},
    "servo_xl": {"body": "aluminium_dark", "mid": "aluminium_dark", "fins": 9, "pins": 4, "bolts": 12, "machined": True, "horn": "steel"},
}


def _socket(sw: float, sh: float, depth: float, pins: int, pitch: float) -> list:
    """A shrouded wire-to-board header standing on z = 0 and opening towards +z, with its pins."""
    wall = 0.13 * sh
    outer, inner = rectangle(sw, sh, 0.0003, 2), rectangle(sw - 2 * wall, sh - 2 * wall, 0.0002, 2)
    floor = 0.25 * depth
    parts = [
        _skin([_ring(outer, 0.0), _ring(outer, depth)], "servo_nylon"),
        _face(outer, [inner], depth, True, "servo_nylon"),
        _skin([_ring(inner, depth), _ring(inner, floor)], "servo_nylon"),
        _face(inner, (), floor, True, "servo_nylon"),
        box((0.3 * sw, 0.5 * wall, 0.5 * depth), chamfer=0.00008, material="servo_nylon").moved((0.0, sh / 2 - 1.2 * wall, floor + 0.25 * depth)),  # the polarising rib
    ]
    for i in range(pins):
        parts.append(box((0.0005, 0.0005, 0.62 * depth), chamfer=0.0001, material="gold").moved(((i - (pins - 1) / 2) * pitch, -0.05 * sh, floor + 0.3 * depth)))
    return parts


def _servo_case(w: float, d: float, hc: float, r_disc: float, k: float, style: dict) -> list:
    body, mid, machined = style["body"], style["mid"], style["machined"]
    segs = 8
    n = 4 * (segs + 1)
    edge = {"+x": segs, "+y": 2 * (segs + 1) - 1, "-x": 3 * (segs + 1) - 1, "-y": n - 1}  # the outline edge that is each flat side
    rc = 0.003 if machined else 0.0024 * k

    def around(g: float = 0.0) -> np.ndarray:
        return rectangle(w - 2 * g, d - 2 * g, rc - g, segs)

    base = around()

    def finned(depth: float) -> np.ndarray:  # the +-y faces set back, the +-x flats untouched
        outline, limit = base.copy(), d / 2 - rc
        over = np.abs(outline[:, 1]) - limit
        deep = over > 1e-9
        outline[deep, 1] = np.sign(outline[deep, 1]) * (limit + over[deep] * (rc - depth) / rc)
        return outline

    e, g, gw, f, lip, he = 0.0005 * k, 0.00028, 0.0009, 0.0008 * k, 0.0003, HOLE_EDGE
    za, zb = 0.25 * hc, 0.70 * hc  # the two split lines of the three-piece housing
    a0, a1, b0, b1, c0, c1 = e, za - gw / 2, za + gw / 2, zb - gw / 2, zb + gw / 2, hc - f - lip
    frames = {"+x": ((w / 2, 0, 0), (0, 1, 0)), "+y": ((0, d / 2, 0), (-1, 0, 0)), "-x": ((-w / 2, 0, 0), (0, -1, 0)), "-y": ((0, -d / 2, 0), (1, 0, 0))}
    half = {"+x": d / 2 - rc, "-x": d / 2 - rc, "+y": w / 2 - rc, "-y": w / 2 - rc}
    parts: list = []

    def put(side: str, made) -> None:  # local x along the face, local y up, local z out of the face
        origin, ex = frames[side]
        for m in made if isinstance(made, list) else [made]:
            parts.append(_place(m, origin, ex, (0, 0, 1)))

    def panel(side: str, z0: float, z1: float, holes, material: str) -> None:
        a = half[side]
        put(side, _face([(-a, z0), (a, z0), (a, z1), (-a, z1)], holes, 0.0, True, material))

    # the bottom cap, the middle and the gear case, each its own moulding between the split lines
    parts.append(_skin([_ring(around(e), 0.0), _ring(base, a0), _ring(base, a1), _ring(around(g), a1 + g), _ring(around(g), za)], body, skip={(1, edge["+y"])}))
    rings = [_ring(around(g), za), _ring(around(g), b0 - g), _ring(base, b0)]
    first = len(rings) - 1
    if style["fins"]:
        depth, margin = min(0.0013 * k, 0.6 * rc), 0.0012 * k
        pitch, ramp, groove = (b1 - b0 - 2 * margin) / style["fins"], 0.0003, finned(min(0.0013 * k, 0.6 * rc))
        for i in range(style["fins"]):
            z = b0 + margin + i * pitch
            rings += [_ring(base, z), _ring(groove, z + ramp), _ring(groove, z + 0.6 * pitch), _ring(base, z + 0.6 * pitch + ramp)]
    rings.append(_ring(base, b1))
    last = len(rings) - 1
    rings += [_ring(around(g), b1 + g), _ring(around(g), zb)]
    open_sides = ("+x", "-x") if style["fins"] else ("+x", "-x", "+y", "-y")
    parts.append(_skin(rings, mid, skip={(b, edge[s]) for b in range(first, last) for s in open_sides}))
    rings = [_ring(around(g), zb), _ring(around(g), c0 - g), _ring(base, c0), _ring(base, c1), _ring(base, hc - f)]
    if machined:
        rings.append(_ring(around(f), hc))
        sharp = {0, 1, 2, 3, 4}
    else:
        rings += [_ring(around(f * (1 - math.cos(math.radians(a)))), hc - f + f * math.sin(math.radians(a))) for a in (22.5, 45.0, 67.5, 90.0)]
        sharp = {0, 1, 2, 3}
    parts.append(_skin(rings, body, crisp=sharp, skip={(2, edge["-y"])}))

    # the top: four long case screws in counterbores, the bearing boss around the horn, the index tick
    margin, ds = 0.145 * min(w, d), 0.0025 * k
    cb, sink = 0.82 * ds + 0.0003 * k, ds + 0.0004
    corners = [(sx * (w / 2 - margin), sy * (d / 2 - margin)) for sx in (1, -1) for sy in (1, -1)]
    extra = [(0.0, sy * (d / 2 - 0.6 * margin)) for sy in (1, -1)] if machined else []
    small = 0.6 * ds
    top_holes = [circle(cb + he, 20) + p for p in corners] + [circle(0.82 * small + 0.0003 + he, 16) + p for p in extra]
    parts.append(_face(around(f), top_holes, hc, True, body))
    for x, y in corners:
        parts.append(lathe([(cb + he, hc), (cb, hc - he), (cb, hc - sink), (0.0, hc - sink)], 20, body).moved((x, y, 0.0)))
        parts.append(_screw(ds, (x, y, hc - sink), material="steel"))
    for x, y in extra:
        r = 0.82 * small + 0.0003
        parts.append(lathe([(r + he, hc), (r, hc - he), (r, hc - small - 0.0003), (0.0, hc - small - 0.0003)], 16, body).moved((x, y, 0.0)))
        parts.append(_screw(small, (x, y, hc - small - 0.0003), material="steel"))
    ro, ri, bh, c = r_disc + 0.0014 * k, r_disc + 0.0004 * k, 0.0012, 0.0002
    parts.append(lathe([(ro, hc), (ro, hc + bh - c), (ro - c, hc + bh), (ri + c, hc + bh), (ri, hc + bh - c), (ri, hc)], 96, mid))
    parts.append(lathe([(ri, hc + 0.0003), (0.7 * r_disc, hc + 0.0003)], 64, "steel_dark"))  # the bearing shield under the horn
    parts.append(box((0.0012 * k, 0.0005 * k, 0.0002), material="label").moved((-(ro + 0.0011 * k), 0.0, hc + 0.00005)))

    # the bottom: the idler cap in its recess, clear of the mounting face
    rid, deep = 0.30 * min(w, d), 0.0016 * k
    parts.append(_face(around(e), [circle(rid, 48)], 0.0, False, body))
    parts.append(lathe([(0.0, deep), (rid, deep), (rid, 0.0)], 48, body))
    cap, zc = rid - 0.0005 * k, 0.5 * deep
    parts.append(lathe([(0.0, zc), (cap - 0.0003, zc), (cap, zc + 0.0003), (cap, deep)], 48, "aluminium" if machined else "plastic_grey"))
    parts.append(_place(_screw(0.002 * k, (0, 0, 0), 0.0006 * k, "steel"), (0, 0, zc), (1, 0, 0), (0, -1, 0)))

    # +y, bottom cap: two daisy-chain sockets in a pocket, and the status LED
    kk = min(k, 1.2)
    pins, pitch = style["pins"], 0.002 * kk
    sw, sh, gap, pd = pins * pitch + 0.0016 * kk, min(0.0042 * kk, 0.55 * (a1 - a0)), 0.0006, 0.0032 * kk
    pw, ph, cx, cz = 2 * sw + 3 * gap, sh + 2 * gap, -0.11 * w, (a0 + a1) / 2
    pocket = rectangle(pw, ph, 0.0005, 3) + (cx, cz)
    lx, rl = cx + pw / 2 + 0.5 * (half["+y"] - cx - pw / 2), 0.0009 * kk
    panel("+y", a0, a1, [pocket, circle(rl, 16) + (lx, cz)], body)
    put("+y", _recess(pocket, pd, body))
    for sign in (-1, 1):
        put("+y", [m.moved((cx + sign * (sw + gap) / 2, cz, -pd)) for m in _socket(sw, sh, pd - 0.0003, pins, pitch)])
    put("+y", lathe([(rl, 0.0), (rl, -0.0005)], 16, body).moved((lx, cz, 0.0)))
    put("+y", lathe([(rl, -0.0005), (0.6 * rl, -0.0002), (0.0, -0.00012)], 16, "servo_led").moved((lx, cz, 0.0)))

    # -y, gear case: the rating label in its recess, printed
    lw, lh, lz, ld = 1.2 * half["-y"], 0.52 * (c1 - c0), (c0 + c1) / 2, 0.00025
    label = rectangle(lw, lh, 0.0006, 3) + (0.0, lz)
    panel("-y", c0, c1, [label], body)
    put("-y", _recess(label, ld, body, "label"))
    prints = [("accent", 0.0, 0.34, 0.92, 0.10), ("servo_print", -0.27, 0.04, 0.36, 0.24), ("servo_print", -0.19, -0.22, 0.52, 0.06), ("servo_print", -0.26, -0.35, 0.38, 0.06)]
    for material, x, y, sx, sy in prints:
        put("-y", box((sx * lw, sy * lh, 0.0002), material=material).moved((x * lw, lz + y * lh, -ld)))
    cell = 0.075 * lh
    for i, row in enumerate(("1011", "0110", "1101", "1011")):  # a small data-matrix mark
        for j, on in enumerate(row):
            if on == "1":
                put("-y", box((cell, cell, 0.0002), material="servo_print").moved((0.3 * lw + j * cell, lz - 0.02 * lh - i * cell, -ld)))

    # +-x, middle: threaded mounting holes around the side port
    hr, zm, bore = 0.00125 * k, (b0 + b1) / 2, 0.004 * k
    spots = [(sx * 0.3 * d, zm + sz * 0.3 * (b1 - b0)) for sx in (-1, 1) for sz in (-1, 1)]
    for side in ("+x", "-x"):
        panel(side, b0, b1, [circle(hr + he, 16) + p for p in spots], mid)
        for x, z in spots:
            put(side, lathe([(hr + he, 0.0), (hr, -he), (hr, -bore), (0.0, -bore)], 16, "steel_dark").moved((x, z, 0.0)))
    if not style["fins"]:  # the plain housings: a moulded panel sunk into the middle of the +-y faces
        for side in ("+y", "-y"):
            sunk = rectangle(1.56 * half[side], 0.66 * (b1 - b0), 0.0016 * k, 4) + (0.0, zm)
            panel(side, b0, b1, [sunk], mid)
            put(side, _skin([_ring(sunk, 0.0), _ring(_offset(sunk, -0.0004), -0.0004)], mid))
            put(side, _face(_offset(sunk, -0.0004), (), -0.0004, True, mid))
    return parts


def _servo_horn(hc: float, h: float, r: float, k: float, pattern: dict, material: str) -> list:
    """The output horn: a neck on the bearing, a flange with its bolt circle and index mark, the
    centre screw. It stops 0.12 mm under the frame that is bolted onto it."""
    top, z0, c, neck = h - 0.00012, hc + 0.0005, 0.0004, 0.80 * r
    parts = [lathe([(0.5 * neck, z0), (neck - c, z0), (neck, z0 + c), (neck, hc + 0.0022), (r - c, hc + 0.0026), (r, hc + 0.0026 + c), (r, top - c), (r - c, top)], 96, material)]
    thread = 0.8 * pattern["r"]
    spots = [(pattern["radius"] * math.cos(a), pattern["radius"] * math.sin(a)) for a in pattern["angles"]]
    dot, at = 0.0005 * k, (-0.5 * (pattern["rb"] + r), 0.0)
    parts.append(_face(circle(r - c, 96), [circle(thread, 12) + p for p in spots] + [circle(dot, 12) + at], top, True, material))
    for x, y in spots:
        parts.append(lathe([(thread, top), (thread, top - 0.003), (0.0, top - 0.003)], 12, "steel_dark").moved((x, y, 0.0)))
    parts.append(lathe([(dot, top), (dot, top - 0.0003)], 12, material).moved((at[0], at[1], 0.0)))
    parts.append(lathe([(dot, top - 0.0003), (0.0, top - 0.0003)], 12, "label").moved((at[0], at[1], 0.0)))
    ds = 0.003 * k
    washer = 1.05 * ds
    parts.append(lathe([(washer, top), (washer, top + 0.0004), (0.5 * ds, top + 0.0004)], 24, "steel"))
    parts.append(_screw(ds, (0.0, 0.0, top + 0.0004), min(0.8 * ds, 0.003), "steel"))
    return parts


@lru_cache(maxsize=None)
def _servo(part_type: str, dims: tuple) -> dict:
    w, d, hc, r_disc, h, radial, bw, bt, leg_bottom = dims
    style, k = STYLES[part_type], min(w, d) / 0.030
    pattern = _bolt_circle(bw, k, style["bolts"])
    return {
        "case": _servo_case(w, d, hc, r_disc, k, style),
        "horn": _servo_horn(hc, h, r_disc, k, pattern, style["horn"]) + _frame(h, radial, bw, bt, leg_bottom, k, pattern),
    }


@model("servo_s", "servo_m", "servo_l", "servo_xl")
def servo(part_type: str, params: dict, build) -> dict:
    made = _servo(part_type, _dims(build))
    return {group: list(meshes) for group, meshes in made.items()}


# -- the hinge --------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _hinge(dims: tuple) -> dict:
    """A pivot block: a sealed ball bearing pressed into a machined aluminium block, a flanged hub
    on a shoulder bolt through it, held underneath by a nylon-insert lock nut in a counterbore."""
    w, d, hc, r_disc, h, radial, bw, bt, leg_bottom = dims
    k, he, segs, rc, c = min(w, d) / 0.030, HOLE_EDGE, 8, 0.003, 0.0006
    n = 4 * (segs + 1)

    def around(g: float = 0.0) -> np.ndarray:
        return rectangle(w - 2 * g, d - 2 * g, rc - g, segs)

    alu = "aluminium"
    case = [_skin([_ring(around(c), 0.0), _ring(around(), c), _ring(around(), hc - c), _ring(around(c), hc)], alu, skip={(1, 2 * (segs + 1) - 1), (1, n - 1)})]
    bore, margin, ds = 0.30 * min(w, d), 0.14 * min(w, d), 0.003 * k
    cb, sink = 0.82 * ds + 0.0004, ds + 0.0004
    corners = [(sx * (w / 2 - margin), sy * (d / 2 - margin)) for sx in (1, -1) for sy in (1, -1)]
    case.append(_face(around(c), [circle(bore + he, 48)] + [circle(cb + he, 20) + p for p in corners], hc, True, alu))
    for x, y in corners:
        case.append(lathe([(cb + he, hc), (cb, hc - he), (cb, hc - sink), (0.0, hc - sink)], 20, alu).moved((x, y, 0.0)))
        case.append(_screw(ds, (x, y, hc - sink), material="screw"))
    seat, r1, r2 = hc - 0.0005, 0.84 * bore, 0.67 * bore
    case.append(lathe([(bore + he, hc), (bore, hc - he), (bore, seat)], 48, alu))
    case.append(lathe([(bore, seat), (r1 + 0.0002, seat), (r1, seat - 0.0002)], 48, "steel"))  # outer race
    case.append(lathe([(r1, seat - 0.0002), (r1, seat - 0.0005), (r2, seat - 0.0005), (r2, seat - 0.0002)], 48, "rubber"))  # seal
    case.append(lathe([(r2, seat - 0.0002), (r2 - 0.0002, seat), (0.3 * r2, seat)], 48, "steel"))  # inner race
    # underneath: the lock nut on the bolt's end, in a counterbore clear of the mounting face
    nut_bore, nut_deep, thread = 0.0065 * k, 0.0056 * k, 0.0025 * k
    case.append(_face(around(c), [circle(nut_bore + he, 32)] + [circle(0.55 * ds + he, 12) + p for p in corners], 0.0, False, alu))
    case.append(lathe([(0.0, nut_deep), (nut_bore, nut_deep), (nut_bore, he), (nut_bore + he, 0.0)], 32, alu))
    for x, y in corners:
        case.append(lathe([(0.0, 0.004), (0.55 * ds, 0.004), (0.55 * ds, he), (0.55 * ds + he, 0.0)], 12, alu).moved((x, y, 0.0)))
    hexagon, z0 = circle(0.0046 * k, 6), 0.0006 * k
    case.append(_face(hexagon, [circle(1.16 * thread, 16)], z0, False, "steel"))
    case.append(_skin([_ring(hexagon, z0), _ring(hexagon, nut_deep)], "steel", flat=True))
    case.append(lathe([(thread, z0 + 0.0005), (1.16 * thread, z0 + 0.0005), (1.16 * thread, z0)], 16, "plastic_blue"))  # the nylon insert
    case.append(lathe([(0.0, z0 - 0.0002), (thread - 0.0004, z0 - 0.0002), (thread, z0 + 0.0002), (thread, z0 + 0.0006)], 16, "steel"))
    # +-y: the bearing's retaining set screw, sunk in its hole
    sr = 0.0019 * k
    for origin, ex in (((0, d / 2, 0), (-1, 0, 0)), ((0, -d / 2, 0), (1, 0, 0))):
        a = w / 2 - rc
        made = [_face([(-a, c), (a, c), (a, hc - c), (-a, hc - c)], [circle(sr + he, 16) + (0.0, hc / 2)], 0.0, True, alu)]
        made.append(lathe([(sr + he, 0.0), (sr, -he), (sr, -0.0022), (0.0, -0.0022)], 16, alu).moved((0.0, hc / 2, 0.0)))
        made.append(_screw(2.2 * sr / 1.64 * 0.74, (0.0, hc / 2, -0.0022), 0.0014, "screw"))
        case += [_place(m, origin, ex, (0, 0, 1)) for m in made]

    pattern = _bolt_circle(bw, k, 8, centre=0.0049 * k)
    top, flange, neck, e = h - 0.00012, hc + 0.0025, 0.56 * bore, 0.0004
    horn = [lathe([(0.5 * neck, hc - 0.0002), (neck - 0.0002, hc - 0.0002), (neck, hc), (neck, flange - 0.0007)], 48, "steel")]
    horn.append(lathe([(neck, flange - 0.0007), (0.6 * r_disc, flange - 0.0007), (0.6 * r_disc, flange)], 48, "brass"))  # thrust washer
    horn.append(lathe([(0.6 * r_disc, flange), (r_disc - e, flange), (r_disc, flange + e), (r_disc, top - e), (r_disc - e, top)], 96, "aluminium_dark"))
    thread_r = 0.8 * pattern["r"]
    spots = [(pattern["radius"] * math.cos(a), pattern["radius"] * math.sin(a)) for a in pattern["angles"]]
    horn.append(_face(circle(r_disc - e, 96), [circle(thread_r, 12) + p for p in spots], top, True, "aluminium_dark"))
    for x, y in spots:
        horn.append(lathe([(thread_r, top), (thread_r, top - 0.003), (0.0, top - 0.003)], 12, "steel_dark").moved((x, y, 0.0)))
    horn.append(_screw(0.005 * k, (0.0, 0.0, top), 0.003, "steel"))  # the shoulder bolt's head
    horn += _frame(h, radial, bw, bt, leg_bottom, k, pattern)
    return {"case": case, "horn": horn}


@model("hinge")
def hinge(part_type: str, params: dict, build) -> dict:
    made = _hinge(_dims(build))
    return {group: list(meshes) for group, meshes in made.items()}
