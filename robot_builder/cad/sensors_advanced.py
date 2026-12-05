"""What the kit's finer sensors look like: ``level`` and ``imu``.

* ``level``: a compact laser displacement sensor: a dark die-cast body with two through mounting
  holes, an orange optical cover whose recessed filter window shows the emitter lens (where the kit's
  beam leaves) and the larger receiver lens, a membrane panel with a four-digit display, three keys
  and two indicators on one end, a cable boot on the other, and the laser label on a side.
* ``imu``: a six-axis inertial breakout board: red solder mask with gold plated mounting holes and
  a row of header holes (pin 1 square), the QFN sensor in the middle with its pin-1 dot, regulator,
  level shifter and passives, a four-pin cable connector on each end, a power LED, an address
  jumper, and the axes drawn in silkscreen: X and Y arrows along the part's own axes, Z out of the
  board.

Everything is drawn in millimetres and scaled to metres on the way out.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, cylinder, extrude, lathe, loft, rectangle
from robot_builder.cad.mesh import circle as _circle2

MM = 0.001

for _name, _look, _pbr in (
    ("tin", ((0.80, 0.80, 0.78, 1.0), 0.85, 0.85, 0.14), (1.0, 0.30)),  # solder and tinned leads
    ("ceramic_tan", ((0.60, 0.45, 0.30, 1.0), 0.20, 0.30, 0.0), (0.0, 0.60)),  # chip capacitors
    ("chip_black", ((0.045, 0.045, 0.05, 1.0), 0.25, 0.35, 0.01), (0.0, 0.55)),  # moulded epoxy packages
    ("lens_black", ((0.030, 0.030, 0.034, 1.0), 0.55, 0.65, 0.04), (0.0, 0.36)),  # lens barrels and wells
    ("level_ink", ((0.07, 0.08, 0.09, 1.0), 0.10, 0.20, 0.0), (0.0, 0.60)),  # print on labels
    ("adv_print_white", ((0.93, 0.93, 0.90, 1.0), 0.10, 0.20, 0.0), (0.0, 0.65)),  # silkscreen and pad print
    ("level_yellow", ((0.96, 0.80, 0.10, 1.0), 0.15, 0.25, 0.0), (0.0, 0.55)),  # warning labels
    ("level_led_out", ((1.00, 0.55, 0.10, 1.0), 0.70, 0.85, 0.05), (0.0, 0.18)),
    ("adv_led_green", ((0.25, 0.95, 0.40, 1.0), 0.70, 0.85, 0.05), (0.0, 0.18)),
    ("imu_mask", ((0.60, 0.04, 0.05, 1.0), 0.45, 0.55, 0.03), (0.0, 0.32)),  # red solder mask
    ("imu_chip_mark", ((0.50, 0.51, 0.53, 1.0), 0.15, 0.25, 0.0), (0.0, 0.60)),  # laser marking on packages
    ("imu_socket", ((0.10, 0.10, 0.11, 1.0), 0.45, 0.55, 0.03), (0.0, 0.40)),  # moulded connector housings
    ("level_body", ((0.19, 0.20, 0.22, 1.0), 0.45, 0.55, 0.03), (0.0, 0.42)),  # dark grey coated die-cast zinc
    ("level_cover", ((0.93, 0.42, 0.07, 1.0), 0.35, 0.45, 0.02), (0.0, 0.42)),  # orange moulded optical cover
    ("level_window", ((0.085, 0.012, 0.016, 1.0), 1.00, 1.00, 0.30), (0.0, 0.05)),  # red-pass filter window, near black
    ("level_overlay", ((0.055, 0.058, 0.065, 1.0), 0.30, 0.40, 0.02), (0.0, 0.50)),  # membrane panel
    ("level_lens", ((0.16, 0.035, 0.040, 1.0), 1.00, 1.00, 0.30), (0.0, 0.04)),  # the display's red lens
    ("level_digit", ((1.00, 0.16, 0.10, 1.0), 0.50, 0.60, 0.0), (0.0, 0.30)),  # lit LED segments
):
    MATERIALS.setdefault(_name, _look)
    PBR.setdefault(_name, _pbr)


# -- helpers (the same small toolkit as vision.py, kept here so this module stands alone) ------------


def _l3(outline, z: float) -> np.ndarray:
    outline = np.asarray(outline, dtype=float)
    return np.column_stack([outline, np.full(len(outline), float(z))])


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


_GLYPHS.update({
    "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.3), (0, 3.3)], [(3, 3.3), (4, 2.4), (4, 1), (3, 0), (0, 0)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3.2), (4, 3.2)]],
    "J": [[(4, 6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "K": [[(0, 0), (0, 6)], [(4, 6), (0, 2.6)], [(1.4, 3.6), (4, 0)]],
    "Q": [_O, [(2.6, 1.4), (4.2, -0.4)]],
    "Y": [[(0, 6), (2, 3.2), (4, 6)], [(2, 3.2), (2, 0)]],
    "Z": [[(0, 6), (4, 6), (0, 0), (4, 0)]],
    "+": [[(0.6, 3), (3.4, 3)], [(2, 1.6), (2, 4.4)]],
})


def _frame(meshes, origin, ex, ey) -> list[Mesh]:
    """Meshes drawn in a local frame (x, y, height) put where local x is ``ex``, local y is ``ey``
    and the height runs along their cross product."""
    ex, ey = np.asarray(ex, dtype=float), np.asarray(ey, dtype=float)
    basis = np.stack([ex, ey, np.cross(ex, ey)])
    origin = np.asarray(origin, dtype=float)
    return [Mesh(m.vertices @ basis + origin, m.faces.copy(), m.material) for m in _flat([meshes])]


def _rr(x: float, y: float, corner: float, inset: float = 0.0, segments: int = 5) -> np.ndarray:
    """A rounded rectangle about the origin, shrunk all round by ``inset``."""
    return rectangle(x - 2 * inset, y - 2 * inset, max(corner - inset, 0.05), segments)


def _face(outer, holes, z: float, material: str, down: bool = False) -> Mesh:
    """A flat face at height z with openings in it, looking up (or down)."""
    points, triangles = _triangulate(outer, holes)
    return Mesh(_l3(points, z), triangles[:, ::-1].copy() if down else triangles, material)


def _well(loop, z: float, depth: float, material: str, floor: str | None = None) -> list[Mesh]:
    """A blind recess under an opening (a counter-clockwise loop) in a face at height z."""
    loop = np.asarray(loop, dtype=float)
    out = [_skin([_l3(loop, z), _l3(loop, z - depth)], material)]
    if floor:
        out.append(_fan(_l3(loop, z - depth), floor))
    return out


def _at(outline, x: float, y: float) -> np.ndarray:
    return np.asarray(outline, dtype=float) + np.array([x, y])


def _dome(radius: float, sag: float, z: float, material: str = "glass", n: int = 32, steps: int = 5) -> Mesh:
    """A lens: a spherical cap of the given rim radius standing on height z."""
    curve = (radius * radius + sag * sag) / (2 * sag)
    radii = [radius * k / steps for k in range(steps, 0, -1)]
    return _smooth_cap([(r, z + sag - (curve - math.sqrt(curve * curve - r * r))) for r in radii], z + sag, n, material)


# -- level -----------------------------------------------------------------------------------------


@model("level")
def level(part_type: str, params: dict, build) -> dict:
    geom = build.geoms[0]
    lx, ly, lz = (1000.0 * v for v in geom.size)
    hx, hy = lx / 2, ly / 2
    eye_y = 1000.0 * build.sensor.pos[1] if build.sensor is not None else 0.27 * ly  # where the beam leaves the top
    split = lz - 3.6  # the optical cover sits on the body here
    out = []

    # the body, drawn as its side profile through the width, with the two mounting holes right through
    r = 1.2
    profile = [(-hy + r, 0.0), (hy - r, 0.0)]
    profile += [(hy - r + r * math.cos(a), r + r * math.sin(a)) for a in np.linspace(-math.pi / 2, 0.0, 6)[1:]]
    profile += [(hy, split), (-hy, split)]
    profile += [(-hy + r + r * math.cos(a), r + r * math.sin(a)) for a in np.linspace(math.pi, 1.5 * math.pi, 6)[:-1]]
    holes_at = [(-hy + 5.5, 5.5), (hy - 5.5, split - 5.5)]
    holes = [_at(_circle2(1.65, 24), y, z) for y, z in holes_at]
    out += _frame(_plate(profile, holes, lx, 0.4, "level_body"), (-hx, 0, 0), (0, 1, 0), (0, 0, 1))
    for y, z in holes_at:  # the bores are bare metal gone dark, behind the countersinks
        out += _frame(lathe([(1.6, lx - 0.42), (1.6, 0.42)], 24, "chip_black"), (-hx, y, z), (0, 1, 0), (0, 0, 1))

    # the parting groove, then the optical cover with its rounded top edge
    out.append(box((lx - 0.7, ly - 0.7, 0.8), material="chip_black").moved((0, 0, split + 0.1)))
    z0 = split + 0.3
    sections = [(_rr(lx, ly, 0.9, 0.25), z0), (_rr(lx, ly, 0.9), z0 + 0.25), (_rr(lx, ly, 0.9), lz - 1.0)]
    for k in range(1, 6):
        a = math.radians(90.0 * k / 5)
        sections.append((_rr(lx, ly, 0.9, 1.0 * (1.0 - math.cos(a))), lz - 1.0 + 1.0 * math.sin(a)))
    out.append(loft(sections, "level_cover", smooth=True, cap=False))
    out.append(_fan(_l3(_rr(lx, ly, 0.9, 0.25), z0), "level_cover", down=True))
    # the filter window, recessed in the cover; behind it the emitter lens (at the beam) and the receiver lens
    win_len = min(ly - 14.0, 30.0)
    win_y = min(eye_y + 5.5, hy - 3.2) - win_len / 2
    window = _at(_rr(lx - 6.0, win_len, 2.2), 0.0, win_y)
    out.append(_face(_rr(lx, ly, 0.9, 1.0), [window], lz, "level_cover"))
    glass_z = lz - 0.45
    out += _well(window, lz, 0.45, "level_cover")
    emitter, receiver = (0.0, eye_y, 2.5), (0.0, eye_y - 14.5, 4.7)
    out.append(_face(window, [_at(_circle2(r_, 32), x, y) for x, y, r_ in (emitter, receiver)], glass_z, "level_window"))
    for (x, y, r_), depth in ((emitter, 1.5), (receiver, 1.9)):
        out += _well(_at(_circle2(r_, 32), x, y), glass_z, depth, "lens_black")
        out.append(lathe([(r_, glass_z - depth + 0.02), (0.82 * r_, glass_z - depth + 0.02), (0.82 * r_, glass_z - depth + 0.2)], 32, "lens_black").moved((x, y, 0)))
        out.append(_dome(0.82 * r_, 0.22 * r_, glass_z - depth + 0.1, "glass").moved((x, y, 0)))
    # a datum line moulded in the cover beside the emitter
    out.append(box((lx - 9.0, 0.35, 0.16), material="level_body").moved((0, min(eye_y + 7.2, hy - 1.9), lz)))

    # the membrane panel on the end by the emitter: display, three keys, two indicators
    panel_w, panel_h = lx - 3.6, split - 3.6
    panel = [_slab(panel_w, panel_h, -0.3, 0.2, 1.2, 0.06, "level_overlay").moved((0, 1.9 + panel_h / 2, 0))]
    top = 1.9 + panel_h
    lens_w, lens_h = panel_w - 3.4, 5.6
    lens_v = top - 1.5 - lens_h / 2
    panel.append(_slab(lens_w, lens_h, 0.05, 0.27, 0.7, 0.05, "level_lens").moved((0, lens_v, 0)))
    panel.append(_text("1526", 3.0, lambda x, y, h: np.array([x, lens_v + y, 0.27 + h]), material="level_digit", lift=0.035, weight=0.15))
    panel.append(box((0.5, 0.5, 0.08), material="level_digit").moved((2.75, lens_v - 1.25, 0.27)))  # the decimal point
    key_v = lens_v - lens_h / 2 - 3.3
    pitch = (panel_w - 2.2) / 3
    for k, (colour, legend) in enumerate((("level_yellow", "TEACH"), ("plastic_grey", "UP"), ("plastic_grey", "DOWN"))):
        u = (k - 1) * pitch
        panel.append(_slab(pitch - 1.0, 2.7, 0.1, 0.5, 0.8, 0.06, colour, fillet=0.18).moved((u, key_v, 0)))
        panel.append(_text(legend, 0.72, lambda x, y, h, u=u: np.array([u + x, key_v + 2.25 + y, 0.2 + h]), material="adv_print_white", lift=0.03, weight=0.16))
        if k:  # arrowheads on the up and down keys
            tip = 0.55 if k == 1 else -0.55
            panel.append(extrude([(-0.7, -tip), (0.7, -tip), (0.0, tip)][:: 1 if tip > 0 else -1], 0.06, "level_ink").moved((u, key_v, 0.47)))
        else:
            panel.append(cylinder(0.5, 0.06, segments=16, material="level_ink").moved((u, key_v, 0.5)))
    led_v = key_v - 3.6
    if led_v > 3.4:
        for u, colour, legend in ((-pitch * 0.75, "level_led_out", "OUT"), (pitch * 0.75, "adv_led_green", "L.ON")):
            panel.append(_slab(2.0, 0.95, 0.1, 0.42, 0.45, 0.05, colour, fillet=0.15).moved((u, led_v + 0.5, 0)))
            panel.append(_text(legend, 0.66, lambda x, y, h, u=u: np.array([u + x, led_v - 0.75 + y, 0.2 + h]), material="adv_print_white", lift=0.03, weight=0.16))
    out += _frame(panel, (0, hy, 0), (-1, 0, 0), (0, 0, 1))

    # the cable boot on the other end: ribbed strain relief and the stub of the cable, within 2 mm
    boot = [
        lathe([(3.7, -0.2), (3.7, 0.45), (3.45, 0.7), (3.25, 0.7), (3.25, 0.85), (3.05, 0.98), (3.05, 1.13), (2.85, 1.13), (2.85, 1.28), (2.65, 1.41), (2.65, 1.56), (2.4, 1.7), (1.95, 1.7)], 32, "rubber"),
        lathe([(1.95, 1.5), (1.95, 1.72), (1.83, 1.82), (0.0, 1.82)], 24, "chip_black"),
        lathe([(4.3, -0.2), (4.3, 0.12), (4.15, 0.25), (3.6, 0.25)], 32, "level_body"),
    ]
    out += _frame(boot, (0, -hy, min(7.0, split / 2)), (1, 0, 0), (0, 0, 1))

    # the laser label on one side, and the type printed on the other
    side = [box((19.0, 8.6, 0.12), chamfer=0.03, material="label").moved((0, 0, 0.03))]
    tri = 1.55
    side.append(extrude([(-tri, -0.8 * tri), (tri, -0.8 * tri), (0.0, 0.95 * tri)], 0.05, "level_yellow").moved((-7.3, 1.35, 0.08)))
    side.append(box((0.26, 1.0, 0.05), material="level_ink").moved((-7.3, 1.45, 0.14)))
    side.append(box((0.26, 0.26, 0.05), material="level_ink").moved((-7.3, 0.55, 0.14)))
    for line, height, u, v in (("CLASS 2 LASER", 1.0, 1.9, 2.5), ("655NM  1MW MAX", 0.8, 1.9, 0.7), ("RANGE 30-300MM  12-24V DC", 0.72, 0.0, -2.6)):
        side.append(_text(line, height, lambda x, y, h, u=u, v=v: np.array([u + x, v + y, 0.09 + h]), material="level_ink", lift=0.03, weight=0.15))
    side.append(box((17.6, 0.12, 0.04), material="level_ink").moved((0, -1.2, 0.1)))
    label_v = min(split / 2 + 1.0, split - 5.6)
    out += _frame(side, (hx, 0, label_v), (0, 1, 0), (0, 0, 1))
    out.append(_text("LDS-300", 2.1, _on_plane((-hx, 0, label_v + 1.2), (0, -1, 0), (0, 0, 1)), material="adv_print_white", lift=0.03, weight=0.15))
    out.append(_text("LASER DISPLACEMENT SENSOR", 0.8, _on_plane((-hx, 0, label_v - 1.6), (0, -1, 0), (0, 0, 1)), material="adv_print_white", lift=0.03, weight=0.15))
    return _out({geom.group: out})


# -- imu -------------------------------------------------------------------------------------------


def _plated(x: float, y: float, hole: float, ring: float, top: float, n: int = 24) -> Mesh:
    """A plated hole: the gold annular ring on the board's top face and the barrel down the hole."""
    inner = hole - 0.07
    return lathe([(inner, 0.04), (ring, 0.04), (ring, top + 0.035), (inner, top + 0.035), (inner, 0.04)], n, "gold").moved((x, y, 0))


def _arrow(start, end, width: float, head: float, z: float, material: str) -> Mesh:
    """A flat silkscreen arrow from ``start`` to ``end`` on the plane z."""
    p0, p1 = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = (p1 - p0) / np.linalg.norm(p1 - p0)
    across = np.array([-along[1], along[0]])
    neck = p1 - along * head
    outline = [p0 - across * width / 2, neck - across * width / 2, neck - across * 0.5 * head, p1, neck + across * 0.5 * head, neck + across * width / 2, p0 + across * width / 2]
    return extrude(np.asarray(outline), 0.04, material).moved((0, 0, z - 0.008))


def _cable_socket(pins: int = 4) -> list[Mesh]:
    """A 1 mm pitch side-entry wire-to-board socket standing on z = 0, its mouth at the plane where
    local z ends (drawn across x, up y, mouth along +z), 4.25 deep."""
    wide, tall, deep = pins + 2.0, 2.8, 3.6
    outer = [(-wide / 2, 0.0), (wide / 2, 0.0), (wide / 2, tall), (-wide / 2, tall)]
    mouth = [(-wide / 2 + 0.75, 0.6), (wide / 2 - 0.75, 0.6), (wide / 2 - 0.75, tall - 0.7), (-wide / 2 + 0.75, tall - 0.7)]
    out = _plate(outer, [mouth], deep, 0.12, "imu_socket", smooth=False)
    out.append(box((wide - 0.04, tall - 0.04, 0.7), material="imu_socket").moved((0, tall / 2, -0.3)))
    out.append(box((wide - 1.56, tall - 1.36, 0.1), material="chip_black").moved((0, (0.6 + tall - 0.7) / 2, 0.1)))
    for side in (-1.0, 1.0):  # the two polarising ribs inside the mouth, and the solder tabs outside
        out.append(box((0.3, 0.35, deep - 0.5), material="imu_socket").moved((side * (wide / 2 - 1.3), tall - 0.85, (deep - 0.5) / 2)))
        out.append(box((0.45, 0.14, 1.2), chamfer=0.04, material="tin").moved((side * (wide / 2 + 0.2), 0.07, deep - 1.5)))
        out.append(box((0.12, 0.9, 1.2), chamfer=0.04, material="tin").moved((side * (wide / 2 + 0.03), 0.45, deep - 1.5)))
    for k in range(pins):
        x = (k - (pins - 1) / 2) * 1.0
        out.append(box((0.3, 0.3, deep - 0.75), chamfer=0.06, material="gold").moved((x, 1.25, 0.1 + (deep - 0.75) / 2)))
        out.append(box((0.3, 0.16, 1.0), chamfer=0.04, material="tin").moved((x, 0.08, -1.1)))
        out.append(box((0.3, 0.5, 0.16), chamfer=0.04, material="tin").moved((x, 0.3, -0.66)))
    return out


@model("imu")
def imu(part_type: str, params: dict, build) -> dict:
    geom = build.geoms[0]
    lx, ly, lz = (1000.0 * v for v in geom.size)
    hx, hy = lx / 2, ly / 2
    socket_tall = 2.8
    top = max(0.8, lz - socket_tall)  # the board's top face: the sockets end level with the top of the kit's box
    out = []

    # the board, with real holes: two mounting holes at the far corners, a row of header holes along the near edge
    mount = [(-hx + 2.3, hy - 2.3), (hx - 2.3, hy - 2.3)]
    row_y = -hy + 1.45
    pins = max(2, min(7, int((lx - 2.2) / 2.54)))
    row = [((k - (pins - 1) / 2) * 2.54, row_y) for k in range(pins)]
    holes = [_at(_circle2(1.1, 24), x, y) for x, y in mount] + [_at(_circle2(0.5, 16), x, y) for x, y in row]
    out += _plate(rectangle(lx, ly, 1.2, 5), holes, top, 0.06, "imu_mask")
    for x, y in mount:
        out.append(_plated(x, y, 1.1, 1.8, top, 28))
    for k, (x, y) in enumerate(row):
        out.append(_plated(x, y, 0.5, 0.86, top, 20))
        if k == 0:  # pin 1 has a square pad
            out.append(_face(_at(rectangle(1.74, 1.74), x, y), [_at(_circle2(0.5, 16), x, y)], top + 0.02, "gold"))

    def place(meshes, x: float, y: float, turn: float = 0.0) -> list[Mesh]:
        return _moved(meshes, (x, y, top), (0, 0, turn))

    def silk(string: str, height: float, x: float, y: float, turn: float = 0.0, weight: float = 0.16) -> Mesh | None:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        return _text(string, height, _on_plane((x, y, top), (c, s, 0), (-s, c, 0)), material="adv_print_white", lift=0.03, weight=weight)

    # the sensor: a 3 x 3 mm QFN with its terminals just showing, laser marking and the pin-1 dot
    ic_x, ic_y, ic = 0.0, 1.0, 3.0
    out += place([loft([(rectangle(ic - 0.1, ic - 0.1), 0.02), (rectangle(ic, ic), 0.08), (rectangle(ic, ic), 0.82), (rectangle(ic - 0.12, ic - 0.12), 0.9)], "chip_black")], ic_x, ic_y)
    for k in range(6):
        offset = (k - 2.5) * 0.4
        for dx, dy, sx, sy in ((offset, -ic / 2, 0.2, 0.16), (offset, ic / 2, 0.2, 0.16), (-ic / 2, offset, 0.16, 0.2), (ic / 2, offset, 0.16, 0.2)):
            out += place([box((sx, sy, 0.2), material="tin").moved((dx, dy, 0.1))], ic_x, ic_y)
    for line, dy in (("I426", 0.55), ("88P", -0.1), ("2417", -0.75)):
        out.append(_text(line, 0.44, _on_plane((ic_x + 0.15, ic_y + dy, top + 0.9), (1, 0, 0), (0, 1, 0)), material="imu_chip_mark", lift=0.012, weight=0.13))
    out += place([cylinder(0.15, 0.03, segments=12, material="imu_chip_mark").moved((-ic / 2 + 0.38, ic / 2 - 0.38, 0.9))], ic_x, ic_y)

    # a cable socket on each end
    socket_y = 0.2
    socket = _cable_socket(4)
    out += _frame(socket, (hx - 3.6, socket_y, top), (0, 1, 0), (0, 0, 1))
    out += _frame(socket, (-hx + 3.6, socket_y, top), (0, -1, 0), (0, 0, 1))

    # regulator, level shifter and passives
    cap_, res = (1.0, 0.5, 0.5, "ceramic_tan"), (1.0, 0.5, 0.35, "chip_black")
    out += place(_sot(2.9, 1.6, 1.1, (3, 2), 0.95), -2.9, hy - 2.4)
    out += place(_sot(2.0, 1.25, 0.95, (3, 3), 0.65), 2.3, hy - 2.3)
    for x, y, turn, kind in (
        (-2.55, 1.75, 90.0, cap_), (-2.55, 0.25, 90.0, cap_), (2.55, 1.75, 90.0, res), (2.55, 0.25, 90.0, res), (3.75, 1.0, 90.0, cap_),
        (-3.8, 1.9, 90.0, res), (-0.35, hy - 2.2, 90.0, cap_), (4.55, hy - 3.2, 90.0, cap_), (-5.0, hy - 3.6, 0.0, cap_),
    ):
        out += place(_passive(*kind), x, y, turn)
    # the power LED and its resistor, with the legend
    out += place([box((1.0, 0.5, 0.3), chamfer=0.04, material="adv_led_green").moved((0, 0, 0.18)), box((0.26, 0.5, 0.26), material="tin").moved((-0.55, 0, 0.13)), box((0.26, 0.5, 0.26), material="tin").moved((0.55, 0, 0.13))], -4.2, -3.75)
    out.append(silk("ON", 0.6, -4.2, -2.95))
    out += place(_passive(*res), -3.8, 0.1, 90.0)
    # the address jumper: two bare pads to bridge with solder
    for dx in (-0.36, 0.36):
        out.append(box((0.56, 0.9, 0.05), material="gold").moved((4.2 + dx, -3.75, top)))
    out.append(silk("ADR", 0.6, 4.2, -2.85))
    for x, y in ((1.2, -1.45), (3.5, -1.3), (0.75, hy - 3.55), (-4.6, -1.9)):  # vias
        out.append(lathe([(0.13, top - 0.03), (0.3, top - 0.03), (0.3, top + 0.02), (0.13, top + 0.02)], 12, "gold").moved((x, y, 0)))

    # silkscreen: the name, the header's pin names, and the axes (X and Y arrows, Z out of the board)
    out.append(silk("6-DOF IMU", 0.72, 0.0, 3.3))
    names = ("VIN", "3V", "GND", "SCL", "SDA", "INT", "RST")
    for (x, y), name in zip(row, names[: len(row)]):
        out.append(silk(name, 0.6, x, row_y + 1.5))
    ax, ay = -1.7, -3.55
    out.append(_arrow((ax + 0.55, ay), (ax + 3.3, ay), 0.2, 0.75, top, "adv_print_white"))
    out.append(_arrow((ax, ay + 0.55), (ax, ay + 2.5), 0.2, 0.75, top, "adv_print_white"))
    out.append(lathe([(0.3, top - 0.01), (0.46, top - 0.01), (0.46, top + 0.03), (0.3, top + 0.03), (0.3, top - 0.01)], 20, "adv_print_white").moved((ax, ay, 0)))
    out.append(cylinder(0.13, 0.04, segments=10, material="adv_print_white").moved((ax, ay, top + 0.01)))
    out.append(silk("X", 0.7, ax + 3.95, ay))
    out.append(silk("Y", 0.7, ax - 0.75, ay + 2.2))
    out.append(silk("Z", 0.7, ax - 0.85, ay - 0.25))
    return _out({geom.group: out})
