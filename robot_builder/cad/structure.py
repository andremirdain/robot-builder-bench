"""What the kit's structure looks like: ``beam``, ``plate`` and ``base_plate``.

* ``beam``: a T-slot extrusion drawn from the true cross-section of its size (2020, 3030 or 4040:
  four T-slots with their undercut lips, the diagonal webs, the tapped centre bore, the hollow
  corners of the 4040, fine die lines on the faces, a centring groove in every slot floor), clear
  anodised, with saw-cut ends and a deburred edge. An end nothing is attached to carries the black
  push-in end cap of its size, standing 1.9 mm proud of the cut.
* ``plate``: a black anodised breadboard plate: a grid of tapped through-holes with chamfered mouths,
  counterbored mounting holes in the corners, chamfered edges, and a laser-marked scale along the
  edges of the top face.
* ``base_plate``: a milled aluminium base: the 25 mm grid of M6 taps of an optical table, a robot
  flange pattern about a locating bore, and four low-head cap screws sunk in counterbores that
  bolt it to the bench.

Everything is carved into the collision shapes: the port faces stay flat, where the kit puts them.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, extrude, lathe, rectangle, triangulate

# Clear anodised extrusion: a satin mid grey with a faint cool cast, the saw-cut face brighter and
# rougher (bare metal with the saw's tooth marks), the milled plate between the two.
MATERIALS.setdefault("extrusion_anodised", ((0.60, 0.615, 0.635, 1.0), 0.90, 0.80, 0.18))
PBR.setdefault("extrusion_anodised", (1.0, 0.40))
MATERIALS.setdefault("extrusion_sawn", ((0.70, 0.705, 0.715, 1.0), 0.60, 0.45, 0.10))
PBR.setdefault("extrusion_sawn", (1.0, 0.55))
MATERIALS.setdefault("aluminium_milled", ((0.60, 0.61, 0.63, 1.0), 0.65, 0.60, 0.14))  # a milled, bead-blasted plate
PBR.setdefault("aluminium_milled", (1.0, 0.34))
MATERIALS.setdefault("laser_mark", ((0.80, 0.80, 0.77, 1.0), 0.12, 0.20, 0.0))  # laser marking on black anodising
PBR.setdefault("laser_mark", (0.0, 0.75))
MATERIALS.setdefault("engraving_fill", ((0.10, 0.10, 0.11, 1.0), 0.12, 0.20, 0.0))  # engraving on bare metal, inked
PBR.setdefault("engraving_fill", (0.0, 0.80))

MM = 0.001


# -- surfaces --------------------------------------------------------------------------------------


class _Parts:
    """Collects triangles per material and hands them back as one mesh each."""

    def __init__(self):
        self.vertices: dict[str, list] = {}
        self.faces: dict[str, list] = {}
        self.count: dict[str, int] = {}

    def add(self, vertices, faces, material: str) -> None:
        vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
        faces = np.asarray(faces, dtype=int).reshape(-1, 3)
        if not len(faces):
            return
        offset = self.count.get(material, 0)
        self.vertices.setdefault(material, []).append(vertices)
        self.faces.setdefault(material, []).append(faces + offset)
        self.count[material] = offset + len(vertices)

    def mesh(self, mesh: Mesh) -> None:
        self.add(mesh.vertices, mesh.faces, mesh.material)

    def quad(self, p0, p1, p2, p3, normal, material: str) -> None:
        """A flat quad through four corners given in order, facing ``normal``."""
        points = np.array([p0, p1, p2, p3], dtype=float)
        facing = np.cross(points[1] - points[0], points[2] - points[0])
        faces = [(0, 1, 2), (0, 2, 3)] if float(np.dot(facing, normal)) > 0 else [(0, 2, 1), (0, 3, 2)]
        self.add(points, faces, material)

    def extend(self, other: "_Parts") -> None:
        for mesh in other.meshes():
            self.mesh(mesh)

    def meshes(self) -> list[Mesh]:
        return [Mesh(np.concatenate(self.vertices[m]), np.concatenate(self.faces[m]), m) for m in self.vertices]

    def moved(self, pos=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), mirror_z: bool = False) -> "_Parts":
        out = _Parts()
        for mesh in self.meshes():
            if mirror_z:
                mesh = mesh.mirrored(2)
            out.mesh(mesh.moved(pos, euler))
        return out


def _zip(inner, outer, centre) -> list[tuple]:
    """Triangles filling the band between two loops, both counter-clockwise and star-shaped about
    ``centre``, with any number of points each. Indices: the inner loop first, then the outer."""
    inner, outer = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    ni, no = len(inner), len(outer)
    angle_in = np.arctan2(inner[:, 1] - centre[1], inner[:, 0] - centre[0])
    angle_out = np.arctan2(outer[:, 1] - centre[1], outer[:, 0] - centre[0])
    first_in = int(np.argmin(angle_in))
    order_in = [(first_in + k) % ni for k in range(ni)]
    a_in = np.unwrap(angle_in[order_in])
    ahead = (angle_out - a_in[0] + 1e-9) % (2 * math.pi)
    first_out = int(np.argmin(ahead))
    order_out = [(first_out + k) % no for k in range(no)]
    a_out = a_in[0] - 1e-9 + ahead[order_out]
    a_in = list(a_in) + [a_in[0] + 2 * math.pi]
    a_out = list(a_out) + [a_out[0] + 2 * math.pi]
    faces, i, j = [], 0, 0
    while i < ni or j < no:
        here_in, here_out = order_in[i % ni], ni + order_out[j % no]
        if j >= no or (i < ni and a_in[i + 1] <= a_out[j + 1]):
            faces.append((here_in, here_out, order_in[(i + 1) % ni]))
            i += 1
        else:
            faces.append((here_in, here_out, ni + order_out[(j + 1) % no]))
            j += 1
    return faces


def _ring(inner, outer, z: float, material: str, up: bool = True, centre=None) -> Mesh:
    """The flat face between two loops (see ``_zip``) at height z, facing up or down."""
    inner, outer = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    centre = inner.mean(axis=0) if centre is None else centre
    faces = np.asarray(_zip(inner, outer, centre), dtype=int)
    points = np.concatenate([inner, outer])
    return Mesh(np.column_stack([points, np.full(len(points), z)]), faces if up else faces[:, ::-1], material)


def _skin(lower, z0: float, upper, z1: float, material: str, crisp=None, inward: bool = False) -> Mesh:
    """The band between two closed outlines with the same number of points (counter-clockwise; the
    first at z0, the second at z1 > z0). Points share their vertices with both neighbours, so the
    band is shaded round, except where ``crisp`` is true: there the surface breaks."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    n = len(lower)
    crisp = np.zeros(n, dtype=bool) if crisp is None else np.asarray(crisp, dtype=bool)
    vertices, faces = [], []

    def pair(k: int) -> int:
        vertices.append((lower[k][0], lower[k][1], z0))
        vertices.append((upper[k][0], upper[k][1], z1))
        return len(vertices) - 2

    first = previous = pair(0)
    for i in range(n):
        j = (i + 1) % n
        a = previous if (i == 0 or not crisp[i]) else pair(i)
        b = first if (j == 0 and not crisp[0]) else pair(j)
        previous = b
        faces += [(a, b + 1, b), (a, a + 1, b + 1)] if inward else [(a, b, b + 1), (a, b + 1, a + 1)]
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)


def _cap(polygon, z: float, material: str, up: bool = True) -> Mesh:
    polygon = np.asarray(polygon, dtype=float)
    faces = triangulate(polygon * 1000.0)
    return Mesh(np.column_stack([polygon, np.full(len(polygon), z)]), faces if up else faces[:, ::-1].copy(), material)


def _fillet_outline(corners):
    """A closed counter-clockwise polygon given by its sharp corners ``(x, y, radius, segments)``,
    with every corner of radius > 0 rounded. Returns the points, which of them are crisp (the sharp
    corners left), and for every corner the range of points it became."""
    n = len(corners)
    points, crisp, spans = [], [], []
    for index, (x, y, radius, segments) in enumerate(corners):
        here = np.array([x, y], dtype=float)
        start = len(points)
        if radius <= 0 or segments <= 0:
            points.append(here)
            crisp.append(True)
        else:
            before = np.array(corners[index - 1][:2], dtype=float) - here
            after = np.array(corners[(index + 1) % n][:2], dtype=float) - here
            before, after = before / np.linalg.norm(before), after / np.linalg.norm(after)
            half = 0.5 * math.acos(float(np.clip(np.dot(before, after), -1.0, 1.0)))
            reach = radius / math.tan(half)
            bisector = (before + after) / np.linalg.norm(before + after)
            centre = here + bisector * radius / math.sin(half)
            t0, t1 = here + before * reach - centre, here + after * reach - centre
            a0, a1 = math.atan2(t0[1], t0[0]), math.atan2(t1[1], t1[0])
            sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            for k in range(segments + 1):
                angle = a0 + sweep * k / segments
                points.append(centre + radius * np.array([math.cos(angle), math.sin(angle)]))
                crisp.append(False)
        spans.append((start, len(points)))
    return np.asarray(points), np.asarray(crisp, dtype=bool), spans


def _inset(outline, distance: float) -> np.ndarray:
    """A closed counter-clockwise outline moved into its material by ``distance`` (mitred)."""
    outline = np.asarray(outline, dtype=float)
    ahead = np.roll(outline, -1, axis=0) - outline
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)
    normal_out = np.column_stack([-ahead[:, 1], ahead[:, 0]])  # left of travel: into the material
    normal_in = np.roll(normal_out, 1, axis=0)
    mitre = normal_in + normal_out
    scale = distance / np.maximum(1.0 + np.sum(normal_in * normal_out, axis=1, keepdims=True), 0.35)
    return outline + mitre * scale


def _circle(radius: float, segments: int) -> np.ndarray:
    angles = 2 * math.pi * np.arange(segments) / segments  # the angles ``lathe`` uses
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


# -- holes -----------------------------------------------------------------------------------------


def _tapped(t: float, major: float, minor: float, mouth: float, threads: int) -> list[tuple]:
    """Profile of a tapped through-hole from the top face (z = t) down to z = 0: chamfered mouths and
    the thread as rings between its crest and root radius."""
    if threads <= 0:
        return [(minor + mouth, t), (minor, t - mouth), (minor, mouth), (minor + mouth, 0.0)]
    profile = [(major + mouth, t), (major, t - mouth)]
    top, bottom = t - mouth, mouth
    pitch = (top - bottom) / threads
    for k in range(threads):
        profile.append((minor, top - (k + 0.5) * pitch))
        profile.append((major, top - (k + 1.0) * pitch))
    profile.append((major + mouth, 0.0))
    return profile


def _bored(t: float, radius: float, mouth: float) -> list[tuple]:
    return [(radius + mouth, t), (radius, t - mouth), (radius, mouth), (radius + mouth, 0.0)]


def _counterbored(t: float, radius: float, sink: float, depth: float, mouth: float) -> list[tuple]:
    edge = 0.4 * mouth
    return [(sink + mouth, t), (sink, t - mouth), (sink, t - depth), (radius + edge, t - depth), (radius, t - depth - edge), (radius, mouth), (radius + mouth, 0.0)]


def _cap_screw(radius: float, height: float, key: float, material: str = "screw", segments: int = 36) -> list[Mesh]:
    """The head of a socket cap screw standing on z = 0: rounded rim, a true hexagonal socket of
    ``key`` across the flats with its drilled cone at the bottom."""
    fillet = min(0.12 * radius, 0.3 * height)
    profile = [(0.0, 0.0), (radius - 0.5 * fillet, 0.0), (radius, 0.5 * fillet), (radius, height - fillet)]
    profile += [(radius - fillet + fillet * math.cos(a), height - fillet + fillet * math.sin(a)) for a in np.linspace(0.0, math.pi / 2, 5)[1:]]
    out = [lathe(profile, segments, material)]
    reach = key / math.sqrt(3.0)
    socket = np.array([[reach * math.cos(math.radians(60 * k + 30)), reach * math.sin(math.radians(60 * k + 30))] for k in range(6)])
    lip = 0.06 * key
    wide = socket * (1.0 + lip / reach)
    depth = min(0.62 * height, 0.7 * key)
    out.append(_ring(wide, _circle(radius - fillet, segments), height, material))
    out.append(_skin(socket, height - lip, wide, height, material, crisp=np.ones(6, dtype=bool), inward=True))
    out.append(_skin(socket, height - depth, socket, height - lip, material, crisp=np.ones(6, dtype=bool), inward=True))
    cone = np.concatenate([np.column_stack([socket, np.full(6, height - depth)]), [[0.0, 0.0, height - depth - 0.25 * key]]])
    out.append(Mesh(cone, np.array([(6, k, (k + 1) % 6) for k in range(6)], dtype=int), material))
    return out


# -- a drilled plate -------------------------------------------------------------------------------


def _drilled_plate(lx: float, ly: float, t: float, xs, ys, holes: dict, *, material: str, radius: float, top_chamfer: float, bottom_chamfer: float, margin: float, ticks_x=(), ticks_y=(), tick_material: str = "laser_mark", tick_depth: float = 0.12 * MM, corner_segments: int = 8) -> _Parts:
    """A plate lx by ly by t standing on z = 0 with rounded corners, chamfered edges and real holes.

    ``xs`` and ``ys`` are the lines the holes stand on; ``holes[(i, j)] = (profile, segments)`` puts
    a hole at ``(xs[i], ys[j])`` whose bore is that profile turned about its axis (from z = t down to
    z = 0). The faces are tiled: one cell around every crossing of the lines, a ring from the cell's
    edge to the hole's mouth where there is a hole, and around the cells a frame ``margin`` wide in
    which the scale marks ``ticks = [(position, width, length), ...]`` are sunk."""
    parts = _Parts()
    hx, hy = lx / 2, ly / 2
    radius = min(radius, margin)
    wall = rectangle(lx, ly, radius, corner_segments)
    xs, ys = [float(x) for x in xs], [float(y) for y in ys]
    cuts_x = [-hx + margin] + [(a + b) / 2 for a, b in zip(xs[:-1], xs[1:])] + [hx - margin]
    cuts_y = [-hy + margin] + [(a + b) / 2 for a, b in zip(ys[:-1], ys[1:])] + [hy - margin]
    patches: dict[tuple, tuple] = {}
    bores: dict[tuple, Mesh] = {}

    def face(chamfer: float, top: bool) -> _Parts:
        """The face inside its chamfer, facing up at z = 0."""
        made = _Parts()
        if not xs or not ys:
            made.quad((-hx + margin, -hy + margin, 0), (hx - margin, -hy + margin, 0), (hx - margin, hy - margin, 0), (-hx + margin, hy - margin, 0), (0, 0, 1), material)
        for i in range(len(xs) if ys else 0):
            for j in range(len(ys)):
                x0, x1, y0, y1 = cuts_x[i] - xs[i], cuts_x[i + 1] - xs[i], cuts_y[j] - ys[j], cuts_y[j + 1] - ys[j]
                if (i, j) not in holes:
                    made.quad((xs[i] + x0, ys[j] + y0, 0), (xs[i] + x1, ys[j] + y0, 0), (xs[i] + x1, ys[j] + y1, 0), (xs[i] + x0, ys[j] + y1, 0), (0, 0, 1), material)
                    continue
                profile, segments = holes[(i, j)]
                mouth = profile[0][0] if top else profile[-1][0]
                key = (round(x0, 7), round(x1, 7), round(y0, 7), round(y1, 7), round(mouth, 7), segments)
                if key not in patches:
                    cell = np.array([[x0, y0], [0.0, y0], [x1, y0], [x1, 0.0], [x1, y1], [0.0, y1], [x0, y1], [x0, 0.0]])
                    patch = _ring(_circle(mouth, segments), cell, 0.0, material, centre=(0.0, 0.0))
                    patches[key] = (patch.vertices, patch.faces)
                vertices, faces = patches[key]
                made.add(vertices + np.array([xs[i], ys[j], 0.0]), faces, material)
        # the frame: four strips with the scale sunk into them, and four corners
        for turn in range(4):
            along, across = (hx, hy) if turn % 2 == 0 else (hy, hx)
            ticks = (ticks_x if turn % 2 == 0 else ticks_y) if top else ()
            side = _Parts()
            half, inner, outer = along - margin, across - margin, across - chamfer
            start = chamfer + 0.5 * MM
            longest = max((length for _, _, length in ticks), default=0.0)
            if not ticks or longest <= 0:
                side.quad((-half, inner, 0), (half, inner, 0), (half, outer, 0), (-half, outer, 0), (0, 0, 1), material)
            else:
                zone1 = across - start
                zone0 = zone1 - longest
                side.quad((-half, inner, 0), (half, inner, 0), (half, zone0, 0), (-half, zone0, 0), (0, 0, 1), material)
                side.quad((-half, zone1, 0), (half, zone1, 0), (half, outer, 0), (-half, outer, 0), (0, 0, 1), material)
                cursor = -half
                for position, width, length in sorted(ticks):
                    a, b = position - width / 2, position + width / 2
                    if a < cursor + 0.05 * MM or b > half - 0.05 * MM:
                        continue
                    low = zone1 - length
                    side.quad((cursor, zone0, 0), (a, zone0, 0), (a, zone1, 0), (cursor, zone1, 0), (0, 0, 1), material)
                    if low > zone0 + 1e-7:
                        side.quad((a, zone0, 0), (b, zone0, 0), (b, low, 0), (a, low, 0), (0, 0, 1), material)
                    floor = -tick_depth
                    side.quad((a, low, floor), (b, low, floor), (b, zone1, floor), (a, zone1, floor), (0, 0, 1), tick_material)
                    side.quad((a, low, floor), (b, low, floor), (b, low, 0), (a, low, 0), (0, 1, 0), tick_material)
                    side.quad((a, zone1, floor), (b, zone1, floor), (b, zone1, 0), (a, zone1, 0), (0, -1, 0), tick_material)
                    side.quad((a, low, floor), (a, zone1, floor), (a, zone1, 0), (a, low, 0), (1, 0, 0), tick_material)
                    side.quad((b, low, floor), (b, zone1, floor), (b, zone1, 0), (b, low, 0), (-1, 0, 0), tick_material)
                    cursor = b
                side.quad((cursor, zone0, 0), (half, zone0, 0), (half, zone1, 0), (cursor, zone1, 0), (0, 0, 1), material)
            # the corner to the right of this strip: a fan about the corner of the tiled field
            rim = [(along - chamfer, across - margin)]
            arc = radius - chamfer
            for k in range(corner_segments + 1):
                angle = 0.5 * math.pi * k / corner_segments
                rim.append((along - radius + arc * math.cos(angle), across - radius + arc * math.sin(angle)))
            rim.append((along - margin, across - chamfer))
            fan = [(along - margin, across - margin)]
            for point in rim:
                if math.hypot(point[0] - fan[-1][0], point[1] - fan[-1][1]) > 1e-7:
                    fan.append(point)
            side.add([(x, y, 0.0) for x, y in fan], [(0, k, k + 1) for k in range(1, len(fan) - 1)], material)
            made.extend(side.moved(euler=(0, 0, 90.0 * turn)))
        return made

    parts.extend(face(top_chamfer, True).moved((0, 0, t)))
    parts.extend(face(bottom_chamfer, False).moved(mirror_z=True))
    top_edge = rectangle(lx - 2 * top_chamfer, ly - 2 * top_chamfer, radius - top_chamfer, corner_segments)
    bottom_edge = rectangle(lx - 2 * bottom_chamfer, ly - 2 * bottom_chamfer, radius - bottom_chamfer, corner_segments)
    parts.mesh(_skin(wall, t - top_chamfer, top_edge, t, material))
    parts.mesh(_skin(wall, bottom_chamfer, wall, t - top_chamfer, material))
    parts.mesh(_skin(bottom_edge, 0.0, wall, bottom_chamfer, material))
    for (i, j), (profile, segments) in holes.items():
        key = (id(profile), segments)
        if key not in bores:
            bores[key] = lathe(profile, segments, material)
        parts.add(bores[key].vertices + np.array([xs[i], ys[j], 0.0]), bores[key].faces, material)
    return parts


def _lines(length: float, pitch: float, border: float) -> list[float]:
    """Hole positions along one side: as many as fit at ``pitch`` leaving ``border``, centred."""
    if length < 2 * border:
        return []
    count = int(math.floor((length - 2 * border) / pitch + 1e-6)) + 1
    return [(k - (count - 1) / 2) * pitch for k in range(count)]


# -- the parts -------------------------------------------------------------------------------------


@model("plate")
def plate(part_type: str, params: dict, build) -> dict:
    """Modelled on a black anodised solid-aluminium optical breadboard plate: tapped holes on a square
    grid, four counterbored mounting holes in the corners, laser-marked scale along the edges."""
    geom = build.geoms[0]
    lx, ly, t = (float(v) for v in geom.size)
    material = "aluminium_dark"
    budget = 33000

    def layout(pitch: float):
        return _lines(lx, pitch, 0.56 * pitch), _lines(ly, pitch, 0.56 * pitch)

    pitch = 12.5 * MM
    xs, ys = layout(pitch)
    if len(xs) * len(ys) > 230:
        pitch = 25.0 * MM
        xs, ys = layout(pitch)
    fine = pitch < 20 * MM
    major, minor, mouth = (2.0 * MM, 1.65 * MM, 0.3 * MM) if fine else (3.0 * MM, 2.5 * MM, 0.4 * MM)
    clear, sink, sunk = (2.25 * MM, 4.0 * MM, 2.6 * MM) if fine else (3.3 * MM, 5.5 * MM, 2.8 * MM)
    count = max(1, len(xs) * len(ys))
    segments, threads = next(((n, th) for n, th in ((24, 4), (20, 3), (16, 2), (16, 0), (12, 0)) if count * (2 * (n + 8) + 2 * n * (2 + 2 * th)) <= budget), (12, 0))
    tap = _tapped(t, major, minor, mouth, threads)
    corners = len(xs) >= 3 and len(ys) >= 3  # a plate too small for both kinds of hole keeps its taps
    sunk_hole = _counterbored(t, clear, sink, min(sunk, 0.55 * t), 0.25 * MM)
    holes = {}
    for i in range(len(xs)):
        for j in range(len(ys)):
            if corners and i in (0, len(xs) - 1) and j in (0, len(ys) - 1):
                holes[(i, j)] = (sunk_hole, 40)
            else:
                holes[(i, j)] = (tap, segments)
    # the frame is as wide as the border leaves beside the widest hole
    widest = (sink + 0.25 * MM) if corners else (major + mouth)
    border_x = lx / 2 - (xs[-1] if xs else 0.0)
    border_y = ly / 2 - (ys[-1] if ys else 0.0)
    free = min(border_x, border_y) - (widest if xs and ys else 0.0) - 0.6 * MM
    chamfer = min(0.4 * MM, 0.12 * t)
    margin = float(np.clip(free, chamfer + 0.5 * MM, 6.0 * MM))
    longest = margin - chamfer - 0.9 * MM
    ticks_x, ticks_y = [], []
    if longest >= 0.6 * MM:
        longest = min(longest, 3.2 * MM)
        step = pitch / 5
        for ticks, lines, half in ((ticks_x, xs, lx / 2 - margin), (ticks_y, ys, ly / 2 - margin)):
            origin = lines[0] if lines else 0.0  # every fifth mark stands on a line of holes
            for k in range(int(math.ceil((-half - origin) / step)), int(math.floor((half - origin) / step)) + 1):
                ticks.append((origin + k * step, (0.35 if k % 5 == 0 else 0.22) * MM, longest if k % 5 == 0 else 0.55 * longest))
    parts = _drilled_plate(lx, ly, t, xs, ys, holes, material=material, radius=3.0 * MM, top_chamfer=chamfer, bottom_chamfer=chamfer, margin=margin, ticks_x=ticks_x, ticks_y=ticks_y, tick_material="laser_mark", tick_depth=0.10 * MM)
    return {geom.group: [m.moved((geom.pos[0], geom.pos[1], geom.pos[2] - t / 2)) for m in parts.meshes()]}


@model("base_plate")
def base_plate(part_type: str, params: dict, build) -> dict:
    """Modelled on a milled aluminium robot mounting plate: M6 taps on the 25 mm grid of an optical
    table, a flange pattern about a locating bore, and four low-head M6 cap screws in counterbores."""
    geom = build.geoms[0]
    lx, ly, t = (float(v) for v in geom.size)
    material = "aluminium_milled"
    scale = min(lx, ly) / 0.120
    pitch = 25.0 * MM * scale
    lines = [-2 * pitch, -pitch, -pitch / 2, 0.0, pitch / 2, pitch, 2 * pitch]
    m6 = _tapped(t, 3.0 * MM, 2.5 * MM, 0.45 * MM, 6)
    m4 = _tapped(t, 2.0 * MM, 1.65 * MM, 0.35 * MM, 7)
    pin = _bored(t, 2.0 * MM, 0.3 * MM)
    bore = _bored(t, 6.0 * MM, 0.5 * MM)
    sink, depth = 5.5 * MM, min(4.6 * MM, 0.6 * t)
    bench = _counterbored(t, 3.3 * MM, sink, depth, 0.35 * MM)
    holes = {}
    for i, x in enumerate(lines):
        for j, y in enumerate(lines):
            on_x, on_y = i % 2 == 0 or i == 3, j % 2 == 0 or j == 3  # on the 25 mm grid
            if i in (0, 6) and j in (0, 6):
                holes[(i, j)] = (bench, 48)
            elif i == 3 and j == 3:
                holes[(i, j)] = (bore, 64)
            elif on_x and on_y:
                holes[(i, j)] = (m6, 32)
            elif not on_x and not on_y:
                holes[(i, j)] = (m4, 28)
            elif j == 3 and not on_x:
                holes[(i, j)] = (pin, 28)
    chamfer = 0.8 * MM
    margin = float(np.clip(min(lx, ly) / 2 - 2 * pitch - sink - 0.35 * MM - 0.5 * MM, chamfer + 0.5 * MM, 6.0 * MM))
    longest = min(margin - chamfer - 0.9 * MM, 2.4 * MM)
    ticks = []
    if longest >= 0.6 * MM:
        ticks = [(k * pitch, 0.4 * MM, longest if k == 0 else 0.6 * longest) for k in (-2, -1, 0, 1, 2)]
        ticks += [(s * 1.1 * MM, 0.4 * MM, longest) for s in (-1, 1)]  # the centre line is marked three wide
    parts = _drilled_plate(lx, ly, t, lines, lines, holes, material=material, radius=4.0 * MM, top_chamfer=chamfer, bottom_chamfer=0.4 * MM, margin=margin, ticks_x=ticks, ticks_y=ticks, tick_material="engraving_fill", tick_depth=0.15 * MM, corner_segments=10)
    for i in (0, 6):
        for j in (0, 6):
            for mesh in _cap_screw(5.0 * MM, 4.0 * MM, 4.0 * MM):
                parts.mesh(mesh.moved((lines[i], lines[j], t - depth + 0.05 * MM)))  # a hair off the seat: no two faces in one plane
    return {geom.group: [m.moved((geom.pos[0], geom.pos[1], geom.pos[2] - t / 2)) for m in parts.meshes()]}


# The cross-sections of the catalogue profiles, in millimetres. half: half the side. opening: half
# the mouth of the slot. lip: thickness of the lips over the undercut. cavity: half the width of the
# undercut. floor: the slot floor's distance from the axis. web: thickness of the diagonal webs.
# corner, tip, inner: radii of the outer corners, the lip edges and the inside corners. ribs: the
# fine die lines on every land (distance from the face's centre line), rib: their half width and
# depth. bore, tap, pitch: the centre bore as extruded, and tapped. hollow: the cavity in every
# corner (centre, half size, corner radius). cap: the plastic end cap (thickness, corner radius,
# how far it stands back from the faces, the roll of its edge, its dimple, how deep its lugs go).
_SECTIONS = {
    20: dict(half=10.0, opening=3.1, lip=2.0, cavity=5.5, floor=3.9, web=1.8, corner=1.0, tip=0.45, inner=0.3, ribs=(4.9, 6.15, 7.4), rib=(0.14, 0.13), notch=0.3, bore=2.1, tap=2.5, pitch=0.8, hollow=None,
             cap=dict(thick=2.0, corner=1.4, gap=0.25, roll=0.7, dimple=(3.2, 0.35), lug=6.0)),  # slot 6, bore 4.2 tapped M5
    30: dict(half=15.0, opening=4.1, lip=2.2, cavity=8.4, floor=5.6, web=2.2, corner=2.5, tip=0.55, inner=0.4, ribs=(6.5, 8.6, 10.7), rib=(0.17, 0.15), notch=0.4, bore=3.4, tap=4.0, pitch=1.25, hollow=None,
             cap=dict(thick=3.0, corner=2.9, gap=0.3, roll=1.0, dimple=(4.8, 0.5), lug=8.0)),  # slot 8, bore 6.8 tapped M8
    40: dict(half=20.0, opening=4.1, lip=4.0, cavity=10.25, floor=7.5, web=2.6, corner=4.0, tip=0.75, inner=0.5, ribs=(7.6, 10.4, 13.2), rib=(0.2, 0.17), notch=0.45, bore=3.4, tap=4.0, pitch=1.25, hollow=(14.9, 3.2, 1.3),
             cap=dict(thick=4.0, corner=4.4, gap=0.3, roll=1.3, dimple=(6.4, 0.6), lug=10.0)),  # slot 8, bore 6.8 tapped M8, four corner cavities
}
_CAP_PROUD = 1.9  # how far a cap stands out of the collision box [mm]; the rest of it takes the place of metal


@functools.lru_cache(maxsize=None)
def _beam_section(size: int) -> dict:
    """The cross-section of a T-slot extrusion in millimetres: its outline counter-clockwise, which
    points are crisp, the four corner pieces (first point, middle of the outer corner, end), the
    loop around its core, and the corner cavities with the two points where each is cut open."""
    spec = _SECTIONS[size]
    half, opening, cavity, floor = spec["half"], spec["opening"], spec["cavity"], spec["floor"]
    lip = half - spec["lip"]
    slope = spec["web"] / math.sqrt(2.0)  # the flanks of the slot run at 45 degrees along the webs
    cavity_floor, floor_half = cavity + slope, floor - slope
    inner = spec["inner"]
    rise = [(floor, floor_half, inner, 2), (cavity_floor, cavity, inner, 2), (lip, cavity, inner, 3), (lip, opening, inner, 3), (half, opening, spec["tip"], 4)]
    wide, deep = spec["rib"]
    for y in spec["ribs"]:
        rise += [(half, y - wide, 0, 0), (half - deep, y, 0, 0), (half, y + wide, 0, 0)]
    quadrant = rise + [(half, half, spec["corner"], 8)] + [(y, x, r, s) for x, y, r, s in reversed(rise)]
    notch = spec["notch"]
    quadrant += [(notch, floor, 0, 0), (0.0, floor - notch, 0, 0), (-notch, floor, 0, 0)]  # the centring groove of the slot floor
    corners = []
    for turn in range(4):
        cos, sin = round(math.cos(turn * math.pi / 2)), round(math.sin(turn * math.pi / 2))
        corners += [(cos * x - sin * y, sin * x + cos * y, r, s) for x, y, r, s in quadrant]
    points, crisp, spans = _fillet_outline(corners)
    count, last = len(quadrant), 2 * len(rise)
    pieces, core = [], []
    for turn in range(4):
        first_corner, outer_corner, last_corner = spans[turn * count], spans[turn * count + len(rise)], spans[turn * count + last]
        pieces.append((first_corner[1] - 1, outer_corner[0] + 4, last_corner[0] + 1))
        core += list(range(first_corner[0], first_corner[1])) + list(range(last_corner[0], last_corner[1]))
        core += [index for span in spans[turn * count + last + 1 : (turn + 1) * count] for index in range(*span)]
    hollows, marks = [], None
    if spec["hollow"]:
        at, reach, radius = spec["hollow"]
        loop, _, loop_spans = _fillet_outline([(at + reach, at - reach, radius, 4), (at + reach, at + reach, radius, 4), (at - reach, at + reach, radius, 4), (at - reach, at - reach, radius, 4)])
        marks = (loop_spans[1][0] + 2, loop_spans[3][0] + 2)  # on the diagonal: far from the axis, near it
        for turn in range(4):
            cos, sin = round(math.cos(turn * math.pi / 2)), round(math.sin(turn * math.pi / 2))
            hollows.append(np.column_stack([cos * loop[:, 0] - sin * loop[:, 1], sin * loop[:, 0] + cos * loop[:, 1]]))
    return dict(points=points, crisp=crisp, pieces=pieces, core=core, hollows=hollows, marks=marks)


def _shell(rings, material: str) -> Mesh:
    """A round skin through closed outlines ``(outline, z)`` with the same number of points each,
    listed from the bottom up: every vertex is shared, so it is shaded as one curved surface."""
    n = len(rings[0][0])
    vertices = np.concatenate([np.column_stack([np.asarray(outline, dtype=float), np.full(n, z)]) for outline, z in rings])
    faces = []
    for ring in range(len(rings) - 1):
        a, b = ring * n, (ring + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    return Mesh(vertices, np.asarray(faces, dtype=int), material)


def _end_cap(spec: dict, k: float, material: str = "plastic_black") -> _Parts:
    """The push-in plastic cap of a profile, standing on z = 0 (the cut face) with its lugs reaching
    down into the four slots: a rounded square a hair smaller than the profile, its edge rolled
    over, a shallow moulded dimple in the middle."""
    cap = spec["cap"]
    side, corner, thick, roll = 2 * (spec["half"] - cap["gap"]) * k, cap["corner"] * k, cap["thick"] * k, cap["roll"] * k
    seat, bevel = 0.05 * k, 0.2 * k  # a hair off the metal: no two faces in one plane

    def loop(inset: float) -> np.ndarray:
        return rectangle(side - 2 * inset, side - 2 * inset, max(corner - inset, 0.05 * k), 6)

    parts = _Parts()
    parts.mesh(_cap(loop(bevel), seat, material, up=False))
    parts.mesh(_skin(loop(bevel), seat, loop(0.0), seat + bevel, material))
    rings = [(loop(0.0), seat + bevel)]
    for step in range(6):
        angle = 0.5 * math.pi * step / 5
        rings.append((loop(roll * (1.0 - math.cos(angle))), thick - roll + roll * math.sin(angle)))
    parts.mesh(_shell(rings, material))
    dimple, depth = cap["dimple"][0] * k, cap["dimple"][1] * k
    parts.mesh(_ring(_circle(dimple + depth, 40), loop(roll), thick, material, centre=(0.0, 0.0)))
    parts.mesh(lathe([(dimple + depth, thick), (dimple, thick - depth), (0.6 * dimple, thick - depth), (0.6 * dimple - 0.5 * depth, thick - 0.5 * depth), (0.0, thick - 0.5 * depth)], 40, material))
    # the lugs that grip the undercut of each slot, seen through the slot beside the cap
    slack = 0.25
    slope = spec["web"] / math.sqrt(2.0)
    inside, outside = spec["floor"] + slack, spec["half"] - spec["lip"] - slack
    wide, narrow, shoulder = spec["cavity"] - slack, spec["floor"] - slope - 0.41 * slack, spec["cavity"] + slope + 0.41 * slack
    lug = np.array([(inside, -narrow), (shoulder, -wide), (outside, -wide), (outside, wide), (shoulder, wide), (inside, narrow)]) * k
    depth = cap["lug"] * k
    for turn in range(4):
        parts.mesh(extrude(lug, depth + 0.3 * k, material).moved((0.0, 0.0, -depth), (0.0, 0.0, 90.0 * turn)))
    return parts


@model("beam")
def beam(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the catalogue T-slot extrusions: 2020 (slot 6, bore tapped M5), 3030 (slot 8,
    bore tapped M8) and 4040 (slot 8, bore tapped M8, hollow corners), clear anodised, saw-cut to
    length. An end nothing is attached to (``free``) gets the profile's black push-in end cap."""
    geom = build.geoms[0]
    side, length = float(geom.size[0]), float(geom.size[2])
    size = min(_SECTIONS, key=lambda s: abs(s - 1000.0 * side))
    spec, section = _SECTIONS[size], _beam_section(size)
    k = side / size  # metres per millimetre of the section
    anodised, sawn = "extrusion_anodised", "extrusion_sawn"
    capped = {"base": "base" in free, "end": "end" in free}
    proud = min(_CAP_PROUD * MM, _CAP_PROUD * k)
    stand_back = max(spec["cap"]["thick"] * k - proud, 0.0)  # a capped end is cut that much shorter
    low = stand_back if capped["base"] else 0.0
    high = length - (stand_back if capped["end"] else 0.0)
    outline, crisp = section["points"] * k, section["crisp"]
    edge = 0.15 * k  # the deburred edge of the saw cut
    ends = _inset(section["points"], 0.15) * k
    hollows = [loop * k for loop in section["hollows"]]
    hollow_ends = [_inset(loop, -0.15) * k for loop in section["hollows"]]
    parts = _Parts()
    spans = int(np.clip(math.ceil(length / 0.05), 1, 8))  # so a renderer that lights vertices still shades its length
    levels = np.linspace(low + edge, high - edge, spans + 1)
    for z0, z1 in zip(levels[:-1], levels[1:]):
        parts.mesh(_skin(outline, float(z0), outline, float(z1), anodised, crisp))
    parts.mesh(_skin(ends, low, outline, low + edge, sawn, crisp))
    parts.mesh(_skin(outline, high - edge, ends, high, sawn, crisp))
    for loop, loop_end in zip(hollows, hollow_ends):
        parts.mesh(_skin(loop, low + edge, loop, high - edge, anodised, inward=True))
        parts.mesh(_skin(loop_end, low, loop, low + edge, sawn, inward=True))
        parts.mesh(_skin(loop, high - edge, loop_end, high, sawn, inward=True))

    # the centre bore: as extruded along the beam, tapped at every end that is left open
    minor, major, mouth, pitch = spec["bore"] * k, spec["tap"] * k, 0.25 * k, spec["pitch"] * k
    segments = 32
    turns = int(np.clip((0.5 * (high - low) - 2.0 * MM) / pitch, 1, 6))

    def from_end(is_capped: bool) -> list[tuple]:
        """(radius, depth below the cut face) from the mouth inwards."""
        if is_capped:
            return [(minor + mouth, 0.0), (minor, mouth)]
        profile = [(major + mouth, 0.0), (major, mouth)]
        for n in range(turns):
            profile += [(minor, mouth + (n + 0.5) * pitch), (major, mouth + (n + 1.0) * pitch)]
        return profile + [(minor, mouth + (turns + 0.5) * pitch)]

    upper, lower = from_end(capped["end"]), from_end(capped["base"])
    parts.mesh(lathe([(r, high - d) for r, d in upper] + [(r, low + d) for r, d in reversed(lower)], segments, sawn))

    # the cut faces
    marks = section["marks"]
    for z, up, mouth_radius in ((low, False, lower[0][0]), (high, True, upper[0][0])):
        for turn, (first, middle, stop) in enumerate(section["pieces"]):
            if not hollows:
                parts.mesh(_cap(ends[first:stop], z, sawn, up))
                continue
            hole = hollow_ends[turn]

            def backwards(a: int, b: int) -> np.ndarray:  # around the cavity with the metal on the left
                steps = (a - b) % len(hole)
                return hole[[(a - s) % len(hole) for s in range(steps + 1)]]

            parts.mesh(_cap(np.concatenate([ends[first : middle + 1], backwards(marks[0], marks[1])]), z, sawn, up))
            parts.mesh(_cap(np.concatenate([ends[middle:stop], ends[first : first + 1], backwards(marks[1], marks[0])]), z, sawn, up))
        parts.mesh(_ring(_circle(mouth_radius, segments), ends[section["core"]], z, sawn, up, centre=(0.0, 0.0)))

    if capped["end"]:
        parts.extend(_end_cap(spec, k).moved((0.0, 0.0, high)))
    if capped["base"]:
        parts.extend(_end_cap(spec, k).moved(mirror_z=True).moved((0.0, 0.0, low)))
    centre = np.array([geom.pos[0], geom.pos[1], geom.pos[2] - length / 2])
    return {geom.group: [m.moved(centre) for m in parts.meshes()]}
