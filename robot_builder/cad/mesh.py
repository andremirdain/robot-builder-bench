"""A small solid-modelling toolkit for what the kit's parts look like (numpy only).

Everything returns a ``Mesh``: triangles in metres, wound counter-clockwise seen from outside, with
a material name from ``MATERIALS``. Shapes are built about the origin and then ``moved``. Edges
that should look sharp do not share vertices; surfaces that should look round do, so the renderer
shades a cylinder smoothly and a machined edge crisply.

    from robot_builder.cad.mesh import box, cylinder, tube, lathe, extrude, loft, sphere, bolt, merge

    body = box((0.04, 0.03, 0.05), chamfer=0.002, material="plastic_black").moved((0, 0, 0.025))
    horn = cylinder(0.012, 0.004, chamfer=0.0005, material="steel").moved((0, 0, 0.052))
    screws = [bolt(0.003, material="screw").moved((0.008 * c, 0.008 * s, 0.054)) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]

These are pictures only. What collides and what has mass stays the simple shapes in ``kit.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# name: (rgba, specular, shininess, reflectance)
MATERIALS = {
    "aluminium": ((0.80, 0.82, 0.85, 1.0), 0.75, 0.80, 0.10),  # clear anodised extrusion and plate
    "aluminium_dark": ((0.16, 0.17, 0.19, 1.0), 0.70, 0.75, 0.08),  # black anodised
    "steel": ((0.62, 0.64, 0.67, 1.0), 0.90, 0.90, 0.18),  # ground steel: shafts, rails, horns
    "steel_dark": ((0.22, 0.23, 0.25, 1.0), 0.80, 0.85, 0.10),  # black oxide: screws, set collars
    "screw": ((0.12, 0.12, 0.13, 1.0), 0.80, 0.85, 0.10),
    "brass": ((0.78, 0.62, 0.28, 1.0), 0.85, 0.85, 0.15),
    "plastic_black": ((0.07, 0.07, 0.08, 1.0), 0.35, 0.45, 0.02),  # servo and motor housings
    "plastic_grey": ((0.42, 0.44, 0.47, 1.0), 0.30, 0.40, 0.02),
    "plastic_white": ((0.90, 0.90, 0.88, 1.0), 0.30, 0.40, 0.02),
    "plastic_red": ((0.78, 0.12, 0.10, 1.0), 0.35, 0.45, 0.02),
    "plastic_blue": ((0.10, 0.32, 0.72, 1.0), 0.35, 0.45, 0.02),
    "rubber": ((0.05, 0.05, 0.05, 1.0), 0.08, 0.10, 0.0),
    "rubber_blue": ((0.16, 0.45, 0.75, 1.0), 0.10, 0.15, 0.0),  # silicone cups and pads
    "belt": ((0.03, 0.03, 0.03, 1.0), 0.05, 0.10, 0.0),
    "pla": ((0.95, 0.52, 0.12, 1.0), 0.25, 0.30, 0.0),  # printed parts, rigid
    "tpu": ((0.18, 0.52, 0.85, 1.0), 0.15, 0.20, 0.0),  # printed parts, rubbery
    "pcb": ((0.05, 0.38, 0.20, 1.0), 0.40, 0.50, 0.03),
    "gold": ((0.85, 0.68, 0.25, 1.0), 0.90, 0.90, 0.15),  # pads and connector pins
    "glass": ((0.10, 0.14, 0.20, 0.85), 1.00, 1.00, 0.35),  # lenses
    "display": ((0.05, 0.25, 0.22, 1.0), 0.80, 0.90, 0.10),
    "label": ((0.93, 0.93, 0.90, 1.0), 0.10, 0.20, 0.0),
    "accent": ((0.90, 0.38, 0.08, 1.0), 0.40, 0.50, 0.03),  # the kit's orange: rings, tabs, marks
}

# The same materials for a path tracer: (metallic, roughness). A module that adds a material adds it
# to both tables: MATERIALS.setdefault(name, (rgba, specular, shininess, reflectance)) and
# PBR.setdefault(name, (metallic, roughness)).
PBR = {
    "aluminium": (1.0, 0.38), "aluminium_dark": (1.0, 0.42), "steel": (1.0, 0.22), "steel_dark": (1.0, 0.45), "screw": (1.0, 0.40),
    "brass": (1.0, 0.28), "plastic_black": (0.0, 0.45), "plastic_grey": (0.0, 0.50), "plastic_white": (0.0, 0.45), "plastic_red": (0.0, 0.40),
    "plastic_blue": (0.0, 0.40), "rubber": (0.0, 0.85), "rubber_blue": (0.0, 0.70), "belt": (0.0, 0.90), "pla": (0.0, 0.55), "tpu": (0.0, 0.65),
    "pcb": (0.0, 0.35), "gold": (1.0, 0.25), "glass": (0.0, 0.05), "display": (0.0, 0.15), "label": (0.0, 0.70), "accent": (0.0, 0.40),
}


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3) indices
    material: str = "aluminium"

    def moved(self, pos=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0)) -> "Mesh":
        """Turned by intrinsic x-y-z Euler angles in degrees (as a ``GeomSpec``), then shifted."""
        ax, ay, az = (math.radians(float(a)) for a in euler)
        rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        return Mesh(self.vertices @ (rx @ ry @ rz).T + np.asarray(pos, dtype=float), self.faces.copy(), self.material)

    def painted(self, material: str) -> "Mesh":
        return Mesh(self.vertices, self.faces, material)

    def mirrored(self, axis: int = 1) -> "Mesh":
        """Reflected through the plane where coordinate ``axis`` is zero (0 = x, 1 = y, 2 = z)."""
        vertices = self.vertices.copy()
        vertices[:, axis] *= -1.0
        return Mesh(vertices, self.faces[:, ::-1].copy(), self.material)

    def scaled(self, factors) -> "Mesh":
        return Mesh(self.vertices * np.asarray(factors, dtype=float), self.faces.copy(), self.material)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


def merge(meshes) -> list[Mesh]:
    """One mesh per material, in order of first appearance."""
    by_material: dict[str, list[Mesh]] = {}
    for mesh in meshes:
        if mesh is not None and len(mesh.faces):
            by_material.setdefault(mesh.material, []).append(mesh)
    out = []
    for material, group in by_material.items():
        offset, vertices, faces = 0, [], []
        for mesh in group:
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + offset)
            offset += len(mesh.vertices)
        out.append(Mesh(np.concatenate(vertices), np.concatenate(faces), material))
    return out


# -- polygons --------------------------------------------------------------------------------------


def _area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def triangulate(polygon) -> np.ndarray:
    """Ear clipping of a simple polygon given counter-clockwise; (n - 2, 3) indices into it."""
    points = np.asarray(polygon, dtype=float)
    order = list(range(len(points)))
    triangles = []

    def cross(o, a, b) -> float:
        return float((points[a][0] - points[o][0]) * (points[b][1] - points[o][1]) - (points[a][1] - points[o][1]) * (points[b][0] - points[o][0]))

    def inside(p, a, b, c) -> bool:
        return cross(a, b, p) >= -1e-14 and cross(b, c, p) >= -1e-14 and cross(c, a, p) >= -1e-14

    guard = 0
    while len(order) > 3 and guard < 10 * len(points) ** 2:
        guard += 1
        clipped = False
        for i in range(len(order)):
            a, b, c = order[i - 1], order[i], order[(i + 1) % len(order)]
            if cross(a, b, c) <= 1e-16:
                continue  # reflex or flat corner
            if any(inside(p, a, b, c) for p in order if p not in (a, b, c)):
                continue
            triangles.append((a, b, c))
            del order[i]
            clipped = True
            break
        if not clipped:  # numerically stuck (collinear points): drop the flattest corner
            flattest = min(range(len(order)), key=lambda i: abs(cross(order[i - 1], order[i], order[(i + 1) % len(order)])))
            del order[flattest]
    if len(order) == 3:
        triangles.append(tuple(order))
    return np.asarray(triangles, dtype=int).reshape(-1, 3)


def circle(radius: float, segments: int = 32, start_deg: float = 0.0) -> np.ndarray:
    angles = math.radians(start_deg) + 2 * math.pi * np.arange(segments) / segments
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


def rectangle(x: float, y: float, corner: float = 0.0, round_segments: int = 0) -> np.ndarray:
    """Outline of an x by y rectangle about the origin, counter-clockwise. ``corner`` cuts the
    corners off (a chamfer), or rounds them when ``round_segments`` > 0."""
    hx, hy = x / 2, y / 2
    corner = min(corner, 0.49 * min(x, y))
    if corner <= 0:
        return np.array([[hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
    points = []
    for cx, cy, start in ((hx - corner, -hy + corner, -90.0), (hx - corner, hy - corner, 0.0), (-hx + corner, hy - corner, 90.0), (-hx + corner, -hy + corner, 180.0)):
        steps = max(1, round_segments)
        for k in range(steps + 1):
            angle = math.radians(start + 90.0 * k / steps)
            points.append([cx + corner * math.cos(angle), cy + corner * math.sin(angle)])
    return np.asarray(points)


# -- solids ----------------------------------------------------------------------------------------


def loft(sections, material: str = "aluminium", smooth: bool = False, cap: bool = True) -> Mesh:
    """Skin through outlines stacked along Z. ``sections`` is a list of ``(outline, z)`` with every
    outline an (n, 2) polygon, counter-clockwise, all with the same n, listed from low z to high.
    ``smooth`` shares vertices around each outline (round things); otherwise every facet is flat."""
    sections = [(np.asarray(outline, dtype=float), float(z)) for outline, z in sections]
    n = len(sections[0][0])
    vertices, faces = [], []
    for (lower, z0), (upper, z1) in zip(sections[:-1], sections[1:]):
        if smooth:
            base = sum(len(v) for v in vertices)
            vertices.append(np.column_stack([lower, np.full(n, z0)]))
            vertices.append(np.column_stack([upper, np.full(n, z1)]))
            for i in range(n):
                j = (i + 1) % n
                faces += [(base + i, base + j, base + n + j), (base + i, base + n + j, base + n + i)]
        else:
            for i in range(n):
                j = (i + 1) % n
                base = sum(len(v) for v in vertices)
                vertices.append(np.array([[*lower[i], z0], [*lower[j], z0], [*upper[j], z1], [*upper[i], z1]]))
                faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    if cap:
        for outline, z, flip in ((sections[0][0], sections[0][1], True), (sections[-1][0], sections[-1][1], False)):
            if abs(_area(outline)) < 1e-12:
                continue
            base = sum(len(v) for v in vertices)
            vertices.append(np.column_stack([outline, np.full(n, z)]))
            for a, b, c in triangulate(outline):
                faces.append((base + a, base + c, base + b) if flip else (base + a, base + b, base + c))
    return Mesh(np.concatenate(vertices), np.asarray(faces, dtype=int), material)


def extrude(outline, height: float, material: str = "aluminium", chamfer: float = 0.0, smooth: bool = False) -> Mesh:
    """A prism: the outline (counter-clockwise, may be concave) from z = 0 to ``height``. ``chamfer``
    bevels the top and bottom edges of a convex outline by shrinking it towards its centroid."""
    outline = np.asarray(outline, dtype=float)
    if chamfer <= 0:
        return loft([(outline, 0.0), (outline, height)], material, smooth)
    centre = outline.mean(axis=0)
    reach = np.linalg.norm(outline - centre, axis=1, keepdims=True)
    inner = centre + (outline - centre) * np.clip(1.0 - chamfer / np.maximum(reach, 1e-9), 0.0, 1.0)
    return loft([(inner, 0.0), (outline, chamfer), (outline, height - chamfer), (inner, height)], material, smooth)


def box(size, chamfer: float = 0.0, material: str = "aluminium", round_segments: int = 0) -> Mesh:
    """A box of full extents ``size`` centred on the origin. ``chamfer`` bevels all twelve edges;
    with ``round_segments`` > 0 the four vertical edges are rounded instead of cut."""
    x, y, z = (float(v) for v in size)
    chamfer = min(chamfer, 0.45 * min(x, y, z))
    if chamfer <= 0:
        return loft([(rectangle(x, y), -z / 2), (rectangle(x, y), z / 2)], material)
    outer = rectangle(x, y, chamfer, round_segments)
    inner = rectangle(x - 2 * chamfer, y - 2 * chamfer, 1e-6 if round_segments == 0 else chamfer * 1e-3, round_segments)
    return loft([(inner, -z / 2), (outer, -z / 2 + chamfer), (outer, z / 2 - chamfer), (inner, z / 2)], material, smooth=round_segments > 0)


def lathe(profile, segments: int = 32, material: str = "steel") -> Mesh:
    """Turn a profile about Z. ``profile`` is a list of ``(radius, z)`` running from the bottom of
    the part up its outside to the top, e.g. ``[(0, 0), (r, 0), (r, h), (0, h)]`` for a cylinder; a
    hollow part comes back down its bore, ``[(ri, 0), (ro, 0), (ro, h), (ri, h), (ri, 0)]``. Each
    step of the profile is one band, smooth around and crisp where bands meet."""
    points = [(max(float(r), 0.0), float(z)) for r, z in profile]
    angles = 2 * math.pi * np.arange(segments) / segments
    cos, sin = np.cos(angles), np.sin(angles)
    vertices, faces = [], []
    for (r0, z0), (r1, z1) in zip(points[:-1], points[1:]):
        if r0 < 1e-9 and r1 < 1e-9:
            continue
        base = sum(len(v) for v in vertices)
        vertices.append(np.column_stack([r0 * cos, r0 * sin, np.full(segments, z0)]))
        vertices.append(np.column_stack([r1 * cos, r1 * sin, np.full(segments, z1)]))
        for i in range(segments):
            j = (i + 1) % segments
            if r0 >= 1e-9:
                faces.append((base + i, base + j, base + segments + j))
            if r1 >= 1e-9:
                faces.append((base + i, base + segments + j, base + segments + i))
    return Mesh(np.concatenate(vertices), np.asarray(faces, dtype=int), material)


def cylinder(radius: float, length: float, chamfer: float = 0.0, segments: int = 32, material: str = "steel") -> Mesh:
    """Along Z, centred on the origin, with both rims bevelled by ``chamfer``."""
    h, c = length / 2, min(chamfer, 0.45 * min(radius, length))
    if c <= 0:
        return lathe([(0, -h), (radius, -h), (radius, h), (0, h)], segments, material)
    return lathe([(0, -h), (radius - c, -h), (radius, -h + c), (radius, h - c), (radius - c, h), (0, h)], segments, material)


def tube(outer: float, inner: float, length: float, chamfer: float = 0.0, segments: int = 32, material: str = "steel") -> Mesh:
    """A ring or sleeve along Z, centred on the origin."""
    h, c = length / 2, min(chamfer, 0.45 * min(outer - inner, length))
    if c <= 0:
        return lathe([(inner, -h), (outer, -h), (outer, h), (inner, h), (inner, -h)], segments, material)
    return lathe([(inner, -h), (outer - c, -h), (outer, -h + c), (outer, h - c), (outer - c, h), (inner, h), (inner, -h)], segments, material)


def frustum(bottom: float, top: float, length: float, segments: int = 32, material: str = "steel") -> Mesh:
    """A cone or truncated cone along Z, centred on the origin."""
    return lathe([(0, -length / 2), (bottom, -length / 2), (top, length / 2), (0, length / 2)], segments, material)


def sphere(radius: float, segments: int = 24, material: str = "steel") -> Mesh:
    rings = max(6, segments // 2)
    angles = 2 * math.pi * np.arange(segments) / segments
    vertices = [np.array([[0.0, 0.0, -radius]])]
    for k in range(1, rings):
        polar = -math.pi / 2 + math.pi * k / rings
        vertices.append(np.column_stack([radius * math.cos(polar) * np.cos(angles), radius * math.cos(polar) * np.sin(angles), np.full(segments, radius * math.sin(polar))]))
    vertices.append(np.array([[0.0, 0.0, radius]]))
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((0, 1 + j, 1 + i))
        for k in range(rings - 2):
            a, b = 1 + k * segments, 1 + (k + 1) * segments
            faces += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
        last = 1 + (rings - 2) * segments
        faces.append((last + i, last + j, last + segments))
    return Mesh(np.concatenate(vertices), np.asarray(faces, dtype=int), material)


def capsule(radius: float, length: float, segments: int = 24, material: str = "steel") -> Mesh:
    """Along Z, ``length`` between the centres of its round ends."""
    steps = 6
    profile = [(0.0, -length / 2 - radius)]
    profile += [(radius * math.cos(a), -length / 2 + radius * math.sin(a)) for a in np.linspace(-math.pi / 2, 0, steps + 1)[1:]]
    profile += [(radius * math.cos(a), length / 2 + radius * math.sin(a)) for a in np.linspace(0, math.pi / 2, steps + 1)[:-1]]
    profile += [(0.0, length / 2 + radius)]
    return lathe(profile, segments, material)


def bolt(diameter: float = 0.003, material: str = "screw", segments: int = 12) -> Mesh:
    """The head of a socket cap screw standing on z = 0, head up, with its hex socket shown as a
    recess. ``diameter`` is the thread size; the head is 1.6 times as wide and as tall as the thread."""
    r, h = 0.8 * diameter, diameter
    return lathe([(0, 0), (r, 0), (r, h * 0.85), (r * 0.9, h), (r * 0.55, h), (r * 0.5, h * 0.45), (0, h * 0.45)], segments, material)


def bolts(points, diameter: float = 0.003, z: float = 0.0, material: str = "screw") -> list[Mesh]:
    """Screw heads standing at each (x, y) on the plane z."""
    return [bolt(diameter, material).moved((float(x), float(y), z)) for x, y in points]


def ring_points(radius: float, count: int, start_deg: float = 0.0) -> list[tuple]:
    return [(radius * math.cos(math.radians(start_deg + 360.0 * k / count)), radius * math.sin(math.radians(start_deg + 360.0 * k / count))) for k in range(count)]


def triangle_count(meshes) -> int:
    return int(sum(len(mesh.faces) for mesh in meshes))
