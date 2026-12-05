"""Motion stages: ``linear_stage`` (a belt-driven linear actuator cut to its travel) and ``turntable``
(a motorised rotary stage).

Both are drawn in millimetres and scaled to metres at the end. The stage is a slotted aluminium
extrusion carrying a profiled guide rail, with a GT2 belt running over the deck, round a motor pulley
at ``end_b`` and a tensioned idler at ``end_a``, and back through a chamber in the extrusion. The
turntable is a low black-anodised housing with a ground steel platter on a crossed-roller bearing.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, cylinder, extrude, lathe, loft, rectangle, triangulate

MATERIALS.setdefault("bore_shadow", ((0.02, 0.02, 0.022, 1.0), 0.05, 0.10, 0.0))  # the bottom of a blind hole
PBR.setdefault("bore_shadow", (0.0, 0.95))
MATERIALS.setdefault("seal_green", ((0.08, 0.42, 0.20, 1.0), 0.35, 0.45, 0.02))  # end caps of a ball carriage
PBR.setdefault("seal_green", (0.0, 0.45))
MATERIALS.setdefault("engraving", ((0.03, 0.03, 0.035, 1.0), 0.10, 0.20, 0.0))  # laser-marked graduations
PBR.setdefault("engraving", (0.0, 0.75))
MATERIALS.setdefault("engraving_white", ((0.93, 0.93, 0.90, 1.0), 0.10, 0.20, 0.0))  # paint-filled marks on black
PBR.setdefault("engraving_white", (0.0, 0.65))
MATERIALS.setdefault("motor_stack", ((0.085, 0.085, 0.095, 1.0), 0.45, 0.55, 0.04))  # painted lamination stack
PBR.setdefault("motor_stack", (0.6, 0.55))

MM = 0.001


# -- helpers ---------------------------------------------------------------------------------------


def _to_x(mesh: Mesh) -> Mesh:
    """Local z becomes x, local x becomes y, local y becomes z (a turn, not a mirror)."""
    return Mesh(mesh.vertices[:, [2, 0, 1]], mesh.faces.copy(), mesh.material)


def _to_y(mesh: Mesh) -> Mesh:
    """Local z becomes y, local x becomes z, local y becomes x."""
    return Mesh(mesh.vertices[:, [1, 2, 0]], mesh.faces.copy(), mesh.material)


def _quads(corners, material: str) -> Mesh:
    """Flat quads, (m, 4, 3) corners counter-clockwise seen from outside."""
    corners = np.asarray(corners, dtype=float).reshape(-1, 4, 3)
    base = 4 * np.arange(len(corners))[:, None]
    faces = np.concatenate([base + np.array([0, 1, 2]), base + np.array([0, 2, 3])])
    return Mesh(corners.reshape(-1, 3), faces.astype(int), material)


def _prism(profile, a: float, b: float, material: str, cap: bool = True, skip=()) -> Mesh:
    """The outline (counter-clockwise, may be concave) from z = a to b; ``skip`` leaves edges open."""
    p = np.asarray(profile, dtype=float)
    n = len(p)
    vertices, faces = [], []
    for i in range(n):
        if i in skip:
            continue
        j, k = (i + 1) % n, len(vertices)
        vertices += [(p[i, 0], p[i, 1], a), (p[j, 0], p[j, 1], a), (p[j, 0], p[j, 1], b), (p[i, 0], p[i, 1], b)]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    if cap:
        triangles = triangulate(p)
        k = len(vertices)
        vertices += [(x, y, a) for x, y in p]
        faces += [(k + t[0], k + t[2], k + t[1]) for t in triangles]
        k = len(vertices)
        vertices += [(x, y, b) for x, y in p]
        faces += [(k + t[0], k + t[1], k + t[2]) for t in triangles]
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)


def _ring_fill(outer, inner) -> list[tuple]:
    """Triangles filling between two counter-clockwise loops, both seen whole from the middle of the
    inner one. Indices: the outer loop first, then the inner."""
    outer, inner = np.asarray(outer, dtype=float), np.asarray(inner, dtype=float)
    centre = inner.mean(axis=0)
    no, ni = len(outer), len(inner)
    ao = np.arctan2(outer[:, 1] - centre[1], outer[:, 0] - centre[0])
    ai = np.arctan2(inner[:, 1] - centre[1], inner[:, 0] - centre[0])
    j0 = int(np.argmin(np.abs((ai - ao[0] + math.pi) % (2 * math.pi) - math.pi)))
    turn_o = [0.0]
    for k in range(1, no + 1):
        turn_o.append(turn_o[-1] + (ao[k % no] - ao[k - 1]) % (2 * math.pi))
    turn_i = [float((ai[j0] - ao[0] + math.pi) % (2 * math.pi) - math.pi)]
    for k in range(1, ni + 1):
        turn_i.append(turn_i[-1] + (ai[(j0 + k) % ni] - ai[(j0 + k - 1) % ni]) % (2 * math.pi))
    triangles, i, j = [], 0, 0
    while i < no or j < ni:
        if j >= ni or (i < no and turn_o[i + 1] <= turn_i[j + 1]):
            triangles.append((i % no, (i + 1) % no, no + (j0 + j) % ni))
            i += 1
        else:
            triangles.append((i % no, no + (j0 + j + 1) % ni, no + (j0 + j) % ni))
            j += 1
    return triangles


def _cuts(low: float, high: float, centres) -> list[float]:
    values = sorted(set(round(float(v), 6) for v in centres))
    return [low] + [(a + b) / 2 for a, b in zip(values[:-1], values[1:])] + [high]


def _holed_rect(x0, x1, y0, y1, holes, material: str, z: float = 0.0, segments: int = 20):
    """A flat face at height z looking up, with round holes ``(x, y, radius)`` cut through it. Returns
    the mesh and its rim (counter-clockwise points) for joining to a border."""
    xs, ys = _cuts(x0, x1, [h[0] for h in holes]), _cuts(y0, y1, [h[1] for h in holes])
    nx, ny = len(xs), len(ys)
    vertices = [(x, y) for y in ys for x in xs]
    triangles = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a, b, c, d = iy * nx + ix, iy * nx + ix + 1, (iy + 1) * nx + ix + 1, (iy + 1) * nx + ix
            inside = [h for h in holes if xs[ix] < h[0] < xs[ix + 1] and ys[iy] < h[1] < ys[iy + 1]]
            if not inside:
                triangles += [(a, b, c), (a, c, d)]
                continue
            cx, cy, r = inside[0]
            if len(inside) > 1 or cx - r <= xs[ix] or cx + r >= xs[ix + 1] or cy - r <= ys[iy] or cy + r >= ys[iy + 1]:
                raise ValueError("holes too close together for one face")
            ring = circle(r, segments) + (cx, cy)
            base = len(vertices)
            vertices += [tuple(q) for q in ring]
            corners = [a, b, c, d]
            for t in _ring_fill(np.array([vertices[k] for k in corners]), ring):
                triangles.append(tuple(corners[k] if k < 4 else base + k - 4 for k in t))
    rim = [(x, ys[0]) for x in xs] + [(xs[-1], y) for y in ys[1:]] + [(x, ys[-1]) for x in xs[-2::-1]] + [(xs[0], y) for y in ys[-2:0:-1]]
    points = np.asarray(vertices, dtype=float)
    return Mesh(np.column_stack([points, np.full(len(points), z)]), np.asarray(triangles, dtype=int), material), np.asarray(rim, dtype=float)


def _hole(radius: float, depth: float, lip: float, segments: int, wall: str, thread: float = 0.0, floor: str = "bore_shadow") -> list[Mesh]:
    """A blind hole going down from z = 0: a chamfered mouth, the wall (threaded if ``thread`` is a
    pitch), and its floor."""
    profile = [(radius + lip, 0.0), (radius, -lip)]
    if thread > 0:
        z = -lip - 0.5 * thread
        while z - thread > -depth:
            profile += [(radius, z), (radius - 0.32 * thread, z - 0.5 * thread)]
            z -= thread
    profile.append((radius, -depth))
    return [lathe(profile, segments, wall), lathe([(radius, -depth), (0.0, -depth)], segments, floor)]


def _cap_screw(d: float, segments: int = 18, material: str = "screw", low: float = 1.0) -> Mesh:
    """The head of a socket cap screw standing on z = 0 with a real hexagon socket."""
    r, h, c = 0.8 * d, d * low, 0.1 * d
    side = lathe([(r, 0.0), (r, h - c), (r - c, h)], segments, material)
    rim, hexagon = circle(r - c, segments), circle(0.5 * d, 6, 15.0)
    sink = min(0.55 * d, 0.7 * h)
    vertices = [(x, y, h) for x, y in rim] + [(x, y, h) for x, y in hexagon]
    faces = list(_ring_fill(rim, hexagon))
    for i in range(6):
        j, k = (i + 1) % 6, len(vertices)
        vertices += [(*hexagon[i], h), (*hexagon[j], h), (*hexagon[j], h - sink), (*hexagon[i], h - sink)]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    k = len(vertices)
    vertices += [(x, y, h - sink) for x, y in hexagon]
    faces += [(k, k + i, k + i + 1) for i in range(1, 5)]
    top = Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)
    return Mesh(np.concatenate([side.vertices, top.vertices]), np.concatenate([side.faces, top.faces + len(side.vertices)]), material)


def _feature_radius(kind: str, d: float) -> float:
    """How wide a feature's mouth is in the face it is cut into."""
    if kind == "cb":
        return 0.8 * d + 0.4 + 0.2
    if kind == "tap":
        return 0.42 * d + 0.1 * d + 0.1
    return 0.5 * d + 0.25


def _feature(kind: str, d: float, parent: str, segments: int = 20) -> list[Mesh]:
    """What is in the hole, with its mouth at z = 0: a counterbored cap screw ("cb"), a tapped hole
    ("tap") or a reamed bore ("bore")."""
    if kind == "cb":
        return _hole(0.8 * d + 0.4, d + 0.35, 0.2, segments, parent) + [_cap_screw(d).moved((0, 0, -d - 0.35))]
    if kind == "tap":
        return _hole(0.42 * d, 1.5 * d, 0.1 * d + 0.1, max(12, segments - 4), "steel_dark", thread=0.18 * d + 0.1)
    return _hole(0.5 * d, 1.2 * d, 0.25, segments, parent)


def _holed_box(x0, x1, y0, y1, z0, z1, features, c: float, material: str) -> list[Mesh]:
    """A chamfered block whose top face carries ``features``: ``(x, y, kind, d)``."""
    holes = [(x, y, _feature_radius(kind, d)) for x, y, kind, d in features]
    top, rim = _holed_rect(x0 + c, x1 - c, y0 + c, y1 - c, holes, material, z1)
    out = [top]
    grown = np.column_stack([np.where(np.isclose(rim[:, 0], x0 + c), x0, np.where(np.isclose(rim[:, 0], x1 - c), x1, rim[:, 0])), np.where(np.isclose(rim[:, 1], y0 + c), y0, np.where(np.isclose(rim[:, 1], y1 - c), y1, rim[:, 1]))])
    n = len(rim)
    band = [[(*grown[i], z1 - c), (*grown[(i + 1) % n], z1 - c), (*rim[(i + 1) % n], z1), (*rim[i], z1)] for i in range(n)]
    out.append(_quads(band, material))
    full = rectangle(x1 - x0, y1 - y0) + ((x0 + x1) / 2, (y0 + y1) / 2)
    small = rectangle(x1 - x0 - 2 * c, y1 - y0 - 2 * c) + ((x0 + x1) / 2, (y0 + y1) / 2)
    out.append(loft([(small, z0), (full, z0 + c), (full, z1 - c)], material))
    for x, y, kind, d in features:
        out += [m.moved((x, y, z1)) for m in _feature(kind, d, material)]
    return out


def _annulus(r0: float, r1: float, z: float, items, material: str, n: int = 96, segments: int = 20) -> Mesh:
    """A flat ring at height z looking up, cut into equal sectors with one hole each: ``items`` is
    ``(angle_deg, hole circle radius, hole radius or None)`` per sector."""
    m = len(items)
    per = n // m
    vertices, triangles = [], []
    for angle, rh, hr in items:
        angles = math.radians(angle) - math.pi / m + (2 * math.pi / m) * np.arange(per + 1) / per
        outer = np.column_stack([r1 * np.cos(angles), r1 * np.sin(angles)])
        inner = np.column_stack([r0 * np.cos(angles[::-1]), r0 * np.sin(angles[::-1])])
        edge = np.concatenate([outer, inner])
        base = len(vertices)
        vertices += edge.tolist()
        if hr is None:
            for i in range(per):
                o0, o1, i0, i1 = base + i, base + i + 1, base + 2 * per + 1 - i, base + 2 * per - i
                triangles += [(i0, o0, o1), (i0, o1, i1)]
        else:
            ring = circle(hr, segments) + (rh * math.cos(math.radians(angle)), rh * math.sin(math.radians(angle)))
            vertices += ring.tolist()
            triangles += [tuple(base + k for k in t) for t in _ring_fill(edge, ring)]
    points = np.asarray(vertices, dtype=float)
    return Mesh(np.column_stack([points, np.full(len(points), z)]), np.asarray(triangles, dtype=int), material)


def _scaled(groups: dict) -> dict:
    return {name: [m.scaled((MM, MM, MM)) for m in meshes if m is not None and len(m.faces)] for name, meshes in groups.items()}


# -- linear stage ----------------------------------------------------------------------------------

BELT_PITCH = 2.0
PULLEY_TEETH = 40
PULLEY_R = PULLEY_TEETH * BELT_PITCH / (2 * math.pi)  # pitch radius


def _slot(w=5.2, c=0.35, t=1.8, cavity=9.0, depth=6.0, b=1.3, chamber=False) -> list[tuple]:
    """A T-slot as (along the face, into the face) points, centred on 0 along the face. With
    ``chamber`` the slot's first wall opens through a neck into the belt's return chamber."""
    points = [(-w / 2 - c, 0.0), (-w / 2, c), (-w / 2, t), (-cavity / 2, t)]
    if chamber:
        s = -cavity / 2
        points += [(s, 2.6), (s - 0.7, 2.6), (s - 0.7, 1.5), (s - 5.9, 1.5), (s - 5.9, 9.6), (s - 0.7, 9.6), (s - 0.7, 3.2), (s, 3.2)]
    points += [(-cavity / 2, depth - b), (-cavity / 2 + b, depth), (cavity / 2 - b, depth), (cavity / 2, depth - b), (cavity / 2, t), (w / 2, t), (w / 2, c), (w / 2 + c, 0.0)]
    return points


def _extrusion_profile(width: float, height: float) -> np.ndarray:
    """The body's section in (y, z), counter-clockwise: slots on top and on both sides, and the
    belt's return chamber low on the +y side."""
    hw, r = width / 2, 1.0
    points = []

    def corner(cy, cz, start):
        for k in range(4):
            a = math.radians(start + 30.0 * k)
            points.append((cy + r * math.cos(a), cz + r * math.sin(a)))

    corner(-hw + r, r, 180.0)
    corner(hw - r, r, 270.0)
    points += [(hw - d, 12.5 + s) for s, d in _slot(chamber=True)]
    corner(hw - r, height - r, 0.0)
    points += [(14.0 - s, height - d) for s, d in _slot()]
    points += [(-14.0 - s, height - d) for s, d in _slot()]
    corner(-hw + r, height - r, 90.0)
    points += [(-hw + d, 12.5 - s) for s, d in _slot()]
    return np.asarray(points, dtype=float)


def _gt2_pulley(material: str = "aluminium", width: float = 7.0, flange: float = 1.0, bore: float = 2.0) -> list[Mesh]:
    """A flanged GT2 pulley about local z, centred on the belt."""
    ro = PULLEY_R - 0.254
    rr = ro - 0.75
    step = 2 * math.pi / PULLEY_TEETH
    outline = [(r * math.cos((k + f) * step), r * math.sin((k + f) * step)) for k in range(PULLEY_TEETH) for f, r in ((0.05, ro), (0.45, ro), (0.58, rr), (0.92, rr))]
    rim = loft([(outline, -width / 2), (outline, width / 2)], material, cap=False)
    fr, h = PULLEY_R + 1.27, width / 2
    cheek = lathe([(rr - 0.5, h), (fr - 0.3, h), (fr, h + 0.3), (fr, h + flange - 0.3), (fr - 0.3, h + flange), (bore, h + flange)], 56, material)
    return [rim, cheek, cheek.mirrored(2)]


def _belt(xi: float, xm: float, zc: float, x_from: float, x_to: float, y0: float, y1: float) -> Mesh:
    """The toothed belt: in at the idler end's chamber mouth, round the idler, along the top to the
    motor pulley, round it and back into the chamber."""
    radius = PULLEY_R
    lengths = [x_from - xi, math.pi * radius, xm - xi, math.pi * radius, xm - x_to]
    ends = np.cumsum(lengths)
    total = float(ends[-1])
    count = int(total // BELT_PITCH) + 1
    s = (BELT_PITCH * np.arange(count)[:, None] + np.array([0.0, 0.7, 1.0, 1.7])[None, :]).ravel()
    s = np.append(s[s < total - 1e-6], total)
    u = np.mod(s, BELT_PITCH)
    tooth = np.where(u < 0.7, 0.0, np.where(u < 1.0, (u - 0.7) / 0.3, np.where(u < 1.7, 1.0, 1.0 - (u - 1.7) / 0.3)))
    p, t = np.zeros((len(s), 2)), np.zeros((len(s), 2))
    for k, value in enumerate(s):
        if value <= ends[0]:
            p[k], t[k] = (x_from - value, zc - radius), (-1.0, 0.0)
        elif value <= ends[1]:
            phi = -math.pi / 2 - (value - ends[0]) / radius
            p[k], t[k] = (xi + radius * math.cos(phi), zc + radius * math.sin(phi)), (math.sin(phi), -math.cos(phi))
        elif value <= ends[2]:
            p[k], t[k] = (xi + value - ends[1], zc + radius), (1.0, 0.0)
        elif value <= ends[3]:
            phi = math.pi / 2 - (value - ends[2]) / radius
            p[k], t[k] = (xm + radius * math.cos(phi), zc + radius * math.sin(phi)), (math.sin(phi), -math.cos(phi))
        else:
            p[k], t[k] = (xm - (value - ends[3]), zc - radius), (-1.0, 0.0)
    inward = np.column_stack([t[:, 1], -t[:, 0]])
    back = p - 0.376 * inward
    face = p + (0.254 + 0.75 * tooth)[:, None] * inward

    def at(points, y):
        return np.column_stack([points[:, 0], np.full(len(points), y), points[:, 1]])

    b0, b1, f0, f1 = at(back, y0), at(back, y1), at(face, y0), at(face, y1)
    quads = np.concatenate([
        np.stack([b0[:-1], b0[1:], b1[1:], b1[:-1]], axis=1),  # the smooth back
        np.stack([f0[:-1], f1[:-1], f1[1:], f0[1:]], axis=1),  # the teeth
        np.stack([b0[:-1], f0[:-1], f0[1:], b0[1:]], axis=1),  # the edge at y0
        np.stack([b1[:-1], b1[1:], f1[1:], f1[:-1]], axis=1),  # the edge at y1
    ])
    return _quads(quads, "belt")


def _stepper(side: float = 20.2, length: float = 25.4, bell: float = 5.6) -> list[Mesh]:
    """A small hybrid stepper about local z: mounting face at z = 0, body behind it, shaft forward."""
    out = [
        box((side, side, bell), chamfer=1.1, material="aluminium", round_segments=3).moved((0, 0, -bell / 2)),
        box((side, side, bell), chamfer=1.1, material="aluminium", round_segments=3).moved((0, 0, -length + bell / 2)),
    ]
    stack = length - 2 * bell
    full, inset = rectangle(side - 0.3, side - 0.3, 2.0), rectangle(side - 0.8, side - 0.8, 2.1)
    count = max(4, round(stack / 0.9))
    pitch = stack / count
    z = -length + bell
    sections = [(inset, z)]
    for _ in range(count):
        sections += [(full, z + 0.18 * pitch), (full, z + 0.82 * pitch), (inset, z + pitch)]
        z += pitch
    out.append(loft(sections, "motor_stack", cap=False))
    reach = side / 2 - 2.6
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append(_cap_screw(2.0, 12, low=0.6).mirrored(2).moved((sx * reach, sy * reach, -length)))
    out.append(lathe([(4.6, 0.0), (4.6, -0.5), (4.2, -0.9), (1.6, -0.9), (1.6, -0.3), (0.0, -0.3)][::-1], 32, "aluminium").moved((0, 0, -length)))
    out.append(cylinder(2.0, 14.0, chamfer=0.3, segments=24, material="steel").moved((0, 0, 6.6)))
    return out


def _header(x: float, y: float, z: float) -> list[Mesh]:
    """A small white board connector standing on z, opening upwards, with its pins."""
    out = [box((7.4, 4.4, 0.8), 0.15, "plastic_white").moved((x, y, z + 0.4))]
    for sy in (-1, 1):
        out.append(box((7.4, 0.7, 2.2), 0.15, "plastic_white").moved((x, y + sy * 1.85, z + 1.8)))
    for sx in (-1, 1):
        out.append(box((0.7, 3.0, 2.2), 0.15, "plastic_white").moved((x + sx * 3.35, y, z + 1.8)))
    for k in range(4):
        out.append(box((0.45, 0.45, 1.7), 0.08, "gold").moved((x - 2.25 + 1.5 * k, y, z + 1.6)))
    return out


def _round_connector(radius: float = 4.0, nut: float = 0.9, reach: float = 1.8) -> list[Mesh]:
    """A panel-mount circular connector about local z, standing on z = 0."""
    out = [extrude(circle(radius + 1.4, 6), nut, "steel", chamfer=0.2)]
    profile = [(radius, nut)]
    z = nut + 0.15
    while z + 0.3 < reach - 0.15:
        profile += [(radius, z), (radius - 0.18, z + 0.15)]
        z += 0.3
    profile += [(radius, reach - 0.15), (radius - 0.15, reach), (radius - 0.75, reach), (radius - 0.9, reach - 0.15), (radius - 0.9, nut * 0.4)]
    out.append(lathe(profile, 32, "steel"))
    out.append(lathe([(radius - 0.9, nut * 0.4), (0.0, nut * 0.4)], 32, "plastic_black"))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        out.append(cylinder(0.32 * radius / 4.0 + 0.1, reach * 0.55, chamfer=0.08, segments=10, material="gold").moved((0.45 * radius * math.cos(a), 0.45 * radius * math.sin(a), nut * 0.4 + reach * 0.27)))
    return out


@model("linear_stage")
def linear_stage(part_type: str, params: dict, build) -> dict:
    geoms = {g.group: g for g in build.geoms}
    length, width, height = (1000.0 * v for v in geoms["rail"].size)
    cl, cw, ct = (1000.0 * v for v in geoms["carriage"].size)
    ccx = 1000.0 * geoms["carriage"].pos[0]
    ctop = 1000.0 * (geoms["carriage"].pos[2] + geoms["carriage"].size[2] / 2)
    xa, xb, hw = -length / 2, length / 2, width / 2
    end, deck = 33.0, height - 5.0  # the end blocks' length, the top of the extrusion
    seat = 28.4  # the guide rail stops this far from each end
    zc = height + 0.5 - PULLEY_R  # pulley axes: the belt's top run sits just above the envelope
    xm, xi = xb - 17.6, xa + 18.4
    belt_y, pulley_y = (11.3, 17.3), 14.3
    dark = "aluminium_dark"
    rail: list[Mesh] = []
    car: list[Mesh] = []

    # the extrusion and the guide rail on it
    rail.append(_to_x(_prism(_extrusion_profile(width, deck), xa + end, xb - end, "aluminium")))
    top = deck + 6.5
    guide = [(-4.2, 0.0), (4.2, 0.0), (4.5, 0.3), (4.5, 3.1), (3.85, 3.75), (3.85, 4.35), (4.5, 5.0), (4.5, 6.1), (4.1, 6.5), (-4.1, 6.5), (-4.5, 6.1), (-4.5, 5.0), (-3.85, 4.35), (-3.85, 3.75), (-4.5, 3.1), (-4.5, 0.3)]
    guide = np.asarray(guide) + (0.0, deck)
    x0, x1 = xa + seat, xb - seat
    rail.append(_to_x(_prism(guide, x0, x1, "steel", skip=(8,))))
    count = int((x1 - x0 - 10.0) // 20.0) + 1
    stations = [(x0 + x1) / 2 + 20.0 * (k - (count - 1) / 2) for k in range(count)]
    face, _ = _holed_rect(x0, x1, -4.1, 4.1, [(x, 0.0, 3.2) for x in stations], "steel", top, 18)
    rail.append(face)
    for x in stations:
        rail += [m.moved((x, 0, top)) for m in _hole(3.0, 3.6, 0.2, 18, "steel")]
        rail.append(_cap_screw(3.0, 14).moved((x, 0, top - 3.6)))

    # the belt, in and out of the extrusion's chamber
    rail.append(_belt(xi, xm, zc, xa + end + 8.0, xb - end - 8.0, *belt_y))

    # motor end (end_b): end plate, tray, the wall the extrusion bolts to, the motor on its web
    plate_holes = [(sy * (hw - 5.0), z, "cb", 3.0) for sy in (-1, 1) for z in (6.0, height - 6.0)]
    rail += [_to_x(m) for m in _holed_box(-hw, hw, 0.0, height, xb - 3.0, xb, plate_holes, 0.5, dark)]
    rail.append(box((end - 3.0, width, 3.0), 0.3, dark).moved((xb - 3.0 - (end - 3.0) / 2, 0, 1.5)))
    rail.append(box((end - seat, hw + 9.0, deck - 3.0), 0.4, dark).moved((xb - (end + seat) / 2, (9.0 - hw) / 2, (deck + 3.0) / 2)))
    rail.append(box((seat - 3.0, 3.0, 24.5), 0.4, dark).moved((xb - (seat + 3.0) / 2, 7.5, 3.0 + 12.25)))
    rail += [_to_y(m).moved((xm, 6.0, zc)) for m in _stepper()]
    rail += _header(xm, 6.0 - 25.4 + 2.8, zc + 10.1)
    rail += [_to_y(m).moved((xm, pulley_y, zc)) for m in _gt2_pulley()]
    rail.append(_to_y(lathe([(0.0, 0.0), (3.6, 0.0), (3.6, 0.5), (3.2, 0.9), (0.0, 0.9)], 24, "steel_dark")).moved((xm, pulley_y + 4.5, zc)))

    # idler end (end_a): end plate with the tensioner screw, the drive electronics block, the idler in its yoke
    plate_holes = [(sy * pulley_y, z, "cb", 3.0) for sy in (-1, 1) for z in (5.0, height - 4.5)] + [(pulley_y, zc, "cb", 4.0)]
    rail += [_to_x(m).mirrored(0) for m in _holed_box(-hw, hw, 0.0, height, xb - 3.0, xb, plate_holes, 0.5, dark)]
    cover = [(xa + 8.0, -15.5, "cb", 2.5), (xa + 8.0, 3.2, "cb", 2.5), (xa + 23.5, -15.5, "cb", 2.5), (xa + 23.5, 3.2, "cb", 2.5)]
    rail += _holed_box(xa + 3.0, xa + end, -hw, 7.6, 0.0, deck, cover, 0.5, dark)
    rail.append(box((end - 3.0, hw - 7.6, 3.0), 0.3, dark).moved((xa + 3.0 + (end - 3.0) / 2, (hw + 7.6) / 2, 1.5)))
    rail += [_to_y(m).moved((xi, pulley_y, zc)) for m in _gt2_pulley("steel")]
    for y in (pulley_y - 5.4, pulley_y + 5.4):
        rail.append(box((23.0, 1.4, 9.0), 0.5, "aluminium").moved((xa + 3.4 + 11.5, y, zc)))
    rail.append(_to_y(cylinder(2.5, 13.0, chamfer=0.3, segments=24, material="steel")).moved((xi, pulley_y, zc)))
    rail.append(_to_y(lathe([(0.0, 0.0), (3.4, 0.0), (3.4, 0.4), (2.6, 1.0), (0.0, 1.0)], 24, "screw")).moved((xi, pulley_y + 6.1, zc)))
    rail.append(_to_y(lathe([(0.0, 0.0), (3.4, 0.0), (3.4, 0.4), (2.6, 1.0), (0.0, 1.0)], 24, "screw")).mirrored(1).moved((xi, pulley_y - 6.1, zc)))
    rail += [_to_y(m).mirrored(1).moved((xa + 18.0, -hw, 12.5)) for m in _round_connector()]
    rail.append(box((9.0, 0.12, 5.0), 0.0, "label").moved((xa + 9.5, -hw - 0.06, 19.5)))
    for k in range(3):
        rail.append(box((6.5 - 1.5 * k, 0.1, 0.6), 0.0, "engraving").moved((xa + 9.5 - 0.75 * k, -hw - 0.17, 20.9 - 1.3 * k)))

    # home sensor: a slotted optical switch in the top slot; the carriage's flag passes through it
    sx, sy = xa + 41.0, -15.2
    rail.append(box((6.5, 8.4, 2.5), 0.3, "plastic_black").moved((sx, sy, deck + 1.25)))
    for y in (sy - 3.0, sy + 3.0):
        rail.append(box((6.5, 2.4, 4.2), 0.3, "plastic_black").moved((sx, y, deck + 2.4 + 2.1)))
    rail.append(box((1.2, 5.0, 1.6), 0.15, "plastic_white").moved((sx - 3.85, sy, deck + 1.0)))
    for k in range(3):
        rail.append(box((1.4, 0.4, 0.4), 0.05, "gold").moved((sx - 4.6, sy - 1.3 + 1.3 * k, deck + 1.0)))

    # the carriage: plate, ball carriage, belt clamp, flag
    z0, radius, c, margin = ctop - 6.0, 3.0, 0.5, 3.6
    outer, inner = rectangle(cl, cw, radius, 5), rectangle(cl - 2 * c, cw - 2 * c, radius - c, 5)
    car.append(loft([(inner, z0), (outer, z0 + c), (outer, ctop - c), (inner, ctop)], "aluminium", smooth=True, cap=False))
    bx, by = cl / 2 - 10.0, cw / 2 - 10.0
    features = [(sx_ * bx, sy_ * by, "tap", 4.0) for sx_ in (-1, 1) for sy_ in (-1, 1)]
    features += [(sx_ * 6.5, sy_ * 7.5, "cb", 3.0) for sx_ in (-1, 1) for sy_ in (-1, 1)]
    features += [(sx_ * 6.5, by, "cb", 3.0) for sx_ in (-1, 1)] + [(sx_ * 6.5, -by, "tap", 3.0) for sx_ in (-1, 1)]
    features += [(sx_ * bx, 0.0, "tap", 3.0) for sx_ in (-1, 1)] + [(0.0, 0.0, "bore", 4.0)]
    holes = [(x, y, _feature_radius(kind, d)) for x, y, kind, d in features]
    face, rim = _holed_rect(-cl / 2 + margin, cl / 2 - margin, -cw / 2 + margin, cw / 2 - margin, holes, "aluminium", ctop)
    car.append(face)
    fill = _ring_fill(inner, rim)
    car.append(Mesh(np.column_stack([np.concatenate([inner, rim]), np.full(len(inner) + len(rim), ctop)]), np.asarray(fill, dtype=int), "aluminium"))
    under = triangulate(inner)
    car.append(Mesh(np.column_stack([inner, np.full(len(inner), z0)]), under[:, ::-1].copy(), "aluminium"))
    for x, y, kind, d in features:
        car += [m.moved((x, y, ctop)) for m in _feature(kind, d, "aluminium")]
    low = height - 1.8
    block = np.array([(-10, low + 0.3), (-9.7, low), (-5.2, low), (-4.9, low + 0.3), (-4.9, top + 0.5), (4.9, top + 0.5), (4.9, low + 0.3), (5.2, low), (9.7, low), (10, low + 0.3), (10, z0 - 0.4), (9.6, z0), (-9.6, z0), (-10, z0 - 0.4)])
    car.append(_to_x(_prism(block, -8.5, 8.5, "steel")))
    cap_profile = block * (0.97, 1.0) - (0.0, 0.25)
    cap_profile[:, 1] = np.maximum(cap_profile[:, 1], low)
    for side in (-1, 1):
        car.append(_to_x(_prism(cap_profile, min(side * 8.5, side * 11.0), max(side * 8.5, side * 11.0), "seal_green")))
        car.append(_to_x(cylinder(1.3, 1.2, chamfer=0.2, segments=12, material="brass")).moved((side * 11.5, 0.0, z0 - 2.0)))
    clamp = np.array([(10.9, low), (18.7, low), (19.0, low + 0.3), (19.0, low + 1.0), (10.9, low + 1.0), (10.9, height + 1.3), (19.0, height + 1.3), (19.0, z0), (10.5, z0), (10.5, low + 0.4)])
    car.append(_to_x(_prism(clamp, -11.0, 11.0, dark)))
    car.append(box((8.0, 0.8, z0 - low - 0.1), 0.2, "steel").moved((1.0, sy, (z0 + low + 0.1) / 2)))
    car.append(box((8.0, 5.0, 0.8), 0.2, "steel").moved((1.0, sy + 2.1, z0 - 0.4 + 0.0)))
    car = [m.moved((ccx, 0, 0)) for m in car]
    return _scaled({"rail": rail, "carriage": car})


# -- turntable -------------------------------------------------------------------------------------


@model("turntable")
def turntable(part_type: str, params: dict, build) -> dict:
    geoms = {g.group: g for g in build.geoms}
    radius = 1000.0 * geoms["case"].size[0]
    split = 1000.0 * geoms["case"].size[1]
    top = split + 1000.0 * geoms["top"].size[1]
    n, dark = 96, "aluminium_dark"
    case: list[Mesh] = []
    plat: list[Mesh] = []

    # housing: base, a seam, the body with its connector flat, a shadow groove and the bearing ring
    seam, neck, lip = 9.6, split - 5.1, split - 1.0
    case.append(lathe([(0.0, 0.0), (radius - 0.6, 0.0), (radius, 0.6), (radius, seam - 0.3), (radius - 0.3, seam), (radius - 0.7, seam), (radius - 0.7, seam + 0.8), (radius - 12.0, seam + 0.8)], n, dark))
    flat = radius - 3.0
    outline = circle(radius, n)
    outline[:, 0] = np.maximum(outline[:, 0], -flat)
    case.append(loft([(outline, seam + 0.8), (outline, neck)], dark, smooth=True))
    case.append(lathe([(radius - 12.0, neck), (radius - 1.0, neck), (radius - 1.0, neck + 0.8), (radius - 0.4, neck + 0.8), (radius, neck + 1.2), (radius, lip - 0.4), (radius - 0.4, lip), (radius - 3.5, lip)], n, dark))
    case.append(lathe([(radius - 3.5, lip), (radius - 3.5, lip + 0.6), (10.0, lip + 0.6)], n, "steel"))
    case.append(lathe([(10.0, lip + 0.6), (10.0, 0.6)], 48, dark))
    case.append(lathe([(10.0, 0.6), (0.0, 0.6)], 48, "bore_shadow"))

    # the connector plate on the flat: four screws, a circular connector, the rating label
    mid = (seam + 0.8 + neck) / 2
    face = -flat - 0.8
    case.append(box((0.8, 31.0, 13.0), 0.25, dark).moved((-flat - 0.4, 0.0, mid)))
    for y in (-13.0, 13.0):
        for z in (mid - 4.4, mid + 4.4):
            case.append(_to_x(_cap_screw(2.0, 12, low=0.6)).mirrored(0).moved((face, y, z)))
    case += [_to_x(m).mirrored(0).moved((face, -4.5, mid)) for m in _round_connector(5.2, 1.2, 2.9)]
    case.append(box((0.12, 9.0, 6.5), 0.0, "label").moved((face - 0.06, 6.5, mid)))
    for k in range(3):
        case.append(box((0.1, 6.5 - 1.6 * k, 0.6), 0.0, "engraving").moved((face - 0.17, 6.5 + 0.8 * k, mid + 1.7 - 1.7 * k)))

    # the fixed index and its vernier lines on the bearing ring
    for k in range(-5, 6):
        tall = 2.2 if k == 0 else 1.2
        case.append(box((0.12, 0.3, tall), 0.0, "engraving_white").moved((radius, 0.0, lip - 0.55 - tall / 2)).moved((0, 0, 0), (0, 0, 2.0 * k)))

    # the platter: ground steel, bevelled rim with the scale, hole circles, centring recess and bore
    bevel = radius - 2.4
    plat.append(lathe([(10.0, split), (radius - 0.5, split), (radius, split + 0.5), (radius, top - 1.4), (bevel, top)], n, "steel"))
    plat.append(lathe([(15.0, top), (15.0, top - 1.0), (10.5, top - 1.0), (10.0, top - 1.5), (10.0, split)], n, "steel"))
    rings = [
        (46.0, bevel, [(45.0 * k, 51.6, "cb" if k % 2 == 0 else "tap", 4.0) for k in range(8)]),
        (28.0, 46.0, [(22.5 + 45.0 * k, 37.0, "tap", 5.0) for k in range(8)]),
        (15.0, 28.0, [(45.0 * k, 21.5, "tap" if k % 2 == 0 else None, 3.0) for k in range(8)]),
    ]
    for r0, r1, items in rings:
        plat.append(_annulus(r0, r1, top, [(a, rh, None if kind is None else _feature_radius(kind, d)) for a, rh, kind, d in items], "steel", n))
        for a, rh, kind, d in items:
            if kind is not None:
                x, y = rh * math.cos(math.radians(a)), rh * math.sin(math.radians(a))
                plat += [m.moved((x, y, top)) for m in _feature(kind, d, "steel")]
    slope = math.degrees(math.atan2(1.4, 2.4))
    run = math.hypot(2.4, 1.4)
    for k in range(180):
        long = 2.1 if k % 15 == 0 else (1.6 if k % 5 == 0 else 1.05)
        along = 0.3 + long / 2
        tick = box((long, 0.32 if k % 5 == 0 else 0.26, 0.12), 0.0, "engraving")
        plat.append(tick.moved((radius - 2.4 * along / run, 0.0, top - 1.4 + 1.4 * along / run), (0, slope, 0)).moved((0, 0, 0), (0, 0, 2.0 * k)))
    return _scaled({"case": case, "top": plat})
