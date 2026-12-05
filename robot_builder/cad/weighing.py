"""Weighing hardware: the in-line load cell and the bench balance.

``load_cell`` is a miniature stainless S-beam cell (the kind sold as "S-beam junior"): one machined
block with two flexure slots ending in relief bores, the gauge cavity potted with black epoxy, an
M4 thread in each load face, a laser-marked rating on one end and the cable bushing on the other.
Its lower half is the ``base`` group and its upper half the ``out`` group.

``scale`` is a compact laboratory balance: a two-shell moulded housing with drafted walls and a
parting groove, a wedge front carrying the membrane panel (recessed LCD, raised keys), a level vial,
four levelling feet, a rear connector bay, and a brushed stainless pan on its pan support.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, cylinder, extrude, lathe, triangulate, tube

MM = 0.001

for _name, _look, _pbr in (
    ("stainless_brushed", ((0.76, 0.77, 0.78, 1.0), 0.85, 0.75, 0.14), (1.0, 0.30)),  # the weighing pan
    ("loadcell_body", ((0.68, 0.69, 0.71, 1.0), 0.75, 0.65, 0.10), (1.0, 0.40)),  # bead-blasted 17-4 PH
    ("loadcell_mark", ((0.17, 0.17, 0.18, 1.0), 0.15, 0.25, 0.0), (0.5, 0.65)),  # laser annealing marks
    ("loadcell_potting", ((0.06, 0.06, 0.07, 1.0), 0.60, 0.70, 0.04), (0.0, 0.25)),  # black epoxy
    ("scale_shell", ((0.83, 0.84, 0.83, 1.0), 0.25, 0.35, 0.02), (0.0, 0.55)),  # light grey ABS
    ("scale_base", ((0.36, 0.38, 0.41, 1.0), 0.25, 0.35, 0.02), (0.0, 0.55)),  # darker lower shell
    ("scale_overlay", ((0.12, 0.15, 0.20, 1.0), 0.35, 0.45, 0.03), (0.0, 0.40)),  # membrane panel
    ("scale_key", ((0.78, 0.81, 0.85, 1.0), 0.30, 0.40, 0.02), (0.0, 0.45)),
    ("scale_key_tare", ((0.12, 0.40, 0.74, 1.0), 0.30, 0.40, 0.02), (0.0, 0.45)),
    ("scale_legend", ((0.95, 0.95, 0.93, 1.0), 0.10, 0.20, 0.0), (0.0, 0.60)),
    ("scale_ink", ((0.07, 0.08, 0.09, 1.0), 0.10, 0.20, 0.0), (0.0, 0.60)),
    ("scale_lcd", ((0.70, 0.79, 0.72, 1.0), 0.70, 0.85, 0.06), (0.0, 0.18)),  # backlit glass
    ("scale_segment", ((0.06, 0.08, 0.07, 1.0), 0.30, 0.50, 0.0), (0.0, 0.30)),
    ("scale_fluid", ((0.80, 0.86, 0.22, 1.0), 0.70, 0.85, 0.06), (0.0, 0.12)),  # level vial spirit
    ("scale_bubble", ((0.95, 0.97, 0.80, 1.0), 0.90, 0.95, 0.10), (0.0, 0.08)),
    ("scale_glass", ((0.90, 0.95, 0.95, 0.22), 1.00, 1.00, 0.30), (0.0, 0.03)),
    ("scale_chrome", ((0.82, 0.83, 0.85, 1.0), 1.00, 1.00, 0.35), (1.0, 0.08)),
):
    MATERIALS.setdefault(_name, _look)
    PBR.setdefault(_name, _pbr)


# -- helpers ---------------------------------------------------------------------------------------


def _clean(vertices, faces, material) -> Mesh:
    """A mesh without its zero-area triangles."""
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    if len(faces):
        a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13]
    return Mesh(vertices, faces, material)


def _frame(mesh: Mesh, origin, xaxis, yaxis) -> Mesh:
    """The mesh with its local x and y along ``xaxis`` and ``yaxis`` (z along their cross product)."""
    x = np.asarray(xaxis, dtype=float)
    x = x / np.linalg.norm(x)
    y = np.asarray(yaxis, dtype=float)
    y = y - x * float(x @ y)
    y = y / np.linalg.norm(y)
    return Mesh(mesh.vertices @ np.stack([x, y, np.cross(x, y)]) + np.asarray(origin, dtype=float), mesh.faces.copy(), mesh.material)


def _rrect(x0, x1, y0, y1, r, segs=8, front=(), back=()) -> np.ndarray:
    """A rounded rectangle, counter-clockwise from the start of its front (y0) edge, with extra
    points on the front edge (ascending x) and on the back edge (descending x)."""
    r = max(min(r, 0.499 * (x1 - x0), 0.499 * (y1 - y0)), 1e-6)
    points = [(x0 + r, y0)] + [(x, y0) for x in front]
    for cx, cy, start in ((x1 - r, y0 + r, -90.0), (x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, 90.0), (x0 + r, y0 + r, 180.0)):
        for k in range(segs + 1):
            if start == 180.0 and k == segs:
                continue
            a = math.radians(start + 90.0 * k / segs)
            points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        if start == 0.0:
            points += [(x, y1) for x in back]
    return np.asarray(points, dtype=float)


def _at(outline, z) -> np.ndarray:
    outline = np.asarray(outline, dtype=float)
    return np.column_stack([outline, np.full(len(outline), float(z))])


def _fan(ring, material, up=True) -> Mesh:
    ring = np.asarray(ring, dtype=float)
    n = len(ring)
    vertices = np.vstack([ring, ring.mean(axis=0)])
    faces = [(n, i, (i + 1) % n) if up else (n, (i + 1) % n, i) for i in range(n)]
    return _clean(vertices, faces, material)


def _skin(rings, material, crisp=(), skip=(), bottom=False, top=False, facet=False) -> list[Mesh]:
    """Quads between consecutive closed rings of 3D points (all the same length). Rings that run
    counter-clockwise seen from above and are listed going up face outward. Shading is smooth
    except across the rings named in ``crisp``; ``skip`` leaves out (band, edge) quads."""
    rings = [np.asarray(r, dtype=float) for r in rings]
    n, crisp, skip = len(rings[0]), set(crisp), set(skip)
    vertices, blocks, offset = [], [], 0
    for k, ring in enumerate(rings):
        vertices.append(ring)
        below = above = offset
        offset += n
        if k in crisp and 0 < k < len(rings) - 1:
            vertices.append(ring)
            above = offset
            offset += n
        blocks.append((below, above))
    faces = []
    for k in range(len(rings) - 1):
        lo, hi = blocks[k][1], blocks[k + 1][0]
        for i in range(n):
            if (k, i) in skip:
                continue
            j = (i + 1) % n
            faces += [(lo + i, lo + j, hi + j), (lo + i, hi + j, hi + i)]
    vertices, faces = np.concatenate(vertices), np.asarray(faces, dtype=int).reshape(-1, 3)
    if facet:
        vertices, faces = vertices[faces].reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3)
    out = [_clean(vertices, faces, material)]
    if bottom:
        out.append(_fan(rings[0], material, up=False))
    if top:
        out.append(_fan(rings[-1], material, up=True))
    return out


def _annulus(outer, inner, material, z=0.0) -> Mesh:
    """The flat region between two counter-clockwise convex loops (the inner one inside the outer),
    facing +z. Stitched from their closest pair of points along the shorter diagonal, never along
    one that would cut across the inner loop."""
    outer, inner = np.asarray(outer, dtype=float), np.asarray(inner, dtype=float)
    n, m = len(outer), len(inner)
    reach = outer[:, None, :] - inner[None, :, :]
    gaps = np.linalg.norm(reach, axis=2)
    arriving, leaving = inner - np.roll(inner, 1, axis=0), np.roll(inner, -1, axis=0) - inner
    # an outer point sees an inner corner when it lies outside one of the two edges meeting there
    sees = (arriving[None, :, 0] * reach[:, :, 1] - arriving[None, :, 1] * reach[:, :, 0] < -1e-13) | (leaving[None, :, 0] * reach[:, :, 1] - leaving[None, :, 1] * reach[:, :, 0] < -1e-13)
    i0, j0 = np.unravel_index(int(np.argmin(np.where(sees, gaps, np.inf))), gaps.shape)
    i, j, faces = 0, 0, []
    while i < n or j < m:
        a, a1, b, b1 = (i0 + i) % n, (i0 + i + 1) % n, (j0 + j) % m, (j0 + j + 1) % m
        turn_outer = i < n and (j >= m or not sees[a, b1] or (sees[a1, b] and gaps[a1, b] <= gaps[a, b1]))
        if turn_outer:
            faces.append((a, a1, n + b))
            i += 1
        else:
            faces.append((n + b, a, n + b1))
            j += 1
    return _clean(_at(np.vstack([outer, inner]), z), faces, material)


def _bore(radius, depth, material, thread=0.0, pitch=0.0005, chamfer=0.0002, segs=32) -> Mesh:
    """The inside of a blind hole opening at z = 0 and running down, with its countersink, thread
    crests (rings, not a helix) and drill point. Its mouth has radius ``radius + chamfer``."""
    profile = [(radius + chamfer, 0.0), (radius, -chamfer)]
    z = -chamfer - 0.5 * pitch
    while thread > 0 and z - pitch > -depth:
        profile += [(radius + thread, z - 0.5 * pitch), (radius, z - pitch)]
        z -= pitch
    profile += [(radius, -depth), (0.0, -depth - 0.35 * radius)]
    return lathe(profile, segs, material)


_TRIANGLES: dict = {}


def _triangles(outline) -> np.ndarray:
    key = np.round(np.asarray(outline, dtype=float) * 1e7).astype(np.int64).tobytes()
    if key not in _TRIANGLES:
        _TRIANGLES[key] = triangulate(outline)
    return _TRIANGLES[key]


def _inset(outline, distance) -> np.ndarray:
    """Each edge i (from point i to i + 1) of a counter-clockwise outline moved ``distance[i]``
    into the solid."""
    outline = np.asarray(outline, dtype=float)
    edge = np.roll(outline, -1, axis=0) - outline
    edge = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-12)
    inward = np.column_stack([-edge[:, 1], edge[:, 0]])
    out = np.empty_like(outline)
    for i in range(len(outline)):
        n1, n2, d1, d2 = inward[i - 1], inward[i], distance[i - 1], distance[i]
        if abs(n1[0] * n2[1] - n1[1] * n2[0]) < 0.25:
            mean = n1 + n2
            mean = mean / max(np.linalg.norm(mean), 1e-9)
            out[i] = outline[i] + mean * 0.5 * (d1 + d2) / max(float(mean @ n1), 0.5)
        else:
            out[i] = outline[i] + np.linalg.solve(np.array([n1, n2]), np.array([d1, d2]))
    return out


def _prism(outline, tags, depth, chamfer, material) -> list[Mesh]:
    """A (possibly concave) outline in the local xy plane extruded from z = -depth/2 to depth/2 with
    its two rims chamfered. ``tags[i]`` says what edge i gets: "wall" a side face; "port" its
    chamfers only (the caller supplies the face); "open" nothing (the solid goes on there)."""
    outline = np.asarray(outline, dtype=float)
    n, h = len(outline), depth / 2
    distance = [0.0 if tag == "open" else chamfer for tag in tags]
    small = _inset(outline, distance) if chamfer > 0 else outline
    edge = np.roll(outline, -1, axis=0) - outline
    edge = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-12)
    turn = np.array([float(edge[i - 1] @ edge[i]) for i in range(n)])

    def strip(lower, upper, wanted):
        vertices, faces, ids = [], [], {}

        def vertex(i, edge_index):
            smooth = turn[i] > math.cos(math.radians(32.0)) and (i - 1) % n in wanted and i in wanted
            key = i if smooth else (i, edge_index)
            if key not in ids:
                ids[key] = len(vertices)
                vertices.extend([lower[i], upper[i]])
            return ids[key]

        for i in sorted(wanted):
            a, b = vertex(i, i), vertex((i + 1) % n, i)
            faces += [(a, b, b + 1), (a, b + 1, a + 1)]
        return _clean(vertices, faces, material) if faces else None

    out = [strip(_at(outline, -h + chamfer), _at(outline, h - chamfer), {i for i in range(n) if tags[i] == "wall"})]
    if chamfer > 0:
        rim = {i for i in range(n) if tags[i] != "open"}
        out += [strip(_at(small, -h), _at(outline, -h + chamfer), rim), strip(_at(outline, h - chamfer), _at(small, h), rim)]
    cap = _triangles(small)
    out += [_clean(_at(small, h), cap, material), _clean(_at(small, -h), cap[:, ::-1], material)]
    return [m for m in out if m is not None]


# A stroke font on a 4 x 6 grid: laser marks, key legends, rating labels.
_O = [(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]
_P = [(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]
_BOWL = [(4, 3), (3, 4), (1, 4), (0, 3), (0, 1), (1, 0), (3, 0), (4, 1)]
_GLYPHS = {
    "A": [[(0, 0), (0, 4), (2, 6), (4, 4), (4, 0)], [(0, 2.5), (4, 2.5)]],
    "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)], [(3, 3), (4, 2), (4, 1), (3, 0), (0, 0)]],
    "C": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    "D": [[(0, 0), (0, 6), (2.5, 6), (4, 4.5), (4, 1.5), (2.5, 0), (0, 0)]],
    "E": [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)]],
    "F": [[(4, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]],
    "G": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 3), (2, 3)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "I": [[(2, 0), (2, 6)], [(1, 0), (3, 0)], [(1, 6), (3, 6)]],
    "J": [[(4, 6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "K": [[(0, 0), (0, 6)], [(4, 6), (0, 2.5)], [(1.5, 3.6), (4, 0)]],
    "L": [[(0, 6), (0, 0), (4, 0)]],
    "M": [[(0, 0), (0, 6), (2, 3), (4, 6), (4, 0)]],
    "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    "O": [_O],
    "P": [_P],
    "Q": [_O, [(2.5, 1.5), (4, 0)]],
    "R": [_P, [(2, 3), (4, 0)]],
    "S": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3), (3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "T": [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    "U": [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]],
    "V": [[(0, 6), (2, 0), (4, 6)]],
    "W": [[(0, 6), (1, 0), (2, 4), (3, 0), (4, 6)]],
    "X": [[(0, 0), (4, 6)], [(0, 6), (4, 0)]],
    "Y": [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]],
    "Z": [[(0, 6), (4, 6), (0, 0), (4, 0)]],
    "0": [_O],
    "1": [[(1, 5), (2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (0, 0), (4, 0)]],
    "3": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1.5, 3)], [(3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "6": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.5), (3, 3.5), (0, 3.5)]],
    "7": [[(0, 6), (4, 6), (1.5, 0)]],
    "8": [[(1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1, 3), (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3)]],
    "9": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3.5), (1, 2.5), (4, 2.5)]],
    "g": [[(4, 4), (4, -1), (3, -2), (1, -2)], _BOWL],
    "d": [[(4, 6), (4, 0)], _BOWL],
    "m": [[(0, 0), (0, 4)], [(0, 3), (1, 4), (2, 3), (2, 0)], [(2, 3), (3, 4), (4, 3), (4, 0)]],
    "/": [[(0.5, 0), (3.5, 6)]],
    "-": [[(0.5, 3), (3.5, 3)]],
    "=": [[(0.5, 2), (3.5, 2)], [(0.5, 4), (3.5, 4)]],
    ".": [[(0.6, 0.1), (0.6, 0.1)]],
    " ": [],
}
_WIDTH = {".": 1.2, " ": 2.2}


def _text(string, height, material, thick=0.0001, weight=0.13) -> Mesh:
    """Stroked text lying on the local xy plane (z from 0 to ``thick``), centred on the origin."""
    scale, pen, segments = height / 6.0, 0.0, []
    for char in string:
        for line in _GLYPHS.get(char, _GLYPHS.get(char.upper(), [])):
            for p, q in zip(line[:-1], line[1:]) if len(line) > 1 else ():
                segments.append(((pen + p[0], p[1]), (pen + q[0], q[1])))
        pen += _WIDTH.get(char, 4.0) + 1.7
    width, half = (pen - 1.7) * scale, 0.5 * weight * height
    vertices, faces = [], []
    for p, q in segments:
        p, q = np.array(p) * scale - (width / 2, height / 2), np.array(q) * scale - (width / 2, height / 2)
        along = q - p
        along = along / np.linalg.norm(along) if np.linalg.norm(along) > 1e-9 else np.array([1.0, 0.0])
        side = np.array([-along[1], along[0]]) * half
        p, q = p - along * half, q + along * half
        base = len(vertices)
        corners = [p - side, q - side, q + side, p + side]
        vertices += [(c[0], c[1], 0.0) for c in corners] + [(c[0], c[1], thick) for c in corners]
        faces += [(base + 4, base + 5, base + 6), (base + 4, base + 6, base + 7)]
        for i in range(4):
            j = (i + 1) % 4
            faces += [(base + i, base + j, base + 4 + j), (base + i, base + 4 + j, base + 4 + i)]
    return _clean(vertices, faces, material)


_SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def _seven_segment(string, height, pitch, material, thick=0.0001, slant=0.10) -> list[Mesh]:
    """Seven-segment digits, right-aligned so that the last digit ends at x = 0, centred on y = 0."""
    width, t = 0.52 * height, 0.125 * height
    gap, out, x = 0.18 * t, [], -width / 2
    lh, lv = width - t - gap, height / 2 - t / 2 - gap
    places = {"a": (0, height / 2 - t / 2, 0), "g": (0, 0, 0), "d": (0, -height / 2 + t / 2, 0), "f": (-width / 2 + t / 2, height / 4 - t / 4, 1), "b": (width / 2 - t / 2, height / 4 - t / 4, 1), "e": (-width / 2 + t / 2, -height / 4 + t / 4, 1), "c": (width / 2 - t / 2, -height / 4 + t / 4, 1)}
    for char in reversed(string):
        if char == ".":
            dot = circle(0.6 * t, 12) + (x + width / 2 + 0.5 * (pitch - width) - slant * height / 2, -height / 2 + 0.6 * t)
            out.append(extrude(dot, thick, material))
            continue
        for name in _SEGMENTS.get(char, ""):
            cx, cy, upright = places[name]
            length = lv if upright else lh
            bar = np.array([(-length / 2, 0), (-length / 2 + t / 2, -t / 2), (length / 2 - t / 2, -t / 2), (length / 2, 0), (length / 2 - t / 2, t / 2), (-length / 2 + t / 2, t / 2)])
            if upright:
                bar = np.column_stack([-bar[:, 1], bar[:, 0]])
            bar = bar + (cx, cy)
            bar[:, 0] += x + slant * bar[:, 1]
            out.append(extrude(bar, thick, material))
        x -= pitch
    return out


def _geom(build, group):
    return next(g for g in build.geoms if g.group == group)


# -- load cell -------------------------------------------------------------------------------------


@model("load_cell")
def load_cell(part_type: str, params: dict, build) -> dict:
    lower, upper = _geom(build, "base"), _geom(build, "out")
    ports = {port.name: port for port in build.ports}
    hx, depth = lower.size[0] / 2, lower.size[1]
    z0, z1 = float(ports["base"].pos[2]), float(ports["out"].pos[2])
    split = lower.pos[2] + lower.size[2] / 2
    half = split - z0  # the height of one half of the S
    body, mark = "loadcell_body", "loadcell_mark"

    # One half of the S, in (x, height above its load face): the load arm, the flexure slot that
    # opens on +x and ends in a relief bore, and half of the gauge cavity on the split line.
    fillet, edge, chamfer = 0.5 * MM, 0.22 * MM, 0.25 * MM
    slot, slot_width = 0.43 * half, 0.17 * half
    relief_x, relief = -0.27 * 2 * hx, 0.215 * half
    cavity = 0.285 * half
    points, tags = [(-hx + fillet, 0.0)], ["port"]

    def add(x, z, tag="wall"):
        points.append((x, z))
        tags.append(tag)

    for k in range(5):
        a = math.radians(-90.0 + 22.5 * k)
        add(hx - fillet + fillet * math.cos(a), fillet + fillet * math.sin(a))
    add(hx, slot - edge)
    add(hx - edge, slot)
    opening = math.asin(slot_width / 2 / relief)
    for a in np.linspace(-opening, -(2 * math.pi - opening), 44):
        add(relief_x + relief * math.cos(a), slot + slot_width / 2 + relief * math.sin(a))
    add(hx - edge, slot + slot_width)
    add(hx, slot + slot_width + edge)
    add(hx, half, "open")
    for a in np.linspace(0.0, -math.pi, 29):
        add(cavity * math.cos(a), half + cavity * math.sin(a))
    tags[-1] = "open"
    add(-hx, half)
    for k in range(4):
        a = math.radians(180.0 + 22.5 * k)
        add(-hx + fillet + fillet * math.cos(a), fillet + fillet * math.sin(a))

    upright = ((0.0, 0.0, z0), (1, 0, 0), (0, 0, 1))  # local x, y, z -> world x, z, -y
    lower_half = [_frame(m, *upright) for m in _prism(points, tags, depth, chamfer, body)]
    # the potted gauge cavity: black epoxy a little below the machined face
    arc = [((cavity + 0.05 * MM) * math.cos(a), half + (cavity + 0.05 * MM) * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 29)]
    lower_half += [_frame(m, *upright) for m in _prism(arc, ["wall"] * 28 + ["open"], depth - 1.0 * MM, 0.0, "loadcell_potting")]
    # the load face with its M4 thread
    thread, countersink = 0.235 * half, 0.4 * MM
    face = _annulus(np.array([(-hx + fillet, -depth / 2 + chamfer), (hx - fillet, -depth / 2 + chamfer), (hx - fillet, depth / 2 - chamfer), (-hx + fillet, depth / 2 - chamfer)]), circle(thread + countersink, 40), body)
    hole = _bore(thread, 0.34 * half, body, thread=0.25 * MM, pitch=0.6 * MM, chamfer=countersink, segs=40)
    lower_half += [_frame(m, (0, 0, z0), (1, 0, 0), (0, -1, 0)) for m in (face, hole)]
    upper_half = [_frame(m, (0, 0, z0 + z1), (-1, 0, 0), (0, 1, 0)) for m in lower_half]

    # the cable bushing on the solid -x end of the lower half: a hex collar and a rubber boot, plugged
    gland = [extrude(circle(2.1 * MM, 6), 0.9 * MM, body, chamfer=0.15 * MM)]
    boot, bore = 1.55 * MM, 0.8 * MM
    gland.append(lathe([(boot, 0.85 * MM), (boot, 1.5 * MM), (boot - 0.12 * MM, 1.75 * MM), (boot - 0.4 * MM, 1.9 * MM), (bore + 0.12 * MM, 1.9 * MM), (bore, 1.78 * MM), (bore, 1.0 * MM), (0.0, 1.0 * MM)], 32, "rubber"))
    lower_half += [_frame(m, (-hx, 0, z0 + 0.5 * half), (0, -1, 0), (0, 0, 1)) for m in gland]

    # the laser-marked rating on the solid +x end of the upper half
    rating = getattr(getattr(build, "sensor", None), "params", {}) or {}
    on_end = lambda m, y, z: _frame(m, (hx, y, z), (0, 1, 0), (0, 0, 1))  # noqa: E731
    top = z1 - split
    upper_half += [
        on_end(_text(f"{rating.get('range_n', 50.0):g} N", 0.30 * top, mark, thick=0.1 * MM, weight=0.15), -0.12 * depth, split + 0.64 * top),
        on_end(_text("2.0 mV/V", 0.135 * top, mark, thick=0.1 * MM), -0.12 * depth, split + 0.33 * top),
        on_end(_text("SN 2407183", 0.135 * top, mark, thick=0.1 * MM), -0.12 * depth, split + 0.14 * top),
        on_end(box((0.60 * depth, 0.12 * MM, 0.12 * MM), material=mark).moved((0, 0, 0.04 * MM)), -0.12 * depth, split + 0.445 * top),
    ]
    # the tension / compression arrow beside it
    arrow_x, tip = 0.33 * depth, 0.55 * MM
    for sign in (1.0, -1.0):
        head = np.array([(-tip, 0.0), (tip, 0.0), (0.0, 1.6 * tip)]) * (1.0, sign)
        head = head[::-1] if sign < 0 else head
        upper_half.append(on_end(extrude(head + (0.0, sign * 0.23 * top), 0.12 * MM, mark).moved((0, 0, -0.02 * MM)), arrow_x, split + 0.5 * top))
    upper_half.append(on_end(box((0.16 * MM, 0.46 * top, 0.12 * MM), material=mark).moved((0, 0, 0.04 * MM)), arrow_x, split + 0.5 * top))
    return {"base": lower_half, "out": upper_half}


# -- balance ---------------------------------------------------------------------------------------


@model("scale")
def scale(part_type: str, params: dict, build) -> dict:
    housing, pan = _geom(build, "housing"), _geom(build, "pan")
    hx, hy = housing.size[0] / 2, housing.size[1] / 2
    top = housing.pos[2] + housing.size[2] / 2  # the top face of the housing
    floor = housing.pos[2] - housing.size[2] / 2
    pan_half, pan_top, pan_low = pan.size[0] / 2, pan.pos[2] + pan.size[2] / 2, pan.pos[2] - pan.size[2] / 2
    sensor = getattr(getattr(build, "sensor", None), "params", {}) or {}
    shell, base = "scale_shell", "scale_base"
    parts: dict[str, list] = {"housing": [], "pan": []}
    add = parts["housing"].extend

    # ---- the two shells: sections through a rounded rectangle whose front edge follows the wedge
    corner, segs = 9.0 * MM, 14
    under = floor + 3.0 * MM  # the underside stands on the feet
    part0, part1, groove = under + 2.2 * MM, under + 2.7 * MM, 0.5 * MM  # the parting groove
    draft, d0 = math.tan(math.radians(2.5)), 0.3 * MM
    r_top = 2.0 * MM
    z_fillet = top - r_top
    d_fillet = d0 + (z_fillet - part1) * draft
    alpha = math.radians(52.0)  # the wedge, from horizontal
    front0 = -hy - 0.3 * MM
    z_v, z_s0, z_s1 = part1 + 0.6 * MM, part1 + 1.7 * MM, z_fillet

    def inset(z):
        if z <= z_fillet:
            return d0 + (z - part1) * draft
        return d_fillet + r_top * (1.0 - math.cos(math.asin(min((z - z_fillet) / r_top, 1.0))))

    rho1 = (z_s0 - z_v) / math.cos(alpha)
    y_wall = front0 + inset(z_v)
    y_s0 = y_wall + rho1 * (1.0 - math.sin(alpha))
    y_s1 = y_s0 + (z_s1 - z_s0) / math.tan(alpha)
    rho2 = (top - z_s1) / (1.0 - math.cos(alpha))

    def front(z):
        if z <= z_v:
            return front0 + inset(z)
        if z <= z_s0:
            return y_wall + rho1 * (1.0 - math.cos(math.asin(min((z - z_v) / rho1, 1.0))))
        if z <= z_s1:
            return y_s0 + (z - z_s0) / math.tan(alpha)
        return y_s1 + rho2 * (math.sin(alpha) - math.sin(math.acos(min(math.cos(alpha) + (z - z_s1) / rho2, 1.0))))

    panel_half = hx - corner - 4.0 * MM  # the membrane panel cell on the wedge
    bay = (22.0 * MM, 58.0 * MM)  # the connector bay on the back wall, in the back panel's own u
    xs_front, xs_back = (-panel_half, panel_half), (-bay[0], -bay[1])

    def ring(z, d, y_front=None):
        outline = _rrect(-hx + d, hx - d, front0 + d if y_front is None else y_front, hy - d, corner - d, segs, xs_front, xs_back)
        return _at(outline, z)

    r_low = 1.2 * MM
    d_low = d0 + (part0 - under - r_low) * draft
    lower = [ring(under + r_low * (1 - math.cos(a)), d_low + r_low * (1 - math.sin(a))) for a in np.linspace(0, math.pi / 2, 6)]
    lower += [ring(part0, d0), ring(part0, d0 + groove), ring(part1, d0 + groove)]
    add(_skin(lower, base, crisp=(6, 7), bottom=True))

    knots = [z_v] + [z_v + rho1 * math.sin(a) for a in np.linspace(0, math.pi / 2 - alpha, 4)[1:]]
    slope_band = len(knots) + 1  # the band from z_s0 to z_s1, counting the two groove rings below
    knots += [z_fillet + r_top * math.sin(a) for a in np.linspace(0, math.pi / 2, 9)]
    upper = [ring(part1, d0 + groove), ring(part1, d0)] + [ring(z, inset(z), front(z)) for z in knots]
    back_edge = len(xs_front) + 2 * segs + 2 + 1
    add(_skin(upper, shell, crisp=(1,), skip={(slope_band, 1), (slope_band, back_edge)}))

    # ---- the top face, pierced for the level vial
    vial = (-hx + 20.0 * MM, hy - 8.8 * MM)
    vial_bore = 3.4 * MM
    patch = circle(vial_bore + 1.5 * MM, 12) + vial  # hidden under the vial's flange
    add([_annulus(upper[-1][:, :2], patch, shell, top), _annulus(patch, circle(vial_bore + 0.25 * MM, 36) + vial, shell, top)])
    flange = vial_bore + 1.6 * MM
    level = [
        lathe([(flange, 0.0), (flange, 0.3 * MM), (flange - 0.2 * MM, 0.5 * MM), (vial_bore + 0.2 * MM, 0.5 * MM), (vial_bore, 0.35 * MM), (vial_bore, -0.7 * MM)], 48, "scale_chrome"),
        lathe([(vial_bore + 0.1 * MM, -0.6 * MM), (0.0, -0.6 * MM)], 48, "scale_fluid"),
        lathe([(1.25 * MM, -0.59 * MM), (1.0 * MM, -0.48 * MM), (0.55 * MM, -0.43 * MM), (0.0, -0.42 * MM)], 32, "scale_bubble").moved((0.25 * MM, 0.15 * MM, 0)),
        tube(2.05 * MM, 1.85 * MM, 0.06 * MM, segments=40, material="scale_ink").moved((0, 0, -0.56 * MM)),
        lathe([(vial_bore, -0.36 * MM)] + [(vial_bore * math.cos(a), (-0.36 + 0.3 * math.sin(a)) * MM) for a in np.linspace(0, math.pi / 2, 7)[1:]], 48, "scale_glass"),
    ]
    add([m.moved((vial[0], vial[1], top)) for m in level])

    # ---- the pan support's spill collar on the top face
    collar = 0.14 * 2 * pan_half
    add([lathe([(collar, 0.0), (collar, 1.2 * MM), (collar - 0.3 * MM, 1.5 * MM), (collar - 2.2 * MM, 1.5 * MM), (collar - 2.5 * MM, 1.2 * MM), (collar - 2.5 * MM, 0.0)], 64, shell).moved((0, 0, top))])

    # ---- the membrane panel on the wedge, in its own frame (u along x, v up the slope)
    length = math.hypot(y_s1 - y_s0, z_s1 - z_s0)
    wedge = ((0.0, (y_s0 + y_s1) / 2, (z_s0 + z_s1) / 2), (1, 0, 0), (0, y_s1 - y_s0, z_s1 - z_s0))
    panel: list[Mesh] = []
    cell = np.array([(-panel_half, -length / 2), (panel_half, -length / 2), (panel_half, length / 2), (-panel_half, length / 2)])
    margin, sunk = 0.9 * MM, -0.25 * MM
    sheet = _rrect(-panel_half + margin, panel_half - margin, -length / 2 + margin, length / 2 - margin, 1.8 * MM, 6)
    panel.append(_annulus(cell, sheet, shell))
    panel += _skin([_at(sheet, 0.0), _at(sheet, sunk)], shell)
    window = (-41.0 * MM, 13.0 * MM, -0.36 * length, 0.36 * length)
    opening = _rrect(*window, 1.0 * MM, 5)
    panel.append(_annulus(sheet, opening, "scale_overlay", sunk))
    bezel, deep = 0.6 * MM, -1.5 * MM
    glass = _rrect(window[0] + bezel, window[1] - bezel, window[2] + bezel, window[3] - bezel, 0.4 * MM, 5)
    panel += _skin([_at(opening, sunk), _at(glass, sunk - bezel), _at(glass, deep)], "plastic_black", crisp=(1,))
    panel.append(_fan(_at(glass, deep), "scale_lcd"))
    decimals = max(0, int(round(-math.log10(sensor.get("resolution_g", 0.01)))))
    digit = 0.50 * length
    reading = _seven_segment(f"{0:.{decimals}f}", digit, 0.72 * digit, "scale_segment")
    panel += [m.moved((window[1] - 9.5 * MM, 0.0, deep - 0.02 * MM)) for m in reading]
    panel.append(_text("g", 0.25 * length, "scale_segment", weight=0.17).moved((window[1] - 5.2 * MM, -0.035 * length, deep)))
    panel.append(tube(0.9 * MM, 0.55 * MM, 0.1 * MM, segments=20, material="scale_segment").moved((window[0] + 4.0 * MM, -0.2 * length, deep + 0.03 * MM)))
    # raised keys with their legends
    key_w, key_h, key_up = 13.5 * MM, 0.54 * length, 0.3 * MM
    for index, (legend, colour, ink) in enumerate((("ON/OFF", "scale_key", "scale_ink"), ("MODE", "scale_key", "scale_ink"), ("TARE", "scale_key_tare", "scale_legend"))):
        u = window[1] + 4.5 * MM + key_w / 2 + index * (key_w + 2.0 * MM)

        def key(shrink, w, u=u):
            return _at(_rrect(u - key_w / 2 + shrink, u + key_w / 2 - shrink, -key_h / 2 + shrink, key_h / 2 - shrink, 2.0 * MM - shrink, 5), w)

        panel += _skin([key(0.0, sunk), key(0.0, key_up - 0.25 * MM), key(0.07 * MM, key_up - 0.1 * MM), key(0.2 * MM, key_up - 0.02 * MM), key(0.4 * MM, key_up)], colour, crisp=(1,), top=True)
        panel.append(_text(legend, 1.5 * MM, ink, thick=0.08 * MM, weight=0.15).moved((u, 0.0, key_up)))
    # the capacity print left of the window
    left = (-panel_half + margin + window[0]) / 2
    panel.append(_text(f"MAX {sensor.get('range_g', 2000.0):g} g", 1.7 * MM, "scale_legend", thick=0.1 * MM).moved((left, 0.15 * length, sunk)))
    panel.append(_text(f"d = {sensor.get('resolution_g', 0.01):g} g", 1.7 * MM, "scale_legend", thick=0.1 * MM).moved((left, -0.12 * length, sunk)))
    add([_frame(m, *wedge) for m in panel])

    # ---- the connector bay and the rating plate on the back wall (u to the right seen from behind)
    yb0, yb1 = hy - inset(z_s0), hy - inset(z_s1)
    tall = math.hypot(yb1 - yb0, z_s1 - z_s0)
    back = ((0.0, (yb0 + yb1) / 2, (z_s0 + z_s1) / 2), (-1, 0, 0), (0, yb1 - yb0, z_s1 - z_s0))
    rear: list[Mesh] = []
    cell = np.array([(bay[0], -tall / 2), (bay[1], -tall / 2), (bay[1], tall / 2), (bay[0], tall / 2)])
    recess = _rrect(bay[0] + 1.2 * MM, bay[1] - 1.2 * MM, -tall / 2 + 1.6 * MM, tall / 2 - 1.6 * MM, 1.5 * MM, 6)
    well = -2.2 * MM
    rear.append(_annulus(cell, recess, shell))
    rear += _skin([_at(recess, 0.0), _at(recess, well)], shell)
    rear.append(_fan(_at(recess, well), "plastic_black"))
    jack = bay[0] + 8.0 * MM  # the DC barrel jack
    rear.append(lathe([(3.4 * MM, 0.0), (3.4 * MM, 1.3 * MM), (3.2 * MM, 1.5 * MM), (2.75 * MM, 1.5 * MM), (2.65 * MM, 1.4 * MM), (2.65 * MM, 0.1 * MM), (0.0, 0.1 * MM)], 40, "plastic_black").moved((jack, 0, well)))
    rear.append(lathe([(0.0, 0.0), (1.0 * MM, 0.0), (1.0 * MM, 1.1 * MM), (0.7 * MM, 1.4 * MM), (0.0, 1.4 * MM)], 20, "steel").moved((jack, 0, well + 0.1 * MM)))
    usb = bay[0] + 24.0 * MM  # the USB-B socket: a steel shell around a white tongue
    shell_out = np.array([(-4.3, -3.9), (4.3, -3.9), (4.3, 2.6), (3.0, 3.9), (-3.0, 3.9), (-4.3, 2.6)]) * MM
    shell_in = np.array([(-3.9, -3.5), (3.9, -3.5), (3.9, 2.4), (2.8, 3.5), (-2.8, 3.5), (-3.9, 2.4)]) * MM
    rear.append(_annulus(shell_out, shell_in, "steel", 1.6 * MM).moved((usb, 0, well)))
    rear += [m.moved((usb, 0, well)) for m in _skin([_at(shell_out, 0.0), _at(shell_out, 1.6 * MM)], "steel", facet=True)]
    rear += [m.moved((usb, 0, well)) for m in _skin([_at(shell_in, 1.6 * MM), _at(shell_in, 0.1 * MM)], "steel", facet=True)]
    rear.append(_fan(_at(shell_in, 0.1 * MM), "plastic_black").moved((usb, 0, well)))
    rear.append(box((5.4 * MM, 2.9 * MM, 1.2 * MM), chamfer=0.2 * MM, material="plastic_white").moved((usb, -0.3 * MM, well + 0.62 * MM)))
    rear.append(_text("12V", 1.3 * MM, "scale_ink", thick=0.1 * MM).moved((jack, tall / 2 - 0.85 * MM, 0.0)))
    rear.append(_text("USB", 1.3 * MM, "scale_ink", thick=0.1 * MM).moved((usb, tall / 2 - 0.85 * MM, 0.0)))
    plate_u, plate_w, plate_h = -30.0 * MM, 44.0 * MM, 0.74 * tall  # the rating plate
    rear += [m.moved((plate_u, 0, 0)) for m in _skin([_at(_rrect(-plate_w / 2, plate_w / 2, -plate_h / 2, plate_h / 2, 1.0 * MM, 4), 0.0), _at(_rrect(-plate_w / 2, plate_w / 2, -plate_h / 2, plate_h / 2, 1.0 * MM, 4), 0.12 * MM)], "label", top=True)]
    for row, line in enumerate((f"MAX {sensor.get('range_g', 2000.0):g} g   d = {sensor.get('resolution_g', 0.01):g} g", "12 V DC   0.5 A", "SN 51 2407 0318")):
        rear.append(_text(line, 1.45 * MM, "scale_ink", thick=0.08 * MM).moved((plate_u, (0.27 - 0.27 * row) * tall, 0.12 * MM)))
    add([_frame(m, *back) for m in rear])

    # ---- four levelling feet: rubber pad, knurled wheel, threaded stem
    teeth = 40
    knurl = np.array([((8.3 if k % 2 else 7.9) * MM * math.cos(math.pi * k / teeth), (8.3 if k % 2 else 7.9) * MM * math.sin(math.pi * k / teeth)) for k in range(2 * teeth)])
    foot = [
        lathe([(0.0, 0.0), (5.6 * MM, 0.0), (6.2 * MM, 0.25 * MM), (6.4 * MM, 0.7 * MM), (6.4 * MM, 1.1 * MM), (0.0, 1.1 * MM)], 40, "rubber"),
        extrude(knurl, 1.7 * MM, "plastic_black", chamfer=0.25 * MM).moved((0, 0, 1.0 * MM)),
        cylinder(2.5 * MM, 0.8 * MM, segments=24, material="steel").moved((0, 0, 2.9 * MM)),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            add([m.moved((sx * (hx - 17.0 * MM), sy * (hy - 17.0 * MM), floor)) for m in foot])

    # ---- the pan: a pressed stainless tray, edge rolled down, standing on its support
    sheet_t, roll, pan_corner = 0.7 * MM, 1.6 * MM, 8.0 * MM

    def tray(d, z):
        return _at(_rrect(-pan_half + d, pan_half - d, -pan_half + d, pan_half - d, pan_corner - d, 14), z)

    rings = [tray(sheet_t + 0.6 * MM, pan_top - sheet_t), tray(sheet_t, pan_top - sheet_t - 0.6 * MM), tray(sheet_t, pan_low + 0.35 * MM)]
    rings += [tray(sheet_t / 2 + sheet_t / 2 * math.cos(a), pan_low + 0.35 * MM - 0.35 * MM * math.sin(a)) for a in np.linspace(0, math.pi, 7)[1:]]
    rings += [tray(roll * (1 - math.cos(a)), pan_top - roll + roll * math.sin(a)) for a in np.linspace(0, math.pi / 2, 9)]
    parts["pan"] += _skin(rings, "stainless_brushed", bottom=True, top=True)
    # the pan support under it: a die-cast carrier on the load stem that rises through the collar
    carrier = 0.93 * 2 * pan_half - 2 * sheet_t
    parts["pan"].append(box((carrier, carrier, 2.4 * MM), chamfer=0.6 * MM, material="aluminium_dark").moved((0, 0, pan_top - sheet_t - 0.05 * MM - 1.2 * MM)))
    stem_low, stem_top = top + 0.4 * MM, pan_top - sheet_t - 2.0 * MM
    parts["pan"].append(cylinder(collar - 4.0 * MM, stem_top - stem_low, chamfer=0.4 * MM, segments=48, material="aluminium_dark").moved((0, 0, (stem_low + stem_top) / 2)))
    return parts
