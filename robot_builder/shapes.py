"""Free-form solids for printed parts: convex hulls of points, extruded outlines, turned profiles.

Everything that collides in the simulator is convex, so a free-form shape is cut into convex pieces
here: an outline into convex polygons, a turned profile into wedges of convex rings. numpy only.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np


class ShapeError(ValueError):
    """A shape that cannot be made: degenerate, self-crossing, or outside its limits."""


# -- convex hulls ----------------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _hull(points: tuple) -> tuple:
    """(faces, volume, centroid, least width) of the convex hull of ``points``. A face is a tuple
    of point indices, counter-clockwise seen from outside."""
    cloud = np.asarray(points, dtype=float)
    count = len(cloud)
    if count < 4:
        raise ShapeError("a hull needs at least 4 points")
    scale = float(np.ptp(cloud, axis=0).max())
    if scale <= 0.0:
        raise ShapeError("the points of a hull all coincide")
    tolerance = 1e-6  # a micrometre: well above the rounding of the points, well below anything printed
    triples = np.array(list(itertools.combinations(range(count), 3)))
    a, b, c = cloud[triples[:, 0]], cloud[triples[:, 1]], cloud[triples[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    planes = []  # (normal, offset, the points on it)
    for index in np.argsort(-lengths):  # the widest triangles first: they fix a plane best
        if lengths[index] < 1e-10:
            break
        corners = set(int(i) for i in triples[index])
        if any(corners <= on for _, _, on in planes):
            continue
        normal = normals[index] / lengths[index]
        offset = float(normal @ a[index])
        side = cloud @ normal - offset
        if np.all(side >= -tolerance) and not np.all(side <= tolerance):
            normal, offset, side = -normal, -offset, -side
        elif not np.all(side <= tolerance):
            continue
        planes.append((normal, offset, set(int(i) for i in np.nonzero(np.abs(side) <= tolerance)[0])))
    if len(planes) < 4:
        raise ShapeError("the points of a hull lie in one plane")
    centre = cloud.mean(axis=0)
    faces, volume, moment, widths = [], 0.0, np.zeros(3), []
    for normal, offset, members in planes:
        on = np.array(sorted(members))
        middle = cloud[on].mean(axis=0)
        u = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        flat = np.stack([(cloud[on] - middle) @ u, (cloud[on] - middle) @ v], axis=1)
        ring = _hull_2d(flat)
        face = tuple(int(on[i]) for i in ring)
        if len(face) < 3:
            continue
        faces.append(face)
        origin = cloud[face[0]] - centre
        for i in range(1, len(face) - 1):
            p, q = cloud[face[i]] - centre, cloud[face[i + 1]] - centre
            piece = float(origin @ np.cross(p, q)) / 6.0
            volume += piece
            moment += piece * (origin + p + q) / 4.0
        widths.append(float(np.ptp(cloud @ normal)))
    if volume <= 1e-15:
        raise ShapeError("the points of a hull enclose no volume")
    return tuple(faces), volume, tuple(centre + moment / volume), min(widths)


def _hull_2d(flat: np.ndarray) -> list:
    """Indices of the corners of the convex hull of 2D points, counter-clockwise, without the points
    that lie along an edge."""
    order = sorted(range(len(flat)), key=lambda i: (flat[i, 0], flat[i, 1]))

    def turn(o, a, b) -> float:
        return float((flat[a, 0] - flat[o, 0]) * (flat[b, 1] - flat[o, 1]) - (flat[a, 1] - flat[o, 1]) * (flat[b, 0] - flat[o, 0]))

    span = float(np.ptp(flat, axis=0).max()) or 1.0
    eps = 1e-9 * span * span
    lower, upper = [], []
    for i in order:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], i) <= eps:
            lower.pop()
        lower.append(i)
    for i in reversed(order):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], i) <= eps:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def hull_faces(points) -> tuple:
    return _hull(_key(points))[0]


def hull_volume(points) -> float:
    return _hull(_key(points))[1]


def hull_centroid(points) -> tuple:
    return _hull(_key(points))[2]


def hull_width(points) -> float:
    """The least distance between two parallel planes that hold the hull between them, over the
    directions of its faces."""
    return _hull(_key(points))[3]


def _key(points) -> tuple:
    return tuple(tuple(round(float(v), 7) for v in p) for p in points)


# -- outlines --------------------------------------------------------------------------------------


def _area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _crosses(p, q, r, s) -> bool:
    def side(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2, d3, d4 = side(r, s, p), side(r, s, q), side(p, q, r), side(p, q, s)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0) and min(abs(d1), abs(d2), abs(d3), abs(d4)) > 1e-14


def clean_outline(outline, what: str = "outline") -> np.ndarray:
    """The outline as an (n, 2) array, counter-clockwise, checked: at least three corners, no corner
    repeated, no edge crossing another."""
    polygon = np.asarray(outline, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ShapeError(f"{what} must be a list of at least 3 [x, y] points")
    if not np.isfinite(polygon).all():
        raise ShapeError(f"{what} has a point that is not a finite number")
    if np.allclose(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    count = len(polygon)
    for i in range(count):
        if np.linalg.norm(polygon[i] - polygon[(i + 1) % count]) < 1e-6:
            raise ShapeError(f"{what}: points {i} and {(i + 1) % count} coincide")
    for i in range(count):
        for j in range(i + 2, count):
            if i == 0 and j == count - 1:
                continue
            if _crosses(polygon[i], polygon[(i + 1) % count], polygon[j], polygon[(j + 1) % count]):
                raise ShapeError(f"{what}: edge {i} crosses edge {j}")
    area = _area(polygon)
    if abs(area) < 1e-9:
        raise ShapeError(f"{what} encloses no area")
    return polygon if area > 0 else polygon[::-1].copy()


def outline_area(polygon) -> float:
    return abs(_area(np.asarray(polygon, dtype=float)))


def outline_thickness(polygon) -> float:
    """Twice the area over the perimeter: the width of a long strip, half the radius of a disc."""
    polygon = np.asarray(polygon, dtype=float)
    perimeter = float(np.sum(np.linalg.norm(polygon - np.roll(polygon, -1, axis=0), axis=1)))
    return 2.0 * abs(_area(polygon)) / perimeter


def triangulate(polygon: np.ndarray) -> list:
    """Ear clipping of a counter-clockwise simple polygon: a list of index triples."""
    def cross(o, a, b) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    def inside(p, a, b, c) -> bool:
        return cross(a, b, p) > 1e-14 and cross(b, c, p) > 1e-14 and cross(c, a, p) > 1e-14

    left = list(range(len(polygon)))
    triangles = []
    guard = 0
    while len(left) > 3 and guard < 10000:
        guard += 1
        best = None
        for k in range(len(left)):
            i, j, l = left[k - 1], left[k], left[(k + 1) % len(left)]
            turn = cross(polygon[i], polygon[j], polygon[l])
            if turn <= 1e-14:
                continue
            if any(inside(polygon[m], polygon[i], polygon[j], polygon[l]) for m in left if m not in (i, j, l)):
                continue
            best = k
            break
        if best is None:  # numerically flat corner: drop it
            best = min(range(len(left)), key=lambda k: abs(cross(polygon[left[k - 1]], polygon[left[k]], polygon[left[(k + 1) % len(left)]])))
            left.pop(best)
            continue
        triangles.append((left[best - 1], left[best], left[(best + 1) % len(left)]))
        left.pop(best)
    if len(left) == 3:
        triangles.append(tuple(left))
    return triangles


def convex_pieces(polygon: np.ndarray) -> list:
    """Cut a counter-clockwise simple polygon into convex polygons (lists of indices into it): the
    triangles of an ear clipping, joined across every diagonal that leaves the result convex."""
    pieces = [list(t) for t in triangulate(polygon)]

    def convex(ring) -> bool:
        n = len(ring)
        for k in range(n):
            o, a, b = polygon[ring[k - 1]], polygon[ring[k]], polygon[ring[(k + 1) % n]]
            if (a[0] - o[0]) * (b[1] - a[1]) - (a[1] - o[1]) * (b[0] - a[0]) < -1e-12:
                return False
        return True

    merged = True
    while merged:
        merged = False
        for i, j in itertools.combinations(range(len(pieces)), 2):
            a, b = pieces[i], pieces[j]
            joined = None
            for k in range(len(a)):
                u, v = a[k], a[(k + 1) % len(a)]
                for m in range(len(b)):
                    if b[m] == v and b[(m + 1) % len(b)] == u:
                        # a: ... u v ...  b: ... v u ...; walk a from v round to u, then b from u round to v
                        ring = [a[(k + 1 + t) % len(a)] for t in range(len(a))] + [b[(m + 2 + t) % len(b)] for t in range(len(b) - 2)]
                        joined = ring
                        break
                if joined:
                    break
            if joined and convex(joined):
                pieces[i] = joined
                pieces.pop(j)
                merged = True
                break
    return pieces


# -- solids as sets of convex point clouds ---------------------------------------------------------


def extrusion(outline, height: float) -> tuple:
    """(convex pieces as point lists, volume, the cleaned outline) of the outline raised from z = 0
    to ``height``."""
    polygon = clean_outline(outline)
    pieces = []
    for ring in convex_pieces(polygon):
        pieces.append([(float(polygon[i, 0]), float(polygon[i, 1]), 0.0) for i in ring] + [(float(polygon[i, 0]), float(polygon[i, 1]), float(height)) for i in ring])
    return pieces, outline_area(polygon) * height, polygon


REVOLVE_WEDGES = 16  # a full turn is cut into this many wedges


def revolution(profile, angle_deg: float = 360.0) -> tuple:
    """(convex pieces as point lists, volume, the cleaned profile) of a profile of [r, z] points
    turned about Z through ``angle_deg`` starting at +X. The profile is a closed outline in the
    half-plane r >= 0; one that stays off the axis makes a hollow thing (a cup, a funnel, a ring)."""
    polygon = clean_outline(profile, "profile")
    if polygon[:, 0].min() < -1e-9:
        raise ShapeError("profile: r must not be negative")
    polygon[:, 0] = np.maximum(polygon[:, 0], 0.0)
    wedges = max(2, math.ceil(REVOLVE_WEDGES * angle_deg / 360.0))
    step = math.radians(angle_deg) / wedges
    pieces = []
    for ring in convex_pieces(polygon):
        for w in range(wedges):
            cloud = []
            for part in (0.0, 0.5, 1.0):
                angle = (w + part) * step
                for i in ring:
                    r, z = float(polygon[i, 0]), float(polygon[i, 1])
                    point = (r * math.cos(angle), r * math.sin(angle), z)
                    if not any(math.dist(point, other) < 1e-7 for other in cloud):
                        cloud.append(point)
            try:
                if len(cloud) >= 4 and hull_volume(cloud) > 1e-13:
                    pieces.append(cloud)
            except ShapeError:
                continue
    # Pappus: area times the path of the centroid
    x, y = polygon[:, 0], polygon[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * float(np.sum(cross))
    centroid_r = float(np.sum((x + np.roll(x, -1)) * cross)) / (6.0 * area)
    return pieces, abs(area) * centroid_r * math.radians(angle_deg), polygon
