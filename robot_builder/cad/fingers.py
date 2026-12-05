"""What the gripper fingers and the vacuum cup look like.

``finger_flat``  a machined aluminium finger: a foot with two counterbored cap screws, a lightening
                 pocket in its back, and a bonded rubber pad with moulded ribs whose crests are the
                 finger's X = 0 plane.
``finger_vee``   a V-block finger: the 120 degree V with a relief slot at its root, ribbed rubber
                 liner strips on both faces of the V, lightening pockets in the cheeks of the block,
                 the same foot and screws. The V runs across the finger or along it, as the kit says.
``vacuum_cup``   a compact vacuum ejector body with a push-in fitting, an exhaust silencer and an
                 indicator, a hex nipple, a spring level compensator, and a silicone bellows cup
                 (one and a half convolutions, thin lip) whose rim is the kit's cup face.

Everything is read from ``build.geoms``: the gripping faces are the collision faces.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, cylinder, lathe, rectangle, tube

MATERIALS.setdefault("nickel", ((0.74, 0.72, 0.68, 1.0), 0.90, 0.90, 0.18))  # nickel-plated brass fittings
PBR.setdefault("nickel", (1.0, 0.24))
MATERIALS.setdefault("bronze_sintered", ((0.58, 0.43, 0.24, 1.0), 0.30, 0.30, 0.02))  # silencer elements
PBR.setdefault("bronze_sintered", (1.0, 0.75))
MATERIALS.setdefault("spring_steel", ((0.70, 0.71, 0.73, 1.0), 0.95, 0.92, 0.22))
PBR.setdefault("spring_steel", (1.0, 0.18))

# -- small solid-modelling helpers (local to this module) ------------------------------------------


def _frame(mesh: Mesh, origin=(0.0, 0.0, 0.0), ex=(1.0, 0.0, 0.0), ey=(0.0, 1.0, 0.0), ez=(0.0, 0.0, 1.0)) -> Mesh:
    """The mesh with its local axes laid along ex, ey, ez (a mirror turns the faces back outward)."""
    axes = np.array([ex, ey, ez], dtype=float)
    faces = mesh.faces if np.linalg.det(axes) > 0 else mesh.faces[:, ::-1]
    return Mesh(mesh.vertices @ axes + np.asarray(origin, dtype=float), faces.copy(), mesh.material)


def _xz(mesh: Mesh) -> Mesh:
    """A prism drawn in (x, z) and extruded along y."""
    return _frame(mesh, (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0))


def _fillet(points, radii, step_deg: float = 12.0) -> np.ndarray:
    """Round the corners of a polygon: ``radii[i]`` at ``points[i]`` (0 keeps the corner)."""
    pts = np.asarray(points, dtype=float)
    n, out = len(pts), []
    for i in range(n):
        corner, before, after = pts[i], pts[i - 1], pts[(i + 1) % n]
        radius = float(radii[i])
        d1, d2 = before - corner, after - corner
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if radius <= 0 or l1 < 1e-9 or l2 < 1e-9:
            out.append(corner)
            continue
        d1, d2 = d1 / l1, d2 / l2
        angle = math.acos(float(np.clip(d1 @ d2, -1.0, 1.0)))
        if angle > math.pi - 1e-3 or angle < 1e-3:
            out.append(corner)
            continue
        run = min(radius / math.tan(angle / 2), 0.45 * min(l1, l2))
        radius = run * math.tan(angle / 2)
        bisector = (d1 + d2) / np.linalg.norm(d1 + d2)
        centre = corner + bisector * radius / math.sin(angle / 2)
        start, end = corner + d1 * run - centre, corner + d2 * run - centre
        a0, a1 = math.atan2(start[1], start[0]), math.atan2(end[1], end[0])
        sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        steps = max(2, int(math.ceil(abs(math.degrees(sweep)) / step_deg)))
        for k in range(steps + 1):
            a = a0 + sweep * k / steps
            out.append(centre + radius * np.array([math.cos(a), math.sin(a)]))
    return np.asarray(out)


def _offset(outline, distance: float) -> np.ndarray:
    """A counter-clockwise outline moved inward by ``distance`` (outward if negative), mitred."""
    pts = np.asarray(outline, dtype=float)
    edge = np.roll(pts, -1, axis=0) - pts
    edge /= np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-12)
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1)
    both = normal + np.roll(normal, 1, axis=0)
    return pts + distance * both / np.maximum(0.5 * np.sum(both * both, axis=1, keepdims=True), 0.3)


def _clip_min(outline, axis: int, value: float) -> np.ndarray:
    """The part of a polygon where coordinate ``axis`` is at least ``value``."""
    pts = np.asarray(outline, dtype=float)
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        a_in, b_in = a[axis] >= value, b[axis] >= value
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (value - a[axis]) / (b[axis] - a[axis])
            out.append(a + t * (b - a))
    kept = []
    for p in out:
        if not kept or np.linalg.norm(p - kept[-1]) > 1e-7:
            kept.append(p)
    if len(kept) > 1 and np.linalg.norm(kept[0] - kept[-1]) < 1e-7:
        kept.pop()
    return np.asarray(kept).reshape(-1, 2)


def _area(outline) -> float:
    pts = np.asarray(outline, dtype=float)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _earclip(points) -> np.ndarray:
    """Triangles of a simple counter-clockwise polygon (indices into it)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    x, y = pts[:, 0], pts[:, 1]
    order, alive, triangles = list(range(n)), np.ones(n, dtype=bool), []
    k, misses = 0, 0
    while len(order) > 3:
        m = len(order)
        k %= m
        a, b, c = order[k - 1], order[k], order[(k + 1) % m]
        turn = (x[b] - x[a]) * (y[c] - y[a]) - (y[b] - y[a]) * (x[c] - x[a])
        good = turn > 1e-15
        if good:
            mask = alive.copy()
            mask[[a, b, c]] = False
            qx, qy = x[mask], y[mask]
            s1 = (x[b] - x[a]) * (qy - y[a]) - (y[b] - y[a]) * (qx - x[a])
            s2 = (x[c] - x[b]) * (qy - y[b]) - (y[c] - y[b]) * (qx - x[b])
            s3 = (x[a] - x[c]) * (qy - y[c]) - (y[a] - y[c]) * (qx - x[c])
            good = not bool(np.any((s1 >= -1e-13) & (s2 >= -1e-13) & (s3 >= -1e-13)))
        if good:
            triangles.append((a, b, c))
            alive[b] = False
            del order[k]
            misses = 0
        else:
            k += 1
            misses += 1
            if misses > m:  # stuck on flat corners: drop the flattest
                flat = min(range(m), key=lambda i: abs((x[order[i]] - x[order[i - 1]]) * (y[order[(i + 1) % m]] - y[order[i - 1]]) - (y[order[i]] - y[order[i - 1]]) * (x[order[(i + 1) % m]] - x[order[i - 1]])))
                alive[order[flat]] = False
                del order[flat]
                misses = 0
    if len(order) == 3:
        triangles.append(tuple(order))
    return np.asarray(triangles, dtype=int).reshape(-1, 3)


def _cap(outer, holes=()) -> tuple[np.ndarray, np.ndarray]:
    """A flat face with holes: its vertices (the outline, then each hole) and its triangles, wound
    counter-clockwise. Outline and holes are given counter-clockwise."""
    outer = np.asarray(outer, dtype=float)
    vertices = [outer] + [np.asarray(h, dtype=float) for h in holes]
    path, ids = [p for p in outer], list(range(len(outer)))
    base = len(outer)
    for hole in vertices[1:]:
        m = len(hole)
        cur = np.asarray(path)
        gap = np.linalg.norm(cur[:, None, :] - hole[None, :, :], axis=2)
        i, j = np.unravel_index(int(np.argmin(gap)), gap.shape)
        along = hole[j] - cur[i]
        left = np.array([-along[1], along[0]]) / max(float(np.linalg.norm(along)), 1e-12) * 1e-6
        around = [(j - s) % m for s in range(m)]  # clockwise, starting at j
        new_path = path[:i] + [cur[i] + left, hole[j] + left] + [hole[q] for q in around[1:]] + [hole[j] - left, cur[i] - left] + path[i + 1 :]
        new_ids = ids[:i] + [ids[i], base + j] + [base + q for q in around[1:]] + [base + j, ids[i]] + ids[i + 1 :]
        path, ids, base = new_path, new_ids, base + m
    triangles = np.asarray(ids, dtype=int)[_earclip(np.asarray(path))]
    return np.concatenate(vertices), triangles


def _skin(loops, material: str, flip: bool = False, smooth: bool = True) -> Mesh:
    """Bands between successive closed loops of (n, 3) points. With loops counter-clockwise seen from
    +w, a band going down or inward faces up / inward (a hole); ``flip`` turns it over."""
    loops = [np.asarray(loop, dtype=float) for loop in loops]
    n = len(loops[0])
    index = np.arange(n)
    after = np.roll(index, -1)
    vertices, faces, base = [], [], 0
    for lower, upper in zip(loops[:-1], loops[1:]):
        if smooth:
            vertices += [lower, upper]
            faces += [np.stack([base + index, base + after, base + n + after], axis=1), np.stack([base + index, base + n + after, base + n + index], axis=1)]
            base += 2 * n
        else:
            for i in range(n):
                j = (i + 1) % n
                vertices.append(np.array([lower[i], lower[j], upper[j], upper[i]]))
                faces.append(np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]]))
                base += 4
    faces = np.concatenate(faces)
    return Mesh(np.concatenate(vertices), faces[:, ::-1].copy() if flip else faces, material)


def _fan(loop, material: str, flip: bool = False) -> Mesh:
    """A convex loop of (n, 3) points closed with a fan; faces +w for a counter-clockwise loop."""
    loop = np.asarray(loop, dtype=float)
    n = len(loop)
    vertices = np.concatenate([loop.mean(axis=0, keepdims=True), loop])
    faces = np.array([(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], dtype=int)
    return Mesh(vertices, faces[:, ::-1].copy() if flip else faces, material)


def _at(loop2d, w: float) -> np.ndarray:
    loop2d = np.asarray(loop2d, dtype=float)
    return np.column_stack([loop2d, np.full(len(loop2d), w)])


def _prism(outline, c0: float, c1: float, material: str, chamfer: float = 0.0003, skip=None, pockets=(), crease_deg: float = 28.0):
    """Extrude a counter-clockwise outline in (a, b) from c0 to c1, with both end edges broken by
    ``chamfer``. Corners sharper than ``crease_deg`` stay crisp, rounded ones shade smooth.
    ``skip(p, q)`` leaves a side face out (the caller fits its own, e.g. one with holes);
    ``pockets`` are dicts ``{"loop": convex outline, "depth": metres, "ends": "both"|"top"|"bottom"}``
    sunk into the end faces. Returns (meshes, the skipped edges)."""
    pts = np.asarray(outline, dtype=float)
    n = len(pts)
    chamfer = min(chamfer, 0.45 * (c1 - c0))
    inset = _offset(pts, chamfer) if chamfer > 0 else pts
    after = np.roll(np.arange(n), -1)
    edge = pts[after] - pts
    length = np.maximum(np.linalg.norm(edge, axis=1), 1e-12)
    direction = edge / length[:, None]
    before_dir, before_len = np.roll(direction, 1, axis=0), np.roll(length, 1)
    ratio = np.maximum(length, before_len) / np.minimum(length, before_len)
    smooth = (np.sum(direction * before_dir, axis=1) > math.cos(math.radians(crease_deg))) & (ratio < 3.5)
    start, end, count = np.zeros(n, dtype=int), np.zeros(n, dtype=int), 0
    for i in range(n):
        end[i] = count
        if not smooth[i]:
            count += 1
        start[i] = count
        count += 1
    source = np.zeros(count, dtype=int)
    source[end], source[start] = np.arange(n), np.arange(n)
    levels = [(inset, c0), (pts, c0 + chamfer), (pts, c1 - chamfer), (inset, c1)] if chamfer > 0 else [(pts, c0), (pts, c1)]
    vertices, faces, skipped, base = [], [], [], 0
    for band, ((lower, lc), (upper, uc)) in enumerate(zip(levels[:-1], levels[1:])):
        vertices += [_at(lower[source], lc), _at(upper[source], uc)]
        main = chamfer <= 0 or band == 1
        for i in range(n):
            j = after[i]
            if main and skip is not None and skip(pts[i], pts[j]):
                skipped.append((pts[i].copy(), pts[j].copy()))
                continue
            a0, a1, b0, b1 = base + start[i], base + end[j], base + count + start[i], base + count + end[j]
            faces += [(a0, a1, b1), (a0, b1, b0)]
        base += 2 * count
    meshes = [Mesh(np.concatenate(vertices), np.asarray(faces, dtype=int), material)]
    lip = 0.00025
    for top in (True, False):
        mine = [p for p in pockets if p.get("ends", "both") in ("both", "top" if top else "bottom")]
        mouths = [_offset(p["loop"], -lip) for p in mine]
        flat, triangles = _cap(inset, mouths)
        level = c1 if top else c0
        meshes.append(Mesh(_at(flat, level), triangles if top else triangles[:, ::-1].copy(), material))
        sign = -1.0 if top else 1.0
        for pocket, mouth in zip(mine, mouths):
            loop, depth = np.asarray(pocket["loop"], dtype=float), float(pocket["depth"])
            meshes.append(_skin([_at(mouth, level), _at(loop, level + sign * lip), _at(loop, level + sign * depth)], material, flip=not top))
            meshes.append(_fan(_at(loop, level + sign * depth), material, flip=not top))
    return meshes, skipped


def _loop_circle(cu: float, cv: float, radius: float, n: int = 32) -> np.ndarray:
    """Counter-clockwise from the south point; n is a multiple of four."""
    angles = -math.pi / 2 + 2 * math.pi * np.arange(n) / n
    return np.stack([cu + radius * np.cos(angles), cv + radius * np.sin(angles)], axis=1)


def _loop_rrect(cu: float, cv: float, su: float, sv: float, radius: float, k: int = 6) -> np.ndarray:
    """A rounded rectangle, counter-clockwise from its south side; 4 (k + 1) points."""
    return rectangle(su, sv, radius, k) + np.array([cu, cv])


def _quad(u0: float, u1: float, v0: float, v1: float, material: str) -> Mesh:
    return Mesh(np.array([[u0, v0, 0.0], [u1, v0, 0.0], [u1, v1, 0.0], [u0, v1, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]), material)


def _holed_rect(rect, loop, material: str) -> Mesh:
    """The rectangle (u0, u1, v0, v1) at w = 0 facing +w, less the convex ``loop`` inside it (which
    starts at its south side and has its east, north and west sides at quarter turns of its index)."""
    u0, u1, v0, v1 = rect
    loop = np.asarray(loop, dtype=float)
    n = len(loop)
    q = n // 4
    corners = np.array([[u1, v0], [u1, v1], [u0, v1], [u0, v0]])  # SE, NE, NW, SW
    vertices = np.concatenate([corners, loop])
    faces = []
    for c in range(4):
        for k in range(c * q, (c + 1) * q):
            faces.append((c, 4 + (k + 1) % n, 4 + k))
        faces.append((c, (c + 1) % 4, 4 + ((c + 1) * q) % n))
    return Mesh(_at(vertices, 0.0), np.asarray(faces, dtype=int), material)


def _recess(rect, mouth, wall, depth: float, lip: float, material: str) -> list[Mesh]:
    """A flat face with a blind hole: lip chamfer, wall, floor. Local (u, v, w), face at w = 0."""
    return [_holed_rect(rect, mouth, material), _skin([_at(mouth, 0.0), _at(wall, -lip), _at(wall, -depth)], material), _fan(_at(wall, -depth), material)]


def _cap_screw(d: float, material: str = "screw") -> Mesh:
    """The head of a socket head cap screw standing on z = 0 with a real hex socket."""
    seg = 36
    rh, k, c = 0.9 * d, d, 0.12 * d
    r_hex = 0.85 * d / 2 / math.cos(math.radians(30))
    r_in, socket = 1.14 * r_hex, 0.55 * d
    side = lathe([(rh, 0.0), (rh, k - c), (rh - c, k), (r_in, k)], seg, material)
    ring = np.column_stack([circle(r_in, seg), np.full(seg, k)])
    hexagon = circle(r_hex, 6)
    top = np.concatenate([ring, _at(hexagon, k)])
    faces = []
    for j in range(6):
        for s in range(-3, 3):
            faces.append((seg + j, (6 * j + s) % seg, (6 * j + s + 1) % seg))
        faces.append((seg + j, (6 * j + 3) % seg, seg + (j + 1) % 6))
    parts = [side, Mesh(top, np.asarray(faces, dtype=int), material), _skin([_at(hexagon, k), _at(hexagon, k - socket)], material, smooth=False), _fan(_at(hexagon, k - socket), material)]
    vertices, all_faces, base = [], [], 0
    for part in parts:
        vertices.append(part.vertices)
        all_faces.append(part.faces + base)
        base += len(part.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(all_faces), material)


def _revolve(profile, segments: int, material: str) -> Mesh:
    """Like ``lathe`` but shaded smooth along the profile too (rubber, turned radii)."""
    pts = np.asarray(profile, dtype=float)
    k = len(pts)
    angles = 2 * math.pi * np.arange(segments) / segments
    cos, sin = np.cos(angles), np.sin(angles)
    vertices = np.concatenate([np.column_stack([r * cos, r * sin, np.full(segments, z)]) for r, z in pts])
    i = np.arange(segments)
    j = np.roll(i, -1)
    faces = []
    for p in range(k - 1):
        a, b = p * segments, (p + 1) * segments
        faces += [np.stack([a + i, a + j, b + j], axis=1), np.stack([a + i, b + j, b + i], axis=1)]
    return Mesh(vertices, np.concatenate(faces), material)


def _helix(radius: float, wire: float, z0: float, z1: float, turns: float, material: str, per_turn: int = 30, sides: int = 8) -> Mesh:
    """A compression spring with closed ends, standing between z0 and z1."""
    n = int(turns * per_turn)
    t = np.linspace(0.0, 1.0, n + 1)
    rise = t - 0.82 * np.sin(2 * math.pi * t) / (2 * math.pi)
    theta = 2 * math.pi * turns * t
    centre = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z0 + wire + (z1 - z0 - 2 * wire) * rise])
    tangent = np.gradient(centre, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    radial = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n + 1)])
    binormal = np.cross(tangent, radial)
    binormal /= np.linalg.norm(binormal, axis=1, keepdims=True)
    phi = 2 * math.pi * np.arange(sides) / sides
    rings = centre[:, None, :] + wire * (np.cos(phi)[None, :, None] * radial[:, None, :] + np.sin(phi)[None, :, None] * binormal[:, None, :])
    vertices = rings.reshape(-1, 3)
    faces = []
    for k in range(n):
        for m in range(sides):
            a, b, c, d = k * sides + m, k * sides + (m + 1) % sides, (k + 1) * sides + (m + 1) % sides, (k + 1) * sides + m
            faces += [(a, b, c), (a, c, d)]
    first, last = len(vertices), len(vertices) + 1
    vertices = np.concatenate([vertices, centre[:1], centre[-1:]])
    for m in range(sides):
        faces.append((first, (m + 1) % sides, m))
        faces.append((last, n * sides + m, n * sides + (m + 1) % sides))
    return Mesh(vertices, np.asarray(faces, dtype=int), material)


def _chaikin(points, rounds: int = 3) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    for _ in range(rounds):
        cut = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            cut += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        cut.append(pts[-1])
        pts = np.asarray(cut)
    return pts


# -- what the fingers share: the foot with its screws, the pocket, the ribbed rubber -----------------

FOOT_STEP = 0.0018  # the foot is this much thicker than the blade, to the back
EDGE = 0.00035  # the edge break on machined parts


def _plan_screws(width: float, room: float):
    """(thread diameter, "side" or "stack", foot height) of the two mounting screws."""
    for d in (0.003, 0.0025, 0.002, 0.0016):
        bore = 0.9 * d + 0.0005
        if 4 * bore + 0.0045 <= width + 1e-9 and 2 * bore + 0.0032 <= room + 1e-9:
            return d, "side", 2 * bore + 0.0032
    for d in (0.003, 0.0025, 0.002, 0.0016, 0.0012):
        bore = 0.9 * d + 0.0005
        if 2 * bore + 0.0016 <= width + 1e-9 and 4 * bore + 0.0026 <= room + 1e-9:
            return d, "stack", 4 * bore + 0.0026
    return None


def _blade_outline(x_back: float, x_front: float, length: float, foot: float) -> np.ndarray:
    """A finger blade in (x, z): flat base at z = 0, flat top at z = length, a foot stepped to the back."""
    if foot <= 0:
        return _fillet([(x_back, 0.0), (x_front, 0.0), (x_front, length), (x_back, length)], [0.0005, 0.0005, 0.0006, 0.0008])
    points = [(x_back - FOOT_STEP, 0.0), (x_front, 0.0), (x_front, length), (x_back, length), (x_back, foot + FOOT_STEP), (x_back - FOOT_STEP, foot)]
    return _fillet(points, [0.0005, 0.0005, 0.0006, 0.0008, 0.0012, 0.0006])


def _is_back(x_back: float):
    """The long upright edges of the back of a blade outline: they get the screws and the pocket."""

    def test(p, q) -> bool:
        return abs(p[0] - q[0]) < 1e-9 and p[0] < x_back + 1e-7 and abs(p[1] - q[1]) > 0.0025

    return test


def _back_faces(skipped, x_back: float, half: float, plan, material: str, pocket: float = 0.0022) -> list[Mesh]:
    """The back faces of a blade: the foot's with two counterbored cap screws, the blade's with a
    lightening pocket (if there is room)."""
    out = []
    for p, q in skipped:
        x = float(p[0])
        z0, z1 = sorted((float(p[1]), float(q[1])))

        def place(mesh: Mesh) -> Mesh:
            return _frame(mesh, (x, 0.0, 0.0), (0, -1, 0), (0, 0, 1), (-1, 0, 0))

        if plan is not None and x < x_back - 0.5 * FOOT_STEP:
            d, layout, _ = plan
            lip = 0.0002
            bore, depth = 0.9 * d + 0.0003, d + 0.00025
            if layout == "side":
                cells = [((-half, 0.0, z0, z1), (-half / 2, (z0 + z1) / 2)), ((0.0, half, z0, z1), (half / 2, (z0 + z1) / 2))]
            else:
                zm = (z0 + z1) / 2
                cells = [((-half, half, z0, zm), (0.0, (z0 + zm) / 2)), ((-half, half, zm, z1), (0.0, (zm + z1) / 2))]
            for rect, (cu, cv) in cells:
                out += [place(m) for m in _recess(rect, _loop_circle(cu, cv, bore + lip), _loop_circle(cu, cv, bore), depth, lip, material)]
                out.append(place(_cap_screw(d).moved((cu, cv, -depth))))
            continue
        su, sv = 2 * half - 0.0036, (z1 - z0) - 0.0032
        if pocket > 0 and su >= 0.004 and sv >= 0.006:
            # One pocket, or a grid of them with webs between on a big blade.
            cols, rows = max(1, int(round(su / 0.034))), max(1, int(round(sv / 0.048)))
            web, lip = 0.002, 0.00025
            pu, pv = (su - (cols - 1) * web) / cols, (sv - (rows - 1) * web) / rows
            radius = min(0.0016, 0.3 * min(pu, pv))
            us = [-half] + [-su / 2 + (c + 1) * (pu + web) - web / 2 for c in range(cols - 1)] + [half]
            vs = [z0] + [(z0 + z1) / 2 - sv / 2 + (r + 1) * (pv + web) - web / 2 for r in range(rows - 1)] + [z1]
            for c in range(cols):
                for r in range(rows):
                    cu, cv = -su / 2 + pu / 2 + c * (pu + web), (z0 + z1) / 2 - sv / 2 + pv / 2 + r * (pv + web)
                    cell = (us[c], us[c + 1], vs[r], vs[r + 1])
                    out += [place(m) for m in _recess(cell, _loop_rrect(cu, cv, pu + 2 * lip, pv + 2 * lip, radius + lip), _loop_rrect(cu, cv, pu, pv, radius), pocket, lip, material)]
        else:
            out.append(place(_quad(-half, half, z0, z1, material)))
    return out


def _blade(x_back: float, x_front: float, length: float, width: float, outline=None, pockets=(), material: str = "aluminium") -> list[Mesh]:
    """A whole blade: outline in (x, z) extruded across the width, with its foot, screws and pocket."""
    plan = _plan_screws(width, length - 0.0045)
    if outline is None:
        outline = _blade_outline(x_back, x_front, length, plan[2] if plan else 0.0)
    meshes, skipped = _prism(outline, -width / 2, width / 2, material, EDGE, skip=_is_back(x_back), pockets=pockets)
    out = [_xz(m) for m in meshes]
    return out + _back_faces(skipped, x_back, width / 2 - EDGE, plan, material)


def _ribbed(s0: float, s1: float, back: float, pitch: float = 0.0018, depth: float = 0.00045, margin: float = 0.0009) -> np.ndarray:
    """A moulded rubber strip in (s, t): the gripping face is t = 0 with grooves between flat-topped
    ribs, the bonded face is t = back. Counter-clockwise."""
    points, radii = [(s0, back), (s0, 0.0)], [0.0, 0.00035]
    groove, flank = 0.36 * pitch, 0.13 * pitch
    count = int((s1 - s0 - 2 * margin - groove - 2 * flank) / pitch) + 1 if s1 - s0 > 2 * margin + groove + 2 * flank else 0
    for i in range(count):
        sc = (s0 + s1) / 2 + (i - (count - 1) / 2) * pitch
        points += [(sc - groove / 2 - flank, 0.0), (sc - groove / 2, depth), (sc + groove / 2, depth), (sc + groove / 2 + flank, 0.0)]
        radii += [0.0] * 4
    points += [(s1, 0.0), (s1, back)]
    radii += [0.00035, 0.0]
    return _fillet(points, radii)


def _grounded(meshes) -> list[Mesh]:
    """Nothing below the mounting face (an edge break next to a cut at z = 0 can dip a hair under it)."""
    out = []
    for mesh in meshes:
        vertices = mesh.vertices.copy()
        vertices[:, 2] = np.maximum(vertices[:, 2], 0.0)
        out.append(Mesh(vertices, mesh.faces, mesh.material))
    return out


# -- finger_flat -----------------------------------------------------------------------------------


@model("finger_flat")
def finger_flat(part_type: str, params: dict, build) -> dict:
    spine = next(g for g in build.geoms if g.material != "rubber")
    pad = next(g for g in build.geoms if g.material == "rubber")
    thick, width, length = (float(v) for v in spine.size)
    x_back, x_front = spine.pos[0] - thick / 2, spine.pos[0] + thick / 2
    meshes = _blade(x_back, x_front, length, width)
    # The pad: bonded to the front, ribs across the finger, crests in the pad's collision face.
    face = pad.pos[0] + pad.size[0] / 2
    z0, z1 = pad.pos[2] - pad.size[2] / 2 + 0.00025, pad.pos[2] + pad.size[2] / 2 - 0.0003
    strip = _ribbed(z0, z1, face - x_front + 0.0001, pitch=0.002, depth=0.0006)
    outline = np.column_stack([face - strip[:, 1], strip[:, 0]])
    rubber, _ = _prism(outline, -width / 2 + 0.0003, width / 2 - 0.0003, "rubber", 0.0002)
    meshes += [_xz(m) for m in rubber]
    return {spine.group: meshes}


# -- finger_vee ------------------------------------------------------------------------------------

LINER = 0.0026  # thickness of the rubber liner strips on the V faces


def _vee_front(va: float, pad_l: float, cf: float, sf: float, b_lo: float, b_hi: float):
    """The front of a V block from its lower land to its upper land, in (a, b) with the V vertex at
    (va, 0): lands, the seats of the liner strips, and the relief slot at the root. Points, radii."""

    def on(s: float, t: float, sign: float = 1.0):
        return (va + s * cf - t * sf, sign * (s * sf + t * cf))

    slot = 0.0011
    s_wall = (slot - LINER * cf) / sf
    centre = va - LINER / sf - 0.0022 + slot
    arc = [(centre + slot * math.cos(math.radians(a)), slot * math.sin(math.radians(a))) for a in np.linspace(270.0, 90.0, 13)]
    end = on(pad_l, LINER)
    points = [(end[0], -b_lo), on(pad_l, LINER, -1.0), on(s_wall, LINER, -1.0)] + arc + [on(s_wall, LINER), end, (end[0], b_hi)]
    radii = [0.0007, 0.0005, 0.0004] + [0.0] * len(arc) + [0.0004, 0.0005, 0.0007]
    return points, radii


def _vee_pocket(va: float, cf: float, sf: float, a_left: float, b_in: float, b_out: float, sign: float) -> np.ndarray:
    """The lightening pocket in a cheek of the V block: between the spine, the root block, the back
    of a liner seat and the outer wall. A quadrilateral, counter-clockwise."""
    t = LINER + 0.0022

    def a_on(b: float) -> float:
        return va + (b - t * cf) / sf * cf - t * sf

    quad = [(a_left, b_in), (a_on(b_in), b_in), (a_on(b_out), b_out), (a_left, b_out)]
    return np.asarray(quad if sign > 0 else [(a, -b) for a, b in reversed(quad)], dtype=float)


@model("finger_vee")
def finger_vee(part_type: str, params: dict, build) -> dict:
    spine = build.geoms[0]
    pads = [g for g in build.geoms if g.material == "rubber"]
    block = next(g for g in build.geoms[1:] if g.material != "rubber")
    along = abs(pads[0].euler[2]) > 1e-6
    face_deg = abs(pads[0].euler[2] if along else pads[0].euler[1])
    cf, sf = math.cos(math.radians(face_deg)), math.sin(math.radians(face_deg))
    thick, width, length = (float(v) for v in spine.size)
    x_back, x_front = spine.pos[0] - thick / 2, spine.pos[0] + thick / 2
    pad_l, pad_t = float(pads[0].size[0]), float(pads[0].size[1] if along else pads[0].size[2])
    va = pads[0].pos[0] - (pad_l / 2) * cf + (pad_t / 2) * sf  # the V vertex
    reach = pad_l * sf + pad_t * cf  # how far the corners of the pads lie from the middle of the V
    meshes: list[Mesh] = []

    def strip_outline(sign: float) -> np.ndarray:
        strip = _ribbed(0.0016, pad_l, LINER + 0.0001)
        ab = np.column_stack([va + strip[:, 0] * cf - strip[:, 1] * sf, strip[:, 0] * sf + strip[:, 1] * cf])
        return ab if sign > 0 else np.column_stack([ab[:, 0], -ab[:, 1]])[::-1]

    if not along:
        # One piece, drawn in (x, z) and cut across the width: foot, stem, V head.
        zc = float(block.pos[2])
        plan = _plan_screws(width, length - 0.006)
        foot = plan[2] if plan else 0.0
        under = zc - (reach + 0.0007)
        if under < 0.0008:
            under = min(under, -0.0008)
        front, front_radii = _vee_front(va, pad_l, cf, sf, zc - under, length - zc)
        points = [(x_back - FOOT_STEP, 0.0), (x_front, 0.0), (x_front, under)] + [(a, zc + b) for a, b in front] + [(x_back, length), (x_back, foot + FOOT_STEP), (x_back - FOOT_STEP, foot)]
        radii = [0.0005, 0.0005, 0.0015] + front_radii + [0.0008, 0.0012, 0.0006]
        if not plan:
            points, radii = [(x_back, 0.0)] + points[1:-2], [0.0005] + radii[1:-2]
        outline = _clip_min(_fillet(points, radii), 1, 0.0)
        half_block = float(block.size[2]) / 2
        pockets = []
        for sign, b_out in ((1.0, length - zc - 0.0022), (-1.0, zc - under - 0.0022)):
            quad = _vee_pocket(va, cf, sf, x_front + 0.0008, half_block + 0.0003, b_out, sign) + np.array([0.0, zc])
            quad = _clip_min(quad, 1, 0.002)
            if len(quad) >= 3 and _area(quad) > 12e-6:
                pockets.append({"loop": _fillet(quad, [0.0012] * len(quad)), "depth": min(0.3 * width, 0.005)})
        meshes += _blade(x_back, x_front, length, width, outline=outline, pockets=pockets)
        for sign in (1.0, -1.0):
            strip = strip_outline(sign) + np.array([0.0, zc])
            strip = _clip_min(strip, 1, 0.0001)
            if len(strip) >= 3 and _area(strip) > 1e-6:
                rubber, _ = _prism(strip, -width / 2 + 0.0005, width / 2 - 0.0005, "rubber", 0.0002)
                meshes += [_xz(m) for m in rubber]
    else:
        # A finger blade with the V block on its front, the V running along the finger.
        meshes += _blade(x_back, x_front, length, width)
        z0, z1 = block.pos[2] - block.size[2] / 2, block.pos[2] + block.size[2] / 2 - 0.0005
        half = reach + 0.0007
        front, front_radii = _vee_front(va, pad_l, cf, sf, half, half)
        seat = x_front - 0.0001
        outline = _fillet([(seat, -half)] + front + [(seat, half)], [0.0006] + front_radii + [0.0006])
        half_block = float(block.size[1]) / 2
        pockets = []
        for sign in (1.0, -1.0):
            quad = _vee_pocket(va, cf, sf, x_front + 0.002, half_block + 0.0003, half - 0.0022, sign)
            pockets.append({"loop": _fillet(quad, [0.0012] * len(quad)), "depth": min(0.3 * (z1 - z0), 0.005), "ends": "both" if z0 > 0.001 else "top"})
        head, _ = _prism(outline, z0, z1, "aluminium", EDGE, pockets=pockets)
        meshes += head
        for sign in (1.0, -1.0):
            rubber, _ = _prism(strip_outline(sign), z0 + 0.0005, z1 - 0.0005, "rubber", 0.0002)
            meshes += rubber
    return {spine.group: _grounded(meshes)}


# -- vacuum_cup ------------------------------------------------------------------------------------


@model("vacuum_cup")
def vacuum_cup(part_type: str, params: dict, build) -> dict:
    stem = next(g for g in build.geoms if g.group == "stem")
    cup = next(g for g in build.geoms if g.group == "cup")
    kr, kz = stem.size[0] / 0.006, (stem.pos[2] + stem.size[1] / 2) / 0.025
    seg = 48

    def R(mm: float) -> float:
        return mm * 0.001 * kr

    def Z(mm: float) -> float:
        return mm * 0.001 * kz

    def turned(profile_mm, material: str, segments: int = seg) -> Mesh:
        return lathe([(R(r), Z(z)) for r, z in profile_mm], segments, material)

    parts: list[Mesh] = []
    # The ejector body: a black anodised block with a push-in port, an exhaust silencer, an indicator.
    side, top, round_ = R(12.6), Z(9.6), R(2.2)
    hb, flat = side / 2, side / 2 - round_
    body_outline = rectangle(side, side, round_, 8)
    body, _ = _prism(body_outline, 0.0, top, "aluminium_dark", 0.0004, skip=lambda p, q: abs(p[1] - q[1]) < 1e-9 and abs(abs(p[1]) - hb) < 1e-9)
    parts += body
    v0, v1, vc = 0.0004, top - 0.0004, 0.5 * top
    lip = 0.00025

    def front(mesh: Mesh) -> Mesh:  # the +y face
        return _frame(mesh, (0.0, hb, 0.0), (-1, 0, 0), (0, 0, 1), (0, 1, 0))

    def rear(mesh: Mesh) -> Mesh:  # the -y face
        return _frame(mesh, (0.0, -hb, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0))

    bore = R(3.15)
    parts += [front(m) for m in _recess((-flat, flat, v0, v1), _loop_circle(0.0, vc, bore + lip, 40), _loop_circle(0.0, vc, bore, 40), 0.0012, lip, "aluminium_dark")]
    fitting = [
        tube(R(3.0), R(2.72), 0.0015, 0.00015, seg, "nickel").moved((0, 0, -0.00045)),  # the fitting's sleeve
        lathe([(R(2.0), -0.001), (R(2.6), -0.001), (R(2.6), 0.0006), (R(2.85), 0.0008), (R(2.85), 0.0011), (R(2.65), 0.0013), (R(2.2), 0.0013), (R(2.0), 0.0011), (R(2.0), 0.0004)], seg, "plastic_blue"),  # the release ring
        lathe([(R(2.0), 0.0004), (R(2.0), -0.0045), (0.0, -0.0045)], seg, "plastic_black"),  # where the tube goes
    ]
    parts += [front(m.moved((0.0, vc, 0.0))) for m in fitting]
    vent = R(2.9)
    parts += [rear(m) for m in _recess((-flat, flat, v0, v1), _loop_circle(0.0, vc, vent + lip, 40), _loop_circle(0.0, vc, vent, 40), 0.001, lip, "aluminium_dark")]
    silencer = [
        lathe([(0.0, -0.001), (R(2.8), -0.001), (R(2.8), -0.0004), (R(2.5), -0.00015), (R(0.9), -0.00015), (R(0.9), -0.0005), (0.0, -0.0005)], seg, "bronze_sintered"),
    ]
    parts += [rear(m.moved((0.0, vc, 0.0))) for m in silencer]
    # The indicator of the vacuum switch on +x, a rating label on -x.
    lamp_y, lamp_z = -0.3 * flat, 0.68 * top
    lamp = [
        lathe([(R(1.25), -0.0002), (R(1.25), 0.00025), (R(1.05), 0.0004), (R(0.8), 0.0004)], 24, "steel_dark"),
        lathe([(R(0.8), 0.0002), (R(0.78), 0.00045), (R(0.6), 0.00062), (R(0.3), 0.0007), (0.0, 0.00072)], 24, "plastic_red"),
    ]
    parts += [_frame(m, (hb, lamp_y, lamp_z), (0, 1, 0), (0, 0, 1), (1, 0, 0)) for m in lamp]
    trim = [lathe([(R(1.1), -0.0002), (R(1.1), 0.0002), (R(0.95), 0.00035), (0.0, 0.00035)], 24, "brass"), box((R(1.7), R(0.32), 0.0002), 0.0, "steel_dark").moved((0, 0, 0.0003))]
    parts += [_frame(m, (hb, 0.45 * flat, 0.3 * top), (0, 1, 0), (0, 0, 1), (1, 0, 0)) for m in trim]
    parts.append(box((0.00024, 1.5 * flat, 0.46 * top), 0.00008, "label").moved((-hb, 0.0, 0.52 * top)))
    for row, (span, shift, ink) in enumerate(((1.1, -0.1, "plastic_black"), (0.7, -0.3, "plastic_black"), (0.9, -0.2, "plastic_black"), (1.25, 0.0, "plastic_blue"))):
        parts.append(box((0.0001, span * flat, 0.045 * top), 0.0, ink).moved((-hb - 0.00017, shift * flat, (0.66 - 0.085 * row) * top)))
    # The nipple: shoulder, hex, thread.
    parts.append(turned([(3.0, 9.4), (5.2, 9.4), (5.2, 10.0), (4.9, 10.3), (3.0, 10.3)], "nickel"))
    hexagon, _ = _prism(circle(R(6.3), 6), Z(10.3), Z(13.0), "nickel", R(0.45))
    parts += hexagon
    thread = [(3.6, 12.9)]
    for k in range(4):
        thread += [(3.6, 13.05 + 0.5 * k), (4.0, 13.3 + 0.5 * k)]
    thread += [(3.6, 15.05), (3.0, 15.05)]
    parts.append(turned(thread, "nickel"))
    # The level compensator: seats, plunger, spring.
    parts.append(turned([(2.6, 14.9), (5.0, 14.9), (5.2, 15.1), (5.2, 15.5), (5.0, 15.7), (2.6, 15.7)], "nickel"))
    parts.append(turned([(0.0, 15.6), (2.6, 15.6), (2.6, 21.7), (0.0, 21.7)], "steel"))
    parts.append(_helix(R(3.95), R(0.45), Z(15.7), Z(21.6), 4.5, "spring_steel"))
    neck = 4.38  # the cup's neck is pushed over this
    parts.append(turned([(2.6, 21.6), (5.2, 21.6), (5.6, 22.0), (5.6, 22.7), (5.3, 23.0), (neck, 23.0), (neck, 24.7), (neck - 0.3, 25.0), (1.6, 25.0), (1.6, 21.0), (0.0, 21.0)], "nickel"))
    parts.append(cylinder(R(1.58), 0.0004, 0.0, 24, "plastic_black").moved((0, 0, Z(21.4))))
    # The bellows cup: neck, one whole convolution, the lip; drawn as its mid-surface and thickened.
    radius, face = float(cup.size[0]), float(cup.pos[2] + cup.size[1] / 2)
    bottom = Z(23.2)
    control = [(5.3, 23.2), (5.3, 25.2), (11.6, 26.6), (5.6, 28.6), (9.8, 30.6), (13.0, 33.0)]
    mid = _fillet(control, [0.0, 1.2, 1.1, 1.1, 3.0, 0.0], step_deg=14.0)
    mid = np.column_stack([mid[:, 0] * 0.001 * kr, mid[:, 1] * 0.001 * kz])
    step = np.diff(mid, axis=0)
    run = np.linalg.norm(step, axis=1)
    step /= run[:, None]
    s = np.concatenate([[0.0], np.cumsum(run)]) / np.sum(run)
    wall = np.interp(s, [0.0, 0.06, 0.14, 0.75, 0.92, 1.0], [0.0017, 0.0017, 0.0011, 0.0010, 0.0007, 0.00045]) * kr
    tangent = np.concatenate([step[:1], step[:-1] + step[1:], step[-1:]])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    outer, inner = mid + normal * wall[:, None] / 2, mid - normal * wall[:, None] / 2
    tip = [mid[-1] + 0.5 * wall[-1] * (math.cos(a) * normal[-1] + math.sin(a) * tangent[-1]) for a in np.linspace(0.0, math.pi, 7)[1:-1]]
    skin = np.concatenate([outer, np.asarray(tip), inner[::-1]])
    # Hold the cup face and the cup radius exactly where the kit has them.
    skin[:, 1] = bottom + (skin[:, 1] - bottom) * (face - bottom) / (skin[:, 1].max() - bottom)
    skin[:, 0] *= radius / skin[:, 0].max()
    rubber = [_revolve(skin, 64, "rubber_blue"), lathe([(skin[-1][0], skin[-1][1]), (skin[0][0], skin[0][1])], 64, "rubber_blue")]
    # A moulded bead round the neck, as on the real thing.
    bead_z, bead_r = Z(23.9), skin[0][0]
    bead = [(bead_r - 0.0001, bead_z - 0.0005)] + [(bead_r + 0.00035 * math.sin(a), bead_z - 0.0005 * math.cos(a)) for a in np.linspace(0.0, math.pi, 8)[1:-1]] + [(bead_r - 0.0001, bead_z + 0.0005)]
    rubber.append(_revolve(bead, 64, "rubber_blue"))
    return {stem.group: parts, cup.group: rubber}
