"""What the rover parts look like: the driven wheel module and the ball caster.

``wheel_drive`` is a spur gearmotor of the 37 mm class (zinc gearbox with an offset output boss, a
plated motor can with its flux ring, a black encoder cap carrying a six pin header) bolted by its
face into a bent aluminium L-bracket, driving a machined five-spoke aluminium rim through a
set-screw hub, with a moulded rubber tyre whose tread blocks, grooves and shoulders are geometry.

``caster`` is a ball caster on a turned aluminium post: a round flange with counterbored screws, a
two-part black housing with its seam, snap windows and slits, and a white acetal ball.

Everything is sized from the collision shapes of ``kit.py``; only fasteners and wall thicknesses
are absolute.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, lathe, loft, rectangle, sphere

MM = 0.001

MATERIALS.setdefault("gearbox_zinc", ((0.72, 0.73, 0.74, 1.0), 0.70, 0.70, 0.10))  # die-cast and plated gearbox
PBR.setdefault("gearbox_zinc", (1.0, 0.46))
MATERIALS.setdefault("motor_can", ((0.64, 0.65, 0.67, 1.0), 0.85, 0.85, 0.14))  # nickel plated steel can
PBR.setdefault("motor_can", (1.0, 0.32))
MATERIALS.setdefault("pom_white", ((0.93, 0.93, 0.90, 1.0), 0.55, 0.70, 0.04))  # acetal ball
PBR.setdefault("pom_white", (0.0, 0.28))
MATERIALS.setdefault("connector_cream", ((0.86, 0.83, 0.72, 1.0), 0.30, 0.40, 0.02))  # nylon header housing
PBR.setdefault("connector_cream", (0.0, 0.50))
MATERIALS.setdefault("tyre_rubber", ((0.035, 0.035, 0.038, 1.0), 0.10, 0.12, 0.0))
PBR.setdefault("tyre_rubber", (0.0, 0.80))

_CACHE: dict = {}


# -- helpers ---------------------------------------------------------------------------------------


def _arr(points) -> np.ndarray:
    return np.asarray(points, dtype=float)


def _cat(meshes, material: str | None = None) -> Mesh:
    meshes = [m for m in meshes if m is not None and len(m.faces)]
    offset, vertices, faces = 0, [], []
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(faces), material or meshes[0].material)


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> list:
    """n + 1 points from angle a0 to a1 (degrees) about (cx, cy)."""
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]


def _obround(cx: float, cy: float, half: float, r: float, along: str = "x", n: int = 8) -> np.ndarray:
    if along == "x":
        return _arr(_arc(cx + half, cy, r, -90, 90, n) + _arc(cx - half, cy, r, 90, 270, n))
    return _arr(_arc(cx, cy + half, r, 0, 180, n) + _arc(cx, cy - half, r, 180, 360, n))


def _offset(loop, d: float) -> np.ndarray:
    """A counter-clockwise loop grown by d (shrunk when d < 0), corners mitred."""
    p = _arr(loop)
    e1, e2 = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
    e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-12)
    n1, n2 = np.stack([e1[:, 1], -e1[:, 0]], axis=1), np.stack([e2[:, 1], -e2[:, 0]], axis=1)
    b = n1 + n2
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return p + d * b / np.maximum(np.sum(b * n1, axis=1, keepdims=True), 0.35)


def _area2(p: np.ndarray) -> float:
    return float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _earclip(points) -> np.ndarray:
    """Ear clipping of a counter-clockwise polygon that may touch itself along bridges to its holes."""
    P = _arr(points)
    n = len(P)
    scale = max(float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1])), 1e-9)
    eps, same = 1e-11 * scale * scale, 1e-7 * scale
    idx, tris, start = list(range(n)), [], 0
    while len(idx) > 3:
        m = len(idx)
        Q = P[idx]
        clipped = False
        for step in range(m):
            k = (start + step) % m
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % m]
            A, B, C = P[a], P[b], P[c]
            if (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]) <= eps:
                continue
            d1 = (B[0] - A[0]) * (Q[:, 1] - A[1]) - (B[1] - A[1]) * (Q[:, 0] - A[0])
            d2 = (C[0] - B[0]) * (Q[:, 1] - B[1]) - (C[1] - B[1]) * (Q[:, 0] - B[0])
            d3 = (A[0] - C[0]) * (Q[:, 1] - C[1]) - (A[1] - C[1]) * (Q[:, 0] - C[0])
            inside = (d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)
            for corner in (A, B, C):
                inside &= np.abs(Q - corner).sum(axis=1) > same
            if inside.any():
                continue
            tris.append((a, b, c))
            del idx[k]
            start = max(k - 1, 0)
            clipped = True
            break
        if not clipped:
            def flat(k):
                A, B, C = P[idx[k - 1]], P[idx[k]], P[idx[(k + 1) % len(idx)]]
                return abs((B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]))

            del idx[min(range(len(idx)), key=flat)]
            start = 0
    if len(idx) == 3:
        tris.append(tuple(idx))
    return np.asarray(tris, dtype=int).reshape(-1, 3)


def _touches(a, b, S0, S1, tol: float) -> bool:
    keep = (np.abs(S0 - a).sum(1) > tol) & (np.abs(S0 - b).sum(1) > tol) & (np.abs(S1 - a).sum(1) > tol) & (np.abs(S1 - b).sum(1) > tol)
    S0, S1 = S0[keep], S1[keep]

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    return bool(np.any((orient(a, b, S0) * orient(a, b, S1) <= 0) & (orient(S0, S1, a) * orient(S0, S1, b) <= 0)))


def _tri_holes(outer, holes=()) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a counter-clockwise polygon with holes: (points, index triples). The holes are
    joined to the outline by bridges, so some points appear twice."""
    poly = [tuple(p) for p in _arr(outer)]
    holes = [_arr(h) for h in holes]
    holes = [h[::-1] if _area2(h) > 0 else h for h in holes]
    order = sorted(range(len(holes)), key=lambda i: -holes[i][:, 0].max())
    tol = 1e-7 * max(float(np.ptp(_arr(outer)[:, 0])), 1e-9)
    used: set = set()
    for step, hi in enumerate(order):
        H, Pp = holes[hi], np.array(poly)
        S0 = np.concatenate([Pp] + [holes[o] for o in order[step:]])
        S1 = np.concatenate([np.roll(Pp, -1, axis=0)] + [np.roll(holes[o], -1, axis=0) for o in order[step:]])
        dist = np.linalg.norm(Pp[:, None, :] - H[None, :, :], axis=2)
        found = None
        for flat in np.argsort(dist, axis=None)[:400]:
            i, j = divmod(int(flat), len(H))
            if tuple(Pp[i]) in used:
                continue
            if not _touches(Pp[i], H[j], S0, S1, tol):
                found = (i, j)
                break
        if found is None:
            raise ValueError("no bridge to a hole")
        i, j = found
        used.add(tuple(Pp[i]))
        used.add(tuple(H[j]))
        ring = [tuple(p) for p in H]
        poly = poly[: i + 1] + ring[j:] + ring[: j + 1] + poly[i:]
    P = np.array(poly)
    return P, _earclip(P)


def _ring(loop2, z: float) -> np.ndarray:
    loop2 = _arr(loop2)
    return np.column_stack([loop2, np.full(len(loop2), float(z))])


def _circle3(r: float, n: int, z: float, start_deg: float = 0.0) -> np.ndarray:
    return _ring(circle(r, n, start_deg), z)


def _band(A, B, material: str, smooth: bool = True, closed: bool = True) -> Mesh:
    """The strip between two loops of equal length, ordered as two steps of a lathe profile."""
    A, B = _arr(A), _arr(B)
    n = len(A)
    i = np.arange(n if closed else n - 1)
    j = (i + 1) % n
    if smooth:
        return Mesh(np.concatenate([A, B]), np.concatenate([np.column_stack([i, j, n + j]), np.column_stack([i, n + j, n + i])]), material)
    vertices = np.stack([A[i], A[j], B[j], B[i]], axis=1).reshape(-1, 3)
    base = 4 * np.arange(len(i))
    return Mesh(vertices, np.concatenate([np.column_stack([base, base + 1, base + 2]), np.column_stack([base, base + 2, base + 3])]), material)


def _bands(loops, material: str, smooth: bool = True, closed: bool = True) -> Mesh:
    return _cat([_band(a, b, material, smooth, closed) for a, b in zip(loops[:-1], loops[1:])], material)


def _fan(loop, centre, material: str) -> Mesh:
    loop = _arr(loop)
    n = len(loop)
    i = np.arange(n)
    return Mesh(np.concatenate([loop, _arr([centre])]), np.column_stack([i, (i + 1) % n, np.full(n, n)]), material)


def _flat(P, T, z: float, material: str, flip: bool = False) -> Mesh:
    return Mesh(_ring(P, z), (T[:, ::-1] if flip else T).copy(), material)


def _plate(outer, holes=(), z0: float = 0.0, z1: float = 0.001, material: str = "aluminium", bevel: float = 0.0003, hole_bevel: float = 0.00015) -> Mesh:
    """A plate between z0 and z1 with through holes, its outline and its holes edge-broken."""
    outer, holes = _arr(outer), [_arr(h) for h in holes]
    face_o = _offset(outer, -bevel) if bevel > 0 else outer
    face_h = [_offset(h, hole_bevel) if hole_bevel > 0 else h for h in holes]
    P, T = _tri_holes(face_o, face_h)
    parts = [_flat(P, T, z1, material), _flat(P, T, z0, material, flip=True)]
    if bevel > 0:
        parts.append(_bands([_ring(face_o, z0), _ring(outer, z0 + bevel), _ring(outer, z1 - bevel), _ring(face_o, z1)], material))
    else:
        parts.append(_band(_ring(outer, z0), _ring(outer, z1), material))
    for h, fh in zip(holes, face_h):
        if hole_bevel > 0:
            parts.append(_bands([_ring(fh, z1), _ring(h, z1 - hole_bevel), _ring(h, z0 + hole_bevel), _ring(fh, z0)], material))
        else:
            parts.append(_band(_ring(h, z1), _ring(h, z0), material))
    return _cat(parts, material)


def _disc_up(r: float, z: float, material: str, segments: int = 16) -> Mesh:
    return lathe([(r, z), (0, z)], segments, material)


def _socket_screw(head_r: float, head_h: float, af: float, depth: float, style: str = "cap", material: str = "screw", segments: int = 24) -> Mesh:
    """The head of a socket screw standing on z = 0, with a real hexagonal socket."""
    rs = 1.14 * af / 2 / math.cos(math.radians(30))
    c = 0.14 * head_r
    if style == "button":
        profile = [(0, 0), (head_r, 0), (head_r, 0.22 * head_h)]
        for k in range(1, 5):
            a = math.radians(90.0 * k / 4)
            profile.append((rs * 1.25 + (head_r - rs * 1.25) * math.cos(a), 0.22 * head_h + 0.78 * head_h * math.sin(a)))
        profile.append((rs, head_h))
    else:
        profile = [(0, 0), (head_r, 0), (head_r, head_h - c), (head_r - 0.3 * c, head_h - 0.3 * c), (head_r - c, head_h), (rs, head_h)]
    angles = 2 * math.pi * np.arange(segments) / segments
    hexr = (af / 2) / np.cos((np.degrees(angles) % 60.0 - 30.0) * math.pi / 180.0)
    rim = np.column_stack([rs * np.cos(angles), rs * np.sin(angles), np.full(segments, head_h)])
    top = np.column_stack([hexr * np.cos(angles), hexr * np.sin(angles), np.full(segments, head_h - 0.12 * af)])
    bottom = top.copy()
    bottom[:, 2] = head_h - depth
    return _cat([lathe(profile, segments, material), _band(rim, top, material, smooth=False), _band(top, bottom, material, smooth=False), _fan(bottom, (0, 0, head_h - depth), material)], material)


def _cap_screw(d: float, material: str = "screw") -> Mesh:
    """Socket head cap screw of thread size d (head 1.83 d wide, d tall)."""
    return _socket_screw(0.915 * d, d, 0.83 * d, 0.5 * d, "cap", material)


def _button_screw(d: float, material: str = "screw") -> Mesh:
    return _socket_screw(0.95 * d, 0.5 * d, 0.67 * d, 0.3 * d, "button", material)


def _revolve_field(profile, thetas, inset, material: str) -> Mesh:
    """A turned surface with relief: the (r, z) profile (running as a lathe profile does) swept through
    the angles ``thetas``, each point pushed in along the profile's normal by ``inset[i, j]``."""
    prof, thetas, inset = _arr(profile), _arr(thetas), _arr(inset)
    n, m = len(thetas), len(prof)
    tangent = np.roll(prof, -1, axis=0) - np.roll(prof, 1, axis=0)
    tangent[0], tangent[-1] = prof[1] - prof[0], prof[-1] - prof[-2]
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    r = prof[None, :, 0] - inset * normal[None, :, 0]
    z = prof[None, :, 1] - inset * normal[None, :, 1]
    vertices = np.stack([r * np.cos(thetas)[:, None], r * np.sin(thetas)[:, None], z], axis=2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    i2 = (i + 1) % n
    a, b, c, d = i * m + j, i2 * m + j, i2 * m + j + 1, i * m + j + 1
    return Mesh(vertices, np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]), material)


def _groove(theta, centres_period: float, phase: float, half_top: float, half_bottom: float) -> np.ndarray:
    """0 outside a groove, 1 on its floor, for grooves every ``centres_period`` radians."""
    delta = np.abs((theta - phase + centres_period / 2) % centres_period - centres_period / 2)
    return np.clip((half_top - delta) / (half_top - half_bottom), 0.0, 1.0)


def _band_with_hole(R: float, z0: float, z1: float, segments: int, k0: int, k1: int, hole_r: float, material: str, hole_segments: int = 16) -> tuple[Mesh, np.ndarray]:
    """A cylindrical band about Z with one radial round hole in the middle of the segments k0..k1.
    Returns the band and the loop of the hole's edge (counter-clockwise seen from outside)."""
    theta = 2 * math.pi * np.arange(segments) / segments
    ring = np.concatenate([np.column_stack([R * np.cos(theta), R * np.sin(theta), np.full(segments, z)]) for z in (z0, z1)])
    faces = []
    for k in range(segments):
        if k0 <= k < k1:
            continue
        j = (k + 1) % segments
        faces += [(k, j, segments + j), (k, segments + j, segments + k)]
    quads = Mesh(ring, np.asarray(faces, dtype=int), material)
    outline = [(R * theta[k], z0) for k in range(k0, k1 + 1)] + [(R * theta[k], z1) for k in range(k1, k0 - 1, -1)]
    mid, zc = 0.5 * (theta[k0] + theta[k1]), 0.5 * (z0 + z1)
    hole = circle(hole_r, hole_segments, 11.0)
    hole_flat = np.column_stack([R * (mid + np.arcsin(hole[:, 0] / R)), zc + hole[:, 1]])
    P, T = _tri_holes(outline, [hole_flat])

    def wrap(flat):
        return np.column_stack([R * np.cos(flat[:, 0] / R), R * np.sin(flat[:, 0] / R), flat[:, 1]])

    return _cat([quads, Mesh(wrap(P), T, material)], material), wrap(hole_flat)


def _spin(mesh: Mesh, degrees: float) -> Mesh:
    return mesh.moved((0, 0, 0), (0, 0, degrees))


# -- the driven wheel ------------------------------------------------------------------------------


def _bracket(width: float, y_free: float, y_face: float, z0: float, arch_z: float, arch_r: float, slot_z: tuple, slot_r: float, t: float, material: str = "aluminium") -> Mesh:
    """A bent sheet L-bracket: a flange lying on z = z0 from y_free to the bend, and a plate standing
    with its outer face at y_face, arched about z = arch_z, with an obround opening for the gearbox
    boss. Made as a flat pattern (x, developed length u, depth d) and then bent."""
    ri = 1.5 * MM
    ro = ri + t
    bevel, hole_bevel = 0.25 * MM, 0.2 * MM
    half = width / 2
    uf = (y_face - ro) - y_free  # flat run of the flange, measured on the outside
    arc = ro * math.pi / 2
    steps = 8

    def u_of(z):
        return uf + arc + (z - z0 - ro)

    ua, ub = uf - 0.4 * MM, uf + arc + 0.4 * MM
    rows = [ua] + [uf + arc * k / steps for k in range(steps + 1)] + [ub]
    corner = 3.0 * MM
    seg_bottom = [(-half, ua)] + _arc(-half + corner, corner, corner, 180, 270, 5) + _arc(half - corner, corner, corner, 270, 360, 5) + [(half, ua)]
    seg_right = [(half, u) for u in rows[1:-1]]
    uc, u_t0 = u_of(arch_z), u_of(z0 + ro + 7.0 * MM)
    reach = math.hypot(half, uc - u_t0)
    beta = math.degrees(math.atan2(u_t0 - uc, half) + math.acos(min(1.0, arch_r / reach)))
    seg_top = [(half, ub), (half, u_t0)] + _arc(0.0, uc, arch_r, beta, 180.0 - beta, 30) + [(-half, u_t0), (-half, ub)]
    seg_left = [(-half, u) for u in reversed(rows[1:-1])]
    loop = _arr(seg_bottom + seg_right + seg_top + seg_left)
    inset = _offset(loop, -bevel)
    zone_a = inset[: len(seg_bottom)]
    zone_c = inset[len(seg_bottom) + len(seg_right) : len(seg_bottom) + len(seg_right) + len(seg_top)]
    holes_a = [_obround(0.0, 5.5 * MM, 5.0 * MM, 1.7 * MM, "x", 6)]
    holes_c = [_obround(0.0, u_of(0.5 * (slot_z[0] + slot_z[1])), 0.5 * (slot_z[1] - slot_z[0]), slot_r, "u", 12)]
    parts = []
    for zone, holes in ((zone_a, holes_a), (zone_c, holes_c)):
        grown = [_offset(h, hole_bevel) for h in holes]
        P, T = _tri_holes(zone, grown)
        parts += [_flat(P, T, t, material), _flat(P, T, 0.0, material, flip=True)]
        for h, g in zip(holes, grown):
            parts.append(_bands([_ring(g, t), _ring(h, t - hole_bevel), _ring(h, hole_bevel), _ring(g, 0.0)], material))
    xs = half - bevel
    for d, up in ((t, True), (0.0, False)):
        grid = np.array([[sx * xs, u, d] for u in rows for sx in (-1.0, 1.0)])
        k = 2 * np.arange(len(rows) - 1)
        quads = np.concatenate([np.column_stack([k, k + 1, k + 3]), np.column_stack([k, k + 3, k + 2])])
        parts.append(Mesh(grid, quads if up else quads[:, ::-1], material))
    parts.append(_bands([_ring(inset, 0.0), _ring(loop, bevel), _ring(loop, t - bevel), _ring(inset, t)], material))
    flat = _cat(parts, material)
    x, u, d = flat.vertices[:, 0], flat.vertices[:, 1], flat.vertices[:, 2]
    a = np.clip((u - uf) / ro, 0.0, math.pi / 2)
    y = np.where(u <= uf, y_free + u, np.where(u >= uf + arc, y_face - d, (y_face - ro) + (ro - d) * np.sin(a)))
    z = np.where(u <= uf, d, np.where(u >= uf + arc, ro + (u - uf - arc), ro - (ro - d) * np.cos(a)))
    return Mesh(np.column_stack([x, y, z + z0]), flat.faces, material)


def _gearmotor(Rg: float, length: float, offset: float, boss_len: float) -> list[Mesh]:
    """Spur gearmotor about Z with its gearbox face on z = 0 and everything else behind it; the
    output boss stands on the face at y = -offset."""
    out = []
    conn = 1.4 * MM
    Lg, Lk = 0.38 * (length - conn), 4.6 * MM
    Lm = length - conn - Lg - Lk
    Rc, seg = Rg - 1.6 * MM, 72
    Rk = Rc - 0.4 * MM
    g = 0.25 * MM
    # gearbox: a drawn cup with the face plate rolled in at the front and the motor plate at the back
    out.append(lathe([(0, -Lg), (Rg - 0.5 * MM, -Lg), (Rg, -Lg + 0.5 * MM), (Rg, -Lg + 2.3 * MM), (Rg - g, -Lg + 2.45 * MM), (Rg - g, -Lg + 2.8 * MM), (Rg, -Lg + 2.95 * MM),
                      (Rg, -2.3 * MM), (Rg - g, -2.15 * MM), (Rg - g, -1.8 * MM), (Rg, -1.65 * MM), (Rg, -0.5 * MM), (Rg - 0.5 * MM, 0), (0, 0)], seg, "gearbox_zinc"))
    # output boss with its bronze bushing
    br = 6.0 * MM
    out.append(lathe([(0, -0.3 * MM), (br, -0.3 * MM), (br, boss_len - 0.4 * MM), (br - 0.4 * MM, boss_len), (4.35 * MM, boss_len), (4.35 * MM, boss_len - 0.25 * MM), (0, boss_len - 0.25 * MM)], 40, "gearbox_zinc").moved((0, -offset, 0)))
    out.append(lathe([(3.05 * MM, boss_len - 0.6 * MM), (4.3 * MM, boss_len - 0.6 * MM), (4.3 * MM, boss_len - 0.2 * MM), (4.15 * MM, boss_len - 0.08 * MM), (3.2 * MM, boss_len - 0.08 * MM), (3.05 * MM, boss_len - 0.2 * MM), (3.05 * MM, boss_len - 0.6 * MM)], 40, "brass").moved((0, -offset, 0)))
    # motor can, pushed a little into the gearbox so no faces coincide, and its split flux ring
    zr = -Lg - Lm
    fillet = [(Rc - 1.2 * MM + 1.2 * MM * math.sin(a), zr + 1.2 * MM - 1.2 * MM * math.cos(a)) for a in np.linspace(0, math.pi / 2, 5)]
    out.append(lathe([(0, zr)] + fillet + [(Rc, -Lg + 0.4 * MM), (0, -Lg + 0.4 * MM)], seg, "motor_can"))
    split, ht, hb = math.radians(215.0), 0.9 * MM / Rc, 0.6 * MM / Rc
    thetas = np.sort(np.concatenate([2 * math.pi * np.arange(seg) / seg, split + np.array([-ht, -hb, hb, ht])]) % (2 * math.pi))
    thetas = thetas[np.concatenate([[True], np.diff(thetas) > 1e-4])]
    delta = np.abs((thetas - split + math.pi) % (2 * math.pi) - math.pi)
    gap = np.clip((ht - delta) / (ht - hb), 0.0, 1.0)
    ring = [(Rc - 0.2 * MM, zr + 2.2 * MM), (Rc + 0.38 * MM, zr + 2.5 * MM), (Rc + 0.38 * MM, -Lg - 1.6 * MM), (Rc - 0.2 * MM, -Lg - 1.3 * MM)]
    out.append(_revolve_field(ring, thetas, 0.6 * MM * gap[:, None] * np.array([0.0, 1.0, 1.0, 0.0])[None, :], "motor_can"))
    # the staked tabs that hold the can to the gearbox plate
    for deg in (115.0, 295.0):
        out.append(box((2.4 * MM, 0.9 * MM, 1.1 * MM), 0.25 * MM, "motor_can").moved((0, Rc + 0.05 * MM, -Lg - 0.55 * MM)).moved((0, 0, 0), (0, 0, deg)))
    # encoder cap: black moulding with a raised land carrying the header
    zk = zr - Lk
    round_k = [(Rk - 1.1 * MM + 1.1 * MM * math.sin(a), zk + 0.3 * MM + 1.1 * MM - 1.1 * MM * math.cos(a)) for a in np.linspace(0, math.pi / 2, 5)]
    land = 0.62 * Rk
    out.append(lathe([(0, zk), (land, zk), (land + 0.3 * MM, zk + 0.3 * MM)] + round_k + [(Rk, zr - 0.25 * MM), (Rk - 0.25 * MM, zr), (Rc - 1.6 * MM, zr), (Rc - 1.6 * MM, zr + 0.3 * MM), (0, zr + 0.3 * MM)], seg, "plastic_black"))
    # the cap's two snap windows on its side
    for deg in (20.0, 200.0):
        out.append(box((3.2 * MM, 0.8 * MM, 1.6 * MM), 0.2 * MM, "plastic_black").moved((0, Rk - 0.15 * MM, zr - 1.5 * MM)).moved((0, 0, 0), (0, 0, deg)))
    # six pin header (1 mm pitch), its cavity and pins modelled
    cw, cd, ch = 8.0 * MM, 3.0 * MM, conn + 0.3 * MM
    header = [_plate(rectangle(cw, cd, 0.35 * MM, 2), [rectangle(cw - 1.2 * MM, cd - 1.3 * MM, 0.15 * MM, 1)], 0.0, ch, "connector_cream", 0.15 * MM, 0.08 * MM),
              box((cw - 0.9 * MM, cd - 1.0 * MM, 0.2 * MM), 0.0, "connector_cream").moved((0, 0, 0.45 * MM))]
    header += [box((0.32 * MM, 0.32 * MM, 0.9 * MM), 0.06 * MM, "gold").moved(((k - 2.5) * 1.0 * MM, 0, 0.95 * MM)) for k in range(6)]
    header.append(box((1.2 * MM, 0.5 * MM, ch - 0.5 * MM), 0.1 * MM, "connector_cream").moved((0, cd / 2 + 0.1 * MM, 0.5 * (ch - 0.5 * MM))))  # polarising key
    out += [m.moved((0, 0, 0), (180.0, 0, 0)).moved((0, 0.30 * Rk, zk + 0.3 * MM)) for m in header]
    return out


def _tyre(R: float, W: float, lip_r: float, flange_in: float, material: str = "tyre_rubber") -> Mesh:
    """Moulded tyre about Z between z = 0 and W: flat crown at exactly R, rounded shoulders, two
    staggered rows of tread blocks either side of a centre groove, bars on the outer side wall."""
    rs, e = 3.4 * MM, 0.2 * MM
    pitches = 36
    depth, centre_depth = 1.3 * MM, 1.5 * MM
    gt, gb = 1.0 * MM, 0.6 * MM
    side = [(lip_r - 1.1 * MM, flange_in + 0.15 * MM, 0.0), (lip_r + 0.1 * MM, flange_in + 0.1 * MM, 0.0), (lip_r + 0.3 * MM, 1.3 * MM, 0.0), (lip_r + 0.62 * MM, 0.78 * MM, 0.0), (lip_r + 0.95 * MM, 0.5 * MM, 0.0),
            (lip_r + 1.1 * MM, 0.42 * MM, 1.0), (lip_r + 1.5 * MM, 0.3 * MM, 1.0), (lip_r + 1.68 * MM, 0.24 * MM, 0.0)]
    low = [(r, z, 0.0) for r, z, _bar in side[:5]] + [(R - rs, e, 0.0)]
    high = [(R - rs, W - e, 0.0)] + [(r, W - z, bar) for r, z, bar in reversed(side)]
    arc_lo = [(R - rs + rs * math.cos(math.radians(a)), e + rs + rs * math.sin(math.radians(a)), 0.0) for a in (-72, -54, -36, -18, 0)]
    arc_hi = [(R - rs + rs * math.cos(math.radians(a)), W - e - rs + rs * math.sin(math.radians(a)), 0.0) for a in (0, 18, 36, 54, 72)]
    crown = [(R, W / 2 - gt, 0.0), (R, W / 2 - gb, 0.0), (R, W / 2 + gb, 0.0), (R, W / 2 + gt, 0.0)]
    points = low + arc_lo + crown + arc_hi + high
    prof = _arr([(r, z) for r, z, _ in points])
    bar = _arr([b for _, _, b in points])
    on_crown = np.zeros(len(points))
    on_crown[len(low) + len(arc_lo) - 1 : len(low) + len(arc_lo) + len(crown) + 1] = 1.0
    fade = np.clip((prof[:, 0] - (R - rs - 0.1 * MM)) / (1.6 * MM), 0.0, 1.0)
    centre = np.clip((gt - np.abs(prof[:, 1] - W / 2)) / (gt - gb), 0.0, 1.0) * on_crown
    pitch = 2 * math.pi / pitches
    at, ab = 0.8 * MM / R, 0.45 * MM / R
    offs = np.array([-at, -ab, ab, at])
    thetas = np.sort(np.concatenate([(k + phase) * pitch + offs for k in range(pitches) for phase in (0.0, 0.5)]) % (2 * math.pi))
    g_low, g_high = _groove(thetas, pitch, 0.0, at, ab), _groove(thetas, pitch, 0.5 * pitch, at, ab)
    is_low = (prof[:, 1] < W / 2).astype(float)
    lateral = depth * fade[None, :] * (g_low[:, None] * is_low[None, :] + g_high[:, None] * (1.0 - is_low[None, :]))
    which = np.round((thetas - 0.5 * pitch) / pitch).astype(int) % pitches
    marked = ((which % 18) < 5).astype(float)
    inset = np.maximum(lateral, centre_depth * centre[None, :]) - 0.3 * MM * bar[None, :] * (g_high * marked)[:, None]
    return _revolve_field(prof, thetas, inset, material)


def _wheel(R: float, W: float, shaft_from: float) -> list[Mesh]:
    """The wheel about Z, its inner face on z = 0 and its outer face on z = W; the shaft starts at
    z = shaft_from (negative: it comes from the gearbox)."""
    out = []
    lip_r = R - 5.4 * MM
    seat_r, bore_r = lip_r - 2.0 * MM, lip_r - 4.1 * MM
    f0, f1 = 0.6 * MM, 1.8 * MM
    out.append(_tyre(R, W, lip_r, f1))
    c = 0.4 * MM
    out.append(lathe([(bore_r + c, f0), (lip_r - c, f0), (lip_r, f0 + c), (lip_r, f1 - 0.3 * MM), (lip_r - 0.3 * MM, f1), (seat_r, f1), (seat_r, W - f1), (lip_r - 0.3 * MM, W - f1), (lip_r, W - f1 + 0.3 * MM),
                      (lip_r, W - f0 - c), (lip_r - c, W - f0), (bore_r + c, W - f0), (bore_r, W - f0 - c),
                      (bore_r, f0 + c), (bore_r + c, f0)], 96, "aluminium"))
    # the dished centre: a disc with a pilot bore and four counterbored screws, five spokes out to the barrel
    disc_r, d0, d1 = 0.33 * R, W - 6.8 * MM, W - 2.4 * MM
    cb_r, cb_c, pilot = 2.55 * MM, 7.5 * MM, 3.6 * MM
    cb_at = [(cb_c * math.cos(math.radians(a)), cb_c * math.sin(math.radians(a))) for a in (45, 135, 225, 315)]
    out.append(_plate(circle(disc_r, 64, 2.0), [circle(pilot, 20, 5.0)] + [circle(cb_r, 16, 9.0) + _arr(p) for p in cb_at], d0, d1, "aluminium", 0.5 * MM, 0.15 * MM))
    floor = d1 - 2.75 * MM
    for x, y in cb_at:
        out.append(_disc_up(cb_r + 0.1 * MM, floor, "aluminium").moved((x, y, 0)))
        out.append(_cap_screw(2.5 * MM).moved((x, y, floor)))
    spokes = 5
    sections = [(0.80 * disc_r, 5.4, d0 + 0.2 * MM, d1 - 0.5 * MM), (1.02 * disc_r, 4.3, d0 + 0.25 * MM, d1 - 0.5 * MM), (1.25 * disc_r, 3.3, d0 + 0.5 * MM, d1 - 0.35 * MM),
                (0.5 * (disc_r + bore_r) + 1.5 * MM, 2.8, d0 + 1.0 * MM, d1 + 0.2 * MM), (bore_r - 2.2 * MM, 3.1, d0 + 1.5 * MM, d1 + 0.7 * MM), (bore_r - 0.7 * MM, 4.2, d0 + 1.7 * MM, d1 + 0.9 * MM), (bore_r + 1.0 * MM, 5.6, d0 + 1.8 * MM, d1 + 1.0 * MM)]
    spoke = loft([(rectangle(2 * hw * MM, a1 - a0, 1.0 * MM, 3) + _arr((0.0, 0.5 * (a0 + a1))), r) for r, hw, a0, a1 in sections], "aluminium", smooth=True, cap=False)
    spoke = Mesh(spoke.vertices[:, [2, 0, 1]], spoke.faces, "aluminium")
    out += [_spin(spoke, 90.0 + 360.0 * k / spokes) for k in range(spokes)]
    # set-screw hub on the inside of the disc
    hub_r, flange_r, h0 = 6.5 * MM, 0.9 * disc_r, 2.4 * MM
    hz0, hz1 = h0 + 1.9 * MM, h0 + 5.3 * MM
    fl = d0 - 3.0 * MM
    out.append(lathe([(3.02 * MM, h0), (hub_r - 0.4 * MM, h0), (hub_r, h0 + 0.4 * MM), (hub_r, hz0)], 64, "aluminium"))
    band, edge = _band_with_hole(hub_r, hz0, hz1, 64, 45, 51, 1.5 * MM, "aluminium")
    out.append(band)
    axis = np.array([0.0, -1.0, 0.0])
    out.append(_band(edge, edge - axis * 2.6 * MM, "aluminium"))
    out.append(_socket_screw(1.42 * MM, 2.0 * MM, 1.5 * MM, 1.1 * MM, "cap", "steel_dark", 12).moved((0, 0, 0), (90.0, 0, 0)).moved((0, -(hub_r - 2.7 * MM), 0.5 * (hz0 + hz1))))
    out.append(lathe([(hub_r, hz1), (hub_r, fl - 0.4 * MM), (hub_r + 0.4 * MM, fl), (flange_r - 0.4 * MM, fl), (flange_r, fl + 0.4 * MM), (flange_r, d0 + 0.3 * MM)], 64, "aluminium"))
    out.append(lathe([(pilot - 0.05 * MM, d1 - 1.4 * MM), (pilot - 0.05 * MM, d1 - 1.1 * MM), (pilot - 0.3 * MM, d1 - 0.9 * MM), (3.02 * MM, d1 - 0.9 * MM)], 32, "aluminium"))
    # ground steel shaft with its chamfer and centre mark
    s1 = d1 - 0.6 * MM
    out.append(lathe([(0, shaft_from), (3.0 * MM, shaft_from), (3.0 * MM, s1 - 0.35 * MM), (2.65 * MM, s1), (0.9 * MM, s1), (0.45 * MM, s1 - 0.4 * MM), (0, s1 - 0.4 * MM)], 40, "steel"))
    return out


@model("wheel_drive")
def wheel_drive(part_type: str, params: dict, build) -> dict:
    motor = next(g for g in build.geoms if g.group == "motor")
    wheel = next(g for g in build.geoms if g.group == "wheel")
    key = (part_type, tuple(motor.size), tuple(motor.pos), tuple(wheel.size), tuple(wheel.pos))
    if key in _CACHE:
        return {group: list(meshes) for group, meshes in _CACHE[key].items()}
    bx, by, bz = (float(v) for v in motor.size)
    mx, my, mz = (float(v) for v in motor.pos)
    R, W = float(wheel.size[0]), float(wheel.size[1])
    wx, wy, wz = (float(v) for v in wheel.pos)
    y_lo, y_hi, z_lo, z_hi = my - by / 2, my + by / 2, mz - bz / 2, mz + bz / 2
    y_in = wy - W / 2  # the wheel's inner face

    t = 2.5 * MM  # bracket sheet
    offset = 7.0 * MM  # output shaft off the gearbox centre, as on the 37 mm class
    zc = wz - offset
    Rg = min(z_hi - zc, bx / 2 - 3.0 * MM)
    y_face = y_hi - t  # gearbox face = inside of the bracket plate
    boss_len = t + 1.8 * MM
    rear = y_lo - 1.9 * MM
    fixed = []
    fixed.append(_bracket(bx, y_lo, y_hi, z_lo, zc, Rg + 1.8 * MM, (zc + 1.5 * MM, wz + 0.6 * MM), 6.9 * MM, t).moved((mx, 0, 0)))
    seat = y_face - 0.05 * MM
    fixed += [m.moved((mx, seat, zc), (-90.0, 0, 0)) for m in _gearmotor(Rg, seat - rear, offset, boss_len + 0.05 * MM)]
    # plate to gearbox: four button head screws on the 26 mm circle; flange to chassis: four cap screws
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            fixed.append(_button_screw(3.0 * MM).moved((0, 0, 0), (-90.0, 0, 0)).moved((mx + sx * 13.0 * MM * math.cos(math.radians(35.0)), y_hi, zc + sz * 13.0 * MM * math.sin(math.radians(35.0)))))
        for y in (y_lo + 5.5 * MM, y_hi - t - 7.5 * MM):
            fixed.append(lathe([(1.7 * MM, 0), (3.4 * MM, 0), (3.5 * MM, 0.1 * MM), (3.5 * MM, 0.45 * MM), (3.4 * MM, 0.55 * MM), (1.7 * MM, 0.55 * MM)], 24, "steel").moved((mx + sx * (bx / 2 - 5.0 * MM), y, z_lo + t)))
            fixed.append(_cap_screw(3.0 * MM).moved((mx + sx * (bx / 2 - 5.0 * MM), y, z_lo + t + 0.55 * MM)))

    shaft_from = (y_hi + boss_len - t + 0.05 * MM) - y_in
    turning = [m.moved((wx, y_in, wz), (-90.0, 0, 0)) for m in _wheel(R, W, shaft_from)]
    _CACHE[key] = {"motor": fixed, "wheel": turning}
    return {"motor": list(fixed), "wheel": list(turning)}


# -- the caster ------------------------------------------------------------------------------------


@model("caster")
def caster(part_type: str, params: dict, build) -> dict:
    post = next(g for g in build.geoms if g.shape == "cylinder")
    ball = next(g for g in build.geoms if g.shape == "sphere")
    key = (part_type, tuple(post.size), tuple(post.pos), tuple(ball.size), tuple(ball.pos))
    if key in _CACHE:
        return {group: list(meshes) for group, meshes in _CACHE[key].items()}
    rc, rb = float(post.size[0]), float(ball.size[0])
    z0 = float(post.pos[2]) - float(post.size[1]) / 2
    zb = float(ball.pos[2])
    cx, cy = float(ball.pos[0]), float(ball.pos[1])
    out = []
    # flange with four counterbored M2 cap screws
    Rf, tf = rb + 1.8 * MM, z0 + 3.0 * MM
    cb_r = 2.15 * MM
    cb_c = Rf - 0.4 * MM - cb_r - 0.65 * MM
    at = [(cb_c * math.cos(math.radians(a)), cb_c * math.sin(math.radians(a))) for a in (45, 135, 225, 315)]
    out.append(_plate(circle(Rf, 72, 2.5), [circle(cb_r, 16, 9.0) + _arr(p) for p in at], z0, tf, "aluminium", 0.4 * MM, 0.15 * MM))
    for x, y in at:
        out.append(_disc_up(cb_r + 0.1 * MM, tf - 2.25 * MM, "aluminium").moved((x, y, 0)))
        out.append(_cap_screw(2.0 * MM).moved((x, y, tf - 2.25 * MM)))
    # turned post: a neck that clears the screw heads, then the full diameter with two tool grooves
    Rs = rb + 1.8 * MM  # outside of the ball housing
    collar = rc + 1.8 * MM
    z_join = zb - math.sqrt(Rs**2 - (collar + 0.1 * MM) ** 2)
    neck = cb_c - cb_r - 0.55 * MM
    gz = z_join - 5.0 * MM
    out.append(lathe([(neck + 0.5 * MM, tf), (neck + 0.15 * MM, tf + 0.15 * MM), (neck, tf + 0.5 * MM), (neck, tf + 4.5 * MM), (rc - 0.5 * MM, tf + 6.0 * MM), (rc, tf + 6.5 * MM),
                      (rc, tf + 9.0 * MM), (rc - 0.35 * MM, tf + 9.2 * MM), (rc - 0.35 * MM, tf + 9.9 * MM), (rc, tf + 10.1 * MM),
                      (rc, gz), (rc - 0.35 * MM, gz + 0.2 * MM), (rc - 0.35 * MM, gz + 0.9 * MM), (rc, gz + 1.1 * MM), (rc, z_join - 1.0 * MM), (0, z_join - 1.0 * MM)], 72, "aluminium"))

    # housing: a shell about the ball, split at its equator, with slits below and snap windows above
    def on_shell(phi):
        return (Rs * math.sin(math.radians(phi)), zb - Rs * math.cos(math.radians(phi)))

    phi0 = math.degrees(math.asin((collar + 0.1 * MM) / Rs))
    points = [(rc - 0.8 * MM, z_join - 3.4 * MM, 0, 0, 0), (collar - 0.4 * MM, z_join - 3.4 * MM, 0, 0, 0), (collar, z_join - 3.0 * MM, 0, 0, 0), (collar, z_join - 0.5 * MM, 0, 0, 0), (collar + 0.02 * MM, z_join - 0.15 * MM, 0, 0, 0)]
    for phi, slit, window, base in ((phi0 + 1.5, 0, 0, 0), (phi0 + 4.5, 0, 0, 0), (phi0 + 5.6, 1, 0, 0), (0.5 * (phi0 + 84), 1, 0, 0), (78.5, 1, 0, 0), (79.6, 0, 0, 0), (84.0, 0, 0, 0), (87.4, 0, 0, 0), (88.1, 0, 0, 1), (89.6, 0, 0, 1),
                                    (90.3, 0, 0, 0), (93.6, 0, 0, 0), (94.6, 0, 1, 0), (102.0, 0, 1, 0), (103.0, 0, 0, 0), (107.0, 0, 0, 0)):
        points.append((*on_shell(phi), slit, window, base))
    lip_z = zb + 0.49 * rb
    gap = 0.3 * MM

    def beside_ball(z):
        return math.sqrt(max(rb**2 - (z - zb) ** 2, 0.0)) + gap

    top = on_shell(107.0)
    points += [(top[0] - 0.45 * MM, top[1] + 0.75 * MM, 0, 0, 0), (top[0] - 1.0 * MM, top[1] + 1.2 * MM, 0, 0, 0), (beside_ball(lip_z) + 0.55 * MM, lip_z + 0.05 * MM, 0, 0, 0), (beside_ball(lip_z) + 0.15 * MM, lip_z - 0.1 * MM, 0, 0, 0),
               (beside_ball(lip_z - 0.5 * MM), lip_z - 0.5 * MM, 0, 0, 0), (beside_ball(zb + 0.25 * rb), zb + 0.25 * rb, 0, 0, 0), (beside_ball(zb), zb, 0, 0, 0), (rb - 0.3 * MM, zb - 1.5 * MM, 0, 0, 0)]
    prof = _arr([(p[0], p[1]) for p in points])
    slit_w, win_w, base = (_arr([p[k] for p in points]) for k in (2, 3, 4))
    slit_at = [math.radians(a + d) for a in (0.0, 120.0, 240.0) for d in (-10.0, 10.0)]
    win_at = [math.radians(a) for a in (60.0, 180.0, 300.0)]
    st, sb = 0.6 * MM / Rs, 0.35 * MM / Rs
    wt, wb = 2.4 * MM / Rs, 2.05 * MM / Rs
    feature = [c + o for c in slit_at for o in (-st, -sb, sb, st)] + [c + o for c in win_at for o in (-wt, -wb, wb, wt)]
    uniform = [a for a in 2 * math.pi * np.arange(72) / 72 if min(abs((a - f + math.pi) % (2 * math.pi) - math.pi) for f in feature) > math.radians(1.2)]
    thetas = np.sort(np.asarray(feature + uniform) % (2 * math.pi))

    def nearest(theta, centres, half_top, half_bottom):
        delta = np.min([np.abs((theta - c + math.pi) % (2 * math.pi) - math.pi) for c in centres], axis=0)
        return np.clip((half_top - delta) / (half_top - half_bottom), 0.0, 1.0)

    inset = 0.28 * MM * base[None, :] + 0.7 * MM * slit_w[None, :] * nearest(thetas, slit_at, st, sb)[:, None] + 0.7 * MM * win_w[None, :] * nearest(thetas, win_at, wt, wb)[:, None]
    out.append(_revolve_field(prof, thetas, inset, "plastic_black"))
    out.append(sphere(rb, 64, "pom_white").moved((0, 0, zb)))
    made = [m.moved((cx, cy, 0)) for m in out]
    group = post.group
    _CACHE[key] = {group: made}
    return {group: list(made)}
