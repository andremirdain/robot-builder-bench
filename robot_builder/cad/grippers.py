"""The two electric parallel grippers: ``gripper_s`` (compact) and ``gripper_w`` (long rail body).

Both are drawn the way such grippers are built: a flange plate with its bolt circle, a drive section
(a moulded motor housing between two machined aluminium blocks) and on top of it the guide housing,
a channel closed by two end plates, with hardened rails screwed down either side of a slot in which
the leadscrew turns. The two jaw carriages ride on the rails with a tongue in the slot; their top
faces (the finger ports) are flat, with tapped holes and dowel holes.

Every dimension comes from the kit's own collision shapes, ports and joints.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, cylinder, lathe, merge

MATERIALS.setdefault("gripper_cover", ((0.095, 0.10, 0.11, 1.0), 0.30, 0.40, 0.02))  # moulded glass-filled nylon
PBR.setdefault("gripper_cover", (0.0, 0.58))
MATERIALS.setdefault("gripper_led", ((0.30, 0.95, 0.75, 1.0), 0.60, 0.80, 0.05))  # light pipe of the status ring
PBR.setdefault("gripper_led", (0.0, 0.18))
MATERIALS.setdefault("gripper_etch", ((0.66, 0.68, 0.70, 1.0), 0.15, 0.25, 0.0))  # laser marking on anodising
PBR.setdefault("gripper_etch", (0.0, 0.65))

MM = 0.001

# -- flat faces with real holes and pockets --------------------------------------------------------

# face name -> where a panel's u, v and outward normal point
_FACES = {
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "bottom": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "+x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "-x": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "+y": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}


def _put(meshes, face: str, pos) -> list:
    turn = np.array(_FACES[face], dtype=float)  # rows are the images of u, v, n
    return [Mesh(m.vertices @ turn + np.asarray(pos, dtype=float), m.faces.copy(), m.material) for m in meshes]


def _tile(x0, x1, y0, y1, loop):
    """The rectangle minus a convex loop (counter-clockwise) inside it: (points, triangles)."""
    loop = np.asarray(loop, dtype=float)
    n = len(loop)
    centre = (loop.min(axis=0) + loop.max(axis=0)) / 2
    d = loop - centre
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(d[:, 0] > 1e-12, (x1 - centre[0]) / d[:, 0], np.where(d[:, 0] < -1e-12, (x0 - centre[0]) / d[:, 0], np.inf))
        ty = np.where(d[:, 1] > 1e-12, (y1 - centre[1]) / d[:, 1], np.where(d[:, 1] < -1e-12, (y0 - centre[1]) / d[:, 1], np.inf))
    outer = centre + d * np.minimum(tx, ty)[:, None]
    corners = np.array([[x1, y1], [x0, y1], [x0, y0], [x1, y0]])
    angle = np.arctan2(d[:, 1], d[:, 0])
    corner_angle = np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        span = (angle[j] - angle[i]) % (2 * math.pi)
        between = sorted(((ca - angle[i]) % (2 * math.pi), k) for k, ca in enumerate(corner_angle) if 1e-9 < (ca - angle[i]) % (2 * math.pi) < span - 1e-9)
        chain = [n + i] + [2 * n + k for _, k in between] + [n + j]
        for p, q in zip(chain[:-1], chain[1:]):
            faces.append((i, p, q))
        faces.append((i, n + j, j))
    return np.concatenate([loop, outer, corners]), faces


def _tiles(x0, x1, y0, y1, loops):
    if not loops:
        return [(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), [(0, 1, 2), (0, 2, 3)])]
    if len(loops) == 1:
        return [_tile(x0, x1, y0, y1, loops[0])]
    best = None
    for axis in (0, 1):
        order = sorted(loops, key=lambda l: l[:, axis].min())
        reach = -math.inf
        for k in range(len(order) - 1):
            reach = max(reach, order[k][:, axis].max())
            gap = order[k + 1][:, axis].min() - reach
            if gap > 1e-5 and (best is None or gap > best[0]):
                best = (gap, axis, reach + gap / 2, order[: k + 1], order[k + 1 :])
    if best is None:
        raise ValueError("grippers: features of one face overlap")
    _, axis, cut, low, high = best
    if axis == 0:
        return _tiles(x0, cut, y0, y1, low) + _tiles(cut, x1, y0, y1, high)
    return _tiles(x0, x1, y0, cut, low) + _tiles(x0, x1, cut, y1, high)


def panel(w, h, feats, material) -> list:
    """A w by h face about the origin looking along +Z, with its features cut into it."""
    feats = list(feats or [])
    vertices, faces, offset = [], [], 0
    for points, triangles in _tiles(-w / 2, w / 2, -h / 2, h / 2, [np.asarray(f[0], dtype=float) for f in feats]):
        vertices.append(np.column_stack([points, np.zeros(len(points))]))
        faces.append(np.asarray(triangles, dtype=int) + offset)
        offset += len(points)
    return [Mesh(np.concatenate(vertices), np.concatenate(faces), material)] + [m for f in feats for m in f[1]]


def hole(x, y, r, depth, mouth, inside="screw", chamfer=0.15 * MM, seg=24, fill=(), thread=0.0):
    """A drilled hole: its countersunk mouth in the face's material, its bore dark, whatever sits in
    it (``fill``, meshes about the hole's axis with z = 0 on the face). ``thread`` > 0 taps it."""
    loop = circle(r + chamfer, seg) + np.array([x, y])
    meshes = [lathe([(r + chamfer, 0.0), (r, -chamfer)], seg, mouth)]
    profile = [(r, -chamfer)]
    if thread > 0:
        z = -chamfer
        for _ in range(4):  # the turns a camera can see
            if z - thread <= -depth:
                break
            profile += [(r - 0.45 * thread, z - thread / 2), (r, z - thread)]
            z -= thread
    profile += [(r, -depth), (0.0, -depth)]
    meshes.append(lathe(profile, seg, inside))
    meshes += list(fill)
    return loop, [m.moved((x, y, 0.0)) for m in meshes]


def _rounded(w, h, corner, seg):
    points = []
    for sx, sy, start in ((1, -1, -90.0), (1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0)):
        cx, cy = sx * (w / 2 - corner), sy * (h / 2 - corner)
        for k in range(seg + 1):
            a = math.radians(start + 90.0 * k / seg)
            points.append((cx + corner * math.cos(a), cy + corner * math.sin(a)))
    return np.array(points)


def pocket(x, y, w, h, corner, depth, material, floor=None, seg=6, edge=0.15 * MM, fill=()):
    """A milled pocket with rounded corners and a broken edge. ``fill`` meshes stand on its floor."""
    edge = min(edge, 0.5 * depth)
    outer, inner = _rounded(w + 2 * edge, h + 2 * edge, corner + edge, seg), _rounded(w, h, corner, seg)
    n = len(inner)
    vertices = np.concatenate([np.column_stack([outer, np.zeros(n)]), np.column_stack([inner, np.full(n, -edge)]), np.column_stack([inner, np.full(n, -depth)])])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, n + j, n + i), (i, j, n + j), (n + i, 2 * n + j, 2 * n + i), (n + i, n + j, 2 * n + j)]
    meshes = [Mesh(vertices, np.array(faces), material)]
    bottom = np.concatenate([np.column_stack([inner, np.full(n, -depth)]), [[0.0, 0.0, -depth]]])
    meshes.append(Mesh(bottom, np.array([(n, i, (i + 1) % n) for i in range(n)]), floor or material))
    meshes += [m.moved((0.0, 0.0, -depth)) for m in fill]
    return outer + np.array([x, y]), [m.moved((x, y, 0.0)) for m in meshes]


# -- machined blocks -------------------------------------------------------------------------------


def _outline(hx, hy, radii, inset, seg):
    points = []
    for (sx, sy, start), r in zip(((1, -1, -90.0), (1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0)), radii):
        rr = max(r - inset, 1e-6)
        cx, cy = sx * (hx - inset - rr), sy * (hy - inset - rr)
        for k in range(seg + 1):
            a = math.radians(start + 90.0 * k / seg)
            points.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return np.array(points)


def _lid(hx, hy, radii, c, seg, z, feats, material) -> list:
    """The top face of a block: a panel with the features, and the margin out to the rounded rim."""
    m = max(max(radii), c)
    a, b = hx - m, hy - m
    meshes = [k.moved((0.0, 0.0, z)) for k in panel(2 * a, 2 * b, feats, material)]
    rim = _outline(hx, hy, radii, c, seg)
    core = np.clip(rim, [-a, -b], [a, b])
    n = len(rim)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append((n + i, i, j))
        if np.abs(core[i] - core[j]).max() > 1e-9:
            faces.append((n + i, j, n + j))
    meshes.append(Mesh(np.column_stack([np.concatenate([rim, core]), np.full(2 * n, z)]), np.array(faces), material))
    return meshes


def rblock(size, pos=(0.0, 0.0, 0.0), r=0.4 * MM, c=0.3 * MM, material="aluminium", seg=6, cseg=1, feats=None, skip=()) -> list:
    """A block with its four upright edges rounded (``r``: one radius or four, for the corners
    +x-y, +x+y, -x+y, -x-y) and its top and bottom edges broken by ``c`` (a chamfer, or a fillet in
    ``cseg`` steps). ``feats`` maps a face name to the holes and pockets cut into it, in the face's
    own (u, v): u runs counter-clockwise round the block on the sides, v is up."""
    feats = feats or {}
    hx, hy, hz = (float(s) / 2 for s in size)
    radii = tuple(float(q) for q in (r if isinstance(r, (tuple, list)) else (r,) * 4))
    n = 4 * (seg + 1)
    steps = [(c * (1 - math.cos(math.pi / 2 * k / cseg)), c * math.sin(math.pi / 2 * k / cseg)) for k in range(cseg + 1)]
    upper = [(_outline(hx, hy, radii, e, seg), hz - c + dz) for e, dz in steps]
    rings = [(o, -z) for o, z in reversed(upper)] + upper
    vertices, faces = [], []
    for band, ((lower, z0), (higher, z1)) in enumerate(zip(rings[:-1], rings[1:])):
        wall = band == cseg
        for i in range(n):
            if wall and i % (seg + 1) == seg:
                continue  # a flat side: a panel
            j = (i + 1) % n
            base = 4 * len(faces) // 2
            vertices += [[*lower[i], z0], [*lower[j], z0], [*higher[j], z1], [*higher[i], z1]]
            faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    meshes = [Mesh(np.array(vertices), np.array(faces), material)]
    rim = rings[cseg][0]
    for k, face in enumerate(("+x", "+y", "-x", "-y")):
        if face in skip:
            continue
        p, q = rim[k * (seg + 1) + seg], rim[((k + 1) * (seg + 1)) % n]
        mid = (p + q) / 2
        meshes += _put(panel(float(np.linalg.norm(q - p)), 2 * (hz - c), feats.get(face), material), face, (mid[0], mid[1], 0.0))
    if "top" not in skip:
        meshes += _lid(hx, hy, radii, c, seg, hz, feats.get("top"), material)
    if "bottom" not in skip:
        flipped = (radii[1], radii[0], radii[3], radii[2])
        meshes += _put(_lid(hx, hy, flipped, c, seg, hz, feats.get("bottom"), material), "bottom", (0.0, 0.0, 0.0))
    return [m.moved(pos) for m in meshes]


def channel(profile, y0, y1, skip, material) -> Mesh:
    """A closed profile in (x, z), counter-clockwise seen from -Y, drawn from y0 to y1 without the
    edges in ``skip`` (those are panels)."""
    vertices, faces = [], []
    count = len(profile)
    for i in range(count):
        if i in skip:
            continue
        (px, pz), (qx, qz) = profile[i], profile[(i + 1) % count]
        base = len(vertices)
        vertices += [[px, y0, pz], [px, y1, pz], [qx, y1, qz], [qx, y0, qz]]
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return Mesh(np.array(vertices), np.array(faces), material)


def _cross_section(rects, y, facing: float, material) -> Mesh:
    """Rectangles (x0, x1, z0, z1) in the plane y, looking along +Y or -Y."""
    vertices, faces = [], []
    for x0, x1, z0, z1 in rects:
        base = len(vertices)
        vertices += [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]
        faces += [(base, base + 2, base + 1), (base, base + 3, base + 2)] if facing > 0 else [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return Mesh(np.array(vertices), np.array(faces), material)


# -- screws, pins, the leadscrew -------------------------------------------------------------------


def socket_top(r, material="screw", seg=24) -> Mesh:
    """The top of a screw of radius r at z = 0, with its hex socket sunk into it."""
    rh, depth = 0.58 * r, 0.75 * r
    ring = np.column_stack([circle(r, seg), np.zeros(seg)])
    hexagon = np.column_stack([circle(rh, 6), np.zeros(6)])
    floor = hexagon - np.array([0.0, 0.0, depth])
    vertices = np.concatenate([ring, hexagon, floor, [[0.0, 0.0, -depth]]])
    per = seg // 6
    faces = []
    for k in range(6):
        k1 = (k + 1) % 6
        first, a, b = k * per, seg + k, seg + k1
        for m in range(per):
            faces.append((a if m < per // 2 else b, (first + m) % seg, (first + m + 1) % seg))
        faces.append((a, (first + per // 2) % seg, b))
        faces += [(a, seg + 6 + k1, seg + 6 + k), (a, b, seg + 6 + k1), (seg + 12, seg + 6 + k, seg + 6 + k1)]
    return Mesh(vertices, np.array(faces), material)


def cap_screw(r, h, material="screw", seg=24) -> list:
    """A socket head cap screw's head standing on z = 0."""
    e = 0.12 * r
    return [lathe([(r, 0.0), (r, h - e), (r - e, h)], seg, material), socket_top(r - e, material, seg).moved((0.0, 0.0, h))]


def counterbore(x, y, r, mouth, seg=24):
    """A counterbore with a cap screw down in it."""
    return hole(x, y, 1.18 * r, 1.25 * r + 0.3 * MM, mouth, "screw", seg=seg, fill=[m.moved((0.0, 0.0, -1.25 * r - 0.3 * MM)) for m in cap_screw(r, 1.25 * r, "screw", seg)])


def leadscrew(r, length, pitch, material="steel", seg=18) -> Mesh:
    turns = max(1, int(round(length / pitch)))
    step = length / turns
    profile = []
    for k in range(turns):
        z = -length / 2 + k * step
        profile += [(r - 0.38 * step, z), (r, z + step / 2)]
    profile.append((r - 0.38 * step, length / 2))
    return lathe(profile, seg, material)


def etching(w, h, material="gripper_etch") -> list:
    """Laser marking as it reads from a metre away: a mark, a name, two lines of small print."""
    t = 0.1 * MM
    bars = [(-w / 2 + 0.16 * h, 0.0, 0.32 * h, 0.62 * h)]
    left = -w / 2 + 0.50 * h
    for row, (v, height, words) in enumerate(((0.20 * h, 0.22 * h, (0.30, 0.12, 0.20)), (-0.06 * h, 0.09 * h, (0.14, 0.22, 0.10, 0.18)), (-0.25 * h, 0.09 * h, (0.20, 0.08, 0.26)))):
        u = left
        for word in words:
            length = word * (w - 0.6 * h)
            bars.append((u + length / 2, v, length, height))
            u += length + 0.04 * (w - 0.6 * h)
    return [box((bw, bh, t), material=material).moved((u, v, t / 2)) for u, v, bw, bh in bars]


def smoothed(mesh: Mesh, degrees: float = 40.0) -> Mesh:
    """Share vertices between faces that meet at less than ``degrees`` (round things shade round),
    split them where faces meet more sharply (machined edges stay crisp); drop empty triangles."""
    corners = mesh.vertices[mesh.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normal, axis=1)
    keep = size > 1e-13
    corners, normal = corners[keep], normal[keep] / size[keep, None]
    points = corners.reshape(-1, 3)
    normals = np.repeat(normal, 3, axis=0)
    _, inverse = np.unique(np.round(points / 2e-6).astype(np.int64), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    limit = math.cos(math.radians(degrees))
    index = np.empty(len(points), dtype=int)
    out = []
    for group in groups:
        seen = []
        for v in group:
            for rep, at in seen:
                if float(normals[v] @ rep) >= limit:
                    index[v] = at
                    break
            else:
                seen.append((normals[v], len(out)))
                index[v] = len(out)
                out.append(points[v])
    return Mesh(np.array(out), index.reshape(-1, 3), mesh.material)


def _finish(meshes) -> list:
    return [smoothed(m) for m in merge(meshes)]


# -- the gripper -----------------------------------------------------------------------------------


@functools.lru_cache(maxsize=8)
def _gripper(part_type: str, palm_size, palm_pos, jaw_size, jaw_y, jaw_z, stroke) -> dict:
    W, L, H = palm_size
    hx = W / 2
    zb = palm_pos[2] - H / 2
    jx, jy, jz = jaw_size
    small = L < 0.14
    body = "aluminium_dark" if small else "aluminium"
    flange_m = "aluminium" if small else "aluminium_dark"
    carriage_m = "steel" if small else "steel_dark"
    cover = "gripper_cover"

    zf = zb + 0.13 * H  # top of the flange plate
    zs = zb + 0.57 * H  # where the guide housing sits on the drive section
    ztop = zb + H
    gap = 0.3 * MM  # split lines
    jlo = jaw_z - jz / 2  # underside of the jaw's collision box
    margin = L / 2 - (jaw_y + jy / 2 + stroke)  # palm beyond the jaw at full travel
    te = max(margin + 0.5 * MM, 3.0 * MM)  # end plate thickness
    ye = L / 2 - te
    sw, xr = 0.28 * hx, 0.653 * hx  # half width of the slot; outer edge of the rails
    zsh, zr, zsl = ztop - 0.4 * MM, ztop - 1.6 * MM, ztop - 7.5 * MM  # shoulders, rail seat, slot floor
    zscrew = zsl + 2.6 * MM
    lo, hi = zf + gap, zs - gap  # the drive section
    lo2 = zs + gap
    bc = 0.371 * W  # the flange's bolt circle, 31.5 mm for a 30 mm body: four screws on a square
    palm: list = []

    # Flange plate: through holes of the bolt circle, a centring recess and two dowel holes below.
    under = [hole(sx * bc, sy * bc, 1.7 * MM, 0.8 * (zf - zb), flange_m, seg=16) for sx in (1, -1) for sy in (1, -1)]
    under += [hole(sx * bc, 0.0, 1.25 * MM, 0.6 * (zf - zb), flange_m, seg=16) for sx in (1, -1)]
    under.append(hole(0.0, 0.0, 0.5 * bc + 2.0 * MM, 0.8 * MM, flange_m, flange_m, chamfer=0.3 * MM, seg=48))
    palm += rblock((W, L, zf - zb), (0, 0, (zf + zb) / 2), r=2.2 * MM, c=0.4 * MM, material=flange_m, seg=8, feats={"bottom": under}, skip=("top",))
    # Gaskets seen in the two horizontal split lines.
    for z in (zf, zs):
        palm.append(box((W - 1.2 * MM, L - 1.2 * MM, 1.0 * MM), material="rubber").moved((0, 0, z + gap / 2)))

    # Motor housing: moulded, a millimetre proud of the metal, with windows down to the flange screws.
    proud = 1.0 * MM
    Lc = 0.2 * L + 25 * MM
    hh = hi - lo
    face_h = hh - 2 * proud
    win_w, win_h, win_d = 7.6 * MM, 0.62 * face_h, proud + hx - bc + 2.7 * MM
    win_v = -face_h / 2 + 0.7 * MM + win_h / 2

    def window(u):
        screw = [m.moved((0.0, -win_h / 2, -(proud + hx - bc)), (-90.0, 0.0, 0.0)) for m in cap_screw(2.6 * MM, 2.8 * MM)]
        washer = [cylinder(3.2 * MM, 0.5 * MM, 0.1 * MM, 24, "steel").moved((0.0, -win_h / 2 + 0.1 * MM, -(proud + hx - bc)), (-90.0, 0.0, 0.0))]
        return pocket(u, win_v, win_w, win_h, 1.4 * MM, win_d, cover, seg=5, edge=0.4 * MM, fill=[m.moved((0.0, 0.0, win_d)) for m in screw + washer])

    ring_r = min(5.3 * MM, 0.42 * face_h)
    light = [
        lathe([(ring_r - 0.05 * MM, -0.5 * MM), (ring_r - 0.05 * MM, 0.10 * MM), (ring_r - 0.25 * MM, 0.30 * MM), (0.70 * ring_r + 0.2 * MM, 0.30 * MM), (0.70 * ring_r, 0.10 * MM), (0.70 * ring_r, -0.5 * MM)], 48, "gripper_led"),
        lathe([(0.70 * ring_r - 0.05 * MM, -0.5 * MM), (0.70 * ring_r - 0.05 * MM, 0.0), (0.70 * ring_r - 0.25 * MM, 0.2 * MM), (0.0, 0.2 * MM)], 48, "aluminium"),
        lathe([(0.34 * ring_r, 0.2 * MM), (0.34 * ring_r, 0.3 * MM), (0.0, 0.3 * MM)], 24, "gripper_etch"),
    ]
    cr = min(4.7 * MM, 0.40 * face_h)  # an M8 panel connector, four pins
    shell = [(cr - 1.4 * MM, -1.4 * MM), (cr - 0.6 * MM, -1.4 * MM), (cr - 0.6 * MM, -0.2 * MM)]
    for k in range(3):
        shell += [(cr - 0.85 * MM, -0.2 * MM + (0.3 * k + 0.1) * MM), (cr - 0.6 * MM, -0.2 * MM + (0.3 * k + 0.3) * MM)]
    shell += [(cr - 0.8 * MM, 0.8 * MM), (cr - 1.4 * MM, 0.8 * MM), (cr - 1.4 * MM, -1.4 * MM)]
    plug = [
        lathe(shell, 32, "steel"),
        lathe([(cr - 1.4 * MM, -0.3 * MM), (0.0, -0.3 * MM)], 32, "plastic_black"),
        box((0.9 * MM, 0.5 * MM, 0.9 * MM), 0.1 * MM, "plastic_black").moved((0.0, cr - 1.6 * MM, 0.1 * MM)),
    ]
    plug += [cylinder(0.42 * MM, 1.0 * MM, 0.1 * MM, 12, "gold").moved((0.42 * cr * math.cos(a), 0.42 * cr * math.sin(a) - 0.2 * MM, 0.15 * MM)) for a in (math.radians(d) for d in (35, 145, 215, 325))]
    nut = lathe([(cr - 0.1 * MM, -1.4 * MM), (cr - 0.1 * MM, -0.75 * MM), (cr - 0.3 * MM, -0.6 * MM), (cr - 0.6 * MM, -0.6 * MM)], 6, "steel")
    palm += rblock(
        (W + 2 * proud, Lc, hh),
        (0, 0, (lo + hi) / 2),
        r=3.0 * MM,
        c=proud,
        material=cover,
        seg=8,
        cseg=4,
        feats={
            "+x": [window(bc), window(-bc), hole(0.0, 0.08 * face_h, ring_r, 0.5 * MM, cover, cover, seg=48, fill=light)],
            "-x": [window(bc), window(-bc), hole(0.0, 0.08 * face_h, cr + 0.3 * MM, 1.4 * MM, cover, cover, chamfer=0.3 * MM, seg=48, fill=plug + [nut])],
        },
        skip=("top", "bottom", "+y", "-y"),
    )

    # The two machined blocks either side of it, with lightening pockets and the end screws.
    Lo = L / 2 - Lc / 2 - 0.1 * MM
    ro = 2.2 * MM
    side_w = Lo - ro - 0.4 * MM
    count = max(1, int(round(side_w / (32 * MM))))
    pw = (side_w - 5 * MM - (count - 1) * 3.5 * MM) / count
    ph = 0.60 * (hh - 0.8 * MM)
    for sign in (1.0, -1.0):
        for face in ("+x", "-x"):
            feats_side = []
            for k in range(count):
                u = (k - (count - 1) / 2) * (pw + 3.5 * MM)
                marked = small and sign > 0 and face == "+x"
                fill = etching(pw - 3 * MM, ph - 2.4 * MM) if marked and k == 0 else ()
                feats_side.append(pocket(u, 0.0, pw, ph, 1.8 * MM, 1.2 * MM, body, fill=fill))
            if face == "+x":
                pockets_px = feats_side
            else:
                pockets_mx = feats_side
        end_face = "+y" if sign > 0 else "-y"
        inner_face = "-y" if sign > 0 else "+y"
        radii = (0.4 * MM, ro, ro, 0.4 * MM) if sign > 0 else (ro, 0.4 * MM, 0.4 * MM, ro)
        palm += rblock(
            (W, Lo, hh),
            (0, sign * (L / 2 - Lo / 2), (lo + hi) / 2),
            r=radii,
            c=0.4 * MM,
            material=body,
            seg=8,
            feats={"+x": pockets_px, "-x": pockets_mx, end_face: [counterbore(s * 0.31 * W, 0.0, 2.0 * MM, body) for s in (1, -1)]},
            skip=("top", "bottom", inner_face),
        )

    # Guide housing: a channel with the slot and the rail seats milled into its top.
    c = 0.4 * MM
    e = 0.2 * MM
    profile = [
        (-hx + c, lo2), (hx - c, lo2), (hx, lo2 + c), (hx, zsh - c), (hx - c, zsh), (xr + e, zsh), (xr, zsh - e), (xr, zr), (sw, zr), (sw, zsl),
        (-sw, zsl), (-sw, zr), (-xr, zr), (-xr, zsh - e), (-xr - e, zsh), (-hx + c, zsh), (-hx, zsh - c), (-hx, lo2 + c),
    ]  # fmt: skip
    palm.append(channel(profile, -ye, ye, {2, 16}, body))
    solid = [(-hx + c, hx - c, lo2, zsl), (-hx, hx, lo2 + c, zsl), (-hx, -sw, zsl, zr), (sw, hx, zsl, zr), (-hx, -xr, zr, zsh - c), (xr, hx, zr, zsh - c), (-hx + c, -xr - e, zr, zsh), (xr + e, hx - c, zr, zsh)]
    palm += [_cross_section(solid, ye, 1.0, body), _cross_section(solid, -ye, -1.0, body)]
    wall_h = zsh - lo2 - 2 * c
    tap = 1.5 * MM
    for face in ("+x", "-x"):
        feats_wall = []
        for s in (1, -1):
            feats_wall.append(hole(s * (ye - 8 * MM), -0.05 * wall_h, tap, 4.5 * MM, body, chamfer=0.3 * MM, thread=0.5 * MM))
            feats_wall.append(hole(s * (ye - 15 * MM), -0.05 * wall_h, 1.0 * MM, 2.5 * MM, body, seg=16))
        if not small:
            feats_wall += [hole(s * 0.45 * (ye - 8 * MM), -0.05 * wall_h, tap, 4.5 * MM, body, chamfer=0.3 * MM, thread=0.5 * MM) for s in (1, -1)]
        if face == "+x":
            lw, lh = min(26 * MM, 0.5 * ye), 0.50 * wall_h
            feats_wall.append(pocket(0.0, 0.04 * wall_h, lw, lh, 1.0 * MM, 0.3 * MM, body, fill=etching(lw - 2.4 * MM, lh - 1.6 * MM)))
        else:
            feats_wall.append(hole(0.0, 0.0, 1.9 * MM, 0.5 * MM, body, body, seg=32, fill=[lathe([(1.8 * MM, -0.5 * MM), (1.8 * MM, 0.0), (1.5 * MM, 0.25 * MM), (0.0, 0.25 * MM)], 32, "brass"), socket_top(0.9 * MM, "brass").moved((0, 0, 0.26 * MM))]))
        palm += _put(panel(2 * ye, wall_h, feats_wall, body), face, ((hx if face == "+x" else -hx), 0.0, (lo2 + zsh) / 2))

    # End plates with their corner screws and the leadscrew's bearing cap.
    for sign in (1.0, -1.0):
        end_face = "+y" if sign > 0 else "-y"
        radii = (0.4 * MM, ro, ro, 0.4 * MM) if sign > 0 else (ro, 0.4 * MM, 0.4 * MM, ro)
        mid = (lo2 + zsh) / 2
        cap = [lathe([(3.1 * MM, -0.5 * MM), (3.1 * MM, 0.05 * MM), (2.9 * MM, 0.25 * MM), (1.45 * MM, 0.25 * MM)], 32, "steel"), socket_top(1.45 * MM, "steel_dark").moved((0, 0, 0.25 * MM))]
        feats_end = [counterbore(s * 0.31 * W, -0.12 * (zsh - lo2), 2.0 * MM, body) for s in (1, -1)]
        feats_end.append(hole(0.0, zscrew - mid, 3.2 * MM, 0.5 * MM, body, body, seg=32, fill=cap))
        palm += rblock((W, te, zsh - lo2), (0, sign * (L / 2 - te / 2), mid), r=radii, c=c, material=body, seg=8, feats={end_face: feats_end}, skip=("bottom",))

    # Hardened rails, screwed down flush.
    rail_w, rail_l, rail_t = xr - sw - 0.2 * MM, 2 * ye - 0.4 * MM, ztop - zr - 0.05 * MM
    screws = max(3, int(round(rail_l / (22 * MM))))
    for sign in (1.0, -1.0):
        feats_rail = [hole(0.0, (k - (screws - 1) / 2) * rail_l / screws, 1.15 * MM, 1.2 * MM, "steel", chamfer=0.45 * MM, fill=[socket_top(1.15 * MM).moved((0, 0, -0.45 * MM))]) for k in range(screws)]
        palm += rblock((rail_w, rail_l, rail_t), (sign * (sw + xr) / 2, 0, ztop - rail_t / 2), r=0.3 * MM, c=0.2 * MM, material="steel", seg=2, feats={"top": feats_rail}, skip=("bottom",))

    # In the slot: the leadscrew and its centre bearing block.
    palm.append(leadscrew(2.0 * MM, 2 * ye, 1.6 * MM, seg=14).moved((0, 0, zscrew), (-90.0, 0.0, 0.0)))
    palm += rblock((2 * sw - 0.2 * MM, 7 * MM, 5.2 * MM), (0, 0, zsl + 2.6 * MM), r=0.5 * MM, c=0.3 * MM, material=body, seg=2, feats={"top": [counterbore(0.0, 0.0, 1.5 * MM, body, seg=16)]}, skip=("bottom",))

    # A jaw carriage, modelled for the +Y side and mirrored for the other.
    jaw: list = []
    block_y, block_z = jy - 0.1 * MM, jz - 0.3 * MM
    yc = jaw_y + 0.05 * MM
    top_feats = [hole(sx * 0.32 * jx, sy * 0.245 * jy, 1.25 * MM, 4.5 * MM, carriage_m, chamfer=0.25 * MM, thread=0.45 * MM) for sx in (1, -1) for sy in (1, -1)]
    top_feats += [hole(sx * 0.12 * jx, 0.0, 1.0 * MM, 3.0 * MM, carriage_m, seg=20) for sx in (1, -1)]
    grub = [hole(s * 0.27 * jx, -0.12 * block_z, 1.0 * MM, 0.9 * MM, carriage_m, seg=16, fill=[socket_top(0.98 * MM, seg=18).moved((0, 0, -0.5 * MM))]) for s in (1, -1)]
    pin = lambda: [hole(0.0, 0.05 * block_z, 1.3 * MM, 0.4 * MM, carriage_m, seg=20, fill=[lathe([(1.22 * MM, -0.4 * MM), (1.22 * MM, -0.25 * MM), (1.0 * MM, -0.1 * MM), (0.0, -0.1 * MM)], 20, "steel")])]  # noqa: E731
    jaw += rblock(
        (jx, block_y, block_z),
        (0, yc, jlo + jz - block_z / 2),
        r=1.0 * MM,
        c=0.35 * MM,
        material=carriage_m,
        seg=5,
        feats={"top": top_feats, "+y": grub, "+x": pin(), "-x": pin()},
        skip=("bottom",),
    )
    jaw.append(box((jx - 2.4 * MM, block_y - 2.4 * MM, 0.2 * MM), material=carriage_m).moved((0, yc, jlo + 0.3 * MM + 0.1 * MM)).mirrored(2).moved((0, 0, 2 * (jlo + 0.4 * MM))))
    jaw += rblock((2 * (sw - 0.4 * MM), jy - 3 * MM, 2.2 * MM), (0, jaw_y, jlo - 0.7 * MM), r=0.4 * MM, c=0.25 * MM, material=carriage_m, seg=2, skip=("top",))
    for sign in (1.0, -1.0):  # wipers running on the rails
        jaw.append(box((xr - sw - 0.5 * MM, 0.6 * MM, 1.8 * MM), 0.15 * MM, "rubber").moved((sign * (sw + xr) / 2, jaw_y + jy / 2 + 0.3 * MM, jlo + 0.4 * MM + 0.9 * MM)))

    jaw_l = _finish(jaw)
    return {"palm": _finish(palm), "jaw_l": jaw_l, "jaw_r": [m.mirrored(1) for m in jaw_l]}


@model("gripper_s", "gripper_w")
def gripper(part_type: str, params: dict, build) -> dict:
    palm = next(g for g in build.geoms if g.group == "palm")
    jaw = next(g for g in build.geoms if g.group == "jaw_l")
    stroke = next(j.limits[1] for j in build.joints if j.child == "jaw_l")
    made = _gripper(part_type, tuple(float(v) for v in palm.size), tuple(float(v) for v in palm.pos), tuple(float(v) for v in jaw.size), abs(float(jaw.pos[1])), float(jaw.pos[2]), float(stroke))
    return {group: list(meshes) for group, meshes in made.items()}
