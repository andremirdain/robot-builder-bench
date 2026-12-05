"""Integrated robot joint modules (four sizes from one parametric model).

The joint of a collaborative industrial arm as one calm, all-white cast part: a short T of satin
white aluminium whose side mounting boss runs into the barrel through a wide curvature-continuous
saddle, a long soft shoulder that seats ONE slim orange ring under the output flange, and nothing
else on the casting but a pale flush status light and a tiny tone-on-tone type mark.

How each end is finished depends on what is bolted to it (``free``: the ports nothing is attached
to). A used port face is hidden, so it is a plain flat face with a fine G2 edge break (0.8 mm along
the wall, 0.5 mm in on the face): two mated parts of one diameter read as one cylinder with an even
V seam, and a used output flange is white like the rest, so there is no dark band between modules.
A free end is an end of the robot's skin: the back of the barrel and the boss get a white moulded
lid, close to a soft dome (a large G2 round with a slight crown, set off from the casting by a
0.4 mm shadow gap), and the output flange is the tool flange in bare machined aluminium (tapped
holes, a dowel bore, a centring recess, the hollow shaft).

Every blend is a quintic (``g2_corner``) inside one smooth skin with both of its neighbours, so
highlights run through without a line; the only crisp lines on the outside are the seams between
parts. Every dimension comes from the kit's collision shapes.

Drawn in millimetres and scaled to metres at the end.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, g2_corner, lathe
from robot_builder.cad.motion import _annulus, _hole
from robot_builder.cad.servos import _place

for _name, _look, _pbr in (
    # the house materials of the arm family (the links and columns define the same with the same values)
    ("cast_white", ((0.93, 0.93, 0.91, 1.0), 0.30, 0.40, 0.02), (0.0, 0.42)),  # satin powder coat on cast aluminium
    ("accent_orange", ((0.84, 0.36, 0.12, 1.0), 0.70, 0.70, 0.10), (1.0, 0.35)),  # anodised ring: the family's only accent
    ("aluminium_milled", ((0.60, 0.61, 0.63, 1.0), 0.65, 0.60, 0.14), (1.0, 0.34)),  # the bare tool flange
    ("status_mint", ((0.66, 0.92, 0.80, 1.0), 0.30, 0.30, 0.0), (0.0, 0.30)),  # status light: a pale dot, flush
    ("mark_tone", ((0.80, 0.795, 0.77, 1.0), 0.10, 0.20, 0.0), (0.0, 0.60)),  # laser mark: warm grey on white, barely there
    ("bore_shadow", ((0.02, 0.02, 0.022, 1.0), 0.05, 0.10, 0.0), (0.0, 0.95)),
):
    MATERIALS.setdefault(_name, _look)
    PBR.setdefault(_name, _pbr)

MM = 0.001
N = 96  # facets around the barrel and the flange
CAST = "cast_white"
MACHINED = "aluminium_milled"
ROUND = 12  # rings across a large blend
BREAK_WALL, BREAK_FACE = 0.8, 0.5  # the edge break of a used port face
GAP = 0.4  # the shadow gap around a lid
LID_WALL, LID_FACE = 0.42, 0.65  # the round of a lid: along the wall and in across the face, in radii
LID_SEAM = 0.22  # where the back lid's shadow gap is cut, in barrel radii up the wall: inside its round,
# at a height where the round has come to within 2 % of the wall, so the boss keeps room beside it
SHOULDER = 0.42  # how much of the wall the shoulder's round takes, in barrel radii
LID_SIDE = 3.0  # height of the lid on a free boss
WINDOW = 19  # columns of the barrel's skin to either side of the boss that its saddle is cut into
DENSE = 480


# -- helpers ---------------------------------------------------------------------------------------


def _loop(radius, z, angles: np.ndarray) -> np.ndarray:
    radius = np.broadcast_to(np.asarray(radius, dtype=float), angles.shape)
    z = np.broadcast_to(np.asarray(z, dtype=float), angles.shape)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), z])


def _shell(rings, material: str, crisp=()) -> Mesh:
    """One skin over consecutive closed rings (counter-clockwise seen from +z; a profile that runs
    out along the bottom, up the outside and in along the top faces outward). Vertices are shared,
    so it shades smooth everywhere except at the ring indices in ``crisp``, where the next band
    starts on its own copy of the ring. A ring of a single point is an apex (the middle of a face)."""
    rings = [np.atleast_2d(np.asarray(ring, dtype=float)) for ring in rings]
    n = max(len(ring) for ring in rings)
    i = np.arange(n)
    j = (i + 1) % n
    vertices, faces, count, current = [], [], 0, None
    for b in range(len(rings) - 1):
        lower, upper = rings[b], rings[b + 1]
        if current is None or b in crisp:
            vertices.append(lower)
            current, count = count, count + len(lower)
        vertices.append(upper)
        top, count = count, count + len(upper)
        if len(lower) == 1 and len(upper) == n:
            faces.append(np.stack([np.full(n, current), top + j, top + i], axis=1))
        elif len(lower) == n and len(upper) == 1:
            faces.append(np.stack([current + i, current + j, np.full(n, top)], axis=1))
        elif len(lower) == n and len(upper) == n:
            faces += [np.stack([current + i, current + j, top + j], axis=1), np.stack([current + i, top + j, top + i], axis=1)]
        current = top
    return Mesh(np.concatenate(vertices), np.concatenate(faces).astype(int), material)


def _revolve(profile, material: str, crisp=(), n: int = N) -> Mesh:
    """``_shell`` over a profile of ``(radius, z)`` turned about Z; radius 0 is an apex."""
    angles = 2 * math.pi * np.arange(n) / n
    rings = [np.array([[0.0, 0.0, float(z)]]) if radius < 1e-9 else _loop(radius, z, angles) for radius, z in profile]
    return _shell(rings, material, crisp)


def _radial(mesh: Mesh, radius: float, azimuth_deg: float, z: float) -> Mesh:
    """Local +z goes radially outward from the barrel's axis at ``azimuth``; local y is up."""
    a = math.radians(azimuth_deg)
    return _place(mesh, (radius * math.cos(a), radius * math.sin(a), z), (-math.sin(a), math.cos(a), 0.0), (0.0, 0.0, 1.0))


_GLYPHS = {
    "0": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]],
    "1": [[(1, 4.8), (2.2, 6), (2.2, 0)], [(1, 0), (3.4, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 3.8), (0, 0), (4, 0)]],
    "3": [[(0, 6), (4, 6), (2, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0), (0, 0)]],
    "6": [[(4, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.5), (3, 3.5), (0, 3.5)]],
    "7": [[(0, 6), (4, 6), (1.5, 0)]],
    "8": [[(1, 3.3), (0, 4.2), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4.2), (3, 3.3), (1, 3.3), (0, 2.4), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.4), (3, 3.3)]],
    "9": [[(0, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 3.5), (1, 2.5), (4, 2.5)]],
    "J": [[(0, 1.4), (1, 0), (2.4, 0), (3.4, 1), (3.4, 6), (1.2, 6)]],
    "-": [[(0.6, 3), (3.4, 3)]],
}


def _strokes(lines, place, stroke: float, lift: float = 0.04, material: str = "mark_tone") -> Mesh | None:
    """Marking strokes just proud of a surface. ``place(x, y, h)`` puts a point of the marking's
    plane (x along the line, y up, h off the surface) into space."""
    vertices, faces = [], []
    for line in lines:
        points = np.asarray(line, dtype=float)
        for a, b in zip(points[:-1], points[1:]):
            along = b - a
            length = float(np.linalg.norm(along))
            along = along / length if length > 1e-6 else np.array([1.0, 0.0])
            across = np.array([-along[1], along[0]])
            # long strokes are cut up so that they follow a curved surface
            pieces = max(1, int(math.ceil(length / 1.2)))
            for k in range(pieces):
                p, q = a + (b - a) * k / pieces, a + (b - a) * (k + 1) / pieces
                p2, q2 = (p - along * stroke / 2, q + along * stroke / 2) if pieces == 1 else (p - along * stroke / 2 * (k == 0), q + along * stroke / 2 * (k == pieces - 1))
                corners = [p2 - across * stroke / 2, q2 - across * stroke / 2, q2 + across * stroke / 2, p2 + across * stroke / 2]
                base = len(vertices)
                vertices += [place(x, y, -0.05) for x, y in corners] + [place(x, y, lift) for x, y in corners]
                faces += [(base + 4, base + 5, base + 6), (base + 4, base + 6, base + 7)]
                for i in range(4):
                    j = (i + 1) % 4
                    faces += [(base + i, base + j, base + 4 + j), (base + i, base + 4 + j, base + 4 + i)]
    if not faces:
        return None
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)


def _text_lines(string: str, height: float) -> list:
    scale = height / 6.0
    advance = 5.5 * scale
    x0 = -0.5 * (advance * len(string) - 1.5 * scale)
    lines = []
    for character in string:
        for line in _GLYPHS.get(character, _GLYPHS.get(character.upper(), ())):
            lines.append(np.asarray(line, dtype=float) * scale + np.array([x0, -height / 2]))
        x0 += advance
    return lines


def _on_barrel(radius: float, azimuth_deg: float, z: float):
    """Around a cylinder about Z, read from outside with +Z up."""

    def place(x, y, h):
        angle = math.radians(azimuth_deg) + x / radius
        return np.array([(radius + h) * math.cos(angle), (radius + h) * math.sin(angle), z + y])

    return place


def _used_end(radius: float, z: float, up: float) -> list:
    """The profile of a used port face at height ``z`` from its middle to the wall (``up`` = +1: the
    wall rises from the face, as at the back of the barrel; -1 reversed, as at the top of the
    flange): a plain flat face, a support ring just inside the break, and the G2 edge break."""
    blend = g2_corner((radius - BREAK_FACE, z), (radius, z), (radius, z + up * BREAK_WALL), 5)
    inner = radius - BREAK_FACE - 0.3
    points = [(0.0, z)] + [(u * inner, z) for u in (0.3, 0.55, 0.8, 1.0)] + [tuple(p) for p in blend]  # rings on the face: a mate may be smaller and leave it in view
    return points if up > 0 else points[::-1]


def _lid_round(radius: float, tall: float, crown: float) -> tuple:
    """The round of a moulded lid, finely sampled: parameter, radius and height over the middle of
    the face. A large G2 round from the face to the wall, laid out flat and then lifted onto a
    slight crown (so the face catches a broad soft highlight instead of lying dead flat, and face
    and round meet without a jump in curvature)."""
    flat = g2_corner((radius * (1 - LID_FACE), 0.0), (radius, 0.0), (radius, tall - crown), DENSE)
    return np.linspace(0.0, 1.0, DENSE + 1), flat[:, 0], crown * (flat[:, 0] / radius) ** 2 + flat[:, 1]


def _lid(radius: float, tall: float, crown: float, until: float | None = None, rings: int = ROUND + 4) -> list:
    """The profile of a lid from the middle of its face up its round to the height ``until`` (default:
    the top of the round on the wall), as ``(radius, height)``."""
    t, rho, z = _lid_round(radius, tall, crown)
    at = np.linspace(0.0, 1.0 if until is None else float(np.interp(until, z, t)), rings + 1)
    inner = radius * (1 - LID_FACE)
    middle = [(0.0, 0.0)] + [(u * inner, crown * (u * inner / radius) ** 2) for u in (0.35, 0.7)]
    return middle + list(zip(np.interp(at, t, rho), np.interp(at, t, z)))


# -- the housing -----------------------------------------------------------------------------------


def _welded(meshes, material: str) -> Mesh:
    """Several skins as one: vertices in the same place become one vertex, so the skins shade as one
    smooth surface across the lines where they were built apart."""
    vertices, faces, count = [], [], 0
    for m in meshes:
        vertices.append(np.asarray(m.vertices, dtype=float))
        faces.append(np.asarray(m.faces, dtype=int) + count)
        count += len(m.vertices)
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    _, first, index = np.unique(np.round(vertices, 4), axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return Mesh(vertices[first], faces[keep], material)


def _casting(r: float, hc: float, rh: float, reach: float, rn: float, base_free: bool, side_free: bool) -> tuple[list, dict]:
    """The white casting as ONE smooth skin: the barrel's wall, the long shoulder that rounds into
    the ledge of the orange ring, and the side boss. Plus the lids of its free ends and the ring.

    The boss is drawn about its own axis (local x = the joint's axis, local z = out of the housing)
    and laid along -X. Its saddle is cut into the barrel's skin: a window of the skin's grid around
    the boss is refilled with rings that shrink from the window's edge to the foot of the saddle,
    all on the barrel, and then rise through the blend to the neck. The blend is laid out flat
    (distance from the boss axis against height over the barrel) and bent onto the barrel, so it
    leaves the barrel with the barrel's own tangent and curvature, wherever it starts (on the wall,
    on the shoulder or beside the lid), and arrives on the neck straight. The saddle is as wide as
    fits: towards the flange it climbs the shoulder, around the flanks it wraps most of the barrel,
    towards the back it stops short of the lid's shadow gap."""
    out, white = [], []
    theta = 2 * math.pi * np.arange(N) / N
    ring_h = 0.0225 * r + 0.35  # the orange ring
    zs = hc - ring_h  # the ledge the ring sits on
    z_shoulder = zs - SHOULDER * r

    # the barrel's own profile from the bottom of its skin to the ledge: rows of (radius, z)
    rows, table = [], [(r, 0.0)]
    if base_free:
        t, rho, z = _lid_round(r, LID_WALL * r, 0.05 * r)
        z_seam = LID_SEAM * r
        at = np.linspace(float(np.interp(z_seam + GAP, z, t)), 1.0, 5)
        rows += list(zip(np.interp(at, t, rho), np.interp(at, t, z)))  # the top of the lid's round is the casting's
        table = [(a, b) for a, b in zip(rho, z) if b > z_seam - 1.0]
    else:
        rows.append((r, BREAK_WALL))
    bands = max(4, int(round((z_shoulder - rows[-1][1]) / (0.11 * r))))
    rows += [(r, z) for z in np.linspace(rows[-1][1], z_shoulder, bands + 1)[1:]]
    j_shoulder = len(rows) - 1
    rows += [tuple(p) for p in g2_corner((r, z_shoulder), (r, zs), (rh, zs), ROUND)[1:]]
    rows.append((rh - 0.4, zs))
    table += [tuple(p) for p in g2_corner((r, z_shoulder), (r, zs), (rh, zs), DENSE)]
    table_r, table_z = np.array(table).T
    j0, j1 = 0, j_shoulder + ROUND // 2  # the window: from the bottom of the skin to half-way up the shoulder

    # the skin of the barrel, all but the window
    grid = np.concatenate([_loop(radius, z, theta) for radius, z in rows])
    j, i = np.meshgrid(np.arange(len(rows) - 1), np.arange(N), indexing="ij")
    keep = ~((j >= j0) & (j < j1) & (i >= N // 2 - WINDOW) & (i < N // 2 + WINDOW))
    a, b = (j * N + i)[keep], (j * N + (i + 1) % N)[keep]
    white.append(Mesh(grid, np.concatenate([np.stack([a, b, b + N], axis=1), np.stack([a, b + N, a + N], axis=1)]), CAST))
    # the ring: flush with the flange, a fine V between them (it runs on under the flange's foot, a hair
    # lower, so the root of the V is closed whichever way the flange is turned)
    out.append(lathe([(rh, zs), (rh, hc - 0.2), (rh - 0.15, hc - 0.05), (rh - 0.9, hc - 0.05)], N, "accent_orange"))

    # the back: a lid behind a shadow gap, or a plain used face
    if base_free:
        lid = _lid(r, LID_WALL * r, 0.05 * r, until=z_seam)
        out.append(_revolve(lid + [(lid[-1][0] - 0.7, z_seam)], CAST, crisp={len(lid) - 1}))
        out.append(lathe([(lid[-1][0] - 0.7, z_seam), (rows[0][0] - 0.7, rows[0][1])], N, "bore_shadow"))
        out.append(_revolve([(rows[0][0] - 0.7, rows[0][1]), rows[0]], CAST))
    else:
        white.append(_revolve(_used_end(r, 0.0, 1.0), CAST))

    # the window's edge, counter-clockwise seen from outside along the boss, in the boss's own frame
    q = np.arange(WINDOW, -WINDOW, -1)
    top = [(j1, N // 2 + k) for k in q]
    left = [(k, N // 2 - WINDOW) for k in range(j1, j0, -1)]
    bottom = [(j0, N // 2 - k) for k in q]
    right = [(k, N // 2 + WINDOW) for k in range(j0, j1)]
    edge = grid[[row * N + column for row, column in top + left + bottom + right]]
    edge = np.column_stack([edge[:, 2] - hc / 2, edge[:, 1], -edge[:, 0]])
    phi = np.arctan2(edge[:, 1], edge[:, 0])
    far = np.hypot(edge[:, 0], edge[:, 1])
    c, s = np.cos(phi), np.sin(phi)

    def ring(rho, off=0.0):
        """Points at ``rho`` from the boss axis, ``off`` over the barrel's skin."""
        radius = np.interp(hc / 2 + rho * c, table_z, table_r)
        return np.column_stack([rho * c, rho * s, np.sqrt(np.maximum(radius**2 - (rho * s) ** 2, 0.0)) + off])

    def loop(radius, w):
        return np.column_stack([radius * c, radius * s, np.full(len(phi), float(w))])

    # how far the saddle reaches over the barrel: towards the flange, around the flanks, towards the back
    s_top = min(0.30 * r, edge[0, 0] - 0.8 - rn)
    s_back = min(0.30 * r, hc / 2 - rows[0][1] - 0.8 - rn)
    s_flank = min(0.38 * r, 0.88 * r - rn)
    reach_over = s_flank * s * s + c * c * ((s_top + s_back) / 2 + (s_top - s_back) / 2 * c)
    foot = np.minimum(rn + reach_over, far - 0.8)
    end = (LID_SIDE + GAP) if side_free else BREAK_WALL  # what the end of the neck takes
    w_neck = reach - end - 0.4  # where the saddle arrives on the neck: one flat circle
    rise = w_neck - ring(np.full(len(phi), rn))[:, 2]
    rings = [edge] + [ring(far + (foot - far) * u) for u in (0.16, 0.32, 0.47, 0.61, 0.73, 0.83, 0.92)]
    flat = g2_corner(np.column_stack([foot, np.zeros(len(phi))]), np.column_stack([np.full(len(phi), rn), np.zeros(len(phi))]), np.column_stack([np.full(len(phi), rn), rise]), ROUND + 2)
    rings += [ring(layer[:, 0], layer[:, 1]) for layer in flat]
    lay = lambda m: _place(m, (0.0, 0.0, hc / 2), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))  # noqa: E731
    if side_free:
        w_lip = reach - LID_SIDE - GAP
        rings.append(loop(rn, w_lip))
        white.append(lay(_shell(rings, CAST)))
        lid = [(rn - 0.7, reach - LID_SIDE), (rn, reach - LID_SIDE)] + [(rho, reach - up) for rho, up in _lid(rn, LID_SIDE - 0.3, 0.02 * rn, rings=ROUND)[::-1]]
        out += [lay(m) for m in (_revolve([(rn, w_lip), (rn - 0.7, w_lip)], CAST), lathe([(rn - 0.7, w_lip), (rn - 0.7, reach - LID_SIDE)], N, "bore_shadow"), _revolve(lid, CAST, crisp={1}))]
    else:
        rings += [np.array([[0.0, 0.0, w]]) if radius < 1e-9 else loop(radius, w) for radius, w in _used_end(rn, reach, -1.0)]
        white.append(lay(_shell(rings, CAST)))
    out.append(_welded(white, CAST))
    return out, {"low": LID_WALL * r, "high": z_shoulder}


def _case(r: float, hc: float, rb: float, reach: float, rh: float, label: str, base_free: bool, side_free: bool) -> list:
    # The neck is slimmer than what collides (which is nearly as tall as the barrel): half the barrel,
    # so that its saddle has room to land between the lid's shadow gap and the ledge of the ring.
    rn = min(0.50 * r, rb - 1.0, hc / 2 - LID_SEAM * r - GAP - 2.5)
    out, at = _casting(r, hc, rh, reach, rn, base_free, side_free)

    # opposite the boss: a pale status light, flush, and the type name: tiny, tone on tone, the only mark
    low, high = at["low"], at["high"]
    lens = max(0.6, 0.018 * r)
    z_light = low + 0.30 * (high - low)
    out.append(_radial(lathe([(lens, 0.03), (0.0, 0.03)], 20, "status_mint"), r, 0.0, z_light))
    tall = max(1.3, 0.04 * r)
    out.append(_strokes(_text_lines(label, tall), _on_barrel(r, 0.0, z_light + lens + 1.7 * tall), 0.12 * tall, lift=0.03))
    return out


# -- the output flange -----------------------------------------------------------------------------


def _flange(r: float, rh: float, hc: float, h: float, horn_free: bool) -> list:
    foot = [(rh - 1.2, hc), (rh - 0.15, hc), (rh, hc + 0.15)]  # a fine V against the orange ring, closed at its root
    if not horn_free:  # something is bolted on: white like the housing, so only a fine seam shows between modules
        return [_revolve(foot + _used_end(rh, h, -1.0), CAST, crisp={1, 2})]
    # the tool flange in bare machined aluminium: tapped holes, one dowel bore, a centring recess, the hollow shaft
    r_pilot, r_bore, r_bolts = 0.48 * rh, 0.25 * rh, 0.76 * rh
    d = 0.12 * r
    lip = 0.14 * d + 0.1
    tap = 0.42 * d + lip
    r_mid = min(max(0.90 * rh, r_bolts + tap + 0.5), rh - BREAK_FACE - 0.4)
    rim = foot + [tuple(p) for p in g2_corner((rh, h - BREAK_WALL), (rh, h), (rh - BREAK_FACE, h), 5)] + [(r_mid, h)]
    out = [_revolve(rim, MACHINED, crisp={1, 2})]
    items = []
    for k in range(12):
        angle = 30.0 * k
        a = math.radians(angle)
        at = (r_bolts * math.cos(a), r_bolts * math.sin(a), h)
        if k % 2 == 1:
            items.append((angle, r_bolts, tap))
            out += [m.moved(at) for m in _hole(0.42 * d, min(1.4 * d, h - hc - 1.5), lip, 20, MACHINED, thread=0.18 * d + 0.1)]
        elif k == 0:
            items.append((angle, r_bolts, 0.4 * d + 0.25))
            out += [m.moved(at) for m in _hole(0.4 * d, min(1.1 * d, h - hc - 1.5), 0.25, 20, "steel")]
        else:
            items.append((angle, r_bolts, None))
    out.append(_annulus(r_pilot + 0.3, r_mid, h, items, MACHINED, n=N))
    out.append(lathe([(r_pilot + 0.3, h), (r_pilot, h - 0.3), (r_pilot, h - 1.2), (r_bore + 0.3, h - 1.2), (r_bore, h - 1.5), (r_bore, h - 6.5)], N, MACHINED))
    out.append(lathe([(r_bore, h - 6.5), (0.0, h - 6.5)], N, "bore_shadow"))
    return out


# -- the part --------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _joint(dims: tuple, label: str, free: tuple) -> dict:
    r, hc, rb, reach, rh, h = dims
    base_free, side_free, horn_free = free
    groups = {"case": _case(r, hc, rb, reach, rh, label, base_free, side_free), "horn": _flange(r, rh, hc, h, horn_free)}
    return {name: [m.scaled((MM, MM, MM)) for m in meshes if m is not None and len(m.faces)] for name, meshes in groups.items()}


@model("joint_s", "joint_m", "joint_l", "joint_xl")
def joint(part_type: str, params: dict, build, free=()) -> dict:
    case = [g for g in build.geoms if g.group == "case"]
    barrel = next(g for g in case if abs(g.pos[0]) < 1e-9)
    boss = next(g for g in case if g is not barrel)
    flange = next(g for g in build.geoms if g.group == "horn")
    r, hc = barrel.size[0] / MM, barrel.size[1] / MM
    dims = (round(r, 4), round(hc, 4), round(boss.size[0] / MM, 4), round(boss.size[1] / MM, 4), round(flange.size[0] / MM, 4), round(hc + flange.size[1] / MM, 4))
    free = tuple(free or ())
    made = _joint(dims, f"J-{2 * r:.0f}", tuple(name in free for name in ("base", "side", "horn")))
    return {name: list(meshes) for name, meshes in made.items()}
