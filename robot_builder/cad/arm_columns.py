"""What the pedestal column of the industrial arm looks like: ``tube``.

One calm satin white casting, all of it white, drawn as large curvature-continuous (G2) surfaces of
revolution with no crisp edge on its outer skin but the fine seams:

* the foot (``base``) is the robot's base: a foot flange with a generous round over its edge and a
  wide bell blend that lets the column grow out of it; its four mounting screws sit small and deep
  in counterbores cut straight down where the round meets the bell;
* the top (``end``) flares in a long G2 trumpet out to the flange radius, with no screws, and ends
  in a fine edge break, so a joint of the same diameter sitting on it reads as one cylinder with an
  even V seam;
* an end nothing is attached to is closed with a white lid rounded to a soft dome, set off from
  the casting by a fine shadow gap.

Everything is sized from the collision shapes the kit made (``build.geoms``); both port faces stay
flat where the kit puts them. The module is self-contained (it shares only ``mesh`` and the cap
screw of ``structure`` with the rest of the kit).
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, g2_corner, lathe, triangulate
from robot_builder.cad.structure import _cap_screw

# The house materials of the arm family (the joint modules and the links declare the same values).
MATERIALS.setdefault("cast_white", ((0.93, 0.93, 0.91, 1.0), 0.30, 0.40, 0.02))  # satin white powder coat on a casting
PBR.setdefault("cast_white", (0.0, 0.42))
MATERIALS.setdefault("bore_shadow", ((0.02, 0.02, 0.022, 1.0), 0.05, 0.10, 0.0))  # inside shadow gaps and bores (as the joints)
PBR.setdefault("bore_shadow", (0.0, 0.95))
MATERIALS.setdefault("screw_matte", ((0.15, 0.155, 0.17, 1.0), 0.10, 0.15, 0.0))  # dark steel screws deep in their counterbores: no shine
PBR.setdefault("screw_matte", (1.0, 0.75))

MM = 0.001
SEG = 96  # facets around every large round; a multiple of 3, 4, 6 and 8 so bolt circles land on them
CAST, SHADE, SCREW = "cast_white", "bore_shadow", "screw_matte"
EDGE_WALL, EDGE_FACE = 0.8 * MM, 0.5 * MM  # the edge break of a used port face (shared with joints and links)
SUPPORT = 0.3 * MM  # how far a blend's skin runs on into a flat face, so the flat stays flat in the shading
SHADOW = 0.4 * MM  # the shadow gap around a lid


# -- surfaces --------------------------------------------------------------------------------------


def _sheet(rings, material: str) -> Mesh:
    """A smooth closed skin through rings of 3D points (the same number in each, counter-clockwise
    seen from outside, listed from the bottom up): every vertex is shared, so it shades round."""
    rings = np.asarray(rings, dtype=float)
    m, n = rings.shape[:2]
    faces = []
    for a in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            p, q, r, s = a * n + i, a * n + j, (a + 1) * n + j, (a + 1) * n + i
            faces += [(p, q, r), (p, r, s)]
    return Mesh(rings.reshape(-1, 3), np.asarray(faces, dtype=int), material)


def _turn(profile, material: str, segments: int = SEG) -> Mesh:
    """A profile ``(radius, z)`` turned about Z as one smooth skin (a blend with its neighbours)."""
    angles = 2 * math.pi * np.arange(segments) / segments
    return _sheet([np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(segments, z)]) for r, z in profile], material)


def _radial(mesh: Mesh, distance: float, z: float, around: float) -> Mesh:
    """A mesh built about +Z set on a cylinder about Z: its axis along the radius at the angle
    ``around`` (from +Y towards +X), its origin ``distance`` from the axis at height z."""
    return mesh.moved((0.0, distance, z), (-90.0, 0.0, 0.0)).moved(euler=(0.0, 0.0, -math.degrees(around)))


def _points(*pieces) -> list[tuple]:
    """Profile pieces joined into one list of ``(radius, z)``, without repeating a shared point."""
    out: list[tuple] = []
    for piece in pieces:
        for r, z in np.asarray(piece, dtype=float).reshape(-1, 2):
            if not out or abs(out[-1][0] - r) + abs(out[-1][1] - z) > 1e-7:
                out.append((float(r), float(z)))
    return out


# -- the ends, each in its own frame: the port face on z = 0 looking down, the column along +Z ------


def _used_edge(r: float) -> list[tuple]:
    """The rim of a used port face: a flat face (drawn plain: it is hidden) and the family's small
    G2 edge break, from the support ring on the face to the wall."""
    return _points([(r - EDGE_FACE - SUPPORT, 0.0)], g2_corner((r - EDGE_FACE, 0.0), (r, 0.0), (r, EDGE_WALL), 5))


def _flare(r: float, rt: float, z0: float, height: float, rings: int = 16) -> list[tuple]:
    """The G2 trumpet from the flange wall (radius r, at z0) in to the column (radius rt, at
    z0 + height): one quintic S that leaves the wall and arrives on the column straight and with
    zero curvature, a round shoulder off the wall running into a long concave sweep."""
    shoulder, sweep = 0.19 * height, 0.23 * height
    control = np.array([(r, z0), (r, z0 + shoulder), (r, z0 + 2 * shoulder), (rt, z0 + height - 2 * sweep), (rt, z0 + height - sweep), (rt, z0 + height)])
    u = np.linspace(0.0, 1.0, rings + 1)[:, None]
    weights = (1.0, 5.0, 10.0, 10.0, 5.0, 1.0)
    return _points(sum(w * (1.0 - u) ** (5 - k) * u**k * control[k] for k, w in enumerate(weights)))


def _plain_end(r: float, rt: float, rim: float, flare: float, reach: float) -> list[Mesh]:
    """A used end with no screws: the flat face, the edge break, a band at the flange radius and the
    trumpet in to the column."""
    skin = _points(_used_edge(r), _flare(r, rt, rim, flare), [(rt, reach)])
    return [lathe([(0.0, 0.0), (r - EDGE_FACE - SUPPORT, 0.0)], SEG, CAST), _turn(skin, CAST)]


LID_BREAK, LID_SKIRT, LID_BAND = 0.25 * MM, 0.5 * MM, 1.5 * MM  # around the shadow gap of a lid


def _lid_rim(lid: float) -> float:
    """Where the trumpet starts under a lid whose dome takes ``lid`` of the wall."""
    return lid + LID_SKIRT + SHADOW + LID_BAND


def _lid_end(r: float, rt: float, lid: float, flare: float, reach: float) -> list[Mesh]:
    """A free end: a white lid rounded to a soft dome (the round takes ``lid`` of the wall and runs
    0.65 r in over the face), a fine shadow gap, then a band of the casting and the trumpet in to
    the column."""
    over, e, deep = 0.65 * r, LID_BREAK, 1.2 * MM
    back = lid + LID_SKIRT  # the lid's back: the near side of the shadow gap
    dome = _points([(r - over - SUPPORT, 0.0)], g2_corner((r - over, 0.0), (r, 0.0), (r, lid), 13), g2_corner((r, back - e), (r, back), (r - e, back), 2))
    out = [lathe([(0.0, 0.0), dome[0]], SEG, CAST), _turn(dome, CAST)]
    out.append(lathe([(r - e, back), (r - deep, back), (r - deep, back + SHADOW), (r - e, back + SHADOW)], SEG, SHADE))
    rim = _lid_rim(lid)
    skin = _points(g2_corner((r - e, back + SHADOW), (r, back + SHADOW), (r, back + SHADOW + e), 2), _flare(r, rt, rim, flare), [(rt, reach)])
    out.append(_turn(skin, CAST))
    return out


def _pierced(profile, ja: int, jb: int, height, count: int, bolt: float, hole: float, floor: float, material: str, floor_material: str, start: int = 0, segments: int = SEG, mouth: float = 0.25 * MM) -> tuple[list[Mesh], list]:
    """A profile ``(radius, z)`` turned about Z as one smooth skin (see ``_turn``), with ``count``
    round pockets of radius ``hole`` (at the mouth) sunk straight down into it on the bolt circle
    ``bolt``, to the height ``floor``. Between the rings ``ja`` and ``jb`` of the profile (radius
    falling from one to the other, the pockets inside) the skin must be a height field,
    ``height(radius)``.

    The skin keeps its own rings and meridians right up to each pocket: only the cells the pocket
    crosses are cut along its rim (the cut points lie on the cells' own edges, shared by the cells
    on both sides). So every vertex but those on the rim sits among the faces it has anywhere else
    on the skin, and the skin shades as smoothly around a pocket as away from it, whatever the
    pocket cuts: a round, the blend rising behind it. Returns the meshes (skin, pocket walls and
    floors) and the pocket centres."""
    profile = np.asarray(profile, dtype=float)
    step = 2 * math.pi / segments
    per = segments // count
    half = int(np.clip(math.ceil(math.asin(min(1.0, (hole + 0.2 * MM) / bolt)) / step), 1, per // 2))
    angles = step * np.arange(segments)
    points = [np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(segments, z)]) for r, z in profile]
    grid = np.concatenate(points)
    extra: list = []  # vertices on the rims
    faces, centres, pockets = [], [], []
    centre_of = {}
    for k in range(count):
        c = start + k * per
        centres.append(np.array([bolt * math.cos(c * step), bolt * math.sin(c * step)]))
        for i in range(c - half, c + half):
            centre_of[i % segments] = k
    rims: list = [dict() for _ in range(count)]  # vertex -> its angle around the pocket
    cuts: dict = {}

    def add(point, k: int) -> int:
        extra.append(point)
        index = len(grid) + len(extra) - 1
        rims[k][index] = math.atan2(point[1] - centres[k][1], point[0] - centres[k][0])
        return index

    def crossing(a: int, b: int, k: int) -> list:
        """Where the edge from grid vertex a to b crosses the rim of pocket k: (place along it, vertex)."""
        if (a, b) in cuts:
            return cuts[(a, b)]
        if (b, a) in cuts:
            return [(1.0 - u, v) for u, v in reversed(cuts[(b, a)])]
        p, d = grid[a], grid[b] - grid[a]
        f = p[:2] - centres[k]
        qa, qb, qc = float(d[:2] @ d[:2]), 2.0 * float(f @ d[:2]), float(f @ f) - hole * hole
        root = qb * qb - 4.0 * qa * qc
        found = []
        if root > 1e-12 * qa * hole * hole:
            for u in sorted(((-qb - math.sqrt(root)) / (2 * qa), (-qb + math.sqrt(root)) / (2 * qa))):
                if 1e-9 < u < 1.0 - 1e-9:
                    found.append((u, add(p + u * d, k)))
        cuts[(a, b)] = found
        return found

    for a in range(len(profile) - 1):
        for i in range(segments):
            j = (i + 1) % segments
            corners = [a * segments + i, a * segments + j, (a + 1) * segments + j, (a + 1) * segments + i]
            k = centre_of.get(i) if ja <= a < jb else None
            if k is None:
                faces += [(corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])]
                continue
            centre = centres[k]
            outside = [float(np.hypot(*(grid[v][:2] - centre))) >= hole for v in corners]
            walk = []  # around the cell: its corners outside the pocket and the cuts, each (vertex, kind)
            for e in range(4):
                v, w = corners[e], corners[(e + 1) % 4]
                if outside[e]:
                    walk.append((v, "corner"))
                d = grid[w][:2] - grid[v][:2]
                for u, cut in crossing(v, w, k):
                    at = grid[v][:2] + u * d
                    walk.append((cut, "in" if float(d @ (at - centre)) < 0 else "out"))
            if not any(kind != "corner" for _, kind in walk):
                if all(outside):
                    faces += [(corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])]
                continue
            where = {v: n for n, (v, kind) in enumerate(walk)}
            leaving = sorted((rims[k][v], v) for v, kind in walk if kind == "out")
            done = set()
            for first, kind in walk:
                if kind != "out" or first in done:
                    continue
                polygon, v = [], first
                while True:
                    done.add(v)
                    n = where[v]
                    while True:  # along the cell's edge, outside the pocket, to where it enters
                        polygon.append(walk[n][0])
                        if walk[n][1] == "in":
                            break
                        n = (n + 1) % len(walk)
                    enter = rims[k][walk[n][0]]
                    turn, v = min(((enter - angle) % (2 * math.pi), w) for angle, w in leaving)  # clockwise around the rim to where it leaves
                    for m in range(1, int(turn / math.radians(11.0)) + 1):
                        angle = enter - turn * m / (int(turn / math.radians(11.0)) + 1)
                        x, y = centre[0] + hole * math.cos(angle), centre[1] + hole * math.sin(angle)
                        polygon.append(add(np.array([x, y, float(height(math.hypot(x, y)))]), k))
                    if v == first:
                        break
                flat = np.array([(grid[v] if v < len(grid) else extra[v - len(grid)])[:2] for v in polygon]) / MM
                faces += [tuple(polygon[n] for n in triangle) for triangle in triangulate(flat)]
    everything = np.concatenate([grid, np.asarray(extra).reshape(-1, 3)])
    for k in range(count):
        centre = centres[k]
        around = np.array(sorted(rims[k].values()))
        order = sorted(rims[k], key=rims[k].get)
        n = len(order)
        top = everything[order]
        bore = centre + (hole - mouth) * np.column_stack([np.cos(around), np.sin(around)])
        neck = np.column_stack([bore, top[:, 2] - mouth])  # the pocket's mouth is broken with a fine chamfer
        bottom = np.column_stack([bore, np.full(n, floor)])
        wall = [(i, (i + 1) % n, n + (i + 1) % n) for i in range(n)] + [(i, n + (i + 1) % n, n + i) for i in range(n)]
        pockets.append(Mesh(np.concatenate([top, neck]), np.asarray(wall, dtype=int), material))
        pockets.append(Mesh(np.concatenate([neck, bottom]), np.asarray(wall, dtype=int), material))
        disc = np.concatenate([[[centre[0], centre[1], floor]], bottom])
        pockets.append(Mesh(disc, np.asarray([(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], dtype=int), floor_material))
    faces = np.asarray(faces, dtype=int)
    keep = np.zeros(len(everything), dtype=bool)
    keep[faces] = True  # the skin's own vertices inside a pocket are not used
    renumber = np.cumsum(keep) - 1
    return [Mesh(everything[keep], renumber[faces], material)] + pockets, centres


def _by_turn(curve, stride: int, fine_from: float, fine_to: float, most: int = 12, reach: float = 1.0 * MM, grow: float = 1.35) -> np.ndarray:
    """Rings picked from a densely, evenly sampled profile: every ``stride`` samples, and where the
    radius lies between ``fine_from`` and ``fine_to`` by how far the profile turns there: a ring
    every 2.5 degrees of turn (but about ``most`` rings at most), never more than ``reach`` apart.
    Away from there on either side each band may turn only ``grow`` times what the one before it
    did, so neighbouring bands never differ much (a vertex between unlike bands shades off true)."""
    curve = np.asarray(curve, dtype=float)
    d = np.diff(curve, axis=0)
    angle = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    turn = np.concatenate([[0.0], np.abs(np.diff(angle)), [0.0]])  # at every sample
    step = np.concatenate([[0.0], np.hypot(d[:, 0], d[:, 1])])  # from the sample before
    inside = (curve[:, 0] >= fine_from) & (curve[:, 0] <= fine_to)
    fine = max(2.5, float(turn[inside].sum()) / most)
    start = int(np.argmin(np.abs(curve[:, 0] - 0.5 * (fine_from + fine_to))))
    picked = {0, start, len(curve) - 1}
    for way in (1, -1):
        last, turned, run, allowed = start, 0.0, 0.0, fine
        n = start + way
        while 0 < n < len(curve) - 1:
            turned += turn[n if way > 0 else n + 1]
            run += step[n if way > 0 else n + 1]
            if abs(n - last) >= stride or turned >= allowed or (inside[n] and run >= reach):
                picked.add(n)
                allowed = fine if inside[n] else max(fine, grow * max(turned, allowed if turned >= allowed else 0.0))
                last, turned, run = n, 0.0, 0.0
            n += way
    return curve[sorted(picked)]


def _foot_curve(r: float, rt: float, t: float, bell: float) -> np.ndarray:
    """The foot's skin from the wall of the flange to the column, densely sampled: the round over
    the flange's edge runs straight into the bell (they meet flat, with no curvature)."""
    over = 0.36 * (r - rt)  # how far the round over the flange's edge runs in: there the bell begins
    return np.asarray(_points(g2_corner((r, 0.4 * t), (r, t), (r - over, t), 500), g2_corner((r - over, t), (rt, t), (rt, t + bell), 700)))


def _foot_end(r: float, rt: float, t: float, bell: float, reach: float) -> list[Mesh]:
    """The robot's base: a foot flange with a generous round over its edge, running straight into
    a wide bell blend that lets the column grow out of it. The mounting screws sit small and deep
    in counterbores cut straight down where the round meets the bell, the calmest place on the
    foot: there the skin is all but flat."""
    gap = r - rt
    sink = float(np.clip(0.18 * gap, 1.5 * MM, 2.6 * MM))  # the counterbore's radius
    bolt = r - 0.37 * gap
    count = 4
    dense = _foot_curve(r, rt, t, bell)
    field = dense[::-1]  # radius rising: the bell, then the round

    def height(radius):
        return np.interp(radius, field[:, 0], field[:, 1])

    before = _points(_used_edge(r))
    curve = _by_turn(dense, 48, bolt - sink - 0.3 * MM, bolt + sink + 0.3 * MM)
    skin = _points(before, curve, [(rt, reach)])
    first, last = len(before), len(before) + len(curve) - 1
    ja = max(j for j in range(first, last) if skin[j][0] >= bolt + sink + 0.1 * MM)
    jb = min(j for j in range(first, last) if skin[j][0] <= bolt - sink - 0.1 * MM)
    mouth = 0.25 * MM
    head = sink - mouth - 0.3 * MM
    tall = 1.1 * head
    floor = max(t - tall - 1.8 * MM, 1.5 * MM)
    out = [lathe([(0.0, 0.0), (r - EDGE_FACE - SUPPORT, 0.0)], SEG, CAST)]
    pierced, centres = _pierced(skin, ja, jb, height, count, bolt, sink, floor, CAST, SHADE, start=SEG // (2 * count), mouth=mouth)
    out += pierced
    screw = _cap_screw(head, tall, 1.0 * head, SCREW, 16)
    for x, y in centres:
        out += [m.moved((x, y, floor + 0.03 * MM)) for m in screw]
    return out


def _port_cap(rt: float, g: float) -> list[Mesh]:
    """The cable exit of the base, closed: a small white cap of radius g on the column wall (about
    +Z from the wall's surface at z = 0), softly rounded, in a fine shadow gap."""
    sag = rt - math.sqrt(rt * rt - (g + SHADOW) ** 2)
    proud = 0.8 * MM
    cap = _points([(g, -sag - 0.3 * MM)], g2_corner((g, 0.15 * MM), (g, proud), (g - 0.55 * g, proud), 9), [(g - 0.55 * g - SUPPORT, proud)])
    gap = lathe([(g + SHADOW, -sag - 0.5 * MM), (g + SHADOW, 0.1 * MM), (g - 0.1 * MM, 0.1 * MM)], 32, SHADE)
    return [gap, _turn(cap, CAST, 32), lathe([cap[-1], (0.0, proud)], 32, CAST)]


@model("tube")
def tube(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the pedestal of a collaborative robot: a white casting whose column grows out of
    a bolted foot through a bell blend and flares in a trumpet to the joint it carries."""
    shaft, low = build.geoms[0], build.geoms[1]
    rt, length = float(shaft.size[0]), float(shaft.size[1])
    r, t = float(low.size[0]), float(low.size[1])
    gap = r - rt
    foot_free, top_free = "base" in free, "end" in free
    lid = min(0.42 * r, 0.22 * length)  # how much of the wall the dome of a lid takes
    rim_foot = _lid_rim(lid) if foot_free else min(t, 0.3 * length)
    rim_top = _lid_rim(lid) if top_free else min(0.5 * t, 0.2 * length)
    # the bell and the trumpet go as far as the column lets them; on a long column they grow with it
    want_top = float(np.clip(0.10 * length, 3.4 * gap, 6.0 * gap))
    want_foot = want_top if foot_free else float(np.clip(0.07 * length, 2.6 * gap, 4.5 * gap))
    room = length - rim_foot - rim_top
    scale = min(1.0, room / (want_foot + want_top))
    h_foot, h_top = scale * want_foot, scale * want_top
    straight = room - h_foot - h_top
    split = rim_foot + h_foot + 0.5 * straight
    if foot_free:
        foot = _lid_end(r, rt, lid, h_foot, split)
    else:
        foot = _foot_end(r, rt, rim_foot, h_foot, split)
    top = _lid_end(r, rt, lid, h_top, length - split) if top_free else _plain_end(r, rt, rim_top, h_top, length - split)
    meshes = foot + [m.mirrored(2).moved((0.0, 0.0, length)) for m in top]
    # the closed cable exit near the foot, on the +X side, where the column has a calm stretch for it
    g = float(np.clip(0.11 * rt, 2.6 * MM, 4.0 * MM))
    if not foot_free and rt >= 22 * MM and straight >= 5.0 * g:
        meshes += [_radial(m, rt, rim_foot + h_foot + 2.0 * g, math.pi / 2) for m in _port_cap(rt, g)]
    return {shaft.group: [m for m in meshes if m is not None]}
