"""Integrated robot joint modules (four sizes from one parametric model).

The joint of a collaborative industrial arm as one cast part: a short T of white powder-coated
aluminium (the barrel along the axis, the side mounting boss blended into it with a cast fillet),
machined bare where it bolts on (the back face and the end of the boss, each with a circle of
counterbored socket screws, dowel holes and the bore of the hollow shaft), a graphite cap ring at
the back, a slim orange anodised ring under the output flange, shallow cooling grooves milled into
the flanks of the motor half, a housing seam, a flush status light, two plug screws and a
laser-marked type label with the direction of positive rotation. The turning group is the black
output flange: tapped holes on an ISO-style bolt circle, a dowel bore, a centring recess, the hollow
shaft and an index notch at +X. Every dimension comes from the kit's collision shapes.

Drawn in millimetres and scaled to metres at the end.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, circle, lathe
from robot_builder.cad.motion import _annulus, _cap_screw, _feature, _feature_radius, _hole, _ring_fill
from robot_builder.cad.servos import _place, _skin

for _name, _look, _pbr in (
    # the house materials of the arm family (the links define the same three with the same values)
    ("cast_white", ((0.93, 0.93, 0.91, 1.0), 0.35, 0.45, 0.02), (0.0, 0.42)),  # satin powder coat on cast aluminium
    ("accent_orange", ((0.84, 0.36, 0.12, 1.0), 0.75, 0.75, 0.06), (1.0, 0.35)),  # anodised ring: the family's mark
    ("cap_graphite", ((0.16, 0.17, 0.19, 1.0), 0.30, 0.40, 0.02), (0.0, 0.50)),  # moulded cap rings and bezels
    ("joint_led", ((0.30, 0.95, 0.55, 1.0), 0.90, 0.90, 0.10), (0.0, 0.15)),  # status light lens
    ("engraving", ((0.03, 0.03, 0.035, 1.0), 0.10, 0.20, 0.0), (0.0, 0.75)),  # laser marking (as in motion.py)
    ("bore_shadow", ((0.02, 0.02, 0.022, 1.0), 0.05, 0.10, 0.0), (0.0, 0.95)),
):
    MATERIALS.setdefault(_name, _look)
    PBR.setdefault(_name, _pbr)

MM = 0.001
N = 96  # facets around the barrel, the boss and the flange
FLANGE = "steel_dark"  # black oxide
MACHINED = "aluminium"


# -- helpers ---------------------------------------------------------------------------------------


def _loop(radius, z: float, angles: np.ndarray) -> np.ndarray:
    radius = np.broadcast_to(np.asarray(radius, dtype=float), angles.shape)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(len(angles), float(z))])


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
    "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    "m": [[(0, 0), (0, 4)], [(0, 3.2), (0.8, 4), (1.3, 4), (2, 3.2), (2, 0)], [(2, 3.2), (2.8, 4), (3.3, 4), (4, 3.2), (4, 0)]],
    ".": [[(1.9, 0.2), (2.1, 0.2)]],
    "-": [[(0.6, 3), (3.4, 3)]],
}


def _strokes(lines, place, stroke: float, lift: float = 0.05, material: str = "engraving") -> Mesh | None:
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


def _bolted_face(r_bore: float, r_rim: float, circle_r: float, d: float, screws: int, dowels: tuple, parent: str, deep: float = 0.0) -> list[Mesh]:
    """A machined mounting face looking up at z = 0, everything cut into it: counterbored socket
    screws on a bolt circle, reamed dowel holes between them (``dowels``: sector indices of twelve),
    and the bore of the hollow shaft in the middle."""
    sectors = 2 * screws
    items, out = [], []
    for k in range(sectors):
        angle = 360.0 * k / sectors
        kind = "cb" if k % 2 == 0 else ("bore" if k in dowels else None)
        size = d if kind == "cb" else 0.8 * d
        items.append((angle, circle_r, _feature_radius(kind, size) if kind else None))
        if kind:
            a = math.radians(angle)
            cut = _feature(kind, size, parent) if kind == "bore" else _hole(0.8 * size + 0.4, size + 0.35, 0.2, 20, parent) + [_cap_screw(size, material="steel_dark").moved((0.0, 0.0, -size - 0.35))]
            out += [m.moved((circle_r * math.cos(a), circle_r * math.sin(a), 0.0)) for m in cut]
    lip = 0.3
    out.append(_annulus(r_bore + lip, r_rim, 0.0, items, parent, n=N))
    out += _hole(r_bore, deep or max(6.0, 1.2 * r_bore), lip, N, parent)
    return out


# -- the housing -----------------------------------------------------------------------------------


def _barrel(r: float, hc: float, rh: float, band: float) -> tuple[list, dict]:
    """The barrel about Z from the back face (z = 0) to the shoulder under the flange (z = hc)."""
    angles = 2 * math.pi * np.arange(N) / N
    degrees = np.degrees(angles)
    zb, zo = 0.8 + band, hc - 0.8 - band  # top of the graphite cap ring, bottom of the orange ring
    seam = zb + 0.46 * (zo - zb)  # where the motor half meets the gear half
    lower = seam - zb
    out = [lathe([(r - 0.9, 0.0), (r - 0.1, 0.8)], N, MACHINED)]
    out.append(lathe([(r - 0.1, 0.8), (r - 0.35, 0.86), (r - 0.35, zb - 0.06)], N, "cap_graphite"))

    # cooling grooves milled into both flanks of the motor half, running out towards the front
    off = np.minimum(np.abs(degrees - 90.0), np.abs(degrees - 270.0))
    t = np.clip((38.0 - off) / 7.0, 0.0, 1.0)
    window = t * t * (3 - 2 * t)
    count = 4
    pitch = lower / (count + 0.9)
    width = 0.5 * pitch
    depth = min(1.2, 0.36 * width)
    rings = [_loop(r - 0.35, zb - 0.06, angles), _loop(r, zb, angles)]
    for k in range(count):
        zc = zb + pitch * (k + 0.95)
        dip = depth * window
        rings += [_loop(r, zc - width / 2, angles), _loop(r - dip, zc - width / 2 + 0.6 * depth, angles), _loop(r - dip, zc + width / 2 - 0.6 * depth, angles), _loop(r, zc + width / 2, angles)]
    rings += [_loop(r, seam - 0.15, angles), _loop(r - 0.25, seam - 0.15, angles)]
    out.append(_skin(rings, "cast_white"))
    out.append(lathe([(r - 0.25, seam - 0.15), (r - 0.25, seam + 0.15)], N, "cap_graphite"))
    out.append(lathe([(r - 0.25, seam + 0.15), (r, seam + 0.15), (r, zo - 0.3), (r - 0.3, zo - 0.3)], N, "cast_white"))
    out.append(lathe([(r - 0.3, zo - 0.3), (r - 0.3, zo)], N, "cap_graphite"))
    seal = r - 0.8 - 0.45 * (r - 0.8 - rh)  # the orange ring carries the dust seal of the output bearing
    out.append(lathe([(r - 0.3, zo), (r, zo), (r, hc - 0.8), (r - 0.8, hc), (seal, hc)], N, "accent_orange"))
    out.append(lathe([(seal, hc), (seal - 0.2, hc - 0.5), (rh - 1.5, hc - 0.5)], N, "cap_graphite"))
    return out, {"zb": zb, "zo": zo, "seam": seam}


def _boss(r: float, hc: float, rb: float, reach: float, f_low: float, f_high: float) -> list:
    """The side mounting boss, drawn about its own axis (local z = out of the housing, local x = the
    joint's axis) and then laid along -X: a cast fillet where it runs into the barrel, a short
    straight neck and a machined, bolted end face."""
    phi = 2 * math.pi * np.arange(N) / N
    c, s = np.cos(phi), np.sin(phi)
    fillet = f_low + (f_high - f_low) * s * s  # a wider blend at the flanks, where there is room

    def ring(rho, off):
        return np.column_stack([rho * c, rho * s, np.sqrt(np.maximum(r * r - (rho * s) ** 2, 0.0)) + off])

    rings = [ring(rb + fillet + 0.6, -0.1)]
    for theta in np.radians(np.linspace(90.0, 0.0, 8)):
        rings.append(ring(rb + fillet * (1 - math.cos(theta)), fillet * (1 - math.sin(theta))))
    end = reach - 1.6
    rings += [_loop(rb, end, phi), _loop(rb - 0.15, end, phi)]
    out = [_skin(rings, "cast_white", crisp={len(rings) - 2})]
    out.append(lathe([(rb - 0.15, end), (rb - 0.15, reach - 0.7), (rb - 0.85, reach)], N, MACHINED))
    face = _bolted_face(0.30 * rb, rb - 0.85, 0.68 * rb, max(2.0, 0.085 * r), 6, (), MACHINED, deep=reach - r - 0.6)  # the bore stops short of the barrel
    out += [m.moved((0.0, 0.0, reach)) for m in face]
    return [_place(m, (0.0, 0.0, hc / 2), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) for m in out]


def _case(r: float, hc: float, rb: float, reach: float, rh: float, label: tuple) -> list:
    rbv = rb - min(0.08 * rb, 2.0)  # a little slimmer than what collides, so the end rings run clear of it
    f_low = 1.0
    band = hc / 2 - rbv - f_low - 1.1  # what is left above and below the boss for the two rings
    band = max(1.2, min(band, 0.07 * r + 1.0))
    out, at = _barrel(r, hc, rh, band)
    out += _boss(r, hc, rbv, reach, f_low, f_low + 0.08 * r)
    # the back: a machined mounting face with the screws that hold the module, two dowels, the cable bore
    back = _bolted_face(0.22 * r, r - 0.9, 0.72 * r, 0.10 * r, 6, (1, 7), MACHINED)
    out += [m.moved((0.0, 0.0, 0.0), (180.0, 0.0, 0.0)) for m in back]

    zb, zo, seam = at["zb"], at["zo"], at["seam"]
    upper, lower = zo - seam, seam - zb
    # status light, flush in the front of the motor half, between two plug screws
    lens = max(1.5, 0.05 * r)
    z_light = zb + 0.5 * lower
    out.append(_radial(lathe([(lens + 0.9, -0.6), (lens + 0.9, 0.04), (lens + 0.75, 0.1), (lens, 0.1)], 28, "cap_graphite"), r - 0.02, 0.0, z_light))
    out.append(_radial(lathe([(lens, 0.1), (0.85 * lens, 0.2), (0.5 * lens, 0.27), (0.0, 0.29)], 28, "joint_led"), r - 0.02, 0.0, z_light))
    plug = max(2.0, 0.09 * r)
    for azimuth in (-36.0, 36.0):
        out.append(_radial(lathe([(0.8 * plug + 0.35, -0.3), (0.8 * plug + 0.35, 0.02), (0.0, 0.02)], 20, "bore_shadow"), r - 0.03, azimuth, z_light))
        out.append(_radial(_cap_screw(plug, 18, "steel_dark", low=0.5), r + 0.08 - 0.5 * plug, azimuth, z_light))
    # laser marking on the front of the gear half: type and rating, and which way is positive
    name, rating = label
    out.append(_strokes(_text_lines(name, 0.21 * upper), _on_barrel(r, 0.0, seam + 0.56 * upper), 0.03 * upper))
    out.append(_strokes(_text_lines(rating, 0.12 * upper), _on_barrel(r, 0.0, seam + 0.28 * upper), 0.017 * upper))
    half, head = 0.30 * r, 0.05 * upper
    arrow = [[(-half, 0.0), (half, 0.0)], [(half - 1.4 * head, head), (half, 0.0), (half - 1.4 * head, -head)], [(-half, -0.7 * head), (-half, 0.7 * head)]]
    out.append(_strokes(arrow, _on_barrel(r, 0.0, seam + 0.84 * upper), 0.017 * upper))
    return out


# -- the output flange -----------------------------------------------------------------------------


def _flange(r: float, rh: float, hc: float, h: float) -> list:
    c = 0.6
    r_mid, r_pilot, r_bore, r_bolts = 0.90 * rh, 0.48 * rh, 0.25 * rh, 0.78 * rh
    d = 0.12 * r
    lip = 0.14 * d + 0.1
    tap = 0.42 * d + lip
    r_mid = max(r_mid, r_bolts + tap + 0.5)
    # the rim, with an index notch at +X
    half = min(0.9 / rh, 0.8 * 2 * math.pi / N)
    notch = min(1.3, 0.75 * (rh - c - r_mid))
    angles = np.concatenate([[0.0, half], 2 * math.pi * np.arange(1, N) / N, [2 * math.pi - half]])
    cut = np.zeros(len(angles))
    cut[0] = notch
    top = _loop(rh - c - cut, h, angles)
    out = [_skin([_loop(rh - 0.4 - cut, hc, angles), _loop(rh - cut, hc + 0.4, angles), _loop(rh - cut, h - c, angles), top], FLANGE)]
    inner = circle(r_mid, N)
    triangles = _ring_fill(top[:, :2], inner)
    out.append(Mesh(np.concatenate([top, np.column_stack([inner, np.full(N, h)])]), np.asarray(triangles, dtype=int), FLANGE))
    # the mounting face: tapped holes, one dowel bore in line with the notch, a centring recess, the hollow shaft
    items = []
    for k in range(12):
        angle = 30.0 * k
        a = math.radians(angle)
        at = (r_bolts * math.cos(a), r_bolts * math.sin(a), h)
        if k % 2 == 1:
            items.append((angle, r_bolts, tap))
            out += [m.moved(at) for m in _hole(0.42 * d, min(1.4 * d, h - hc - 1.5), lip, 20, FLANGE, thread=0.18 * d + 0.1)]
        elif k == 0:
            items.append((angle, r_bolts, 0.4 * d + 0.25))
            out += [m.moved(at) for m in _hole(0.4 * d, min(1.1 * d, h - hc - 1.5), 0.25, 20, "steel")]
        else:
            items.append((angle, r_bolts, None))
    out.append(_annulus(r_pilot + 0.3, r_mid, h, items, FLANGE, n=N))
    out.append(lathe([(r_pilot + 0.3, h), (r_pilot, h - 0.3), (r_pilot, h - 1.2), (r_bore + 0.3, h - 1.2), (r_bore, h - 1.5), (r_bore, h - 6.5)], N, FLANGE))
    out.append(lathe([(r_bore, h - 6.5), (0.0, h - 6.5)], N, "bore_shadow"))
    return out


# -- the part --------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _joint(dims: tuple, label: tuple) -> dict:
    r, hc, rb, reach, rh, h = dims
    groups = {"case": _case(r, hc, rb, reach, rh, label), "horn": _flange(r, rh, hc, h)}
    return {name: [m.scaled((MM, MM, MM)) for m in meshes if m is not None and len(m.faces)] for name, meshes in groups.items()}


@model("joint_s", "joint_m", "joint_l", "joint_xl")
def joint(part_type: str, params: dict, build) -> dict:
    case = [g for g in build.geoms if g.group == "case"]
    barrel = next(g for g in case if abs(g.pos[0]) < 1e-9)
    boss = next(g for g in case if g is not barrel)
    flange = next(g for g in build.geoms if g.group == "horn")
    r, hc = barrel.size[0] / MM, barrel.size[1] / MM
    dims = (round(r, 4), round(hc, 4), round(boss.size[0] / MM, 4), round(boss.size[1] / MM, 4), round(flange.size[0] / MM, 4), round(hc + flange.size[1] / MM, 4))
    torque = build.actuator.force if build.actuator is not None else 0.0
    label = (f"J-{2 * r:.0f}", f"{torque:g} Nm")
    made = _joint(dims, label)
    return {name: list(meshes) for name, meshes in made.items()}
