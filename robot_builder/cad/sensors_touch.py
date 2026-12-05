"""What the two sensors that feel look like.

``force_torque``    a six-axis wrist sensor of the usual kind: two anodised aluminium flanges (the
                    load side clear, the mounting side black) with a dark seal between them. The
                    load side has a bolt circle of counterbored cap screws, two dowel holes, three
                    tapped holes, a centre bore and laser-etched axis marks (an arrow at +X, a bar
                    at +Y), all cut into the flat face; the mounting side has a pilot recess, tapped
                    holes and dowel holes in its underside, a connector boss on +Y with an M8 socket,
                    and a rating label on its rim.
``finger_tactile``  the machined finger of ``finger_flat`` with a tactile array for a pad: a backing
                    plate, a pale sensing film, and on it a moulded dark elastomer skin of separate
                    taxels in a regular grid inside a rim (the film shows between them). Their
                    crests are the finger's X = 0 plane. An amber flex tail leaves the pad at the
                    side, runs down the finger's +Y edge to a flip-lock connector on a small
                    amplifier board by the mount.

Everything is read from ``build.geoms``: the gripping face and the port faces are the collision faces.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.fingers import _at, _blade, _cap, _cap_screw, _fan, _fillet, _frame, _grounded, _loop_circle, _prism, _skin, _xz
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, box, circle, cylinder, lathe, rectangle, ring_points, tube

MATERIALS.setdefault("polyimide", ((0.84, 0.50, 0.10, 1.0), 0.60, 0.70, 0.05))  # amber flex circuit
PBR.setdefault("polyimide", (0.0, 0.30))

SEG = 96  # facets round the flanges


# -- helpers ---------------------------------------------------------------------------------------


def _hole(cu: float, cv: float, radius: float, depth: float, material: str, wall: str | None = None, floor: str | None = None, lip: float = 0.00025, n: int = 28):
    """A blind hole in a face at w = 0 (facing +w): its mouth outline, and its chamfer, wall, floor."""
    mouth, bore = _loop_circle(cu, cv, radius + lip, n), _loop_circle(cu, cv, radius, n)
    wall = wall or material
    meshes = [_skin([_at(mouth, 0.0), _at(bore, -lip)], material), _skin([_at(bore, -lip), _at(bore, -depth)], wall), _fan(_at(bore, -depth), floor or wall)]
    return mouth, meshes


def _etch(loop, material: str = "screw", depth: float = 0.00008):
    """A laser-etched mark: a convex outline sunk a hair into the face, dark."""
    loop = np.asarray(loop, dtype=float)
    return loop, [_skin([_at(loop, 0.0), _at(loop, -depth)], material, smooth=False), _fan(_at(loop, -depth), material)]


def _holed_disc(radius: float, cuts, material: str) -> list[Mesh]:
    """A flat round face at w = 0 facing +w with ``cuts`` (outline, meshes) sunk into it. The cuts
    are joined to the rim from the outside in, so no join crosses another cut."""
    cuts = sorted(cuts, key=lambda cut: -float(np.max(np.linalg.norm(cut[0], axis=1))))
    flat, triangles = _cap(circle(radius, SEG), [cut[0] for cut in cuts])
    out = [Mesh(_at(flat, 0.0), triangles, material)]
    for _, meshes in cuts:
        out += meshes
    return out


def _arc_patch(radius: float, a0: float, a1: float, z0: float, z1: float, material: str, step: float = 3.0) -> Mesh:
    """A patch on a cylinder about Z, facing out: from a0 to a1 degrees, z0 to z1."""
    n = max(1, int(math.ceil((a1 - a0) / step)))
    angles = np.radians(np.linspace(a0, a1, n + 1))
    ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    vertices = np.concatenate([_at(ring, z0), _at(ring, z1)])
    faces = []
    for i in range(n):
        faces += [(i, i + 1, n + 2 + i), (i, n + 2 + i, n + 1 + i)]
    return Mesh(vertices, np.asarray(faces, dtype=int), material)


def _polar(radius: float, degrees: float) -> tuple[float, float]:
    return radius * math.cos(math.radians(degrees)), radius * math.sin(math.radians(degrees))


# -- force_torque ----------------------------------------------------------------------------------


@model("force_torque")
def force_torque(part_type: str, params: dict, build) -> dict:
    base = next(g for g in build.geoms if g.group == "base")
    out = next(g for g in build.geoms if g.group == "out")
    R = float(base.size[0])
    k = R / 0.0225
    zb0, zb1 = base.pos[2] - base.size[1] / 2, base.pos[2] + base.size[1] / 2
    zo0, zo1 = out.pos[2] - out.size[1] / 2, out.pos[2] + out.size[1] / 2
    gap = min(0.0006, 0.1 * (zo1 - zo0))  # half the seal's height
    c_face, c_in = 0.0005 * k, 0.0003 * k
    metal, dark = "aluminium", "aluminium_dark"  # the load side clear anodised, the mounting side black
    lower: list[Mesh] = []
    upper: list[Mesh] = []

    # The load side: flange with a groove turned in its rim, and a flat face full of detail.
    z0, z1 = zo0 + gap, zo1
    g0 = z0 + 0.22 * (z1 - z0)
    groove = 0.00045 * k
    upper.append(lathe([(R - 0.003 * k, z0), (R - c_in, z0), (R, z0 + c_in), (R, g0), (R - groove, g0 + groove), (R - groove, g0 + 2.2 * groove), (R, g0 + 3.2 * groove), (R, z1 - c_face), (R - c_face, z1)], SEG, metal))
    bolt_r, d = 0.0155 * k, 0.003 * k
    cuts = []
    screws = []
    sink = d + 0.0003 * k
    for x, y in ring_points(bolt_r, 6, 30.0):
        cuts.append(_hole(x, y, 0.9 * d + 0.0003 * k, sink, metal))
        screws.append(_cap_screw(d).moved((x, y, z1 - sink)))
    for angle in (60.0, 240.0):  # dowel holes, reamed (clear of the axis marks)
        cuts.append(_hole(*_polar(bolt_r, angle), 0.0015 * k, 0.004 * k, metal, floor="screw", lip=0.0002))
    for angle in (90.0, 210.0, 330.0):  # tapped holes
        cuts.append(_hole(*_polar(0.0095 * k, angle), 0.00125 * k, 0.005 * k, metal, wall="steel_dark", floor="screw", lip=0.0003, n=20))
    cuts.append(_hole(0.0, 0.0, 0.00475 * k, 0.9 * (z1 - z0), metal, floor="plastic_black", lip=0.0004, n=48))
    # Laser-etched axis marks: an arrow head at +X, a bar at +Y.
    cuts.append(_etch([(R - 0.0038 * k, -0.001 * k), (R - 0.0015 * k, 0.0), (R - 0.0038 * k, 0.001 * k)]))
    cuts.append(_etch(rectangle(0.0005 * k, 0.0016 * k) + np.array([0.0, R - 0.0023 * k])))
    cuts.append(_etch(rectangle(0.0026 * k, 0.00035 * k) + np.array([R - 0.0053 * k, 0.0])))  # the arrow's shaft
    upper += [m.moved((0.0, 0.0, z1)) for m in _holed_disc(R - c_face, cuts, metal)]
    upper += screws
    # The arrow carries on down the rim.
    upper.append(_arc_patch(R + 0.00002, -0.8, 0.8, z1 - 0.0026 * k, z1 - c_face - 0.0001, "screw", 0.8))

    # The mounting side: flange, pilot recess, tapped holes and a dowel hole in the underside.
    z0, z1 = zb0, zb1 - gap
    g1 = z1 - 0.22 * (z1 - z0)
    lower.append(lathe([(R - c_face, z0), (R, z0 + c_face), (R, g1 - 3.2 * groove), (R - groove, g1 - 2.2 * groove), (R - groove, g1 - groove), (R, g1), (R, z1 - c_in), (R - c_in, z1), (R - 0.003 * k, z1)], SEG, dark))
    cuts = [_hole(x, y, 0.00125 * k, 0.005 * k, dark, wall="steel_dark", floor="screw", lip=0.0003, n=20) for x, y in ring_points(bolt_r, 6, 0.0)]
    cuts += [_hole(*_polar(bolt_r, angle), 0.0015 * k, 0.003 * k, dark, floor="screw", lip=0.0002) for angle in (30.0, 210.0)]
    cuts.append(_hole(0.0, 0.0, 0.008 * k, 0.001 * k, dark, lip=0.0003, n=48))
    lower += [m.mirrored(2).moved((0.0, 0.0, z0)) for m in _holed_disc(R - c_face, cuts, dark)]
    # A rating label with its lines of print on the rim, away from the connector.
    lab0, lab1 = z0 + c_face + 0.0005 * k, g1 - 3.2 * groove - 0.0005 * k
    if lab1 - lab0 > 0.002:
        lower.append(_arc_patch(R + 0.00004, 198.0, 252.0, lab0, lab1, "label"))
        rows = 3
        pitch = (lab1 - lab0) / (rows + 0.6)
        for row, (a0, a1, ink) in enumerate(((203.0, 236.0, "screw"), (203.0, 226.0, "screw"), (203.0, 247.0, "plastic_blue"))):
            top = lab1 - 0.45 * pitch - row * pitch
            lower.append(_arc_patch(R + 0.00007, a0, a1, top - 0.5 * pitch, top, ink))
    # The seal between the two halves.
    lower.append(tube(R - 0.0009 * k, R - 0.003 * k, 2 * gap + 0.0002, 0.0, SEG, "rubber").moved((0.0, 0.0, zb1)))
    # The connector boss on +Y: an M8 socket between two small screws.
    boss_out, boss_in = R + 0.0009, R - 0.004 * k
    boss_z0, boss_z1 = z0 + 0.14 * (z1 - z0), z1 - 0.1 * (z1 - z0)
    boss_w = 0.013 * k
    lower.append(box((boss_w, boss_out - boss_in, boss_z1 - boss_z0), 0.0006, dark).moved((0.0, (boss_out + boss_in) / 2, (boss_z0 + boss_z1) / 2)))

    def front(mesh: Mesh) -> Mesh:  # local +z out of the boss along +Y
        return _frame(mesh, (0.0, boss_out, (boss_z0 + boss_z1) / 2), (-1, 0, 0), (0, 0, 1), (0, 1, 0))

    shell = min(0.003 * k, 0.42 * (boss_z1 - boss_z0))
    socket = [
        tube(shell, 0.78 * shell, 0.0013, 0.0002, 32, "steel").moved((0, 0, 0.00025)),
        cylinder(0.78 * shell, 0.0006, 0.0, 32, "plastic_black").moved((0, 0, 0.0002)),
        box((0.2 * shell, 0.3 * shell, 0.0007), 0.0, "plastic_black").moved((0, 0.7 * shell, 0.00035)),  # the key
    ]
    socket += [cylinder(0.11 * shell, 0.0006, 0.00008, 12, "gold").moved((x, y, 0.0006)) for x, y in ring_points(0.42 * shell, 4, 45.0)]
    socket += [_cap_screw(0.0016).scaled((1.0, 1.0, 0.5)).moved((side * 0.36 * boss_w, 0.0, 0.0)) for side in (-1.0, 1.0)]
    lower += [front(m) for m in socket]
    return {base.group: lower, out.group: upper}


# -- finger_tactile --------------------------------------------------------------------------------


@model("finger_tactile")
def finger_tactile(part_type: str, params: dict, build) -> dict:
    pad = next(g for g in build.geoms if g.tag == "tactile")
    spine = next(g for g in build.geoms if g is not pad)
    thick, width, length = (float(v) for v in spine.size)
    x_back, x_front = spine.pos[0] - thick / 2, spine.pos[0] + thick / 2
    meshes = _blade(x_back, x_front, length, width)

    # The pad, from the finger out: backing plate, sensing film, moulded skin of taxels in a rim.
    face = float(pad.pos[0] + pad.size[0] / 2)
    stack = face - x_front
    z0, z1 = pad.pos[2] - pad.size[2] / 2 + 0.00025, pad.pos[2] + pad.size[2] / 2 - 0.0003
    half = width / 2 - 0.0003
    zc, span = (z0 + z1) / 2, z1 - z0
    x_plate, x_film = x_front + 0.32 * stack, x_front + 0.66 * stack
    meshes.append(box((x_plate - x_front + 0.0001, 2 * half, span), 0.00012, "plastic_black").moved(((x_plate + x_front - 0.0001) / 2, 0.0, zc)))
    inset = 0.00012
    meshes.append(box((x_film - x_plate + 0.0001, 2 * (half - inset), span - 2 * inset), 0.0001, "label").moved(((x_film + x_plate - 0.0001) / 2, 0.0, zc)))
    rim_in, rim_w, groove = 0.0003, 0.0006, 0.0006
    rim_top = face - 0.25 * (face - x_film)
    ry, rz = half - rim_in, span / 2 - rim_in
    if ry > 2 * rim_w and rz > 2 * rim_w:
        rim_h = rim_top - x_film + 0.00005
        rim_x = (rim_top + x_film - 0.00005) / 2
        for sign in (-1.0, 1.0):
            meshes.append(box((rim_h, rim_w, 2 * rz), 0.00012, "rubber").moved((rim_x, sign * (ry - rim_w / 2), zc)))
            meshes.append(box((rim_h, 2 * ry - 2 * rim_w + 0.0002, rim_w), 0.00012, "rubber").moved((rim_x, 0.0, zc + sign * (rz - rim_w / 2))))
    fy, fz = 2 * (ry - rim_w - groove), 2 * (rz - rim_w - groove)  # the field of taxels
    if fy > 0.001 and fz > 0.001:
        cols = max(1, min(18, int(round((fy + groove) / 0.0026))))
        rows = max(1, min(18, int(round((fz + groove) / 0.0026))))
        py, pz = (fy + groove) / cols, (fz + groove) / rows
        sy, sz = py - groove, pz - groove
        tall = face - x_film + 0.00005
        taxel = box((tall, sy, sz), min(0.0002, 0.3 * min(sy, sz, tall)), "rubber")
        for c in range(cols):
            for r in range(rows):
                meshes.append(taxel.moved((face - tall / 2, (c - (cols - 1) / 2) * py, zc + (r - (rows - 1) / 2) * pz)))

    # The flex tail: out from under the pad at +Y, down the edge of the finger to the amplifier board.
    edge = width / 2
    board_z0, board_z1 = 0.0015, 0.0069
    arm_z0 = max(z0 + 0.0012, board_z1 + 0.0026)
    arm_z1 = arm_z0 + 0.003
    if arm_z1 <= z1 - 0.0005 and thick >= 0.004:
        xa, xb, xf = x_front - 0.0040, x_front - 0.0012, x_film
        tail_z0 = board_z1 + 0.0004
        outline = _fillet([(xa, tail_z0), (xb, tail_z0), (xb, arm_z0), (xf, arm_z0), (xf, arm_z1), (xa, arm_z1)], [0.0, 0.0, 0.0009, 0.0002, 0.0002, 0.0012])
        flex, _ = _prism(outline, edge - 0.00002, edge + 0.00014, "polyimide", 0.0)
        meshes += [_xz(m) for m in flex]
        # where it folds round the edge of the pad
        meshes.append(box((xf - x_front, 0.0006, arm_z1 - arm_z0 - 0.0004), 0.00008, "polyimide").moved(((xf + x_front) / 2, edge - 0.00018, (arm_z0 + arm_z1) / 2)))
        # copper under the coverlay
        tracks = 5
        for i in range(tracks):
            x = xa + (xb - xa) * (i + 1) / (tracks + 1)
            meshes.append(box((0.00022, 0.00003, arm_z0 - tail_z0), 0.0, "gold").moved((x, edge + 0.00015, (arm_z0 + tail_z0) / 2)))
        # the amplifier board with its flip-lock connector, a chip and two passives
        bx = (xa + xb) / 2
        board_t = 0.0005
        top = edge + board_t
        meshes.append(box((0.0046, board_t + 0.00005, board_z1 - board_z0), 0.00008, "pcb").moved((bx, edge + board_t / 2 - 0.000025, (board_z0 + board_z1) / 2)))
        meshes.append(box((0.0037, 0.0009, 0.0017), 0.00012, "plastic_white").moved((bx, top + 0.00045, board_z1 - 0.00085)))
        meshes.append(box((0.0039, 0.0014, 0.0008), 0.00012, "plastic_black").moved((bx, edge + 0.00075, board_z1 + 0.0003)))  # the latch the flex goes under
        pins = 6
        for i in range(pins):
            x = bx + (i - (pins - 1) / 2) * 0.00055
            meshes.append(box((0.00025, 0.00014, 0.0005), 0.0, "gold").moved((x, top + 0.00007, board_z1 - 0.0019)))
        meshes.append(box((0.0019, 0.00045, 0.0019), 0.00006, "plastic_black").moved((bx - 0.0008, top + 0.000225, board_z0 + 0.0015)))
        meshes.append(box((0.00025, 0.00003, 0.00025), 0.0, "label").moved((bx - 0.0015, top + 0.00046, board_z0 + 0.0022)))  # pin 1 dot
        for dz in (0.0008, 0.0021):
            meshes.append(box((0.0006, 0.00035, 0.0009), 0.00005, "brass").moved((bx + 0.0014, top + 0.000175, board_z0 + dz)))
    return {spine.group: _grounded(meshes)}
