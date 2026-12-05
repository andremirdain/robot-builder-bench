"""What the kit's ranging sensors look like: ``lidar`` and ``depth_camera``.

* ``lidar``: a small 360 degree scanning lidar: a two-part moulded base with rounded corners, a
  seam, vent ribs, four cover screws, two diagonal mounting ears with their screws and a four-wire
  connector with a cable stub on the -X side; on top a round turret with a smoked dark-red window
  band all the way round (the rotor with its emitter and receiver lenses shows through it) under a
  flat cap with a shallow recess. A moulded arrow on the cap points along +X, the angle zero.
* ``depth_camera``: a compact stereo depth camera: a clear anodised aluminium body with rounded
  corners in two shells, a dark glass front on its +Z face with two imagers, an infrared projector
  and a smaller colour lens in a row, a USB-C socket on one side and screws in the back; it hangs
  on two pivot screws between the arms of a black anodised tilt bracket whose foot fills the kit's
  bracket box. The body takes its place and its lean from ``build.geoms``, so it follows ``tilt``.

Everything is drawn in millimetres and scaled to metres on the way out.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad import structure as _structure  # noqa: F401 - its "extrusion_anodised" finish is the camera body's
from robot_builder.cad.mesh import MATERIALS, PBR, box, cylinder, extrude, lathe, rectangle, tube
from robot_builder.cad.vision import _cap_screw, _flat, _moved, _on_plane, _out, _plate, _slab, _smooth_cap, _text

MATERIALS.setdefault("window_ir", ((0.24, 0.015, 0.025, 0.84), 1.00, 1.00, 0.30))  # smoked dark-red infrared window
PBR.setdefault("window_ir", (0.0, 0.06))
MATERIALS.setdefault("glass_black", ((0.012, 0.013, 0.018, 1.0), 1.00, 1.00, 0.30))  # black cover glass over a sensor front
PBR.setdefault("glass_black", (0.0, 0.05))


# -- lidar -----------------------------------------------------------------------------------------


@model("lidar")
def lidar(part_type: str, params: dict, build) -> dict:
    base, head = build.geoms[0], build.geoms[1]
    sx, sy, sz = (1000.0 * v for v in base.size)
    z0 = 1000.0 * base.pos[2] - sz / 2
    r, tall = 1000.0 * head.size[0], 1000.0 * head.size[1]
    t0 = 1000.0 * head.pos[2] - tall / 2
    t1 = t0 + tall
    black = "plastic_black"
    wx, wy = sx - 2.0, sy - 2.0  # the housing; ears, ribs and the plug use the last millimetre
    deck, seam = z0 + sz - 0.6, z0 + 0.6 * sz
    parts = []

    # the base: two moulded shells with a seam between them
    parts.append(_slab(wx, wy, z0, seam - 0.3, 5.0, 0.5, black))
    parts.append(_slab(wx - 0.8, wy - 0.8, seam - 0.5, seam + 0.3, 4.6, 0.05, "rubber"))
    parts.append(_slab(wx, wy, seam + 0.1, deck, 5.0, 0.3, black, fillet=1.2))
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            parts += _moved(_cap_screw(1.45, 0.9, 0.75, "screw", n=12), (x * (wx / 2 - 3.5), y * (wy / 2 - 3.5), deck))
    # vent ribs on both flanks of the upper shell
    for side in (-1.0, 1.0):
        for k in range(-3, 4):
            parts.append(box((1.0, 0.7, deck - seam - 3.2), 0.2, black).moved((2.2 * k, side * wy / 2, (seam + deck) / 2 - 0.4)))
    # two mounting ears on opposite corners, each with its screw
    for x, side in ((9.0, -1.0), (-9.0, 1.0)):
        ear = extrude(rectangle(8.0, 7.0, 1.8, 4), 2.6, black, chamfer=0.3)
        parts.append(ear.moved((x, side * (sy / 2 + 1.9 - 3.5), z0)))
        parts += _moved(_cap_screw(1.2, 0.9, 0.62, "steel_dark", n=12), (x, side * (wy / 2 + 1.5), z0 + 2.6))
    # the connector on the -X side: socket, plug and four wire stubs
    cz = z0 + 5.2
    parts.append(box((1.6, 8.6, 4.8), 0.2, "plastic_white").moved((-wx / 2 - 0.1, 0.0, cz)))
    parts.append(box((1.5, 7.0, 3.2), 0.15, "label").moved((-wx / 2 - 1.5, 0.0, cz)))
    for k, colour in enumerate(("plastic_red", "rubber", "plastic_blue", "plastic_white")):
        parts.append(cylinder(0.5, 1.0, segments=12, material=colour).moved((-wx / 2 - 2.5, 1.6 * (k - 1.5), cz), (0, 90, 0)))
    # the rating label on the +X side
    parts.append(box((0.1, 12.0, 5.0), material="label").moved((wx / 2, 0.0, z0 + 6.0)))
    parts.append(_text("CLASS 1", 1.5, _on_plane((wx / 2 + 0.05, 0.0, z0 + 6.9), (0, 1, 0), (0, 0, 1)), material="screw", lift=0.03))
    parts.append(_text("5V 180MA", 1.1, _on_plane((wx / 2 + 0.05, 0.0, z0 + 4.8), (0, 1, 0), (0, 0, 1)), material="screw", lift=0.03))

    # the turret: skirt, window band, the rotor behind it, cap
    lip, cap0, rw = t0 + 2.4, t1 - 3.4, r - 0.5
    parts.append(lathe([(0, deck - 0.1), (r, deck - 0.1), (r, lip - 0.4), (rw, lip), (0, lip)], 64, black))
    parts.append(tube(rw, rw - 0.9, cap0 - lip, segments=64, material="window_ir").moved((0, 0, (lip + cap0) / 2)))
    mid = (lip + cap0) / 2
    parts.append(cylinder(rw - 3.8, cap0 - lip, chamfer=0.4, segments=48, material="lens_black").moved((0, 0, mid)))
    parts.append(box((2.4, 15.0, cap0 - lip - 1.2), 0.3, "chip_black").moved((rw - 4.4, 0.0, mid)))
    for y, lens in ((-3.4, 2.9), (3.9, 1.9)):  # receiver and emitter, looking along +X
        parts.append(tube(lens, lens - 0.6, 0.8, segments=24, material="steel_dark").moved((rw - 2.9, y, mid), (0, 90, 0)))
        parts.append(cylinder(lens - 0.6, 0.5, segments=24, material="glass").moved((rw - 3.0, y, mid), (0, 90, 0)))
    parts.append(lathe([(0, cap0), (r, cap0), (r, t1 - 0.8), (r - 0.8, t1), (r - 5.2, t1), (r - 5.6, t1 - 0.4), (0, t1 - 0.4)], 64, black))
    # angle zero: an arrow on the cap and an index line on its edge, towards +X
    parts.append(extrude([(r - 4.6, -1.2), (r - 1.6, 0.0), (r - 4.6, 1.2)], 0.25, "label").moved((0, 0, t1 - 0.05)))
    parts.append(box((0.2, 0.8, 1.8), material="label").moved((r, 0.0, t1 - 2.0)))
    return _out({"body": _flat(parts)})


# -- depth camera ----------------------------------------------------------------------------------


def _optic(x: float, zg: float, ring: float, lens: float, kind: str = "lens") -> list:
    """One aperture behind the front glass at (x, 0), looking along +Z: a retaining ring about a
    coated lens, or (``kind`` = "projector") about the flat red window of the infrared projector."""
    out = [lathe([(lens, zg - 0.02), (ring, zg - 0.02), (ring, zg + 0.10), (ring - 0.15, zg + 0.16), (lens + 0.05, zg + 0.16), (lens, zg + 0.06), (lens, zg - 0.02)], 32, "steel_dark")]
    out.append(cylinder(lens, 0.04, segments=32, material="lens_black").moved((0, 0, zg + 0.02)))
    if kind == "projector":
        out.append(box((0.65 * lens, 0.65 * lens, 0.03), material="gold").moved((0, 0, zg + 0.055)))
        out.append(cylinder(lens, 0.07, segments=32, material="window_ir").moved((0, 0, zg + 0.105)))
    else:
        out.append(tube(0.66 * lens, 0.40 * lens, 0.03, segments=32, material="plastic_blue").moved((0, 0, zg + 0.055)))
        sag, seat = 0.24, zg + 0.04
        out.append(_smooth_cap([(lens, seat), (0.9 * lens, seat + 0.45 * sag), (0.65 * lens, seat + 0.8 * sag), (0.35 * lens, seat + 0.95 * sag)], seat + sag, 32, "glass"))
    return _moved(out, (x, 0.0, 0.0))


@model("depth_camera")
def depth_camera(part_type: str, params: dict, build) -> dict:
    foot, body = build.geoms[0], build.geoms[1]
    bx, by, bz = (1000.0 * v for v in foot.size)
    hx, hy, hz = (1000.0 * v for v in body.size)
    centre = tuple(1000.0 * v for v in body.pos)
    origin = (1000.0 * foot.pos[0], 1000.0 * foot.pos[1], 1000.0 * foot.pos[2] - bz / 2)  # middle of the mounting face
    pivot = centre[2] - origin[2]
    dark, silver = "aluminium_dark", "extrusion_anodised"
    wide = hy - 0.8  # the body across the pivot axis: it turns between the arms with a washer each side
    arm_out, arm_t = hy / 2 + 1.2, 1.3
    fixed, head = [], []

    # the tilt bracket: a foot that fills the kit's bracket box, a cross block and two arms
    fixed.append(_slab(bx, by, 0.0, 4.0, 2.5, 0.4, dark))
    fixed.append(_slab(bx - 16.0, by, 3.8, bz, 1.2, 0.5, dark))
    fixed.append(box((18.0, 2 * arm_out, 5.0), 0.4, dark).moved((0, 0, bz - 2.5)))
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            fixed += _moved(_cap_screw(1.6, 1.3, 0.8, "screw", n=12), (x * (bx / 2 - 3.4), y * (by / 2 - 3.6), 4.0))
    half, neck = 9.0, 6.0
    arc = [(neck * math.cos(a), pivot + neck * math.sin(a)) for a in np.linspace(0.0, math.pi, 17)]
    outline = [(-half, bz - 5.0), (half, bz - 5.0), (half, bz + 1.5), (neck, bz + 8.0)] + arc + [(-neck, bz + 8.0), (-half, bz + 1.5)]
    for side in (1.0, -1.0):
        fixed += _moved(_plate(outline, [], arm_t, 0.2, dark), (0, arm_out if side > 0 else -arm_out + arm_t, 0), (90, 0, 0))
        turn = (-90.0, 0, 0) if side > 0 else (90.0, 0, 0)
        for x in (-5.2, 5.2):  # the arm is screwed to the cross block
            fixed += _moved(_cap_screw(1.3, 0.6, 0.65, "screw", n=12), (x, side * arm_out, bz - 2.5), turn)
        # the pivot: a washer between body and arm, and the shoulder screw (it turns with the body)
        head.append(cylinder(3.6, 0.3, segments=32, material="steel").moved((0, side * (wide / 2 + 0.15), 0), (90, 0, 0)))
        head += _moved(_cap_screw(2.5, 0.6, 1.2, "steel_dark"), (0, side * arm_out, 0), turn)
    fixed = _moved(fixed, origin)

    # the camera body about its own centre, looking along +Z: back shell, seam, front shell, bezel, glass
    corner, seam, glass0 = 5.5, -hz / 2 + 7.4, hz / 2 - 1.2
    head.append(_slab(hx, wide, -hz / 2, seam - 0.2, corner, 0.6, silver))
    head.append(_slab(hx - 0.7, wide - 0.7, seam - 0.4, seam + 0.4, corner - 0.35, 0.05, dark))
    head.append(_slab(hx, wide, seam + 0.2, glass0, corner, 0.3, silver))
    head += _moved(_plate(rectangle(hx, wide, corner, 6), [rectangle(hx - 3.4, wide - 3.4, corner - 1.7, 6)], 1.2, 0.3, silver), (0, 0, glass0))
    zg = hz / 2 - 0.08  # the face of the glass, just under the point the kit's camera looks from
    head.append(_slab(hx - 3.3, wide - 3.3, glass0 - 0.05, zg, corner - 1.65, 0.05, "glass_black"))
    # behind the glass, in a row: imager, infrared projector, imager, colour camera
    pitch = 9.0
    head += _optic(-1.5 * pitch, zg, 3.6, 2.8)
    head += _optic(-0.5 * pitch, zg, 2.5, 2.0, "projector")
    head += _optic(0.5 * pitch, zg, 3.6, 2.8)
    head += _optic(1.5 * pitch, zg, 2.3, 1.7)
    # USB-C on the -X side of the back shell, between two small screws
    usb = _plate(rectangle(8.9, 3.2, 1.55, 6), [rectangle(8.2, 2.5, 1.2, 6)], 0.5, 0.08, "steel")
    usb.append(_slab(8.3, 2.6, 0.0, 0.1, 1.25, 0.02, "lens_black"))
    usb.append(box((6.6, 0.7, 0.3), material="steel_dark").moved((0, 0, 0.22)))
    usb_z = (-hz / 2 + seam) / 2 - 0.1
    head += _moved(usb, (-hx / 2, 0.0, usb_z), (0, -90, 90))
    for y in (-6.8, 6.8):
        head += _moved(_cap_screw(0.7, 0.3, 0.35, "screw", n=12), (-hx / 2, y, usb_z), (0, -90, 0))
    # the back: cover screws, two threaded mounting holes, markings
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            head += _moved(_cap_screw(1.0, 0.4, 0.5, "screw", n=12), (x * (hx / 2 - 4.2), y * (wide / 2 - 4.2), -hz / 2), (180, 0, 0))
        head.append(tube(1.9, 1.3, 0.08, segments=24, material="steel").moved((9.0 * x, -2.0, -hz / 2)))
        head.append(cylinder(1.3, 0.06, segments=24, material="lens_black").moved((9.0 * x, -2.0, -hz / 2)))
    head.append(_text("STEREO 3D CAMERA", 1.5, _on_plane((0.0, 7.5, -hz / 2), (-1, 0, 0), (0, 1, 0)), material="screw", lift=0.03))
    head.append(_text("5V 0.7A   IR CLASS 1", 1.0, _on_plane((0.0, -9.0, -hz / 2), (-1, 0, 0), (0, 1, 0)), material="screw", lift=0.03))

    head = _moved(head, centre, tuple(body.euler))
    return _out({"body": _flat(fixed) + head})
