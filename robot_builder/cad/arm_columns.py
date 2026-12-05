"""What the pedestal column of the industrial arm looks like: ``tube``.

Two machined flanges, each with a circle of cap screws sunk in counterbores on the side of the
column, a filleted joint to the powder-coated column, a rubber cable grommet near the foot and the
family's slim orange anodised ring under the top flange. Everything is sized from the collision
shapes the kit made (``build.geoms``); both port faces stay flat where the kit puts them.
"""

from __future__ import annotations

import math

import numpy as np

from robot_builder.cad import model
from robot_builder.cad.arm_links import CAST, DARK, GRAPHITE, MILLED, MM, SEG, _cover, _drilled_ring, _radial, _turn
from robot_builder.cad.mesh import Mesh, lathe
from robot_builder.cad.structure import _cap_screw


def _flange(r: float, t: float, rt: float, capped: bool) -> tuple[list[Mesh], float]:
    """A bolt flange in its own frame: the mating face on z = 0 looking down, the column leaving
    along +Z. Cap screws sit in counterbores on the column's side. Returns the meshes and the
    height where the plain column begins (above the fillet)."""
    gap, c, mouth = r - rt, 0.5 * MM, 0.15 * MM
    bead, sink = min(0.14 * gap, 2.0 * MM), 0.33 * gap
    bolt = rt + bead + 0.08 * gap + sink
    count = 6 if r < 36 * MM else 8
    head = sink - 0.3 * MM
    tall = min(1.25 * head, 0.5 * t)
    depth, through = tall + 0.4 * MM, 0.55 * sink
    out = [lathe([(r - c, 0.0), (r, c), (r, t - c), (r - c, t)], SEG, MILLED)]
    top, centres = _drilled_ring(rt + bead, r - c, sink + mouth, bolt, count, t, MILLED)
    out += top
    hole = lathe([(sink + mouth, t), (sink, t - mouth), (sink, t - depth), (0.0, t - depth)], 16, MILLED)
    screw = _cap_screw(head, tall, 1.0 * head, "screw", 16)
    for x, y in centres:
        out.append(hole.moved((x, y, 0.0)))
        out += [m.moved((x, y, t - depth + 0.03 * MM)) for m in screw]
    out.append(_turn([(rt + bead - bead * math.sin(a), t + bead - bead * math.cos(a)) for a in np.linspace(0.0, math.pi / 2, 6)], CAST))
    # the mating face, drawn looking up and then turned over
    bore = rt - 3.0 * MM
    inner = bore + 2.5 * MM if capped else bore
    under, centres = _drilled_ring(inner, r - c, through + mouth, bolt, count, 0.0, MILLED)
    clearance = lathe([(through + mouth, 0.0), (through, -mouth), (through, -2.5 * MM)], 16, MILLED)
    floor = lathe([(through, -2.5 * MM), (0.0, -2.5 * MM)], 16, DARK)
    for x, y in centres:
        under += [clearance.moved((x, y, 0.0)), floor.moved((x, y, 0.0))]
    if capped:
        under += _cover(inner, r, MILLED)
    else:
        under.append(lathe([(bore + 0.4 * MM, 0.0), (bore, -0.4 * MM), (bore, -t - 4.0 * MM)], SEG, MILLED))
        under.append(lathe([(bore, -t - 4.0 * MM), (0.0, -t - 4.0 * MM)], SEG, GRAPHITE))
    out += [m.moved(euler=(180.0, 0.0, 0.0)) for m in under]
    return out, t + bead


@model("tube")
def tube(part_type: str, params: dict, build, free=()) -> dict:
    """Modelled on the pedestal column of a collaborative robot: machined bolt flanges on a
    powder-coated column, a cable grommet near the foot, an orange anodised ring under the top."""
    shaft, low = build.geoms[0], build.geoms[1]
    rt, length = float(shaft.size[0]), float(shaft.size[1])
    r, t = float(low.size[0]), float(low.size[1])
    foot, z0 = _flange(r, t, rt, "base" in free)
    head, _ = _flange(r, t, rt, "end" in free)
    meshes = foot + [m.mirrored(2).moved((0.0, 0.0, length)) for m in head]
    z1 = length - z0
    if z1 > z0:
        levels = np.linspace(z0, z1, int(np.clip(math.ceil((z1 - z0) / 0.04), 1, 10)) + 1)
        meshes.append(_turn([(rt, float(z)) for z in levels], CAST))
    # the orange ring just under the top flange
    tall = min(2.5 * MM + 0.025 * 2 * r, 0.25 * (z1 - z0))
    ring_top = z1 - 0.8 * MM
    if tall >= 1.5 * MM:
        ro, c = rt + 1.3 * MM, 0.3 * MM
        meshes.append(lathe([(rt - 0.1 * MM, ring_top - tall), (ro - c, ring_top - tall), (ro, ring_top - tall + c), (ro, ring_top - c), (ro - c, ring_top), (rt - 0.1 * MM, ring_top)], SEG, "accent_orange"))
    # the cable grommet near the foot, on the +X side
    g = float(np.clip(0.2 * rt, 3.5 * MM, 7.0 * MM))
    zg = z0 + g + 2.5 * MM
    if zg + g + 2.0 * MM < ring_top - tall:
        sag = rt - math.sqrt(rt * rt - g * g)
        boss = lathe([(g + 1.2 * MM, -sag - 1.2 * MM), (g + 1.2 * MM, 0.3 * MM), (g + 0.6 * MM, 0.9 * MM), (g, 0.9 * MM)], 32, CAST)
        grommet = lathe([(g, -sag - 0.5 * MM), (g, 1.2 * MM), (g - 0.5 * MM, 1.7 * MM), (0.62 * g, 1.7 * MM), (0.5 * g, 1.2 * MM), (0.5 * g, 0.3 * MM), (0.0, 0.3 * MM)], 32, "rubber")
        meshes += [_radial(boss, rt, zg, math.pi / 2), _radial(grommet, rt, zg, math.pi / 2)]
    return {shaft.group: [m for m in meshes if m is not None]}
