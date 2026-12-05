"""Compose the wet lab the benchmark runs in, as one USD stage for Isaac Sim.

The room is modelled on a photograph of a real microbiology teaching laboratory (Foothill College,
room 5105; public domain, ``render/reference/Foothill-microbiology-01.jpg``): square island benches
with black epoxy tops on light-grey pedestals and steel legs, a wall bench with open shelving and a
refrigerator along the back, a raceway of outlets on the side wall, a glossy vinyl-tile floor and a
suspended ceiling with recessed lights.

Furniture, equipment and bench-top clutter are **NVIDIA SimReady assets**, referenced in place from
Isaac Sim's own asset server (see ``lab_catalog.py``). Only what that library does not contain is
authored here: the room shell, the epoxy tops with their frames and gas turrets, the wall shelves
and the light fittings. The pose of everything is derived from the task bench, so the room follows
the bench when an embodiment needs it at another height.

    python -m wetlab_arena.assets.lab_room            # write the default room next to the labware

The task bench itself (``lab_bench.usda``) is the near half of the island at the robot; this file
adds the far half, the structure under it and everything else.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from wetlab_arena.assets.lab_catalog import CATALOG
from wetlab_arena.assets.usd_builder import MeshData, Surface, Vec3, box, camera_usd, fmt, lathe, material_usd, mesh_usd, transformed
from wetlab_arena.layout import BenchLayout

USD_DIR = Path(__file__).parent / "usd"
NVIDIA_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac"
ROOT = "wet_lab_room"
LOOKS = f"/{ROOT}/Looks"
TEXTURES = "./lab/textures"

# Physical size each tiling texture covers (see lab_textures.py).
FLOOR_TEXTURE_M, CEILING_TEXTURE_M, EPOXY_TEXTURE_M, WALL_TEXTURE_M = 4 * 0.3048, 1.2, 1.0, 1.0

ROOM_HEIGHT_M = 2.9
WALL_BENCH_TOP_M = 0.92
ISLAND_PITCH_M = (3.0, 2.7)  # centre-to-centre spacing of the island benches along x and y
TROFFER_LUMINANCE_NITS = 3500.0

SURFACES = [
    Surface("Floor", roughness=0.25, albedo_map=f"{TEXTURES}/floor_vct_albedo.png", roughness_map=f"{TEXTURES}/floor_vct_roughness.png", normal_map=f"{TEXTURES}/floor_vct_normal.png"),
    Surface("Wall", colour=(0.84, 0.84, 0.81), roughness=0.5, roughness_map=f"{TEXTURES}/wall_paint_roughness.png", normal_map=f"{TEXTURES}/wall_paint_normal.png"),
    Surface("Ceiling", roughness=0.9, albedo_map=f"{TEXTURES}/ceiling_tile_albedo.png", normal_map=f"{TEXTURES}/ceiling_tile_normal.png"),
    Surface("Epoxy", colour=(0.03, 0.03, 0.032), roughness=0.34, albedo_map=f"{TEXTURES}/epoxy_albedo.png", roughness_map=f"{TEXTURES}/epoxy_roughness.png", normal_map=f"{TEXTURES}/epoxy_normal.png"),
    Surface("Casework", colour=(0.66, 0.67, 0.66), roughness=0.42),
    Surface("CaseworkDark", colour=(0.03, 0.03, 0.03), roughness=0.6),
    Surface("Chrome", colour=(0.88, 0.89, 0.90), roughness=0.12, metallic=1.0),
    Surface("BrushedSteel", colour=(0.62, 0.63, 0.64), roughness=0.32, metallic=1.0),
    Surface("ShelfLaminate", colour=(0.82, 0.82, 0.80), roughness=0.38),
    Surface("Raceway", colour=(0.78, 0.78, 0.75), roughness=0.45),
    Surface("Rubber", colour=(0.02, 0.02, 0.02), roughness=0.75),
    Surface("WindowFrame", colour=(0.55, 0.56, 0.57), roughness=0.4, metallic=1.0),
    Surface("WindowGlass", colour=(0.96, 0.98, 0.97), roughness=0.0, opacity=0.12, ior=1.52, glass=True, thin_walled=True),
    Surface("Door", colour=(0.50, 0.40, 0.29), roughness=0.45),
    Surface("TrofferLens", colour=(0.95, 0.95, 0.95), roughness=0.5, emissive=(1.0, 0.96, 0.90), emissive_nits=TROFFER_LUMINANCE_NITS),
    Surface("TrofferFrame", colour=(0.88, 0.88, 0.87), roughness=0.4),
    Surface("Whiteboard", colour=(0.93, 0.93, 0.92), roughness=0.12),
    Surface("GasYellow", colour=(0.85, 0.62, 0.04), roughness=0.4),
]


@dataclass(frozen=True)
class Placement:
    """One referenced NVIDIA asset. ``position`` is where its base centre goes; yaw 0 faces +X."""

    name: str
    asset: str
    position: Vec3
    yaw_deg: float = 0.0
    scale: Vec3 = (1.0, 1.0, 1.0)


class Room:
    """Collects the meshes, references, lights and cameras of the room in the environment frame."""

    def __init__(self, bench_origin: Vec3, layout: BenchLayout):
        self.bench_origin, self.layout = bench_origin, layout
        self.meshes: dict[str, list[str]] = {}
        self.colliders: list[tuple[str, Vec3, Vec3]] = []
        self.placements: list[Placement] = []
        self.lights: list[dict] = []
        self.cameras: list[dict] = []
        self._names: dict[str, int] = {}
        self.random = random.Random(5105)  # the room number in the reference photograph

    # -- primitives ---------------------------------------------------------------------------

    def _unique(self, name: str) -> str:
        count = self._names.get(name, 0)
        self._names[name] = count + 1
        return name if count == 0 else f"{name}_{count:02d}"

    def mesh(self, group: str, name: str, data: MeshData, material: str) -> None:
        self.meshes.setdefault(group, []).append(mesh_usd(self._unique(name), data, f"{LOOKS}/{material}", indent=8))

    def box(self, group: str, name: str, low: Vec3, high: Vec3, material: str, chamfer: float = 0.0015, uv_scale: float = 1.0, uv_origin: Vec3 = (0, 0, 0), collide: bool = False) -> None:
        low, high = tuple(min(a, b) for a, b in zip(low, high)), tuple(max(a, b) for a, b in zip(low, high))
        self.mesh(group, name, box(low, high, chamfer, uv_scale, uv_origin), material)
        if collide:
            self.collider(name, low, high)

    def collider(self, name: str, low: Vec3, high: Vec3) -> None:
        self.colliders.append((self._unique(f"{name}_collider"), low, high))

    def turned(self, group: str, name: str, profile: list[tuple[float, float]], at: Vec3, material: str, segments: int = 24, axis: str = "Z", yaw_deg: float = 0.0) -> None:
        self.mesh(group, name, transformed(lathe(profile, segments), at, yaw_deg, axis), material)

    def place(self, name: str, asset: str, position: Vec3, yaw_deg: float = 0.0, scale: float | Vec3 = 1.0) -> Placement:
        scale = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
        placement = Placement(self._unique(name), asset, tuple(position), yaw_deg, scale)
        self.placements.append(placement)
        return placement

    def footprint_collider(self, placement: Placement) -> None:
        """A box collider around a placed asset (yaw in quarter turns), for furniture a robot could hit."""
        low, high = CATALOG[placement.asset]["low"], CATALOG[placement.asset]["high"]
        corners = [(x * placement.scale[0], y * placement.scale[1]) for x in (low[0], high[0]) for y in (low[1], high[1])]
        cos_y, sin_y = math.cos(math.radians(placement.yaw_deg)), math.sin(math.radians(placement.yaw_deg))
        turned_xy = [(x * cos_y - y * sin_y, x * sin_y + y * cos_y) for x, y in corners]
        px, py, pz = placement.position
        self.collider(
            placement.name,
            (px + min(c[0] for c in turned_xy), py + min(c[1] for c in turned_xy), pz + low[2] * placement.scale[2]),
            (px + max(c[0] for c in turned_xy), py + max(c[1] for c in turned_xy), pz + high[2] * placement.scale[2]),
        )

    def on(self, surface_z: float, items: list[tuple], prefix: str, jitter_deg: float = 0.0) -> None:
        """Stand props on a surface: ``(asset, x, y)`` with optional yaw and scale."""
        for asset, x, y, *rest in items:
            yaw = (rest[0] if rest else 0.0) + self.random.uniform(-jitter_deg, jitter_deg)
            scale = rest[1] if len(rest) > 1 else 1.0
            lift = -CATALOG[asset]["low"][2] * (scale if isinstance(scale, (int, float)) else scale[2])
            self.place(f"{prefix}_{asset}", asset, (x, y, surface_z + lift + 0.0005), yaw, scale)

    # -- the shell ----------------------------------------------------------------------------

    def build(self) -> "Room":
        (bx, by, bz), (depth, width, _) = self.bench_origin, self.layout.bench_size
        self.x0, self.x1 = bx - 2.8, bx + 2 * depth + ISLAND_PITCH_M[0] + 1.55
        self.y0, self.y1 = by - 4.5, by + 4.5
        self.shell()
        self.ceiling_lights()
        centres = [(bx + depth + i * ISLAND_PITCH_M[0], by + j * ISLAND_PITCH_M[1]) for i in (0, 1) for j in (0, -1, 1)]
        for number, (cx, cy) in enumerate(centres):
            self.island(number, cx, cy, task=number == 0)
        self.wall_bench()
        self.walls_furniture()
        self.define_cameras()
        return self

    def shell(self) -> None:
        x0, x1, y0, y1, height = self.x0, self.x1, self.y0, self.y1, ROOM_HEIGHT_M
        (bx, by, _), thick = self.bench_origin, 0.12
        self.box("Structure", "floor", (x0 - thick, y0 - thick, -0.02), (x1 + thick, y1 + thick, 0.0), "Floor", 0.0, FLOOR_TEXTURE_M)
        self.collider("floor", (x0 - thick, y0 - thick, -0.2), (x1 + thick, y1 + thick, 0.0))
        self.box("Structure", "ceiling", (x0, y0, height), (x1, y1, height + 0.02), "Ceiling", 0.0, CEILING_TEXTURE_M, (bx + 0.1, by, 0.0))

        def wall(name: str, low: Vec3, high: Vec3) -> None:
            self.box("Structure", name, low, high, "Wall", 0.0, WALL_TEXTURE_M)

        # Back wall (+X) and left wall (+Y) are plain.
        wall("wall_back", (x1, y0 - thick, 0), (x1 + thick, y1 + thick, height))
        wall("wall_left", (x0 - thick, y1, 0), (x1, y1 + thick, height))
        self.collider("wall_back", (x1, y0 - thick, 0), (x1 + thick, y1 + thick, height))
        self.collider("wall_left", (x0 - thick, y1, 0), (x1, y1 + thick, height))
        self.collider("wall_right", (x0 - thick, y0 - thick, 0), (x1, y0, height))
        self.collider("wall_front", (x0 - thick, y0, 0), (x0, y1, height))

        # Right wall (-Y) carries three windows; the daylight comes from here.
        sill, head, half = 1.05, 2.45, 0.85
        self.window_centres = [bx - 1.2, bx + 1.5, bx + 4.1]
        wall("wall_right_low", (x0 - thick, y0 - thick, 0), (x1, y0, sill))
        wall("wall_right_high", (x0 - thick, y0 - thick, head), (x1, y0, height))
        edges = [x0 - thick] + [e for c in self.window_centres for e in (c - half, c + half)] + [x1]
        for k in range(0, len(edges), 2):
            wall("wall_right_pier", (edges[k], y0 - thick, sill), (edges[k + 1], y0, head))
        for c in self.window_centres:
            self.window(c, sill, head, half, thick)

        # Front wall (-X) has the door.
        self.door_y = by + 3.3
        door_half, door_top = 0.475, 2.1
        wall("wall_front_a", (x0 - thick, y0, 0), (x0, self.door_y - door_half, height))
        wall("wall_front_b", (x0 - thick, self.door_y + door_half, 0), (x0, y1, height))
        wall("wall_front_head", (x0 - thick, self.door_y - door_half, door_top), (x0, self.door_y + door_half, height))
        self.door(self.door_y, door_half, door_top, thick)

        # Black rubber cove base, as in the photograph.
        base, t = 0.10, 0.006
        self.box("Structure", "cove_back", (x1 - t, y0, 0), (x1, y1, base), "Rubber")
        self.box("Structure", "cove_left", (x0, y1 - t, 0), (x1, y1, base), "Rubber")
        self.box("Structure", "cove_right", (x0, y0, 0), (x1, y0 + t, base), "Rubber")
        self.box("Structure", "cove_front_a", (x0, y0, 0), (x0 + t, self.door_y - door_half - 0.05, base), "Rubber")
        self.box("Structure", "cove_front_b", (x0, self.door_y + door_half + 0.05, 0), (x0 + t, y1, base), "Rubber")

        # A whiteboard on the front wall and the floor drain every such room has.
        wb_y, wb_z = by - 0.6, 0.95
        self.box("Structure", "whiteboard", (x0, wb_y - 1.2, wb_z), (x0 + 0.012, wb_y + 1.2, wb_z + 1.2), "Whiteboard", 0.001)
        self.box("Structure", "whiteboard_rail", (x0, wb_y - 1.22, wb_z - 0.02), (x0 + 0.018, wb_y + 1.22, wb_z), "WindowFrame", 0.002)
        self.box("Structure", "whiteboard_rail", (x0, wb_y - 1.22, wb_z + 1.2), (x0 + 0.018, wb_y + 1.22, wb_z + 1.22), "WindowFrame", 0.002)
        self.box("Structure", "whiteboard_rail", (x0, wb_y - 1.22, wb_z), (x0 + 0.018, wb_y - 1.2, wb_z + 1.2), "WindowFrame", 0.002)
        self.box("Structure", "whiteboard_rail", (x0, wb_y + 1.2, wb_z), (x0 + 0.018, wb_y + 1.22, wb_z + 1.2), "WindowFrame", 0.002)
        self.box("Structure", "whiteboard_tray", (x0, wb_y - 0.9, wb_z - 0.03), (x0 + 0.07, wb_y + 0.9, wb_z - 0.018), "WindowFrame", 0.002)
        self.turned("Structure", "floor_drain", [(0, 0), (0.075, 0), (0.075, 0.002), (0.068, 0.0035), (0, 0.0035)], (bx + 2.2, by - 1.35, 0.0), "BrushedSteel", 32)

    def window(self, centre: float, sill: float, head: float, half: float, thick: float) -> None:
        y0, frame, depth = self.y0, 0.045, 0.07
        outer, inner = y0 - 0.02 - depth, y0 - 0.02
        low, high = centre - half, centre + half
        for name, a, b in (
            ("jamb", (low, outer, sill), (low + frame, inner, head)),
            ("jamb", (high - frame, outer, sill), (high, inner, head)),
            ("sill_frame", (low, outer, sill), (high, inner, sill + frame)),
            ("head_frame", (low, outer, head - frame), (high, inner, head)),
            ("mullion", (centre - frame / 2, outer, sill), (centre + frame / 2, inner, head)),
            ("transom", (low, outer, 2.02), (high, inner, 2.02 + frame)),
        ):
            self.box("Structure", f"window_{name}", a, b, "WindowFrame", 0.002)
        self.box("Structure", "window_glass", (low + 0.01, outer + 0.03, sill + 0.01), (high - 0.01, outer + 0.036, head - 0.01), "WindowGlass", 0.0)
        self.box("Structure", "window_board", (low - 0.03, y0 - 0.02, sill - 0.025), (high + 0.03, y0 + 0.035, sill), "ShelfLaminate", 0.003)
        # Reveal: the cut faces of the wall around the opening.
        self.box("Structure", "window_reveal", (low - 0.001, y0 - thick, sill - 0.001), (low, y0, head + 0.001), "Wall", 0.0)
        self.box("Structure", "window_reveal", (high, y0 - thick, sill - 0.001), (high + 0.001, y0, head + 0.001), "Wall", 0.0)

    def door(self, centre: float, half: float, top: float, thick: float) -> None:
        x0, frame = self.x0, 0.05
        self.box("Structure", "door_leaf", (x0 - 0.06, centre - half + 0.004, 0.008), (x0 - 0.015, centre + half - 0.004, top - 0.004), "Door", 0.002)
        self.box("Structure", "door_kickplate", (x0 - 0.016, centre - half + 0.02, 0.02), (x0 - 0.0135, centre + half - 0.02, 0.27), "BrushedSteel", 0.0005)
        self.box("Structure", "door_vision", (x0 - 0.0165, centre + 0.12, 1.25), (x0 - 0.0135, centre + 0.30, 1.85), "WindowGlass", 0.0)
        for a, b in (
            ((x0 - thick, centre - half - frame, 0), (x0 + 0.012, centre - half, top + frame)),
            ((x0 - thick, centre + half, 0), (x0 + 0.012, centre + half + frame, top + frame)),
            ((x0 - thick, centre - half, top), (x0 + 0.012, centre + half, top + frame)),
        ):
            self.box("Structure", "door_frame", a, b, "WindowFrame", 0.003)
        self.turned("Structure", "door_rose", [(0, 0), (0.026, 0), (0.026, 0.006), (0.01, 0.009), (0.01, 0.05), (0, 0.05)], (x0 - 0.0135, centre - half + 0.075, 1.02), "Chrome", 24, "X")
        self.box("Structure", "door_lever", (x0 + 0.028, centre - half + 0.07, 1.012), (x0 + 0.04, centre - half + 0.19, 1.028), "Chrome", 0.004)

    def ceiling_lights(self) -> None:
        (bx, by, _), height, depth = self.bench_origin, ROOM_HEIGHT_M, self.layout.bench_size[0]
        for i, xc in enumerate(bx + depth + 0.6 * k for k in (-4, -1, 2, 5, 8)):
            for j, yc in enumerate(by + 0.3 + 0.6 * k for k in (-6, -2, 1, 5)):
                hx, hy = 0.6, 0.3
                self.box("Lighting", "troffer_lens", (xc - hx + 0.03, yc - hy + 0.03, height - 0.007), (xc + hx - 0.03, yc + hy - 0.03, height - 0.003), "TrofferLens", 0.0)
                for a, b in (
                    ((xc - hx, yc - hy, height - 0.011), (xc + hx, yc - hy + 0.03, height)),
                    ((xc - hx, yc + hy - 0.03, height - 0.011), (xc + hx, yc + hy, height)),
                    ((xc - hx, yc - hy + 0.03, height - 0.011), (xc - hx + 0.03, yc + hy - 0.03, height)),
                    ((xc + hx - 0.03, yc - hy + 0.03, height - 0.011), (xc + hx, yc + hy - 0.03, height)),
                ):
                    self.box("Lighting", "troffer_frame", a, b, "TrofferFrame", 0.002)
                self.lights.append({"name": f"troffer_{i}{j}", "kind": "rect", "position": (xc, yc, height - 0.02), "size": (1.1, 0.5)})

    # -- island benches -----------------------------------------------------------------------

    def island(self, number: int, cx: float, cy: float, task: bool) -> None:
        (_, _, bz), (depth, width, thickness) = self.bench_origin, self.layout.bench_size
        group, half_w, under = f"Island_{number}", width / 2, bz - thickness
        halves = [("far", cx + 0.001, cx + depth)] + ([] if task else [("near", cx - depth, cx - 0.001)])
        for name, xa, xb in halves:
            self.box(group, f"top_{name}", (xa, cy - half_w, under), (xb, cy + half_w, bz), "Epoxy", 0.003, EPOXY_TEXTURE_M, collide=True)
        # Painted steel frame: an apron under the top and a leg at each corner on a black foot.
        inset, rail, apron = 0.07, 0.03, 0.10
        xa, xb, ya, yb = cx - depth + inset, cx + depth - inset, cy - half_w + inset, cy + half_w - inset
        for a, b in (((xa, ya), (xb, ya + rail)), ((xa, yb - rail), (xb, yb)), ((xa, ya + rail), (xa + rail, yb - rail)), ((xb - rail, ya + rail), (xb, yb - rail))):
            self.box(group, "apron", (*a, under - apron), (*b, under), "Casework", 0.002)
        leg = 0.05
        for lx in (xa, xb - leg):
            for ly in (ya, yb - leg):
                self.box(group, "leg", (lx, ly, 0.035), (lx + leg, ly + leg, under - apron), "Casework", 0.003)
                self.box(group, "foot", (lx + 0.005, ly + 0.005, 0.0), (lx + leg - 0.005, ly + leg - 0.005, 0.035), "Rubber", 0.004)
        # Pedestal: two NVIDIA cabinets back to back, doors to the two seating sides.
        cabinet = CATALOG["base_cabinet"]
        cab_depth, cab_height = cabinet["high"][0] - cabinet["low"][0], cabinet["high"][2]
        stretch = (under - 0.004) / cab_height
        for side in (-1, 1):
            pedestal = self.place(f"island{number}_pedestal", "base_cabinet", (cx, cy + side * cab_depth / 2, 0.0), 90.0 * side, (1.0, 1.0, stretch))
            self.footprint_collider(pedestal)
        # Gas turrets on the centre line, on the static far half.
        for side in (-1, 1):
            self.turret(group, (cx + 0.05, cy + side * 0.44, bz))
        self.island_props(number, cx, cy, task)

    def turret(self, group: str, at: Vec3) -> None:
        x, y, z = at
        self.turned(group, "turret", [(0, 0), (0.024, 0), (0.024, 0.004), (0.016, 0.008), (0.011, 0.010), (0.011, 0.082), (0.015, 0.086), (0.015, 0.098), (0.010, 0.104), (0, 0.104)], at, "Chrome")
        nozzle = [(0, 0.008), (0.008, 0.008), (0.008, 0.034), (0.0105, 0.036), (0.0105, 0.046), (0.006, 0.048), (0.0045, 0.074), (0, 0.074)]
        for yaw in (0.0, 180.0):
            self.turned(group, "turret_valve", nozzle, (x, y, z + 0.092), "Chrome", 16, "X", yaw)
            sign = 1 if yaw == 0 else -1
            self.box(group, "turret_handle", (x + sign * 0.030, y - 0.004, z + 0.104), (x + sign * 0.052, y + 0.004, z + 0.128), "GasYellow", 0.002)

    def island_props(self, number: int, cx: float, cy: float, task: bool) -> None:
        bz, depth = self.bench_origin[2], self.layout.bench_size[0]
        prefix = f"island{number}"
        tray_x, tray_y = cx + 0.40, cy - 0.20 + (0.0 if task else self.random.uniform(-0.1, 0.1))
        tray_floor = bz + 0.004
        self.on(bz, [("steel_tray", tray_x, tray_y, 90.0)], prefix)
        self.on(
            tray_floor,
            [
                ("disinfectant", tray_x - 0.07, tray_y - 0.13, 200.0),
                ("vial", tray_x + 0.06, tray_y - 0.14),
                ("vial", tray_x + 0.07, tray_y - 0.09),
                ("spray_small", tray_x - 0.08, tray_y - 0.02),
                ("mason_jar", tray_x + 0.04, tray_y + 0.05),
                ("glass_bottle", tray_x - 0.06, tray_y + 0.12),
            ],
            prefix,
            jitter_deg=40.0,
        )
        self.on(
            bz,
            [
                ("gloves", cx + 0.45, cy + 0.42, 20.0),
                ("marker", cx + 0.22, cy + 0.28, 65.0),
                ("timer", cx + 0.58, cy + 0.14, 190.0),
                ("paper_towel", cx + 0.58, cy - 0.56),
                ("spray_bottle", cx + 0.24, cy - 0.55, 150.0),
                ("safety_glasses", cx + 0.30, cy + 0.56, 200.0),
            ],
            prefix,
            jitter_deg=12.0,
        )
        if task:
            self.on(bz, [("thermometer", cx + 0.16, cy + 0.08, 170.0), ("notebook", cx + 0.52, cy + 0.02 + 0.17, 185.0)], prefix, jitter_deg=6.0)
        else:
            self.on(
                bz,
                [
                    ("beaker", cx - 0.30, cy + 0.30, 0.0, 0.62),
                    ("beaker", cx - 0.42, cy + 0.18, 70.0, 0.45),
                    ("notebook", cx - 0.35, cy - 0.30, 100.0),
                    ("marker", cx - 0.20, cy - 0.12, 30.0),
                    ("wipes", cx - 0.52, cy - 0.50, 10.0),
                ],
                prefix,
                jitter_deg=25.0,
            )
        # Stools: beside the island, never where the robot stands.
        half_w = self.layout.bench_size[1] / 2
        spots = [(cx + 0.30, cy + half_w + 0.34), (cx + 0.22, cy - half_w - 0.36)]
        if not task:
            spots += [(cx - 0.34, cy + half_w + 0.30), (cx - depth - 0.36, cy - 0.25)]
        for sx, sy in spots:
            stool = self.place(f"{prefix}_stool", "stool", (sx + self.random.uniform(-0.05, 0.05), sy + self.random.uniform(-0.05, 0.05), 0.0), self.random.uniform(0, 360))
            self.footprint_collider(stool)

    # -- the back wall ------------------------------------------------------------------------

    def wall_bench(self) -> None:
        x1, y0, top, slab, depth = self.x1, self.y0, WALL_BENCH_TOP_M, 0.04, 0.68
        unit = CATALOG["base_cabinet"]["high"][1] - CATALOG["base_cabinet"]["low"][1] + 0.004
        run_end = y0 + 0.02 + 7 * unit + 0.02
        front = x1 - depth
        self.box("WallBench", "counter", (front, y0, top - slab), (x1, run_end, top), "Epoxy", 0.003, EPOXY_TEXTURE_M, collide=True)
        self.box("WallBench", "backsplash", (x1 - 0.02, y0, top), (x1, run_end, top + 0.10), "Epoxy", 0.002, EPOXY_TEXTURE_M)
        self.box("WallBench", "end_panel", (front + 0.04, run_end - 0.02, 0.0), (x1, run_end, top - slab), "Casework", 0.002)
        self.box("WallBench", "toe_kick", (front + 0.10, y0, 0.0), (front + 0.11, run_end - 0.02, 0.10), "CaseworkDark", 0.0)
        cab_x = front + 0.04 + (CATALOG["base_cabinet"]["high"][0] - CATALOG["base_cabinet"]["low"][0]) / 2
        units = ["base_cabinet", "base_drawers", "base_cabinet", None, "base_drawers", "base_cabinet", "base_cabinet"]
        for k, asset in enumerate(units):
            y = y0 + 0.02 + unit * (k + 0.5)
            if asset is None:
                self.knee_y = y
                continue
            self.place("wallbench_unit", asset, (cab_x, y, 0.0), 180.0)
        self.collider("wallbench_base", (front + 0.04, y0, 0.0), (x1, run_end, top - slab))

        # Open shelving above the bench on wall standards, as in the photograph.
        for level, z in enumerate((1.45, 1.80)):
            self.box("WallBench", "shelf", (x1 - 0.30, y0 + 0.12, z - 0.025), (x1, run_end - 0.12, z), "ShelfLaminate", 0.002)
        y = y0 + 0.30
        while y < run_end - 0.2:
            self.box("WallBench", "shelf_standard", (x1 - 0.012, y - 0.012, 1.15), (x1, y + 0.012, 1.86), "BrushedSteel", 0.001)
            for z in (1.45, 1.80):
                self.box("WallBench", "shelf_bracket", (x1 - 0.27, y - 0.008, z - 0.055), (x1 - 0.012, y + 0.008, z - 0.025), "BrushedSteel", 0.001)
            y += 0.92
        self.wall_bench_props(front, run_end)

        # Refrigerator and a storage cabinet complete the wall.
        fridge = self.place("fridge", "fridge", (x1 - 0.05 - CATALOG["fridge"]["high"][0], run_end + 0.10 + 0.457, 0.0), 180.0)
        self.footprint_collider(fridge)
        tall = self.place("storage_cabinet", "tall_cabinet", (x1 - 0.02 - 0.19, run_end + 0.10 + 0.92 + 0.08 + 0.413, 0.0), 180.0)
        self.footprint_collider(tall)

    def wall_bench_props(self, front: float, run_end: float) -> None:
        x1, y0, top = self.x1, self.y0, WALL_BENCH_TOP_M
        mid = front + 0.36
        self.on(
            top,
            [
                # Media preparation: the microwave the protocol sterilises in, the balance, weighing kit.
                ("microwave", x1 - 0.30, y0 + 0.55, 180.0),
                ("balance", mid - 0.05, y0 + 1.25, 180.0),
                ("scoop", mid - 0.16, y0 + 1.50, 240.0),
                ("amber_jar", x1 - 0.16, y0 + 1.10),
                ("amber_jar", x1 - 0.15, y0 + 1.27),
                ("bottle_white", x1 - 0.17, y0 + 1.48),
                ("measuring_cup", mid + 0.02, y0 + 1.68, 215.0),
                ("beaker", mid + 0.10, y0 + 1.95, 30.0, 0.75),
                ("beaker", mid - 0.08, y0 + 2.13, 110.0, 0.55),
                ("funnel", x1 - 0.18, y0 + 2.02),
                ("scale_white", mid - 0.02, y0 + 2.48, 180.0),
                ("timer", mid - 0.18, y0 + 2.70, 160.0),
                # Writing-up place at the knee space.
                ("laptop", mid + 0.02, self.knee_y, 180.0),
                ("notebook", mid - 0.10, self.knee_y + 0.34, 172.0),
                ("marker", mid - 0.20, self.knee_y - 0.27, 100.0),
                # Wash-up and consumables.
                ("paper_towel", x1 - 0.16, y0 + 3.75),
                ("spray_bottle", x1 - 0.20, y0 + 3.95, 200.0),
                ("disinfectant", x1 - 0.18, y0 + 4.10, 180.0),
                ("wipes", mid, y0 + 4.35, 95.0),
                ("gloves", mid - 0.08, y0 + 4.72, 140.0),
                ("steel_tray", mid, y0 + 5.20, 90.0),
                ("steel_bowl", x1 - 0.20, y0 + 5.52),
                ("glass_jar", x1 - 0.17, y0 + 4.95),
                ("thermometer", mid - 0.15, y0 + 5.55, 200.0),
            ],
            "wallbench",
            jitter_deg=7.0,
        )
        # Reagents and glassware on the shelves.
        lower = ["amber_jar", "amber_jar", "bottle_white", "glass_bottle", "glass_bottle", "mason_jar", "glass_jar", "amber_jar", "bottle_white", "mason_jar", "glass_bottle", "amber_jar"]
        upper = ["bottle_white", "glass_jar", "mason_jar", "amber_jar", "glass_bottle", "bottle_white", "amber_jar", "glass_jar"]
        for z, row, pitch, start in ((1.45, lower * 3, 0.165, 0.30), (1.80, upper * 3, 0.24, 0.42)):
            y, k = y0 + start, 0
            while y < run_end - 0.3 and k < len(row):
                if self.random.random() > 0.12:  # the odd gap
                    self.on(z, [(row[k], x1 - 0.15 + self.random.uniform(-0.04, 0.04), y)], "shelf", jitter_deg=180.0)
                y += pitch + self.random.uniform(-0.02, 0.05)
                k += 1

    # -- side walls ---------------------------------------------------------------------------

    def walls_furniture(self) -> None:
        (bx, by, _), x0, x1, y0, y1 = self.bench_origin, self.x0, self.x1, self.y0, self.y1
        # Left wall: the raceway of outlets from the photograph, then the hand-wash sink.
        ra, rb, rz = x0 + 0.5, x1 - 2.6, 1.10
        self.box("Fixtures", "raceway", (ra, y1 - 0.045, rz), (rb, y1, rz + 0.10), "Raceway", 0.003)
        x = ra + 0.35
        while x < rb - 0.2:
            for dx in (0.0, 0.085):
                self.place("outlet", "outlet", (x + dx, y1 - 0.045 - 0.02, rz + 0.02), -90.0)
            x += 1.2
        sink = self.place("sink", "sink", (x1 - 1.55, y1, 0.0), -90.0)
        self.footprint_collider(sink)
        self.on(1.02, [("hand_soap", x1 - 2.25, y1 - 0.08, -90.0)], "sink")  # on a small ledge by the sink
        self.box("Fixtures", "soap_ledge", (x1 - 2.42, y1 - 0.14, 1.0), (x1 - 2.42 + 0.30, y1, 1.02), "ShelfLaminate", 0.002)
        self.place("first_aid", "first_aid", (bx + 2.45, y1, 1.35), -90.0)
        self.place("sds_binder", "sds_binder", (bx + 3.15, y1 + CATALOG["sds_binder"]["low"][0], 1.32), -90.0)
        cart = self.place("cart", "cart", (bx + 1.05, y1 - 0.42, 0.0), 180.0)
        self.footprint_collider(cart)
        self.on(0.0, [("waste_bin", bx + 2.05, y1 - 0.26, -90.0, 2.3), ("waste_bin", x0 + 0.35, self.door_y - 1.25, 0.0, 2.3)], "room")
        self.place("extinguisher", "extinguisher", (x0, self.door_y - 0.80, 0.72), 0.0)
        # Back-left corner: the flammables cabinet.
        flam = CATALOG["flammables_cabinet"]
        cabinet = self.place("flammables", "flammables_cabinet", (x1 - 0.03 - flam["high"][1], y1 - 0.03 - flam["high"][0], 0.0), -90.0)
        self.footprint_collider(cabinet)
        # Right wall: emergency shower and eyewash on the pier between two windows.
        self.place("eyewash", "eyewash_shower", ((self.window_centres[1] + self.window_centres[2]) / 2, y0, 0.0), 90.0)
        # A stool at the writing-up place.
        self.place("wallbench_stool", "stool", (x1 - 0.95, self.knee_y + 0.05, 0.0), 200.0)

    # -- cameras ------------------------------------------------------------------------------

    def define_cameras(self) -> None:
        (bx, by, bz) = self.bench_origin
        self.cameras = [
            # The viewpoint of the reference photograph: high in the front-right corner, looking across the islands.
            {"name": "overview", "eye": (bx - 2.35, by - 3.75, 2.35), "target": (bx + 2.9, by + 0.9, 0.70), "focal_mm": 22.0, "f_stop": 0.0},
            {"name": "bench", "eye": (bx - 0.62, by - 0.98, bz + 0.58), "target": (bx + 0.36, by + 0.02, bz + 0.03), "focal_mm": 40.0, "f_stop": 4.0},
            {"name": "robot_view", "eye": (bx - 0.22, by + 0.0, bz + 0.66), "target": (bx + 0.42, by + 0.0, bz - 0.02), "focal_mm": 20.0, "f_stop": 0.0},
            {"name": "plates", "eye": (bx + 0.02, by + 0.62, bz + 0.22), "target": (bx + 0.26, by + 0.12, bz + 0.035), "focal_mm": 70.0, "f_stop": 2.8},
        ]


# -- writing the stage ---------------------------------------------------------------------------


def _nested_overs(entry: dict, indent: int) -> tuple[list | None, str]:
    """Overrides that turn a referenced asset into static scenery.

    SimReady props are dynamic rigid bodies with jointed doors and lids. Background furniture must
    not fall, swing or add hundreds of bodies to the solver, so the rigid-body and articulation
    schemas are removed (the colliders stay and become static) and the joints are deactivated,
    as is any physics scene an asset brings along.
    """
    tree: dict = {}

    def node(path: str) -> dict:
        current = tree
        for part in [p for p in path.split("/") if p]:
            current = current.setdefault("children", {}).setdefault(part, {})
        return current

    for path in entry["rigid_bodies"]:
        node(path).setdefault("delete", []).extend(["PhysicsRigidBodyAPI", "PhysxRigidBodyAPI"])
    for path in entry["articulations"]:
        node(path).setdefault("delete", []).extend(["PhysicsArticulationRootAPI", "PhysxArticulationAPI"])
    for path in entry["joints"] + entry["physics_scenes"]:
        node(path)["inactive"] = True

    def write(children: dict, level: int) -> str:
        pad, out = " " * level, ""
        for name, child in children.items():
            meta = []
            if child.get("inactive"):
                meta.append("active = false")
            if child.get("delete"):
                meta.append("delete apiSchemas = [" + ", ".join(f'"{a}"' for a in child["delete"]) + "]")
            header = f'{pad}over "{name}"' + (" (\n" + "".join(f"{pad}    {m}\n" for m in meta) + f"{pad})" if meta else "")
            out += f"\n{header}\n{pad}{{{write(child.get('children', {}), level + 4)}\n{pad}}}"
        return out

    root_meta = tree.get("delete")
    return root_meta, write(tree.get("children", {}), indent)


def _placement_usd(p: Placement, asset_root: str) -> str:
    entry = CATALOG[p.asset]
    root_delete, overs = _nested_overs(entry, 16)
    meta = [f"prepend references = @{asset_root}/{entry['path']}@"]
    if root_delete:
        meta.append("delete apiSchemas = [" + ", ".join(f'"{a}"' for a in root_delete) + "]")
    meta_text = "".join(f"\n                {m}" for m in meta)
    return f"""
        def Xform "{p.name}"
        {{
            double3 xformOp:translate = {fmt(p.position)}
            double xformOp:rotateZ = {p.yaw_deg:.6g}
            double3 xformOp:scale = {fmt(p.scale)}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]

            def Xform "asset" ({meta_text}
            )
            {{{overs}
            }}
        }}"""


def _collider_usd(name: str, low: Vec3, high: Vec3) -> str:
    centre = [(a + b) / 2 for a, b in zip(low, high)]
    size = [b - a for a, b in zip(low, high)]
    return f"""
        def Cube "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            double size = 1
            float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]
            double3 xformOp:translate = {fmt(centre)}
            double3 xformOp:scale = {fmt(size)}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}"""


def _lights_usd(room: Room) -> str:
    out = ""
    for light in room.lights:
        out += f"""
        def RectLight "{light['name']}" (
            prepend apiSchemas = ["ShapingAPI"]
        )
        {{
            float inputs:width = {light['size'][0]:.4g}
            float inputs:height = {light['size'][1]:.4g}
            float inputs:intensity = {TROFFER_LUMINANCE_NITS:.6g}
            float inputs:exposure = 0
            bool inputs:normalize = 0
            bool inputs:enableColorTemperature = 1
            float inputs:colorTemperature = 4000
            double3 xformOp:translate = {fmt(light['position'])}
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}"""
    # Daylight through the windows on the -Y wall: an overcast-bright sky and a low sun.
    out += """
        def DomeLight "sky"
        {
            float inputs:intensity = 900
            color3f inputs:color = (0.78, 0.86, 1.0)
            token inputs:texture:format = "latlong"
        }

        def DistantLight "sun"
        {
            float inputs:angle = 0.53
            float inputs:intensity = 2200
            bool inputs:enableColorTemperature = 1
            float inputs:colorTemperature = 5200
            float3 xformOp:rotateXYZ = (-62, 0, 28)
            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
        }"""
    return out


def room_usd(bench_origin: Vec3, layout: BenchLayout, asset_root: str = NVIDIA_ASSET_ROOT) -> tuple[str, dict]:
    """The stage as ``.usda`` text, and a description of it for tools that cannot read USD."""
    room = Room(bench_origin, layout).build()
    groups = ""
    for group, meshes in room.meshes.items():
        groups += f'\n    def Xform "{group}"\n    {{{"".join(meshes)}\n    }}\n'
    colliders = "".join(_collider_usd(*c) for c in room.colliders)
    furnishings = "".join(_placement_usd(p, asset_root) for p in room.placements)
    cameras = "".join(camera_usd(c["name"], c["eye"], c["target"], c["focal_mm"], c["f_stop"], indent=8) for c in room.cameras)
    looks = "".join(material_usd(s, LOOKS) for s in SURFACES)
    text = f"""#usda 1.0
(
    defaultPrim = "{ROOT}"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
    doc = "Wet lab modelled on a photograph of a microbiology teaching laboratory. Generated by wetlab_arena.assets.lab_room; furniture and props are NVIDIA SimReady assets referenced from Isaac Sim's asset server."
)

def Xform "{ROOT}"
{{
    def Scope "Looks"
    {{{looks}
    }}
{groups}
    def Xform "Collision"
    {{
        uniform token purpose = "guide"{colliders}
    }}

    def Xform "Furnishings"
    {{{furnishings}
    }}

    def Xform "Lights"
    {{{_lights_usd(room)}
    }}

    def Xform "Cameras"
    {{{cameras}
    }}
}}
"""
    description = {
        "bench_origin": list(bench_origin),
        "bench_size": list(layout.bench_size),
        "extent": {"x": [room.x0, room.x1], "y": [room.y0, room.y1], "height": ROOM_HEIGHT_M},
        "windows_x": room.window_centres,
        "lights": room.lights,
        "troffer_luminance_nits": TROFFER_LUMINANCE_NITS,
        "cameras": room.cameras,
        "placements": [{"name": p.name, "asset": p.asset, "position": list(p.position), "yaw_deg": p.yaw_deg, "scale": list(p.scale)} for p in room.placements],
        "assets_used": sorted({p.asset for p in room.placements}),
        "asset_root": asset_root,
    }
    return text, description


def room_filename(bench_origin: Vec3) -> str:
    x, y, z = (round(v * 1000) for v in bench_origin)
    return f"wet_lab_room_x{x:+05d}_y{y:+05d}_z{z:04d}.usda"


def room_footprint(bench_origin: Vec3, layout: BenchLayout) -> tuple[float, float]:
    """Floor size of the room. Environments must be spaced further apart than this."""
    return 2.8 + 2 * layout.bench_size[0] + ISLAND_PITCH_M[0] + 1.55 + 0.24, 9.0 + 0.24


def ensure_lab_room(bench_origin: Vec3, layout: BenchLayout | None = None, out_dir: Path = USD_DIR, asset_root: str = NVIDIA_ASSET_ROOT) -> Path:
    """Write the room for this bench placement if it is missing or out of date; return its path."""
    layout = layout or BenchLayout()
    text, description = room_usd(bench_origin, layout, asset_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / room_filename(bench_origin)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps(description, indent=1), encoding="utf-8")
    return path


if __name__ == "__main__":
    from wetlab_arena.environments.placements import PLACEMENTS

    for key, (_, bench) in PLACEMENTS.items():
        written = ensure_lab_room(bench)
        print(f"{key}: {written.name} ({written.stat().st_size / 1e6:.2f} MB)")
