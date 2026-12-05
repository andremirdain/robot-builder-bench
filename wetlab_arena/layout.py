"""Where everything starts on the bench.

Positions are in the *bench frame*: origin on the bench top at the middle of the edge nearest
the robot, +X away from the robot, +Y to the robot's left, +Z up. The environment factory maps
the bench frame into the environment frame; the plain-Python tests use it directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from wetlab_arena.spec import WetlabSpec

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class BenchLayout:
    """Start positions (x, y) on the bench top, in metres. All values are [assumed] and tunable."""

    bench_size: Vec3 = (0.70, 1.40, 0.04)  # depth (x), width (y), top thickness
    plain_stack_xy: tuple[float, float] = (0.24, 0.06)
    additive_stack_xy: tuple[float, float] = (0.24, 0.22)
    flask_xy: tuple[float, float] = (0.24, -0.22)
    additive_vessel_xy: tuple[float, float] = (0.34, -0.10)
    flame_xy: tuple[float, float] = (0.46, 0.14)
    settle_clearance_m: float = 0.0001  # bodies start this far above their support and settle


@dataclass(frozen=True)
class BodyStart:
    name: str
    position: Vec3  # bench frame
    stack: int  # 0 plain stack, 1 additive stack, -1 not a dish
    level: int  # position in its stack, 0 at the bottom


def dish_names(index: int) -> tuple[str, str]:
    """Scene names of the base and lid of plate ``index``."""
    return f"dish_base_{index:02d}", f"dish_lid_{index:02d}"


def dish_starts(spec: WetlabSpec, layout: BenchLayout) -> tuple[list[BodyStart], list[BodyStart]]:
    """Start poses of all dish bases and lids: two lidded stacks, plain plates first."""
    dish, protocol = spec.dish, spec.protocol
    bases, lids = [], []
    index = 0
    for stack, (count, xy) in enumerate(
        ((protocol.num_plain_plates, layout.plain_stack_xy), (protocol.num_additive_plates, layout.additive_stack_xy))
    ):
        for level in range(count):
            base_name, lid_name = dish_names(index)
            # Each body gets a little clearance so the stack settles instead of starting in contact.
            z_base = level * (dish.stack_pitch_m + 2.0 * layout.settle_clearance_m) + layout.settle_clearance_m
            z_lid = z_base + dish.lid_seat_offset_m + layout.settle_clearance_m
            bases.append(BodyStart(base_name, (xy[0], xy[1], z_base), stack, level))
            lids.append(BodyStart(lid_name, (xy[0], xy[1], z_lid), stack, level))
            index += 1
    return bases, lids
