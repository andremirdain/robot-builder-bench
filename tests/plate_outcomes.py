"""Physical outcomes of pouring a plate, as hand-moved labware: one clean pour and one way to break each rule.

Each outcome is a script for ``plate_puppet.play``. ``OUTCOMES`` maps a name to the rules that
outcome must break and the changes it makes to the clean pour. Rule 8 (``no_collision``) is not
here: only a robot can break it, and no robot moves in these scenes.

Not a test file: tests/test_robot_builder_parity.py uses it.
"""

from __future__ import annotations

import math

import numpy as np

from plate_puppet import rolled, tilted

FLASK_HEIGHT_M = 0.18
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])


def flask_pouring(mouth, deg: float) -> tuple:
    """Pose of the flask tipped ``deg`` degrees towards the flame with the centre of its mouth at ``mouth``."""
    axis = np.array([-math.sin(math.radians(deg)), 0.0, math.cos(math.radians(deg))])
    return (np.asarray(mouth, dtype=float) - axis * FLASK_HEIGHT_M, tilted(deg))


def script(
    start: dict,
    pour_deg: float = 94.0,  # agar leaves the flask from about 89 degrees; 94 degrees for 0.8 s is about 22 mL
    pour_s: float = 0.8,
    mouth_dx: float = 0.01,  # the mouth, ahead of the dish centre: the stream lands near the middle
    open_extra_s: float = 0.0,
    lid_roll_deg: float = 0.0,
    lid_on_bench: bool = False,
    pour_on_closed: bool = False,  # a second, short pour after the lid is back on: it lands on the lid
    touch_dish: bool = False,
    knock: bool = False,
    lid_left_up_m: float = 0.0,
    flask_left_up_m: float = 0.0,
    dish_dx: float = 0.0,
    stand_s: float = 5.0,  # molten agar goes on spreading for a few seconds
) -> list:
    (base_pos, base_quat), (lid_pos, lid_quat), (flask_pos, flask_quat) = start["base"], start["lid"], start["flask"]
    shift = np.array([dish_dx, 0.0, 0.0])
    base_pos, lid_pos = base_pos + shift, lid_pos + shift
    mouth = np.array([base_pos[0] + mouth_dx, base_pos[1], 0.10])
    aside = (np.array([lid_pos[0], lid_pos[1] + 0.12, -0.0003]), lid_quat) if lid_on_bench else (lid_pos + [0.0, 0.11, 0.05], rolled(lid_roll_deg))
    carried = (flask_pos + [0.0, 0.0, 0.09], UPRIGHT)
    steps = [
        (0.1, {"base": (base_pos, base_quat), "lid": (lid_pos, lid_quat)}),
        (0.3, {"flask": carried}),
        (0.6, {"flask": flask_pouring(mouth, 80.0)}),
        (0.3, {"lid": aside}),
        (0.2, {"flask": flask_pouring(mouth, pour_deg)}),
        (pour_s, {}),
        (0.2, {"flask": flask_pouring(mouth, 80.0)}),
    ]
    steps += [(0.3 + open_extra_s, {})]
    steps += [(0.3, {"lid": (lid_pos + [0.0, 0.0, lid_left_up_m], lid_quat)})]
    if pour_on_closed:  # from the same place, so the flask stays where the first pour showed it is clear of everything
        steps += [(0.15, {"flask": flask_pouring(mouth, 94.0)}), (0.4, {}), (0.15, {"flask": flask_pouring(mouth, 80.0)})]
    steps += [(0.5, {"flask": carried})]
    if touch_dish:  # stood down for a moment 1.5 mm into the rim of the lid
        against = flask_pos * [0, 0, 1] + [lid_pos[0] + 0.0525 + 0.04575 - 0.0015, lid_pos[1], 0.0]
        steps += [(0.3, {"flask": (against + [0, 0, 0.09], UPRIGHT)}), (0.2, {"flask": (against, UPRIGHT)}), (0.1, {}), (0.2, {"flask": (against + [0, 0, 0.09], UPRIGHT)}), (0.3, {"flask": carried})]
    if knock:  # swung down on its side until the edge of its base is driven into the bench top, well away from the dish
        struck = flask_pouring([flask_pos[0] - 0.027, flask_pos[1], 0.07], 80.0)
        steps += [(0.3, {"flask": (struck[0] + [0.0, 0.0, 0.06], struck[1])}), (0.1, {"flask": struck}), (0.1, {}), (0.3, {"flask": (struck[0] + [0.0, 0.0, 0.06], struck[1])}), (0.3, {"flask": carried})]
    steps += [(0.3, {"flask": (flask_pos + [0.0, 0.0, flask_left_up_m], flask_quat)}), (stand_s, {})]
    return steps


def hotter(puppet) -> None:
    puppet.liquid.flask_temp[:] = 65.0  # the agar came off the heat too late to cool


OUTCOMES = {
    # name: (rules it must break, changes to the clean pour, what is done to the liquid first)
    "clean": ((), {}, None),
    "open_time": (("open_time",), {"open_extra_s": 3.2}, None),
    "dish_near_flame": (("dish_near_flame", "pour_near_flame"), {"dish_dx": 0.03}, None),  # the pour follows the dish away from the flame
    "pour_near_flame": (("pour_near_flame",), {"mouth_dx": 0.035}, None),
    "lid_never_down": (("lid_never_down",), {"lid_on_bench": True}, None),
    "lid_faces_down": (("lid_faces_down",), {"lid_roll_deg": 60.0}, None),
    "no_touch": (("no_touch",), {"touch_dish": True}, None),
    "intact": (("intact",), {"knock": True}, None),
    "fill": (("fill",), {"pour_deg": 96.0}, None),
    "coverage": (("coverage",), {"pour_deg": 93.0}, None),
    "spill": (("spill",), {"pour_on_closed": True}, None),  # agar on the lid is agar spilled
    "pour_temperature": (("pour_temperature",), {}, hotter),
    "closed": (("open_time", "closed"), {"lid_left_up_m": 0.004}, None),  # a lid left 4 mm above its seat: the dish also stays open
    "flask_returned": (("flask_returned",), {"flask_left_up_m": 0.05}, None),
}
