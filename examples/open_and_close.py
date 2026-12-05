"""The smallest policy that does something: lift the lid 3 cm for one second and put it back.

It keeps every sterility rule and still fails, because no agar reaches the dish (rules `fill` and
`coverage`). Use it as a starting point:

    python -m wetlab_bench eval --policy examples/open_and_close.py --seed 0
"""

import numpy as np

S = {}


def reset(info):
    S.clear()
    S["contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]


def glide(start, end, t, seconds):
    """A point moving from start to end between t = 0 and t = seconds, easing in and out."""
    x = min(1.0, max(0.0, t / seconds))
    return start + (end - start) * (3 * x * x - 2 * x * x * x)


def act(obs):
    t = obs["t"]
    if "down" not in S:  # the hand starts 12 cm above the dish, pointing down: keep that orientation throughout
        S["quat"] = obs["arms"]["lid"]["tool_quat"]
        S["start"] = obs["arms"]["lid"]["tool_pos"]
        lid = obs["objects"]["dish_lid"]["pos"]
        S["down"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])  # pads around the lid's skirt
    up = S["down"] + [0.0, 0.0, 0.03]
    if t < 1.5:
        pos, grip = glide(S["start"], S["down"], t, 1.2), 0.04
    elif t < 2.1:
        pos, grip = S["down"], S["contact"] - 0.004  # close a little past contact: the fingers are force-limited
    elif t < 4.0:
        pos, grip = glide(S["down"], up, t - 2.1, 0.5), S["contact"] - 0.004
    elif t < 5.0:
        pos, grip = glide(up, S["down"], t - 4.0, 0.6), S["contact"] - 0.004
    elif t < 5.5:
        pos, grip = S["down"], 0.04
    elif t < 6.5:
        pos, grip = glide(S["down"], S["start"], t - 5.5, 0.8), 0.04
    else:
        return None
    return {"lid": {"pos": pos, "quat": S["quat"], "grip": grip}}
