"""Pour one agar plate with two arms.

Sequence (absolute simulated seconds, with event-driven pour end):
  0.0-1.2  pour hand moves onto the flask neck; lid hand moves above the dish lid
  1.2-2.2  lid hand descends onto the lid rim
  2.2-2.8  lid grip closes to 3 N-level force (grip = contact - 4 mm)
  2.8-3.4  pour grip closes on the neck (grip = contact - 2 mm)
  3.4-4.2  flask lifted to 28 cm (clears the seated lid)
  4.2-5.2  flask carried over the dish, lip 1 cm past the dish centre
  5.2-6.5  flask tilted about the neck to -80 deg while the lid comes off
           (lifted to 7 cm, slid 18 cm in +Y, clear of the flask body)
  T_e      pour ends when dish_ml + 0.8 * flow reaches 22 mL, or at 8.5 s
  T_e..    flask untilted, lid slid back and seated, lid released
  after    flask carried back to its start place, set down, released
The pour arm rolls about the world Y axis, which keeps the fingers
perpendicular to the neck axis.
"""

import math
import numpy as np

S = {}

TILT_DEG = -80.0      # negative: the top of the flask moves toward -X, the dish side
TARGET_ML = 22.0      # fill window 15-25 ml, coverage needs about 21 ml
MAX_POUR_END = 8.5    # latest end of pouring (s)


def reset(info):
    S.clear()
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def seg(t, t0, t1, a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a + (b - a) * smooth((t - t0) / (t1 - t0))


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def roll_y(phi):
    """Rotation by phi (rad) about the world Y axis, as a quaternion (w, x, y, z)."""
    return [math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0]


def init(obs):
    p = obs["arms"]["pour"]
    l = obs["arms"]["lid"]
    S["pour_start"] = np.array(p["tool_pos"], dtype=float)
    S["pour_q0"] = list(p["tool_quat"])
    S["lid_start"] = np.array(l["tool_pos"], dtype=float)
    S["lid_q0"] = list(l["tool_quat"])
    dish = obs["objects"]["dish_base"]["pos"]
    S["D"] = np.array(dish, dtype=float)
    S["lid_z"] = float(obs["objects"]["dish_lid"]["pos"][2])
    S["F"] = np.array(obs["objects"]["flask"]["pos"], dtype=float)
    S["init"] = True


def act(obs):
    t = obs["t"]
    if "init" not in S:
        init(obs)
    D = S["D"]
    F = S["F"]
    skirt_grip_lid = S["lid_contact"] - 0.004
    pour_grip_closed = S["pour_contact"] - 0.002

    # key poses
    G = np.array([F[0], F[1], 0.172])        # tool point on the neck
    Gh = np.array([F[0], F[1], 0.28])        # neck lifted
    Ov = np.array([D[0] + 0.012, D[1], 0.28])  # over the dish, high
    Ovt = np.array([D[0] + 0.012, D[1], 0.20])  # over the dish, tilted pour height
    L = np.array([D[0], D[1], S["lid_z"] + 0.6 * S["skirt"]])  # pads around the lid rim
    Lab = np.array([D[0], D[1], 0.10])
    Lup = np.array([D[0], D[1], 0.07])
    Lhov = np.array([D[0], D[1] + 0.18, 0.07])

    # pour arm roll
    if "Te" not in S and t >= 6.5:
        p = obs["liquid"]
        if p["dish_ml"] + 0.8 * p["flow_ml_s"] >= TARGET_ML or t >= MAX_POUR_END:
            S["Te"] = t
    Te = S.get("Te", 1e9)

    if Te > 1e8:
        if t < 5.2:
            phi = 0.0
        else:
            phi = math.radians(TILT_DEG) * smooth((t - 5.2) / 1.3)
    else:
        phi = math.radians(TILT_DEG) * (1.0 - smooth((t - Te) / 1.0))
    pour_q = qmul(roll_y(phi), S["pour_q0"])

    # pour arm position and grip
    if t < 1.2:
        pp = seg(t, 0.0, 1.2, S["pour_start"], G)
        pg = 0.035
    elif t < 3.4:
        pp = G
        pg = 0.035 if t < 2.8 else 0.035 + (pour_grip_closed - 0.035) * smooth((t - 2.8) / 0.6)
    elif t < 4.2:
        pp = seg(t, 3.4, 4.2, G, Gh)
        pg = pour_grip_closed
    elif t < 5.2:
        pp = seg(t, 4.2, 5.2, Gh, Ov)
        pg = pour_grip_closed
    elif Te > 1e8:
        if t < 6.5:
            pp = seg(t, 5.2, 6.5, Ov, Ovt)
        else:
            pp = Ovt
        pg = pour_grip_closed
    elif t < Te + 1.0:
        pp = seg(t, Te, Te + 1.0, Ovt, Ov)
        pg = pour_grip_closed
    elif t < Te + 2.0:
        pp = seg(t, Te + 1.0, Te + 2.0, Ov, Gh)
        pg = pour_grip_closed
    elif t < Te + 2.6:
        pp = seg(t, Te + 2.0, Te + 2.6, Gh, G)
        pg = pour_grip_closed
    elif t < Te + 3.0:
        pp = G
        pg = pour_grip_closed + (0.035 - pour_grip_closed) * smooth((t - Te - 2.6) / 0.4)
    elif t < Te + 3.6:
        pp = seg(t, Te + 3.0, Te + 3.6, G, Gh)
        pg = 0.035
    else:
        pp = Gh
        pg = 0.035
        # keep the lid's ending state; nothing else moves afterward
    pour = {"pos": [float(v) for v in pp], "quat": [float(v) for v in pour_q], "grip": float(pg)}

    # lid arm position and grip
    if t < 1.2:
        lp = seg(t, 0.0, 1.2, S["lid_start"], Lab)
        lg = 0.04
    elif t < 2.2:
        lp = seg(t, 1.2, 2.2, Lab, L)
        lg = 0.04
    elif t < 2.8:
        lp = L
        lg = 0.04 + (skirt_grip_lid - 0.04) * smooth((t - 2.2) / 0.6)
    elif Te > 1e8:
        lg = skirt_grip_lid
        if t < 5.6:
            lp = seg(t, 5.2, 5.6, L, Lup) if t >= 5.2 else L
        elif t < 6.4:
            lp = seg(t, 5.6, 6.4, Lup, Lhov)
        else:
            lp = Lhov
    elif t < Te + 1.0:
        lg = skirt_grip_lid
        lp = seg(t, Te, Te + 1.0, Lhov, Lup)
    elif t < Te + 1.5:
        lg = skirt_grip_lid
        lp = seg(t, Te + 1.0, Te + 1.5, Lup, L)
    elif t < Te + 1.9:
        lp = L
        lg = skirt_grip_lid + (0.04 - skirt_grip_lid) * smooth((t - Te - 1.5) / 0.4)
    elif t < Te + 2.5:
        lp = seg(t, Te + 1.9, Te + 2.5, L, Lab)
        lg = 0.04
    else:
        lp = Lab
        lg = 0.04
    lid = {"pos": [float(v) for v in lp], "quat": [float(v) for v in S["lid_q0"]], "grip": float(lg)}

    if Te < 1e8 and t > Te + 4.0:
        return None
    return {"pour": pour, "lid": lid}
