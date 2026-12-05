"""Pour one agar plate: pour arm tips the flask over the dish, lid arm lifts the lid aside for the pour."""

import math

import numpy as np

S = {}

TILT = math.radians(95.0)              # hand tilt at the pour (joint 7 has ~110 deg of travel)
LIP = np.array([-0.017, 0.0, 0.015])   # pouring lip relative to neck centre, flask upright
NECK_Z = 0.165                         # neck centre above the flask underside
TARGET_ML = 22.0                       # 20 mL covers ~96% of the floor; 22 leaves margin, stays under 25
T0 = 2.2                               # lid starts to lift and pour tilt starts
POUR_CAP = 3.0                         # pour is cut off this long after T0 at the latest
LID_SIDE = 0.14                        # lid is slid this far (+Y) out of the stream column


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a, b, s):
    return a + (b - a) * s


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qy(phi):
    return np.array([math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0])


def ry(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def reset(info):
    S.clear()
    S["c_p"] = max(0.0, info["arms"]["pour"]["grip_at_contact_m"] - 0.003)
    S["c_l"] = max(0.0, info["arms"]["lid"]["grip_at_contact_m"] - 0.004)
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["pour_end"] = None


def _init(obs):
    pa, la = obs["arms"]["pour"], obs["arms"]["lid"]
    S["P0"] = np.array(pa["tool_pos"], float)
    S["q0"] = np.array(pa["tool_quat"], float)
    S["L0"] = np.array(la["tool_pos"], float)
    S["qL"] = np.array(la["tool_quat"], float)
    f = obs["objects"]["flask"]["pos"]
    S["G"] = np.array([f[0], f[1], f[2] + NECK_Z])
    d = np.array(obs["objects"]["dish_base"]["pos"], float)
    S["dish"] = d
    lid = np.array(obs["objects"]["dish_lid"]["pos"], float)
    S["Ld"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    # neck centre must sit where the lip lands on the dish centre at the full tilt
    off = ry(-TILT) @ LIP
    S["Pf"] = np.array([d[0] - off[0], d[1] - off[1], S["G"][2]])
    S["inited"] = True


def _pour_arm(t, obs):
    G, P0, q0 = S["G"], S["P0"], S["q0"]
    pe = S["pour_end"]
    if t < 1.5:
        return P0 + (G - P0) * smooth(t / 1.5), q0, 0.035
    if t < T0:
        return G, q0, lerp(0.035, S["c_p"], min(1.0, (t - 1.5) / 0.6))
    if pe is None:
        s = smooth((t - T0) / 0.9)
        grip = S["c_p"]
    else:
        s = 1.0 - smooth((t - pe) / 1.0)
        grip = S["c_p"] if t < pe + 1.0 else lerp(S["c_p"], 0.035, min(1.0, (t - pe - 1.0) / 0.3))
        if t >= pe + 1.3:
            # flask is upright on the bench and released: clear the hand away from it
            r = smooth((t - pe - 1.3) / 0.6)
            return G + r * np.array([0.0, -0.12, 0.08]), q0, 0.035
    pos = G + s * (S["Pf"] - G)
    theta = TILT * s
    quat = qmul(qy(-theta), q0)
    return pos, quat, grip


def _lid_arm(t, obs):
    Ld, L0, qL = S["Ld"], S["L0"], S["qL"]
    pe = S["pour_end"]
    if t < 1.5:
        return L0 + (Ld - L0) * smooth(t / 1.5), qL, 0.04
    if t < T0:
        return Ld, qL, lerp(0.04, S["c_l"], min(1.0, (t - 1.5) / 0.6))
    if pe is None:
        lift = smooth((t - T0) / 0.25)
        slide = smooth((t - T0 - 0.2) / 0.35)
        return Ld + np.array([0.0, LID_SIDE * slide, 0.025 * lift]), qL, S["c_l"]
    ret = pe + 0.4
    if t < ret:
        return Ld + np.array([0.0, LID_SIDE, 0.025]), qL, S["c_l"]
    if t < ret + 0.4:
        s = smooth((t - ret) / 0.4)
        return Ld + np.array([0.0, LID_SIDE * (1.0 - s), 0.025]), qL, S["c_l"]
    if t < ret + 0.7:
        s = smooth((t - ret - 0.4) / 0.3)
        return Ld + np.array([0.0, 0.0, 0.025 * (1.0 - s)]), qL, S["c_l"]
    rel = S.get("release_t")
    if rel is None and (obs["lid_seated"] or t >= ret + 1.5):
        S["release_t"] = t
        rel = t
    if rel is None:
        return Ld, qL, S["c_l"]
    r = min(1.0, (t - rel) / 0.3)
    grip = lerp(S["c_l"], 0.04, r)
    if t >= rel + 0.4:
        return Ld + np.array([0.0, 0.0, 0.08 * smooth((t - rel - 0.4) / 0.5)]), qL, 0.04
    return Ld, qL, grip


def act(obs):
    if not S.get("inited"):
        _init(obs)
    t = obs["t"]
    if S["pour_end"] is None and t >= T0 + 0.9:
        if obs["liquid"]["dish_ml"] >= TARGET_ML or t >= T0 + POUR_CAP:
            S["pour_end"] = t
    if S["pour_end"] is not None and S.get("release_t") is not None and t >= S["release_t"] + 1.2:
        return {"done": True}
    if t > 50.0:
        return {"done": True}
    pp, pq, pg = _pour_arm(t, obs)
    lp, lq, lg = _lid_arm(t, obs)
    return {"pour": {"pos": [float(v) for v in pp], "quat": [float(v) for v in pq], "grip": float(pg)},
            "lid": {"pos": [float(v) for v in lp], "quat": [float(v) for v in lq], "grip": float(lg)}}
