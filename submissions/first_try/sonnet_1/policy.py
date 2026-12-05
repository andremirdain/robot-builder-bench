"""Two-arm agar pour.

Lid arm: grip lid, lift 1.5 cm, slide 18 cm to +Y (hand is 21 cm wide), hold; after the pour put it back and release.
Pour arm: grip flask neck, lift, carry to a staging pose beside the dish (tilted 65 deg, no flow),
then, once the lid is clear, swing in so the lip is over the dish, tilt until agar flows, regulate flow
by tilt, stop when the poured volume reaches ~22.8 mL, retreat, return the flask to its place.
"""
import math
import numpy as np

S = {}

PHI_PRE = math.radians(65.0)
PHI_MAX = math.radians(118.0)
T_LID_GRASP_DONE = 2.1
T_OPEN = 3.5            # lid starts to lift
LIFT = 0.015
SLIDE_Y = 0.18
POUR_Z = 0.15
STAGE_Z = 0.22
TARGET_ML = 22.8
FLOW_TARGET = 14.0


def mj(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x ** 3


def lerp(a, b, f):
    return a + (b - a) * f


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot2quat(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def reset(info):
    S.clear()
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["flask_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["flask_h"] = info["labware"]["flask"]["height_m"]
    S["rim_r"] = 0.016
    S["phase"] = "stage"
    S["phi"] = 0.0


# ---------------- pour arm helpers ----------------
def pour_pose(phi, alpha):
    """Tool position and quaternion for tilt phi (rad, top toward -X) blended from staging (alpha 0) to pour (1)."""
    Rf = Ry(-phi)
    wv = Rf @ S["w"]
    lip_x = S["dish"][0] + 0.012
    lip_y = S["dish"][1]
    px_pour = lip_x - wv[0]
    py = lip_y - wv[1]
    px_pre = S["dish"][0] + 0.125
    px = lerp(px_pre, px_pour, alpha)
    pz = lerp(STAGE_Z, POUR_Z, alpha)
    return np.array([px, py, pz]), rot2quat(Rf @ S["R0"])


def pour_arm(obs, t):
    arm = obs["arms"]["pour"]
    g_open = 0.035
    g_hold = max(0.002, S["flask_contact"] - 0.004)
    if "pstart" not in S:
        S["pstart"] = np.array(arm["tool_pos"], dtype=float)
        S["pquat"] = np.array(arm["tool_quat"], dtype=float)
        fp = obs["objects"]["flask"]["pos"]
        S["pgrasp"] = np.array([fp[0], fp[1], S["pstart"][2]])
    # A: approach neck along +Y
    if t < 1.1:
        pos = lerp(S["pstart"], S["pgrasp"], mj(t / 1.1))
        return pos, S["pquat"], g_open
    if t < 1.8:
        return S["pgrasp"], S["pquat"], g_hold if t > 1.2 else g_open
    # record grasp geometry
    if "w" not in S:
        fl = obs["objects"]["flask"]
        P0 = np.array(arm["tool_pos"], dtype=float)
        S["P0"] = P0
        S["R0"] = quat2rot(np.array(arm["tool_quat"], dtype=float))
        up = np.array(fl["up"], dtype=float)
        rimc = np.array(fl["pos"], dtype=float) + S["flask_h"] * up
        S["w"] = (rimc - P0) + S["rim_r"] * np.array([-1.0, 0, 0])
        S["flask0_ml"] = obs["liquid"]["flask_ml"]
        S["dish"] = np.array(obs["objects"]["dish_base"]["pos"], dtype=float)
    flow = obs["liquid"]["flow_ml_s"]
    ph = S["phase"]
    if ph == "stage":
        if t < 3.4:
            f = mj((t - 1.8) / 1.6)
            lift = mj((t - 1.8) / 0.9)
            pre, q = pour_pose(PHI_PRE * mj((t - 2.3) / 1.1), 0.0)
            # position: lift first, then travel
            tgt = pre.copy()
            pos = np.array([lerp(S["P0"][0], pre[0], f), lerp(S["P0"][1], pre[1], f),
                            lerp(S["P0"][2], STAGE_Z, lift)])
            return pos, q, g_hold
        if t < T_OPEN + 0.65:
            pos, q = pour_pose(PHI_PRE, 0.0)
            return pos, q, g_hold
        S["phase"] = ph = "pour"
        S["t_pour0"] = t
        S["phi"] = PHI_PRE
        S["last_t"] = t
    dt = 0.02
    if ph == "pour":
        tp = t - S["t_pour0"]
        phi = S["phi"]
        poured = S["flask0_ml"] - obs["liquid"]["flask_ml"]
        if poured > 0.3:
            S["flowing"] = True
        if poured + 0.15 * flow >= TARGET_ML or t > T_OPEN + 9.0:
            S["phase"] = ph = "retreat"
            S["t_tr"] = t
            S["phi_tr"] = phi
            S["P_tr"] = pour_pose(phi, min(1.0, tp / 0.7))[0]
        else:
            if phi < math.radians(88.0):
                rate = 35.0
            elif flow < 0.3 and not S.get("flowing"):
                rate = 30.0
            else:
                rate = max(-60.0, min(30.0, 2.5 * (FLOW_TARGET - flow)))
            phi = min(PHI_MAX, max(PHI_PRE, phi + math.radians(rate) * dt))
            S["phi"] = phi
            pos, q = pour_pose(phi, mj(tp / 0.7))
            return pos, q, g_hold
    if ph == "retreat":
        x = (t - S["t_tr"]) / 0.5
        if x < 1.0:
            m = mj(x)
            e = 1 - (1 - x) ** 2
            phi = S["phi_tr"] + (PHI_PRE - S["phi_tr"]) * e
            Ppre = pour_pose(PHI_PRE, 0.0)[0]
            pos = lerp(S["P_tr"], Ppre, m)
            return pos, pour_pose(phi, 0.0)[1], g_hold
        S["phase"] = ph = "return"
        S["t_ret"] = t
    if ph == "return":
        # also wait for lid to be on before nothing else needed; flask goes home independently
        x = (t - S["t_ret"]) / 1.2
        Ppre, _ = pour_pose(PHI_PRE, 0.0)
        home = S["pgrasp"] + np.array([0, 0, 0.03])
        if x < 1.0:
            m = mj(x)
            phi = PHI_PRE * (1 - m)
            pos = lerp(Ppre, home, m)
            return pos, rot2quat(Ry(-phi) @ S["R0"]), g_hold
        S["phase"] = ph = "down"
        S["t_down"] = t
    q0 = rot2quat(S["R0"])
    if ph == "down":
        x = (t - S["t_down"]) / 0.7
        home = S["pgrasp"] + np.array([0, 0, 0.03])
        if x < 1.0:
            return lerp(home, S["pgrasp"] + np.array([0, 0, 0.001]), mj(x)), q0, g_hold
        S["phase"] = ph = "release"
        S["t_rel"] = t
    if ph == "release":
        x = t - S["t_rel"]
        pos = S["pgrasp"] + np.array([0, 0, 0.001])
        if x < 0.5:
            return pos, q0, g_open
        S["phase"] = ph = "away"
        S["t_away"] = t
    if ph == "away":
        x = (t - S["t_away"]) / 0.9
        pos = lerp(S["pgrasp"] + np.array([0, 0, 0.001]), S["pstart"], mj(x))
        if x >= 1.0:
            S["pour_done"] = True
        return pos, q0, g_open
    return S["pstart"], q0, g_open


# ---------------- lid arm ----------------
def lid_arm(obs, t):
    arm = obs["arms"]["lid"]
    if "lstart" not in S:
        S["lquat"] = np.array(arm["tool_quat"], dtype=float)
        S["lstart"] = np.array(arm["tool_pos"], dtype=float)
        lid = obs["objects"]["dish_lid"]["pos"]
        S["ldown"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    g_hold = S["lid_contact"] - 0.004
    q = S["lquat"]
    down = S["ldown"]
    if t < 1.4:
        return lerp(S["lstart"], down, mj(t / 1.3)), q, 0.04
    if t < T_LID_GRASP_DONE:
        return down, q, g_hold
    ph = S.get("lphase", "hold")
    if ph == "hold":
        if t < T_OPEN:
            return down, q, g_hold
        if "ltr" not in S:
            S["lt0"] = T_OPEN
        # out
        x = t - S["lt0"]
        z = down[2] + LIFT * mj(x / 0.3)
        y = down[1] + SLIDE_Y * mj((x - 0.1) / 0.7)
        pos = np.array([down[0], y, z])
        if S.get("phase") in ("retreat", "return", "down", "release", "away"):
            S["lphase"] = "back"
            S["lt1"] = S["t_tr"] + 0.25
            return pos, q, g_hold
        return pos, q, g_hold
    if ph == "back":
        x = t - S["lt1"]
        out = np.array([down[0], down[1] + SLIDE_Y, down[2] + LIFT])
        if x < 0:
            return out, q, g_hold
        if x < 0.75:
            ax = mj(x / 0.5)
            y = lerp(out[1], down[1], ax)
            z = down[2] + LIFT * (1 - mj((x - 0.3) / 0.45))
            return np.array([down[0], y, z]), q, g_hold
        S["lphase"] = "release"
        S["lt2"] = t
        ph = "release"
    if ph == "release":
        x = t - S["lt2"]
        if x < 0.4:
            return down, q, 0.04
        S["lphase"] = "up"
        S["lt3"] = t
        ph = "up"
    if ph == "up":
        x = (t - S["lt3"]) / 0.7
        pos = lerp(down, down + np.array([0, 0, 0.12]), mj(x))
        if x >= 1.0:
            S["lid_done"] = True
        return pos, q, 0.04
    return down, q, 0.04


def act(obs):
    t = obs["t"]
    pp, pq, pg = pour_arm(obs, t)
    lp, lq, lg = lid_arm(obs, t)
    if S.get("pour_done") and S.get("lid_done"):
        return None
    return {"pour": {"pos": [float(v) for v in pp], "quat": [float(v) for v in pq], "grip": float(pg)},
            "lid": {"pos": [float(v) for v in lp], "quat": [float(v) for v in lq], "grip": float(lg)}}
