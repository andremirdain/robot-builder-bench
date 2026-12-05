"""Pour one agar plate with two arms.

Pour arm: grasp the flask by its neck, lift it clear of the lid, carry it over the
dish's near-centre, then tilt about the hand's own axis (world +Y through the grip
point) so the lip tips toward -X into the dish. The pour stops on a prediction of
dish volume.

Lid arm: grasp the lid skirt, lift it 1.2 cm, slide it to +Y/+X out of the stream
column, wait for the stream to finish, slide back over the dish and seat it, then
release and step aside.

Flask then goes back upright on its original spot and is released.
"""

import math

import numpy as np

S = {}

NECK_H = 0.163          # grip height above the flask foot (mid neck)
Z_CARRY = 0.38          # grip height while carrying the flask over the bench
TARGET_ML = 22.5        # aim for 21 mL+ (coverage) and under 25 mL (fill)
SPILL_STOP_ML = 1.5     # stop pouring if this much has missed the dish
LID_RISE = 0.012        # lid tool height above its seat while off the dish
LID_DX = 0.05           # lid moves this far off the dish centre while open
LID_DY = 0.09
TILT_DEG = 85.0
TILT_EXT_DEG = 100.0    # used only if nothing has flowed by T_EXT
TILT_RATE = 1.9         # rad/s, rate limit on the commanded pour tilt
T_PICK = 2.5
T_LID = 6.0             # lid starts to come off here (open clock starts)
T_TILT0 = T_LID + 0.5
T_EXT = T_LID + 1.9
T_POUR_DEADLINE = T_LID + 2.7
G_OPEN_POUR = 0.035
G_OPEN_LID = 0.04


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _seg(a, b, t0, dur, t):
    return a + (b - a) * _smooth((t - t0) / dur)


def _ramp(a, b, t0, dur, t):
    return a + (b - a) * min(1.0, max(0.0, (t - t0) / dur))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    return [c / n for c in q]


def _tilt_quat(theta):
    # Rotation about world +Y by -theta. An upright flask axis (0,0,1) becomes
    # (-sin, 0, cos): the top tips toward -X, toward the dish and the flame side.
    return [math.cos(theta / 2.0), 0.0, -math.sin(theta / 2.0), 0.0]


def reset(info):
    S.clear()
    S["dt"] = float(info.get("control_dt_s", 0.02))
    S["skirt"] = float(info["labware"]["dish"]["lid_height_m"])
    S["g_pour"] = float(np.clip(info["arms"]["pour"]["grip_at_contact_m"] - 0.006, 0.005, 0.035))
    S["g_lid"] = float(np.clip(info["arms"]["lid"]["grip_at_contact_m"] - 0.004, 0.005, 0.04))


def _setup(obs):
    S.setdefault("dt", 0.02)
    S.setdefault("skirt", 0.0075)
    S.setdefault("g_pour", 0.012)
    S.setdefault("g_lid", 0.03)
    dish = np.array(obs["objects"]["dish_base"]["pos"], float)
    lid = np.array(obs["objects"]["dish_lid"]["pos"], float)
    flask = np.array(obs["objects"]["flask"]["pos"], float)
    lx, ly, lz = lid
    zt = lz + 0.6 * S["skirt"]          # lid grasp height, as in the example
    S["L"] = {
        "pre": np.array([lx, ly, zt + 0.06]),
        "grasp": np.array([lx, ly, zt]),
        "rise": np.array([lx, ly, zt + LID_RISE]),
        "aside": np.array([lx + LID_DX, ly + LID_DY, zt + LID_RISE]),
        "seat": np.array([lx, ly, zt - 0.002]),
        "retreat": np.array([lx, ly + 0.20, zt + LID_RISE]),
    }
    fx, fy, fz = flask
    grasp = np.array([fx, fy, fz + NECK_H])
    S["P"] = {
        "grasp": grasp,
        "hi": np.array([fx, fy, Z_CARRY]),
        "pre": np.array([dish[0] + 0.02, dish[1], Z_CARRY]),
        "retreat": np.array([fx, fy - 0.12, fz + NECK_H + 0.08]),
    }
    S["p_start"] = np.array(obs["arms"]["pour"]["tool_pos"], float)
    S["l_start"] = np.array(obs["arms"]["lid"]["tool_pos"], float)
    S["q_pour0"] = _qnorm(list(obs["arms"]["pour"]["tool_quat"]))
    S["q_lid0"] = _qnorm(list(obs["arms"]["lid"]["tool_quat"]))
    S["theta"] = 0.0


def _pour_q(theta):
    return _qnorm(_qmul(_tilt_quat(theta), S["q_pour0"]))


def act(obs):
    t = float(obs["t"])
    if "P" not in S:
        _setup(obs)
    dt = S["dt"]
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    dish_ml = float(liq["dish_ml"])
    spilled = float(liq["spilled_ml"])

    # ---- pour decision and tilt (rate limited) ----
    if flow > 0.01:
        S["last_flow_t"] = t
        S["seen_flow"] = True
    if not S.get("untilt") and t >= T_TILT0:
        if (dish_ml + 0.5 * flow >= TARGET_ML) or spilled >= SPILL_STOP_ML or t >= T_POUR_DEADLINE:
            S["untilt"] = True
            S["t_u"] = t
    if not S.get("ext") and t >= T_EXT and not S.get("seen_flow"):
        S["ext"] = True
    if S.get("untilt") or t < T_TILT0:
        target = 0.0
    else:
        target = math.radians(TILT_EXT_DEG if S.get("ext") else TILT_DEG)
    th = S["theta"]
    th += max(-TILT_RATE * dt, min(TILT_RATE * dt, target - th))
    S["theta"] = th
    # lid may return once the stream has stopped and landed
    if S.get("untilt") and "t_r" not in S:
        quiet = t - S.get("last_flow_t", -1e9)
        if (t - S["t_u"] >= 0.3 and quiet >= 0.35) or (t - S["t_u"] >= 1.0):
            S["t_r"] = t

    # ---- lid arm ----
    L = S["L"]
    gl = S["g_lid"]
    if t < 1.5:
        lp, lg = _seg(S["l_start"], L["pre"], 0.0, 1.5, t), G_OPEN_LID
    elif t < 2.5:
        lp, lg = _seg(L["pre"], L["grasp"], 1.5, 1.0, t), G_OPEN_LID
    elif t < 3.0:
        lp, lg = L["grasp"], _ramp(G_OPEN_LID, gl, 2.5, 0.5, t)
    elif t < T_LID:
        lp, lg = L["grasp"], gl
    elif t < T_LID + 0.2:
        lp, lg = _seg(L["grasp"], L["rise"], T_LID, 0.2, t), gl
    elif t < T_LID + 0.6:
        lp, lg = _seg(L["rise"], L["aside"], T_LID + 0.2, 0.4, t), gl
    elif "t_r" not in S:
        lp, lg = L["aside"], gl
    elif t < S["t_r"] + 0.4:
        lp, lg = _seg(L["aside"], L["rise"], S["t_r"], 0.4, t), gl
    elif t < S["t_r"] + 0.7:
        lp, lg = _seg(L["rise"], L["seat"], S["t_r"] + 0.4, 0.3, t), gl
    elif "t_rel" not in S:
        lp, lg = L["seat"], gl
        if obs["lid_seated"] or t >= S["t_r"] + 1.6:
            S["t_rel"] = t
            S["t_fr"] = t + 0.8
    elif t < S["t_rel"] + 0.2:
        lp, lg = L["seat"], _ramp(gl, G_OPEN_LID, S["t_rel"], 0.2, t)
    else:
        lp, lg = _seg(L["seat"], L["retreat"], S["t_rel"] + 0.2, 0.6, t), G_OPEN_LID

    # ---- pour arm ----
    P = S["P"]
    g_pour = S["g_pour"]
    if t < T_PICK:
        pp, pg = _seg(S["p_start"], P["grasp"], 0.0, T_PICK, t), G_OPEN_POUR
    elif t < T_PICK + 0.6:
        pp, pg = P["grasp"], _ramp(G_OPEN_POUR, g_pour, T_PICK, 0.6, t)
    elif t < 3.5:
        pp, pg = P["grasp"], g_pour
    elif t < 4.6:
        pp, pg = _seg(P["grasp"], P["hi"], 3.5, 1.1, t), g_pour
    elif t < 5.8:
        pp, pg = _seg(P["hi"], P["pre"], 4.6, 1.2, t), g_pour
    elif "t_fr" not in S:
        pp, pg = P["pre"], g_pour
    else:
        tf = S["t_fr"]
        if t < tf + 1.2:
            pp, pg = _seg(P["pre"], P["hi"], tf, 1.2, t), g_pour
        elif t < tf + 2.4:
            pp, pg = _seg(P["hi"], P["grasp"], tf + 1.2, 1.2, t), g_pour
        elif t < tf + 2.8:
            pp, pg = P["grasp"], _ramp(g_pour, G_OPEN_POUR, tf + 2.4, 0.4, t)
        else:
            pp, pg = _seg(P["grasp"], P["retreat"], tf + 2.8, 0.8, t), G_OPEN_POUR

    if "t_fr" in S and t >= S["t_fr"] + 3.7:
        return None

    pq = _pour_q(S["theta"]) if "P" in S else S["q_pour0"]
    return {
        "pour": {"pos": [float(v) for v in pp], "quat": [float(v) for v in pq], "grip": float(pg)},
        "lid": {"pos": [float(v) for v in lp], "quat": [float(v) for v in S["q_lid0"]], "grip": float(lg)},
    }
