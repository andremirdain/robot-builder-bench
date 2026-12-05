import math
import numpy as np

S = {}

# ---- tunables -------------------------------------------------------------
PZ = 0.18            # tool height of the pour hand while carrying / pouring
TH_STAGE = 60.0      # tilt (deg) while waiting next to the dish
TH_MAX = 126.0
XSTAGE = 0.48        # pour tool x while staged
LID_LIFT = 0.03
LID_SLIDE = 0.17
F_DES = 10.0         # wanted flow, mL/s
TARGET_ML = 22.6


def ss(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def tilt_quat(deg):
    h = -math.radians(deg) / 2.0
    return qmul(np.array([math.cos(h), 0.0, math.sin(h), 0.0]), S["pq0"])


def reset(info):
    S.clear()
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["lastt"] = None


def lip_x():
    return min(S["dish"][0] + 0.010 + S["extra"], S["flame"][0] + 0.088,
               S["dish"][0] + 0.017)


def pour_pos(theta_deg, r):
    """tool pos so that the lip sits over the dish (r=1) or staged (r=0)."""
    th = math.radians(theta_deg)
    px = lip_x() + 0.018 * math.sin(th) + 0.016 * math.cos(th)
    x = (1 - r) * XSTAGE + r * px
    return np.array([x, S["dish"][1], PZ])


def act(obs):
    t = obs["t"]
    dt = 0.02
    if "init" not in S:
        S["init"] = True
        S["lq0"] = np.array(obs["arms"]["lid"]["tool_quat"])
        S["lstart"] = np.array(obs["arms"]["lid"]["tool_pos"])
        S["pq0"] = np.array(obs["arms"]["pour"]["tool_quat"])
        S["pstart"] = np.array(obs["arms"]["pour"]["tool_pos"])
        lid = obs["objects"]["dish_lid"]["pos"]
        db = obs["objects"]["dish_base"]["pos"]
        fl = obs["objects"]["flask"]["pos"]
        S["dish"] = np.array([db[0], db[1]])
        S["flame"] = np.array(obs["objects"]["flame"])
        S["ldown"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
        S["fx"], S["fy"] = fl[0], fl[1]
        S["gz"] = fl[2] + 0.1617
        S["pgrasp"] = np.array([fl[0], fl[1], S["gz"]])
        S["flask0"] = obs["liquid"]["flask_ml"]
        S["extra"] = 0.0
        S["theta"] = 0.0
        S["spill_last"] = 0.0
        S["lstate"] = "approach"
        S["pstate"] = "approach"
        S["tcl"] = None
        S["tpc"] = None

    lid_obs = obs["arms"]["lid"]
    pour_obs = obs["arms"]["pour"]
    liq = obs["liquid"]
    seated = obs["lid_seated"]

    # ------------------------------------------------------------ pour arm
    ps = S["pstate"]
    pgrip = 0.035
    ppos = S["pgrasp"] - np.array([0, 0.1, 0]) if False else None
    theta = S["theta"]
    if ps == "approach":
        x = min(1.0, t / 1.1)
        ppos = S["pstart"] + (S["pgrasp"] - S["pstart"]) * ss(x)
        ppos[0] = S["pgrasp"][0]
        ppos[2] = S["pgrasp"][2]
        if t >= 1.2:
            S["pstate"] = "close"
            S["tpc"] = t
    if S["pstate"] == "close":
        ppos = S["pgrasp"].copy()
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tpc"]
        if (el > 0.5 and pour_obs["opening"] < S["pour_contact"] + 0.003) or el > 1.5:
            S["pstate"] = "lift"
            S["tpl"] = t
    if S["pstate"] == "lift":
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tpl"]
        a = ss(el / 1.4)
        az = ss(el / 0.6)
        theta = TH_STAGE * ss((el - 0.5) / 0.9)
        target = np.array([XSTAGE, S["dish"][1], PZ])
        ppos = S["pgrasp"] + (target - S["pgrasp"]) * a
        ppos[2] = S["pgrasp"][2] + (PZ - S["pgrasp"][2]) * az
        S["theta"] = theta
        if el > 1.6:
            S["pstate"] = "staged"
    if S["pstate"] == "staged":
        pgrip = S["pour_contact"] - 0.004
        theta = TH_STAGE
        ppos = pour_pos(theta, 0.0)
        # go when lid arm is clear
        if S["tcl"] is not None:
            ly = lid_obs["tool_pos"][1] - S["dish"][1]
            if ly > LID_SLIDE - 0.045 and t - S["tcl"] > 0.6:
                S["pstate"] = "movein"
                S["tpm"] = t
    if S["pstate"] == "movein":
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tpm"]
        theta = min(82.0, TH_STAGE + 60.0 * el)
        S["theta"] = theta
        r = ss(el / 0.5)
        ppos = pour_pos(theta, r)
        if theta >= 82.0 and el > 0.5:
            S["pstate"] = "pour"
            S["tpp"] = t
    if S["pstate"] == "pour":
        pgrip = S["pour_contact"] - 0.004
        f = liq["flow_ml_s"]
        out = S["flask0"] - liq["flask_ml"]
        good = out - liq["spilled_ml"]
        if f < 0.3:
            rate = 55.0 if theta < 80.0 else 20.0
        else:
            rate = max(-40.0, min(20.0, 4.0 * (F_DES - f)))
        if liq["spilled_ml"] > S["spill_last"] + 0.05:
            S["extra"] += 0.002
        S["spill_last"] = liq["spilled_ml"]
        theta = min(TH_MAX, max(70.0, theta + rate * dt))
        S["theta"] = theta
        ppos = pour_pos(theta, 1.0)
        if good + 0.22 * f >= TARGET_ML or (out > 40.0):
            S["pstate"] = "retreat"
            S["tpr"] = t
            S["th_r0"] = theta
            S["tr_start"] = t
            S["tcl_ret"] = t + 0.1
    if S["pstate"] == "retreat":
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tpr"]
        theta = max(TH_STAGE, S["th_r0"] - 90.0 * el)
        S["theta"] = theta
        r = 1.0 - ss((el - 0.05) / 0.45)
        ppos = pour_pos(theta, r)
        if theta <= TH_STAGE and r <= 0.0:
            S["pstate"] = "wait_lid"
    if S["pstate"] == "wait_lid":
        pgrip = S["pour_contact"] - 0.004
        theta = TH_STAGE
        ppos = pour_pos(theta, 0.0)
        if S.get("lid_gone") is not None and t > S["lid_gone"]:
            S["pstate"] = "home"
            S["tph"] = t
    if S["pstate"] == "home":
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tph"]
        a = ss(el / 1.2)
        theta = TH_STAGE * (1 - a)
        S["theta"] = theta
        ppos = np.array([XSTAGE + (S["fx"] - XSTAGE) * a,
                         S["dish"][1] + (S["fy"] - S["dish"][1]) * a, PZ])
        if el > 1.4:
            S["pstate"] = "lower"
            S["tpl2"] = t
    if S["pstate"] == "lower":
        pgrip = S["pour_contact"] - 0.004
        el = t - S["tpl2"]
        theta = 0.0
        z = PZ + (S["gz"] + 0.003 - PZ) * ss(el / 0.9)
        ppos = np.array([S["fx"], S["fy"], z])
        if el > 1.1:
            S["pstate"] = "release"
            S["tprl"] = t
    if S["pstate"] == "release":
        theta = 0.0
        el = t - S["tprl"]
        ppos = np.array([S["fx"], S["fy"], S["gz"] + 0.003])
        pgrip = 0.035
        if el > 0.7:
            S["pstate"] = "leave"
            S["tpv"] = t
    if S["pstate"] == "leave":
        theta = 0.0
        el = t - S["tpv"]
        pgrip = 0.035
        ppos = np.array([S["fx"], S["fy"] - 0.12 * ss(el / 1.0), S["gz"] + 0.003])
        if el > 1.3:
            S["pdone"] = True

    pquat = tilt_quat(theta)

    # ------------------------------------------------------------- lid arm
    ls = S["lstate"]
    lgrip = 0.04
    lpos = S["ldown"]
    if ls == "approach":
        x = min(1.0, t / 1.2)
        lpos = S["lstart"] + (S["ldown"] - S["lstart"]) * ss(x)
        if t >= 1.4:
            S["lstate"] = "grasp"
            S["tlg"] = t
    if S["lstate"] == "grasp":
        lpos = S["ldown"]
        lgrip = S["lid_contact"] - 0.004
        el = t - S["tlg"]
        if (el > 0.6 and lid_obs["opening"] < S["lid_contact"] + 0.0015) or el > 1.2:
            S["lstate"] = "ready"
    if S["lstate"] == "ready":
        lpos = S["ldown"]
        lgrip = S["lid_contact"] - 0.004
        if S["pstate"] == "staged" and t > 0.0:
            el = t - S["tpl"]
            if el > 2.0:
                S["lstate"] = "open"
                S["tcl"] = t
    if S["lstate"] == "open":
        lgrip = S["lid_contact"] - 0.004
        el = t - S["tcl"]
        y = LID_SLIDE * ss((el - 0.2) / 0.75)
        z = LID_LIFT * ss(el / 0.3)
        lpos = S["ldown"] + np.array([0.0, y, z])
        if S["pstate"] == "retreat" and t >= S["tcl_ret"]:
            S["lstate"] = "return"
            S["tlr"] = t
    if S["lstate"] == "return":
        lgrip = S["lid_contact"] - 0.004
        el = t - S["tlr"]
        y = LID_SLIDE * (1.0 - ss(el / 0.6))
        z = LID_LIFT - 0.02 * ss((el - 0.15) / 0.45) - 0.01 * ss((el - 0.75) / 0.25)
        lpos = S["ldown"] + np.array([0.0, y, z])
        if seated and el > 0.9:
            S["lstate"] = "seat_wait"
            S["tls"] = t
    if S["lstate"] == "seat_wait":
        lgrip = S["lid_contact"] - 0.004
        lpos = S["ldown"]
        if t - S["tls"] > 0.25:
            S["lstate"] = "release"
            S["tlrl"] = t
    if S["lstate"] == "release":
        lgrip = 0.04
        lpos = S["ldown"]
        if t - S["tlrl"] > 0.6:
            S["lstate"] = "leave"
            S["tlv"] = t
    if S["lstate"] == "leave":
        lgrip = 0.04
        el = t - S["tlv"]
        up = 0.10 * ss(el / 0.5)
        side = 0.30 * ss((el - 0.4) / 0.9)
        lpos = S["ldown"] + np.array([0.0, side, up + 0.04 * ss((el - 0.4) / 0.9)])
        if el > 1.5:
            S["lid_gone"] = t + 0.3
            S["lstate"] = "gone"
    if S["lstate"] == "gone":
        lgrip = 0.04
        lpos = S["ldown"] + np.array([0.0, 0.30, 0.14])

    out = {
        "pour": {"pos": [float(v) for v in ppos], "quat": [float(v) for v in pquat], "grip": float(pgrip)},
        "lid": {"pos": [float(v) for v in lpos], "quat": [float(v) for v in S["lq0"]], "grip": float(lgrip)},
    }
    if S.get("pdone") and S["lstate"] == "gone":
        return None
    return out
