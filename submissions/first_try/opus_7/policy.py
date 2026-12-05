"""Pour one agar plate: lid arm lifts the lid aside, pour arm tips the flask over the dish, lid goes back.

Plan (bench frame, +X away, +Y left):
  0-6.3 s  dish closed. Lid arm grips the seated lid (hand down, fingers along Y).
           Pour arm grips the flask neck, lifts it, rolls its wrist (about +Y) so the flask
           mouth tips toward -X (the dish/flame), to a pre-tilt below the pouring angle, and parks
           it just +X of the lid hand.
  open     lid rises 18 mm, slides 15 cm to +Y; flask moves in with its lip just over the dish
           centre (well inside 10 cm of the flame); tilt is increased slowly until agar flows,
           then a flow-rate controller holds ~20 mL/s; stop (tilt back 8 deg) when the poured
           volume reaches the target; flask backs off to +X; lid returns, is aligned on the base
           from the observed lid/base poses, lowered and released.
  after    flask is rolled upright, set back on its spot and released; arms back off.
"""

import math
import numpy as np

S = {}

# capacity of the flask (mL held below its lip) versus tilt from vertical (deg),
# from the given frustum + neck geometry (inner walls)
_CAP_DEG = [80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]
_CAP_ML = [322.7, 302.8, 282.9, 263.0, 243.2, 223.5, 204.1, 184.9, 166.1, 147.6, 129.7,
           112.4, 95.7, 79.7, 64.6, 50.4, 37.4, 25.8, 15.8, 7.8]

TARGET_DISH_ML = 23.0      # in the dish (coverage needs ~>20.5, fill window 15-25)
FLOW_TARGET = 22.0         # mL/s while pouring
STOP_LEAD_S = 0.10         # flow that still comes after the stop command
OPEN_DEADLINE_S = 3.55     # stop pouring at this open time, whatever the volume
THETA_STAGE = 84.0         # pre-tilt while the dish is still closed (deg)
G_Z_POUR = 0.135           # tool (neck grip) height while pouring
G_Z_HIGH = 0.25            # tool height while tilting/untilting in the air
GRIP_H = 0.162             # grip height above the flask foot (start pose)
LIP_FWD = 0.018            # mouth beyond the grip point along the flask axis
LIP_R = 0.0152             # inner neck radius


def reset(info):
    S.clear()
    arms = info.get("arms", {})
    S["lid_contact"] = arms.get("lid", {}).get("grip_at_contact_m", 0.0338)
    S["pour_contact"] = arms.get("pour", {}).get("grip_at_contact_m", 0.0096)
    lab = info.get("labware", {})
    S["skirt"] = lab.get("dish", {}).get("lid_height_m", 0.0075)
    S["seat_dz"] = lab.get("dish", {}).get("seated_lid_underside_above_bench_m", 0.0076)
    fl = lab.get("flask", {})
    global GRIP_H, LIP_FWD, LIP_R
    S["f_h"] = fl.get("height_m", 0.18)
    LIP_R = fl.get("neck_inner_radius_m", 0.0152)
    S["dt"] = info.get("control_dt_s", 0.02)


# ---------------------------------------------------------------- helpers
def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def glide(a, b, t, T):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return a + (b - a) * smooth(t / T)


def q2R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def Ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def pour_quat(theta):
    """Tool orientation with the flask tipped theta degrees, mouth toward -X."""
    return R2q(Ry(-theta) @ S["R0p"])


def lip_offset(theta):
    """Lowest inner rim point relative to the grip point, flask tipped theta toward -X."""
    a = math.radians(theta)
    ax = np.array([-math.sin(a), 0.0, math.cos(a)])
    n = np.array([-math.cos(a), 0.0, -math.sin(a)])
    return LIP_FWD * ax + LIP_R * n


def flask_tilt(up):
    up = np.asarray(up, float)
    return math.degrees(math.atan2(math.hypot(up[0], up[1]), up[2]))


def lip_actual(obs):
    f = obs["objects"]["flask"]
    up = np.asarray(f["up"], float)
    up = up / np.linalg.norm(up)
    mouth = np.asarray(f["pos"], float) + S["f_h"] * up
    d = np.array([0.0, 0.0, -1.0]) - np.dot([0.0, 0.0, -1.0], up) * up
    nd = np.linalg.norm(d)
    if nd < 1e-6:
        return mouth
    return mouth + LIP_R * d / nd


def theta_expected(vol):
    if vol >= _CAP_ML[0]:
        return float(_CAP_DEG[0])
    for i in range(len(_CAP_ML) - 1):
        if _CAP_ML[i] >= vol >= _CAP_ML[i + 1]:
            f = (_CAP_ML[i] - vol) / (_CAP_ML[i] - _CAP_ML[i + 1])
            return _CAP_DEG[i] + f
    return float(_CAP_DEG[-1])


# ---------------------------------------------------------------- init
def init(obs):
    S["init"] = True
    if "dt" not in S:
        S["dt"] = 0.02
        S["lid_contact"] = 0.0338
        S["pour_contact"] = 0.0096
        S["skirt"] = 0.0075
        S["seat_dz"] = 0.0076
        S["f_h"] = 0.18
    ap = obs["arms"]["pour"]
    al = obs["arms"]["lid"]
    o = obs["objects"]
    S["R0p"] = q2R(ap["tool_quat"])
    S["p_start"] = np.asarray(ap["tool_pos"], float)
    S["ql"] = np.asarray(al["tool_quat"], float)
    S["l_start"] = np.asarray(al["tool_pos"], float)
    f = np.asarray(o["flask"]["pos"], float)
    S["flask0"] = f
    dish = np.asarray(o["dish_base"]["pos"], float)
    S["dish"] = dish
    lid = np.asarray(o["dish_lid"]["pos"], float)
    flame = np.asarray(o["flame"], float)
    S["flame"] = flame
    S["V0"] = float(obs["liquid"]["flask_ml"])
    S["th_exp"] = theta_expected(S["V0"])

    # pour arm key points (tool = grip point on the neck axis)
    S["G0"] = np.array([f[0], f[1], f[2] + GRIP_H])
    S["Glift"] = np.array([f[0], f[1], f[2] + G_Z_HIGH])
    S["Gstage"] = np.array([dish[0] + 0.100, dish[1], 0.150])
    S["Gplace"] = np.array([f[0], f[1], f[2] + GRIP_H + 0.0015])
    # lip target: just +X of the dish centre (stream may carry toward -X), within 8.8 cm of flame
    dy = dish[1] - flame[1]
    xmax = flame[0] + math.sqrt(max(0.088 ** 2 - dy * dy, 0.0))
    S["lip_xy"] = np.array([min(dish[0] + 0.008, xmax), dish[1]])
    S["lip_xmax_abs"] = flame[0] + math.sqrt(max(0.093 ** 2 - dy * dy, 0.0))
    S["bias"] = np.zeros(2)

    # lid arm key points
    S["Lg"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["Lhold"] = S["Lg"] + np.array([0.0, 0.15, 0.035])
    S["corr"] = np.zeros(2)

    S["pp"], S["pt"] = "approach", 0.0
    S["lp"], S["lt"] = "down", 0.0
    S["theta_c"] = 0.0
    S["t_open"] = None


def set_pp(name, t):
    S["pp"], S["pt"] = name, t


def set_lp(name, t):
    S["lp"], S["lt"] = name, t


def g_pour(theta):
    """Grip point that puts the lip on its target (xy), at pouring height."""
    off = lip_offset(theta)
    xy = S["lip_xy"] - off[:2] + S["bias"]
    return np.array([xy[0], xy[1], G_Z_POUR])


# ---------------------------------------------------------------- act
def act(obs):
    if "init" not in S:
        init(obs)
    t = float(obs["t"])
    dt = S["dt"]
    liq = obs["liquid"]
    flow = float(liq.get("flow_ml_s", 0.0))
    flask_ml = float(liq.get("flask_ml", S["V0"]))
    spilled = float(liq.get("spilled_ml", 0.0))
    poured = S["V0"] - flask_ml
    th_a = flask_tilt(obs["objects"]["flask"]["up"])
    pg = max(0.0, S["pour_contact"] - 0.004)
    lg = max(0.0, S["lid_contact"] - 0.004)
    ptool = np.asarray(obs["arms"]["pour"]["tool_pos"], float)
    ltool = np.asarray(obs["arms"]["lid"]["tool_pos"], float)
    t_open_el = (t - S["t_open"]) if S["t_open"] is not None else 0.0

    # ======================= pour arm
    pp, tau = S["pp"], t - S["pt"]
    grip_p = pg
    th = S["theta_c"]
    if pp == "approach":
        pos, grip_p, th = glide(S["p_start"], S["G0"], tau, 1.2), 0.035, 0.0
        if tau >= 1.3:
            set_pp("close", t)
    elif pp == "close":
        pos, th = S["G0"], 0.0
        if tau >= 0.6:
            set_pp("lift", t)
    elif pp == "lift":
        pos, th = glide(S["G0"], S["Glift"], tau, 1.0), 0.0
        if tau >= 1.1:
            set_pp("tilt", t)
    elif pp == "tilt":
        pos = S["Glift"]
        th = THETA_STAGE * smooth(tau / 2.5)
        if tau >= 2.6:
            set_pp("stage", t)
    elif pp == "stage":
        pos, th = glide(S["Glift"], S["Gstage"], tau, 1.0), THETA_STAGE
        if tau >= 1.15:
            set_pp("wait_open", t)
    elif pp == "wait_open":
        pos, th = S["Gstage"], THETA_STAGE
        # lid hand must be well clear to +Y before the flask moves in
        if S["t_open"] is not None and ltool[1] >= S["Lg"][1] + 0.07 and S["lp"] in ("slide", "hold"):
            S["th_enter0"] = th
            S["th_enter1"] = max(THETA_STAGE, S["th_exp"] - 2.0)
            set_pp("enter", t)
    elif pp == "enter":
        T = 0.35
        th = S["th_enter0"] + (S["th_enter1"] - S["th_enter0"]) * smooth(tau / T)
        pos = glide(S["Gstage"], g_pour(th), tau, T)
        if flow > 0.3:
            set_pp("flow", t)
        elif tau >= T + 0.05:
            set_pp("seek", t)
    if pp in ("seek", "flow"):
        # lip servo (slow integral on the measured lip position)
        if pp == "flow" or tau > 0.1:
            err = S["lip_xy"] - lip_actual(obs)[:2]
            S["bias"] = np.clip(S["bias"] + 0.02 * err, -0.01, 0.01)
        # if agar is being spilled, nudge the lip toward +X (stream carried past the far rim)
        if spilled > 0.3 and not S.get("nudged"):
            S["nudged"] = True
            S["lip_xy"][0] = min(S["lip_xy"][0] + 0.006, S["lip_xmax_abs"])
        if pp == "seek":
            e = S["th_exp"]
            if th_a < e - 1.0:
                rate = 5.0
            elif th_a < e + 1.0:
                rate = 3.0
            else:
                rate = 6.0
            th = min(th + rate * dt, th_a + 1.5, 118.0)
            if flow > 0.3:
                set_pp("flow", t)
        else:
            rate = float(np.clip(0.3 * (FLOW_TARGET - flow), -6.0, 3.0))
            th = th + rate * dt
            th = float(np.clip(th, th_a - 3.0, th_a + 1.5))
            th = min(th, 118.0)
        pos = g_pour(th)
        target_poured = min(TARGET_DISH_ML + spilled, 24.5)
        if pp == "flow" and poured + STOP_LEAD_S * max(flow, 0.0) >= target_poured:
            S["th_stop"] = th
            set_pp("stop", t)
        elif t_open_el >= OPEN_DEADLINE_S:
            S["th_stop"] = th
            set_pp("stop", t)
    elif pp == "stop":
        th_end = max(S["th_stop"] - 8.0, 78.0)
        th = max(th - 60.0 * dt, th_end)
        pos = g_pour(th)
        if (tau >= 0.12 and flow < 0.3) or tau >= 0.35:
            S["G_ret0"] = pos.copy()
            S["th_ret"] = th
            set_pp("retreat", t)
    elif pp == "retreat":
        th = S["th_ret"]
        pos = glide(S["G_ret0"], S["Gstage"], tau, 0.3)
        if tau >= 0.35:
            set_pp("hold_out", t)
    elif pp == "hold_out":
        th, pos = S["th_ret"], S["Gstage"]
        if S["lp"] in ("up", "done") and t - S["lt"] >= 0.3:
            set_pp("home1", t)
    elif pp == "home1":
        th = S["th_ret"]
        pos = glide(S["Gstage"], S["Glift"], tau, 1.0)
        if tau >= 1.1:
            set_pp("untilt", t)
    elif pp == "untilt":
        pos = S["Glift"]
        th = S["th_ret"] * (1.0 - smooth(tau / 2.2))
        if tau >= 2.4:
            set_pp("lower", t)
    elif pp == "lower":
        th = 0.0
        pos = glide(S["Glift"], S["Gplace"], tau, 1.4)
        fz = float(obs["objects"]["flask"]["pos"][2])
        if tau >= 1.6 or (tau > 0.8 and fz - S["flask0"][2] < 0.002):
            S["G_rel"] = pos.copy()
            set_pp("release", t)
    elif pp == "release":
        th, pos, grip_p = 0.0, S["G_rel"], 0.035
        if tau >= 0.5:
            set_pp("away", t)
    elif pp == "away":
        th, grip_p = 0.0, 0.035
        pos = glide(S["G_rel"], S["G_rel"] + np.array([0.0, -0.10, 0.02]), tau, 0.8)
        if tau >= 1.0:
            set_pp("done", t)
    elif pp == "done":
        th, grip_p = 0.0, 0.035
        pos = S["G_rel"] + np.array([0.0, -0.10, 0.02])
    S["theta_c"] = th

    # ======================= lid arm
    lp, lau = S["lp"], t - S["lt"]
    grip_l = lg
    if lp == "down":
        lpos, grip_l = glide(S["l_start"], S["Lg"], lau, 1.2), 0.04
        if lau >= 1.3:
            set_lp("close", t)
    elif lp == "close":
        lpos = S["Lg"]
        if lau >= 0.6:
            set_lp("wait", t)
    elif lp == "wait":
        lpos = S["Lg"]
        if S["pp"] == "wait_open":
            S["t_open"] = t
            set_lp("rise", t)
    elif lp == "rise":
        lpos = glide(S["Lg"], S["Lg"] + np.array([0.0, 0.0, 0.018]), lau, 0.15)
        if lau >= 0.15:
            set_lp("slide", t)
    elif lp == "slide":
        lpos = glide(S["Lg"] + np.array([0.0, 0.0, 0.018]), S["Lhold"], lau, 0.45)
        if lau >= 0.45:
            set_lp("hold", t)
    elif lp == "hold":
        lpos = S["Lhold"]
        if S["pp"] in ("retreat", "hold_out") and ptool[0] >= S["dish"][0] + 0.075:
            set_lp("return", t)
    elif lp in ("return", "descend", "settle"):
        lid = np.asarray(obs["objects"]["dish_lid"]["pos"], float)
        base = np.asarray(obs["objects"]["dish_base"]["pos"], float)
        hover = S["Lg"] + np.array([0.0, 0.0, 0.009])
        if lp == "return":
            lpos = glide(S["Lhold"], hover, lau, 0.35)
            if lau >= 0.38:
                set_lp("descend", t)
        else:
            if lid[2] - base[2] < 0.03:
                e = base[:2] - lid[:2]
                S["corr"] = np.clip(S["corr"] + 0.06 * e, -0.004, 0.004)
            if lp == "descend":
                lpos = glide(hover, S["Lg"], lau, 0.2)
                if lau >= 0.2:
                    set_lp("settle", t)
            else:
                lpos = S["Lg"].copy()
                high = lid[2] - base[2] - S["seat_dz"]
                if (obs.get("lid_seated", False) and lau >= 0.08) or lau >= 0.5 or \
                        (lau >= 0.15 and high < 0.0015 and np.linalg.norm(base[:2] - lid[:2]) < 0.0008):
                    set_lp("open", t)
        lpos = np.array(lpos, float)
        lpos[:2] += S["corr"]
    elif lp == "open":
        lpos = S["Lg"].copy()
        lpos[:2] += S["corr"]
        grip_l = 0.04
        if lau >= 0.3:
            set_lp("up", t)
    elif lp == "up":
        a = S["Lg"].copy()
        a[:2] += S["corr"]
        lpos = glide(a, a + np.array([0.0, 0.0, 0.12]), lau, 0.8)
        grip_l = 0.04
        if lau >= 0.9:
            set_lp("done", t)
    else:  # done
        lpos = S["Lg"].copy()
        lpos[:2] += S["corr"]
        lpos = lpos + np.array([0.0, 0.0, 0.12])
        grip_l = 0.04

    if S["pp"] == "done" and S["lp"] == "done" and t - S["pt"] >= 0.5:
        return None

    return {
        "pour": {"pos": [float(v) for v in pos], "quat": [float(v) for v in pour_quat(th)],
                 "grip": float(grip_p)},
        "lid": {"pos": [float(v) for v in lpos], "quat": [float(v) for v in S["ql"]],
                "grip": float(grip_l)},
    }
