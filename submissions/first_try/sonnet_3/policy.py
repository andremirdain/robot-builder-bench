"""Two-arm agar pour.

Plan: lid arm grips the lid; pour arm grips the flask neck, lifts it and pre-tilts it
(75 deg, away from the dish).  Once both are ready the lid is lifted and slid sideways (+Y),
the flask is brought in so its lip is over the dish, tilted slowly until agar flows, the flow is
regulated from the liquid readings, then the flask tilts back and retreats, the lid slides back and
is lowered onto the dish, released.  Finally the flask is put back upright on the bench.
"""

import math
import numpy as np

DT = 0.02
S = {}

DEG = math.pi / 180.0

# hand geometry (from the brief)
HAND_HALF_W = 0.105   # along tool y
HAND_HALF_T = 0.0325  # along tool x

LIP_X = 0.348         # world x of the pouring lip while pouring
LIP_Z = 0.125         # world z of the pouring lip while pouring
STAGE_X = 0.49
STAGE_Z = 0.19
STAGE_TH = 75.0 * DEG
TARGET_POUR_ML = 22.0
LID_AWAY_DY = 0.18
LID_AWAY_DZ = 0.045


# ----------------------------------------------------------------- small helpers
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qy(alpha):
    return np.array([math.cos(alpha / 2), 0.0, math.sin(alpha / 2), 0.0])


def rot_th(v, th):
    """Rotate vector about world Y by -th (tips +Z towards -X)."""
    x, y, z = v
    c, s = math.cos(th), math.sin(th)
    return np.array([x * c - z * s, y, x * s + z * c])


def ext_x(th):
    return HAND_HALF_W * abs(math.cos(th)) + HAND_HALF_T * abs(math.sin(th))


class Fol:
    """Speed / acceleration limited follower for a position and one tilt angle."""

    def __init__(self, p, th=0.0):
        self.p = np.array(p, float)
        self.v = np.zeros(3)
        self.th = float(th)
        self.w = 0.0

    def step(self, tp, tth, vmax, amax, wmax=1.0, aang=10.0):
        tp = np.asarray(tp, float)
        d = tp - self.p
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            vd = np.zeros(3)
        else:
            vd = d / dist * min(vmax, math.sqrt(2 * amax * dist))
        dv = vd - self.v
        n = float(np.linalg.norm(dv))
        lim = amax * DT
        if n > lim:
            dv = dv * (lim / n)
        self.v = self.v + dv
        st = self.v * DT
        if float(np.linalg.norm(st)) >= dist:
            self.p = tp.copy()
            self.v = np.zeros(3)
        else:
            self.p = self.p + st
        # angle
        e = tth - self.th
        wd = math.copysign(min(wmax, math.sqrt(2 * aang * abs(e))), e) if abs(e) > 1e-9 else 0.0
        dw = wd - self.w
        lw = aang * DT
        if abs(dw) > lw:
            dw = math.copysign(lw, dw)
        self.w += dw
        if abs(self.w * DT) >= abs(e):
            self.th = float(tth)
            self.w = 0.0
        else:
            self.th += self.w * DT

    def arrived(self, tp, tth, tol=1e-4):
        return float(np.linalg.norm(self.p - np.asarray(tp, float))) < tol and abs(self.th - tth) < 1e-3


def build_table(info):
    fl = info["labware"]["flask"]
    H = fl["height_m"]
    RB = fl["base_radius_m"]
    RN = fl["neck_inner_radius_m"]
    ZN = fl["neck_starts_at_z_m"]
    zs = np.linspace(0.0, H, 110)
    xs = np.linspace(-RB, RB, 53)
    Z, X, Y = np.meshgrid(zs, xs, xs, indexing="ij")
    r = np.where(Z < ZN, RB - (RB - RN) * Z / ZN, RN)
    ins = (X ** 2 + Y ** 2) <= r ** 2
    Xi = X[ins]
    Zi = Z[ins]
    dv = (zs[1] - zs[0]) * (xs[1] - xs[0]) ** 2
    rl = 0.016
    ths = np.arange(60.0, 106.0, 0.5)
    vols = []
    for th in ths:
        t = th * DEG
        h = Xi * math.sin(t) + Zi * math.cos(t)
        hl = -rl * math.sin(t) + H * math.cos(t)
        vols.append(float((h <= hl).sum()) * dv * 1e6)
    S["tab_th"] = ths
    S["tab_v"] = np.array(vols)


def theta_for_retained(v):
    ths = S["tab_th"]
    vs = S["tab_v"]
    # vs decreases with th (roughly); find first th where vs <= v
    idx = np.where(vs <= v)[0]
    if len(idx) == 0:
        return float(ths[-1]) * DEG
    i = int(idx[0])
    if i == 0:
        return float(ths[0]) * DEG
    v0, v1 = vs[i - 1], vs[i]
    f = 0.0 if v0 == v1 else (v0 - v) / (v0 - v1)
    return float(ths[i - 1] + f * (ths[i] - ths[i - 1])) * DEG


def reset(info):
    S.clear()
    S["info"] = info
    S["g_pour"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["g_lid"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    fl = info["labware"]["flask"]
    S["H"] = fl["height_m"]
    S["rlip"] = 0.016
    try:
        build_table(info)
    except Exception:
        ths = np.arange(60.0, 106.0, 0.5)
        S["tab_th"] = ths
        S["tab_v"] = np.interp(ths, [60, 70, 80, 90, 100, 105], [600, 540, 344, 134, 2, 0])
    S["init"] = False


# ----------------------------------------------------------------- geometry of the held flask
def offset_tool_to_lip(th):
    c0 = S["c0"]
    H = S["H"]
    a = np.array([-math.sin(th), 0.0, math.cos(th)])
    u = np.array([math.cos(th), 0.0, math.sin(th)])
    return rot_th(c0, th) + H * a - S["rlip"] * u


def tool_for_lip(lip, th):
    return np.asarray(lip, float) - offset_tool_to_lip(th)


def observed_lip(obs):
    f = obs["objects"]["flask"]
    a = np.asarray(f["up"], float)
    a = a / np.linalg.norm(a)
    mouth = np.asarray(f["pos"], float) + S["H"] * a
    d = np.array([0.0, 0.0, -1.0]) + a[2] * a
    n = np.linalg.norm(d)
    if n < 1e-6:
        d = np.array([-1.0, 0.0, 0.0])
    else:
        d = d / n
    return mouth + S["rlip"] * d


def flask_theta(obs):
    a = np.asarray(obs["objects"]["flask"]["up"], float)
    return math.atan2(-a[0], a[2])


# ----------------------------------------------------------------- init
def init(obs):
    S["init"] = True
    S["t0"] = obs["t"]
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    S["q0p"] = np.array(pa["tool_quat"], float)
    S["q0l"] = np.array(la["tool_quat"], float)
    S["lid_start"] = np.array(la["tool_pos"], float)
    S["pour_start"] = np.array(pa["tool_pos"], float)
    lid = np.array(obs["objects"]["dish_lid"]["pos"], float)
    S["seat"] = lid.copy()
    S["dish"] = np.array(obs["objects"]["dish_base"]["pos"], float)
    S["gpos"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    fp = np.array(obs["objects"]["flask"]["pos"], float)
    S["flask0"] = fp.copy()
    S["fp"] = Fol(pa["tool_pos"], 0.0)
    S["fl"] = Fol(la["tool_pos"], 0.0)
    S["pph"] = "p_approach"
    S["lph"] = "l_down"
    S["pt"] = obs["t"]
    S["lt"] = obs["t"]
    S["open_s"] = 0.0
    S["abort"] = False
    S["p_clear"] = False
    S["l_done"] = False
    S["p_done"] = False
    S["corr"] = np.zeros(3)
    S["p_grip"] = 0.035
    S["l_grip"] = 0.04
    S["seated_n"] = 0
    S["trig"] = None
    S["done_n"] = 0


def pour_quat(th):
    return qmul(qy(-th), S["q0p"])


def pset(ph, t):
    S["pph"] = ph
    S["pt"] = t


def lset(ph, t):
    S["lph"] = ph
    S["lt"] = t


# ----------------------------------------------------------------- pour arm
def pour_step(obs):
    t = obs["t"]
    fp = S["fp"]
    pa = obs["arms"]["pour"]
    tool = np.array(pa["tool_pos"], float)
    ph = S["pph"]
    el = t - S["pt"]
    flask = obs["objects"]["flask"]
    liq = obs["liquid"]
    dish_xy = S["dish"][:2]
    lip_tgt = np.array([LIP_X, dish_xy[1], LIP_Z])

    if ph == "p_approach":
        goal = np.array([flask["pos"][0], flask["pos"][1], S["pour_start"][2]])
        fp.step(goal, 0.0, 0.12, 1.0)
        if fp.arrived(goal, 0.0) and np.linalg.norm(tool - goal) < 0.003 and el > 0.3:
            pset("p_close", t)
    elif ph == "p_close":
        S["p_grip"] = max(0.002, S["g_pour"] - 0.006)
        if el > 0.9:
            S["c0"] = np.array(flask["pos"], float) - tool
            S["tool_grasp"] = tool.copy()
            pset("p_lift", t)
    elif ph == "p_lift":
        goal = S["tool_grasp"] + np.array([0.012, 0.0, 0.04])
        fp.step(goal, 0.0, 0.1, 0.6)
        if fp.arrived(goal, 0.0) and np.linalg.norm(tool - goal) < 0.004 and el > 0.3:
            pset("p_stage", t)
    elif ph == "p_stage":
        y = dish_xy[1] - S["c0"][1]
        goal = np.array([STAGE_X, y, STAGE_Z])
        fp.step(goal, STAGE_TH, 0.2, 1.0, 0.9, 3.0)
        if fp.arrived(goal, STAGE_TH):
            S["stage_goal"] = goal
            pset("p_wait", t)
    elif ph == "p_wait":
        goal = S["stage_goal"]
        fp.step(goal, STAGE_TH, 0.2, 1.0, 0.9, 3.0)
        th_act = flask_theta(obs)
        S["stage_ok"] = (el > 0.8 and np.linalg.norm(tool - goal) < 0.008 and abs(th_act - STAGE_TH) < 3 * DEG)
        if S["abort"]:
            pset("p_wait2", t)
        elif S["trig"] is not None:
            ly = obs["arms"]["lid"]["tool_pos"][1]
            if (ly - S["gpos"][1] >= 0.13) or (t - S["trig"] > 2.0 and ly - S["gpos"][1] > 0.09):
                vtot = max(liq["flask_ml"], 60.0)
                tht = theta_for_retained(vtot - 23.0)
                S["th_t"] = min(max(tht, 80 * DEG), 97 * DEG)
                S["th_in"] = S["th_t"] - 8 * DEG
                pset("p_in", t)
    elif ph == "p_in":
        th = S["th_in"]
        goal = tool_for_lip(lip_tgt, th)
        fp.step(goal, th, 0.8, 5.0, 2.0, 12.0)
        if S["open_s"] > 3.6:
            pset("p_tiltback", t)
        elif fp.arrived(goal, th) and np.linalg.norm(tool - goal) < 0.006 and abs(flask_theta(obs) - th) < 2 * DEG:
            S["pth"] = th
            S["corr"] = np.zeros(3)
            S["pour_t0"] = t
            S["low_flow_t"] = 0.0
            pset("p_pour", t)
        # lip feedback during approach is not applied (path is moving)
    elif ph == "p_pour":
        dish = liq["dish_ml"]
        flow = liq["flow_ml_s"]
        th = S["pth"]
        est = dish + 0.35 * flow
        if est >= TARGET_POUR_ML or S["open_s"] > 3.7:
            pset("p_tiltback", t)
        else:
            qs = min(20.0, max(3.0, 4.0 * (TARGET_POUR_ML - dish)))
            if th < S["th_t"] - 3 * DEG and flow < 0.5:
                rate = 30.0
            elif flow < 0.5 * qs:
                rate = 6.0
            elif flow > 40.0:
                rate = -25.0
            elif flow > 1.5 * qs:
                rate = -min(60.0, max(8.0, 0.5 * (flow - 1.5 * qs)))
            else:
                rate = 0.0
            th = th + rate * DEG * DT
            th = min(th, 99 * DEG)
            S["pth"] = th
            # lip feedback
            err = lip_tgt - observed_lip(obs)
            S["corr"] = np.clip(S["corr"] + np.clip(0.06 * err, -0.002, 0.002), -0.03, 0.03)
            fp.p = tool_for_lip(lip_tgt, th) + S["corr"]
            fp.v = np.zeros(3)
            fp.th = th
            fp.w = 0.0
    if S["pph"] == "p_tiltback":
        th = fp.th
        th = max(th - 1.8 * DT, STAGE_TH)
        err = lip_tgt - observed_lip(obs)
        fp.p = tool_for_lip(lip_tgt, th) + S["corr"]
        fp.v = np.zeros(3)
        fp.th = th
        fp.w = 0.0
        if th <= STAGE_TH + 1e-6 and liq["flow_ml_s"] < 0.05:
            pset("p_retreat", t)
    elif ph == "p_retreat":
        goal = S["stage_goal"]
        fp.step(goal, STAGE_TH, 0.7, 4.0, 1.5, 10.0)
        th_act = flask_theta(obs)
        if tool[0] - ext_x(th_act) >= 0.3725 + 0.025:
            S["p_clear"] = True
        if fp.arrived(goal, STAGE_TH) and el > 0.2:
            S["p_clear"] = True
            pset("p_wait2", t)
    elif ph == "p_wait2":
        goal = S["stage_goal"]
        fp.step(goal, STAGE_TH, 0.5, 2.0, 1.0, 5.0)
        th_act = flask_theta(obs)
        if tool[0] - ext_x(th_act) >= 0.3725 + 0.025:
            S["p_clear"] = True
        if S["l_done"]:
            pset("p_return", t)
            S["rsub"] = 0
    elif ph == "p_return":
        tg = S["tool_grasp"]
        sub = S["rsub"]
        if sub == 0:
            goal = tg + np.array([0.0, 0.0, 0.04])
            fp.step(goal, 0.0, 0.3, 1.5, 0.9, 3.0)
            if fp.arrived(goal, 0.0) and np.linalg.norm(tool - goal) < 0.005:
                S["rsub"] = 1
                S["rt"] = t
        elif sub == 1:
            goal = tg + np.array([0.0, 0.0, 0.0003])
            fp.step(goal, 0.0, 0.06, 0.5)
            if fp.arrived(goal, 0.0) and t - S["rt"] > 0.4:
                S["rsub"] = 2
                S["rt"] = t
        elif sub == 2:
            S["p_grip"] = 0.035
            if t - S["rt"] > 0.6:
                S["rsub"] = 3
                S["rt"] = t
        elif sub == 3:
            goal = tg + np.array([0.0, -0.12, 0.0003])
            S["p_grip"] = 0.035
            fp.step(goal, 0.0, 0.2, 1.0)
            if fp.arrived(goal, 0.0) and t - S["rt"] > 0.3:
                S["p_done"] = True
    return {"pos": fp.p.copy(), "quat": pour_quat(fp.th), "grip": float(S["p_grip"])}


# ----------------------------------------------------------------- lid arm
def lid_step(obs):
    t = obs["t"]
    fl = S["fl"]
    la = obs["arms"]["lid"]
    tool = np.array(la["tool_pos"], float)
    ph = S["lph"]
    el = t - S["lt"]
    g = S["gpos"]
    lidp = np.array(obs["objects"]["dish_lid"]["pos"], float)
    g_close = max(0.0, S["g_lid"] - 0.004)

    if ph == "l_down":
        fl.step(g, 0.0, 0.12, 1.0)
        S["l_grip"] = 0.04
        if fl.arrived(g, 0.0) and np.linalg.norm(tool - g) < 0.002 and el > 0.3:
            lset("l_close", t)
    elif ph == "l_close":
        S["l_grip"] = g_close
        if el > 0.8:
            lset("l_ready", t)
    elif ph == "l_ready":
        S["l_grip"] = g_close
        if S.get("stage_ok") and S["pph"] == "p_wait" and el > 0.2:
            S["trig"] = t
            lset("l_out0", t)
    elif ph == "l_out0":
        S["l_grip"] = g_close
        goal = g + np.array([0.0, 0.0, LID_AWAY_DZ])
        fl.step(goal, 0.0, 0.5, 5.0)
        if fl.p[2] >= g[2] + 0.016:
            lset("l_out1", t)
    elif ph == "l_out1":
        S["l_grip"] = g_close
        goal = g + np.array([0.003, LID_AWAY_DY, LID_AWAY_DZ])
        fl.step(goal, 0.0, 0.6, 6.0)
        if fl.arrived(goal, 0.0) and np.linalg.norm(tool - goal) < 0.006:
            lset("l_hold", t)
        if S["open_s"] > 3.2 and S["pph"] in ("p_wait", "p_in") and not S["p_clear"]:
            S["abort"] = True
    elif ph == "l_hold":
        S["l_grip"] = g_close
        goal = g + np.array([0.003, LID_AWAY_DY, LID_AWAY_DZ])
        fl.step(goal, 0.0, 0.6, 6.0)
        if S["open_s"] > 3.2 and S["pph"] in ("p_wait", "p_in"):
            S["abort"] = True
        if S["p_clear"] and S["pph"] not in ("p_in", "p_pour", "p_tiltback"):
            lset("l_back", t)
    elif ph == "l_back":
        S["l_grip"] = g_close
        off = lidp - tool
        xy = S["seat"][:2] - off[:2]
        goal = np.array([xy[0], xy[1], g[2] + 0.025])
        fl.step(goal, 0.0, 0.7, 6.0)
        if np.linalg.norm(tool[:2] - goal[:2]) < 0.006:
            lset("l_desc", t)
            S["desc_t"] = None
    elif ph == "l_desc":
        S["l_grip"] = g_close
        off = lidp - tool
        tgt = S["seat"] - off
        goal = np.array([tgt[0], tgt[1], tgt[2]])
        fl.step(goal, 0.0, 0.12, 2.0)
        if obs["lid_seated"]:
            S["seated_n"] += 1
        else:
            S["seated_n"] = 0
        if fl.arrived(goal, 0.0) and S["desc_t"] is None:
            S["desc_t"] = t
        if S["seated_n"] >= 6 or (S["desc_t"] is not None and t - S["desc_t"] > 1.2):
            lset("l_release", t)
    elif ph == "l_release":
        S["l_grip"] = 0.04
        if el > 0.6:
            lset("l_up", t)
    elif ph == "l_up":
        S["l_grip"] = 0.04
        goal = S["lid_start"]
        fl.step(goal, 0.0, 0.3, 1.5)
        if fl.arrived(goal, 0.0) and el > 0.3:
            S["l_done"] = True
    return {"pos": fl.p.copy(), "quat": S["q0l"].copy(), "grip": float(S["l_grip"])}


# ----------------------------------------------------------------- main
def act(obs):
    if not S.get("init"):
        init(obs)
    if not obs["lid_seated"]:
        S["open_s"] += DT
    pc = pour_step(obs)
    lc = lid_step(obs)
    if S["l_done"] and S["p_done"]:
        S["done_n"] += 1
        if S["done_n"] > 10:
            return None
    if obs["t"] > 57.0:
        return None
    return {"pour": pc, "lid": lc}
