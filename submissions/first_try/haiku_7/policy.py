import math
import numpy as np

DT = 0.02
ZTR = 0.37            # tool-point height while the flask is carried and poured (neck height)
ZG_OFF = 0.163        # tool point is this far above the flask underside (neck, grip height)
OFFS = [-0.020, -0.012, -0.027, -0.016]   # tool y offset from flask axis, tried in order
POUR_TARGET = 22.0    # mL in the dish (window 15-25, coverage needs ~21)
PHI_MAX = 1.92        # max tilt, rad (~110 deg)
W_TILT = 1.8          # tilt rate rad/s
W_UNTILT = 2.2
V_POUR = 0.30
V_LID = 0.40
GP_OPEN = 0.035
GL_OPEN = 0.040

S = {}


def q2R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2 * math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2 * math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def Ry(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_axis_angle(R):
    c = min(1.0, max(-1.0, (np.trace(R) - 1) / 2))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3), 0.0
    s = math.sin(ang)
    if s < 1e-9:
        return np.array([1.0, 0, 0]), ang
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * s)
    return ax, ang


def expm_axis(ax, ang):
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Ctrl:
    """Rate-limited follower: commanded pose moves toward a target at bounded speed."""

    def __init__(self, p, R, g):
        self.p = np.array(p, float)
        self.R = np.array(R, float)
        self.g = float(g)

    def step(self, tp, tR, tg, vmax, wmax, gmax=0.3):
        d = np.asarray(tp, float) - self.p
        n = np.linalg.norm(d)
        if n > 1e-12:
            self.p = self.p + d * min(1.0, vmax * DT / n)
        Rd = tR @ self.R.T
        ax, ang = rot_axis_angle(Rd)
        if ang <= wmax * DT:
            self.R = tR.copy()
        else:
            self.R = expm_axis(ax, wmax * DT) @ self.R
        dg = tg - self.g
        self.g += max(-gmax * DT, min(gmax * DT, dg))

    def reached(self, tp, tR, tg):
        _, ang = rot_axis_angle(np.asarray(tR) @ self.R.T)
        return (np.linalg.norm(np.asarray(tp) - self.p) < 0.002 and ang < 0.02
                and abs(tg - self.g) < 0.002)


def lip_xy(fl):
    pos = np.array(fl["pos"], float)
    up = np.array(fl["up"], float)
    up = up / np.linalg.norm(up)
    mouth = pos + 0.18 * up
    g = np.array([0.0, 0.0, -1.0])
    d = g - (g @ up) * up
    n = np.linalg.norm(d)
    lip = mouth + 0.017 * d / n if n > 0.3 else mouth
    return lip[:2]


def reset(info):
    S.clear()
    S["dt"] = float(info["control_dt_s"])
    S["gp_closed"] = info["arms"]["pour"]["grip_at_contact_m"] - 0.004
    S["gl_closed"] = info["arms"]["lid"]["grip_at_contact_m"] - 0.004


def act(obs):
    t = obs["t"]
    dt = S["dt"]
    arms = obs["arms"]
    fl = obs["objects"]["flask"]
    liq = obs["liquid"]

    if "pc" not in S:
        S["pc"] = Ctrl(arms["pour"]["tool_pos"], q2R(arms["pour"]["tool_quat"]), arms["pour"]["opening"])
        S["lc"] = Ctrl(arms["lid"]["tool_pos"], q2R(arms["lid"]["tool_quat"]), arms["lid"]["opening"])
        S["Rp0"] = q2R(arms["pour"]["tool_quat"])
        S["Rl0"] = q2R(arms["lid"]["tool_quat"])
        S["fz0"] = float(fl["pos"][2])
        S["fx0"], S["fy0"] = float(fl["pos"][0]), float(fl["pos"][1])
        S["dx"], S["dy"] = [float(v) for v in obs["objects"]["dish_base"]["pos"][:2]]
        lp = obs["objects"]["dish_lid"]["pos"]
        S["lx0"], S["ly0"], S["lz0"] = float(lp[0]), float(lp[1]), float(lp[2])
        S["pph"] = "app"
        S["pph_t"] = t
        S["off_i"] = 0
        S["a"] = np.array([0.0, 0.0, -ZG_OFF])
        S["rel"] = np.array([0.0, 0.0, -0.0045])
        S["lph"] = "desc"
        S["lph_t"] = t
        S["lretry"] = 0
        S["phi"] = 0.0
        S["lxy"] = None
        S["tilt_fxy"] = None
        S["over"] = False
        S["lid_aside"] = False
        S["retreat_done"] = False
        S["pdone"] = False
        S["ldone"] = False

    pt = arms["pour"]["tool_pos"]
    tool_p = np.array(pt, float)
    fpos = np.array(fl["pos"], float)
    fx0, fy0, fz0 = S["fx0"], S["fy0"], S["fz0"]
    dx, dy = S["dx"], S["dy"]
    dish_ml = float(liq["dish_ml"])
    flow = float(liq["flow_ml_s"])
    pour_done = (dish_ml + 0.3 * flow >= POUR_TARGET) or float(liq["spilled_ml"]) > 2.5
    off = OFFS[S["off_i"]]
    zg = fz0 + ZG_OFF
    a = S["a"]
    R0 = S["Rp0"]

    # ---------------- pour arm ----------------
    ph, pt0 = S["pph"], S["pph_t"]
    pht = t - pt0
    pc = S["pc"]
    tp, tR, tg = np.array([fx0, fy0 + off, zg]), R0, GP_OPEN

    def goto(name):
        S["pph"] = name
        S["pph_t"] = t

    if ph == "app":
        tp = np.array([fx0, fy0 + off, zg]); tR = R0; tg = GP_OPEN
        if (pc.reached(tp, tR, tg) or pht > 3.0) and pht > 0.3:
            goto("close")
    elif ph == "close":
        tp = np.array([fx0, fy0 + off, zg]); tR = R0; tg = S["gp_closed"]
        if pht > 0.7:
            if arms["pour"]["opening"] >= 0.0080:
                S["a"] = fpos - tool_p
                goto("lift")
            elif S["off_i"] < len(OFFS) - 1:
                goto("open_retreat")
            else:
                S["a"] = fpos - tool_p
                goto("lift")
    elif ph == "open_retreat":
        tp = np.array([fx0, fy0 + off - 0.05, zg]); tR = R0; tg = GP_OPEN
        if pht > 0.6:
            S["off_i"] += 1
            goto("app")
    elif ph == "lift":
        tp = np.array([fx0, fy0 + off, ZTR]); tR = R0; tg = S["gp_closed"]
        if pc.reached(tp, tR, tg) and pht > 0.2:
            goto("transit")
    elif ph == "transit":
        tp = np.array([dx - a[0], dy - a[1], ZTR]); tR = R0; tg = S["gp_closed"]
        if (pc.reached(tp, tR, tg) or pht > 3.0) and pht > 0.2:
            S["over"] = True
            goto("wait_aside")
    elif ph == "wait_aside":
        tp = np.array([dx - a[0], dy - a[1], ZTR]); tR = R0; tg = S["gp_closed"]
        if S["tilt_fxy"] is None:
            S["tilt_fxy"] = tp[:2].copy()
        S["phi"] = min(0.8, S["phi"] + W_TILT * dt)
        lip = lip_xy(fl)
        S["tilt_fxy"] = S["tilt_fxy"] + 3.0 * dt * (np.array([dx, dy]) - lip)
        tp = np.array([S["tilt_fxy"][0], S["tilt_fxy"][1], ZTR])
        tR = Ry(-S["phi"]) @ R0
        if S["lid_aside"]:
            goto("tilt")
    elif ph in ("tilt", "hold", "untilt"):
        tg = S["gp_closed"]
        if ph == "tilt":
            S["phi"] = min(PHI_MAX, S["phi"] + W_TILT * dt)
        elif ph == "untilt":
            S["phi"] = max(0.0, S["phi"] - W_UNTILT * dt)
        if ph in ("tilt", "hold"):
            lip = lip_xy(fl)
            S["tilt_fxy"] = S["tilt_fxy"] + 3.0 * dt * (np.array([dx, dy]) - lip)
        tp = np.array([S["tilt_fxy"][0], S["tilt_fxy"][1], ZTR])
        tR = Ry(-S["phi"]) @ R0
        if ph == "tilt":
            if pour_done:
                goto("untilt")
            elif S["phi"] >= PHI_MAX:
                goto("hold")
        elif ph == "hold":
            if pour_done or pht > 6.0:
                goto("untilt")
        elif ph == "untilt":
            if S["phi"] <= 0.0:
                goto("retreat")
    elif ph == "retreat":
        tp = np.array([0.45 - a[0], dy - a[1], ZTR]); tR = R0; tg = S["gp_closed"]
        if (pc.reached(tp, tR, tg) or pht > 3.0) and pht > 0.2:
            S["retreat_done"] = True
            goto("place")
    elif ph == "place":
        tp = np.array([fx0 - a[0], fy0 - a[1], fz0 - a[2]]); tR = R0; tg = S["gp_closed"]
        if fpos[2] <= fz0 + 0.003 or pht > 6.0:
            goto("release")
    elif ph == "release":
        tp = pc.p.copy(); tR = R0; tg = GP_OPEN
        if pht > 0.5:
            goto("away")
    elif ph == "away":
        tp = pc.p + np.array([0.0, 0.0, 0.10]); tR = R0; tg = GP_OPEN
        if (pc.reached(tp, tR, tg) or pht > 3.0) and pht > 0.1:
            goto("away2")
    elif ph == "away2":
        tp = pc.p + np.array([0.0, -0.12, 0.0]); tR = R0; tg = GP_OPEN
        if pc.reached(tp, tR, tg) or pht > 3.0:
            S["pdone"] = True
            goto("done")
    elif ph == "done":
        tp = pc.p.copy(); tR = R0; tg = GP_OPEN
    S["ptp"], S["ptR"], S["ptg"] = tp, tR, tg

    S["pour_stop"] = (ph in ("untilt", "retreat", "place", "release", "away", "away2", "done")
                        and flow <= 0.05) or (ph in ("untilt", "retreat", "place", "release", "away", "away2", "done") and pht > 2.0)

    # ---------------- lid arm ----------------
    lph, lt0 = S["lph"], S["lph_t"]
    lht = t - lt0
    lc = S["lc"]
    lid_p = np.array(arms["lid"]["tool_pos"], float)
    lidpos = np.array(obs["objects"]["dish_lid"]["pos"], float)
    Rl = S["Rl0"]
    lx0, ly0, lz0 = S["lx0"], S["ly0"], S["lz0"]
    rel = S["rel"]

    def lgoto(name):
        S["lph"] = name
        S["lph_t"] = t

    lg = GL_OPEN
    if lph == "desc":
        lg = GL_OPEN
        tp_l = np.array([lx0, ly0, lz0 + 0.0045])
        if (lc.reached(tp_l, Rl, lg) or lht > 3.0) and lht > 0.2:
            lgoto("close")
    elif lph == "close":
        tp_l = np.array([lx0, ly0, lz0 + 0.0045]); lg = S["gl_closed"]
        if lht > 0.6:
            if arms["lid"]["opening"] >= 0.0315 or S["lretry"] >= 1:
                S["rel"] = lidpos - lid_p
                lgoto("wait_flask")
            else:
                S["lretry"] += 1
                lgoto("desc")
    elif lph == "wait_flask":
        tp_l = np.array([lx0, ly0, lz0 + 0.0045]); lg = S["gl_closed"]
        if S["over"]:
            lgoto("lift")
    elif lph == "lift":
        tgt = np.array([lx0, ly0, 0.03]); tp_l = tgt - rel; lg = S["gl_closed"]
        if (lc.reached(tp_l, Rl, lg) or lht > 3.0) and lht > 0.2:
            lgoto("aside")
    elif lph == "aside":
        tgt = np.array([dx, dy + 0.22, 0.03]); tp_l = tgt - rel; lg = S["gl_closed"]
        if lc.reached(tp_l, Rl, lg) or lht > 3.0:
            S["lid_aside"] = True
            lgoto("wait_return")
    elif lph == "wait_return":
        tgt = np.array([dx, dy + 0.22, 0.03]); tp_l = tgt - rel; lg = S["gl_closed"]
        if S["pour_stop"]:
            lgoto("return_above")
    elif lph == "return_above":
        tgt = np.array([S["lx0"], S["ly0"], 0.03]); tp_l = tgt - rel; lg = S["gl_closed"]
        if lc.reached(tp_l, Rl, lg) or lht > 3.0:
            S["lxy"] = np.array([S["lx0"], S["ly0"]])
            lgoto("seat")
    elif lph == "seat":
        seat_xy = np.array([S["lx0"], S["ly0"]])
        err = seat_xy - lidpos[:2]
        if S["lxy"] is None:
            S["lxy"] = seat_xy.copy()
        S["lxy"] = S["lxy"] + 3.0 * dt * err
        zt = S["lz0"] if np.linalg.norm(err) < 0.0015 else 0.03
        tgt = np.array([S["lxy"][0], S["lxy"][1], zt])
        tp_l = tgt - rel; lg = S["gl_closed"]
        if (arms and obs["lid_seated"] and abs(lidpos[2] - S["lz0"]) < 0.002) or lht > 6.0:
            lgoto("release")
    elif lph == "release":
        tp_l = lc.p.copy(); lg = GL_OPEN
        if lht > 0.4:
            lgoto("away")
    elif lph == "away":
        tp_l = lc.p + np.array([0.0, 0.0, 0.12]); lg = GL_OPEN
        if lc.reached(tp_l, Rl, lg) or lht > 3.0:
            S["ldone"] = True
            lgoto("done")
    else:
        tp_l = lc.p.copy(); lg = GL_OPEN

    S["ltp"], S["ltg"] = tp_l, lg

    # ---------------- step controllers ----------------
    pc.step(S["ptp"], S["ptR"], S["ptg"], V_POUR, 2.0)
    lc.step(S["ltp"], Rl, S["ltg"], V_LID, 2.0)

    if S["pdone"] and S["ldone"]:
        return None
    return {
        "pour": {"pos": [float(v) for v in pc.p], "quat": [float(v) for v in R2q(pc.R)], "grip": float(pc.g)},
        "lid": {"pos": [float(v) for v in lc.p], "quat": [float(v) for v in R2q(lc.R)], "grip": float(lc.g)},
    }
