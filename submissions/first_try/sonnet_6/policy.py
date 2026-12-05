import math
import numpy as np

S = {}
TOP = 0.18      # flask height (m)
RIM = 0.017     # neck radius
VSTAR = 22.5    # target dish volume (mL)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qy(a):
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def rot_y(a, v):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])


class Mover:
    def __init__(self, p):
        self.p = np.array(p, float)
        self.v = np.zeros(3)

    def step(self, target, vmax, amax, dt):
        d = np.array(target, float) - self.p
        dist = float(np.linalg.norm(d))
        if dist < 1e-7:
            self.v = np.zeros(3)
            return self.p.copy()
        vdes = d / dist * min(vmax, math.sqrt(2 * amax * dist))
        dv = vdes - self.v
        n = float(np.linalg.norm(dv))
        if n > amax * dt:
            dv = dv / n * amax * dt
        self.v = self.v + dv
        step = self.v * dt
        if np.linalg.norm(step) >= dist:
            self.p = np.array(target, float)
            self.v = np.zeros(3)
        else:
            self.p = self.p + step
        return self.p.copy()


def reset(info):
    S.clear()
    S["dt"] = info["control_dt_s"]
    S["lc"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pc"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["L"] = "approach"
    S["P"] = "approach"
    S["theta"] = 0.0
    S["tgoal"] = 0.0
    print("pour q limits", info["arms"]["pour"]["joint_limits_rad"])


def tilt_of(obs):
    up = obs["objects"]["flask"]["up"]
    return math.acos(max(-1.0, min(1.0, up[2])))


def act(obs):
    t = obs["t"]
    dt = S["dt"]
    ob = obs["objects"]
    lid = np.array(ob["dish_lid"]["pos"], float)
    dish = np.array(ob["dish_base"]["pos"], float)
    fl = ob["flask"]
    fpos = np.array(fl["pos"], float)
    fup = np.array(fl["up"], float)
    la = obs["arms"]["lid"]
    pa = obs["arms"]["pour"]
    liq = obs["liquid"]
    flow = liq["flow_ml_s"]
    dish_ml = liq["dish_ml"]

    if "init" not in S:
        S["init"] = True
        S["lid0"] = lid.copy()
        S["dish0"] = dish.copy()
        S["f0"] = fpos.copy()
        S["lq0"] = np.array(la["tool_quat"], float)
        S["lp0"] = np.array(la["tool_pos"], float)
        S["pq0"] = np.array(pa["tool_quat"], float)
        S["pp0"] = np.array(pa["tool_pos"], float)
        S["lm"] = Mover(la["tool_pos"])
        S["pm"] = Mover(pa["tool_pos"])
        S["lgrip"] = 0.04
        S["pgrip"] = 0.035
        S["lid_tool_t"] = np.array(la["tool_pos"], float)

    lid0 = S["lid0"]
    L = S["L"]
    P = S["P"]
    lgrip = S["lgrip"]
    pgrip = S["pgrip"]

    # ------------------------------------------------ lid arm
    ltarget = None
    lv, lacc = 0.4, 3.0
    if L == "approach":
        ltarget = np.array([lid0[0], lid0[1], lid0[2] + 0.6 * S["skirt"]])
        lv, lacc = 0.3, 1.5
        lgrip = 0.04
        if np.linalg.norm(np.array(la["tool_pos"]) - ltarget) < 0.003 and t > 0.8:
            S["L"] = "close"
            S["Lt"] = t
    elif L == "close":
        ltarget = np.array([lid0[0], lid0[1], lid0[2] + 0.6 * S["skirt"]])
        lgrip = S["lc"] - 0.004
        if t - S["Lt"] > 0.7:
            S["L"] = "wait"
            S["off_lid"] = np.array(la["tool_pos"], float) - lid
            S["lm"].p = np.array(la["tool_pos"], float)
            S["lm"].v = np.zeros(3)
            S["lid_tgt"] = lid0.copy()
    elif L in ("wait", "lift", "slide", "away", "ret", "desc"):
        lgrip = S["lc"] - 0.004
        off = S["off_lid"]
        if L == "wait":
            tgt = lid0.copy()
            if S.get("go"):
                S["L"] = "lift"
                S["T1"] = t
        elif L == "lift":
            tgt = lid0 + np.array([0, 0, 0.016])
            if lid[2] > lid0[2] + 0.011:
                S["L"] = "slide"
        elif L == "slide":
            tgt = lid0 + np.array([0, 0.17, 0.016])
            lv, lacc = 0.6, 4.0
            if lid[1] > lid0[1] + 0.15:
                S["L"] = "away"
        elif L == "away":
            tgt = lid0 + np.array([0, 0.17, 0.016])
            if S.get("ret"):
                S["L"] = "ret"
        elif L == "ret":
            tgt = lid0 + np.array([0, 0, 0.016])
            lv, lacc = 0.6, 4.0
            if np.linalg.norm(lid[:2] - lid0[:2]) < 0.004:
                S["L"] = "desc"
        else:  # desc
            tgt = lid0 + np.array([0, 0, 0.0002])
            lv, lacc = 0.25, 2.0
            if np.linalg.norm(lid[:2] - lid0[:2]) < 0.0015 and lid[2] < lid0[2] + 0.0012:
                S["L"] = "rel"
                S["Lt"] = t
        ltarget = tgt + off
    if S["L"] == "rel":
        lgrip = 0.04
        ltarget = S["lm"].p
        if t - S["Lt"] > 0.35:
            S["L"] = "retire"
    if S["L"] == "retire":
        lgrip = 0.04
        ltarget = S["lp0"]
        lv, lacc = 0.4, 2.5
        if np.linalg.norm(np.array(la["tool_pos"]) - S["lp0"]) < 0.01:
            S["L"] = "done"
    if S["L"] == "done":
        lgrip = 0.04
        ltarget = S["lp0"]
    lpos = S["lm"].step(ltarget, lv, lacc, dt)
    S["lgrip"] = lgrip
    out = {"lid": {"pos": lpos.tolist(), "quat": S["lq0"].tolist(), "grip": lgrip}}

    # ------------------------------------------------ pour arm
    f0 = S["f0"]
    fx, fy = f0[0], f0[1]
    pv, pacc = 0.4, 3.0
    tgoal = S["tgoal"]
    trate = 2.2
    G = None
    if P == "approach":
        G = np.array([fx, fy, S["pp0"][2]])
        ptool = G
        pv, pacc = 0.3, 1.5
        pgrip = 0.035
        if np.linalg.norm(np.array(pa["tool_pos"]) - G) < 0.003 and t > 0.8:
            S["P"] = "close"
            S["Pt"] = t
        S["Gp"] = G
    elif P == "close":
        ptool = S["Gp"]
        pgrip = S["pc"] - 0.008
        if t - S["Pt"] > 0.9:
            S["top0"] = fpos + TOP * fup
            S["o"] = np.array(pa["tool_pos"], float) - S["top0"]
            S["pm"].p = np.array(pa["tool_pos"], float)
            S["pm"].v = np.zeros(3)
            S["P"] = "stage"
        S["top_t"] = None
    if S["P"] in ("stage", "hold", "appr2", "pour", "untilt", "back", "retx", "down", "prel", "pret", "pdone"):
        P = S["P"]
        o = S["o"]
        top0 = S["top0"]
        th = S["theta"]
        pgrip = S["pc"] - 0.008
        top_stage = top0 + np.array([0.03, 0.0, 0.04])
        lipT = np.array([S["dish0"][0] + 0.008, S["dish0"][1], 0.12])
        topT = None
        if P == "stage":
            tgoal = math.radians(65)
            topT = top_stage
            if abs(th - tgoal) < 0.02 and np.linalg.norm(np.array(pa["tool_pos"]) - (topT + rot_y(-th, o))) < 0.006 and S["L"] == "wait":
                S["go"] = True
                S["P"] = "hold"
        elif P == "hold":
            tgoal = math.radians(65)
            topT = top_stage
            if S["L"] in ("slide", "away") and lid[1] > lid0[1] + 0.08:
                S["P"] = "appr2"
        elif P == "appr2":
            topT = lipT + RIM * np.array([math.cos(th), 0, math.sin(th)])
            c = math.cos(th)
            lip_obs = fpos + TOP * fup + RIM * np.array([-math.cos(tilt_of(obs)), 0, -math.sin(tilt_of(obs))])
            near = np.linalg.norm(lip_obs[:2] - lipT[:2]) < 0.012 and abs(lip_obs[2] - lipT[2]) < 0.02
            tgoal = math.radians(85) if not near else math.radians(88)
            if near and abs(th - math.radians(85)) < 0.05:
                S["P"] = "pour"
        elif P == "pour":
            topT = lipT + RIM * np.array([math.cos(th), 0, math.sin(th)])
            if flow < 10.0:
                tgoal = min(math.radians(140), S["tgoal"] + 0.95 * dt)
            else:
                tgoal = S["tgoal"]
            if dish_ml + 0.35 * flow >= VSTAR or (t - S.get("T1", t)) > 4.6:
                S["P"] = "untilt"
        elif P == "untilt":
            topT = lipT + RIM * np.array([math.cos(th), 0, math.sin(th)])
            tgoal = math.radians(55)
            trate = 2.5
            if flow < 0.02 and th < math.radians(75):
                S["P"] = "back"
        elif P == "back":
            topT = top_stage
            tgoal = 0.0
            trate = 2.5
            if tilt_of(obs) < math.radians(25) and (fpos + TOP * fup)[0] > fx + 0.015 \
                    and S["L"] == "away":
                S["ret"] = True
            if tilt_of(obs) < math.radians(8) and np.linalg.norm(np.array(pa["tool_pos"]) - (topT + rot_y(-th, o))) < 0.01:
                S["P"] = "retx"
        elif P == "retx":
            tgoal = 0.0
            topT = top0 + np.array([0, 0, 0.02])
            if np.linalg.norm(np.array(pa["tool_pos"]) - (topT + o)) < 0.003:
                S["P"] = "down"
                S["Pt"] = t
        elif P == "down":
            tgoal = 0.0
            topT = top0.copy()
            pv, pacc = 0.2, 1.5
            if (np.linalg.norm(np.array(pa["tool_pos"]) - (top0 + o)) < 0.002) or fpos[2] <= f0[2] + 0.0015 and t - S["Pt"] > 0.5 or t - S["Pt"] > 3.0:
                S["P"] = "prel"
                S["Pt"] = t
        elif P == "prel":
            tgoal = 0.0
            topT = top0.copy()
            pgrip = 0.035
            pv, pacc = 0.2, 1.5
            if t - S["Pt"] > 0.5:
                S["P"] = "pret"
        elif P == "pret":
            tgoal = 0.0
            pgrip = 0.035
            topT = top0 + np.array([0, -0.10, 0.0]) - rot_y(0, o) * 0 + np.array([0, 0, 0])
            pv, pacc = 0.3, 2.0
            if np.linalg.norm(np.array(pa["tool_pos"]) - (topT + o)) < 0.01:
                S["P"] = "pdone"
        elif P == "pdone":
            tgoal = 0.0
            pgrip = 0.035
            topT = top0 + np.array([0, -0.10, 0.0])
        # slew angle
        step = trate * dt
        S["theta"] = th + max(-step, min(step, tgoal - th))
        S["tgoal"] = tgoal
        th = S["theta"]
        ptool = topT + rot_y(-th, o)
        pv = pv if P not in ("appr2", "pour", "untilt") else 0.6
        pacc = pacc if P not in ("appr2", "pour", "untilt") else 4.0
        if P in ("stage", "hold", "back", "retx"):
            pv, pacc = 0.5, 3.5
    ppos = S["pm"].step(ptool, pv, pacc, dt)
    S["pgrip"] = pgrip
    pq = qmul(qy(-S["theta"]), S["pq0"])
    out["pour"] = {"pos": ppos.tolist(), "quat": pq.tolist(), "grip": pgrip}

    if S["L"] == "done" and S["P"] == "pdone" and t > 5:
        return None
    return out
