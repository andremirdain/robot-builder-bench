"""Two-arm agar pour.

Lid arm: grasp lid, lift 2.8 cm, slide 17 cm to +Y, (wait for pour), slide back, seat, release.
Pour arm: grasp flask neck, lift, pre-tilt (just below the pouring angle) near the dish,
move in once the lid is clear, tilt slowly until the agar flows, stop at ~22.5 mL (feedback on
flask_ml), tilt back, retreat, put the flask back upright, release, withdraw.
"""

import math
import numpy as np

S = {}

LIP_R = 0.016  # radius (m) of the lowest rim point from the neck axis
FLASK_H = 0.18


# ----------------------------------------------------------------- helpers
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qtilt(theta):
    """rotation about world Y by -theta: flask top goes toward -X."""
    return np.array([math.cos(theta / 2), 0.0, -math.sin(theta / 2), 0.0])


class Mover:
    def __init__(self, p):
        self.p = np.array(p, dtype=float)
        self.v = np.zeros_like(self.p)

    def step(self, target, vmax, a, dt=0.02):
        target = np.asarray(target, dtype=float)
        d = target - self.p
        dist = float(np.linalg.norm(d))
        if dist < 1e-7:
            self.v[:] = 0.0
            return self.p
        sp = min(vmax, math.sqrt(2 * a * dist))
        vdes = d / dist * sp
        dv = vdes - self.v
        n = float(np.linalg.norm(dv))
        lim = a * dt
        if n > lim:
            dv = dv * (lim / n)
        self.v = self.v + dv
        st = self.v * dt
        if float(np.linalg.norm(st)) >= dist:
            self.p = target.copy()
            self.v[:] = 0.0
        else:
            self.p = self.p + st
        return self.p

    def dist(self, target):
        return float(np.linalg.norm(np.asarray(target, dtype=float) - self.p))


def hw_x(theta):
    """half extent along X of the pour hand when tilted by theta."""
    return 0.105 * abs(math.cos(theta)) + 0.0325 * abs(math.sin(theta))


def build_cap_table(fl_inner_base=0.0505, rn=0.0152, hn=0.144, H=FLASK_H):
    n = 70
    xs = np.linspace(-0.055, 0.055, n)
    zs = np.linspace(0, H, n)
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    r = np.hypot(X, Y)
    rad = np.where(Z < hn, fl_inner_base + (rn - fl_inner_base) * Z / hn, rn)
    ins = r <= rad
    dv = (xs[1] - xs[0]) ** 2 * (zs[1] - zs[0]) * 1e6
    ang = np.linspace(0, 2 * np.pi, 180)
    degs = np.arange(60.0, 111.0, 1.0)
    caps = []
    for d in degs:
        t = math.radians(d)
        zw = X * math.sin(t) + Z * math.cos(t)
        zr = ((rn * np.cos(ang)) * math.sin(t) + H * math.cos(t)).min()
        caps.append(float((ins & (zw <= zr)).sum()) * dv)
    return degs, np.array(caps)


def theta_c_for(volume_ml):
    degs, caps = S["cap"]
    # caps decreasing in angle; find angle where cap == volume
    for i in range(len(degs) - 1):
        if caps[i] >= volume_ml >= caps[i + 1]:
            f = (caps[i] - volume_ml) / max(1e-9, caps[i] - caps[i + 1])
            return math.radians(degs[i] + f * (degs[i + 1] - degs[i]))
    return math.radians(87.0)


def reset(info):
    S.clear()
    S["cl"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["cp"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["seat_h"] = info["labware"]["dish"]["seated_lid_underside_above_bench_m"]
    try:
        S["cap"] = build_cap_table()
    except Exception:
        S["cap"] = (np.array([80.0, 90.0, 100.0]), np.array([330.0, 133.0, 2.0]))


# ----------------------------------------------------------------- main
def act(obs):
    dt = 0.02
    t = obs["t"]
    if t > 55:
        return None
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    ob = obs["objects"]
    liq = obs["liquid"]

    if "init" not in S:
        S["init"] = True
        S["q0"] = np.array(pa["tool_quat"], dtype=float)
        S["lq"] = np.array(la["tool_quat"], dtype=float)
        fl = ob["flask"]["pos"]
        S["fx"], S["fy"], S["fz"] = float(fl[0]), float(fl[1]), float(fl[2])
        S["gz0"] = float(pa["tool_pos"][2])
        S["a_rim"] = FLASK_H - (S["gz0"] - S["fz"])
        S["pm"] = Mover(pa["tool_pos"])
        S["theta"] = 0.0
        S["P"] = "P0"
        S["Pt"] = t
        S["L"] = "L0"
        S["Lt"] = t
        S["lm"] = Mover(la["tool_pos"])
        lid = ob["dish_lid"]["pos"]
        S["lx"], S["ly"], S["lz"] = float(lid[0]), float(lid[1]), float(lid[2])
        db = ob["dish_base"]["pos"]
        S["dx"], S["dy"], S["dz"] = float(db[0]), float(db[1]), float(db[2])
        flame = ob["flame"]
        S["xl"] = min(S["dx"] + 0.015, float(flame[0]) + 0.092)
        S["yl"] = S["dy"]
        S["zl"] = 0.155  # lip height while pouring
        S["zg"] = 0.19  # pivot height for staging
        S["fl0"] = float(liq["flask_ml"])
        S["theta_c"] = theta_c_for(S["fl0"])
        S["theta_pre"] = S["theta_c"] - math.radians(5.0)
        S["pgrip"] = 0.035
        S["lgrip"] = 0.04
        S["lcorr"] = np.zeros(2)
        S["pour_ready"] = False
        S["lid_clear"] = False
        S["pour_clear"] = False
        S["lid_released"] = False
        S["done_t"] = None

    tp = np.array(pa["tool_pos"], dtype=float)
    tl = np.array(la["tool_pos"], dtype=float)
    lidp = np.array(ob["dish_lid"]["pos"], dtype=float)

    def rel(theta):
        a = S["a_rim"]
        return np.array([-LIP_R * math.cos(theta) - a * math.sin(theta), 0.0,
                         -LIP_R * math.sin(theta) + a * math.cos(theta)])

    def pivot(theta):
        r = rel(theta)
        return np.array([S["xl"] - r[0], S["yl"] - r[1], S["zl"] - r[2]])

    # =========================================================== pour arm
    P = S["P"]
    pm = S["pm"]
    el = t - S["Pt"]

    def goP(name):
        S["P"] = name
        S["Pt"] = t

    if P == "P0":
        tgt = np.array([S["fx"], S["fy"], S["gz0"]])
        pm.step(tgt, 0.3, 2.0)
        if pm.dist(tgt) < 1e-4 and np.linalg.norm(tp - tgt) < 0.004:
            goP("P1")
    elif P == "P1":
        S["pgrip"] = S["cp"] - 0.004
        if (el > 0.4 and pa["opening"] < S["cp"] + 0.003) or el > 1.2:
            goP("P2")
    elif P == "P2":
        tgt = np.array([S["fx"], S["fy"], S["zg"]])
        pm.step(tgt, 0.2, 1.5)
        if pm.dist(tgt) < 1e-4 and abs(tp[2] - S["zg"]) < 0.003:
            goP("P3")
    elif P == "P3":
        th_t = S["theta_pre"]
        S["theta"] = min(th_t, S["theta"] + 1.0 * dt)
        xt = max(0.45, 0.3925 + hw_x(S["theta"]))
        xt = min(xt, S["fx"])
        tgt = np.array([xt, S["fy"], S["zg"]])
        pm.step(tgt, 0.3, 2.0)
        if S["theta"] >= th_t - 1e-6 and pm.dist(tgt) < 1e-4 and np.linalg.norm(tp - tgt) < 0.006:
            S["pour_ready"] = True
            goP("P3w")
    elif P == "P3w":
        if S["lid_clear"]:
            goP("P4")
    elif P == "P4":
        tgt = pivot(S["theta"])
        pm.step(tgt, 0.35, 2.5)
        if pm.dist(tgt) < 1e-4 and np.linalg.norm(tp - tgt) < 0.006:
            S["fl0"] = float(liq["flask_ml"])
            S["Pstart"] = t
            S["flow_started"] = False
            goP("P5")
    elif P == "P5":
        lost = S["fl0"] - float(liq["flask_ml"])
        flow = float(liq["flow_ml_s"])
        if lost > 0.3 or flow > 0.3:
            S["flow_started"] = True
        finish = False
        if not S["flow_started"]:
            if S["theta"] < S["theta_c"] - math.radians(1.5):
                rate = math.radians(35.0)
            else:
                rate = math.radians(2.5)
        else:
            pred = lost + 0.5 * flow
            if lost + 0.2 * flow >= 22.5:
                finish = True
                rate = 0.0
            elif pred >= 19.5 and flow > 0.3:
                rate = 0.0
            else:
                rate = math.radians(0.6)
        if t - S["Pstart"] > 4.0 or S["theta"] > S["theta_c"] + math.radians(14.0):
            finish = True
        if finish:
            S["theta_hold"] = S["theta"]
            goP("P6")
        else:
            S["theta"] += rate * dt
            pm.p = pivot(S["theta"])
            pm.v[:] = 0.0
    elif P == "P6":
        th_t = S["theta_pre"] - math.radians(8.0)
        if S["theta"] > th_t:
            S["theta"] = max(th_t, S["theta"] - 1.8 * dt)
            pm.p = pivot(S["theta"])
            pm.v[:] = 0.0
        else:
            tgt = np.array([S["fx"], S["fy"], S["zg"]])
            pm.step(tgt, 0.4, 3.0)
            if tp[0] >= 0.43:
                S["pour_clear"] = True
            if pm.dist(tgt) < 1e-4 and np.linalg.norm(tp - tgt) < 0.006:
                goP("P7a")
    elif P == "P7a":
        S["pour_clear"] = True
        if S["lid_released"] or el > 6.0:
            goP("P7b")
    elif P == "P7b":
        S["theta"] = max(0.0, S["theta"] - 1.0 * dt)
        if S["theta"] <= 0.0:
            goP("P7c")
    elif P == "P7c":
        tgt = np.array([S["fx"], S["fy"], S["gz0"] + 0.001])
        pm.step(tgt, 0.12, 1.0)
        if pm.dist(tgt) < 1e-4 and el > 0.3:
            goP("P7d")
    elif P == "P7d":
        S["pgrip"] = 0.035
        if el > 0.7:
            goP("P7e")
    elif P == "P7e":
        tgt = np.array([S["fx"], S["fy"] - 0.12, S["gz0"] + 0.001])
        pm.step(tgt, 0.15, 1.0)
        if pm.dist(tgt) < 1e-4:
            goP("Pdone")
    elif P == "Pdone":
        pass

    pquat = qmul(qtilt(S["theta"]), S["q0"])
    pquat = pquat / np.linalg.norm(pquat)

    # =========================================================== lid arm
    L = S["L"]
    lm = S["lm"]
    lel = t - S["Lt"]

    def goL(name):
        S["L"] = name
        S["Lt"] = t

    off = tl - lidp  # live tool-minus-lid offset
    zoff_grasp = 0.6 * S["skirt"]
    zlift = 0.028

    if L == "L0":
        tgt = np.array([S["lx"], S["ly"], S["lz"] + zoff_grasp])
        lm.step(tgt, 0.3, 2.0)
        if lm.dist(tgt) < 1e-4 and np.linalg.norm(tl - tgt) < 0.004:
            goL("L1")
    elif L == "L1":
        S["lgrip"] = S["cl"] - 0.004
        if (lel > 0.35 and la["opening"] < S["cl"] + 0.0012) or lel > 1.0:
            S["TG"] = tl.copy()
            S["off"] = off.copy()
            goL("L2")
    elif L == "L2":
        if S["pour_ready"] and lel > 0.2:
            S["T0"] = t
            goL("L3")
    elif L == "L3":
        TG = S["TG"]
        up = TG + np.array([0, 0, zlift])
        away = TG + np.array([0, 0.17, zlift])
        if lm.p[2] < TG[2] + 0.014 and lm.p[1] < TG[1] + 0.003:
            lm.step(up, 0.35, 4.0)
        else:
            lm.step(away, 0.5, 4.0)
        if lidp[1] >= S["ly"] + 0.10:
            S["lid_clear"] = True
        if lm.dist(away) < 1e-4 and np.linalg.norm(tl - away) < 0.006:
            goL("L4")
    elif L == "L4":
        S["lid_clear"] = True
        if S["pour_clear"]:
            goL("L5")
    elif L == "L5":
        TG = S["TG"]
        # slide back above the seat at lift height, correcting by observed lid-dish error
        err = np.array([S["dx"] - lidp[0], S["dy"] - lidp[1]])
        tgt = np.array([S["dx"] + S["off"][0], S["dy"] + S["off"][1], TG[2] + zlift])
        lm.step(tgt, 0.5, 4.0)
        if lm.dist(tgt) < 1e-4 and np.linalg.norm(tl - tgt) < 0.006:
            S["lcorr"] = np.zeros(2)
            S["zc"] = lm.p[2]
            goL("L6")
    elif L == "L6":
        # descend with xy feedback
        err = np.array([S["dx"] - lidp[0], S["dy"] - lidp[1]])
        S["lcorr"] = S["lcorr"] + 0.08 * err
        seat_tool_z = S["dz"] + S["seat_h"] + float(off[2])
        stage_z = seat_tool_z + 0.012
        if S["zc"] > stage_z:
            S["zc"] = max(stage_z, S["zc"] - 0.14 * dt)
        else:
            S["zc"] = max(seat_tool_z, S["zc"] - 0.06 * dt)
        lm.p = np.array([S["dx"] + S["off"][0] + S["lcorr"][0],
                         S["dy"] + S["off"][1] + S["lcorr"][1], S["zc"]])
        lm.v[:] = 0.0
        if S["zc"] <= seat_tool_z + 1e-6 and "zreach" not in S:
            S["zreach"] = t
        if lel > 3.5 or ("zreach" in S and (t - S["zreach"] > 0.25 or
                                              (obs["lid_seated"] and t - S["zreach"] > 0.08))):
            goL("L7")
    elif L == "L7":
        S["lgrip"] = 0.04
        if lel > 0.3:
            S["lid_released"] = True
        if lel > 0.6:
            S["up_tgt"] = lm.p + np.array([0, 0, 0.10])
            goL("L8")
    elif L == "L8":
        lm.step(S["up_tgt"], 0.2, 1.5)
        if lm.dist(S["up_tgt"]) < 1e-4:
            goL("Ldone")
    elif L == "Ldone":
        pass

    if S["L"] in ("L7", "L8", "Ldone"):
        S["lid_released"] = True

    # =========================================================== finish
    if S["P"] == "Pdone" and S["L"] == "Ldone":
        if S["done_t"] is None:
            S["done_t"] = t
        elif t - S["done_t"] > 1.0:
            return None

    return {
        "pour": {"pos": [float(v) for v in pm.p], "quat": [float(v) for v in pquat],
                 "grip": float(S["pgrip"])},
        "lid": {"pos": [float(v) for v in lm.p], "quat": [float(v) for v in S["lq"]],
                "grip": float(S["lgrip"])},
    }
