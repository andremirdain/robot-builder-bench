import math
import numpy as np

S = {}
VERBOSE = False


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qy(angle):
    return np.array([math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0])


def ease(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def lerp(a, b, x):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * ease(x)


def log(*a):
    if VERBOSE:
        print(*a)


D = math.radians
# parameters
H_RIM = 0.180
R_NECK = 0.017
R_BASE = 0.0525
Z_LIP = 0.105
LIP_X_OFF = 0.007       # lip target relative to dish centre in x (toward the flask)
WAIT_X_OFF = 0.05       # wait lip x relative to the pour lip
TH_WAIT = D(82)
TH_APPROACH = D(87.5)
CREEP = D(16)           # deg/s max tilt rate while searching / increasing
FLOW_T = 15.0           # ml/s target flow
KP = D(1.0)            # rad/s per (ml/s) error
TARGET_ML = 22.0        # agar leaving the flask
LID_UP = 0.02
LID_PARK_Y = 0.15
LID_PARK_DZ = 0.03
RET_UP = 0.012


def reset(info):
    S.clear()
    S["info"] = info
    S["dt"] = info["control_dt_s"]
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["pour_contact"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]


def axis(th):
    return np.array([-math.sin(th), 0.0, math.cos(th)])


def tool_for_lip(lip, th):
    """tool position so that the lowest rim point is at lip with tilt th toward -X"""
    a = axis(th)
    n = np.array([-math.cos(th), 0.0, -math.sin(th)])
    return np.asarray(lip, float) - (H_RIM - S["hg"]) * a - R_NECK * n


def lip_for_tool(g, th):
    a = axis(th)
    n = np.array([-math.cos(th), 0.0, -math.sin(th)])
    return np.asarray(g, float) + (H_RIM - S["hg"]) * a + R_NECK * n


def safe(g, th, minz=0.02):
    """raise the tool so that the flask base stays above minz"""
    foot = np.asarray(g, float) - S["hg"] * axis(th)
    low = foot[2] - R_BASE * abs(math.sin(th))
    if low < minz:
        g = np.asarray(g, float) + [0, 0, minz - low]
    return g


def init(obs):
    P = obs["arms"]["pour"]
    L = obs["arms"]["lid"]
    O = obs["objects"]
    S["p_quat0"] = np.array(P["tool_quat"])
    S["p_start"] = np.array(P["tool_pos"])
    S["l_quat0"] = np.array(L["tool_quat"])
    S["l_start"] = np.array(L["tool_pos"])
    fl = np.array(O["flask"]["pos"])
    S["flask0"] = fl
    S["hg"] = S["p_start"][2] - fl[2]
    S["grasp"] = np.array([fl[0], fl[1], S["p_start"][2]])
    lid = np.array(O["dish_lid"]["pos"])
    base = np.array(O["dish_base"]["pos"])
    S["l_down"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["lid_rel"] = S["l_down"] - base
    S["dish"] = base
    S["flask_ml0"] = obs["liquid"]["flask_ml"]
    S["phase"] = "start"
    S["pt"] = 0.0
    S["th"] = 0.0
    dish = base
    S["lip_pour"] = np.array([dish[0] + LIP_X_OFF, dish[1], Z_LIP])
    S["lip_wait"] = S["lip_pour"] + [WAIT_X_OFF, 0, 0]
    S["l_up"] = S["l_down"] + [0, 0, LID_UP]
    S["l_park"] = S["l_down"] + [0, LID_PARK_Y, LID_UP + LID_PARK_DZ]
    S["lift"] = S["grasp"] + [0, 0, 0.07]
    S["prev"] = dict(obs["liquid"])
    log("hg", S["hg"], "flask_ml0", S["flask_ml0"], "dish", base, "flask", fl)


def lid_target(obs, dz):
    base = np.array(obs["objects"]["dish_base"]["pos"])
    return base + S["lid_rel"] + [0, 0, dz]


def set_phase(name, t):
    S["phase"] = name
    S["pt"] = t
    log(f"t={t:.2f} phase {name}")


def pour_cmd(lip, th):
    g = safe(tool_for_lip(lip, th), th)
    return g, qmul(qy(-th), S["p_quat0"])


def act(obs):
    t = obs["t"]
    if "phase" not in S:
        init(obs)
    ph = S["phase"]
    tp = t - S["pt"]
    pc = S["pour_contact"] - 0.006
    lc = S["lid_contact"] - 0.004
    liq = obs["liquid"]
    poured = S["flask_ml0"] - liq["flask_ml"]
    flow = liq["flow_ml_s"]
    pq = S["p_quat0"]
    pp = S["p_start"]
    pg = 0.035
    lp = S["l_start"]
    lg = 0.04
    lq = S["l_quat0"]

    if ph in ("pour", "stop", "retract") and VERBOSE:
        pv = S["prev"]
        dd = liq["dish_ml"] - pv["dish_ml"]
        ds = liq["spilled_ml"] - pv["spilled_ml"]
        if dd + ds > 0.01 and int(round(t * 50)) % 5 == 0:
            log(f"  t={t:.2f} th={math.degrees(S['th']):.2f} flow={flow:.2f} poured={poured:.2f} d_dish={dd:.3f} d_spill={ds:.3f} dish={liq['dish_ml']:.2f} spill={liq['spilled_ml']:.2f}")
    S["prev"] = dict(liq)

    if ph == "start":
        pp = lerp(S["p_start"], S["grasp"], tp / 1.0)
        lp = lerp(S["l_start"], S["l_down"], tp / 1.2)
        if tp > 1.3:
            set_phase("close", t)
    elif ph == "close":
        pp, pg = S["grasp"], pc
        lp, lg = S["l_down"], lc
        if tp > 0.5:
            set_phase("lift", t)
    elif ph == "lift":
        pg = pc
        lp, lg = S["l_down"], lc
        pp = lerp(S["grasp"], S["lift"], tp / 0.6)
        if tp > 0.65:
            S["lip_from"] = lip_for_tool(S["lift"], 0.0)
            set_phase("to_wait", t)
    elif ph == "to_wait":
        lp, lg, pg = S["l_down"], lc, pc
        x = tp / 2.2
        th = TH_WAIT * ease(x)
        S["th"] = th
        lip = lerp(S["lip_from"], S["lip_wait"], x)
        pp, pq = pour_cmd(lip, th)
        if tp > 2.6:
            set_phase("open", t)
    elif ph == "open":
        pg, lg = pc, lc
        if tp < 0.15:
            lp = lerp(S["l_down"], S["l_up"], tp / 0.15)
        else:
            lp = lerp(S["l_up"], S["l_park"], (tp - 0.15) / 0.45)
        x = (tp - 0.4) / 0.3
        lip = lerp(S["lip_wait"], S["lip_pour"], x)
        th = TH_WAIT + (TH_APPROACH - TH_WAIT) * ease(x)
        S["th"] = th
        pp, pq = pour_cmd(lip, th)
        if tp >= 0.7:
            set_phase("pour", t)
    elif ph == "pour":
        pg, lg, lp = pc, lc, S["l_park"]
        rate = KP * (FLOW_T - flow)
        rate = max(-D(25), min(CREEP, rate))
        S["th"] += rate * S["dt"]
        pp, pq = pour_cmd(S["lip_pour"], S["th"])
        if poured >= TARGET_ML - flow * 0.1 or tp > 4.0:
            S["th_stop"] = S["th"]
            set_phase("stop", t)
    elif ph == "stop":
        pg, lg = pc, lc
        th = S["th_stop"] - D(16) * ease(tp / 0.25)
        S["th"] = th
        lip = lerp(S["lip_pour"], S["lip_wait"], tp / 0.35)
        pp, pq = pour_cmd(lip, th)
        S["ret_th"], S["ret_lip"] = th, lip
        ret = lid_target(obs, RET_UP)
        lp = lerp(S["l_park"], ret, (tp - 0.2) / 0.45)
        lid = np.array(obs["objects"]["dish_lid"]["pos"])
        tool = np.array(obs["arms"]["lid"]["tool_pos"])
        corr = np.array([tool[0] - lid[0], tool[1] - lid[1], 0.0])
        S["corr"] = 0.8 * S.get("corr", corr) + 0.2 * corr
        lp = lp + S["corr"]
        err = np.linalg.norm(lid[:2] - lid_target(obs, 0)[:2])
        if "desc" not in S and flow < 1e-3 and ((tp > 0.6 and err < 0.0015) or tp > 1.4):
            S["desc"] = t
            log(f"t={t:.2f} lid descending, err={err*1000:.2f}mm")
        if "desc" in S:
            lp = lerp(ret, lid_target(obs, 0.0005), (t - S["desc"]) / 0.12) + S["corr"]
            if t - S["desc"] > 0.2:
                S["lfix"] = lp
                set_phase("release_lid", t)
    elif ph == "release_lid":
        lp = S["lfix"]
        lg = lc if tp < 0.3 else 0.04
        if tp > 0.5:
            lp = lerp(lp, S["l_start"], (tp - 0.5) / 0.8)
        pg = pc
        x = tp / 2.2
        th = S["ret_th"] * (1 - ease(x))
        S["th"] = th
        lip = lerp(S["ret_lip"], lip_for_tool(S["grasp"] + [0, 0, 0.03], 0.0), x)
        pp, pq = pour_cmd(lip, th)
        if tp > 2.5:
            set_phase("place", t)
    elif ph == "place":
        lp = S["l_start"]
        above = S["grasp"] + [0, 0, 0.03]
        pp = lerp(above, S["grasp"] + [0, 0, 0.002], tp / 0.7)
        pg = pc if tp < 0.9 else 0.035
        if tp > 1.2:
            pp = lerp(S["grasp"] + [0, 0, 0.002], S["p_start"] + [0, 0, 0.002], (tp - 1.2) / 0.8)
        if tp > 2.3:
            set_phase("done", t)
    elif ph == "done":
        log("final liquid", liq, "seated", obs["lid_seated"])
        return None
    return {"pour": {"pos": [float(v) for v in pp], "quat": [float(v) for v in pq], "grip": float(pg)},
            "lid": {"pos": [float(v) for v in lp], "quat": [float(v) for v in lq], "grip": float(lg)}}
