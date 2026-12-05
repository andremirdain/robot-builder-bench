"""Pour one agar plate: pour arm tips the flask over the dish while the lid arm holds the lid aside.

Plan (all positions read from the observation, all hand-offs gated on observed state):
  1. pour arm grips the flask neck, lifts it, pre-tilts it to 80 deg and parks it beside the dish
     (+X side); the lid arm grips the lid meanwhile.
  2. lid arm lifts the lid 2 cm and carries it 14.5 cm towards +Y (its own side).
  3. once the lid hand is clear, the flask lip is brought over the dish, the tilt is ramped until
     agar flows, then a flow controller holds ~20 mL/s.
  4. when (poured - spilled) + expected tail reaches the target, the flask is untipped and backed off.
  5. lid comes back, is aligned on the base using the measured lid/base offset, lowered, released.
  6. flask goes back to its spot, untipped, set down and released.
"""

import math
import numpy as np

S = {}

DT = 0.02
TILT_STAGE = 80.0      # deg, parked tilt (model: flow starts near 89 deg)
TILT_APPROACH = 83.0   # deg, tilt reached at the end of the approach
TILT_UNTIP = 72.0      # deg, tilt after the pour
TILT_MAX = 112.0
RAMP_RATE = 25.0       # deg/s while looking for the flow onset
FLOW_ON = 0.3          # mL/s
FLOW_TARGET = 25.0     # mL/s
V_TARGET = 23.8        # mL wanted in the dish
RESUME_BELOW = 21.0    # mL: pour again if the dish ended up below this
OPEN_ABORT = 3.2       # s of open time at which the pour is stopped no matter what
POUR_Z = 0.15          # tool height while pouring
STAGE_DX = 0.105       # tool x offset from dish while parked
RETREAT_DX = 0.12
LID_OUT_DY = 0.145
LID_OUT_DZ = 0.02
LID_HOVER_DZ = 0.012
RIM_R = 0.0161


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x * x * x


def glide(a, b, t, T):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return a + (b - a) * smooth(t / T)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def tilt_quat(theta_deg):
    """Pour tool orientation tipped by theta about world Y so the flask top goes towards -X."""
    h = math.radians(-theta_deg) / 2.0
    qy = np.array([math.cos(h), 0.0, math.sin(h), 0.0])
    return qmul(qy, S["q0"])


def lip_offset(theta_deg):
    """Lowest rim point minus tool point, for a flask tipped by theta towards -X."""
    t = math.radians(theta_deg)
    a = S["axial"]
    return np.array([-a * math.sin(t) - RIM_R * math.cos(t), 0.0, a * math.cos(t) - RIM_R * math.sin(t)])


def obs_tilt(obs):
    up = obs["objects"]["flask"]["up"]
    return math.degrees(math.atan2(-up[0], up[2]))


def reset(info):
    S.clear()
    S["contact_pour"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["contact_lid"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["flask_h"] = info["labware"]["flask"]["height_m"]
    S["flame_r"] = info["numbers"]["flame_radius_m"]


def init(obs):
    S["init"] = True
    S["open_time"] = 0.0
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    o = obs["objects"]
    S["q0"] = np.array(pa["tool_quat"], float)
    S["p_start"] = np.array(pa["tool_pos"], float)
    S["lq"] = np.array(la["tool_quat"], float)
    S["l_start"] = np.array(la["tool_pos"], float)
    S["flask0"] = np.array(o["flask"]["pos"], float)
    S["dish"] = np.array(o["dish_base"]["pos"], float)
    S["lid0"] = np.array(o["dish_lid"]["pos"], float)
    S["lid_rel0"] = S["lid0"] - S["dish"]
    S["flame"] = np.array(o["flame"], float)
    lid = S["lid0"]
    S["G"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["grasp"] = np.array([S["flask0"][0], S["flask0"][1], S["p_start"][2]])
    S["axial"] = S["flask_h"] - (S["p_start"][2] - S["flask0"][2])
    # pouring lip target: a little +X of the dish centre (stream may carry towards -X), well inside the flame radius
    d, f = S["dish"], S["flame"]
    lx = d[0] + 0.012
    dy = d[1] - f[1]
    max_dx = math.sqrt(max(0.0, (S["flame_r"] - 0.010) ** 2 - dy * dy))
    lx = min(lx, f[0] + max_dx)
    S["lip_target"] = np.array([lx, d[1], 0.0])
    S["stage"] = np.array([d[0] + STAGE_DX, d[1], POUR_Z])
    S["retreat"] = np.array([d[0] + RETREAT_DX, d[1], POUR_Z])
    S["P"] = "approach"
    S["Pt0"] = 0.0
    S["L"] = "descend"
    S["Lt0"] = 0.0
    S["theta"] = 0.0
    S["lag"] = 0.08
    S["log"] = []


def setP(name, t):
    S["P"] = name
    S["Pt0"] = t


def setL(name, t):
    S["L"] = name
    S["Lt0"] = t


def pour_tool_for_lip(lip_xy, theta):
    off = lip_offset(theta)
    return np.array([lip_xy[0] - off[0], lip_xy[1] - off[1], POUR_Z])


# ----------------------------------------------------------------------------------------- pour arm
def pour_step(obs, t):
    P = S["P"]
    tp = t - S["Pt0"]
    pa = obs["arms"]["pour"]
    liq = obs["liquid"]
    gclose = max(0.0, S["contact_pour"] - 0.004)
    grip = gclose

    if P == "approach":
        pos = glide(S["p_start"], S["grasp"], tp, 1.0)
        grip = 0.035
        if tp >= 1.3:
            setP("close", t)
        return pos, S["q0"], grip

    if P == "close":
        grip = 0.035 + (gclose - 0.035) * smooth(tp / 0.4)
        if tp >= 0.7:
            fl = np.array(obs["objects"]["flask"]["pos"], float)
            tool = np.array(pa["tool_pos"], float)
            S["axial"] = S["flask_h"] - (tool[2] - fl[2])
            S["grip_off"] = tool - fl
            S["lift0"] = S["grasp"].copy()
            setP("lift", t)
        return S["grasp"], S["q0"], grip

    if P == "lift":
        top = np.array([S["grasp"][0] + 0.015, S["grasp"][1], 0.20])  # a little away from the lid hand
        pos = glide(S["lift0"], top, tp, 0.8)
        if tp >= 0.9:
            S["top"] = top
            setP("pretilt", t)
        return pos, S["q0"], grip

    if P == "pretilt":
        th = TILT_STAGE * smooth(tp / 1.5)
        S["theta"] = th
        if tp >= 1.6:
            setP("tostage", t)
        return S["top"], tilt_quat(th), grip

    if P == "tostage":
        pos = glide(S["top"], S["stage"], tp, 1.2)
        S["theta"] = TILT_STAGE
        if tp >= 1.3:
            setP("staged", t)
        return pos, tilt_quat(TILT_STAGE), grip

    if P == "staged":
        err = np.linalg.norm(np.array(pa["tool_pos"]) - S["stage"])
        if tp >= 0.3 and (err < 0.006 or tp > 2.0):
            S["ready"] = True
        lid_y = obs["objects"]["dish_lid"]["pos"][1]
        if S["L"] == "out_going" or S["L"] == "out":
            if lid_y - S["dish"][1] >= 0.09:
                S["lip_stage"] = S["stage"] + lip_offset(TILT_STAGE)
                S["flask_ml0"] = liq["flask_ml"]
                setP("move_in", t)
        return S["stage"], tilt_quat(TILT_STAGE), grip

    if P == "move_in":
        T = 0.45
        s = smooth(tp / T)
        th = TILT_STAGE + (TILT_APPROACH - TILT_STAGE) * smooth((tp - 0.2) / 0.25)
        lip = S["lip_stage"] + (S["lip_target"] - S["lip_stage"]) * s
        S["theta"] = th
        pos = pour_tool_for_lip(lip, th)
        if liq["flow_ml_s"] > FLOW_ON and tp > 0.3:
            start_control(obs, t)
        elif tp >= T + 0.06:
            S["ramp_th0"] = th
            setP("ramp", t)
        return pos, tilt_quat(th), grip

    if P == "ramp":
        rate = S.get("ramp_rate", RAMP_RATE)
        th = min(TILT_MAX, S["theta"] + rate * DT)
        S["theta"] = th
        if tp > 0.16 and rate > 0:
            lag = (th - obs_tilt(obs)) / rate
            S["lag"] = 0.7 * S["lag"] + 0.3 * min(0.25, max(0.02, lag))
        if liq["flow_ml_s"] > FLOW_ON:
            start_control(obs, t)
        elif pour_should_stop(obs):
            setP("untip", t)
        return pour_tool_for_lip(S["lip_target"], th), tilt_quat(th), grip

    if P == "control":
        F = liq["flow_ml_s"]
        rate = min(8.0, max(-15.0, 0.25 * (FLOW_TARGET - F)))
        S["theta"] = min(TILT_MAX, max(TILT_STAGE, S["theta"] + rate * DT))
        th = S["theta"]
        if pour_should_stop(obs):
            setP("untip", t)
        return pour_tool_for_lip(S["lip_target"], th), tilt_quat(th), grip

    if P == "untip":
        # stop the flow: back off to a few degrees below the observed onset tilt, lip kept in place
        th_off = min(S.get("theta_on", TILT_UNTIP + 5.0) - 5.0, S["theta"])
        th_off = max(TILT_UNTIP, th_off)
        S["theta"] = max(th_off, S["theta"] - 200.0 * DT)
        pos = pour_tool_for_lip(S["lip_target"], S["theta"])
        if S["theta"] <= th_off + 1e-6 and tp > 0.1 and (liq["flow_ml_s"] < 0.2 or tp > 0.4):
            landed = S["flask_ml0"] - liq["flask_ml"] - liq["spilled_ml"]
            if (landed < RESUME_BELOW and S["open_time"] < OPEN_ABORT - 0.6
                    and S.get("resumes", 0) < 3):
                S["resumes"] = S.get("resumes", 0) + 1
                S["ramp_rate"] = 15.0
                setP("ramp", t)
            else:
                S["ret0"] = pos.copy()
                S["ret_th0"] = S["theta"]
                setP("retreat", t)
        return pos, tilt_quat(S["theta"]), grip

    if P == "retreat":
        pos = glide(S["ret0"], S["retreat"], tp, 0.35)
        th = S["ret_th0"] + (TILT_UNTIP - S["ret_th0"]) * smooth(tp / 0.25)
        S["theta"] = th
        if S.get("lid_released") and tp > 0.5:
            S["home_from"] = np.array(S["retreat"])
            setP("go_home", t)
        return pos, tilt_quat(th), grip

    if P == "go_home":
        top = np.array([S["flask0"][0] + S["grip_off"][0], S["flask0"][1] + S["grip_off"][1], 0.20])
        S["top2"] = top
        pos = glide(S["home_from"], top, tp, 1.0)
        if tp >= 1.1:
            setP("untilt", t)
        return pos, tilt_quat(TILT_UNTIP), grip

    if P == "untilt":
        th = TILT_UNTIP * (1.0 - smooth(tp / 1.3))
        if tp >= 1.5:
            fl = np.array(obs["objects"]["flask"]["pos"], float)
            tool = np.array(pa["tool_pos"], float)
            # tool height that puts the flask foot 1 cm above where it started
            S["place_hi"] = np.array([S["top2"][0], S["top2"][1],
                                      tool[2] - fl[2] + S["flask0"][2] + 0.010])
            setP("lower", t)
        return S["top2"], S["q0"], grip

    if P == "lower":
        pos = glide(S["top2"], S["place_hi"], tp, 0.8)
        if tp >= 1.0:
            fl = np.array(obs["objects"]["flask"]["pos"], float)
            tool = np.array(pa["tool_pos"], float)
            S["place"] = np.array([S["place_hi"][0], S["place_hi"][1],
                                   tool[2] - fl[2] + S["flask0"][2] + 0.0015])
            setP("set_down", t)
        return pos, S["q0"], grip

    if P == "set_down":
        pos = glide(S["place_hi"], S["place"], tp, 0.6)
        if tp >= 0.8:
            setP("release", t)
        return pos, S["q0"], grip

    if P == "release":
        grip = gclose + (0.035 - gclose) * smooth(tp / 0.4)
        if tp >= 0.6:
            S["away"] = S["place"] + np.array([0.0, -0.10, 0.0])
            setP("away", t)
        return S["place"], S["q0"], grip

    if P == "away":
        pos = glide(S["place"], S["away"], tp, 0.8)
        if tp >= 1.0:
            S["pour_done"] = True
        return pos, S["q0"], 0.035

    return None


def start_control(obs, t):
    """Flow has started: freeze the tilt where the flask actually is, so the IK lag adds no overshoot."""
    th_obs = obs_tilt(obs)
    S["theta_on"] = th_obs
    S["theta"] = min(S["theta"], th_obs + 0.5)
    setP("control", t)


def pour_should_stop(obs):
    liq = obs["liquid"]
    poured = S["flask_ml0"] - liq["flask_ml"]
    landed_or_flying = poured - liq["spilled_ml"]
    tail = min(liq["flow_ml_s"], 35.0) * (S["lag"] + 0.04)
    if landed_or_flying + tail >= V_TARGET:
        return True
    if S["open_time"] >= OPEN_ABORT:
        return True
    return False


# ------------------------------------------------------------------------------------------ lid arm
def lid_step(obs, t):
    L = S["L"]
    tl = t - S["Lt0"]
    gclose = S["contact_lid"] - 0.004
    G = S["G"]
    o = obs["objects"]

    if L == "descend":
        pos = glide(S["l_start"], G, tl, 1.2)
        grip = 0.04
        if tl >= 1.35:
            setL("close", t)
        return pos, grip

    if L == "close":
        grip = 0.04 + (gclose - 0.04) * smooth(tl / 0.3)
        if tl >= 0.5:
            setL("hold", t)
        return G, grip

    if L == "hold":
        if S.get("ready") and S["P"] == "staged":
            S["l_hold"] = np.array(obs["arms"]["lid"]["tool_pos"], float)
            setL("out_going", t)
        return G, gclose

    if L == "out_going":
        z = G[2] + LID_OUT_DZ * smooth(tl / 0.2)
        y = G[1] + LID_OUT_DY * smooth((tl - 0.12) / 0.4)
        pos = np.array([G[0], y, z])
        if tl >= 0.55:
            setL("out", t)
        return pos, gclose

    if L == "out":
        out = G + np.array([0.0, LID_OUT_DY, LID_OUT_DZ])
        if S["P"] in ("retreat",) and obs["arms"]["pour"]["tool_pos"][0] >= S["dish"][0] + 0.08:
            setL("back", t)
        return out, gclose

    if L == "back":
        out = G + np.array([0.0, LID_OUT_DY, LID_OUT_DZ])
        hover = G + np.array([0.0, 0.0, LID_HOVER_DZ])
        T = 0.45
        pos = glide(out, hover, tl, T)
        if tl > 0.3:
            # steer the lid onto the base using the measured hand-to-lid offset
            corr = aligned_hand_target(obs, hover[2])
            w = smooth((tl - 0.3) / 0.15)
            pos = pos * (1 - w) + corr * w
        if tl >= T:
            setL("align", t)
        return pos, gclose

    if L == "align":
        tgt = aligned_hand_target(obs, G[2] + LID_HOVER_DZ)
        lid = np.array(o["dish_lid"]["pos"], float)
        base = np.array(o["dish_base"]["pos"], float)
        err = np.linalg.norm((lid - base - S["lid_rel0"])[:2])
        if (err < 0.0015 and tl > 0.04) or tl > 0.3:
            S["align_from"] = tgt
            tool = np.array(obs["arms"]["lid"]["tool_pos"], float)
            seat = base + S["lid_rel0"]
            down = tgt.copy()
            down[2] = seat[2] - (lid[2] - tool[2]) - 0.0005  # frozen: lid seat height minus hand-to-lid offset
            down[2] = min(G[2] + 0.004, max(G[2], down[2]))  # never lower than the grasp height (bench)
            S["lower_to"] = down
            setL("lower", t)
        return tgt, gclose

    if L == "lower":
        pos = glide(S["align_from"], S["lower_to"], tl, 0.18)
        if (obs["lid_seated"] and tl > 0.2) or tl > 0.6:
            S["seat_pos"] = pos
            setL("seated", t)
        return pos, gclose

    if L == "seated":
        grip = gclose + (0.04 - gclose) * smooth((tl - 0.1) / 0.2)
        if tl >= 0.4:
            S["rise_from"] = S["seat_pos"]
            setL("rise", t)
        return S["seat_pos"], grip

    if L == "rise":
        up = S["rise_from"] + np.array([0.0, 0.0, 0.10])
        pos = glide(S["rise_from"], up, tl, 0.7)
        if tl >= 0.3:
            S["lid_released"] = True
        if tl >= 0.8:
            S["lid_done"] = True
        return pos, 0.04

    return None


def aligned_hand_target(obs, z):
    o = obs["objects"]
    lid = np.array(o["dish_lid"]["pos"], float)
    base = np.array(o["dish_base"]["pos"], float)
    tool = np.array(obs["arms"]["lid"]["tool_pos"], float)
    want_lid = base + S["lid_rel0"]
    h = lid - tool
    tgt = want_lid - h
    return np.array([tgt[0], tgt[1], z])


# ---------------------------------------------------------------------------------------------- act
def act(obs):
    t = float(obs["t"])
    if "init" not in S:
        init(obs)
    if not obs["lid_seated"]:
        S["open_time"] += DT

    out = {}
    pr = pour_step(obs, t)
    if pr is not None:
        pos, quat, grip = pr
        out["pour"] = {"pos": [float(v) for v in pos], "quat": [float(v) for v in quat], "grip": float(grip)}
    lr = lid_step(obs, t)
    if lr is not None:
        pos, grip = lr
        out["lid"] = {"pos": [float(v) for v in pos], "quat": [float(v) for v in S["lq"]], "grip": float(grip)}

    if S.get("pour_done") and S.get("lid_done"):
        return None
    return out
