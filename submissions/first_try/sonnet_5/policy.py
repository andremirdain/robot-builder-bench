import math
import numpy as np

S = {}
DEG = math.pi / 180.0

# ---- tunables -------------------------------------------------------------
LIP_R = 0.017          # neck outer radius
PZ_MIN = 0.165         # pivot (grasp point) height while pouring / staging
STAGE_DX = 0.09        # staging distance of the lip from the pour position (+x)
STAGE_TH = 78 * DEG    # staging tilt
LID_LIFT = 0.02
LID_SLIDE = 0.17       # lid parked this far to +y
F_TARGET = 12.0        # mL/s wanted while pouring
STOP_ML = 22.0         # predicted final volume at which we stop pouring
OPEN_ABORT = 4.0       # s after opening: stop pouring regardless


def sm(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, s):
    return a + (b - a) * s


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def tilt_quat(theta):
    a = -theta  # rotation about world +Y; negative tips the flask axis toward -x
    return qmul(np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]), S["q0"])


def pivot(lip_x, y, theta):
    ell = S["ell"]
    x = lip_x + ell * math.sin(theta) + LIP_R * math.cos(theta)
    z = max(PZ_MIN, S["h"] * math.cos(theta) + 0.03 + S["fz0"])
    return np.array([x, y, z])


def reset(info):
    S.clear()
    S["pc"] = info["arms"]["pour"]["grip_at_contact_m"]
    S["lc"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    S["phase"] = "pre"


def init(obs):
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    S["q0"] = np.array(pa["tool_quat"], dtype=float)
    S["p_start"] = np.array(pa["tool_pos"], dtype=float)
    S["lq"] = np.array(la["tool_quat"], dtype=float)
    S["l_start"] = np.array(la["tool_pos"], dtype=float)
    fl = obs["objects"]["flask"]["pos"]
    dish = obs["objects"]["dish_base"]["pos"]
    lid = obs["objects"]["dish_lid"]["pos"]
    S["fz0"] = float(fl[2])
    S["h"] = float(pa["tool_pos"][2] - fl[2])       # grasp height on the neck
    S["ell"] = 0.18 - S["h"]                         # rim centre beyond the grasp point
    S["fx"], S["fy"] = float(fl[0]), float(fl[1])
    S["dx"], S["dy"] = float(dish[0]), float(dish[1])
    S["lid_seat"] = np.array(lid, dtype=float)
    # pour arm
    S["p_grasp"] = np.array([S["fx"], S["fy"], pa["tool_pos"][2]], dtype=float)
    S["lip_x"] = S["dx"] - 0.005
    S["stage_lip"] = S["lip_x"] + STAGE_DX
    S["p_lift"] = S["p_grasp"] + np.array([0, 0, 0.03])
    S["p_stage"] = pivot(S["stage_lip"], S["dy"], STAGE_TH)
    # lid arm
    S["l_down"] = np.array([lid[0], lid[1], lid[2] + 0.6 * S["skirt"]])
    S["l_up"] = S["l_down"] + np.array([0, 0, LID_LIFT])
    S["l_park"] = S["l_up"] + np.array([0, LID_SLIDE, 0])
    S["pg"] = S["pc"] - 0.004
    S["lg"] = S["lc"] - 0.004


def pour_pose_for(lip_x, theta, y=None):
    y = S["dy"] if y is None else y
    return pivot(lip_x, y, theta), tilt_quat(theta)


def act(obs):
    t = obs["t"]
    if "q0" not in S:
        init(obs)
    pa = obs["arms"]["pour"]
    la = obs["arms"]["lid"]
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    dish_ml = float(liq["dish_ml"])

    # ---------------- lid arm default (pre-open) ----------------
    lpos = S["l_start"]
    lgrip = 0.04
    # ---------------- pour arm default --------------------------
    ppos = S["p_start"]
    pquat = S["q0"]
    pgrip = 0.035

    ph = S["phase"]

    # ===== preparation: both arms grasp, flask carried to the staging pose =====
    T_LID_DOWN = 1.4
    if t < T_LID_DOWN:
        lpos = S["l_start"] + (S["l_down"] - S["l_start"]) * sm(t / 1.2)
        lgrip = 0.04
    elif t < 2.0:
        lpos, lgrip = S["l_down"], 0.04
    else:
        lpos, lgrip = S["l_down"], S["lg"]

    if t < 1.6:
        ppos = S["p_start"] + (S["p_grasp"] - S["p_start"]) * sm(t / 1.5)
        pgrip = 0.035
    elif t < 2.4:
        ppos, pgrip = S["p_grasp"], S["pg"]
    elif t < 3.0:
        ppos = S["p_grasp"] + (S["p_lift"] - S["p_grasp"]) * sm((t - 2.4) / 0.6)
        pgrip = S["pg"]
    elif t < 5.0:
        s = sm((t - 3.0) / 2.0)
        th = STAGE_TH * s
        lipx = lerp(S["p_grasp"][0] - S["ell"] * 0 - LIP_R * 0, 0, 0)  # unused
        # interpolate pivot linearly (x, y), z by formula-with-lift
        px = lerp(S["p_lift"][0], S["p_stage"][0], s)
        py = lerp(S["p_lift"][1], S["p_stage"][1], s)
        pz = max(lerp(S["p_lift"][2], PZ_MIN, s), S["h"] * math.cos(th) + 0.03 + S["fz0"])
        ppos = np.array([px, py, pz])
        pquat = tilt_quat(th)
        pgrip = S["pg"]
    else:
        ppos, pquat, pgrip = S["p_stage"], tilt_quat(STAGE_TH), S["pg"]

    if ph == "pre":
        if t >= 5.8:
            err = np.linalg.norm(np.array(pa["tool_pos"]) - S["p_stage"])
            if err < 0.012 or t > 9.0:
                S["phase"] = "open"
                S["t_o"] = t
                ph = "open"

    # ===== opening: lid lifts and parks; flask moves in; pour =====
    if ph in ("open", "retract", "lidback", "flaskback"):
        to = S["t_o"]
        tau = t - to
        # ---- lid trajectory (while out) ----
        if "t_back" not in S:
            if tau < 0.3:
                lpos = lerp(S["l_down"], S["l_up"], sm(tau / 0.3))
            elif tau < 0.8:
                lpos = lerp(S["l_up"], S["l_park"], sm((tau - 0.3) / 0.5))
            else:
                lpos = S["l_park"]
            lgrip = S["lg"]
        # ---- pour trajectory ----
        if "te" not in S:
            stage_p = S["p_stage"]
            if tau < 0.7:
                ppos, pquat = stage_p, tilt_quat(STAGE_TH)
                S["theta"] = STAGE_TH
            else:
                s = sm((tau - 0.7) / 0.45)
                th0, th1 = STAGE_TH, 86 * DEG
                th = lerp(th0, th1, s)
                lipx = lerp(S["stage_lip"], S["lip_x"], s)
                if tau >= 1.15:
                    # regulated pour
                    dt = 0.02
                    th = S["theta"] if "poured" in S else th1
                    if "poured" not in S:
                        S["poured"] = True
                        S["theta"] = th1
                        th = th1
                        S["flow_seen"] = False
                    if flow > 0.3:
                        S["flow_seen"] = True
                    if not S["flow_seen"]:
                        rate = 25 * DEG if th < 95 * DEG else 16 * DEG
                    else:
                        rate = max(-40 * DEG, min(12 * DEG, 0.04 * (F_TARGET - flow) * 1.0 * 180 / math.pi * DEG))
                        # gain: 2.5 deg/s per mL/s
                        rate = max(-40 * DEG, min(12 * DEG, 2.5 * DEG * (F_TARGET - flow)))
                    th = min(S["theta"] + rate * dt, 150 * DEG)
                    S["theta"] = th
                    lipx = S["lip_x"]
                    # stop conditions
                    if (dish_ml + 0.28 * flow >= STOP_ML) or (tau > OPEN_ABORT and True):
                        S["te"] = t
                        S["th_e"] = th
                ppos, pquat = pour_pose_for(lipx, th)
                S["lipx_now"] = lipx
        if "te" in S:
            te = S["te"]
            ta = t - te
            th_e = S["th_e"]
            lip_e = S["lip_x"]
            thr = lerp(th_e, STAGE_TH, sm(ta / 0.4))
            lipx = lerp(lip_e, S["stage_lip"], sm((ta - 0.12) / 0.4))
            if ta < 0.85:
                ppos, pquat = pour_pose_for(lipx, thr)
            else:
                # return the flask upright to its home spot
                tb = ta - 0.85
                dur = 1.7
                s = sm(tb / dur)
                th = STAGE_TH * (1 - s)
                px = lerp(S["p_stage"][0], S["p_lift"][0], s)
                py = lerp(S["p_stage"][1], S["p_lift"][1], s)
                pz = max(lerp(S["p_stage"][2], S["p_lift"][2], s), S["h"] * math.cos(th) + 0.03 + S["fz0"])
                if tb < dur:
                    ppos, pquat = np.array([px, py, pz]), tilt_quat(th)
                    pgrip = S["pg"]
                else:
                    tc = tb - dur
                    pquat = S["q0"]
                    if tc < 0.7:
                        ppos = lerp(S["p_lift"], S["p_grasp"], sm(tc / 0.7))
                        pgrip = S["pg"]
                    elif tc < 1.3:
                        ppos, pgrip = S["p_grasp"], S["pg"]
                    elif tc < 1.9:
                        ppos, pgrip = S["p_grasp"], 0.035
                    elif tc < 3.0:
                        ppos = lerp(S["p_grasp"], S["p_start"], sm((tc - 1.9) / 1.1))
                        pgrip = 0.035
                    else:
                        ppos, pgrip = S["p_start"], 0.035
                        S["pour_done"] = True
            pgrip = pgrip if ta >= 0.85 else S["pg"]

            # ---- lid return ----
            tl = ta - 0.15
            if tl >= 0:
                if "t_back" not in S:
                    S["t_back"] = t
                    S["off"] = np.array(obs["objects"]["dish_lid"]["pos"]) - np.array(la["tool_pos"])
                    S["l_over"] = np.array([S["lid_seat"][0], S["lid_seat"][1], 0.0]) - S["off"]
                    S["l_over"][2] = S["l_up"][2]
                    S["l_seat_tool"] = np.array([S["lid_seat"][0], S["lid_seat"][1], S["lid_seat"][2] - 0.0005]) - S["off"]
                    S["l_from"] = np.array(la["tool_pos"], dtype=float)
                tl = t - S["t_back"]
                if tl < 0.55:
                    lpos = lerp(S["l_from"], S["l_over"], sm(tl / 0.55))
                    lgrip = S["lg"]
                elif tl < 0.95:
                    lpos = lerp(S["l_over"], S["l_seat_tool"], sm((tl - 0.55) / 0.4))
                    lgrip = S["lg"]
                elif tl < 1.45:
                    lpos = S["l_seat_tool"]
                    lgrip = S["lg"] if (tl < 1.1) else 0.04
                    if tl >= 1.1 and "t_rel" not in S:
                        S["t_rel"] = t
                elif tl < 2.1:
                    lpos = lerp(S["l_seat_tool"], S["l_seat_tool"] + np.array([0, 0, 0.08]), sm((tl - 1.45) / 0.6))
                    lgrip = 0.04
                else:
                    lpos = S["l_seat_tool"] + np.array([0, 0, 0.08])
                    lgrip = 0.04
                    S["lid_done"] = True
            else:
                lpos = S["l_park"]
                lgrip = S["lg"]

    if S.get("pour_done") and S.get("lid_done") and t > S.get("t_o", 0) + 8:
        if "t_fin" not in S:
            S["t_fin"] = t
        if t > S["t_fin"] + 1.0:
            return None

    return {"pour": {"pos": [float(v) for v in ppos], "quat": [float(v) for v in pquat], "grip": float(pgrip)},
            "lid": {"pos": [float(v) for v in lpos], "quat": [float(v) for v in S["lq"]], "grip": float(lgrip)}}
