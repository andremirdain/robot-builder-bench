"""Pour one agar plate.

Plan
 1. Grip the flask by the neck, lift it, carry it to a calibration spot beside the dish (lip ~8 cm
    from the flame, over bare bench, lid still closed, lid hand parked out of the way).
 2. Tilt slowly until agar just starts to flow; record that tilt (theta_on), tilt back at once.
    This costs a dribble of well under 1-2 mL of spill and removes the main unknown (where the
    flask starts to pour), which matters because ~19 mL leaves per extra degree of tilt.
 3. Park the flask just beyond the dish (+X), tilted 20 deg short of pouring. Lid hand grips lid.
 4. Open: lid goes up and to +Y; flask lip swings in over the dish, tilts to theta_on and a flow
    controller pours ~22.5 mL (cut-off on the volume that has left the flask); tilt back,
    flask retreats, lid goes back on. Open time ~4 s.
 5. Release lid, carry flask back to its place, set it down, release.
"""

import math
import numpy as np

S = {}

# retained volume (mL) vs tilt (deg) for a frustum+neck model of the flask, 90..118 deg
_TH = np.arange(90.0, 118.1, 1.0)
_VR = np.array([425.7, 407.8, 389.7, 370.9, 352.0, 332.4, 312.8, 293.0, 273.1, 253.3, 233.5,
                213.7, 194.1, 174.8, 155.9, 137.5, 119.7, 102.8, 86.6, 71.9, 58.8, 48.7, 41.6,
                36.3, 32.4, 29.3, 26.8, 24.7, 23.0])

R_IN = 0.0152      # neck inner radius
H_F = 0.18         # flask height
LIP_Z = 0.13       # lip height while pouring / calibrating
TARGET_ML = 23.3
Q_STAR = 15.0      # mL/s target flow
OPEN_DEADLINE = 3.2  # s after open start: cut the pour no matter what


def theta_model(v):
    """tilt (deg) at which the model flask retains v mL"""
    return float(np.interp(-v, -_VR, _TH))


def slope_model(th):
    i = int(np.clip(np.searchsorted(_TH, th) - 1, 0, len(_TH) - 2))
    return float(_VR[i] - _VR[i + 1])


def q2m(q):
    w, x, y, z = [float(a) for a in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def m2q(R):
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
    return q / np.linalg.norm(q)


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ss(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, s):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * s


def lip_offset(th_deg):
    """vector from flask origin (centre of underside) to the lip, flask tilted th toward -X"""
    t = math.radians(th_deg)
    up = np.array([-math.sin(t), 0.0, math.cos(t)])
    n = -np.array([math.cos(t), 0.0, math.sin(t)])
    return H_F * up + R_IN * n


def measured_tilt(obs):
    up = np.asarray(obs["objects"]["flask"]["up"], float)
    return math.degrees(math.atan2(-up[0], up[2]))


def measured_lip(obs):
    p = np.asarray(obs["objects"]["flask"]["pos"], float)
    return p + lip_offset(measured_tilt(obs))


def reset(info):
    S.clear()
    S["dt"] = info["control_dt_s"]
    S["lid_contact"] = info["arms"]["lid"]["grip_at_contact_m"]
    S["skirt"] = info["labware"]["dish"]["lid_height_m"]
    lab = info["labware"].get("flask", {})
    global R_IN, H_F
    R_IN = float(lab.get("neck_inner_radius_m", R_IN))
    H_F = float(lab.get("height_m", H_F))


def pour_cmd(lip, th):
    """tool pose that puts the flask lip at `lip` with tilt th (deg, toward -X)"""
    thc = th + S["Ith"]
    Rfd = roty(-math.radians(thc)) @ S["Rz0"]
    Rtd = Rfd @ S["M"].T
    pfd = np.asarray(lip, float) + S["Ipos"] - lip_offset(thc)
    ptd = pfd - Rtd @ S["d"]
    return ptd, m2q(Rtd)


def phase(name, t):
    S["ph"] = name
    S["t_ph"] = t


def act(obs):
    t = float(obs["t"])
    dt = S.get("dt", 0.02)
    po = obs["arms"]["pour"]
    lo = obs["arms"]["lid"]
    liq = obs["liquid"]
    flow = float(liq["flow_ml_s"])
    fml = float(liq["flask_ml"])

    if "ph" not in S:
        S["pq0"] = np.asarray(po["tool_quat"], float)
        S["pp0"] = np.asarray(po["tool_pos"], float)
        S["lq0"] = np.asarray(lo["tool_quat"], float)
        S["lp0"] = np.asarray(lo["tool_pos"], float)
        S["flask0"] = np.asarray(obs["objects"]["flask"]["pos"], float)
        S["lid_seat"] = np.asarray(obs["objects"]["dish_lid"]["pos"], float)
        S["base0"] = np.asarray(obs["objects"]["dish_base"]["pos"], float)
        S["flame"] = np.asarray(obs["objects"]["flame"], float)
        S["grasp_tool"] = np.array([S["flask0"][0], S["flask0"][1], S["pp0"][2]])
        S["Ith"] = 0.0
        S["Ipos"] = np.zeros(3)
        S["theta_est"] = theta_model(fml)
        S["lid_ph"] = "park"
        S["lid_t"] = 0.0
        S["calibrated"] = False
        S["done"] = False
        S["pour_grip"] = 0.035
        S["lid_grip"] = 0.04
        phase("approach", 0.0)
        print("theta_est %.2f deg for %.1f mL" % (S["theta_est"], fml))

    ph = S["ph"]
    tp = t - S["t_ph"]
    dish = np.asarray(obs["objects"]["dish_base"]["pos"], float)
    lid_seat_now = dish + (S["lid_seat"] - S["base0"])
    lid_grasp_tool = np.array([lid_seat_now[0], lid_seat_now[1],
                               lid_seat_now[2] + 0.65 * S["skirt"]])
    C = np.array([S["flame"][0] + 0.028, dish[1] - 0.075, LIP_Z])   # calibration lip spot
    STG = np.array([dish[0] + 0.115, dish[1], LIP_Z])                # staging lip spot
    POUR = np.array([dish[0] + 0.005, dish[1], LIP_Z])               # pouring lip spot

    pour_pos, pour_quat = None, None
    integrate = False
    th_meas = None

    # ------------------------------------------------------------------ pour arm
    if ph == "approach":
        pour_pos = lerp(S["pp0"], S["grasp_tool"], ss(tp / 1.2))
        pour_quat = S["pq0"]
        if tp >= 1.3:
            phase("close", t)
    elif ph == "close":
        pour_pos, pour_quat = S["grasp_tool"], S["pq0"]
        S["pour_grip"] = 0.003
        if tp >= 0.5:
            phase("lift0", t)
    elif ph == "lift0":
        pour_pos = S["grasp_tool"] + np.array([0, 0, 0.012]) * ss(tp / 0.4)
        pour_quat = S["pq0"]
        if tp >= 0.6:
            Rt = q2m(po["tool_quat"])
            pt = np.asarray(po["tool_pos"], float)
            Rf = q2m(obs["objects"]["flask"]["quat"])
            pf = np.asarray(obs["objects"]["flask"]["pos"], float)
            S["M"] = Rt.T @ Rf
            S["d"] = Rt.T @ (pf - pt)
            S["Rz0"] = rotz(math.atan2(Rf[1, 0], Rf[0, 0]))
            S["W0lip"] = pf + lip_offset(0.0)
            phase("lift1", t)
    if ph == "lift1":
        a = S["W0lip"]
        b = S["W0lip"] + np.array([0, 0, 0.05])
        S["lip"], S["th"] = lerp(a, b, ss(tp / 1.0)), 0.0
        if tp >= 1.0:
            S["W1lip"] = b
            phase("toW2", t)
    elif ph == "toW2":
        W2 = np.array([C[0], C[1], 0.26])
        s = ss(tp / 2.2)
        S["lip"], S["th"] = lerp(S["W1lip"], W2, s), 60.0 * s
        if tp >= 2.2:
            phase("toC", t)
    elif ph == "toC":
        W2 = np.array([C[0], C[1], 0.26])
        s = ss(tp / 2.2)
        th_start = S["theta_est"] - 9.0
        S["lip"], S["th"] = lerp(W2, C, s), 60.0 + (th_start - 60.0) * s
        if tp >= 2.4:
            phase("seek", t)
    elif ph == "seek":
        integrate = True
        S["lip"] = C
        rate = 0.9 if S["th"] < S["theta_est"] - 3.0 else 0.6
        S["th"] = S["th"] + rate * dt
        if S["th"] > S["theta_est"] + 14.0:   # never found the onset: give up calibrating
            S["theta_on"], S["V_det"] = S["th"], fml
            S["cal_lip"] = C.copy()
            S["calibrated"] = True
            S["th"] = S["theta_est"] + 10.0
            phase("calhold", t)
    elif ph == "calhold":
        integrate = True
        S["lip"] = S.get("cal_lip", C)
        if tp >= 0.6 and flow <= 1e-6:
            S["V_now"] = fml
            S["theta_on2"] = S["theta_on"] + theta_model(fml) - theta_model(S["V_det"])
            S["calC"] = S["lip"].copy()
            S["calth"] = S["th"]
            print("t=%.2f theta_on %.2f (est %.2f) V_det %.2f V_now %.2f spilled %.2f" % (
                t, S["theta_on"], S["theta_est"], S["V_det"], fml, float(liq["spilled_ml"])))
            phase("toS", t)
    elif ph == "toS":
        s = ss(tp / 1.8)
        S["lip"] = lerp(S["calC"], STG, s)
        S["th"] = S["calth"] + (S["theta_on2"] - 20.0 - S["calth"]) * s
        if tp >= 1.9:
            S["lid_ph"] = "to_lid"
            S["lid_t"] = t
            phase("stage", t)
    elif ph == "stage":
        integrate = True
        S["lip"], S["th"] = STG, S["theta_on2"] - 20.0
        if S["lid_ph"] in ("lift", "hold") and t - S["lid_t"] >= 0.32 and \
                float(lo["tool_pos"][1]) > lid_seat_now[1] + 0.05:
            S["V_pre"] = fml
            phase("movein", t)
    elif ph == "movein":
        s = ss(tp / 0.40)
        S["lip"], S["th"] = lerp(STG, POUR, s), S["theta_on2"] - 20.0
        if tp >= 0.40:
            phase("ramp", t)
    elif ph == "ramp":
        S["lip"] = POUR
        a = S["theta_on2"] - 20.0
        b = S["theta_on2"] + 0.2
        S["th"] = a + (b - a) * ss(tp / 0.35)
        if tp >= 0.35:
            phase("control", t)
    elif ph == "control":
        integrate = True
        S["lip"] = POUR
        poured = S["V_pre"] - fml
        sl = max(8.0, slope_model(S["th"]))
        S["th"] += (Q_STAR / sl + 0.05 * (Q_STAR - flow)) * dt
        S["th"] = min(max(S["th"], S["theta_on2"] - 1.0), S["theta_on2"] + 3.0)
        if poured + max(flow, 0.0) * 0.10 >= TARGET_ML or t - S["T0"] >= OPEN_DEADLINE:
            S["cut_th"] = S["th"]
            print("t=%.2f cut: poured %.2f flow %.2f dish %.2f th %.2f" % (
                t, poured, flow, float(liq["dish_ml"]), S["th"]))
            phase("cut", t)
    elif ph == "cut":
        S["lip"] = POUR
        a, b = S["cut_th"], S["theta_on2"] - 20.0
        S["th"] = a + (b - a) * min(1.0, tp / 0.12)
        S.setdefault("noflow", 0)
        S["noflow"] = S["noflow"] + 1 if flow <= 0.02 else 0
        if (tp >= 0.12 and S["noflow"] >= 2) or tp >= 0.35:
            phase("retreat", t)
    elif ph == "retreat":
        s = ss(tp / 0.40)
        S["lip"], S["th"] = lerp(POUR, STG, s), S["theta_on2"] - 20.0
        if tp >= 0.2 and S["lid_ph"] == "hold":
            S["lid_ph"] = "return"
            S["lid_t"] = t
        if tp >= 0.40:
            phase("waitlid", t)
    elif ph == "waitlid":
        integrate = True
        S["lip"], S["th"] = STG, S["theta_on2"] - 20.0
        if S["lid_ph"] == "park2":
            print("t=%.2f lid back, seated=%s dish %.2f spilled %.2f" % (
                t, obs["lid_seated"], float(liq["dish_ml"]), float(liq["spilled_ml"])))
            S["back_lip0"], S["back_th0"] = S["lip"].copy(), S["th"]
            phase("back1", t)
    elif ph == "back1":
        W2b = np.array([STG[0] - 0.005, STG[1], 0.27])
        s = ss(tp / 1.6)
        S["lip"] = lerp(S["back_lip0"], W2b, s)
        S["th"] = S["back_th0"] + (60.0 - S["back_th0"]) * s
        if tp >= 1.6:
            S["W2b"] = W2b
            phase("back2", t)
    elif ph == "back2":
        W1b = S["flask0"] + lip_offset(0.0) + np.array([0, 0, 0.05])
        s = ss(tp / 1.6)
        S["lip"], S["th"] = lerp(S["W2b"], W1b, s), 60.0 * (1 - s)
        if tp >= 1.7:
            S["W1b"] = W1b
            phase("down", t)
    elif ph == "down":
        W0b = S["flask0"] + lip_offset(0.0) + np.array([0, 0, 0.0015])
        S["lip"], S["th"] = lerp(S["W1b"], W0b, ss(tp / 1.2)), 0.0
        if tp >= 1.4:
            phase("release", t)
    elif ph == "release":
        S["lip"], S["th"] = S["flask0"] + lip_offset(0.0) + np.array([0, 0, 0.0015]), 0.0
        S["pour_grip"] = 0.035
        if tp >= 0.5:
            S["rel_tool"] = np.asarray(po["tool_pos"], float)
            S["rel_quat"] = np.asarray(po["tool_quat"], float)
            phase("away", t)
    elif ph == "away":
        pour_pos = S["rel_tool"] + np.array([0, -0.10, 0.0]) * ss(tp / 1.0)
        pour_quat = S["rel_quat"]
        if tp >= 1.3:
            phase("end", t)
    elif ph == "end":
        pour_pos, pour_quat = S["rel_tool"] + np.array([0, -0.10, 0.0]), S["rel_quat"]
        if tp >= 0.3:
            print("t=%.2f done. dish %.2f spilled %.2f seated %s" % (
                t, float(liq["dish_ml"]), float(liq["spilled_ml"]), obs["lid_seated"]))
            return None

    # flow guard / calibration detection
    if "M" in S and S["ph"] not in ("approach", "close", "lift0"):
        th_meas = measured_tilt(obs)
        if S["ph"] in ("toC", "seek") and not S["calibrated"]:
            if flow > 1e-4 or fml < S.get("V_ref", fml) - 0.03:
                S["theta_on"] = th_meas
                S["V_det"] = fml
                S["calibrated"] = True
                S["cal_lip"] = np.asarray(S["lip"], float).copy()
                S["th"] = th_meas - 3.0
                print("t=%.2f flow onset at tilt %.2f (cmd %.2f) flow %.3f" % (
                    t, th_meas, S["th"] + 3.0, flow))
                phase("calhold", t)
            S.setdefault("V_ref", fml)
        elif S["ph"] in ("lift1", "toW2", "toS", "stage", "movein", "retreat", "waitlid",
                         "back1", "back2") and flow > 0.05:
            S["Ith"] = max(-15.0, S["Ith"] - 20.0 * dt)  # unexpected flow: tip back quickly
        if integrate:
            S["Ith"] += 2.0 * dt * (S["th"] - th_meas)
            S["Ith"] = min(4.0, max(-4.0, S["Ith"]))
            if abs(th_meas) > 30.0:
                err = S["lip"] - measured_lip(obs)
                S["Ipos"] = np.clip(S["Ipos"] + 1.5 * dt * err, -0.015, 0.015)
        if pour_pos is None:
            pour_pos, pour_quat = pour_cmd(S["lip"], S["th"])

    # ------------------------------------------------------------------ lid arm
    lph = S["lid_ph"]
    lt = t - S["lid_t"]
    park = np.array([S["lp0"][0], S["lp0"][1] + 0.25, 0.22])
    above_lid = lid_grasp_tool + np.array([0, 0, 0.05])
    hold = lid_grasp_tool + np.array([0, 0.145, 0.05])
    if lph == "park":
        lid_pos = lerp(S["lp0"], park, ss(lt / 1.5))
    elif lph == "to_lid":
        lid_pos = lerp(park, above_lid, ss(lt / 1.2))
        if lt >= 1.25:
            S["lid_ph"], S["lid_t"] = "descend", t
    elif lph == "descend":
        lid_pos = lerp(above_lid, lid_grasp_tool, ss(lt / 0.6))
        if lt >= 0.7:
            S["lid_ph"], S["lid_t"] = "grip", t
    elif lph == "grip":
        lid_pos = lid_grasp_tool
        S["lid_grip"] = S["lid_contact"] - 0.004
        if lt >= 0.5:
            S["lid_ph"], S["lid_t"] = "lift", t
            S["T0"] = t
            print("t=%.2f open starts" % t)
    elif lph == "lift":
        up1 = lid_grasp_tool + np.array([0, 0, 0.015])
        if lt < 0.10:
            lid_pos = lerp(lid_grasp_tool, up1, ss(lt / 0.10))
        else:
            lid_pos = lerp(up1, hold, ss((lt - 0.10) / 0.35))
        if lt >= 0.6:
            S["lid_ph"], S["lid_t"] = "hold", t
            S["lid_off"] = np.asarray(lo["tool_pos"], float) - \
                np.asarray(obs["objects"]["dish_lid"]["pos"], float)
    elif lph == "hold":
        lid_pos = hold
        S["lid_off"] = np.asarray(lo["tool_pos"], float) - \
            np.asarray(obs["objects"]["dish_lid"]["pos"], float)
    elif lph == "return":
        seat_tool = lid_seat_now + S["lid_off"]
        above_seat = seat_tool + np.array([0, 0, 0.012])
        if lt < 0.45:
            lid_pos = lerp(hold, above_seat, ss(lt / 0.45))
        elif lt < 0.60:
            lid_pos = above_seat
        else:
            lid_pos = lerp(above_seat, seat_tool + np.array([0, 0, 0.001]), ss((lt - 0.60) / 0.25))
        if lt >= 1.0:
            S["lid_ph"], S["lid_t"] = "release", t
            S["seat_tool"] = seat_tool + np.array([0, 0, 0.001])
    elif lph == "release":
        lid_pos = S["seat_tool"]
        S["lid_grip"] = 0.04
        if lt >= 0.3:
            S["lid_ph"], S["lid_t"] = "up", t
    elif lph == "up":
        lid_pos = lerp(S["seat_tool"], S["seat_tool"] + np.array([0, 0, 0.12]), ss(lt / 0.8))
        if lt >= 0.8:
            S["lid_ph"], S["lid_t"] = "park2", t
            S["lid_up"] = S["seat_tool"] + np.array([0, 0, 0.12])
    else:  # park2
        lid_pos = lerp(S["lid_up"], park, ss(lt / 1.2))

    out = {"lid": {"pos": [float(v) for v in lid_pos], "quat": [float(v) for v in S["lq0"]],
                   "grip": float(S["lid_grip"])}}
    if pour_pos is not None:
        out["pour"] = {"pos": [float(v) for v in pour_pos], "quat": [float(v) for v in pour_quat],
                       "grip": float(S["pour_grip"])}
    return out
